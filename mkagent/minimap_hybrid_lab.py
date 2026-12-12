"""Experimental RGB waypoint pilot. Native geometry is used for labels and scoring only."""
import argparse
import json
import os
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def frontal(frame):
    h, w = frame.shape[:2]
    return cv2.resize(frame[h//12:11*h//12, w//4:7*w//8], (96, 72),
                      interpolation=cv2.INTER_AREA)


class Waypoints(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i, j in ((3, 16), (16, 32), (32, 48), (48, 64)):
            layers.extend((nn.Conv2d(i, j, 3, stride=2, padding=1), nn.ReLU()))
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
                                     nn.Linear(768, 96), nn.ReLU())
        self.history = nn.GRU(96, 96, batch_first=True)
        self.head = nn.Linear(96, 9)

    def forward(self, frames):
        b, t, h, w, c = frames.shape
        x = frames.reshape(b*t, h, w, c).permute(0, 3, 1, 2).float()/255.
        x, _ = self.history(self.encoder(x).reshape(b, t, -1))
        result = self.head(x[:, -1])
        return result[:, :6].reshape(b, 3, 2), result[:, 6:]


def load_races(root):
    train, val = [], []
    for file in sorted(root.glob("*.npz")):
        with np.load(file) as data:
            track = str(data["track"]) if "track" in data else file.name.split("_s")[0]
            frames = data["frame"]
            if len(frames) <= 8:
                continue
            images = np.stack([frontal(frame) for frame in frames])
            ticks = data["tick"] if "tick" in data else np.arange(len(frames))*2
            indices = np.arange(8, len(frames), 3)
            indices = indices[ticks[indices]-ticks[indices-8] == 16]
            if "rescue" in data:
                rescue = np.r_[0, np.cumsum(data["rescue"])]
                indices = indices[rescue[indices+1] == rescue[indices-8]]
            valid = data["wp_vis"].astype(bool) & np.isfinite(data["wp"]).all(-1)
            points = np.where(valid[..., None], data["wp"], 0.)/20.
            split = val if track in ("zengarden", "xr591") else train
            split.append((images, indices, points.astype(np.float32), valid))
    if not train or not val:
        raise ValueError("Need training races and held-out Zengarden/XR591 races")
    return train, val


def batches(races, rng, batch):
    keys = [(race, int(i)) for race, (_, seq, _, _) in enumerate(races) for i in seq]
    if rng is not None:
        rng.shuffle(keys)
    for start in range(0, len(keys), batch):
        rows = []
        for race, i in keys[start:start+batch]:
            img, _, wp, valid = races[race]
            rows.append((img[i-8:i+1:4], wp[i], valid[i]))
        yield [np.stack(col) for col in zip(*rows)]


def train(args):
    torch.manual_seed(187)
    rng = np.random.default_rng(187)
    model = Waypoints().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    train_races, val_races = load_races(args.data)
    args.out.mkdir(parents=True, exist_ok=False)
    print(json.dumps(dict(train_races=len(train_races), val_races=len(val_races),
                          train_samples=sum(len(r[1]) for r in train_races),
                          val_samples=sum(len(r[1]) for r in val_races))), flush=True)
    best = float("inf")
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        n = 0
        for x, y, mask in batches(train_races, rng, 96):
            x, y, mask = (torch.as_tensor(a, device=args.device) for a in (x, y, mask))
            wp, logit = model(x)
            loss = (F.smooth_l1_loss(wp, y, reduction="none", beta=.1)*mask[..., None]).sum()
            loss = loss/(2*mask.sum().clamp_min(1)) + .1*F.binary_cross_entropy_with_logits(logit, mask.float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(x)
            n += len(x)
        model.eval()
        err = np.zeros(3)
        count = np.zeros(3)
        with torch.inference_mode():
            for x, y, mask in batches(val_races, None, 96):
                wp, _ = model(torch.as_tensor(x, device=args.device))
                err += (np.linalg.norm(wp.cpu().numpy()-y, axis=-1)*mask).sum(0)*20.
                count += mask.sum(0)
        mae = err/np.maximum(1, count)
        print(json.dumps(dict(epoch=epoch+1, loss=total/n, heldout_error_m=mae.tolist(),
                              valid_counts=count.tolist())), flush=True)
        score = float(mae[:2].mean())
        if score < best:
            best = score
            torch.save(model.state_dict(), args.out/"waypoints.pt")


class HybridPilot:
    """One action owner; RGB only. Experimental, not a submission agent."""

    def __init__(self, checkpoint):
        from .minimap_d3 import VisualD3Agent
        self.classic = VisualD3Agent(dict(observed_map=True, drift="off"))
        self.net = Waypoints().eval()
        self.net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.frames = deque(maxlen=9)
        self.active = False
        self.mode = "wait"

    @torch.inference_mode()
    def act(self, rgb):
        from .minimap_clock import read_timer_ms
        from .minimap_speed import read_speed_m_s
        self.frames.append(frontal(rgb))
        timer = read_timer_ms(rgb)
        self.active |= timer is not None and timer > 0
        proposed = self.classic.act(rgb)
        drive = self.classic.drive
        final = dict(proposed, acceleration=0., steer=0., brake=False, drift=False, rescue=False)
        self.mode = "wait"
        if self.active:
            if drive and (proposed["rescue"] or
                          (drive.motion.missing < .20 and drive.motion.sigma < 1. and
                           self.classic.drive.graph.previous is not None and
                           (proposed["acceleration"] > 0 or (drive.gauge or 0.) >= 4.))):
                final = proposed
                self.mode = "classic"
            elif len(self.frames) == 9 and (speed := read_speed_m_s(rgb)) is not None:
                frames = np.stack(list(self.frames)[::4])
                wp, logits = self.net(torch.from_numpy(frames[None]))
                x, z = (20.*wp[0, 0]).tolist()
                if logits[0, 0].sigmoid().item() >= .75 and z >= 2. and abs(x) <= .9*z:
                    curvature = 2*x/max(1., x*x+z*z)
                    maximum = drive.dynamics.max_curvature(speed) if drive else .20
                    final.update(steer=float(np.clip(curvature/maximum, -.65, .65)),
                                 acceleration=.45 if speed < 5. else 0., brake=speed > 8.)
                    self.mode = "frontal"
        self.classic.last = final.copy()
        if drive is not None:
            drive.brake, drive.steer = final["brake"], final["steer"]
        return final


def blackout_fit(samples):
    """Offline similarity from native XZ to HUD pixels, fitted before blackout."""
    if len(samples) < 12:
        return None
    world, hud = np.asarray(samples).transpose(1, 0, 2)
    center, offset = world.mean(0), hud.mean(0)
    x, y = world-center, hud-offset
    spread = np.sum(x*x)
    if spread < 100.:
        return None
    u, s, v = np.linalg.svd(x.T @ y)
    if np.linalg.matrix_rank(x) < 2:
        return None
    transform = (u @ v) * (s.sum()/spread)
    rmse = float(np.sqrt(np.mean(np.sum((x @ transform-y)**2, axis=1))))
    return center, offset, transform, rmse


def relay_overlay(rgb, agent, history):
    """Draw on a viewer-only copy; the controller always sees the original RGB."""
    from .minimap_start import X0, Y0, X1, Y1

    frame = rgb.copy()
    drive = agent.classic.drive
    cv2.rectangle(frame, (5, 5), (486, 118), (18, 22, 29), -1)
    lines = [f"Mando: {agent.mode} | {agent.reason}"]
    if drive is not None:
        motion = drive.motion
        diagnostics = agent.diagnostics
        has_marker = motion.sensor is not None
        limit = 1.1 if motion.missing <= 0 else drive.prediction_sigma_px
        history.append(motion.sigma)
        search = drive.tracker_search
        if "center" in search:
            x, y = search["center"]
            radius = search["radius"]
            hud = frame[Y0:Y1, X0:X1]
            color = (100, 240, 170) if has_marker else (255, 175, 75)
            cv2.rectangle(hud, (x-radius, y-radius), (x+radius, y+radius), color, 1)
            cv2.drawMarker(hud, (x, y), color, cv2.MARKER_CROSS, 5, 1)
            if has_marker:
                cv2.circle(hud, tuple(np.rint(motion.sensor).astype(int)), 3, (100, 230, 255), 1)
        lines += [
            f"Tracker: {search.get('outcome', '-')} | sin lectura {motion.missing:.2f}s | radio {search.get('radius', '-')}px",
            f"Sigma {motion.sigma:.2f}/{limit:.2f}px | escala {drive.scale.value or 0:.3f} px/m"
            f"{' (fija)' if drive.initial_scale is not None else ''}",
            f"Ultimo disparador: {agent.last_failure or '-'}",
        ]
        if "global_streak" in search and not has_marker:
            lines[1] += f" | global {search['global_streak']}/3"
        if "remaining" in diagnostics:
            lines.append(f"Ruta {diagnostics['end']}: {diagnostics['remaining']:.1f}/{diagnostics['required']:.1f}m"
                         f" | v={diagnostics['speed']:.1f}m/s gas={diagnostics['gas']:.2f}")
        blocked = ", ".join(diagnostics.get("blocked", []))
        if agent.gate.neural:
            status = blocked or ("confirmando" if agent.gate.good else agent.reason)
            lines.append(f"Retorno {agent.gate.good}/{agent.gate.confirm} | {status}")
    else:
        lines.append("Tracker: buscando kart y marcador para la salida")
    for i, text in enumerate(lines):
        cv2.putText(frame, text.replace("á", "a"), (11, 21+17*i),
                    cv2.FONT_HERSHEY_SIMPLEX, .41, (230, 237, 245), 1, cv2.LINE_AA)
    if history:
        cv2.rectangle(frame, (490, 5), (635, 118), (18, 22, 29), -1)
        top = max(3.2, max(history))
        y = lambda value: 107-round(76*value/top)
        for level, color in ((3., (255, 170, 80)), (.85, (125, 200, 155))):
            cv2.line(frame, (496, y(level)), (630, y(level)), color, 1)
        points = np.array([(630-round((len(history)-1-i)*134/(history.maxlen-1)), y(value))
                           for i, value in enumerate(history)], np.int32)
        cv2.polylines(frame, [points], False, (120, 205, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Sigma px | {top:.1f} max", (496, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, .37, (230, 237, 245), 1, cv2.LINE_AA)
    return frame


def smoke(args):
    from stk_agent.config import Participant, RaceSettings
    from .bench_difficulty import settings_with_difficulty
    from .minimap_d3 import VisualD3Agent
    from .vec_env import make_backend
    torch.set_num_threads(2)
    if args.adaptive_skid:
        from .minimap_relay import FAST_D3
        agent = VisualD3Agent(dict(FAST_D3, adaptive_skid=args.adaptive_skid,
                                  adaptive_shadow=args.adaptive_shadow))
    elif args.turbo:
        from .minimap_turbo import make_agent
        agent = make_agent(tier2=args.turbo == 2)
    elif args.relay:
        from .minimap_relay import Agent
        agent = Agent(dict(device="cpu", champion_dir=args.champion_dir, fast_d3=not args.no_drift))
    else:
        if args.classic and not args.no_drift:
            from .minimap_relay import FAST_D3
            agent = VisualD3Agent(FAST_D3)
        else:
            agent = (VisualD3Agent(dict(observed_map=True, traffic=True, drift="off", speed_limit=None))
                     if args.classic else HybridPilot(args.checkpoint))
    classical = args.classic or bool(args.turbo or args.adaptive_skid)
    classic = agent if classical else agent.classic
    ui = clock = None
    if args.show:
        from stk_agent.engine import Engine
        from stk_agent.input import HumanUI
        saved = {k: os.environ.pop(k) for k in ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER")
                 if k in os.environ}
        try:
            engine = Engine(RaceSettings())
        finally:
            os.environ.update(saved)
    else:
        engine = make_backend(True)
    counts = {}
    sigma_history = deque(maxlen=150)
    neural_reasons = {}
    adaptive_trace = []
    try:
        settings = RaceSettings(track=args.track, num_karts=args.bots+1, laps=1, seed=args.seed,
                                max_seconds=max(120., args.seconds))
        if args.bots:
            settings = settings_with_difficulty(settings, args.difficulty)
        participants = [Participant("ego", 0, kart="amanda")]
        reset = (engine.reset(participants, settings=settings) if args.show
                 else engine.reset(settings, participants))
        snap = reset["snapshot"]
        if args.show:
            ui = HumanUI(640, 360, scale=1.)
            clock = ui.pg.time.Clock()
        from .features import TrackInfo
        length = TrackInfo(reset["track"]).length
        previous = snap["state"]["karts"][0]["overall_distance"]
        progress = 0.
        frontier = offroad = rescues = race_ticks = 0
        clean_progress = 0.
        exit_count, on_road_streak = 0, 3
        split_index = 1
        splits, releases = [], []
        drift_ticks = 0
        samples = []
        first_gas = None
        calibration, blackout_trace = deque(maxlen=300), []
        fit = None
        blackout_ticks = blackout_offroad = 0
        for tick in range(round(args.seconds*30)):
            if not snap["running"]:
                break
            kart = snap["state"]["karts"][0]
            if kart["has_finished_race"]:
                break
            distance = kart["overall_distance"]
            progress += (distance-previous+length/2) % length-length/2
            previous = distance
            advance = max(0., progress-frontier)
            frontier = max(frontier, progress)
            racing = snap["state"]["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE")
            race_ticks += racing
            offroad += racing and not kart["is_on_road"]
            if racing:
                if kart["is_on_road"]:
                    clean_progress += advance
                    on_road_streak = min(3, on_road_streak+1)
                else:
                    exit_count += on_road_streak >= 3
                    on_road_streak = 0
                while frontier >= length*split_index/8 and split_index < 8:
                    splits.append(dict(sector=split_index, time_s=round(race_ticks/30, 3),
                                       speed=round(float(kart["speed"]), 2), offroad_ticks=offroad))
                    split_index += 1
            elapsed = tick/30
            blackout = (args.blackout_at is not None and
                        args.blackout_at <= elapsed < args.blackout_at+args.blackout_for)
            rgb = snap["rgb"]["ego"]
            previous_skid = (classic.drive.drift_trial.age if classic.drive and classic.drive.drift else 0.)
            action = agent.act(rgb, marker_blackout=blackout) if classical else agent.act(rgb)
            adaptive = classic.drive.adaptive if args.adaptive_skid and classic.drive else None
            if adaptive and adaptive.report:
                adaptive_trace.append(dict(t=round(elapsed, 3), node=int(kart["node"]),
                                           applied_drift=bool(action["drift"]), **adaptive.report))
            if args.blackout_at is not None and classic.drive is not None:
                from .minimap_world import BIN_CENTER
                motion = classic.drive.motion
                xz = np.asarray(kart["location"])[[0, 2]]
                if elapsed < args.blackout_at and motion.sensor is not None:
                    calibration.append((xz, motion.sensor+BIN_CENTER))
                if blackout:
                    if blackout_ticks == 0:
                        fit = blackout_fit(calibration)
                    blackout_ticks += 1
                    blackout_offroad += not kart["is_on_road"]
                    if fit is not None:
                        center, offset, transform, _ = fit
                        error = np.linalg.norm(motion.x[:2]-((xz-center) @ transform+offset))
                        blackout_trace.append(dict(t=round(elapsed-args.blackout_at, 3),
                                                   error_px=round(float(error), 3),
                                                   sigma_px=round(motion.sigma, 3),
                                                   scale=classic.drive.scale.value,
                                                   distance_m=round(progress, 2),
                                                   on_road=bool(kart["is_on_road"])))
            mode = ("classic" if classic.drive else "pulse" if classic.pulse else "wait") if classical else agent.mode
            if ui is not None:
                ui.events()
                if ui.quit:
                    break
                owner = {"classic": "CLÁSICO", "neural": "@2170 + Guardia B", "rescue": "RESCATE",
                         "frontal": "FRONTAL", "wait": "ESPERA", "pulse": "SALIDA"}[mode]
                reason = classic.drive.reason if classical and classic.drive else getattr(agent, "reason", "")
                if args.turbo and classic.drive and classic.drive.selected:
                    reason += f" | {classic.drive.selected.drift_reason}"
                if adaptive and adaptive.report:
                    d = adaptive.report
                    reason = (f"{'SOMBRA' if args.adaptive_shadow else 'ADAPTATIVO'} | "
                              f"{d['age']:.2f}s | {d['verdict']} | {d.get('seconds_left', '-')}s de curva")
                    if "tier2" in d:
                        reason += f" | turbo 2: {d['tier2']}"
                label = " | SIN MARCADOR" if blackout else ""
                shown = relay_overlay(rgb, agent, sigma_history) if args.relay else rgb
                ui.show(shown, f"{args.track} | {kart['position']}/{args.bots+1} | {owner}{label} | {reason}")
                clock.tick(30)
            counts[mode] = counts.get(mode, 0)+1
            if args.relay and mode == "neural":
                reason = agent.reason
                neural_reasons[reason] = neural_reasons.get(reason, 0)+1
            rescues += action["rescue"]
            drift_ticks += bool(action["drift"])
            if tick % 150 == 0:
                samples.append([tick/30, round(progress, 1), kart["node"], round(kart["speed"], 1)])
            if first_gas is None and action["acceleration"] > 0:
                first_gas = dict(mode=mode, phase=snap["state"]["phase"], elapsed_s=tick/30,
                                 marker=classic.drive is not None or classic.pulse is not None)
            engine.step({"ego": action}, render=False)
            snap = engine.step({"ego": action}, render=True)
            if previous_skid and not action["drift"]:
                from .minimap_turbo import bonus_level
                tier = bonus_level(previous_skid)
                if tier:
                    after = snap["state"]["karts"][0]
                    releases.append(dict(node=int(kart["node"]), t=round(race_ticks/30, 3),
                                         age=round(previous_skid, 3), tier=tier,
                                         dv=round(float(after["speed"]-kart["speed"]), 3),
                                         brake=bool(action["brake"]), on_road=bool(after["is_on_road"])))
        kart = snap["state"]["karts"][0]
        if args.adaptive_log:
            with args.adaptive_log.open("x") as stream:
                json.dump(adaptive_trace, stream, indent=2)
        adaptive_reasons = {}
        for row in adaptive_trace:
            key = row["verdict"]
            adaptive_reasons[key] = adaptive_reasons.get(key, 0)+1
        if args.blackout_at is not None:
            report = dict(blackout_ticks=blackout_ticks, calibration_samples=len(calibration),
                          calibration_rmse_px=fit[-1] if fit is not None else None,
                          max_error_px=max((row["error_px"] for row in blackout_trace), default=None),
                          offroad_ticks=blackout_offroad,
                          trace=blackout_trace)
            if args.blackout_log is not None:
                with args.blackout_log.open("x") as stream:
                    json.dump(report, stream, indent=2)
            print(json.dumps({**report, "trace": blackout_trace[::15]}), flush=True)
        print(json.dumps(dict(track=args.track, baseline=args.classic, relay=args.relay, modes=counts, first_gas=first_gas,
                              turbo=args.turbo, turbo_releases_est=dict(classic.drive.turbo_releases) if args.turbo and classic.drive else {},
                              adaptive_skid=args.adaptive_skid, adaptive_shadow=args.adaptive_shadow,
                              adaptive_reasons=adaptive_reasons,
                              seed=args.seed, bots=args.bots, difficulty=args.difficulty if args.bots else None,
                              neural_frames_by_reason=neural_reasons,
                              position=kart["position"], finish_time_s=kart["finish_time"] if kart["has_finished_race"] else None,
                              frontier_m=round(frontier, 2), offroad_ticks=offroad,
                              offroad_events=exit_count, drift_ticks=drift_ticks,
                              clean_m_s=round(clean_progress*30/max(1, race_ticks), 3),
                              splits=splits, charged_releases=releases,
                              race_ticks=race_ticks, rescues=rescues, finished=kart["has_finished_race"],
                              speed=kart["speed"], samples=samples)), flush=True)
    finally:
        if ui is not None:
            ui.close()
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    t = commands.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--device", default="cuda")
    s = commands.add_parser("smoke")
    s.add_argument("--checkpoint", type=Path)
    s.add_argument("--track", default="zengarden")
    s.add_argument("--seconds", type=float, default=12.)
    s.add_argument("--bots", type=int, choices=range(8), default=0)
    s.add_argument("--difficulty", type=int, choices=range(4), default=3)
    s.add_argument("--seed", type=int, default=187)
    s.add_argument("--blackout-at", type=float, help="Hide ego marker from classic at this simulated second")
    s.add_argument("--blackout-for", type=float, default=3.)
    s.add_argument("--blackout-log", type=Path, help="Write full per-frame blackout trace to a new JSON file")
    s.add_argument("--show", action="store_true", help="Show the race and current action owner")
    s.add_argument("--no-drift", action="store_true", help="Disable drift in the D3 baseline")
    modes = s.add_mutually_exclusive_group()
    modes.add_argument("--classic", action="store_true")
    modes.add_argument("--relay", action="store_true")
    modes.add_argument("--turbo", type=int, choices=(1, 2), help="Experimental solo classical turbo planner")
    modes.add_argument("--adaptive-skid", type=int, choices=(1, 2), help="Only adapt release of an active classic skid")
    s.add_argument("--adaptive-shadow", action="store_true", help="Log release advice without applying it")
    s.add_argument("--adaptive-log", type=Path, help="Write decisions to a new JSON file")
    s.add_argument("--champion-dir", type=Path, default=Path("submission"))
    args = parser.parse_args()
    if args.cmd == "smoke" and not (args.classic or args.relay or args.checkpoint or args.turbo or args.adaptive_skid):
        parser.error("smoke needs --checkpoint, --classic, --relay, --turbo or --adaptive-skid")
    if args.cmd == "smoke" and (args.turbo or args.adaptive_skid) and (args.bots or args.no_drift):
        parser.error("experimental turbo modes are solo and require drift")
    if args.cmd == "smoke" and (args.adaptive_shadow or args.adaptive_log) and not args.adaptive_skid:
        parser.error("adaptive diagnostics require --adaptive-skid")
    if args.cmd == "smoke" and args.blackout_at is not None and (
            not args.classic or not 0 <= args.blackout_at < args.seconds or not args.blackout_for > 0):
        parser.error("blackout needs --classic, 0 <= --blackout-at < --seconds and --blackout-for > 0")
    (train if args.cmd == "train" else smoke)(args)


if __name__ == "__main__":
    main()
