"""Matched solo trials; simulator labels are logged, never passed to act()."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from ..minimap_d3 import VisualD3Agent
from ..minimap_relay import Agent as Relevo, FAST_D3
from ..minimap_turbo import bonus_level
from .agent import Agent, Classic, CupAgent, MapRelevo, SprintRelevo
from .catalog import Catalog
from .sectors import LapSplits


def measured_hud_scale(points):
    """Offline check: fit HUD XY = origin + scale * (world X, -world Z)."""
    if len(points) < 12:
        return None
    world, hud = np.asarray(points, dtype=float).transpose(1, 0, 2)
    keep = np.ones(len(world), dtype=bool)
    for _ in range(3):
        if keep.sum() < 12 or np.ptp(world[keep], axis=0).max() < 20:
            return None
        origin_world = world[keep].mean(axis=0)
        origin_hud = hud[keep].mean(axis=0)
        x, y = world[keep]-origin_world, hud[keep]-origin_hud
        scale = float((x*y).sum()/(x*x).sum())
        residual = np.linalg.norm(hud-origin_hud-(world-origin_world)*scale, axis=1)
        keep = residual <= max(1.5, 3*np.median(residual))
    if scale <= 0:
        return None
    return dict(px_per_m=scale, median_error_px=float(np.median(residual)),
                samples=len(world), inliers=int(keep.sum()))


def race(args, mode):
    from stk_agent.backend import PySTKBackend
    from stk_agent.config import Participant, RaceSettings
    from ..bench_difficulty import settings_with_difficulty

    settings = RaceSettings(track=args.track, seed=args.seed, laps=args.laps,
                            num_karts=args.bots+1, difficulty=min(2, args.difficulty),
                            max_seconds=max(120., args.seconds))
    if args.difficulty == 3:
        settings = settings_with_difficulty(settings, 3)
    if mode == "classic":
        agent = VisualD3Agent(dict(FAST_D3, prediction_sigma_px=3.))
    elif mode == "graph":
        agent = Classic(Catalog(args.catalog))
    elif mode in ("baseline", "student", "rolling", "rolling-beam", "rolling-reacquire"):
        agent = Relevo(dict(device=args.device, champion_dir=args.champion_dir,
                            neural_start=mode.startswith("rolling"),
                            marker_beam=mode in ("rolling-beam", "rolling-reacquire"),
                            moving_reacquisition=mode == "rolling-reacquire"))
    elif mode == "cup":
        agent = CupAgent(dict(catalog=args.catalog, device=args.device,
                             champion_dir=args.champion_dir))
    elif mode == "map":
        agent = MapRelevo(dict(catalog=args.catalog, device=args.device,
                               champion_dir=args.champion_dir))
    else:
        cls = SprintRelevo if mode.startswith("sprint") else Agent
        agent = cls(dict(catalog=args.catalog, device=args.device, champion_dir=args.champion_dir,
                           shadow=mode == "shadow",
                           metric_scale=mode in ("metric", "turbo1", "turbo2", "sprint-map"),
                           static_ribbon=mode == "sprint-map",
                           race_line=mode.startswith("race-line"),
                           graph_start_tracks=("hacienda",),
                           adaptive_skid={"turbo1": 1, "turbo2": 2, "race-line-turbo": 1}.get(mode, 0)))
    classic = getattr(agent, "classic", agent)
    engine = PySTKBackend(settings)
    owners, reasons, releases, changes = Counter(), Counter(), Counter(), Counter()
    offroad = rescues = proposals = nitro_frames = racing_line_frames = 0
    first_match = previous = green = first_gas = first_pose = first_handback = None
    previous_drift = False
    transitions = []
    drift_events = []
    scale_points = []
    opening = []
    try:
        reset = engine.reset(settings, [Participant("ego", 0, kart="amanda")])
        snap = reset["snapshot"]
        splits = LapSplits(np.asarray(reset["track"]["length"]).item(), args.laps)
        for tick in range(round(args.seconds*30)):
            k = snap["state"]["karts"][0]
            if k["has_finished_race"] or not snap["running"]:
                break
            d = classic.drive
            skid_age = d.drift_trial.age if d is not None and previous_drift else 0.
            action = (agent.student.act(snap["rgb"]["ego"]) if mode == "student"
                      else agent.act(snap["rgb"]["ego"]))
            registration = getattr(classic, "registration", None)
            provider = getattr(classic, "provider", None)
            if registration is not None and first_match is None:
                first_match = dict(t=tick/30, track=registration.track,
                                   score=registration.score, margin=registration.margin,
                                   px_per_m=registration.px_per_m,
                                   matrix=registration.matrix.tolist())
            owner = "student" if mode == "student" else getattr(agent, "mode", "classic")
            if first_gas is None and action["acceleration"] > 0:
                first_gas = tick/30
            if first_pose is None and classic.drive is not None:
                first_pose = tick/30
            if (first_handback is None and mode.startswith("rolling") and classic.drive is not None
                    and owner == "classic" and agent.startup_confirmed):
                first_handback = tick/30
            if snap["state"]["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"):
                if green is None:
                    green = tick
                owners[owner] += 1
                offroad += not k["is_on_road"]
                splits.observe((tick-green)/30, snap["state"]["karts"])
                splits.ego_action(k, action, owner, getattr(agent, "reason", None))
            rescues += action["rescue"]
            nitro_frames += action.get("nitro", False)
            if previous_drift and not action["drift"] and not action["rescue"]:
                tier = bonus_level(skid_age)
                releases[tier] += 1
                drift_events.append(dict(t=round(tick/30, 3), native_node=int(k["node"]),
                                         estimated_hold_s=round(skid_age, 3),
                                         estimated_tier=tier, owner=owner))
            previous_drift = action["drift"]
            d = classic.drive
            if owner == "classic" and d is not None and d.adaptive is not None:
                verdict = d.adaptive.report.get("verdict")
                if verdict in ("soltar", "sostener", "sostener hacia turbo 2"):
                    changes[verdict] += 1
            if (tick % 6 == 0 and green is not None and d is not None
                    and d.motion.sensor is not None and k["is_on_road"] and not action["rescue"]):
                x, _, z = k["location"]
                scale_points.append(((x, -z), tuple(d.motion.sensor)))
            if green is not None and tick-green < 300 and (tick-green) % 10 == 0:
                opening.append(dict(t=round((tick-green)/30, 3),
                                    native_xyz=np.asarray(k["location"]).tolist(),
                                    on_road=bool(k["is_on_road"]), speed_m_s=float(k["speed"]), owner=owner,
                                    marker=(d.motion.sensor.tolist() if d is not None
                                            and d.motion.sensor is not None else None),
                                    estimated_pose=(d.motion.x.round(3).tolist()
                                                    if d is not None else None),
                                    steer=round(float(action["steer"]), 3),
                                    gas=action["acceleration"], brake=action["brake"]))
            reason = provider.cycle.reason if provider else None
            if provider is not None:
                proposals += provider.proposal is not None
                racing_line_frames += bool(owner == "classic" and provider.racing_line is not None
                                           and provider.proposal is not None and d.selected is not None)
                reasons[reason] += 1
            label = (int(k["node"]), int(k["finished_laps"]), owner, reason)
            if label != previous:
                transitions.append(dict(t=round(tick/30, 3), native_node=label[0],
                                        lap=label[1], owner=owner, route_reason=reason,
                                        handoff_reason=getattr(agent, "reason", None),
                                        route_arc_px=(float(provider.previous)
                                                      if provider and provider.previous is not None
                                                      else None),
                                        preview_xy=(provider.proposal.xy[::4].round(2).tolist()
                                                    if provider and provider.proposal is not None
                                                    else None)))
                previous = label
            engine.step({"ego": action}, render=False)
            snap = engine.step({"ego": action}, render=True)
        k = snap["state"]["karts"][0]
        finished = bool(k["has_finished_race"])
        if green is not None:
            splits.observe((snap["frame_id"]/settings.action_repeat-green)/30,
                           snap["state"]["karts"])
        position = int(k["position"]) if finished else None
        drive = classic.drive
        native = getattr(getattr(engine.race, "config", None), "difficulty", None)
        return dict(mode=mode, track=args.track, seed=args.seed, laps=args.laps,
                    bots=args.bots, difficulty=args.difficulty, position=position,
                    native_difficulty=str(native) if native is not None else None,
                    win=bool(args.bots and position == 1),
                    first_match=first_match, proposals=proposals, route_reasons=reasons,
                    owners=owners, rescues=rescues, offroad_ticks=offroad,
                    nitro_frames=nitro_frames,
                    rivals=[dict(position=int(other["position"]),
                                 finished=bool(other["has_finished_race"]),
                                 time_s=float(other["finish_time"]) if other["has_finished_race"] else None)
                            for other in snap["state"]["karts"][1:]],
                    finished=finished, race_time=k.get("finish_time") if finished else None,
                    elapsed_from_green_s=(tick-green)/30 if finished and green is not None else None,
                    first_gas_s=first_gas, first_pose_s=first_pose, first_handback_s=first_handback,
                    sector_analysis=splits.report(int(k["id"]), snap["state"]["karts"]),
                    moving_reacquisitions=getattr(getattr(agent, "moving_recovery", None),
                                                  "readquisitions", 0),
                    used_px_per_m=drive.scale.value if drive is not None else None,
                    measured_hud_scale=measured_hud_scale(scale_points),
                    graph_launch_s=(classic.launch_tick/30
                                    if getattr(classic, "launch_tick", None) is not None else None),
                    graph_start_diagnostics=getattr(classic, "start_diagnostics", {}),
                    used_racing_line=racing_line_frames > 0, racing_line_frames=racing_line_frames,
                    estimated_release_tiers=releases, adaptive_decisions=changes,
                    drift_events=drift_events, opening=opening,
                    distance=k["overall_distance"], transitions=transitions)
    finally:
        engine.close()
        agent.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--track", default="zengarden")
    parser.add_argument("--seed", type=int, default=187)
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=103.)
    parser.add_argument("--bots", type=int, choices=range(8), default=0)
    parser.add_argument("--difficulty", type=int, choices=(0, 1, 2, 3), default=0)
    parser.add_argument("--champion-dir", default=str(Path(__file__).resolve().parents[2]/"submission"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, help="new directory for clean JSON results")
    parser.add_argument("--mode", nargs="+",
                        choices=("classic", "graph", "baseline", "student", "cup", "shadow", "hybrid", "rolling",
                                 "rolling-beam", "rolling-reacquire", "metric", "map", "turbo1", "turbo2",
                                 "sprint", "sprint-map",
                                 "race-line", "race-line-turbo"),
                        default=["classic", "graph", "baseline", "shadow", "hybrid"])
    args = parser.parse_args()
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=len(args.mode) == 1)
    if len(args.mode) > 1:
        for mode in args.mode:
            subprocess.run([sys.executable, "-m", __spec__.name, "--catalog", args.catalog,
                            "--track", args.track, "--seed", str(args.seed), "--laps", str(args.laps),
                            "--seconds", str(args.seconds), "--mode", mode,
                            "--bots", str(args.bots), "--difficulty", str(args.difficulty),
                            "--champion-dir", args.champion_dir, "--device", args.device,
                            *(["--out", str(args.out)] if args.out else [])], check=True)
        return
    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    mode = args.mode[0]
    result = race(args, mode)
    if args.out is None:
        print(json.dumps(result), flush=True)
    else:
        payload = json.dumps(result, indent=2)
        with (args.out/f"{mode}.json").open("x") as file:
            file.write(payload)


if __name__ == "__main__":
    main()
