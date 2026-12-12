"""Run the first driving gate without video; native state is only a scorer."""
import argparse
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
from statistics import median

import cv2 as cv
import numpy as np
from stk_agent.backend import PySTKBackend
from stk_agent.config import Participant, RaceSettings
from stk_agent.types import Action

from .minimap_pulse import GAS, StraightPulse, ego_xz, observe_start
from .minimap_start import MarkerTemplates, crop_hud, templates
from .minimap_validate import Reference
from .minimap_world import STAGE_SECONDS, make_driver

HORIZONS = (.25, .5, 1.)


def blind_scores(log, hz):
    """Replay overlapping holds on identical trajectories and controls."""
    results = {}
    for horizon in HORIZONS:
        # 0.25 s rounds up to 8 decisions (0.267 s) at 30 Hz.
        n = int(np.floor(horizon*hz+.5))
        dt = 1/hz
        errors = []
        for start in range(hz//2, len(log)-n, hz//2):
            anchor = log[start]
            if anchor["model"].missing or anchor["fixed"].missing:
                continue
            model, fixed = deepcopy(anchor["model"]), deepcopy(anchor["fixed"])
            x, y, theta, speed = model.x
            velocity = speed * np.array([np.cos(theta), np.sin(theta)])
            for row in log[start+1:start+n+1]:
                model.predict(*row["action"], dt)
                fixed.predict(*row["action"], dt)
            truth = log[start+n]["truth"]
            cv_pred = np.array([x, y]) + velocity*(n*dt)
            errors.append([np.linalg.norm(p-truth) for p in
                           (model.x[:2], cv_pred, np.array([x, y]), fixed.x[:2])])
        results[str(horizon)] = dict(
            frames=n, actual_s=n*dt,
            windows=len(errors),
            errors=np.round(errors, 4).tolist(),
        )
    return results


def race(backend, track, kart, seed, detector, rear, seconds, hide_seconds=0.):
    settings = RaceSettings(track=track, kart=kart, num_karts=1, seed=seed)
    backend.reset(settings, [Participant("ego", 0, kart=kart)])
    ref = Reference(track)
    names, history, pulse, drive = [], [], None, None
    samples = deque(maxlen=48)
    log = []
    hidden_frames = int(np.floor(hide_seconds*settings.policy_hz+.5))
    for tick in range(int((16+seconds)*settings.policy_hz)):
        if drive:
            gas, steer = drive.action()
        else:
            gas, steer = (GAS, 0.) if pulse else (0., 0.)
        action = Action(acceleration=gas, steer=steer)
        backend.step({"ego": action}, render=False)
        snap = backend.step({"ego": action}, render=True)
        rgb = snap["rgb"]["ego"]
        hud = crop_hud(cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
        if tick % 6 == 0 and not drive:
            samples.append(hud.copy())
        if drive:
            hidden = 2*settings.policy_hz <= drive.steps < 2*settings.policy_hz+hidden_frames
            drive.observe(hud, gas, steer, hide=hidden)
            shadow.predict(gas, steer, drive.dt)
            if drive.motion.sensor is not None:
                shadow.update(drive.motion.sensor)
            k = snap["state"]["karts"][0]
            truth = ref.project(ego_xz(snap, 0))
            log.append(dict(model=deepcopy(drive.motion), fixed=deepcopy(shadow),
                            truth=truth, action=(gas, steer), road=bool(k["is_on_road"]),
                            progress=float(k["overall_distance"]), reason=drive.reason, hidden=hidden))
            if drive.steps >= round(seconds*settings.policy_hz):
                break
        elif pulse:
            if pulse.observe(rgb, hud):
                drive = make_driver(pulse, samples, detector, settings.policy_hz)
                if drive is None:
                    return dict(track=track, kart=kart, error="No initial world state")
                shadow = deepcopy(drive.motion)
                start_progress = float(snap["state"]["karts"][0]["overall_distance"])
        else:
            _, name, marker, ms = observe_start(rgb, tick, detector, rear, names, history)
            history = history[-5:]
            if marker is not None:
                if name != kart:
                    return dict(track=track, kart=kart, error=f"Wrong kart: {name}")
                pulse = StraightPulse(detector, name, marker, ms, settings.policy_hz)
    if not log:
        return dict(track=track, kart=kart, error="No driving observations")
    hits = [row for row in log if row["model"].sensor is not None]
    hidden_indexes = [i for i, row in enumerate(log) if row["hidden"]]
    after_hide = (
        next((i for i in range(hidden_indexes[-1]+1, len(log))
              if log[i]["model"].sensor is not None), None) if hidden_indexes else None
    )
    def rmse(field):
        if not hits:
            return None
        def xy(row):
            m = row["model"]
            return m.x[:2] if field == "fused" else getattr(m, field)
        return float(np.sqrt(np.mean([np.sum((xy(row)-row["truth"])**2) for row in hits])))
    return dict(
        track=track, kart=kart, seed=seed, steps=len(log), observations=len(hits),
        observed_fraction=len(hits)/len(log), road_fraction=float(np.mean([row["road"] for row in log])),
        net_progress_m=log[-1]["progress"]-start_progress,
        absolute_steer_max=max(abs(row["action"][1]) for row in log),
        neutral_steps=sum(row["action"][0] == 0 for row in log),
        no_route_steps=sum(row["reason"] == "sin trazado" for row in log),
        sensor_rmse_px=rmse("sensor"), fused_rmse_px=rmse("fused"),
        gain_initial=drive.motion.prior_gain, gain_end=drive.motion.gain,
        calibration_updates=drive.calibration.updates,
        new_mask_pixels=drive.map.added,
        sensor_hidden_frames=len(hidden_indexes),
        error_at_end_of_hide_px=(float(np.linalg.norm(log[hidden_indexes[-1]]["model"].x[:2]
                                                      - log[hidden_indexes[-1]]["truth"]))
                                 if hidden_indexes else None),
        reacquisition_frames=(after_hide-hidden_indexes[-1] if after_hide is not None else None),
        neutral_while_hidden=sum(log[i]["action"][0] == 0 for i in hidden_indexes),
        blind=blind_scores(log, settings.policy_hz),
    )


def stage_gate(rows, seconds, hide_seconds):
    valid = [r for r in rows if "error" not in r]
    all_valid = len(valid) == len(rows) and bool(rows)
    on_road = all_valid and all(r["road_fraction"] == 1 and r["net_progress_m"] >= 15
                                and r["steps"] == round(seconds*30) for r in valid)
    coverage = all_valid and all(
        r["observations"] >= .95 * (r["steps"]-r["sensor_hidden_frames"]) for r in valid
    )
    fusion = all_valid and all(r["fused_rmse_px"] is not None and
                               r["fused_rmse_px"] < r["sensor_rmse_px"] for r in valid)
    by_horizon = {}
    for h in HORIZONS:
        e = [item for row in valid for item in row["blind"][str(h)]["errors"]]
        by_horizon[str(h)] = (dict(zip(("model_px", "constant_velocity_px", "last_position_px",
                                      "fixed_gain_px"), (median(col) for col in zip(*e))),
                                   windows=len(e)) if e else None)
    better = all_valid and all(x and x["model_px"] < x["constant_velocity_px"]
                               for x in by_horizon.values())
    recovery = None if not hide_seconds else all_valid and all(
        r["reacquisition_frames"] is not None and r["reacquisition_frames"] <= 3 for r in valid
    )
    return dict(races=len(rows), road_and_progress=on_road, marker_coverage=coverage,
                fusion_improves_rmse=fusion, model_beats_constant_velocity=better,
                blind_reacquisition=recovery, blind_medians=by_horizon,
                passed=bool(on_road and coverage and fusion and better and recovery is not False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", nargs="+", default=["ampfing", "lighthouse"])
    p.add_argument("--karts", nargs="+", default=["amanda", "tux"])
    p.add_argument("--seconds", type=float, default=STAGE_SECONDS)
    p.add_argument("--seed", type=int, default=104)
    p.add_argument("--hide-marker", type=float, choices=(0., .25, .5, 1.), default=0.)
    a = p.parse_args()
    if not 2 <= a.seconds <= 12:
        p.error("--seconds must be in [2, 12] for this stage")
    detector = MarkerTemplates()
    rear = list(templates(Path("research_v4/kart_gallery/sin_fondo")))
    backend = PySTKBackend(RaceSettings())
    rows = []
    try:
        for track in a.tracks:
            for i, kart in enumerate(a.karts):
                row = race(
                    backend, track, kart, a.seed+i, detector, rear, a.seconds, a.hide_marker,
                )
                rows.append(row)
                print(json.dumps(row), flush=True)
    finally:
        backend.close()
    print(json.dumps({"gate": stage_gate(rows, a.seconds, a.hide_marker)}), flush=True)


if __name__ == "__main__":
    main()
