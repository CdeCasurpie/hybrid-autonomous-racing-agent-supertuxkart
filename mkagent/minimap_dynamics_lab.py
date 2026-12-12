"""Isolated short gas/coast/steer probes, scored against engine telemetry."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from stk_agent.backend import PySTKBackend
from stk_agent.config import Participant, RaceSettings
from stk_agent.types import Action

from .minimap_d3 import VisualD3Pulse
from .minimap_d3_state import KartDynamics, VehicleState
from .minimap_pulse import GAS, StraightPulse, ego_xz, observe_start
from .minimap_speed import read_speed_m_s
from .minimap_start import MarkerTemplates, crop_hud, templates
from .minimap_validate import Reference
from .minimap_world import MotionFilter, wrap

MANEUVERS = {"gas": (.75, 0.), "coast": (0., 0.), "left": (.40, -.27), "right": (.40, .27)}
D3_MANEUVERS = {"normal_left": (-1, False), "skid_left": (-1, True),
                "normal_right": (1, False), "skid_right": (1, True)}
HOLD_MANEUVER = {
    f"{kind}_{direction}": (side, kind, length)
    for direction, side in (("left", -1), ("right", 1))
    for kind, length in (("favor", 18), ("neutral", 18), ("counter", 18),
                         ("counter_under_bonus", 28), ("counter_bonus", 34),
                         ("counter_under_tier2", 89), ("counter_tier2", 94))
}


def probe(backend, detector, rear, track, kart, seed, ident):
    settings = RaceSettings(track=track, kart=kart, num_karts=1, seed=seed, laps=1)
    backend.reset(settings, [Participant("ego", 0, kart=kart)])
    ref = Reference(track)
    names, history = [], []
    start = None
    pulse = None
    for tick in range(450):
        action = Action(acceleration=GAS) if pulse is not None else Action()
        backend.step({"ego": action}, render=False)
        frame = backend.step({"ego": action}, render=True)
        rgb = frame["rgb"]["ego"]
        if pulse is not None:
            if pulse.observe(rgb, crop_hud(cv.cvtColor(rgb, cv.COLOR_RGB2BGR))):
                model = MotionFilter.from_pulse(pulse)
                if model is not None:
                    start = frame
                break
        else:
            _, name, marker, ms = observe_start(rgb, tick, detector, rear, names, history)
            history = history[-5:]
            if marker is not None and name == kart:
                pulse_type = VisualD3Pulse if ident in D3_MANEUVERS or ident in HOLD_MANEUVER else StraightPulse
                pulse = pulse_type(detector, name, marker, ms, settings.policy_hz)
    label = dict(track=track, kart=kart, seed=seed, maneuver=ident)
    if start is None:
        return {**label, "error": "No visual initialization"}
    if ident in D3_MANEUVERS or ident in HOLD_MANEUVER:
        return {**label, **d3_probe(backend, settings, start, pulse, model, ref, ident)}
    dt = 1/settings.policy_hz
    speed = model.x[3]
    unit = np.array([np.cos(model.x[2]), np.sin(model.x[2])])
    origin = model.x[:2].copy()
    pred = deepcopy(model)
    gas, steer = MANEUVERS[ident]
    action = Action(acceleration=gas, steer=steer)
    offroad, speed_errors, errors = 0, [], {}
    def body_heading(snap):
        k = snap["state"]["karts"][0]
        z = np.asarray(k["front"])[[0, 2]]-ego_xz(snap, 0)
        return float(np.arctan2(-z[1], z[0]))
    for step in range(1, 31):
        backend.step({"ego": action}, render=False)
        frame = backend.step({"ego": action}, render=True)
        pred.predict(gas, steer, dt)
        k = frame["state"]["karts"][0]
        offroad += not k["is_on_road"]
        speed_read = read_speed_m_s(frame["rgb"]["ego"])
        if speed_read is not None and 0 <= k["speed"] < 39:
            speed_errors.append(abs(speed_read - k["speed"]))
        if step in (8, 15, 30):
            xy = ref.project(ego_xz(frame, 0))
            constant = origin+speed*unit*(step*dt)
            errors[str(step)] = dict(model=float(np.linalg.norm(pred.x[:2]-xy)),
                                     constant=float(np.linalg.norm(constant-xy)))
    return dict(
        **label, offroad=offroad, speed_in_m_s=float(start["state"]["karts"][0]["speed"]),
        speed_out_m_s=float(k["speed"]), heading_change_deg=float(np.degrees(
            wrap(body_heading(frame)-body_heading(start)))),
        gauge_samples=len(speed_errors), gauge_mae=float(np.mean(speed_errors)) if speed_errors else None,
        errors_px=errors,
    )


def d3_probe(backend, settings, start, pulse, model, ref, ident):
    scale = pulse.estimate_scale()
    speed = read_speed_m_s(start["rgb"]["ego"])
    if scale is None or speed is None or speed < 10.:
        return dict(error="No reliable visual scale or insufficient entry speed",
                    visual_speed_m_s=speed)
    held = ident in HOLD_MANEUVER
    if held:
        side, kind, hold = HOLD_MANEUVER[ident]
        skid_trial = True
    else:
        side, skid_trial = D3_MANEUVERS[ident]
        hold = 12
    state = VehicleState(model.x[:2].copy(), model.x[2], model.x[2], speed)
    dynamics = KartDynamics.for_kart(settings.kart, persistent_skid=held)
    dt = 1/settings.policy_hz
    result, offroad = {}, 0
    checkpoints = (7, hold, hold+1, hold+6, hold+12) if held else (6, 12, 18, 24)
    for i in range(1, hold+13):
        skid = skid_trial and i <= hold
        steer = side*(.5 if skid else .65) if i <= hold else 0.
        if held and 7 < i <= hold:
            steer = side*(.5 if kind == "favor" else 0. if kind == "neutral" else -.5)
        action = Action(acceleration=1., steer=steer, drift=skid)
        state = dynamics.predict(state, steer, True, False, skid, scale, dt, 32.,
                                  assume_bonus=2 if held and hold > 30 else False)
        backend.step({"ego": action}, render=False)
        frame = backend.step({"ego": action}, render=True)
        kart = frame["state"]["karts"][0]
        offroad += not kart["is_on_road"]
        if i in checkpoints:
            location = ego_xz(frame, 0)
            body = np.asarray(kart["front"])[[0, 2]]-location
            velocity = np.asarray(kart["velocity"])[[0, 2]]
            result[str(i)] = dict(
                predicted_speed=float(state.speed), native_speed=float(kart["speed"]),
                position_error_px=float(np.linalg.norm(state.xy-ref.project(location))),
                heading_error_deg=float(np.degrees(wrap(state.heading-np.arctan2(-body[1], body[0])))),
                course_error_deg=float(np.degrees(wrap(state.course-np.arctan2(-velocity[1], velocity[0])))),
                skid_factor=float(kart["skeed_factor"] or 0.),
                simulated_skid_age=state.skid_age, simulated_side=state.side,
            )
    return dict(visual_speed_m_s=speed, visual_scale=scale, offroad=offroad, samples=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", nargs="+", default=["ampfing", "lighthouse"])
    parser.add_argument("--karts", nargs="+", default=["amanda", "tux"])
    parser.add_argument("--seed", type=int, default=209)
    parser.add_argument("--maneuvers", nargs="+", help="Only run these maneuver names")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--d3-skid", action="store_true", help="Compare matched normal/skid motion and release")
    modes.add_argument("--d3-held-skid", action="store_true", help="Probe sustained skid, countersteer and release")
    args = parser.parse_args()
    detector = MarkerTemplates()
    rear = list(templates(Path("research_v4/kart_gallery/sin_fondo")))
    backend = PySTKBackend(RaceSettings())
    try:
        for track in args.tracks:
            for kart in args.karts:
                maneuvers = HOLD_MANEUVER if args.d3_held_skid else D3_MANEUVERS if args.d3_skid else MANEUVERS
                for ident in args.maneuvers or maneuvers:
                    if ident not in maneuvers:
                        parser.error(f"unknown maneuver: {ident}")
                    print(json.dumps(probe(backend, detector, rear, track, kart, args.seed, ident)),
                          flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
