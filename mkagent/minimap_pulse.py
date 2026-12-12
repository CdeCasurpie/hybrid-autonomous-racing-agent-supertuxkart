"""One straight-throttle minimap calibration pulse; no blind tracking yet."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from stk_agent.backend import PySTKBackend
from stk_agent.config import Participant, RaceSettings
from stk_agent.types import Action

from .minimap_clock import read_timer_ms
from .minimap_start import SEARCH_FROM_SECONDS, X0, Y0, MarkerTemplates, crop_hud, scores, templates

PULSE_MS = 1500
GAS = 1.0


class StraightPulse:
    marker_edges = False

    def __init__(self, detector, name, marker, start_ms, policy_hz):
        self.detector, self.name = detector, name
        self.marker = marker
        self.start_ms = start_ms
        self.steps = 0
        self.max_steps = PULSE_MS * policy_hz // 1000
        if self.max_steps * 1000 != PULSE_MS * policy_hz:
            raise ValueError("The pulse must span an integer number of policy steps")
        self.points = [(0, *marker)]
        self.elapsed_ms = None
        self.reads = 0
        self.misses = 0
        self.done = False

    def observe(self, rgb, hud):
        """Process the observation after one applied decision."""
        self.steps += 1
        t = read_timer_ms(rgb)
        elapsed = None if t is None else t - self.start_ms
        nominal_ms = self.steps * PULSE_MS / self.max_steps
        # Reject OCR misreads; never extend throttle beyond the exact tick budget.
        self.elapsed_ms = elapsed if elapsed is not None and abs(elapsed - nominal_ms) <= 2 else None
        if self.elapsed_ms is not None:
            self.reads += 1
        cost = (self.detector.score(hud, self.name, edges=True) if self.marker_edges
                else self.detector.score(hud, self.name))
        half = self.detector.size // 2
        x, y = (v-half for v in self.marker)
        radius = min(11, 4 + self.misses)
        x0, x1 = max(0, x-radius), min(cost.shape[1], x+radius+1)
        y0, y1 = max(0, y-radius), min(cost.shape[0], y+radius+1)
        local = cost[y0:y1, x0:x1]
        iy, ix = np.unravel_index(local.argmin(), local.shape)
        if float(local[iy, ix]) <= 48:
            self.marker = (x0+int(ix)+half, y0+int(iy)+half)
            self.points.append((self.elapsed_ms if self.elapsed_ms is not None else nominal_ms,
                                *self.marker))
            self.misses = 0
        else:
            self.misses += 1
        self.done = self.steps >= self.max_steps or (
            self.elapsed_ms is not None and self.elapsed_ms >= PULSE_MS
        )
        return self.done

    def fit(self):
        """Fit a straight line to measured positions, not to the engine state."""
        if len(self.points) < 5:
            return None
        samples = np.asarray(self.points, np.float32)
        positions = samples[:, 1:]
        direction_delta = positions[-1] - positions[0]
        if np.linalg.norm(direction_delta) < 2:
            return None
        u = cv.fitLine(positions, cv.DIST_HUBER, 0, .01, .01).ravel()
        direction, center = u[:2], u[2:]
        if direction @ direction_delta < 0:
            direction = -direction
        longitudinal = (positions-center) @ direction
        cross = positions-center-longitudinal[:, None]*direction
        near_end = samples[:, 0] >= samples[-1, 0]-450
        t = samples[near_end, 0] / 1000
        q = longitudinal[near_end]
        slope = float(((t-t.mean()) @ (q-q.mean())) / max(1e-6, (t-t.mean()) @ (t-t.mean())))
        return dict(
            line_start=center+longitudinal[0]*direction,
            line_end=center+longitudinal[-1]*direction,
            distance_px=float(longitudinal[-1]-longitudinal[0]),
            velocity_px_s=direction * max(0, slope),
            speed_px_s=max(0, slope),
            bearing_deg=float(np.degrees(np.arctan2(-direction[1], direction[0]))),
            cross_rmse_px=float(np.sqrt(np.mean(np.sum(cross**2, axis=1)))),
        )


def ego_xz(snap, slot):
    """Lab reference only; not part of visual localization or control."""
    ego = next(k for k in snap["state"]["karts"] if k["id"] == slot)
    return np.asarray(ego["location"], dtype=float)[[0, 2]]


def calibration_result(pulse, start_xz, end_xz):
    fit = pulse.fit()
    distance = float(np.linalg.norm(end_xz - start_xz))
    valid = pulse.elapsed_ms is not None and abs(pulse.elapsed_ms - PULSE_MS) <= 1
    scale = (fit["distance_px"] / distance
             if valid and fit and distance > 0 and not pulse.misses else None)
    return dict(
        ocr_start_ms=pulse.start_ms, ocr_elapsed_ms=pulse.elapsed_ms,
        ocr_confirmed=valid, ocr_reads=pulse.reads, steps=pulse.steps,
        tracked_steps=len(pulse.points)-1, end_marker_age_steps=pulse.misses,
        start_rgb_px=[pulse.points[0][1]+X0, pulse.points[0][2]+Y0],
        end_rgb_px=None if pulse.misses else [pulse.marker[0]+X0, pulse.marker[1]+Y0],
        native_horizontal_m=distance, measured_px_per_m=scale,
        **({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in fit.items()} if fit else {}),
    )


def startup_vote(frame, rear):
    return min((float(v[0, 0]), name)
               for name, v in scores(frame[125:315, 230:410], rear))[1]


def observe_start(rgb, tick, detector, rear, names, history, *, early=False):
    """Acquisition uses the RGB timer, rear view and stationary icon only."""
    frame = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
    hud = crop_hud(frame)
    previous = max(set(names), key=lambda k: (names.count(k), k)) if names else None
    if (0 if early else 15) <= tick < 45 and tick % 3 == 0:
        names.append(startup_vote(frame, rear))
    name = max(set(names), key=lambda k: (names.count(k), k)) if names else None
    if not name or tick % 3:
        return hud, name, None, None
    if early:
        if name != previous:
            history.clear()
        if names.count(name) < 3 or names.count(name)*2 <= len(names):
            return hud, name, None, None
        history.append(detector.score(hud, name, edges=True))
        marker, _ = detector.locate(history)
        return hud, name, marker, read_timer_ms(rgb)
    ms = read_timer_ms(rgb)
    if ms is None or ms < SEARCH_FROM_SECONDS * 1000:
        return hud, name, None, None
    history.append(detector.score(hud, name))
    marker, _ = detector.locate(history)
    return hud, name, marker, ms


def bench(track, kart, backend, detector, rear):
    settings = RaceSettings(track=track, kart=kart, num_karts=1, seed=42)
    backend.reset(settings, [Participant("ego", 0, kart=kart)])
    names, history = [], []
    pulse = None
    for tick in range(450):
        action = Action(acceleration=GAS) if pulse else Action()
        backend.step({"ego": action}, render=False)
        snap = backend.step({"ego": action}, render=True)
        rgb = snap["rgb"]["ego"]
        if pulse:
            hud = crop_hud(cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
            if pulse.observe(rgb, hud):
                return dict(track=track, expected=kart, name=pulse.name,
                            native_elapsed_ms=1000*(snap["state"]["time"]-native_start),
                            **calibration_result(pulse, start, ego_xz(snap, 0)))
        else:
            _, name, marker, ms = observe_start(rgb, tick, detector, rear, names, history)
            history = history[-5:]
            if marker is not None:
                start, native_start = ego_xz(snap, 0), snap["state"]["time"]
                pulse = StraightPulse(detector, name, marker, ms, settings.policy_hz)
    return dict(track=track, error="No completed pulse")


def main():
    from .minimap_validate import Reference

    p = argparse.ArgumentParser()
    p.add_argument("--tracks", nargs="+", default=["ampfing", "lighthouse", "zengarden"])
    p.add_argument("--kart", default="amanda")
    args = p.parse_args()
    detector = MarkerTemplates()
    if args.kart not in detector.templates:
        p.error(f"unknown kart: {args.kart}")
    rear = list(templates(Path("research_v4/kart_gallery/sin_fondo")))
    backend = PySTKBackend(RaceSettings())
    try:
        for track in args.tracks:
            result = bench(track, args.kart, backend, detector, rear)
            reference = Reference(track).scale
            result["reference_px_per_m"] = reference
            measured = result.get("measured_px_per_m")
            result["scale_error_pct"] = None if measured is None else 100 * (measured/reference-1)
            print(json.dumps(result), flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
