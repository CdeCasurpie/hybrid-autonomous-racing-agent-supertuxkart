"""Capture matched HUDs, audit map evidence, and replay captures offline."""
import argparse
from collections import deque
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from stk_agent.backend import PySTKBackend
from stk_agent.config import Participant, RaceSettings
from stk_agent.types import Action

from .bench_difficulty import settings_with_difficulty
from .minimap_d3 import VisualD3Agent
from .minimap_lap import LapRibbon
from .minimap_map_fusion import MapFusion
from .minimap_map_observe import MapObserver
from .minimap_start import MarkerTemplates, crop_hud, track_evidence
from .minimap_topology import ObservedRibbon
from .minimap_validate import Reference, TRACKS


def geometry_metrics(ref, ribbon, locations):
    road = np.zeros_like(ribbon.mask)
    actual_hidden = np.zeros_like(road)
    for i in np.flatnonzero(ref.visible):
        cv.fillConvexPoly(road, np.rint(ref.polygons[i]).astype(np.int32), 1)
    for location in locations:
        point = ref.project(np.asarray(location)[[0, 2]])
        cv.circle(actual_hidden, tuple(np.rint(point).astype(int)), 8, 1, -1)
    seen = actual_hidden == 0
    predicted = ribbon.mask.astype(bool)
    near = cv.dilate(road, np.ones((3, 3), np.uint8)) != 0
    tolerant = cv.dilate(ribbon.mask, np.ones((3, 3), np.uint8)) != 0
    return {
        **ref.metrics(ribbon.mask, locations),
        "pixels": int(predicted.sum()),
        "far_pixels_1px": int((predicted & ~near & seen).sum()),
        "uncovered_pixels_1px": int(((road != 0) & ~tolerant & seen).sum()),
        "endpoints": sum(len(edges) == 1 for edges in ribbon.edges.values()),
        "junctions": sum(len(edges) > 2 for edges in ribbon.edges.values()),
    }


def audit(frames, times, locations, markers, track, bots, detector, out=None):
    fusion = MapFusion(MapObserver(detector, traffic=bool(bots)))
    new = ObservedRibbon(fusion)
    ref = Reference(track)
    marks = iter((0., 2., 5., 10., 20.))
    next_mark = next(marks)
    initial = deque(maxlen=48)
    old = None
    for hud, t, loc, marker in zip(frames, times, locations, markers):
        new.add(hud, marker)
        if old is None:
            initial.append(hud)
            mask = None
            if t >= next_mark or t >= 1.4:
                binary = (track_evidence(initial) >= 13).astype(np.uint8)
                if marker is not None:
                    cv.circle(binary, tuple(np.rint(marker).astype(int)), 7, 0, -1)
                _, labels, components, _ = cv.connectedComponentsWithStats(binary)
                keep = components[:, cv.CC_STAT_AREA] >= 16
                keep[0] = False
                mask = keep[labels].astype(np.uint8)
            if t >= 1.4:
                old = LapRibbon(mask)
        elif marker is not None:
            old.add(hud, marker)
        if t < next_mark:
            continue
        legacy = old if old is not None else LapRibbon(mask)
        row = dict(track=track, bots=bots, time=round(float(t), 2),
                   legacy=geometry_metrics(ref, legacy, loc),
                   observed=geometry_metrics(ref, new, loc),
                   added=fusion.added, removed=fusion.removed)
        print(json.dumps(row), flush=True)
        if out:
            panels = np.hstack((hud, np.repeat((legacy.mask*255)[..., None], 3, axis=2),
                                fusion.palette()[..., ::-1]))
            cv.imwrite(str(out / f"{track}-{bots}-{round(float(t)*10):04d}.png"),
                       cv.resize(panels, None, fx=2, fy=2, interpolation=cv.INTER_NEAREST))
        next_mark = next(marks, float("inf"))


def capture(backend, track, bots, kart, seed, seconds):
    settings = settings_with_difficulty(
        RaceSettings(track=track, num_karts=bots+1, kart=kart, laps=1, seed=seed), 3)
    backend.reset(settings, [Participant("ego", bots, kart=kart)])
    policy = VisualD3Agent({})
    rows = []
    action = Action()
    try:
        for tick in range(int((seconds+12)*settings.policy_hz)):
            backend.step({"ego": action}, render=False)
            snap = backend.step({"ego": action}, render=True)
            rgb = snap["rgb"]["ego"]
            action = Action(**policy.act(rgb))
            if tick % 6 == 0:
                state = snap["state"]
                time = float(state["time"]) if state["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE") else -1.
                marker = policy.drive.motion.sensor if policy.drive else policy.pulse.marker if policy.pulse else None
                rows.append((cv.cvtColor(crop_hud(rgb), cv.COLOR_RGB2BGR), time,
                             [k["location"] for k in state["karts"]],
                             [np.nan, np.nan] if marker is None else marker))
                if time >= seconds:
                    break
            if not snap["running"]:
                break
    finally:
        policy.close()
    return [np.asarray(col) for col in zip(*rows)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", nargs="+", default=TRACKS, help="Installed race track IDs")
    p.add_argument("--bots", nargs="+", type=int, choices=range(8), default=[0, 7])
    p.add_argument("--seed", type=int, default=187)
    p.add_argument("--kart", default="amanda")
    p.add_argument("--seconds", type=float, default=10.3)
    p.add_argument("--out", type=Path, help="Optional new output directory for screenshots and replay data")
    p.add_argument("--replay", type=Path, help="Replay one saved .npz without starting the game")
    a = p.parse_args()
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
    detector = MarkerTemplates()

    def score(data, track, bots):
        frames, times, locations, markers = data
        audit(frames, times, locations, [row if np.isfinite(row).all() else None for row in markers],
              track, bots, detector, a.out)

    if a.replay:
        with np.load(a.replay) as f:
            score([f[k] for k in ("frames", "times", "locations", "markers")],
                  str(f["track"]), int(f["bots"]))
        return
    backend = PySTKBackend(RaceSettings())
    try:
        for track in a.tracks:
            for bots in a.bots:
                data = capture(backend, track, bots, a.kart, a.seed, a.seconds)
                if a.out:
                    np.savez_compressed(a.out / f"{track}-{bots}.npz", track=track, bots=bots,
                                        frames=data[0], times=data[1], locations=data[2], markers=data[3])
                score(data, track, bots)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
