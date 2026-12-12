"""Validate RGB startup on fixed races. Native geometry is used only to score."""
import argparse
from collections import deque
from dataclasses import replace
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2 as cv
import numpy as np
from stk_agent.backend import PySTKBackend
from stk_agent.config import Participant, RaceSettings
from stk_agent.types import Action

from .bench_difficulty import settings_with_difficulty
from .minimap_start import (
    SEARCH_FROM_SECONDS, X0, Y0, MarkerTemplates, crop_hud, scores, templates, track_mask,
)
from .v3.track_geometry import DATA, load

TRACKS = ("ampfing", "lighthouse", "zengarden", "fortmagma", "olivermath", "snowmountain")


class Reference:
    """Reproduce the native XZ projection independently of the pixels."""

    def __init__(self, track):
        geom = load(track)
        xz = geom.corners[..., [0, 2]]
        self.low = xz.min(axis=(0, 1))
        self.scale = 135 / np.ptp(xz, axis=(0, 1)).max()
        quads = ET.parse(Path(DATA) / track / "quads.xml").getroot().iter("quad")
        self.polygons = self.project(xz)
        self.visible = np.array([q.get("invisible", "false") not in ("true", "Y", "yes", "1")
                                 for q in quads])
        self.center_start = self.project(geom.back_mid[:, [0, 2]])
        self.center_end = self.project(geom.front_mid[:, [0, 2]])

    def project(self, xz):
        return (np.asarray(xz) - self.low) * [self.scale, -self.scale] + [7-X0, 353-Y0]

    def metrics(self, mask, locations):
        shape = mask.shape
        road, center, occ = [np.zeros(shape, np.uint8) for _ in range(3)]
        for i in np.flatnonzero(self.visible):
            cv.fillConvexPoly(road, np.rint(self.polygons[i]).astype(np.int32), 1)
            a, b = np.rint([self.center_start[i], self.center_end[i]]).astype(int)
            cv.line(center, tuple(a), tuple(b), 1)
        for loc in locations:
            p = np.rint(self.project(np.asarray(loc)[[0, 2]])).astype(int)
            cv.circle(occ, tuple(p), 9, 1, -1)
        # Native rasterization and line width are not part of the RGB algorithm.
        # Score proximity to geometry, not exact alpha or thickness.
        kernel = np.ones((7, 7), np.uint8)
        visible_center = (center != 0) & (occ == 0)
        predicted = (mask != 0) & (occ == 0)
        near_mask = cv.dilate(mask, kernel) != 0
        near_road = cv.dilate(road, kernel) != 0
        return dict(
            ribbon_precision=round(float(np.count_nonzero(predicted & near_road)
                                         / max(1, np.count_nonzero(predicted))), 3),
            center_coverage=round(float(np.count_nonzero(visible_center & near_mask)
                                        / max(1, np.count_nonzero(visible_center))), 3),
        )


def probe(backend, settings, kart, slot, rear, icons, ref, max_wait=15):
    result = backend.reset(settings, [Participant("ego", slot, kart=kart)])
    initial = next(k for k in result["snapshot"]["state"]["karts"] if k["id"] == slot)
    race_start = None
    history, samples, names = [], deque(maxlen=48), []
    marker, quality, first_seen = None, None, None
    name = None
    # The deadline bounds the benchmark, not the live detector.
    max_frames = round(max_wait * settings.policy_hz)
    for tick in range(max_frames + 15 * settings.policy_hz + 1):
        backend.step({"ego": Action()}, render=False)
        render = tick % 3 == 0 or (race_start is not None and
                                   (tick-race_start) % 3 == 0)
        snap = backend.step({"ego": Action()}, render=render)
        state = snap["state"]
        if race_start is None and state["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"):
            race_start = tick
        elapsed = 0 if race_start is None else tick-race_start
        if not render:
            continue
        rgb = snap["rgb"]["ego"]
        assert rgb.shape == (360, 640, 3)
        frame = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        hud = crop_hud(frame)
        if 15 <= tick < 45 and tick % 3 == 0:
            names.append(min((float(v[0, 0]), k)
                             for k, v in scores(frame[125:315, 230:410], rear))[1])
            name = max(set(names), key=lambda k: (names.count(k), k))
        if tick % 6 == 0:
            samples.append(hud.copy())
        since = elapsed - SEARCH_FROM_SECONDS * settings.policy_hz
        if name and since >= 0 and since % 3 == 0:
            history.append(icons.score(hud, name))
            marker, quality = icons.locate(history[-12:])
            if marker and first_seen is None:
                first_seen = elapsed/settings.policy_hz
        if marker is not None or elapsed >= max_frames or not snap["running"]:
            break
    ego = next(k for k in state["karts"] if k["id"] == slot)
    location = np.asarray(ego["location"])[[0, 2]]
    target = ref.project(location)
    mask = track_mask(samples, marker)
    return dict(
        track=settings.track, seed=settings.seed, slot=slot, karts=settings.num_karts,
        expected_kart=kart, kart=name, marker=marker, reference=target.round(2).tolist(),
        error_px=None if marker is None else round(float(np.linalg.norm(marker-target)), 3),
        first_seen_s=first_seen, rmse=None if quality is None else round(quality, 2),
        stopped_s=elapsed/settings.policy_hz,
        displacement_m=round(float(np.linalg.norm(location-np.asarray(initial["location"])[[0, 2]])), 3),
        **ref.metrics(mask, [k["location"] for k in state["karts"]]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", nargs="+", choices=TRACKS, default=TRACKS)
    p.add_argument("--slots", nargs="+", type=int, choices=(0, 3, 7), default=(0, 3, 7))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--traffic-only", action="store_true")
    mode.add_argument("--solo", action="store_true")
    p.add_argument("--kart", help="Override the selected kart in each race")
    p.add_argument("--max-wait", type=float, default=15, help="Benchmark time limit after GO (seconds)")
    args = p.parse_args()
    root = Path("research_v4/kart_gallery")
    rear = list(templates(root / "sin_fondo"))
    icons = MarkerTemplates()
    karts = list(icons.templates)
    assert len(karts) == 18
    if args.kart is not None and args.kart not in karts:
        p.error(f"unknown kart: {args.kart}")
    backend = PySTKBackend(RaceSettings())
    try:
        for track in args.tracks:
            i = TRACKS.index(track)
            ref = Reference(track)
            for j, (count, slot) in enumerate(((1, 0), (8, 7), (8, 3), (8, 0))):
                if (slot not in args.slots or (args.traffic_only and count == 1)
                        or (args.solo and count != 1)):
                    continue
                kart = args.kart or karts[(i*3+j) % len(karts)]
                s = settings_with_difficulty(
                    backend.settings, 3, track=track, kart=kart, num_karts=count,
                    seed=6021+i*13+j,
                )
                print(json.dumps(probe(backend, s, kart, slot, rear, icons, ref, args.max_wait)), flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
