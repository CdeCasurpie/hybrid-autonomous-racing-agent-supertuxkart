"""Offline diagnostic on live toolkit RGB, without recording frames."""
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
from stk_agent.config import Participant
from stk_agent.types import Action

from stk_minimap_pixels_v3 import MapSegmenter
from .vec_env import make_backend


def templates(directory, size=None):
    for path in sorted(directory.glob("*.png")):
        im = cv.imread(str(path), cv.IMREAD_UNCHANGED)
        if size:
            im = cv.resize(im, (size, size), interpolation=cv.INTER_AREA)
        mask = im[..., 3] >= 220 if im.shape[2] == 4 else np.ones(im.shape[:2], bool)
        yield path.stem, im[..., :3].copy(), mask.astype(np.uint8)


def scores(image, refs):
    for name, template, mask in refs:
        score = cv.matchTemplate(image, template, cv.TM_SQDIFF, mask=mask)
        yield name, score / max(1, mask.sum() * 3)


def main():
    root = Path("research_v4/kart_gallery")
    rear = list(templates(root / "sin_fondo"))
    icons = list(templates(root / "iconos_minimapa", 14))
    b = make_backend(True)
    try:
        for track, kart, count in (
            ("lighthouse", "amanda", 1), ("ampfing", "tux", 1),
            ("lighthouse", "amanda", 8), ("ampfing", "tux", 8),
        ):
            s = replace(b.settings, track=track, kart=kart, num_karts=count, seed=42)
            b.reset(s, [Participant("ego", count-1, kart=kart)])
            maps, guesses = [], []
            segment = MapSegmenter((135, 135))
            for tick in range(600):
                snap = b.step({"ego": Action(acceleration=.25 if tick >= 420 else 0.)},
                              render=tick % 6 == 0)
                if tick % 6:
                    continue
                rgb = snap["rgb"]["ego"]
                assert rgb.shape == (360, 640, 3)
                frame = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
                hud = frame[218:353, 7:142]
                segment.add(hud, None, tick/60, 2.)
                if 60 <= tick <= 120:
                    guesses.append(sorted((float(v[0, 0]), n)
                                          for n, v in scores(frame[125:315, 230:410], rear))[:3])
                if 330 <= tick < 420:
                    maps.append(hud.copy())
            rank = sorted((np.median([next((j for j, (_, k) in enumerate(g) if k == n), 3)
                                     for g in guesses]), n) for n, _, _ in rear)
            top = [n for _, n in rank[:3]]
            # Median score at a fixed pixel favors markers remaining stationary.
            matches = []
            for ref in icons:
                if ref[0] not in top:
                    continue
                costs = np.median([next(scores(m, [ref]))[1] for m in maps], axis=0)
                y, x = np.unravel_index(costs.argmin(), costs.shape)
                matches.append((round(float(costs[y, x])), ref[0], (x + 14, y + 225)))
            print(track, count, "expected", kart, "rear", top, "marker", sorted(matches),
                  "track_mask_pixels", np.count_nonzero(segment.mask), flush=True)
    finally:
        b.close()


if __name__ == "__main__":
    main()
