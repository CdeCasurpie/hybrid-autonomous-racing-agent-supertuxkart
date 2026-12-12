"""Capture rear-view kart references from the real simulator."""
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np
from stk_agent.config import Participant

from .vec_env import make_backend


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    b = make_backend(True)
    tiles = []
    try:
        for kart in sorted(b.assets()["karts"]):
            settings = replace(b.settings, track="lighthouse", seed=42, num_karts=1, kart=kart)
            b.reset(settings, [Participant("view", 0, kind="bot", observe=True, kart=kart)])
            for _ in range(60):
                b.step({}, render=False)
            frame = b.step({}, render=True)["rgb"]["view"]
            crop = cv2.cvtColor(frame[125:315, 230:410], cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out / f"{kart}.png"), crop)
            tile = cv2.copyMakeBorder(crop, 0, 24, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(tile, kart, (4, 208), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
            tiles.append(tile)
    finally:
        b.close()
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out / "catalogo.png"),
                np.vstack([np.hstack(tiles[i:i+6]) for i in range(0, len(tiles), 6)]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
