"""I've Already Seen This: offline HUD retrieval, never used by the driver."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2 as cv
import numpy as np

from .minimap_map_fusion import MapFusion
from .minimap_map_observe import HUD_SHAPE, MapObserver
from .minimap_start import MarkerTemplates, X0, Y0
from .v3.track_geometry import DATA, load


def build(out, roots):
    out.mkdir(parents=True, exist_ok=False)
    entries, skipped = [], {}
    for root in roots:
        for quads in sorted(root.glob("*/quads.xml")):
            track = quads.parent.name
            try:
                geom = load(track, str(root))
                route = geom.route()
                if len(route) < 3 or route[0] not in geom.succ[route[-1]]:
                    raise ValueError("no closed main cycle")
                xz = geom.corners[..., [0, 2]]
                scale = 135 / np.ptp(xz, axis=(0, 1)).max()
                low = xz.min(axis=(0, 1))

                def project(points):
                    return (points-low)*[scale, -scale]+[7-X0, 353-Y0]

                road = np.zeros(HUD_SHAPE, np.uint8)
                polygons = project(xz)
                xml = ET.parse(quads).getroot()
                for poly, quad in zip(polygons, xml.iter("quad"), strict=True):
                    if quad.get("invisible", "false").lower() not in ("true", "y", "yes", "1"):
                        cv.fillConvexPoly(road, np.rint(poly).astype(np.int32), 1)
                if not road.any():
                    raise ValueError("empty visible ribbon")
                cycle = project(geom.back_mid[route][:, [0, 2]])
                file = f"{len(entries):04d}.npz"
                np.savez_compressed(out/file, mask=road, cycle=cycle)
                entries.append(dict(track=track, source=str(root), file=file))
            except (ValueError, OSError, IndexError, KeyError, ET.ParseError) as exc:
                skipped[str(quads)] = str(exc)
    manifest = dict(entries=entries, skipped=skipped)
    (out/"index.json").write_text(json.dumps(manifest, indent=2))
    return manifest


class Matcher:
    def __init__(self, catalog, exclude=()):
        rows = json.loads((catalog/"index.json").read_text())["entries"]
        self.entries = []
        for row in rows:
            if row["track"] in exclude:
                continue
            with np.load(catalog/row["file"]) as data:
                mask = data["mask"]
                near = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))) > 0
                self.entries.append((row, mask > 0, near, data["cycle"]))

    def match(self, road, nonroad, blocked):
        seen = road & ~blocked
        absent = nonroad & ~blocked & ~cv.dilate(seen.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        n = int(seen.sum())
        ranked = []
        for i, (row, mask, near, _) in enumerate(self.entries):
            precision = float((seen & near).sum()/max(1, n))
            coverage = float((seen & near).sum()/max(1, near.sum()))
            contradiction = float((mask & absent).sum()/max(1, mask.sum()))
            score = precision + .4*coverage - .5*contradiction
            ranked.append(dict(index=i, track=row["track"], score=score,
                               precision=precision, coverage=coverage))
        ranked.sort(key=lambda r: r["score"], reverse=True)
        best = ranked[0] if ranked else None
        margin = best["score"]-ranked[1]["score"] if len(ranked) > 1 else 0.
        accepted = (best is not None and n >= 120 and best["precision"] >= .88
                    and best["coverage"] >= .18 and margin >= .08)
        return dict(visible_pixels=n, accepted=best["track"] if accepted else None,
                    margin=margin, candidates=ranked[:3])

    def render(self, path, hud, fusion, result):
        ref = np.zeros_like(hud)
        candidates = result["candidates"]
        if candidates:
            _, mask, _, cycle = self.entries[candidates[0]["index"]]
            ref[mask] = (125, 125, 125)
            if result["accepted"] is not None:
                points = np.rint(cycle).astype(np.int32)
                cv.polylines(ref, [points], True, (80, 220, 80), 1)
                stride = max(1, len(points)//12)
                for i in range(0, len(points), stride):
                    cv.arrowedLine(ref, tuple(points[i]), tuple(points[(i+stride//2+1) % len(points)]),
                                   (80, 220, 80), 1, tipLength=.35)
        cv.imwrite(str(path), cv.resize(np.hstack((hud, fusion.palette(), ref)),
                                        None, fx=3, fy=3, interpolation=cv.INTER_NEAREST))


def replay(matcher, capture, out):
    fusion = MapFusion(MapObserver(MarkerTemplates(), traffic=True))
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    first = None
    with np.load(capture) as data:
        for i, (hud, time) in enumerate(zip(data["frames"], data["times"], strict=True)):
            fusion.observe(hud)
            result = matcher.match(fusion.road, fusion.nonroad, fusion.last_blocked)
            rows.append(dict(frame=i, time=float(time), **result))
            newly_accepted = first is None and result["accepted"] is not None
            if newly_accepted:
                first = rows[-1]
            if i % 10 == 0 or newly_accepted:
                matcher.render(out/f"{i:05d}.png", hud, fusion, result)
        expected = str(data["track"]) if "track" in data else None  # scoring only
    wrong = sum(r["accepted"] not in (None, expected) for r in rows) if expected else None
    (out/"report.json").write_text(json.dumps(dict(expected=expected, first=first, wrong_frames=wrong,
                                                  frames=rows), indent=2))
    return dict(expected=expected, first=first, wrong_frames=wrong, frames=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build")
    b.add_argument("--root", type=Path, action="append", help="Track roots, including unpacked add-ons")
    b.add_argument("--out", type=Path, required=True)
    r = commands.add_parser("replay")
    r.add_argument("--catalog", type=Path, required=True)
    r.add_argument("--capture", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args()
    if args.command == "build":
        manifest = build(args.out, args.root or [Path(DATA)])
        result = dict(entries=len(manifest["entries"]), skipped=manifest["skipped"])
    else:
        result = replay(Matcher(args.catalog, args.exclude), args.capture, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
