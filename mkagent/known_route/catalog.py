"""Offline catalog construction and RGB-only HUD registration."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from ..minimap_map_observe import HUD_SHAPE


def validate(mask, cycle):
    if mask.shape != HUD_SHAPE or not np.isin(mask, [0, 1]).all() or not mask.any():
        raise ValueError("expected a nonempty binary HUD mask")
    if (cycle.ndim != 2 or cycle.shape[1] != 2 or len(cycle) < 3
            or not np.isfinite(cycle).all()):
        raise ValueError("expected at least three finite XY vertices")
    if np.any(cycle < 0) or np.any(cycle >= np.asarray(HUD_SHAPE[::-1])):
        raise ValueError("route vertices outside HUD crop")
    if np.any(np.linalg.norm(np.roll(cycle, -1, axis=0)-cycle, axis=1) < .01):
        raise ValueError("duplicate consecutive vertices (closure is implicit)")


@dataclass
class Registration:
    track: str
    cycle: np.ndarray
    matrix: np.ndarray
    score: float
    margin: float
    px_per_m: float | None = None
    ribbon: np.ndarray | None = None
    racing_line: tuple[np.ndarray, np.ndarray] | None = None


class Catalog:
    def __init__(self, path):
        path = Path(path)
        self.entries = []
        tracks = set()
        for row in json.loads((path/"index.json").read_text())["entries"]:
            name = row["track"]
            if name in tracks:
                raise ValueError(f"duplicate reference for {name}")
            tracks.add(name)
            with np.load(path/row["file"], allow_pickle=False) as data:
                mask, cycle = data["mask"], data["cycle"].astype(float)
                line = (data["line_station"], data["line_xy"]) if "line_xy" in data else None
            validate(mask, cycle)
            if line is not None:
                t, xy = line
                if (len(t) < 3 or xy.shape != (len(t), 2) or t[0] != 0 or t[-1] >= 1
                        or not np.isfinite(t).all() or not np.isfinite(xy).all()
                        or not np.all(np.diff(t) > 0)):
                    raise ValueError(f"invalid racing line for {name}")
            metric = row.get("reference_px_per_m")
            if metric is not None and (not np.isfinite(metric) or metric <= 0.):
                raise ValueError(f"invalid reference scale for {name}")
            self.entries.append((name, mask.astype(bool), cycle, metric, line))

    def match(self, road, nonroad, blocked):
        seen = road & ~blocked
        if seen.sum() < 120:
            return None
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        near = cv.dilate(seen.astype(np.uint8), kernel).astype(bool)
        absent = nonroad & ~blocked & ~near
        h, w = seen.shape
        ranks = []
        for track, mask, cycle, metric, line in self.entries:
            estimates = []
            # Coarse search around the verified toolkit projection, not an
            # unconstrained fit that could make the wrong map look plausible.
            for scale in (1., .97, 1.03):
                for dx in (0, -2, 2):
                    for dy in (0, -2, 2):
                        tx, ty = dx+(1-scale)*w/2, dy+(1-scale)*h/2
                        mat = np.array([[scale, 0., tx], [0., scale, ty]])
                        ref = cv.warpAffine(mask.astype(np.uint8), mat, (w, h),
                                            flags=cv.INTER_NEAREST).astype(bool)
                        if not ref.any():
                            continue
                        near_ref = cv.dilate(ref.astype(np.uint8), kernel).astype(bool)
                        precision = (seen & near_ref).sum()/seen.sum()
                        coverage = (ref & near).sum()/ref.sum()
                        contradiction = (ref & absent).sum()/ref.sum()
                        score = precision+.4*coverage-.65*contradiction
                        estimates.append((score, precision, coverage, mat))
            if estimates:
                score, precision, coverage, mat = max(estimates, key=lambda item: item[0])
                ranks.append((score, precision, coverage, track, cycle, mat, metric, mask, line))
        ranks.sort(key=lambda item: item[0], reverse=True)
        if not ranks:
            return None
        score, precision, coverage, track, cycle, mat, metric, mask, line = ranks[0]
        margin = score-(ranks[1][0] if len(ranks) > 1 else 0.)
        if precision < .90 or coverage < .40 or score < 1.02 or margin < .08:
            return None
        ribbon = cv.warpAffine(mask.astype(np.uint8), mat, (w, h), flags=cv.INTER_NEAREST)
        if line is not None:
            line = line[0], line[1] @ mat[:, :2].T+mat[:, 2]
        return Registration(track, cycle @ mat[:, :2].T+mat[:, 2], mat, score, margin,
                            metric*float(mat[0, 0]) if metric is not None else None, ribbon, line)


def build(out, roots, manual, tracks=None):
    # Native XML importing stays on this offline path.
    from ..minimap_seen_lab import build as build_native
    from ..minimap_start import X0, Y0
    from ..v3.track_geometry import DATA, load
    from .racing_line import build_line

    manifest = build_native(out, roots or [Path(DATA)])
    overrides = json.loads(manual.read_text()) if manual else {}
    if tracks:
        manifest["entries"] = [row for row in manifest["entries"] if row["track"] in tracks]
        overrides = {name: value for name, value in overrides.items() if name in tracks}
    existing = {row["track"] for row in manifest["entries"]}
    for i, name in enumerate(sorted(overrides.keys()-existing)):
        manifest["entries"].append(dict(track=name, file=f"manual-{i:04d}.npz"))
    if tracks and (missing := set(tracks)-existing-overrides.keys()):
        raise ValueError(f"missing selected tracks: {sorted(missing)}")
    for row in manifest["entries"]:
        path = out/row["file"]
        extra = {}
        if row["track"] in overrides:
            override = overrides[row["track"]]
            if isinstance(override, dict):
                raw = cv.imread(str(manual.parent/override["mask"]), cv.IMREAD_GRAYSCALE)
                if raw is None:
                    raise ValueError(f"missing mask for {row['track']}")
                mask, cycle = (raw != 0).astype(np.uint8), override["cycle"]
            else:
                if not path.exists():
                    raise ValueError(f"manual route for {row['track']} needs a reference mask")
                with np.load(path, allow_pickle=False) as data:
                    mask = data["mask"]
                cycle = override
            cycle = np.asarray(cycle, dtype=float)
            row["route_source"] = "manual"
        else:
            with np.load(path, allow_pickle=False) as data:
                mask, cycle = data["mask"], data["cycle"]
            row["route_source"] = "native-main-cycle"
            geom = load(row["track"], row["source"])
            # Same units and HUD display width as the reference mask builder.
            xz = geom.corners[..., [0, 2]]
            extent = np.ptp(xz, axis=(0, 1)).max()
            scale = row["reference_px_per_m"] = float(135/extent)
            try:
                station, line, stats = build_line(geom.corners[geom.route()])
            except ValueError as exc:
                row["racing_line_skipped"] = str(exc)
            else:
                extra = dict(line_station=station,
                             line_xy=(line-xz.min(axis=(0, 1)))*[scale, -scale]+[7-X0, 353-Y0])
                row["racing_line"] = stats
        validate(mask, cycle)
        np.savez_compressed(path, mask=mask, cycle=cycle, **extra)
    manifest["version"] = 1
    (out/"index.json").write_text(json.dumps(manifest, indent=2))
    Catalog(out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, action="append")
    parser.add_argument("--manual", type=Path, help="JSON: track -> ordered HUD-crop XY vertices")
    parser.add_argument("--tracks", nargs="+", help="Only include these track IDs")
    args = parser.parse_args()
    result = build(args.out, args.root, args.manual, args.tracks)
    print(json.dumps(dict(entries=len(result["entries"]), skipped=result["skipped"]), indent=2))
