"""Within-race visual memory of a successful traversal, indexed by route position."""
from math import cos, sin

import numpy as np


LAP_ROI = (slice(46, 59), slice(580, 610))
# The professor toolkit's digit font; the stage uses the 1/3–3/3 HUD.
_LAP_TOKENS = np.array([
    [0, 0x1e000, 0x1e000, 0x1f9e0fc, 0x3f8f0fc, 0x3c0f0fc, 0x1c0f0f0,
     0x3f078f0, 0x38078f0, 0x3c078f0, 0x3f038f0, 0xe00000, 0],
    [0, 0x3c000, 0x3c000, 0x3f3c0fc, 0x7f1e1fc, 0x781e1e0, 0x381e1e0,
     0x7e0f0e0, 0x700f0f0, 0x780f1f8, 0x7e071fc, 0x1c00000, 0],
    [0, 0x3c000, 0x3c000, 0x3f3c0fc, 0x7f1e1fc, 0x781e1e0, 0x381e0e0,
     0x7e0f1f8, 0x700f1c0, 0x780f1e0, 0x7e071f8, 0x1c00070, 0],
], np.uint32)
LAP_GLYPHS = (_LAP_TOKENS[..., None] >> np.arange(30) & 1).astype(bool)


def read_lap(rgb):
    if rgb.shape != (360, 640, 3):
        raise ValueError("Lap OCR requires 640×360 RGB")
    ink = rgb[LAP_ROI].min(2) >= 224
    # Match the numerator and slash as well as the total; reject background.
    errors = np.count_nonzero(ink != LAP_GLYPHS, axis=(1, 2))
    ranked = np.argsort(errors)
    a, b = ranked[:2]
    return int(a)+1 if errors[a] <= 10 and errors[b]-errors[a] >= 10 else None


class LapReader:
    """Require adjacent, repeated forward lap transitions."""

    def __init__(self):
        self.lap = 1
        self.votes = 0

    def update(self, read):
        self.votes = self.votes+1 if read == self.lap+1 else 0
        if self.votes == 2:
            self.lap += 1
            self.votes = 0
            return True
        return False


class RememberedLine:
    """Closed, regular polyline inferred from RGB; no replay of old inputs."""

    def __init__(self, points, pace):
        self.points = points
        self.pace = pace
        forward = np.roll(points, -2, axis=0)-np.roll(points, 2, axis=0)
        self.directions = forward / np.maximum(.001, np.linalg.norm(forward, axis=1))[:, None]
        self.cursor = None

    @classmethod
    def from_samples(cls, trace, ribbon, report=None):
        """Fit one closed loop. The report explains rejected candidates."""
        report = {} if report is None else report
        report.update(reason="", samples=len(trace), closure_px=None,
                      coverage=None, length_px=None, rotated=0)
        if len(trace) < 60:
            report["reason"] = "short"
            return None
        if any(q["gap"] for q in trace):
            report["reason"] = "gap"
            return None
        xy = np.array([q["xy"] for q in trace], dtype=float)
        if not np.all(np.isfinite(xy)):
            report["reason"] = "not_finite"
            return None
        speeds = np.array([q["speed_px_s"] if q["speed_px_s"] is not None else 4.4
                           for q in trace], dtype=float)
        # The recording starts when the straight pulse ends, which can be
        # before the start line. Drop that grid prefix so the remembered line
        # is one closed racing loop rather than a prefix plus a loop. Only
        # the first quarter is considered: the preceding samples near the
        # end are not the first pass over the line.
        head = max(6, len(xy)//4)
        tail = np.linalg.norm(xy[5:head]-xy[-1], axis=1)
        if len(tail) and tail.min() < 3.:
            j = int(np.argmin(tail))+5
            xy, speeds = xy[j:], speeds[j:]
            report["rotated"] = j
        closure = float(np.linalg.norm(xy[-1]-xy[0]))
        report["closure_px"] = closure
        if closure > 10:
            report["reason"] = "open"
            return None
        coverage = np.array([ribbon.outside_px(p) for p in xy])
        report["coverage"] = float(np.mean(coverage <= 2.0))
        report["coverage_p95_px"] = float(np.quantile(coverage, .95))
        if report["coverage"] < .95 or report["coverage_p95_px"] > 1.5:
            report["reason"] = "coverage"
            return None
        xy = np.vstack((xy, xy[0]))
        speeds = np.r_[speeds, speeds[0]]
        along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        unique = np.r_[True, np.diff(along) > .02]
        report["length_px"] = float(along[-1])
        if along[-1] < 90:
            report["reason"] = "short_loop"
            return None
        locations = np.arange(0., along[-1], 1.)
        points = np.column_stack([np.interp(locations, along[unique], col[unique]) for col in xy.T])
        # A short subpixel filter, constrained back to the observed corridor.
        # A broad kernel cuts the inside of curves and can leave the track.
        smooth = .60*points + .20*np.roll(points, -1, axis=0) + .20*np.roll(points, 1, axis=0)
        use = np.array([ribbon.outside_px(p) <= .5 for p in smooth])
        points[use] = smooth[use]
        pace = np.interp(locations, along[unique], speeds[unique])
        report["reason"] = "ok"
        return cls(points, pace)

    def preview(self, pos, heading, ribbon_path, length=30):
        """Lock to the nearby forward segment and reject branch disagreement."""
        forward = np.array([cos(heading), sin(heading)])
        n = len(self.points)
        ids = np.arange(n) if self.cursor is None else (self.cursor+np.arange(-3, 9)) % n
        distances = np.linalg.norm(self.points[ids]-pos, axis=1)
        direction = self.directions[ids] @ forward
        eligible = np.flatnonzero((distances <= 2.6) & (direction > .64))
        if not len(eligible):
            return None
        i = ids[eligible[np.argmin(distances[eligible]-.45*direction[eligible])]]
        indexes = (i + np.arange(length)) % n
        preview = self.points[indexes]
        # At overlap/crossings require agreement with the live branch first.
        front = preview[3:9]
        distance_to_branch = np.linalg.norm(front[:, None]-ribbon_path[None, :], axis=2).min(axis=1)
        if np.max(distance_to_branch) > 2.4:
            return None
        self.cursor = int(i)
        return preview, self.pace[indexes]
