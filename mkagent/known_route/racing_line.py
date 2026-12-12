"""Offline periodic minimum-bending line inside directed driveline sections."""
import numpy as np


def build_line(quads, spacing=3.5):
    """Return (normalized center station, target XZ, diagnostics).

    `quads` are ordered by native successors, never by proximity in XZ.
    Bounds are deliberately narrower than the XML driveline footprint.
    """
    corners = np.asarray(quads, dtype=float)[..., [0, 2]]
    left, right = corners[:, 0], corners[:, 1]
    mid = (left+right)/2
    length = np.linalg.norm(np.roll(mid, -1, axis=0)-mid, axis=1)
    if np.any(length < .02):
        raise ValueError("degenerate directed cross sections")
    s = np.r_[0., np.cumsum(length)]
    n = max(12, int(np.ceil(s[-1]/spacing)))
    station = np.arange(n)*s[-1]/n

    def sample(points):
        return np.column_stack([np.interp(station, s, np.r_[p, p[0]]) for p in points.T])

    center = sample(mid)
    cross = sample(right)-sample(left)
    width = np.linalg.norm(cross, axis=1)
    normal = cross/np.maximum(width[:, None], 1e-6)
    margin = np.maximum(0., np.minimum(.32*width, .5*width-1.25))
    # Keep the grid/finish reference centered while the startup filter settles.
    grid = np.minimum(station, s[-1]-station)
    margin *= np.clip((grid-8.)/14., 0., 1.)

    def difference(x):
        return np.roll(x, 1, axis=0)+np.roll(x, -1, axis=0)-2*x

    # Projected gradient for a convex quadratic. The step is below the
    # inverse spectral bound of D2.T @ D2, even with varying cross directions.
    offset = look = np.zeros(n)
    momentum = 1.
    for _ in range(650):
        line = center+look[:, None]*normal
        gradient = (difference(difference(line))*normal).sum(1)+.004*look
        nxt = np.clip(look-.058*gradient, -margin, margin)
        new_momentum = (1.+np.sqrt(1.+4.*momentum**2))/2.
        look = nxt+(momentum-1.)/new_momentum*(nxt-offset)
        offset, momentum = nxt, new_momentum
    line = center+offset[:, None]*normal
    return station/s[-1], line, dict(
        center_bend=float(np.square(difference(center)).sum()),
        line_bend=float(np.square(difference(line)).sum()),
        max_offset_m=float(np.max(abs(offset))),
        center_length_m=float(s[-1]),
    )
