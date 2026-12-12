"""Directed visual route tracking; no native sector identifiers."""
from dataclasses import dataclass
from math import atan2

import numpy as np

from .minimap_world import wrap


@dataclass
class RoutePreview:
    xy: np.ndarray
    s: np.ndarray
    curvature: np.ndarray
    end: str
    sector: str
    curve_end: int


class VisualTrackGraph:
    """Use the cached ribbon adjacency, with a persistent directed edge cursor."""

    def __init__(self, ribbon):
        self.ribbon = ribbon
        self.previous = None

    def cursor_order(self, path, pos):
        if not path or any(p not in self.ribbon.edges for p in path):
            return {}
        return {p: i for i, p in enumerate(path)}

    def choose_arm(self, path, options, visited):
        if not options or (len(options) > 1 and options[0][0]-options[1][0] < .22):
            return None
        return options[0]

    def preview(self, pos, course, horizon):
        ribbon = self.ribbon
        if not len(ribbon.pixels):
            return None
        forward = np.array([np.cos(course), np.sin(course)])
        near = np.linalg.norm(ribbon.pixels-pos, axis=1)
        old = self.previous
        order = self.cursor_order(old, pos)
        if not order:
            old = None
        seeds = []
        for i in np.flatnonzero(near <= 4.):
            node = tuple(ribbon.pixels[i])
            if old and node not in order:
                continue
            for nxt, direction, _ in ribbon.edges[node]:
                if old and order.get(nxt) != order[node]+1:
                    continue
                alignment = direction @ forward
                if alignment > -.15:
                    seeds.append((near[i] - .9*alignment, node, nxt))
        if not seeds:
            if old and min(np.linalg.norm(np.asarray(old)-pos, axis=1)) > 4.:
                self.previous = None
            return None
        _, node, nxt = min(seeds)
        path = [node, nxt]
        visited = set(path)
        length = np.linalg.norm(np.subtract(nxt, node))
        end = "horizon"
        while length < horizon:
            direction = np.subtract(path[-1], path[-2])
            direction = direction / np.linalg.norm(direction)
            options = sorted(((float(unit @ direction), point, step)
                              for point, unit, step in ribbon.edges[path[-1]]
                              if point not in visited and unit @ direction >= -.05), reverse=True)
            chosen = self.choose_arm(path, options, visited)
            if chosen is None:
                end = "unknown" if not options else "junction"
                break
            _, point, step = chosen
            path.append(point)
            visited.add(point)
            length += step
        if length < 3.:
            self.previous = None
            return None
        self.previous = path
        xy = np.asarray(path, dtype=float)
        smooth = xy.copy()
        for _ in range(2):
            smooth[1:-1] = .25*(xy[:-2] + 2*xy[1:-1] + xy[2:])
            xy = smooth.copy()
        lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        s = np.arange(0., lengths[-1]+.001, 1.)
        xy = np.column_stack([np.interp(s, lengths, col) for col in xy.T])
        k = np.zeros(len(s))
        if len(s) >= 7:
            a, b = xy[3:-3]-xy[:-6], xy[6:]-xy[3:-3]
            k[3:-3] = np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))/3
            k[:3], k[-3:] = k[3], k[-4]
        significant = np.flatnonzero(abs(k[:8]) >= .045)
        if not len(significant):
            return RoutePreview(xy, s, k, end, "recta", 0)
        start = significant[0]
        side = np.sign(k[start])
        stop = start+1
        while stop < len(k) and side*k[stop] >= .025:
            stop += 1
        bend = wrap(atan2(*(xy[min(stop, len(s)-1)]-xy[start])[::-1])-course)
        sector = ("derecha" if side > 0 else "izquierda") if abs(bend) > .08 else "recta"
        return RoutePreview(xy, s, k, end, sector, stop)
