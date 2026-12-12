"""Visual corridor evidence and conservative closing-speed checks."""
from dataclasses import dataclass
from math import cos, sin

import numpy as np


@dataclass
class Tracklet:
    xy: np.ndarray
    velocity: np.ndarray
    tick: int
    hits: int


class VisualCorridor:
    """Track only high-confidence, nearby rival icons; absence is not clearance."""

    def __init__(self, ribbon, detector, ego_name, dt, traffic=False):
        self.ribbon = ribbon
        self.detector = detector
        self.ego_name = ego_name
        self.dt = dt
        self.traffic = traffic
        self.tracks = {}
        self.tick = 0

    def outside_px(self, point):
        return self.ribbon.outside_px(point)

    def observe(self, hud, ego):
        self.tick += 1
        if not self.traffic or self.tick % 5 or ego is None:
            return
        half = self.detector.size//2
        x, y = np.rint(ego).astype(int)
        x0, y0 = max(0, x-28), max(0, y-28)
        patch = hud[y0:y+29, x0:x+29]
        if min(patch.shape[:2]) < self.detector.size:
            return
        for name, bank in self.detector.templates.items():
            if name == self.ego_name:
                continue  # Same-model overlap cannot be resolved with this cue.
            cost = self.detector._cost(patch, bank[0])
            iy, ix = np.unravel_index(cost.argmin(), cost.shape)
            point = np.array([x0+ix+half, y0+iy+half], dtype=float)
            if cost[iy, ix] > 30. or np.linalg.norm(point-ego) < 5.:
                continue
            old = self.tracks.get(name)
            if old and self.tick-old.tick <= 10 and np.linalg.norm(point-old.xy) <= 8.:
                velocity = (point-old.xy)/((self.tick-old.tick)*self.dt)
                self.tracks[name] = Tracklet(point, .55*old.velocity+.45*velocity, self.tick,
                                             old.hits+1)
            else:
                self.tracks[name] = Tracklet(point, np.zeros(2), self.tick, 1)

    def traffic_limit(self, pos, heading, speed, scale, route):
        forward = np.array([cos(heading), sin(heading)])
        limit = float("inf")
        for track in self.tracks.values():
            age = (self.tick-track.tick)*self.dt
            if track.hits < 2 or age > .35:
                continue
            point = track.xy+age*track.velocity
            progress = (point-pos) @ forward
            if not 0. < progress < min(22., max(7., speed*scale*1.25)):
                continue
            if np.min(np.linalg.norm(route.xy-point, axis=1)) > 2.1:
                continue  # Parallel or crossing branch is not enough evidence.
            along_speed = max(0., float(track.velocity @ forward)/scale)
            limit = min(limit, max(3., along_speed + max(0., progress/scale-5.)*.8))
        return limit
