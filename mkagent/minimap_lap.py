"""Experimental RGB lap follower: minimap guidance + front clearance."""
from math import atan2, cos, sin

import cv2 as cv
import numpy as np

from .minimap_start import track_evidence
from .minimap_world import RibbonMemory, WorldDrive, locate_near, make_driver, skeleton, wrap


class FrontClearance:
    """Low-weight steering correction from the forward asphalt corridor.

    This is intentionally an asphalt heuristic, not an object detector.
    If the road signature is ambiguous, it abstains.
    """
    def __init__(self):
        self.force = 0.
        self.center = None

    def observe(self, bgr):
        # Sample road behind (below) the kart, away from the side HUD.
        bottom = bgr[305:347, 248:392].astype(np.float32)
        v = bottom.max(axis=2)
        chroma = v-bottom.min(axis=2)
        gray = v[chroma < 24]
        self.center = None
        if gray.size < .40*v.size:
            self.force *= .6
            return
        level = float(np.median(gray))
        if level > 135:
            self.force *= .6
            return
        # The camera sees the far corridor above the body of the kart.
        centers = []
        for y in (143, 153, 163, 173):
            strip = bgr[y-2:y+3, 65:575].astype(np.float32)
            light = strip.max(2)
            sat = light - strip.min(2)
            road = ((sat < 24) & (light >= max(9, level-36))
                    & (light <= level+43)).mean(0)
            good = (road > .55).astype(np.uint8)
            good = cv.morphologyEx(good[None, :], cv.MORPH_CLOSE, np.ones((1, 11), np.uint8))[0]
            x = np.flatnonzero(good)
            runs = np.split(x, np.flatnonzero(np.diff(x) > 1)+1)
            spans = [(len(run), float(run.mean())+65) for run in runs if len(run) >= 32]
            if spans:
                _, center = max(spans, key=lambda e: e[0] - .22*abs(e[1]-320))
                centers.append(center)
        if len(centers) >= 2 and np.ptp(centers) < 102:
            self.center = float(np.median(centers))
            # Dead zone avoids hunting when the kart already has room.
            dx = self.center-320
            impulse = np.clip(np.sign(dx)*max(0., abs(dx)-13)/240, -.46, .46)
            self.force = .72*self.force + .28*float(impulse)
        else:
            self.force *= .70


class LapRibbon(RibbonMemory):
    """A planner view of the ribbon; small gaps do not erase visible segments."""
    def __init__(self, mask):
        super().__init__(mask)
        self.rebuild()

    def rebuild(self):
        self.center = self.planner_center()
        self.distance = cv.distanceTransform(1-self.mask, cv.DIST_L2, cv.DIST_MASK_PRECISE)
        self._index_center()

    def planner_center(self):
        shape = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
        planner = cv.morphologyEx(self.mask, cv.MORPH_CLOSE, shape)
        return skeleton(planner)

    def _index_center(self):
        pixels = {tuple(xy) for xy in np.argwhere(self.center)[:, ::-1]}
        self.edges = {}
        for x, y in pixels:
            neighbors = []
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1),
                           (1, 1), (1, -1), (-1, 1), (-1, -1)):
                if (x+dx, y+dy) in pixels:
                    if dx and dy and ((x+dx, y) in pixels or (x, y+dy) in pixels):
                        continue
                    direction = np.array([dx, dy], dtype=float)
                    length = float(np.linalg.norm(direction))
                    neighbors.append(((x+dx, y+dy), direction/length, length))
            self.edges[(x, y)] = neighbors
        self.pixels = np.asarray(list(self.edges), dtype=float).reshape(-1, 2)

    def outside_px(self, pos):
        x, y = np.rint(pos).astype(int)
        if not (0 <= y < self.mask.shape[0] and 0 <= x < self.mask.shape[1]):
            return float("inf")
        return float(self.distance[y, x])

    def add(self, hud, marker):
        old = self.added
        super().add(hud, marker)
        if self.added != old:
            self.rebuild()

    def target(self, pos, theta, speed):
        path = self.preview(pos, theta, speed, extra_px=0.)
        return None if path is None else path[0]

    def preview(self, pos, theta, speed, extra_px=17.):
        """Return the usual near target and an ordered continuation on its branch."""
        unit = np.array([cos(theta), sin(theta)])
        delta = self.pixels-pos
        distance = np.linalg.norm(delta, axis=1)
        forward = delta @ unit
        seeds = np.flatnonzero((distance <= 7) & (forward >= -2.4))
        if not len(seeds):
            return None
        desired = np.clip(3.4+.26*speed, 3.8, 5.7)
        candidates = []
        for ix in sorted(seeds, key=lambda i: distance[i] - .12*forward[i])[:10]:
            anchor = tuple(self.pixels[ix])
            at, prev, visited = anchor, unit, {anchor}
            points = [anchor]
            traveled = 0.
            first_alignment = None
            while traveled < desired:
                possibilities = [
                    (float(d @ prev), nxt, d, length)
                    for nxt, d, length in self.edges[at] if nxt not in visited
                    and d @ prev >= (-.20 if first_alignment is None else -.65)
                ]
                if not possibilities:
                    break
                alignment, nxt, edge, length = max(possibilities, key=lambda row: row[0])
                if first_alignment is None:
                    first_alignment = alignment
                traveled += length
                at = nxt
                prev = edge
                visited.add(at)
                points.append(at)
            if traveled < 2.6:
                continue
            look = np.asarray(at)-pos
            if look @ unit < -.5 or np.linalg.norm(look) < 1.3:
                continue
            rating = distance[ix] - .16*forward[ix] - .95*first_alignment + .45*(desired-traveled)
            candidates.append((rating, at, points, prev, visited, traveled))
        if not candidates:
            return None
        _, at, points, prev, visited, traveled = min(candidates, key=lambda row: row[0])
        goal, limit = np.asarray(at), traveled+extra_px
        while traveled < limit:
            possible = [(float(d @ prev), nxt, d, length)
                        for nxt, d, length in self.edges[at]
                        if nxt not in visited and d @ prev >= -.65]
            if not possible:
                break
            _, at, prev, length = max(possible, key=lambda row: row[0])
            points.append(at)
            visited.add(at)
            traveled += length
        return goal, np.asarray(points, dtype=float)


class LapDrive(WorldDrive):
    def __init__(self, start, policy_hz, repel=True):
        super().__init__(start.motion, start.map.mask, start.detector, start.name, policy_hz)
        self.map = LapRibbon(start.map.mask)
        self.front = FrontClearance()
        self.repel = repel

    def action(self):
        m = self.motion
        self.goal = self.map.target(m.x[:2], m.x[2], m.x[3])
        force = self.front.force if self.repel and self.front.center is not None else 0.
        if m.missing >= .60 or m.sigma >= 1.85:
            self.reason = "sin sensor"
            self.steer = 0.
            return 0., 0.
        if self.goal is None:
            self.reason = "sin trazado"
            self.steer = 0.
            return 0., 0.
        dx, dy = self.goal - m.x[:2]
        angle = wrap(atan2(dy, dx) - m.x[2])
        if abs(angle) > 1.58:
            self.reason = "rumbo dudoso"
            return 0., 0.
        self.reason = "seguimiento"
        want_speed = 4.7 - 2.5*min(1., abs(angle)/.78 + abs(force))
        outside = self.map.outside_px(m.x[:2])
        if outside > 2.5:
            # A local correction toward the closest reliable ribbon is
            # allowed, but avoid accelerating hard beyond its outer margin.
            want_speed = min(want_speed, 1.9)
            self.reason = "reingreso a máscara"
        if m.missing >= .25:
            want_speed *= .55
        gas = np.clip((m.drag*want_speed + 1.20*(want_speed-m.x[3]))/m.gain, 0., .42)
        # Local lateral clearance is a bounded correction, not the selected path.
        goal = np.clip(1.55*angle + .85*force, -.82, .82)
        self.steer += float(np.clip(goal-self.steer, -3*self.dt, 3*self.dt))
        return float(gas), self.steer

    def observe(self, hud, gas, steer, hide=False, frame=None):
        self.steps += 1
        if frame is not None and self.repel:
            self.front.observe(frame)
        self.motion.predict(gas, steer, self.dt)
        if not hide:
            point = locate_near(self.detector, hud, self.name, self.motion, edges=True)
            if point is not None:
                self.motion.update(point)
        if self.steps % self.camera_sample_every == 0 and self.motion.sensor is not None:
            self.map.add(hud, self.motion.sensor)
        self.calibration.step(self.motion, gas, steer, self.dt)


def make_lap_driver(pulse, samples, detector, policy_hz, repel=True):
    start = make_driver(pulse, samples, detector, policy_hz)
    if start is None:
        return None
    # Preserve visible but separated sections of the circuit. The stage-one
    # mask kept only its largest component, which can lose a whole turn.
    evidence = track_evidence(samples)
    mask = (evidence >= 13).astype(np.uint8)
    cv.circle(mask, pulse.marker, 7, 0, -1)
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    keep = stats[:, cv.CC_STAT_AREA] >= 16
    keep[0] = False
    start.map.mask |= keep[labels].astype(np.uint8)
    return LapDrive(start, policy_hz, repel)
