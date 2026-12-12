"""RGB bootstrap while the neural policy owns the applied controls."""
from collections import deque
from dataclasses import dataclass
from math import atan2

import cv2 as cv
import numpy as np

from .minimap_clock import read_timer_ms
from .minimap_pulse import startup_vote
from .minimap_speed import read_speed_m_s
from .minimap_world import BIN_CENTER, MotionFilter


class GreenLatch:
    def __init__(self):
        self.green = False
        self.previous = None

    def step(self, tick, ms, hz=30):
        if self.green or ms is None or ms <= 0:
            return self.green
        if self.previous is not None:
            old_tick, old_ms = self.previous
            elapsed = (tick-old_tick)*1000/hz
            delta = ms-old_ms
            self.green = (0 < elapsed <= 500 and delta > 0
                          and abs(delta-elapsed) <= 35)
        self.previous = tick, ms
        return self.green


def rolling_pose(samples, hz=30):
    """Fit HUD metres and local course from position/speed, never the gas pulse."""
    if len(samples) < 7:
        return None
    t, x, y, speed = np.asarray(samples, dtype=float).T
    dt = np.diff(t)/hz
    if np.any(dt <= 0) or np.any(dt > .20) or speed[-1] < 6.:
        return None
    metres = np.r_[0., np.cumsum(dt*(speed[:-1]+speed[1:])*.5)]
    if metres[-1] < 8.:
        return None
    points = np.column_stack((x, y))
    centered = metres-metres.mean()
    mean = points.mean(axis=0)
    axis = centered @ (points-mean)/(centered @ centered)
    scale = float(np.linalg.norm(axis))
    if not .18 <= scale <= 1.6 or scale*metres[-1] < 4.:
        return None
    fitted = mean+centered[:, None]*axis
    residual = np.linalg.norm(points-fitted, axis=1)
    if np.sqrt(np.mean(residual**2)) > .72 or residual[-1] > 1.05:
        return None
    # Last four measurements must agree with the overall heading. This
    # prevents handing over with a stale tangent after a sharp corner.
    last = points[-1]-points[-4]
    length = np.linalg.norm(last)
    if length < 1. or last @ axis < .85*length*scale:
        return None
    pos = .65*points[-1]+.35*fitted[-1]+BIN_CENTER
    motion = MotionFilter(pos, atan2(axis[1], axis[0]), speed[-1]*scale,
                          float(np.clip(8.*scale, 2., 16.)))
    if not motion.update(points[-1]):
        return None
    return motion, scale


def marker_candidates(cost, distance, half, limit=4):
    """Separate peaks (not shifted versions of the same icon)."""
    h, w = cost.shape
    ranked = np.where(distance[half:half+h, half:half+w] <= 2., cost, np.inf)
    points = []
    for _ in range(limit):
        y, x = np.unravel_index(ranked.argmin(), ranked.shape)
        error = float(ranked[y, x])
        if not np.isfinite(error) or error > 45.:
            break
        points.append((int(x)+half, int(y)+half, error))
        ranked[max(0, y-4):y+5, max(0, x-4):x+5] = np.inf
    return points


@dataclass(frozen=True)
class MarkerPath:
    samples: tuple
    errors: tuple

    @property
    def merit(self):
        # Do not prefer a fresh background speck over four coherent samples.
        return np.mean(self.errors)-min(9., 1.2*len(self.samples))


class MarkerBeam:
    """Keep competing short RGB tracks; coasting a hypothesis is not a measurement."""
    def __init__(self):
        self.paths = []

    def step(self, tick, speed, candidates, hz):
        self.paths = [path for path in self.paths if tick-path.samples[-1][0] <= hz*.20]
        if not candidates or speed is None:
            return None, None
        choices = []
        for x, y, error in candidates:
            point = np.array([x, y], dtype=float)
            sample = (tick, x, y, speed)
            linked = []
            for path in self.paths:
                prev_tick, px, py, prev_speed = path.samples[-1]
                dt = (tick-prev_tick)/hz
                delta = point-[px, py]
                length = np.linalg.norm(delta)
                if not 0 < dt <= .20 or length > 1.6*max(prev_speed, speed)*dt+1.5:
                    continue
                history = path.samples[-4:]
                if len(history) >= 3:
                    start = history[0]
                    old_delta = np.array([px-start[1], py-start[2]])
                    old_norm = np.linalg.norm(old_delta)
                    if old_norm >= 2. and length >= 1.5 and old_delta@delta < -.2*old_norm*length:
                        continue
                linked.append(MarkerPath((*path.samples[-10:], sample), (*path.errors[-10:], error)))
            # If paths converge here, keep a second, materially distinct
            # history instead of discarding the ambiguity immediately.
            linked.sort(key=lambda path: path.merit)
            choices.extend(linked[:2] or [MarkerPath((sample,), (error,))])
        choices.sort(key=lambda path: path.merit)
        self.paths = choices[:8]
        for best in self.paths:
            result = rolling_pose(best.samples, hz)
            if result is None or sum(e <= 38. for e in best.errors[-4:]) < 2:
                continue
            a = np.asarray(best.samples[-3:])[:, 1:3]
            for other in self.paths:
                if other is best or len(other.samples) < 3 or other.merit > best.merit+5.:
                    continue
                b = np.asarray(other.samples[-3:])[:, 1:3]
                if np.max(np.linalg.norm(a-b, axis=1)) >= 3.:
                    break
            else:
                return np.asarray(best.samples[-1][1:3], dtype=float), result
        return None, None


class RollingStart:
    def __init__(self, marker_beam=False):
        self.clock = GreenLatch()
        self.samples = deque(maxlen=11)
        self.name = None
        self.distance = None
        self.map_version = -1
        self.marker = None
        self.beam = MarkerBeam() if marker_beam else None
        self.readquisitions = 0
        self.reason = "esperando reloj de carrera"

    def interrupt(self):
        self.samples.clear()
        self.marker = None
        if self.beam is not None:
            self.beam.paths.clear()

    def observe(self, agent, rgb, hud, find_marker):
        tick, hz = agent.tick, agent.hz
        if tick % 3:
            return None
        if tick < 45:
            agent.names.append(startup_vote(cv.cvtColor(rgb, cv.COLOR_RGB2BGR), agent.rear))
        if not self.clock.step(tick, read_timer_ms(rgb), hz):
            return None
        names = agent.names
        if not names:
            self.reason = "sin identidad estable"
            return None
        name = max(set(names), key=lambda k: (names.count(k), k))
        if names.count(name)*2 <= len(names) or name not in agent.icons.templates:
            self.reason = "sin identidad estable"
            return None
        if name != self.name:
            self.name = name
            self.interrupt()
        if agent.fusion is None or not agent.fusion.road.any():
            self.reason = "sin cinta observada"
            return None
        if self.map_version != agent.fusion.version:
            self.distance = cv.distanceTransform(1-agent.fusion.road.astype(np.uint8),
                                                 cv.DIST_L2, cv.DIST_MASK_PRECISE)
            self.map_version = agent.fusion.version
        cost = agent.icons.score(hud, name, edges=True)
        speed = read_speed_m_s(rgb)
        if self.beam is not None:
            candidates = marker_candidates(cost, self.distance, agent.icons.size//2)
            self.marker, result = self.beam.step(tick, speed, candidates, hz)
            self.reason = ("pose inicializada" if result is not None else
                           "siguiendo hipótesis" if candidates else "esperando marcador")
            return result
        point = find_marker(cost, self.distance, agent.icons.size//2)
        if point is None or speed is None:
            self.reason = ("esperando marcador" if point is None else "esperando velocímetro")
            if self.samples and tick-self.samples[-1][0] > hz*.20:
                self.interrupt()
            return None
        if self.samples:
            tp, x, y, prev_speed = self.samples[-1]
            dt = (tick-tp)/hz
            max_step = 1.6*max(speed, prev_speed)*dt+1.5
            if dt > .20 or np.linalg.norm(point-[x, y]) > max_step:
                self.interrupt()
        self.samples.append((tick, *point, speed))
        self.marker = point
        result = rolling_pose(self.samples, hz)
        self.reason = "pose inicializada" if result is not None else "midiendo rumbo y escala en marcha"
        return result
