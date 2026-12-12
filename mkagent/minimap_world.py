"""Stage-one RGB minimap model: predict, fuse, calibrate, and drive slowly."""
from collections import deque
from math import atan2, cos, exp, pi, sin

import cv2 as cv
import numpy as np

from .minimap_start import track_evidence, track_mask

STAGE_SECONDS = 6
# The native HUD truncates projected X/Z before placing the icon. X grows
# rightward, Z upward, so the center of a quantization bin is offset in Y.
BIN_CENTER = np.array([.5, -.5])


def wrap(theta):
    return (theta + pi) % (2*pi) - pi


class MotionFilter:
    """EKF state [x, y, heading, speed] in minimap pixels and seconds."""

    def __init__(self, xy, heading, speed, gain):
        self.x = np.array([*xy, heading, speed], dtype=float)
        self.cov = np.diag([.55**2, .55**2, .13**2, 1.2**2])
        self.gain = self.prior_gain = float(gain)
        self.drag = .4
        self.turn_gain = .26
        self.r = np.eye(2) * .58**2  # quantization + template localization noise
        self.predicted = self.x[:2].copy()
        self.sensor = None
        self.missing = 0.

    @classmethod
    def from_pulse(cls, pulse):
        fit = pulse.fit()
        if not fit or pulse.misses or pulse.elapsed_ms is None or abs(pulse.elapsed_ms-1500) > 1:
            return None
        segment = fit["line_end"] - fit["line_start"]
        heading = atan2(segment[1], segment[0])
        # With dv/dt = gain*gas - drag*v, fit effective gain in px/s² from
        # the initial position sequence. No meters or native state are needed.
        t = np.asarray([p[0] for p in pulse.points]) / 1000
        axis = segment / np.linalg.norm(segment)
        displacement = (np.asarray(pulse.points)[:, 1:] - pulse.points[0][1:]) @ axis
        response = (t - (1-np.exp(-.4*t))/.4)/.4
        gain = float(np.clip(response @ displacement / (response @ response), 2., 16.))
        speed = gain * (1-exp(-.4*t[-1]))/.4
        return cls(fit["line_end"] + BIN_CENTER, heading, speed, gain)

    @property
    def sigma(self):
        return float(np.sqrt(np.linalg.eigvalsh(self.cov[:2, :2])[-1]))

    def predict(self, gas, steer, dt, brake=False):
        x, y, heading, v = self.x
        drag = self.drag
        decay = exp(-drag*dt)
        dv0 = (1-decay)/drag
        # Brake is intentionally not used by the stage-one controller.
        accel = self.gain*gas - (12. if brake else 0.)
        end_v = max(0., decay*v + dv0*accel)
        d = .5*(v+end_v)*dt
        d_v = .5*(1+decay)*dt
        turn = self.turn_gain*steer
        angle = heading + .5*turn*d
        c, s = cos(angle), sin(angle)
        jac = np.array([[1, 0, -d*s, d_v*(c-.5*turn*d*s)],
                        [0, 1, d*c, d_v*(s+.5*turn*d*c)],
                        [0, 0, 1, turn*d_v],
                        [0, 0, 0, decay]])
        self.x[:] = (x+d*c, y+d*s, wrap(heading+turn*d), end_v)
        process = np.diag([.018, .018, .035+.05*abs(steer), 1.8])
        self.cov = jac @ self.cov @ jac.T + process*dt
        self.predicted = self.x[:2].copy()
        self.sensor = None
        self.missing += dt

    def update(self, measured):
        innovation = np.asarray(measured, dtype=float) + BIN_CENTER - self.x[:2]
        covariance = self.cov[:2, :2] + self.r
        if float(innovation @ np.linalg.solve(covariance, innovation)) > 9.21:
            return False
        gain = np.linalg.solve(covariance, self.cov[:2]).T
        self.x += gain @ innovation
        self.x[2] = wrap(self.x[2])
        self.x[3] = max(0., self.x[3])
        identity = np.eye(4)
        identity[:, :2] -= gain
        self.cov = identity @ self.cov @ identity.T + gain @ self.r @ gain.T
        self.sensor = np.asarray(measured, dtype=float)
        self.missing = 0.
        return True


def locate_near(detector, hud, name, model, edges=False, diagnostics=None, cost=None):
    """One measurement, limited to the predicted neighborhood."""
    if cost is None:
        cost = detector.score(hud, name, edges=True) if edges else detector.score(hud, name)
    half = detector.size // 2
    x, y = np.rint(model.x[:2]).astype(int) - half
    radius = int(np.clip(np.ceil(3*model.sigma), 3, 8))
    ax, bx = max(0, x-radius), min(cost.shape[1], x+radius+1)
    ay, by = max(0, y-radius), min(cost.shape[0], y+radius+1)
    if diagnostics is not None:
        diagnostics.update(center=(x+half, y+half), radius=radius, outcome="fuera del HUD")
    if ax >= bx or ay >= by:
        return None
    window = cost[ay:by, ax:bx]
    iy, ix = np.unravel_index(window.argmin(), window.shape)
    if diagnostics is not None:
        diagnostics["outcome"] = "sin coincidencia"
    if window[iy, ix] > 38:
        return None
    competing = window.copy()
    competing[max(0, iy-2):iy+3, max(0, ix-2):ix+3] = np.inf
    if competing.min() - window[iy, ix] < 5:
        if diagnostics is not None:
            diagnostics["outcome"] = "coincidencia ambigua"
        return None
    return np.array([ax+ix+half, ay+iy+half], dtype=float)


class GainCalibration:
    """Slow online update from straight, continuously observed windows."""
    def __init__(self):
        self.anchor = None
        self.samples = []
        self.updates = 0

    def step(self, model, gas, steer, dt):
        if model.sensor is None or abs(steer) > .09:
            self.anchor = None
            self.samples.clear()
            return
        if self.anchor is None:
            self.anchor = model.x.copy()
            return
        self.samples.append((gas, model.sensor + BIN_CENTER))
        if len(self.samples)*dt < 1.15:
            return
        origin = self.anchor
        unit = np.array([cos(origin[2]), sin(origin[2])])
        offsets = np.asarray([xy-origin[:2] for _, xy in self.samples])
        progress = offsets @ unit
        lateral = offsets @ np.array([-unit[1], unit[0]])
        if progress[-1] >= 4 and np.max(np.abs(lateral)) < 1.4:
            decay = exp(-model.drag*dt)
            response, known, v0, va = [], [], origin[3], 0.
            x0, xa = 0., 0.
            for control, _ in self.samples:
                nv = decay*v0
                na = decay*va + control*(1-decay)/model.drag
                x0 += .5*(v0+nv)*dt
                xa += .5*(va+na)*dt
                v0, va = nv, na
                known.append(x0)
                response.append(xa)
            basis = np.asarray(response)
            if basis[-1] > .12:
                residual = progress - np.asarray(known) - model.gain*basis
                # Huber IRLS step + regularization toward the current model.
                weight = 1/np.maximum(1., np.abs(residual)/.75)
                delta = float((basis*weight) @ residual / ((basis*weight) @ basis + .10))
                change = float(np.clip(.15*delta, -.04*model.gain, .04*model.gain))
                model.gain = float(np.clip(model.gain+change, .6*model.prior_gain, 1.6*model.prior_gain))
                self.updates += 1
        self.anchor = model.x.copy()
        self.samples.clear()


def skeleton(mask):
    """Zhang–Suen thinning on the small HUD mask; preserve its connectivity."""
    image = np.pad(np.asarray(mask != 0, np.uint8), 1)
    while True:
        changed = False
        for phase in (0, 1):
            p = [image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:], image[2:, 2:],
                 image[2:, 1:-1], image[2:, :-2], image[1:-1, :-2], image[:-2, :-2]]
            transitions = sum((a == 0) & (b != 0) for a, b in zip(p, p[1:]+p[:1]))
            total = sum(p)
            a, b, c, d = p[0], p[2], p[4], p[6]
            a1, a2 = (a*b*c, b*c*d) if phase == 0 else (a*b*d, a*c*d)
            core = image[1:-1, 1:-1]
            hit = (core != 0) & (total >= 2) & (total <= 6) & (transitions == 1) & (a1 == 0) & (a2 == 0)
            changed |= bool(hit.any())
            core[hit] = 0
        if not changed:
            return image[1:-1, 1:-1]


class RibbonMemory:
    """Keep confirmed pixels; learn newly visible pixels without filling occlusions."""
    def __init__(self, mask):
        self.mask = np.asarray(mask != 0, dtype=np.uint8).copy()
        self.center = skeleton(self.mask)
        self.samples = deque(maxlen=12)
        self.added = 0

    def add(self, hud, marker):
        if marker is None:
            return
        valid = np.ones(self.mask.shape, dtype=np.uint8)
        cv.circle(valid, tuple(np.rint(marker).astype(int)), 9, 0, -1)
        vote = (track_evidence([hud]) >= 16).astype(np.uint8) & valid
        self.samples.append((vote, valid))
        if len(self.samples) < 4:
            return
        votes = np.sum([p[0] for p in self.samples], axis=0)
        views = np.sum([p[1] for p in self.samples], axis=0)
        near = cv.dilate(self.mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
        add = (views >= 4) & (votes >= .75*views) & (near != 0) & (self.mask == 0)
        if add.any():
            self.added += int(add.sum())
            self.mask[add] = 1
            self.center = skeleton(self.mask)

    def target(self, pos, theta, speed):
        """Walk one local connected branch, keeping heading continuity."""
        points = np.argwhere(self.center)[:, ::-1]
        forward = np.array([cos(theta), sin(theta)])
        delta = points - pos
        distance = np.linalg.norm(delta, axis=1)
        along = delta @ forward
        # A short occupied/unknown gap is allowed only at the starting anchor.
        eligible = np.flatnonzero((distance <= 8.) & (along >= -1.5))
        if not len(eligible):
            return None
        idx = eligible[np.argmin(distance[eligible] - .18*along[eligible])]
        at = tuple(points[idx])
        seen = {at}
        walk = 0.
        prev = forward
        desired = float(np.clip(4+.34*speed, 5, 9))
        for _ in range(16):
            cx, cy = at
            candidates = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    xy = (cx+dx, cy+dy)
                    if xy in seen or not (0 <= xy[0] < self.center.shape[1] and 0 <= xy[1] < self.center.shape[0]):
                        continue
                    if not self.center[xy[1], xy[0]]:
                        continue
                    d = np.array([dx, dy], dtype=float)
                    d /= np.linalg.norm(d)
                    continuity = float(d @ prev)
                    if continuity >= .25:
                        candidates.append((continuity + .25*float(d @ forward), xy, d))
            if not candidates:
                break
            _, nxt, d = max(candidates, key=lambda item: item[0])
            walk += float(np.linalg.norm(np.subtract(nxt, at)))
            at = nxt
            seen.add(at)
            prev = .6*prev + .4*d
            prev /= np.linalg.norm(prev)
            if np.linalg.norm(np.subtract(at, pos)) >= desired and walk >= 3:
                break
        target = np.asarray(at, dtype=float)
        if walk < 2.5 or (target-pos) @ forward < 2.:
            return None
        return target


class WorldDrive:
    """The staged controller uses only the HUD, prior controls and a fixed dt."""
    def __init__(self, motion, mask, detector, name, policy_hz):
        self.motion = motion
        self.map = RibbonMemory(mask)
        self.detector, self.name = detector, name
        self.dt = 1/policy_hz
        self.camera_sample_every = max(1, policy_hz//5)
        self.calibration = GainCalibration()
        self.steps = 0
        self.goal = None
        self.reason = ""
        self.steer = 0.

    def action(self):
        m = self.motion
        self.goal = self.map.target(m.x[:2], m.x[2], m.x[3])
        if m.missing >= .65 or m.sigma >= 1.8 or self.goal is None:
            self.reason = "sin sensor" if m.missing >= .65 or m.sigma >= 1.8 else "sin trazado"
            self.steer = 0.
            return 0., 0.
        dx, dy = self.goal-m.x[:2]
        angle = wrap(atan2(dy, dx)-m.x[2])
        if abs(angle) > .85:
            self.reason = "rumbo dudoso"
            self.steer = 0.
            return 0., 0.
        self.reason = "seguimiento" if m.missing < .25 else "predicción"
        speed = (6.5-2.8*min(1., abs(angle)/.65)) * (.60 if m.missing >= .25 else 1.)
        gas = np.clip((m.drag*speed + 1.05*(speed-m.x[3]))/m.gain, 0., .42)
        # Ignore a subpixel lateral correction at this lookahead distance.
        desired = np.clip(np.sign(angle)*max(0., abs(angle)-.10), -.32, .32)
        self.steer += float(np.clip(desired-self.steer, -1.8*self.dt, 1.8*self.dt))
        return float(gas), self.steer

    def observe(self, hud, gas, steer, hide=False):
        self.steps += 1
        self.motion.predict(gas, steer, self.dt)
        if not hide:
            point = locate_near(self.detector, hud, self.name, self.motion)
            if point is not None:
                self.motion.update(point)
        if self.steps % self.camera_sample_every == 0 and self.motion.sensor is not None:
            self.map.add(hud, self.motion.sensor)
        self.calibration.step(self.motion, gas, steer, self.dt)


def make_driver(pulse, samples, detector, policy_hz):
    motion = MotionFilter.from_pulse(pulse)
    mask = track_mask(samples, pulse.marker)
    if motion is None or mask is None or not np.any(mask):
        return None
    return WorldDrive(motion, mask, detector, pulse.name, policy_hz)
