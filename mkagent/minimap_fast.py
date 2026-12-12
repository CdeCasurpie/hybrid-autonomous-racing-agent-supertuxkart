"""RGB pace planner, optionally using lap memory and controlled drift trials."""
from collections import deque
from dataclasses import dataclass
import json
from math import atan2, cos, sin

import numpy as np

from .minimap_lap import LapDrive, make_lap_driver
from .minimap_drift import DriftTrial, turning_arc
from .minimap_memory import LapReader, RememberedLine, read_lap
from .minimap_speed import read_speed_m_s
from .minimap_world import BIN_CENTER, locate_near, wrap


class VisualScale:
    """Estimate px/m over multiple aligned, observed windows."""

    def __init__(self):
        self.value = None
        self.estimates = deque(maxlen=12)
        self.clear()

    def clear(self):
        self.start = self.previous = None
        self.distance = 0.

    def observe(self, marker, speed, dt, steer):
        if (marker is None or speed is None or not 4 <= speed <= 37
                or abs(steer) > .18):
            self.clear()
            return
        xy = np.asarray(marker) + BIN_CENTER
        if self.start is None:
            self.start = xy
        if self.previous is not None:
            self.distance += .5*(self.previous+speed)*dt
        self.previous = speed
        if self.distance >= 12:
            ratio = float(np.linalg.norm(xy-self.start)/self.distance)
            # Broad sanity bounds; a poor ratio is never used as a position fix.
            if .15 <= ratio <= 1.8 and (self.value is None or .72 <= ratio/self.value <= 1.28):
                self.estimates.append(ratio)
                self.value = float(np.median(self.estimates))
            self.clear()


@dataclass(frozen=True)
class PaceConfig:
    cruise: float = 10.
    corner_floor: float = 3.6
    lateral_accel: float = 3.4
    preparation: float = 1.25
    allow_brake: bool = False
    memory: bool = False
    memory_pace: bool = False
    memory_live_cap: bool = True
    drift: bool = False
    drift_hold: float = .34


def route_profile(points, pos, config):
    """Resample the ordered route and propagate speed limits backwards."""
    if len(points) < 4:
        return None
    path = np.asarray(points, dtype=float)
    smooth = path.copy()
    smooth[1:-1] = (path[:-2] + 2*path[1:-1] + path[2:])*.25
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
    if lengths[-1] < 3.:
        return None
    stations = np.arange(0., lengths[-1], 1.)
    xy = np.column_stack([np.interp(stations, lengths, q) for q in smooth.T])
    # Curvature on a 4 px chord is much less noisy than per-pixel angles.
    curvature = np.zeros(len(stations))
    if len(stations) >= 5:
        a, b = xy[2:-2]-xy[:-4], xy[4:]-xy[2:-2]
        bends = np.abs(np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], np.sum(a*b, axis=1)))
        curvature[2:-2] = bends/2
        curvature[:2], curvature[-2:] = curvature[2], curvature[-3]
    limits = np.clip(np.sqrt(config.lateral_accel / np.maximum(curvature, .01)),
                     config.corner_floor, config.cruise)
    # Unknown continuation: don't assume a straight beyond the observed route.
    limits[-1] = min(limits[-1], 4.4)
    for i in range(len(limits)-2, -1, -1):
        limits[i] = min(limits[i], np.sqrt(limits[i+1]**2+2*config.preparation))
    anchor = int(np.argmin(np.sum((xy-pos)**2, axis=1)))
    return xy[anchor:], limits[anchor:], curvature[anchor:]


class FastLapDrive(LapDrive):
    def __init__(self, base, policy_hz, config):
        super().__init__(base, policy_hz, base.repel)
        self.map = base.map
        self.config = config
        self.gauge = None
        self.scale = VisualScale()
        self.profile = None
        self.target_speed = 0.
        self.brake = False
        self.brake_engaged = False
        self.route = []
        self.arc_length = 0.
        self.pulse_s = 0.
        self.lap_reader = LapReader()
        self.memory = self.memory_preview = None
        self.memory_report = None
        self.memory_uses = 0
        self.memory_checks = 0
        self.lap_reads = 0
        self.lap_attempts = 0
        self.drift_trial = DriftTrial(self.dt, enabled=config.drift, max_age=config.drift_hold)
        self.drift = False

    def append_sample(self, xy, time_s, speed, heading, gauge):
        xy = np.asarray(xy, dtype=float)
        step = float(np.linalg.norm(xy-self.route[-1]["xy"])) if self.route else 0.
        gap = step > 6.
        if not gap:
            self.arc_length += step
        self.route.append(dict(s_px=round(self.arc_length, 3), xy=xy.tolist(),
                               t_s=round(time_s, 3), speed_px_s=speed,
                               heading=heading, speed_hud_m_s=gauge, gap=gap))

    def action(self):
        m = self.motion
        self.brake = False
        self.memory_preview = None
        if m.missing >= .25 or m.sigma >= 1.1 or self.map.outside_px(m.x[:2]) > 2.:
            self.target_speed = 0.
            return self.fallback()
        preview = self.map.preview(m.x[:2], m.x[2], m.x[3])
        if preview is None:
            self.goal, self.target_speed = None, 0.
            return self.fallback()
        self.goal, ordered = preview
        live_profile = route_profile(ordered, m.x[:2], self.config)
        if live_profile is None:
            self.target_speed = 0.
            return self.fallback()
        old_pace = None
        profile = live_profile
        if self.memory is not None:
            self.memory_checks += 1
            remembered = self.memory.preview(m.x[:2], m.x[2], ordered)
            if remembered is not None:
                remembered_profile = route_profile(remembered[0], m.x[:2], self.config)
                if remembered_profile is not None:
                    self.memory_preview, old_pace = remembered
                    profile = remembered_profile
                    self.memory_uses += 1
        candidates, limits, curvatures = profile
        if len(candidates) < 4:
            self.target_speed = 0.
            return self.fallback()
        if self.memory_preview is not None and self.config.memory_live_cap:
            # The remembered line smooths the geometry, but the live ribbon
            # remains the conservative speed bound near the kart.
            live_limits = live_profile[1]
            common = min(len(limits), len(live_limits))
            limits = limits.copy()
            limits[:common] = np.minimum(limits[:common], live_limits[:common])
        self.profile = candidates
        speed = m.x[3]  # filter in pixels/s; gauge has a separate metric role
        forward = np.array([cos(m.x[2]), sin(m.x[2])])
        force = self.front.force if self.repel and self.front.center is not None else 0.
        # Choose a farther aim point on a straight, but don't cut outside the
        # narrow observed ribbon or transfer to a disconnected branch.
        lookahead = int(np.clip(3+.43*speed, 4, 8))
        for target in candidates[3:min(lookahead+1, len(candidates))]:
            delta = target-m.x[:2]
            if delta @ forward < 2.:
                break
            chord = m.x[:2] + np.linspace(.25, 1., 5)[:, None]*delta
            if max(map(self.map.outside_px, chord)) > .95:
                break
            self.goal = target
        dx, dy = self.goal-m.x[:2]
        angle = wrap(atan2(dy, dx) - m.x[2])
        if abs(angle) > .72:
            self.target_speed = 0.
            return self.fallback()
        self.target_speed = float(min(limits[0], self.config.cruise - 4.7*abs(angle)))
        if old_pace is not None and self.config.memory_pace:
            # Geometry remains the hard bound. The saved pace is a modest
            # target, not a schedule replay; allow recovering small losses.
            confirmed_cap = float(np.quantile(old_pace[:5], .6) + 1.25)
            self.target_speed = min(self.target_speed, confirmed_cap)
        if abs(force) > .22:
            self.target_speed = min(self.target_speed, 6.5)
        # Geometric curvature 2*lateral/L², blended with the conservative
        # controller near tight turns where the quantized path can be jagged.
        lateral = dy*forward[0] - dx*forward[1]
        desired_curvature = 2*lateral/max(4., dx*dx+dy*dy)
        turn = np.clip(.44*desired_curvature/m.turn_gain + .94*angle + .65*force, -.82, .82)
        self.steer += float(np.clip(turn-self.steer, -3.6*self.dt, 3.6*self.dt))
        error = self.target_speed-speed
        gas = float(np.clip((m.drag*self.target_speed + 2.0*error)/m.gain, 0., 1.))
        self.brake = bool(self.config.allow_brake and error < (-.35 if self.brake_engaged else -1.25)
                          and speed > 4.6 and (abs(angle) > .19 or max(curvatures[:7]) > .10))
        self.brake_engaged = self.brake
        self.reason = "freno de curva" if self.brake else "perfil de ritmo"
        valid_skid = (not self.brake and self.map.outside_px(m.x[:2]) < .5 and m.missing < .10
                      and m.sigma < .8 and abs(force) < .25 and abs(angle) < .58)
        steer = self.drift_trial.step(self.steer, self.gauge, turning_arc(candidates), valid_skid)
        self.drift = self.drift_trial.active
        return (0. if self.brake else gas), steer

    def fallback(self):
        self.profile = None
        self.memory_preview = None
        gas, steer = super().action()
        m = self.motion
        self.brake_engaged = self.brake = bool(self.config.allow_brake and m.x[3] > 5.5)
        self.drift_trial.step(steer, self.gauge, 0., False)
        self.drift = False
        return (0. if self.brake else gas), steer

    def observe(self, hud, gas, steer, hide=False, frame=None):
        # Keep the baseline estimator unchanged; account for our optional brake.
        self.steps += 1
        if frame is not None:
            self.gauge = read_speed_m_s(frame[..., ::-1])
            if self.repel:
                self.front.observe(frame)
        self.motion.predict(gas, self.drift_trial.effective_steer if self.drift else steer,
                            self.dt, brake=self.brake)
        if self.drift or self.drift_trial.cooldown > .55:
            # The normal-motion predictor isn't calibrated during or just
            # after a skid. Trust new visual observations more in this phase.
            self.motion.cov[2, 2] += .009
            self.motion.cov[3, 3] += .06
        if not hide:
            point = locate_near(self.detector, hud, self.name, self.motion, edges=True)
            if point is not None:
                self.motion.update(point)
        if self.steps % self.camera_sample_every == 0 and self.motion.sensor is not None:
            self.map.add(hud, self.motion.sensor)
        normal = not (self.brake or self.drift or self.drift_trial.cooldown > .55)
        self.calibration.step(self.motion, gas, steer if normal else 1., self.dt)
        self.scale.observe(self.motion.sensor, self.gauge if normal else None, self.dt, steer)
        if self.steps % self.camera_sample_every == 0 and self.motion.sensor is not None:
            self.append_sample(self.motion.x[:2], self.pulse_s+self.steps*self.dt,
                               float(self.motion.x[3]), float(self.motion.x[2]), self.gauge)
        if self.config.memory and frame is not None and self.steps % 3 == 0:
            lap = read_lap(frame[..., ::-1])
            self.lap_attempts += 1
            self.lap_reads += lap is not None
            if self.lap_reader.update(lap) and self.lap_reader.lap == 2:
                self.memory_report = {}
                self.memory = RememberedLine.from_samples(self.route, self.map, self.memory_report)


def make_fast_driver(pulse, samples, detector, policy_hz, repel=True, config=None):
    base = make_lap_driver(pulse, samples, detector, policy_hz, repel)
    if base is None:
        return None
    drive = FastLapDrive(base, policy_hz, config or PaceConfig())
    drive.pulse_s = pulse.elapsed_ms/1000
    for ms, x, y in pulse.points[::max(1, policy_hz//5)]:
        drive.append_sample(np.array([x, y])+BIN_CENTER, ms/1000, None, None, None)
    return drive


def save_trajectory(directory, drive, track, kart, seed, braking):
    """Store the driven visual line, not commands or privileged geometry."""
    mode = "brake" if braking else "coast"
    if getattr(drive, "config", None):
        mode += "-memory" if drive.config.memory else ""
        mode += "-pace" if getattr(drive.config, "memory_pace", False) else ""
        mode += "-drift" if drive.config.drift else ""
    file = directory / f"{track}_{kart}_{seed}_{mode}.json"
    directory.mkdir(parents=True, exist_ok=True)
    with file.open("x") as handle:
        json.dump(dict(version=1, track=track, kart=kart, seed=seed, mode=mode,
                       coordinates="minimap_crop_xy_px", time_origin="start_of_calibration_pulse",
                       scale_px_per_m=drive.scale.value, points=drive.route), handle)
    return file
