"""Experimental RGB-only controller with a d3-inspired turn envelope."""
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from math import atan2

import cv2 as cv
import numpy as np

from .minimap_d3_control import DriftController, RecoveryController
from .minimap_d3_corridor import VisualCorridor
from .minimap_d3_graph import VisualTrackGraph
from .minimap_d3_plan import D3Planner
from .minimap_d3_state import KartDynamics
from .minimap_fast import FastLapDrive, PaceConfig
from .minimap_lap import LapDrive, make_lap_driver
from .minimap_map_fusion import MapFusion
from .minimap_map_observe import MapObserver
from .minimap_pulse import GAS, StraightPulse, observe_start
from .minimap_speed import read_speed_m_s
from .minimap_start import MarkerTemplates, crop_hud, templates
from .minimap_topology import ObservedRibbon, ObservedTrackGraph
from .minimap_world import BIN_CENTER, MotionFilter, WorldDrive, locate_near, wrap


def pose_uncertain(motion, prediction_sigma_px=None):
    if prediction_sigma_px is not None and motion.missing > 0.:
        return not motion.sigma < prediction_sigma_px
    return motion.missing >= .25 or not motion.sigma < 1.1


def global_marker(cost, distance, half):
    """Find a strong, unique icon on or near the observed road."""
    h, w = cost.shape
    valid = distance[half:half+h, half:half+w] <= 2.
    ranked = np.where(valid, cost, np.inf)
    y, x = np.unravel_index(ranked.argmin(), ranked.shape)
    best = ranked[y, x]
    ranked[max(0, y-4):y+5, max(0, x-4):x+5] = np.inf
    if best <= 38. and ranked.min()-best >= 5.:
        return np.array([x+half, y+half], dtype=float)
    return None


@dataclass(frozen=True)
class VisualD3Config:
    drift: str = "off"
    speed_limit: float | None = 32.
    traffic: bool = False
    sustained: bool = False
    countersteer: bool = True
    observed_map: bool = False
    prediction_sigma_px: float | None = None
    turbo_tiers: int = 0
    adaptive_skid: int = 0
    adaptive_shadow: bool = False

    def __post_init__(self):
        if self.drift not in {"off", "short", "auto"}:
            raise ValueError("drift must be off, short or auto")
        if self.speed_limit is not None and not 10. <= self.speed_limit <= 40.:
            raise ValueError("speed_limit must be in [10, 40] m/s")


class VisualD3Pulse(StraightPulse):
    marker_edges = True

    def __init__(self, *args):
        super().__init__(*args)
        self.speeds = [0.]

    def observe(self, rgb, hud):
        self.speeds.append(read_speed_m_s(rgb))
        return super().observe(rgb, hud)

    def estimate_scale(self):
        fit = self.fit()
        good = [i for i, value in enumerate(self.speeds) if value is not None]
        if fit is None or len(good) < .9*len(self.speeds):
            return None
        speed = np.interp(np.arange(len(self.speeds)), good, [self.speeds[i] for i in good])
        distance = (speed[:-1]+speed[1:]).sum()*.5 * 1.5/self.max_steps
        scale = fit["distance_px"]/max(distance, .1)
        if distance >= 5. and .18 <= scale <= 1.6 and fit["cross_rmse_px"] < .75:
            return float(scale)
        return None


class VisualD3Drive(FastLapDrive):
    """Share instrumentation with --fast, not its pace or drift logic."""

    def __init__(self, base, policy_hz, config, fusion=None):
        self.prediction_sigma_px = config.prediction_sigma_px
        self.tracker_search = {}
        self.initial_scale = None
        super().__init__(base, policy_hz, PaceConfig())
        if fusion is not None:
            self.map = ObservedRibbon(fusion)
        self.graph = ObservedTrackGraph(self.map) if fusion is not None else VisualTrackGraph(self.map)
        self.corridor = VisualCorridor(self.map, self.detector, self.name, self.dt, config.traffic)
        self.dynamics = KartDynamics.for_kart(self.name, config.sustained)
        self.planner = D3Planner(self.dynamics, config.speed_limit, config.drift, config.sustained,
                                 config.countersteer)
        self.turbo_tiers = config.turbo_tiers
        self.turbo_releases = Counter()
        self.adaptive = None
        if config.adaptive_skid:
            from .minimap_adaptive_skid import AdaptiveSkid
            self.adaptive = AdaptiveSkid(config.adaptive_skid, config.adaptive_shadow)
        if self.turbo_tiers:
            from .minimap_turbo import TurboPlanner
            self.planner = TurboPlanner(self.dynamics, tier2=self.turbo_tiers == 2)
        self.drift_trial = DriftController(self.dt, config.sustained, config.countersteer)
        self.recovery = RecoveryController(self.dt)
        self.recovery_scene = self.scene_change = None
        self.rescue = False
        self.reacquire = deque(maxlen=3)
        self.course_points = deque(maxlen=max(3, policy_hz//6))
        self.course = None
        self.sector = "calibración"
        self.selected = None
        self.drift_reasons = Counter()
        self.countersteer_ticks = 0
        self.crossing_exit = None
        self.preview = None
        self.traffic_cap = float("inf")

    def action(self, *, external_recovery=False, experimental_prediction=False):
        m = self.motion
        scale = self.scale.value
        self.selected = None
        self.preview = None
        self.traffic_cap = float("inf")
        if self.adaptive is not None:
            self.adaptive.report = {}
        self.rescue = not external_recovery and self.recovery.step(m.sensor, self.gauge, self.scene_change)
        if self.rescue:
            self.after_rescue()
            self.reason = "rescate por atasco visual"
            return 0., 0.
        if not experimental_prediction and pose_uncertain(m, self.prediction_sigma_px):
            self.crossing_exit = None
            self.reason = "sin localización fiable"
            self.sector = "desconocido"
            self.goal = self.profile = None
            self.target_speed = 0.
            self.brake = bool(scale and m.x[3]/scale > 8.)
            self.steer, self.drift = self.drift_trial.step(0., "normal", False)
            return 0., self.steer
        if scale is None:
            return self.local_recovery("calibrando escala")
        speed = float(m.x[3]/scale)
        stopping = speed**2/(2*self.dynamics.brake_m_s2)+speed*.45
        look = stopping*scale+8.
        if self.turbo_tiers:
            self.planner.sigma_px = m.sigma
            look = max(look, speed*scale*(4.3 if self.turbo_tiers == 2 else 2.6)+6.)
        route = self.graph.preview(m.x[:2], m.x[2], np.clip(look, 19., 125. if self.turbo_tiers else 85.))
        self.preview = route
        if route is None or self.map.outside_px(m.x[:2]) > 2.:
            return self.local_recovery("reingreso / rama incierta")
        self.sector = route.sector
        self.traffic_cap = self.corridor.traffic_limit(m.x[:2], m.x[2], speed, scale, route)
        force = self.front.force if self.repel and self.front.center is not None else 0.
        valid = (self.gauge is not None and self.gauge >= 10. and m.missing < .10 and m.sigma < .85
                 and self.drift_trial.cooldown == 0.)
        sustain = (self.planner.persistent and self.drift and speed >= 10. and m.missing < .17
                   and m.sigma < 1.05 and (self.gauge is None or self.gauge >= 9.8))
        plan = self.planner.plan(route, m.x[:2], m.x[2], speed, scale, self.corridor, force,
                                 self.drift, valid, self.course,
                                 self.drift_trial.age, self.drift_trial.side,
                                 self.drift_trial.turn, self.drift_trial.release_left,
                                 self.drift_trial.target_hold, sustain)
        if (isinstance(self.graph, ObservedTrackGraph) and not self.drift
                and (not self.turbo_tiers or plan is None)
                and self.drift_trial.release_left == 0. and m.missing < .10
                and m.sigma < .85 and abs(force) < .38
                and (self.crossing_exit is not None or route.end == "junction"
                     or plan is None or (not plan.brake and plan.gas == 0.))
                and self.traffic_cap > max(5., speed)):
            trace = None
            if self.crossing_exit is not None:
                delta = self.crossing_exit-m.x[:2]
                length = np.linalg.norm(delta)
                if length > 1. and delta @ np.array([np.cos(m.x[2]), np.sin(m.x[2])]) > .9*length:
                    points = m.x[:2]+np.linspace(0., 1., max(3, int(length)+1))[:, None]*delta
                    if all(self.map.outside_px(p) <= 1. for p in points):
                        trace = points
                if trace is None:
                    self.crossing_exit = None
            if trace is None:
                trace = self.graph.straight_crossing(m.x[:2], m.x[2], m.x[3],
                                                     junction=route.end == "junction")
            if trace is not None:
                self.crossing_exit = trace[-1]
                self.goal, self.profile = trace[-1], trace
                self.target_speed = max(speed, 4.)*scale
                self.reason = "cruce · seguir de frente"
                self.brake = False
                self.steer, self.drift = self.drift_trial.step(0., "normal", False)
                return (.45 if speed < 5. else 0.), self.steer
        self.crossing_exit = None
        if plan is None:
            return self.local_recovery("sin arco alcanzable")
        limit = self.traffic_cap
        if limit < plan.target_m_s and speed > limit-.5:
            plan.target_m_s = limit
            plan.gas, plan.brake = 0., speed > limit+2.
            plan.reason, plan.drift, plan.drift_reason = "rival delante", "normal", "tráfico"
        if self.adaptive is not None:
            plan = self.adaptive.apply(self, plan, speed, scale, force, sustain)
        self.selected = plan
        self.goal, self.profile, self.brake = plan.goal, route.xy, plan.brake
        self.target_speed = plan.target_m_s*scale
        self.reason = f"{self.sector} · {plan.reason} · {route.end}"
        if plan.predicted is not None:
            # Apply the first turn that was actually checked by the rollout.
            self.steer = plan.steer
        else:
            self.steer += float(np.clip(plan.steer-self.steer, -10*self.dt, 10*self.dt))
        allowed = sustain if self.planner.persistent and self.drift else valid
        steer, self.drift = self.drift_trial.step(self.steer, plan.drift, allowed, plan.hold,
                                                 plan.drift_reason)
        self.countersteer_ticks += bool(self.drift and steer*self.drift_trial.side < -.001)
        reason = plan.drift_reason if plan.drift == "normal" or allowed else "sensor / velocidad"
        self.drift_reasons[reason] += 1
        return plan.gas, steer

    def local_recovery(self, reason):
        self.profile = None
        self.sector = "desconocido"
        self.target_speed = 0.
        gas, steer = LapDrive.action(self)
        self.reason = reason
        self.brake = bool(self.scale.value and self.motion.x[3]/self.scale.value > 13.
                          and gas < .2)
        steer, self.drift = self.drift_trial.step(steer, "normal", False, reason=reason)
        return (0. if self.brake else gas), steer

    def after_rescue(self):
        self.recovery_scene = self.scene_change = None
        self.crossing_exit = None
        self.graph.previous = None
        self.sector = "desconocido"
        self.goal = self.profile = None
        self.target_speed = 0.
        self.brake = self.drift = False
        self.drift_trial.reset()
        self.steer = 0.
        self.motion.x[3] = 0.
        self.motion.missing = .25
        self.reacquire.clear()
        self.course_points.clear()
        self.course = None

    def observe(self, hud, gas, steer, hide=False, frame=None):
        self.tracker_search.clear()
        self.steps += 1
        m, scale = self.motion, self.scale.value
        self.scene_change = None
        if frame is not None:
            self.gauge = read_speed_m_s(frame[..., ::-1])
            # Sample the world above and beside the kart, excluding the HUD.
            scene = frame[65:190:4, 155:485:4].astype(np.int16)
            if self.recovery_scene is not None:
                self.scene_change = float(np.mean(np.abs(scene-self.recovery_scene)))
            self.recovery_scene = scene
            if self.repel:
                self.front.observe(frame)
        else:
            self.recovery_scene = None
            self.gauge = None
        effective = self.drift_trial.turn if self.drift else steer
        if scale is not None:
            m.turn_gain = float(self.dynamics.max_curvature(m.x[3]/scale)/scale)
        m.predict(gas, effective, self.dt, brake=self.brake)
        if self.drift_trial.release_left > 0.:
            rate = self.dynamics.skid_visual_gain*self.drift_trial.turn/self.dynamics.skid_visual_time
            m.x[2] = wrap(m.x[2] + rate*min(self.dt, self.drift_trial.release_left))
        if self.drift or self.drift_trial.cooldown > 0:
            m.cov[2, 2] += .009
        if not hide:
            cost = self.detector.score(hud, self.name, edges=True)
            marker = locate_near(self.detector, hud, self.name, m, edges=True,
                                 diagnostics=self.tracker_search, cost=cost)
            accepted = marker is not None and m.update(marker)
            if marker is not None:
                self.tracker_search["outcome"] = "detectado" if accepted else "rechazado por filtro"
            if accepted:
                self.reacquire.clear()
            else:
                point = global_marker(cost, self.map.distance, self.detector.size//2)
                if point is None:
                    self.reacquire.clear()
                else:
                    gauge_px = (self.gauge or 0.)*(scale or 0.)
                    step_limit = max(m.x[3], gauge_px)*self.dt+2.
                    if self.reacquire and np.linalg.norm(point-self.reacquire[-1]) > step_limit:
                        self.reacquire.clear()
                    self.reacquire.append(point)
                self.tracker_search["global_streak"] = len(self.reacquire)
                if len(self.reacquire) == self.reacquire.maxlen:
                    delta = point-self.reacquire[0]
                    if np.linalg.norm(delta) >= 2. and gauge_px >= 3.:
                        m.x[2] = atan2(delta[1], delta[0])
                    m.x[:2] = np.asarray(point)+BIN_CENTER
                    m.cov[:2, :] = 0.
                    m.cov[:, :2] = 0.
                    m.cov[:2, :2] = np.eye(2)*.55**2
                    m.update(point)
                    self.tracker_search["outcome"] = "readquisicion global"
                    self.graph.previous = None
                    self.reacquire.clear()
                    self.course_points.clear()
                    self.course = None
        self.dynamics.observe_speed(m, self.gauge, scale)
        if m.sensor is not None:
            self.course_points.append(m.x[:2].copy())
            delta = self.course_points[-1]-self.course_points[0]
            if np.linalg.norm(delta) >= 1. and m.x[3] > 3.:
                angle = atan2(delta[1], delta[0])
                if abs(wrap(angle-m.x[2])) < .45:
                    self.course = m.x[2]+.5*wrap(angle-m.x[2])
                else:
                    self.course = None
        else:
            self.course_points.clear()
            self.course = None
        if (m.sensor is not None or isinstance(self.map, ObservedRibbon)) and self.steps % self.camera_sample_every == 0:
            self.map.add(hud, m.sensor)
        self.corridor.observe(hud, m.sensor)
        steady = not (self.brake or self.drift or self.drift_trial.cooldown > 0.)
        self.calibration.step(m, gas, steer if steady else 1., self.dt)
        if self.initial_scale is None:
            self.scale.observe(m.sensor, self.gauge if steady else None, self.dt, steer)


def new_map_memory(config, detector):
    return MapFusion(MapObserver(detector, config.traffic)) if config and config.observed_map else None


def make_visual_d3_driver(pulse, samples, detector, policy_hz, repel, config, fusion=None):
    if config.observed_map:
        if fusion is None:
            fusion = new_map_memory(config, detector)
            for sample in samples:
                fusion.observe(sample)
        motion = MotionFilter.from_pulse(pulse)
        base = (LapDrive(WorldDrive(motion, fusion.road, detector, pulse.name, policy_hz),
                         policy_hz, repel) if motion is not None else None)
    else:
        base = make_lap_driver(pulse, samples, detector, policy_hz, repel)
    if base is None:
        return None
    drive = VisualD3Drive(base, policy_hz, config, fusion)
    if isinstance(pulse, VisualD3Pulse):
        drive.scale.value = pulse.estimate_scale()
        drive.initial_scale = drive.scale.value
        if drive.scale.value is not None:
            drive.scale.estimates.append(drive.scale.value)
    return drive


class VisualD3Agent:
    """Standalone policy: only the image and the previously emitted action."""

    def __init__(self, config):
        config = config or {}
        self.config = VisualD3Config(**config)
        self.icons = MarkerTemplates()
        self.rear = list(templates(Path(__file__).resolve().parents[1] /
                                   "research_v4/kart_gallery/sin_fondo"))
        self.hz = 30
        self.reset()

    def reset(self):
        self.tick = 0
        self.samples = deque(maxlen=48)
        self.history, self.names = [], []
        self.pulse = self.drive = None
        self.fusion = new_map_memory(self.config, self.icons)
        self.last = None

    def act(self, rgb, *, external_recovery=False, marker_blackout=False, rolling_start=None,
            moving_recovery=None):
        frame = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        hud = crop_hud(frame)
        if self.tick % 6 == 0 and self.drive is None:
            self.samples.append(hud.copy())
            if self.fusion is not None:
                marker = self.pulse.marker if self.pulse else None
                if rolling_start is not None and rolling_start.marker is not None:
                    marker = tuple(np.rint(rolling_start.marker).astype(int))
                self.fusion.observe(hud, marker)
        if self.drive is not None and self.last is not None:
            self.drive.observe(hud, self.last["acceleration"], self.last["steer"],
                               hide=marker_blackout, frame=frame)
            if moving_recovery is not None:
                drive = self.drive
                if (not marker_blackout and drive.motion.missing >= .30
                        and drive.motion.sigma >= 1.1):
                    found = moving_recovery.observe(self, rgb, hud, global_marker)
                    if found is not None:
                        motion, fitted_scale = found
                        scale = drive.scale.value
                        if (scale is not None and abs(fitted_scale/scale-1.) <= .20
                                and drive.gauge is not None):
                            # Keep the original calibrated scale and actuator
                            # gain. The moving fit only repairs pose and speed.
                            motion.x[3] = drive.gauge*scale
                            motion.gain = drive.motion.gain
                            drive.motion = motion
                            drive.graph.previous = None
                            drive.course_points.clear()
                            drive.course = None
                            drive.reacquire.clear()
                            drive.tracker_search["outcome"] = "readquisicion en marcha"
                            moving_recovery.readquisitions += 1
                            moving_recovery.interrupt()
                else:
                    moving_recovery.interrupt()
        elif self.pulse is not None:
            if self.pulse.observe(rgb, hud):
                self.drive = make_visual_d3_driver(self.pulse, self.samples, self.icons,
                                                    self.hz, True, self.config, self.fusion)
                self.pulse = None
        elif rolling_start is not None:
            found = rolling_start.observe(self, rgb, hud, global_marker)
            if found is not None:
                motion, scale = found
                base = LapDrive(WorldDrive(motion, self.fusion.road, self.icons,
                                           rolling_start.name, self.hz), self.hz, True)
                self.drive = VisualD3Drive(base, self.hz, self.config, self.fusion)
                self.drive.initial_scale = self.drive.scale.value = scale
                self.drive.scale.estimates.append(scale)
                self.drive.gauge = read_speed_m_s(rgb)
        else:
            _, name, marker, ms = observe_start(rgb, self.tick, self.icons, self.rear,
                                                 self.names, self.history, early=True)
            self.history = self.history[-5:]
            if marker is not None and ms is not None and ms > 0:
                self.pulse = VisualD3Pulse(self.icons, name, marker, ms, self.hz)
        self.tick += 1
        previous_skid = (self.drive.drift_trial.age if self.drive and self.drive.drift else 0.)
        gas, steer = (self.drive.action(external_recovery=external_recovery,
                                       experimental_prediction=marker_blackout) if self.drive
                      else (GAS if self.pulse else 0., 0.))
        if self.drive and self.drive.adaptive is not None:
            self.drive.adaptive.observe_applied(self.drive, previous_skid)
        if self.drive and self.drive.turbo_tiers:
            from .minimap_turbo import bonus_level
            planner = self.drive.planner
            planner.boost_left = max(0., planner.boost_left-self.drive.dt)
            if self.drive.rescue:
                planner.boost_left = 0.
            elif previous_skid and not self.drive.drift and not self.drive.brake:
                tier = bonus_level(previous_skid)
                if tier and (self.drive.gauge or 0.) >= 10.:
                    self.drive.turbo_releases[tier] += 1
                    planner.boost_left, planner.boost_extra = (4., 6.5) if tier == 2 else (3., 4.5)
        self.last = dict(acceleration=gas, steer=steer, brake=bool(self.drive and self.drive.brake),
                         drift=bool(self.drive and self.drive.drift), nitro=False, fire=False,
                         rescue=bool(self.drive and self.drive.rescue))
        return self.last.copy()

    def close(self):
        self.reset()
