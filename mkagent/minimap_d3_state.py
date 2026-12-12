"""Metric dynamics priors for the external control interface."""
from dataclasses import dataclass
from math import cos, exp, sin

import numpy as np

from .minimap_d3_control import skid_turn as effective_skid_turn
from .minimap_world import wrap


@dataclass
class VehicleState:
    xy: np.ndarray
    heading: float
    course: float
    speed: float
    skid_age: float = 0.
    release_left: float = 0.
    side: int = 0
    skid_turn: float = 0.
    release_yaw_rate: float = 0.
    boost_left: float = 0.
    boost_extra: float = 4.5


@dataclass(frozen=True)
class KartDynamics:
    # Public kart characteristics (light/medium/heavy); rollout gains are
    # conservative engineering priors, not fitted native telemetry.
    radius_factor: float = 1.15
    brake_m_s2: float = 6.
    coast_m_s2: float = 1.5
    accel_m_s2: float = 5.8
    skid_drag_m_s2: float = 0.
    skid_course_tau: float = .045
    skid_visual_time: float = .7
    skid_visual_gain: float = 1.25
    persistent_skid: bool = False

    @classmethod
    def for_kart(cls, name, persistent_skid=False):
        return cls(radius_factor={"amanda": 1.30, "tux": 1.15}.get(name, 1.30),
                   persistent_skid=persistent_skid)

    def max_curvature(self, speed):
        radius = self.radius_factor*np.interp(speed, [0, 10, 25, 45], [2, 7.5, 15, 30])
        return np.sin(1/radius)

    def predict(self, state, steer, gas, brake, skid, scale, dt, speed_limit, assume_bonus=False):
        """Advance a local 2-D rollout using the external action semantics.

        Longitudinal and course-lag coefficients are priors. No artificial
        steering multiplier is applied. Bonus is an optional release-risk
        scenario, never assumed just because the button is down.
        """
        speed = state.speed
        side = state.side
        age, release = state.skid_age, state.release_left
        skid_turn, yaw_rate = state.skid_turn, state.release_yaw_rate
        boost_left = max(0., state.boost_left-dt)
        boost_extra = state.boost_extra
        yaw_extra = 0.
        broken = speed < 10.
        if (brake or broken or (self.persistent_skid and release > 0.) or
                (not self.persistent_skid and (not steer or (age > 0 and steer*side <= 0)))):
            skid = False
        if skid:
            if not self.persistent_skid or age <= 0.:
                side = 1 if steer > 0 else -1
            age += dt
            release = 0.
            turn = effective_skid_turn(side, steer)
            skid_turn, yaw_rate = turn, 0.
        else:
            if age > 0:
                release = 0. if broken and self.persistent_skid else min(age, self.skid_visual_time)
                yaw_rate = self.skid_visual_gain*skid_turn/self.skid_visual_time
                if self.persistent_skid and assume_bonus and age > 1. and not broken:
                    second = assume_bonus == 2 and age > 3.+1e-6
                    boost_extra = 6.5 if second else 4.5
                    speed = max(speed, min(speed+boost_extra*.5, speed_limit+boost_extra))
                    boost_left = 4. if second else 3.
            yaw_extra = yaw_rate*min(release, dt)
            release = max(0., release-dt)
            age = 0.
            turn = steer
        cap = speed_limit+(boost_extra if boost_left else 0.)
        acceleration = (-self.brake_m_s2 if brake else
                        self.accel_m_s2*max(0., 1.-(speed/cap)**2) if gas else
                        -self.coast_m_s2)
        if skid:
            acceleration -= self.skid_drag_m_s2
        next_speed = max(0., speed+dt*acceleration)
        distance = .5*(speed+next_speed)*dt
        heading = wrap(state.heading + turn*self.max_curvature(speed)*distance + yaw_extra)
        lag = self.skid_course_tau if skid or release > 0. else .045
        course = wrap(state.course + (1.-exp(-dt/lag))*wrap(heading-state.course))
        mid = state.course + .5*wrap(course-state.course)
        xy = state.xy + (distance*scale)*np.array([cos(mid), sin(mid)])
        return VehicleState(xy, heading, course, next_speed, age, release, side, skid_turn,
                            yaw_rate, boost_left, boost_extra)

    def observe_speed(self, motion, gauge, scale):
        if gauge is None or scale is None:
            return
        # Scalar Kalman update for the HUD speed, in the filter's own units.
        variance = (.45*scale)**2 + (.06*gauge*scale)**2
        cov = motion.cov.copy()
        gain = cov[:, 3]/(cov[3, 3]+variance)
        motion.x += gain*(scale*gauge-motion.x[3])
        motion.x[2] = wrap(motion.x[2])
        motion.x[3] = max(0., motion.x[3])
        motion.cov -= np.outer(gain, cov[3])
