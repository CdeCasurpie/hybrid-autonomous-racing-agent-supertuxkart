"""Finite-horizon visual speed envelope and feasible turn selection."""
from dataclasses import dataclass
from math import atan2, cos, sin

import numpy as np

from .minimap_d3_control import skid_command
from .minimap_d3_state import VehicleState
from .minimap_world import wrap


@dataclass
class PlanDecision:
    goal: np.ndarray
    steer: float
    gas: float
    brake: bool
    target_m_s: float
    drift: str
    reason: str
    drift_reason: str = "desactivado"
    predicted: np.ndarray | None = None
    hold: float = 0.


@dataclass
class SkidRollout:
    goal: np.ndarray
    turn: float
    path: np.ndarray
    progress: float
    risk: float
    hold: float
    stations: list | None = None


def speed_envelope(route, scale, dynamics, speed_limit):
    """Limit speed by future curvature, not by an arbitrary preview cut."""
    speeds = np.linspace(0., 45. if speed_limit is None else speed_limit, 61)
    usable = .88*dynamics.max_curvature(speeds)
    caps = np.interp(abs(route.curvature)*scale, usable[::-1], speeds[::-1])
    if speed_limit is None:
        caps[abs(route.curvature)*scale <= usable[-1]] = np.inf
    caps = np.maximum(caps, 5.)
    if route.end != "horizon":
        caps[-1] = min(caps[-1], 5.)
    ds = np.diff(route.s)/scale
    for i in range(len(caps)-2, -1, -1):
        caps[i] = min(caps[i], (caps[i+1]**2 + 2*dynamics.brake_m_s2*ds[i])**.5)
    return caps


class D3Planner:
    def __init__(self, dynamics, speed_limit=32., drift="auto", persistent=False, countersteer=True):
        self.dynamics = dynamics
        self.speed_limit = speed_limit
        # Keep motor saturation in the rollout model, separate from a
        # policy speed cap that can suppress the actual throttle command.
        self.motor_speed = 32. if speed_limit is None else speed_limit
        self.drift = drift
        self.persistent = persistent
        self.countersteer = countersteer

    def _sustained_rollout(self, route, initial, scale, ribbon, anchor, force, pedal,
                           side=0, hold=0., bonus=False, *, horizon=65, certify=None,
                           pedal_after=None, second_hold=0., dynamics=None, first_desired=None):
        """Simulate a hold followed by release and settling, not just entry."""
        dynamics = dynamics or self.dynamics
        cursor, state = anchor, initial
        trace = [initial.xy]
        goal = first = None
        risk = 0.
        # Keep the control events on the 30 Hz lattice; integrate in at most
        # three decisions per step, splitting at release.
        elapsed_frames = 0
        hold_frames = round(hold*30)
        second_start = hold_frames+23
        second_end = second_start+round(second_hold*30)
        second_side = 0
        stations = [(0., 0.)] if certify is not None else None
        while elapsed_frames < horizon:
            second = bool(second_hold and second_start <= elapsed_frames < second_end)
            skid = bool(side and elapsed_frames < hold_frames or second)
            frames = min(3, horizon-elapsed_frames)
            boundaries = (hold_frames, second_start, second_end) if second_hold else (hold_frames,)
            frames = min([frames]+[boundary-elapsed_frames for boundary in boundaries
                                  if boundary > elapsed_frames])
            dt = frames/30
            look = int(np.clip(4.5+.40*state.speed*scale, 5, 13))
            aim = route.xy[min(cursor+look, len(route.xy)-1)]
            delta = aim-state.xy
            rel = wrap(atan2(delta[1], delta[0])-state.heading)
            if abs(rel) > 1.08:
                return None
            desired = float(np.clip(2.24*sin(rel)*scale /
                                    (max(1., np.hypot(*delta))*dynamics.max_curvature(state.speed))
                                    + .35*force*max(0., 1.-elapsed_frames/36), -1., 1.))
            # Account for rotation already scheduled by a release; if this
            # action releases, include the rate from the last effective turn.
            if not skid and (state.release_left > 0. or state.skid_age > 0.):
                left = state.release_left or min(state.skid_age, self.dynamics.skid_visual_time)
                rate = (state.release_yaw_rate if state.release_left else
                        self.dynamics.skid_visual_gain*state.skid_turn/self.dynamics.skid_visual_time)
                max_yaw_rate = dynamics.max_curvature(state.speed)*max(state.speed, 2.)
                desired = float(np.clip(desired-rate/max_yaw_rate*min(1., left/.28), -1., 1.))
            if elapsed_frames == 0 and first_desired is not None:
                desired = first_desired
            if skid:
                entering = state.skid_age <= 0.
                if second and not second_side:
                    second_side = 1 if desired > 0 else -1
                active_side = second_side if second else side
                low = .50 if entering or not self.countersteer else .20
                if state.speed < 10. or state.release_left > 0. or desired*active_side < -.13:
                    return None
                if entering and not .30 <= desired*active_side <= .94:
                    return None
                desired = active_side*float(np.clip(active_side*desired, low, .80))
                steer = skid_command(desired, 0 if entering else active_side, self.countersteer)
            else:
                steer = desired
            if first is None:
                goal, first = aim, desired
            current_pedal = pedal_after if pedal_after is not None and not skid else pedal
            state = dynamics.predict(state, steer, current_pedal == "gas", current_pedal == "freno",
                                           skid, scale, dt, self.motor_speed, assume_bonus=bonus)
            elapsed_frames += frames
            trace.append(state.xy)
            start = max(anchor, cursor-1)
            local = route.xy[start:cursor+8]
            distances = np.linalg.norm(local-state.xy, axis=1)
            best = int(np.argmin(distances))
            cursor = max(cursor, start+best)
            outside = ribbon.outside_px(state.xy)
            lateral = float(distances[best])
            if lateral > 2.50 or outside > 1.:
                return None
            if certify is not None:
                if not certify(state, elapsed_frames/30, lateral):
                    return None
                stations.append((elapsed_frames/30, float(route.s[cursor]-route.s[anchor])/scale))
            risk = max(risk, lateral/2.5, outside)
            remaining = route.s[-1]-route.s[cursor]
            if remaining < 2.:
                if (route.end != "horizon" and state.speed > 5.) or (
                        side and (elapsed_frames <= hold_frames or state.release_left > 0.)):
                    return None
                settle_end = (second_end if second_hold else hold_frames)+21
                if certify is not None and (side or second_hold) and elapsed_frames < settle_end:
                    return None
                break
            if route.end != "horizon" and state.speed > 6.:
                available = remaining/scale
                if state.speed**2-25. > 2*self.dynamics.brake_m_s2*available:
                    return None
        return SkidRollout(goal, first, np.asarray(trace), float(route.s[cursor]-route.s[anchor]),
                           risk, hold, stations)

    def _persistent_plan(self, route, pos, heading, speed, scale, ribbon, anchor, force,
                         drift_active, drift_ready, course, age, side, turn, release, target_hold,
                         allow_continue):
        initial = VehicleState(pos, heading, heading if course is None else course, speed,
                               age if drift_active else 0., release, side, turn,
                               self.dynamics.skid_visual_gain*turn/self.dynamics.skid_visual_time)
        route_side = {"izquierda": -1, "derecha": 1}.get(route.sector, 0)
        skid_side = side if drift_active else route_side
        holds = []
        curve_end = min(route.curve_end, len(route.s)-1)
        known = (route.s[-1]-route.s[anchor])/max(scale*speed, .1)
        curve_time = (route.s[curve_end]-route.s[anchor])/max(scale*speed, .1)
        may_start = drift_ready and route_side and curve_time >= .20 and abs(force) < .22
        if self.drift != "off" and skid_side and (may_start if not drift_active else allow_continue):
            totals = [.34, .62, .86, 1.13, 1.37] if self.drift == "auto" else [.24, .34]
            if drift_active and target_hold > age:
                totals.append(target_hold)
            holds = sorted({round((total-(age if drift_active else 0.))*30)/30
                            for total in totals
                            if total > (age if drift_active else 0.)+1/60
                            and total-(age if drift_active else 0.)+.25 <= known}, reverse=True)
        for pedal in ("gas", "costa", "freno"):
            if pedal == "gas" and self.speed_limit is not None and speed >= self.speed_limit:
                continue
            normal = self._sustained_rollout(route, initial, scale, ribbon, anchor, force, pedal)
            candidate = None
            candidate_total = 0.
            if pedal != "freno":
                for remaining in holds:
                    total = initial.skid_age+remaining
                    skid = self._sustained_rollout(route, initial, scale, ribbon, anchor, force,
                                                  pedal, skid_side, remaining)
                    if skid is None:
                        continue
                    if total > 1.:
                        charged = self._sustained_rollout(route, initial, scale, ribbon, anchor, force,
                                                        pedal, skid_side, remaining, bonus=True)
                        if charged is None:
                            continue
                    # Do not abandon a viable active hold for a tiny gain.
                    # When opening a new skid, require comparable progress
                    # and small enough corridor risk.
                    if normal is not None and (skid.progress < normal.progress-(2. if drift_active else 1.)
                                               or skid.risk > max(.75, normal.risk+.22)):
                        continue
                    candidate, candidate_total = skid, total
                    break
            if candidate is not None:
                mode = "bonus" if candidate_total > 1. else "sostenido"
                why = "mantener lado" if drift_active else "entrada y salida viables"
                return PlanDecision(candidate.goal, candidate.turn, float(pedal == "gas"), False,
                                    speed, mode, pedal, why, candidate.path, candidate_total)
            if normal is not None:
                if initial.skid_age > 1.:
                    charged = self._sustained_rollout(route, initial, scale, ribbon, anchor, force,
                                                     pedal, bonus=True)
                    if charged is None:
                        continue
                why = ("soltar: fin de plan" if drift_active and not holds else
                       "soltar: sostener no mejora la salida" if drift_active else
                       "giro normal viable")
                return PlanDecision(normal.goal, normal.turn, float(pedal == "gas"), pedal == "freno",
                                    speed, "normal", pedal, why, normal.path)
        return None

    def _rollout(self, route, initial, scale, ribbon, anchor, force, action, side=0, hold=0.):
        dt, state = .12, initial
        trace = [initial.xy]
        cursor = anchor
        first = None
        for j in range(12):
            look_px = int(np.clip(4.5+.40*state.speed*scale, 5, 13))
            goal = route.xy[min(cursor+look_px, len(route.xy)-1)]
            dx, dy = goal-state.xy
            rel = wrap(atan2(dy, dx)-state.heading)
            if abs(rel) > 1.05:
                return None
            kappa = 2*sin(rel)*scale/max(1., np.hypot(dx, dy))
            desired = float(np.clip(1.12*kappa/self.dynamics.max_curvature(state.speed)
                                    + .35*force*(1.-j/12), -1., 1.))
            skid = side != 0 and j*dt < hold
            if skid:
                # A predicted countersteer or a demand outside the API's
                # same-side range means this hold length is not executable.
                if desired*side < .40 or desired*side > .87 or state.speed < 10.:
                    return None
                desired = side*float(np.clip(desired*side, .50, .80))
                command = skid_command(desired)
            else:
                command = desired
            if first is None:
                first = goal, desired
            state = self.dynamics.predict(state, command, action == "gas", action == "freno",
                                           skid, scale, dt, self.motor_speed)
            trace.append(state.xy)
            # Match only a contiguous forward segment, not a crossing branch.
            first_index = max(anchor, cursor-1)
            local = route.xy[first_index:cursor+6]
            distances = np.linalg.norm(local-state.xy, axis=1)
            best = int(np.argmin(distances))
            cursor = max(cursor, first_index+best)
            if distances[best] > (1.95 if side else 2.45) or ribbon.outside_px(state.xy) > 1.:
                return None
            remaining = route.s[-1]-route.s[cursor]
            if remaining < 2.:
                if route.end != "horizon" and state.speed > 5.:
                    return None
                break
        return first, np.asarray(trace)

    def _drive_rollouts(self, route, pos, heading, speed, scale, ribbon, anchor, force,
                        drift_active, drift_ready, course, skid_age, skid_side, skid_turn, release):
        side = {"izquierda": -1, "derecha": 1}.get(route.sector, 0)
        state = VehicleState(pos, heading, heading if course is None else course, speed,
                             skid_age if drift_active else 0., release, skid_side, skid_turn,
                             self.dynamics.skid_visual_gain*skid_turn/self.dynamics.skid_visual_time)
        curve_distance = route.s[min(route.curve_end, len(route.s)-1)] - route.s[anchor]
        curve_time = curve_distance/max(.01, speed*scale)
        holds = []
        if (side and drift_ready and (not drift_active or side == skid_side)
                and curve_time >= .24 and abs(force) < .22):
            if self.drift == "auto" and curve_time >= 1.18:
                holds.append(("bonus", 1.08))
            holds.append(("corto", .24))
        for pedal in ("gas", "costa", "freno"):
            if pedal == "gas" and self.speed_limit is not None and speed >= self.speed_limit:
                continue
            if pedal != "freno":
                for mode, seconds in holds:
                    got = self._rollout(route, state, scale, ribbon, anchor, force, pedal, side, seconds)
                    if got is not None:
                        (goal, steer), trace = got
                        return PlanDecision(goal, steer, float(pedal == "gas"), False, speed,
                                            mode, pedal, "derrape viable en simulación", trace)
            got = self._rollout(route, state, scale, ribbon, anchor, force, pedal)
            if got is not None:
                (goal, steer), trace = got
                why = "gas viable sin derrape" if pedal == "gas" else "arcos con gas rechazados"
                if pedal == "freno":
                    why = "gas y costa fuera del corredor"
                return PlanDecision(goal, steer, float(pedal == "gas"), pedal == "freno", speed,
                                    "normal", pedal, why, trace)
        return None

    def plan(self, route, pos, heading, speed, scale, ribbon, force, drift_active, drift_ready=True,
             course=None, skid_age=0., skid_side=0, skid_turn=0., release=0., target_hold=0.,
             allow_continue=True):
        if len(route.xy) < 4:
            return None
        forward = np.array([cos(heading), sin(heading)])
        caps = speed_envelope(route, scale, self.dynamics, self.speed_limit)
        offsets = route.xy-pos
        lateral = offsets @ np.array([-forward[1], forward[0]])
        ahead = offsets @ forward
        norms = np.einsum("ij,ij->i", offsets, offsets)
        anchor = int(np.argmin(norms))
        if self.persistent:
            rollout = self._persistent_plan(route, pos, heading, speed, scale, ribbon, anchor, force,
                                            drift_active, drift_ready, course, skid_age, skid_side,
                                            skid_turn, release, target_hold, allow_continue)
            if rollout is not None:
                return rollout
        elif self.drift != "off":
            rollout = self._drive_rollouts(route, pos, heading, speed, scale, ribbon, anchor,
                                          force, drift_active, drift_ready, course, skid_age,
                                          skid_side, skid_turn, release)
            if rollout is not None:
                return rollout
        curvature = 2*lateral/np.maximum(norms, 1.)
        # Look ahead further at pace, but never cut beyond the known line.
        limit = min(len(ahead)-1, int(np.clip(4.+.49*speed*scale, 5, 15)))
        aim = None
        for i in range(3, limit+1):
            if ahead[i] < 1 or abs(lateral[i]) > ahead[i]:
                break
            k = curvature[i]
            distance = (2*atan2(lateral[i], ahead[i])/k) if abs(k) > 1e-5 else ahead[i]
            stations = distance*np.array([.30, .55, .8, 1.])
            arc = (stations[:, None]*forward if abs(k) <= 1e-5 else
                   np.sin(k*stations)[:, None]/k*forward
                   + (1-np.cos(k*stations))[:, None]/k*np.array([-forward[1], forward[0]]))
            if max(ribbon.outside_px(p) for p in pos+arc) > 1.35:
                break
            aim = i
        if aim is None:
            return None
        need = float(curvature[aim]*scale/self.dynamics.max_curvature(speed))
        # Use front evidence as a bounded correction, not as a blanket cap.
        steer = float(np.clip(1.12*need + .50*force, -1., 1.))
        target = float(caps[anchor])
        coast = speed > target-.65
        brake = speed > target+1.1
        distance = (route.s[anchor:] - route.s[anchor])/scale
        coasting = np.sqrt(np.maximum(0., speed**2 - 2*self.dynamics.coast_m_s2*distance))
        near = distance <= max(6., speed*.55)
        if np.any((coasting > caps[anchor:]+1.2) & near):
            brake = True
        drift_reason = "desactivado" if self.drift == "off" else "ningún arco válido; perfil de respaldo"
        reason = "freno" if brake else "costa" if coast else "gas"
        return PlanDecision(route.xy[aim], steer, float(not (brake or coast)), brake,
                            target, "normal", reason, drift_reason)
