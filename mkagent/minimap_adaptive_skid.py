"""A release-only experiment layered on the original VisualD3 plan."""
from dataclasses import replace
from math import atan2, cos, sin

import numpy as np

from .minimap_d3_state import VehicleState
from .minimap_turbo import bonus_level, time_to_station
from .minimap_world import wrap


def remaining_curve(route, anchor, side, scale):
    """Stay on the ordered branch; ignore brief gaps in curvature."""
    quiet = 0
    for i in range(anchor+1, len(route.s)):
        k = side*float(route.curvature[i])
        if k < -.035:
            return (route.s[i]-route.s[anchor])/scale, "contracurva"
        quiet = quiet+1 if k < .018 else 0
        if quiet >= 4:
            return (route.s[i-quiet+1]-route.s[anchor])/scale, "recta"
    return (route.s[-1]-route.s[anchor])/scale, route.end


def common_split(base, trial, base_hold, trial_hold):
    """Compare at one station reached after both release/initial-push phases."""
    # At least .85 s after releasing in each simulation (includes settling).
    a, b = np.asarray(base.stations), np.asarray(trial.stations)
    if a[-1, 0] < base_hold+.85 or b[-1, 0] < trial_hold+.85:
        return None
    lo = max(np.interp(base_hold+.85, a[:, 0], a[:, 1]),
             np.interp(trial_hold+.85, b[:, 0], b[:, 1]))
    hi = min(a[-1, 1], b[-1, 1])
    target = hi-1.
    if target <= lo+1.:
        return None
    return float(target), time_to_station(base.stations, target)-time_to_station(trial.stations, target)


class AdaptiveSkid:
    def __init__(self, tier=1, shadow=False):
        self.tier, self.shadow = tier, shadow
        self.report = {}
        self.boost_left = self.boost_extra = 0.

    def apply(self, drive, plan, speed, scale, force, sustain):
        trial, motion, route = drive.drift_trial, drive.motion, drive.preview
        if not drive.drift:
            return plan
        age, side = trial.age, trial.side
        d = self.report = dict(age=round(age, 3), side=side, verdict="base")

        def keep(why):
            d["verdict"] = why
            return plan

        if plan is None or plan.reason == "rival delante":
            return keep("sin plan base fiable")
        if not sustain or motion.sensor is None or drive.gauge is None or drive.gauge < 10.:
            return keep("tracking/velocidad insuficiente")
        anchor = int(np.argmin(np.linalg.norm(route.xy-motion.x[:2], axis=1)))
        if anchor+3 >= len(route.xy):
            return keep("ruta agotada")
        tangent = route.xy[anchor+3]-route.xy[anchor]
        course = float(motion.x[2]) if drive.course is None else drive.course
        distance, end = remaining_curve(route, anchor, side, scale)
        useful = distance/max(speed, 1.)
        alignment = abs(wrap(atan2(tangent[1], tangent[0])-course))
        d.update(distance_m=round(float(distance), 2), seconds_left=round(float(useful), 2),
                 end=end, alignment=round(alignment, 3), base_hold=round(plan.hold, 3))
        if alignment > .50 or abs(force) > .22:
            return keep("rumbo o frontal contradice ruta")

        base_hold = max(1/30, plan.hold-age) if plan.drift != "normal" else 0.
        base_pedal = "freno" if plan.brake else "gas" if plan.gas else "costa"
        initial = VehicleState(motion.x[:2], motion.x[2], course, speed, age, 0.,
                               side, trial.turn, 0., self.boost_left, self.boost_extra)
        if self.tier == 2 and 1.+1e-6 < age < 3.067:
            hold = max(1, int(np.ceil((3.067-age)*30)))/30
            # Unlike the short extensions below, look all the way to level 2
            # before paying the opportunity cost of giving up level 1.
            if route.end == "junction" or not side or useful < hold:
                d["tier2"] = "curva observada insuficiente"
            else:
                def margin(state, elapsed, lateral):
                    normal = np.array([-sin(state.course), cos(state.course)])
                    pad = .45*scale+.30*motion.sigma
                    return (lateral+pad <= 2.5 and all(
                        drive.corridor.outside_px(state.xy+sign*normal*pad) <= .40
                        for sign in (-1, 0, 1)))

                d["tier2"] = "trayectoria o salida sin margen"
                for pedal in ("gas", "costa"):
                    args = route, initial, scale, drive.corridor, anchor, force, pedal, side, hold
                    opts = dict(horizon=round((hold+1.)*30), certify=margin, pedal_after=pedal)
                    charged = drive.planner._sustained_rollout(*args, bonus=2, **opts)
                    if charged is None or charged.stations[-1][0] < hold+.85:
                        continue
                    if np.interp(hold, *np.asarray(charged.stations).T) > distance:
                        d["tier2"] = "nivel 2 caería después de la curva"
                        continue
                    uncharged = drive.planner._sustained_rollout(*args, bonus=False, **opts)
                    if uncharged is None or uncharged.stations[-1][0] < hold+.85:
                        continue
                    d.update(verdict="sostener hacia turbo 2", tier2="viable",
                             hold=round(hold, 3))
                    if self.shadow:
                        return plan
                    return replace(plan, steer=charged.turn, goal=charged.goal,
                                   predicted=charged.path, drift="bonus", hold=age+hold,
                                   gas=float(pedal == "gas"), brake=False,
                                   reason="adaptativo: cargar turbo 2",
                                   drift_reason="nivel 2 con salida viable")
        options = {(0., base_pedal), (0., "costa")}
        # A short rolling extension, never a three-second commitment.
        # Only an observed continuation of the same turn can justify it.
        if route.end != "junction" and useful >= .32 and side:
            for h in (max(base_hold, 0.)+.10, max(base_hold, 0.)+.20):
                if h <= min(.55, useful-.20):
                    options.add((h, "gas" if plan.gas else "costa"))
            for threshold in (1., 3.)[:self.tier]:
                h = threshold+.067-age
                if 0. < h <= min(.55, useful-.20):
                    options.add((h, "gas" if plan.gas else "costa"))
        if self.tier == 1:
            options = {(h, p) for h, p in options if not h or age+h < 3.}

        def simulate(hold, pedal, boosted, *, base=False):
            # Use the exact baseline steering on the first simulated decision.
            return drive.planner._sustained_rollout(
                route, initial, scale, drive.corridor, anchor, force, pedal,
                side if hold else 0, hold, bonus=self.tier if boosted else False,
                horizon=70, certify=lambda *_: True,
                first_desired=plan.steer if base else None)

        if plan.predicted is None or base_hold > 1.25:
            return keep("base sin simulación comparable")
        base = simulate(base_hold, base_pedal, True, base=True)
        base_no = simulate(base_hold, base_pedal, False, base=True)
        if base is None or base_no is None:
            return keep("sin salida base comparable")
        best, why = None, "sin ventaja medible"
        for hold, pedal in sorted(options):
            if abs(hold-base_hold) < .025 and pedal == base_pedal:
                continue
            candidate = simulate(hold, pedal, True)
            without = simulate(hold, pedal, False)
            if candidate is None or without is None:
                why = "arco o liberación no viable"
                continue
            if max(candidate.risk, without.risk) > max(base.risk, base_no.risk)+.02:
                why = "menos margen que el clásico"
                continue
            gain = common_split(base, candidate, base_hold, hold)
            if gain is None:
                why = "sin punto común tras el empuje"
                continue
            target, seconds = gain
            no_bonus = time_to_station(base_no.stations, target)-time_to_station(without.stations, target)
            if seconds < .09 or not np.isfinite(no_bonus) or no_bonus < -.11:
                continue
            if best is None or seconds > best[0]:
                best = seconds, hold, pedal, candidate, target
        if best is None:
            return keep(why)
        gain, hold, pedal, candidate, target = best
        label = "sostener" if hold else "soltar"
        d.update(verdict=label, hold=round(hold, 3), gain_s=round(gain, 3), station_m=round(target, 2))
        if self.shadow:
            return plan
        return replace(plan, steer=candidate.turn, goal=candidate.goal, predicted=candidate.path,
                       drift=("bonus" if bonus_level(age+hold) else "sostenido") if hold else "normal",
                       hold=age+hold if hold else 0., gas=float(pedal == "gas"), brake=pedal == "freno",
                       reason=f"adaptativo: {label}", drift_reason=f"{label} ({gain:+.2f}s estimados)")

    def observe_applied(self, drive, previous_age):
        self.boost_left = max(0., self.boost_left-drive.dt)
        if drive.rescue or drive.gauge is None:
            self.boost_left = 0.
        if previous_age and not drive.drift and not drive.brake and (drive.gauge or 0.) >= 10.:
            level = bonus_level(previous_age)
            if level:
                self.boost_left, self.boost_extra = (4., 6.5) if level == 2 else (3., 4.5)
