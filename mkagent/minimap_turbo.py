"""Opt-in VisualD3 time-to-station planner for sustained skid bonuses."""
from dataclasses import replace
from math import cos, sin

import numpy as np

from .minimap_d3_plan import D3Planner, PlanDecision
from .minimap_d3_state import VehicleState


def bonus_level(age):
    # The native threshold is strict, and float accumulation can land above it.
    return 2 if age > 3.+1e-6 else 1 if age > 1.+1e-6 else 0


def time_to_station(stations, target):
    if not stations or stations[-1][1] < target:
        return float("inf")
    for (t0, s0), (t1, s1) in zip(stations, stations[1:]):
        if s0 <= target <= s1 and s1 > s0:
            return t0+(t1-t0)*(target-s0)/(s1-s0)
    return float("inf")


class TurboPlanner(D3Planner):
    """Score feasible maneuvers at one shared route station, not on button time."""

    def __init__(self, dynamics, *, tier2=True):
        super().__init__(dynamics, None, "auto", True, False)
        self.tier2 = tier2
        self.sigma_px = 0.
        self.boost_left = 0.
        self.boost_extra = 0.

    def _persistent_plan(self, route, pos, heading, speed, scale, ribbon, anchor, force,
                         drift_active, drift_ready, course, age, side, turn, release,
                         target_hold, allow_continue):
        initial = VehicleState(pos, heading, heading if course is None else course, speed,
                               age if drift_active else 0., release, side, turn,
                               self.dynamics.skid_visual_gain*turn/self.dynamics.skid_visual_time,
                               self.boost_left, self.boost_extra)
        available = float(route.s[-1]-route.s[anchor])/scale
        route_side = {"izquierda": -1, "derecha": 1}.get(route.sector, 0)
        direction = side if drift_active else route_side
        may_hold = direction and (allow_continue if drift_active else drift_ready and abs(force) < .22)
        long = self.tier2 and may_hold and route.end == "horizon" and available >= max(20., speed*3.6)
        target = min(available-3./scale, max(6., speed*(3.55 if long else 1.55)))
        if target <= 2.:
            return None
        horizon = 138 if long else 78
        candidates = [(pedal, 0., None, 0.) for pedal in ("gas", "costa", "freno")]
        if long and drift_active and bonus_level(initial.skid_age) == 1:
            candidates.append(("gas", 0., "gas", 1.10))
        if may_hold:
            totals = [.34, .68, 1.10, 1.32] + ([3.10, 3.27] if long else [])
            if drift_active and target_hold > age:
                totals.append(target_hold)
            for total in set(totals):
                hold = round((total-initial.skid_age)*30)/30
                if hold > 0. and hold+.7 <= horizon/30:
                    candidates += [("gas", hold, "gas", 0.), ("costa", hold, "gas", 0.)]
                    if long and bonus_level(initial.skid_age+hold) == 1 and hold+2.6 < horizon/30:
                        candidates.append(("gas", hold, "gas", 1.10))

        def certify(state, t, lateral):
            # Raster ribbon is a proxy, not a surveyed physical road edge.
            # Sample both sides of the moving footprint and grow its margin.
            normal = np.array([-sin(state.course), cos(state.course)])
            pad = .46*scale+.43*self.sigma_px+min(.65, .19*t)
            return (lateral+pad <= 2.7 and all(
                ribbon.outside_px(state.xy+sign*normal*pad) <= .40 for sign in (-1, 0, 1)))

        ranked = []
        for pedal, hold, after, second in candidates:
            use_side = direction if hold else 0
            args = route, initial, scale, ribbon, anchor, force, pedal, use_side, hold
            opts = dict(horizon=horizon, certify=certify, pedal_after=after, second_hold=second)
            run = self._sustained_rollout(*args, bonus=2 if self.tier2 else 1, **opts)
            if run is None:
                continue
            tier = bonus_level(initial.skid_age+hold)
            worst = run
            if tier:
                worst = self._sustained_rollout(*args, bonus=False, **opts)
                if worst is None:
                    continue
            arrival, conservative = (time_to_station(r.stations, target) for r in (run, worst))
            # No gain just for pressing drift: charge must improve the same split.
            penalty = .075*run.risk + (.075 if hold and not drift_active else 0.)
            if np.isfinite(arrival):
                score = (0, arrival+.25*(min(horizon/30, conservative)-arrival)+penalty)
            else:
                score = (1, -min(run.progress, worst.progress)/scale+penalty)
            ranked.append((score, pedal, hold, run, tier, second))
        best = None
        for candidate in sorted(ranked, key=lambda c: c[0]):
            _, pedal, hold, run, tier, second = candidate
            if hold or second or drift_active:
                yaw_error = min(.07, .02+.028*self.sigma_px)
                # Recheck the first-choice maneuver with weaker/stronger steering
                # response and a different initial body/course orientation.
                for sign in (-1, 1):
                    perturbed = replace(initial, heading=heading+sign*yaw_error,
                                        course=initial.course+sign*yaw_error)
                    dyn = replace(self.dynamics, radius_factor=self.dynamics.radius_factor*(1.+sign*.08))
                    check = self._sustained_rollout(
                        route, perturbed, scale, ribbon, anchor, force,
                        pedal, direction if hold else 0, hold,
                        bonus=(2 if self.tier2 else 1) if sign > 0 else False,
                        horizon=horizon, certify=certify,
                        pedal_after="gas" if hold or second else None,
                        second_hold=second, dynamics=dyn)
                    if check is None:
                        break
                else:
                    best = candidate
                    break
            else:
                best = candidate
                break
        if best is None:
            return None
        _, pedal, hold, run, tier, second = best
        mode = "normal" if not hold else "bonus" if tier else "sostenido"
        why = (f"cargar turbo {tier}" if hold and tier else "derrape corto" if hold
               else f"soltar turbo {tier}" if drift_active and tier else "agarre")
        if second:
            why += " + posible segundo derrape"
        return PlanDecision(run.goal, run.turn, float(pedal == "gas"), pedal == "freno",
                            speed, mode, pedal, why, run.path, initial.skid_age+hold)

    def plan(self, route, pos, heading, speed, scale, ribbon, force, drift_active,
             drift_ready=True, course=None, skid_age=0., skid_side=0, skid_turn=0.,
             release=0., target_hold=0., allow_continue=True):
        if len(route.xy) < 4:
            return None
        anchor = int(np.argmin(np.linalg.norm(route.xy-pos, axis=1)))
        return self._persistent_plan(route, pos, heading, speed, scale, ribbon, anchor, force,
                                     drift_active, drift_ready, course, skid_age, skid_side,
                                     skid_turn, release, target_hold, allow_continue)


def make_agent(tier2=True):
    """Independent no-traffic classical experiment; no neural model is loaded."""
    from .minimap_d3 import VisualD3Agent
    return VisualD3Agent(dict(observed_map=True, drift="auto", sustained=True,
                              countersteer=False, speed_limit=None, prediction_sigma_px=3.,
                              turbo_tiers=2 if tier2 else 1))
