import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from mkagent.minimap_d3_state import KartDynamics, VehicleState
from mkagent.minimap_d3_plan import PlanDecision
from mkagent.minimap_adaptive_skid import AdaptiveSkid, common_split, remaining_curve
from mkagent.minimap_turbo import bonus_level, make_agent, time_to_station


class TurboTests(unittest.TestCase):
    def test_adaptive_does_not_change_drift_entry(self):
        plan = object()
        drive = SimpleNamespace(drift=False, preview=None, drift_trial=None, motion=None)
        self.assertIs(AdaptiveSkid().apply(drive, plan, 20., .65, 0., True), plan)

    def test_adaptive_requires_common_station_after_both_releases(self):
        a = SimpleNamespace(stations=[(0., 0.), (1., 10.), (2., 20.)])
        b = SimpleNamespace(stations=[(0., 0.), (1., 12.), (2., 25.)])
        target, gain = common_split(a, b, 0., .2)
        self.assertEqual(target, 19.)
        self.assertGreater(gain, 0.)
        self.assertIsNone(common_split(a, b, 0., 1.1))

    def test_adaptive_distinguishes_map_cut_from_curve_end(self):
        route = SimpleNamespace(s=np.arange(8.), curvature=np.ones(8)*.05, end="junction")
        self.assertEqual(remaining_curve(route, 0, 1, .5), (14., "junction"))
        route.curvature[3:] = -.1
        self.assertEqual(remaining_curve(route, 0, 1, .5), (6., "contracurva"))

    def test_adaptive_tier2_looks_ahead_from_first_bonus(self):
        s = np.arange(81.)
        xy = np.column_stack((s, 0*s))
        route = SimpleNamespace(s=s, xy=xy, curvature=np.full(len(s), .05), end="horizon")
        plan = PlanDecision(xy[1], .3, 1., False, 20., "normal", "gas", predicted=xy)
        rollout = SimpleNamespace(stations=[(0., 0.), (2., 40.), (3., 60.)],
                                  turn=.55, goal=xy[4], path=xy)
        planner = Mock()
        planner._sustained_rollout.return_value = rollout
        drive = SimpleNamespace(drift=True, preview=route, course=0., gauge=20., corridor=Mock(), planner=planner,
                                drift_trial=SimpleNamespace(age=1.2, side=1, turn=.55),
                                motion=SimpleNamespace(x=np.zeros(4), sigma=.4, sensor=(0, 0)))
        adaptive = AdaptiveSkid(tier=2)
        action = adaptive.apply(drive, plan, 20., 1., 0., True)
        self.assertEqual(action.drift, "bonus")
        self.assertGreater(action.hold, 3.)
        self.assertEqual(adaptive.report["tier2"], "viable")
        self.assertEqual([c.kwargs["bonus"] for c in planner._sustained_rollout.call_args_list],
                         [2, False])
        self.assertIs(AdaptiveSkid(tier=2, shadow=True).apply(drive, plan, 20., 1., 0., True), plan)

    def test_bonus_thresholds_and_common_split(self):
        self.assertEqual([bonus_level(t) for t in (1., 1.10, 3., 3.10)], [0, 1, 1, 2])
        trace = [(0., 0.), (1., 10.), (2., 30.)]
        self.assertEqual(time_to_station(trace, 20.), 1.5)
        self.assertEqual(time_to_station(trace, 31.), float("inf"))

    def test_second_bonus_only_activates_on_release_and_is_opt_in(self):
        dyn = KartDynamics.for_kart("amanda", True)
        state = VehicleState(np.zeros(2), 0., 0., 20., 3.1, side=1, skid_turn=.6)
        for keep, bonus, expected in ((True, 2, 0.), (False, True, 3.), (False, 2, 4.)):
            out = dyn.predict(state, .4, True, False, keep, .7, 1/30, 32., assume_bonus=bonus)
            self.assertEqual(out.boost_left, expected)

    def test_experiment_disables_rival_tracking(self):
        self.assertFalse(make_agent().config.traffic)
