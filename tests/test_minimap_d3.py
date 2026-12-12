import unittest

import numpy as np

from mkagent.minimap_d3_control import DriftController, RecoveryController, skid_command, skid_turn
from mkagent.minimap_d3_graph import RoutePreview, VisualTrackGraph
from mkagent.minimap_d3_plan import D3Planner, SkidRollout, speed_envelope
from mkagent.minimap_d3_state import KartDynamics, VehicleState
from mkagent.minimap_lap import LapRibbon
from mkagent.minimap_world import MotionFilter


def straight(end="horizon"):
    s = np.arange(30.)
    return RoutePreview(np.column_stack([s, np.zeros_like(s)]), s, s*0., end, "recta", 0)


class VisualD3Test(unittest.TestCase):
    def setUp(self):
        self.dynamics = KartDynamics.for_kart("amanda")

    def test_confirmed_straight_has_no_fake_end_cap(self):
        known = speed_envelope(straight(), .65, self.dynamics, 32.)
        unknown = speed_envelope(straight("unknown"), .65, self.dynamics, 32.)
        np.testing.assert_allclose(known, 32.)
        self.assertEqual(unknown[-1], 5.)
        self.assertLess(unknown[0], known[0])

    def test_brakes_before_curve(self):
        route = straight()
        route.curvature[12:18] = .15
        caps = speed_envelope(route, .65, self.dynamics, 32.)
        self.assertGreater(caps[3], caps[12])
        self.assertLess(caps[3], caps[25])

    def test_planner_accelerates_on_confirmed_straight(self):
        ribbon = LapRibbon(np.ones((30, 40), dtype=np.uint8))
        plan = D3Planner(self.dynamics).plan(straight(), np.zeros(2), 0., 18., .65, ribbon, 0., False)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.gas, 1.)
        self.assertEqual(plan.drift, "normal")

    def test_graph_locks_forward(self):
        mask = np.zeros((26, 50), np.uint8)
        mask[11:16, 3:47] = 1
        graph = VisualTrackGraph(LapRibbon(mask))
        route = graph.preview(np.array([8., 13.]), 0., 15.)
        self.assertEqual(route.sector, "recta")
        self.assertEqual(route.end, "horizon")
        next_route = graph.preview(np.array([12., 13.]), 0., 15.)
        self.assertGreater(next_route.xy[-1, 0], route.xy[-1, 0])

    def test_skid_preserves_side_and_rejects_unreachable_turn(self):
        self.assertAlmostEqual(skid_command(-.65), -.5)
        self.assertIsNone(skid_command(.3))
        self.assertIsNone(skid_command(.9))
        drift = DriftController(1/30)
        self.assertEqual(drift.step(.65, "corto", True)[1], True)
        self.assertEqual(drift.step(-.65, "corto", True), (-.65, False))
        self.assertEqual(drift.state, "soltar")
        self.assertFalse(drift.step(-.65, "corto", True)[1])

    def test_world_rollout_models_skid_course_and_release(self):
        ego = VehicleState(np.zeros(2), 0., 0., 15.)
        skid = self.dynamics.predict(ego, .25, True, False, True, .65, .1, 32.)
        normal = self.dynamics.predict(ego, .25, True, False, False, .65, .1, 32.)
        self.assertGreater(skid.heading, normal.heading)
        self.assertLess(skid.course, skid.heading)
        self.assertAlmostEqual(skid.speed, normal.speed)
        release = self.dynamics.predict(skid, 0., True, False, False, .65, .05, 32.)
        self.assertEqual(release.skid_age, 0.)
        self.assertGreater(release.release_left, 0.)
        self.assertGreater(release.heading, skid.heading)

    def test_active_skid_remaps_the_whole_wheel_range_symmetrically(self):
        for side in (-1, 1):
            for effective, raw in ((.2, -1.), (.35, -.5), (.5, 0.), (.65, .5), (.8, 1.)):
                result = skid_command(side*effective, side)
                self.assertAlmostEqual(result, side*raw)
                self.assertAlmostEqual(skid_turn(side, result), side*effective)
            self.assertIsNone(skid_command(side*.35))
            self.assertIsNone(skid_command(side*.35, side, countersteer=False))
            self.assertIsNone(skid_command(-side*.20, side))

    def test_countersteer_does_not_restart_held_skid(self):
        d = DriftController(.1, persistent=True)
        steer, button = d.step(.65, "sostenido", True)
        self.assertAlmostEqual(steer, .5)
        self.assertTrue(button)
        steer, button = d.step(.35, "sostenido", True)
        self.assertAlmostEqual(steer, -.5)
        self.assertTrue(button)
        self.assertEqual(d.side, 1)
        self.assertAlmostEqual(d.age, .2)
        self.assertEqual(d.bouts, 1)
        self.assertAlmostEqual(d.turn, .35)
        d.step(0., "normal", True, reason="salida")
        self.assertEqual(d.release_reason, "salida")
        self.assertFalse(d.step(.65, "sostenido", True)[1])

    def test_held_world_model_latches_side_and_counts_opposite_wheel(self):
        dynamics = KartDynamics.for_kart("amanda", persistent_skid=True)
        ego = VehicleState(np.zeros(2), 0., 0., 15.)
        a = dynamics.predict(ego, .5, True, False, True, .65, .2, 32.)
        b = dynamics.predict(a, -.5, True, False, True, .65, .2, 32.)
        c = dynamics.predict(a, .5, True, False, True, .65, .2, 32.)
        self.assertEqual((b.side, b.skid_age), (1, .4))
        self.assertGreater(b.heading, a.heading)
        self.assertLess(b.heading, c.heading)
        self.assertAlmostEqual(b.skid_turn, .35)
        out = dynamics.predict(b, 0., True, False, False, .65, .05, 32., assume_bonus=True)
        self.assertEqual(out.skid_age, 0.)
        self.assertEqual(out.boost_left, 0.)
        self.assertAlmostEqual(out.release_yaw_rate, 1.25*.35/.7)

    def test_bonus_is_only_a_scenario_after_threshold_and_release(self):
        dynamics = KartDynamics.for_kart("amanda", persistent_skid=True)
        ego = VehicleState(np.zeros(2), 0., 0., 15., 1.1, side=1, skid_turn=.4)
        still = dynamics.predict(ego, -.3, True, False, True, .65, .1, 32., assume_bonus=True)
        normal = dynamics.predict(ego, 0., True, False, False, .65, .1, 32.)
        boost = dynamics.predict(ego, 0., True, False, False, .65, .1, 32., assume_bonus=True)
        self.assertEqual(still.boost_left, 0.)
        self.assertGreater(boost.speed, normal.speed + 2.)
        self.assertEqual(boost.boost_left, 3.)

    def test_active_sustained_plan_does_not_need_a_fresh_entry_window(self):
        route = straight()
        attempts = []

        class Planner(D3Planner):
            def _sustained_rollout(self, route, state, scale, ribbon, anchor, force, pedal,
                                   side=0, hold=0., bonus=False):
                attempts.append((pedal, side, hold, bonus))
                return SkidRollout(route.xy[6], .35*side, route.xy[:7], 13., .25, hold)

        planner = Planner(self.dynamics, persistent=True)
        plan = planner.plan(route, np.zeros(2), 0., 14., .65, None, 0., True,
                            drift_ready=False, skid_age=.45, skid_side=1, skid_turn=.45,
                            target_hold=.86, allow_continue=True)
        self.assertEqual(plan.gas, 1.)
        self.assertEqual(plan.reason, "gas")
        self.assertGreater(plan.hold, .45)
        self.assertAlmostEqual(plan.steer, .35)
        self.assertTrue(any(side == 1 and hold > 0 for _, side, hold, _ in attempts))

    def test_sustained_off_shares_rollout_but_never_requests_skid(self):
        route = straight()
        route.sector, route.curve_end = "derecha", 20
        attempted = []

        class Planner(D3Planner):
            def _sustained_rollout(self, route, state, scale, ribbon, anchor, force, pedal,
                                   side=0, hold=0., bonus=False):
                attempted.append((pedal, side, hold))
                return SkidRollout(route.xy[6], .5, route.xy[:7], 13., .25, hold)

        plan = Planner(self.dynamics, drift="off", persistent=True).plan(
            route, np.zeros(2), 0., 14., .65, None, 0., False)
        self.assertEqual(attempted, [("gas", 0, 0.)])
        self.assertEqual((plan.drift, plan.gas), ("normal", 1.))

    def test_drift_with_gas_is_checked_before_brake(self):
        route = straight()
        route.sector, route.curve_end = "derecha", 20
        route.curvature[:] = .38  # Normal envelope alone would brake.
        attempted = []

        class Planner(D3Planner):
            def _rollout(self, route, state, scale, ribbon, anchor, force, action, side=0, hold=0.):
                attempted.append((action, side))
                return (route.xy[6], .65), route.xy[:7]

        plan = Planner(self.dynamics).plan(route, np.zeros(2), 0., 18., .65, None, 0., False)
        self.assertEqual(attempted, [("gas", 1)])
        self.assertEqual(plan.gas, 1.)
        self.assertFalse(plan.brake)
        self.assertNotEqual(plan.drift, "normal")

    def test_brake_only_after_gas_and_coast_rollouts_fail(self):
        route = straight()
        attempted = []

        class Planner(D3Planner):
            def _rollout(self, route, state, scale, ribbon, anchor, force, action, side=0, hold=0.):
                attempted.append(action)
                if action == "freno":
                    return (route.xy[6], .15), route.xy[:7]
                return None

        plan = Planner(self.dynamics).plan(route, np.zeros(2), 0., 18., .65, None, 0., False)
        self.assertEqual(attempted, ["gas", "costa", "freno"])
        self.assertTrue(plan.brake)
        self.assertEqual(plan.gas, 0.)

    def test_rescue_requires_both_visual_cues(self):
        recovery = RecoveryController(.1)
        self.assertFalse(any(recovery.step(None, 0.) for _ in range(30)))
        self.assertFalse(any(recovery.step([1., 1.], None) for _ in range(30)))
        self.assertEqual(sum(recovery.step([1., 1.], .4) for _ in range(80)), 1)

    def test_speed_fusion_keeps_pixel_units(self):
        motion = MotionFilter([4, 5], 0., 5., 8.)
        self.dynamics.observe_speed(motion, 15., .6)
        self.assertGreater(motion.x[3], 5.)
        self.assertLess(motion.x[3], 9.)
        np.testing.assert_allclose(motion.cov, motion.cov.T)


if __name__ == "__main__":
    unittest.main()
