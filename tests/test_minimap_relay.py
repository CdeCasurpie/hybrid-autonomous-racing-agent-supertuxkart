import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from mkagent.minimap_d3 import global_marker

from mkagent.features import index_to_prev, native_to_index
from mkagent.minimap_d3_control import DriftController
from mkagent.minimap_d3_plan import speed_envelope
from mkagent.minimap_d3_state import KartDynamics
from mkagent.minimap_relay import Agent, RelayGate, assess


class RelayTests(unittest.TestCase):
    def test_global_marker_ignores_off_route_matches_and_rejects_ambiguity(self):
        cost = np.full((16, 16), 60.)
        distance = np.full((18, 18), 3.)
        cost[1, 1], cost[8, 8] = 1., 25.
        distance[9, 9] = 0.
        np.testing.assert_array_equal(global_marker(cost, distance, 1), [9, 9])
        cost[14, 14], distance[15, 15] = 27., 0.
        self.assertIsNone(global_marker(cost, distance, 1))

    def test_no_general_speed_cap_but_a_route_cut_still_requires_braking(self):
        dynamics = KartDynamics.for_kart("amanda")
        route = SimpleNamespace(s=np.arange(5.), curvature=np.zeros(5), end="horizon")
        self.assertTrue(np.isinf(speed_envelope(route, 1., dynamics, None)).all())
        route.end = "junction"
        caps = speed_envelope(route, 1., dynamics, None)
        self.assertTrue(np.isfinite(caps).all())
        self.assertEqual(caps[-1], 5.)

    def test_junction_handoff_does_not_override_a_traffic_yield(self):
        drive = SimpleNamespace(
            preview=SimpleNamespace(s=np.array([0., 4.]), xy=np.array([[0., 0.], [4., 0.]]),
                                    end="junction"),
            selected=SimpleNamespace(gas=0., reason="costa"),
            scale=SimpleNamespace(value=1.), gauge=0., traffic_cap=float("inf"),
            motion=SimpleNamespace(x=np.zeros(4), missing=0., sigma=.3, sensor=(0, 0)),
            dynamics=SimpleNamespace(brake_m_s2=8.), prediction_sigma_px=3.)
        self.assertEqual(assess(drive)[:2], (True, False))
        drive.traffic_cap = 3.
        self.assertEqual(assess(drive)[:2], (False, False))
        drive.traffic_cap = float("inf")
        drive.preview.end = "horizon"
        drive.selected.gas = 1.
        drive.gauge = 3.
        drive.motion.missing = .5
        drive.motion.sensor = None
        drive.motion.sigma = 2.9
        self.assertEqual(assess(drive)[:2], (False, False))
        drive.motion.sigma = 3.
        self.assertEqual(assess(drive)[:2], (True, False))

    def test_immediate_takeover_and_stable_handback(self):
        gate = RelayGate(3)
        forward = np.array([1., 0.])
        self.assertTrue(gate.step(True, False))
        self.assertTrue(gate.step(False, True, forward))
        self.assertTrue(gate.step(False, True, -forward))
        self.assertTrue(gate.step(False, True, -forward))
        self.assertTrue(gate.step(False, True, -forward))
        self.assertFalse(gate.step(False, True, -forward))
        self.assertTrue(gate.step(True, False))

    def test_both_run_and_consume_the_actual_action(self):
        classic = dict(acceleration=0., steer=0., brake=False, drift=False,
                       nitro=False, fire=False, rescue=False)
        learned = dict(classic, acceleration=1., steer=.5, nitro=True)
        relay = Agent.__new__(Agent)
        skid = DriftController(1/30, persistent=True, countersteer=False)
        skid.step(.6, "sostenido", True, hold=.62)
        drive = SimpleNamespace(gauge=27., recovery=Mock(), motion=SimpleNamespace(sensor=None),
                                scene_change=None, drift_trial=skid, countersteer_ticks=0)
        drive.recovery.step.return_value = False
        relay.classic = SimpleNamespace(act=Mock(return_value=classic), drive=drive)
        relay.student = SimpleNamespace(act=Mock(return_value=learned))
        relay.gate = RelayGate()
        relay.startup = None
        relay.moving_recovery = None
        rgb = np.zeros((360, 640, 3), np.uint8)
        with patch("mkagent.minimap_relay.assess", return_value=(True, False, "junction")):
            final = relay.act(rgb)
        relay.classic.act.assert_called_once()
        relay.student.act.assert_called_once()
        self.assertEqual(relay.mode, "neural")
        self.assertFalse(final["nitro"])
        self.assertEqual(final["steer"], .5)
        self.assertEqual(final["acceleration"], 1.)
        self.assertFalse(final["brake"])
        self.assertEqual(drive.steer, .5)
        self.assertGreater(drive.drift_trial.release_left, 0.)
        self.assertEqual(relay.classic.last, final)
        np.testing.assert_array_equal(relay.student.prev, index_to_prev(native_to_index(final)))


if __name__ == "__main__":
    unittest.main()
