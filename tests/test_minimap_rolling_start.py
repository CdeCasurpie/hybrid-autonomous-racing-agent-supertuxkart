import numpy as np
from types import SimpleNamespace
from unittest.mock import Mock

from mkagent.minimap_relay import Agent, RelayGate
from mkagent.minimap_rolling_start import GreenLatch, MarkerBeam, RollingStart, rolling_pose


def test_waits_for_two_coherent_positive_clock_reads():
    clock = GreenLatch()
    assert not clock.step(145, 0)
    assert not clock.step(153, 92)
    assert not clock.step(156, None)
    assert not clock.step(159, 891)
    assert clock.step(162, 991)
    assert clock.step(165, None)


def test_initializes_from_moving_marker_and_gauge_without_a_throttle_pulse():
    samples = [(3*i, 11, round(90.-.42*15.*i/10), 15.) for i in range(11)]
    pose, scale = rolling_pose(samples)
    assert abs(scale-.42) < .035
    assert abs(pose.x[2]+np.pi/2) < .04
    assert pose.sensor is not None


def test_rejects_backwards_runs_fragile_fits_and_marker_teleports():
    clean = [(3*i, 11, 90.-.6*i, 15.) for i in range(11)]
    for i, row in ((4, (12, 26, 87.6, 15.)), (10, (42, 11, 84., 15.)),
                   (10, (30, 11, 92., 15.)), (10, (30, 11, 84., 1.))):
        bad = clean.copy()
        bad[i] = row
        assert rolling_pose(bad) is None


def test_neural_launch_does_not_wait_for_classic_and_keeps_applied_controls():
    neutral = dict(acceleration=0., steer=0., brake=False, drift=False,
                   nitro=False, fire=False, rescue=False)
    learned = dict(neutral, acceleration=1., steer=.2, drift=True, nitro=True, fire=True)
    relay = Agent.__new__(Agent)
    relay.startup = RollingStart()
    relay.moving_recovery = None
    relay.classic = SimpleNamespace(drive=None, act=Mock(return_value=neutral))
    relay.student = SimpleNamespace(act=Mock(return_value=learned))
    relay.gate = RelayGate()
    assert relay.act(None)["acceleration"] == 0.
    relay.startup.clock.green = True
    applied = relay.act(None)
    assert applied["acceleration"] == 1. and applied["steer"] == .2
    assert not any(applied[k] for k in ("nitro", "drift", "fire", "look_back"))
    assert relay.classic.last == applied
    assert relay.gate.neural and relay.gate.good == 0
    assert relay.student.act.call_count == 2


def test_beam_waits_until_ambiguous_icons_separate():
    beam = MarkerBeam()
    for i in range(11):
        y = round(90.-.63*i)
        assert beam.step(3*i, 15., [(9, y, 23.), (19, y, 23.)], 30) == (None, None)
    point, result = beam.step(33, 15., [(9, 83, 23.)], 30)
    np.testing.assert_array_equal(point, [9., 83.])
    assert abs(result[1]-.42) < .04


def test_beam_never_invents_observations_during_occlusion():
    beam = MarkerBeam()
    assert beam.step(0, 15., [(9, 90, 20.)], 30) == (None, None)
    assert beam.step(3, 15., [], 30) == (None, None)
    assert len(beam.paths[0].samples) == 1
    assert beam.step(9, 15., [], 30) == (None, None)
    assert not beam.paths
