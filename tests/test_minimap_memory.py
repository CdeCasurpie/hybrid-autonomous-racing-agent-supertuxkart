import unittest

import numpy as np

from mkagent.minimap_drift import DriftTrial, turning_arc
from mkagent.minimap_memory import LAP_GLYPHS, LapReader, RememberedLine, read_lap


def lap_frame(lap):
    rgb = np.zeros((360, 640, 3), dtype=np.uint8)
    rgb[46:59, 580:610] = (LAP_GLYPHS[lap-1][..., None]*255).astype(np.uint8)
    return rgb


class FakeRibbon:
    def __init__(self, center, radius):
        self.center = np.asarray(center, dtype=float)
        self.radius = radius

    def outside_px(self, pos):
        return abs(float(np.linalg.norm(np.asarray(pos)-self.center))-self.radius)


def circle_trace(center, radius, count=240, speeds=8.):
    angles = np.linspace(0., 2*np.pi, count, endpoint=False)
    return [dict(xy=(center[0]+radius*np.cos(a), center[1]+radius*np.sin(a)),
                 speed_px_s=speeds, gap=False) for a in angles]


class MinimapMemoryTest(unittest.TestCase):
    def test_lap_reader_needs_two_forward_reads(self):
        for lap in (1, 2, 3):
            self.assertEqual(read_lap(lap_frame(lap)), lap)
        self.assertIsNone(read_lap(np.zeros((360, 640, 3), np.uint8)))
        reader = LapReader()
        self.assertFalse(reader.update(2))
        self.assertTrue(reader.update(2))
        self.assertEqual(reader.lap, 2)
        self.assertFalse(reader.update(None))
        self.assertFalse(reader.update(3))
        self.assertTrue(reader.update(3))
        self.assertEqual(reader.lap, 3)

    def test_lap_reader_tolerates_small_glyph_noise(self):
        rgb = lap_frame(2)
        y, x = np.argwhere(LAP_GLYPHS[1])[0]
        rgb[46+y, 580+x] = 0
        self.assertEqual(read_lap(rgb), 2)

    def test_remembered_line_is_closed_and_locks_forward(self):
        center, radius = (30., 30.), 20.
        line = RememberedLine.from_samples(circle_trace(center, radius), FakeRibbon(center, radius))
        self.assertIsNotNone(line)
        self.assertGreater(len(line.points), 100)
        self.assertLess(np.linalg.norm(line.points[0]-line.points[-1]), 1.1)
        pos = np.array([center[0]+radius, center[1]])
        tangent = np.array([0., 1.])
        path = np.array([pos+tangent*t for t in np.linspace(0., 8., 30)])
        preview = line.preview(pos, np.arctan2(tangent[1], tangent[0]), path)
        self.assertIsNotNone(preview)
        points, pace = preview
        self.assertEqual(len(points), 30)
        self.assertEqual(len(pace), 30)
        self.assertLess(np.linalg.norm(points[0]-pos), 1.1)
        self.assertIsNotNone(line.cursor)

    def test_remembered_line_rejects_a_disagreeing_branch(self):
        center, radius = (30., 30.), 20.
        line = RememberedLine.from_samples(circle_trace(center, radius), FakeRibbon(center, radius))
        pos = np.array([center[0]+radius, center[1]])
        tangent = np.array([0., 1.])
        crossing = np.array([pos+np.array([1., 0.])*t for t in np.linspace(0., 20., 30)])
        self.assertIsNone(line.preview(pos, np.arctan2(tangent[1], tangent[0]), crossing))

    def test_remembered_line_reports_rejections(self):
        center, radius = (30., 30.), 20.
        trace = circle_trace(center, radius)
        trace[40]["gap"] = True
        report = {}
        self.assertIsNone(RememberedLine.from_samples(trace, FakeRibbon(center, radius), report))
        self.assertEqual(report["reason"], "gap")
        report = {}
        self.assertIsNone(RememberedLine.from_samples(trace[:40], FakeRibbon(center, radius), report))
        self.assertEqual(report["reason"], "short")

    def test_drift_trial_prepares_holds_and_settles(self):
        trial = DriftTrial(1/60, enabled=True, max_age=.34)
        self.assertEqual(trial.step(.6, 12., .5, True), .6)
        self.assertEqual(trial.step(.6, 12., .5, True), .6)
        command = trial.step(.6, 12., .5, True)
        self.assertTrue(trial.active)
        self.assertEqual(trial.state, "derrapar")
        self.assertLess(abs(command), .6)
        self.assertGreater(abs(trial.effective_steer), .4)
        for _ in range(21):
            trial.step(.6, 12., .5, True)
        self.assertFalse(trial.active)
        self.assertEqual(trial.state, "soltar")
        self.assertEqual(trial.step(.6, 12., .5, True), .6)

    def test_drift_trial_requires_speed_and_curve(self):
        trial = DriftTrial(1/60, enabled=True)
        for _ in range(4):
            trial.step(.6, 9., .5, True)
        self.assertFalse(trial.active)
        for _ in range(4):
            trial.step(.6, 12., .02, True)
        self.assertFalse(trial.active)
        self.assertEqual(trial.bouts, 0)

    def test_turning_arc_sign(self):
        straight = np.column_stack((np.arange(10.), np.zeros(10)))
        right = np.column_stack((np.arange(10.), .02*np.arange(10.)**2))
        self.assertAlmostEqual(turning_arc(straight), 0.)
        self.assertGreater(turning_arc(right), .1)
        self.assertLess(turning_arc(right[::-1]), -.1)


if __name__ == "__main__":
    unittest.main()
