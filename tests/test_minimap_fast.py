import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from mkagent.minimap_fast import PaceConfig, VisualScale, route_profile, save_trajectory
from mkagent.minimap_speed import _RAYS, read_speed_m_s


def synthetic_gauge(count):
    rgb = np.zeros((360, 640, 3), dtype=np.uint8)
    for y, x in _RAYS[:, :count, ::-1].reshape(-1, 2):
        rgb[y, x] = (250, 160, 25)
    return rgb


class MinimapFastTest(unittest.TestCase):
    def test_speed_prefix_rejects_saturation(self):
        self.assertEqual(read_speed_m_s(synthetic_gauge(0)), 0.)
        self.assertAlmostEqual(read_speed_m_s(synthetic_gauge(39)), 20., delta=1.)
        self.assertIsNone(read_speed_m_s(synthetic_gauge(79)))

    def test_scale_uses_multiple_observed_windows(self):
        scale = VisualScale()
        for i in range(91):
            scale.observe((int(i*.2), 80), 10., 1/30, 0.)
        self.assertAlmostEqual(scale.value, .60, delta=.07)
        stable = scale.value
        for _ in range(90):
            scale.observe((20, 80), None, 1/30, 0.)
            scale.observe((21, 80), 14., 1/30, .6)
        self.assertEqual(scale.value, stable)

    def test_turn_limits_speed_before_the_apex(self):
        straight = np.column_stack((np.arange(22.), np.zeros(22)))
        corner = np.vstack((straight[:7], np.column_stack((np.full(15, 6.), np.arange(1, 16)))))
        cfg = PaceConfig()
        a = route_profile(straight, (0., 0.), cfg)
        b = route_profile(corner, (0., 0.), cfg)
        self.assertLess(b[1][0], a[1][0])
        self.assertLess(b[1][4], b[1][0])
        self.assertGreater(b[1][-6], b[1][4])

    def test_trajectory_save_does_not_overwrite(self):
        with TemporaryDirectory() as tmp:
            drive = SimpleNamespace(scale=SimpleNamespace(value=.63),
                                    route=[dict(xy=[2., 3.], s_px=0., t_s=0.)])
            file = save_trajectory(Path(tmp), drive, "ampfing", "amanda", 42, False)
            stored = json.loads(file.read_text())
            self.assertEqual(stored["points"], drive.route)
            with self.assertRaises(FileExistsError):
                save_trajectory(Path(tmp), drive, "ampfing", "amanda", 42, False)

    def test_trajectory_name_marks_memory_and_pace(self):
        with TemporaryDirectory() as tmp:
            drive = SimpleNamespace(scale=SimpleNamespace(value=.63), route=[],
                                    config=PaceConfig(memory=True, memory_pace=True))
            file = save_trajectory(Path(tmp), drive, "ampfing", "amanda", 42, False)
            self.assertEqual(file.name, "ampfing_amanda_42_coast-memory-pace.json")


if __name__ == "__main__":
    unittest.main()
