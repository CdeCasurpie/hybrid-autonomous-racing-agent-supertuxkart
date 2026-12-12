import unittest

import cv2 as cv
import numpy as np

from mkagent.minimap_lap import FrontClearance, LapRibbon
from mkagent.minimap_start import MarkerTemplates


class MinimapLapTest(unittest.TestCase):
    def test_repels_from_a_wall_on_the_left(self):
        frame = np.empty((360, 640, 3), np.uint8)
        frame[:] = (15, 28, 190)
        frame[138:180, 318:491] = 52
        frame[300:350, 240:400] = 49
        clear = FrontClearance()
        for _ in range(10):
            clear.observe(frame)
        self.assertGreater(clear.force, .2)
        self.assertLessEqual(clear.force, .46)

    def test_abstains_without_road_evidence(self):
        frame = np.full((360, 640, 3), (20, 160, 20), dtype=np.uint8)
        clear = FrontClearance()
        clear.observe(frame)
        self.assertIsNone(clear.center)
        self.assertEqual(clear.force, 0.)

    def test_marker_can_shrink_to_13_pixels_at_bottom(self):
        icons = MarkerTemplates()
        low = next(t for t in icons.edge_templates["amanda"] if t[0].shape[:2] == (13, 14))
        template, face, rim = low
        hud = np.zeros((148, 149, 3), np.uint8)
        hud[130:143, 45:59][(face | rim) != 0] = template[(face | rim) != 0]
        costs = icons.score(hud, "amanda", edges=True)
        self.assertEqual(np.unravel_index(costs.argmin(), costs.shape), (130, 45))
        self.assertLess(float(costs.min()), 1.)

    def test_path_preview_turns_before_the_end_of_the_straight(self):
        mask = np.zeros((148, 149), np.uint8)
        cv.line(mask, (20, 50), (80, 50), 1, 3)
        cv.line(mask, (80, 50), (80, 83), 1, 3)
        road = LapRibbon(mask)
        goal = road.target(np.array([78.5, 50.]), 0., 3.0)
        self.assertIsNotNone(goal)
        self.assertGreater(goal[1], 50)
        self.assertEqual(road.outside_px(goal), 0.)


if __name__ == "__main__":
    unittest.main()
