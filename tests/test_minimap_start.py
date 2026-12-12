import unittest

import numpy as np

from mkagent.minimap_start import MarkerTemplates, crop_hud, track_mask


class MinimapStartTest(unittest.TestCase):
    def setUp(self):
        self.marker = MarkerTemplates.__new__(MarkerTemplates)
        self.marker.size = 14

    def test_recent_visible_marker_overrides_older_occlusion(self):
        occluded = np.full((40, 40), 80.0)
        visible = occluded.copy()
        visible[9, 16] = 6.0
        xy, score = self.marker.locate([occluded] * 6 + [visible] * 5)
        self.assertEqual(xy, (23, 16))
        self.assertEqual(score, 6.0)

    def test_abstain_on_ambiguous_marker(self):
        costs = np.full((40, 40), 80.0)
        costs[9, 16] = 8.0
        costs[19, 31] = 9.0
        self.assertIsNone(self.marker.locate([costs] * 5)[0])

    def test_segmentation_does_not_fill_occlusion(self):
        roi = crop_hud(np.zeros((360, 640, 3), dtype=np.uint8))
        # A loop remains one component even though the marker hides one side.
        roi[80:86, 19:122] = roi[105:111, 19:122] = 128
        roi[80:111, 19:25] = roi[80:111, 116:122] = 128
        mask = track_mask([roi] * 5, (68, 83))
        self.assertGreater(mask[83, 44], 0)
        self.assertGreater(mask[83, 96], 0)
        self.assertEqual(mask[83, 68], 0)


if __name__ == "__main__":
    unittest.main()
