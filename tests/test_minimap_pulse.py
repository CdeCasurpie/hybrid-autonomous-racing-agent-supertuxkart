import unittest
from unittest.mock import patch

import numpy as np

from mkagent.minimap_clock import GLYPHS, TIMER_ROI, read_timer_ms
from mkagent.minimap_d3 import VisualD3Pulse
from mkagent.minimap_pulse import StraightPulse, calibration_result, observe_start


class Detector:
    size = 14

    def score(self, hud, name):
        cost = np.full((40, 40), 255.0)
        step = int(hud)
        cost[8 + step % 2, 9 + step // 6] = 2
        return cost


class ClockAndPulseTest(unittest.TestCase):
    def test_visual_start_and_calibration_share_edge_templates(self):
        class EdgeDetector(Detector):
            def score(self, hud, name, *, edges=False):
                cost = np.full((40, 40), 99.)
                if edges:
                    cost[14, 2] = 20.
                return cost

            def locate(self, history):
                y, x = np.unravel_index(history[-1].argmin(), history[-1].shape)
                return ((x+7, y+7), 20.) if history[-1][y, x] < 55 else (None, 99.)

        detector = EdgeDetector()
        rgb = np.zeros((360, 640, 3), np.uint8)
        with patch("mkagent.minimap_pulse.read_timer_ms", return_value=125):
            _, name, marker, ms = observe_start(
                rgb, 48, detector, (), ["amanda"]*5, [], early=True)
        self.assertEqual((name, marker, ms), ("amanda", (9, 21), 125))
        pulse = VisualD3Pulse(detector, name, marker, ms, 30)
        with patch("mkagent.minimap_pulse.read_timer_ms", return_value=158):
            pulse.observe(rgb, rgb)
        self.assertEqual(pulse.misses, 0)
        self.assertEqual(len(pulse.points), 2)

    def test_timer_requires_valid_glyphs_and_format(self):
        rgb = np.zeros((360, 640, 3), np.uint8)
        self.assertIsNone(read_timer_ms(rgb))
        x = 2
        for char in "01:23.456":
            glyph = GLYPHS[char][0]
            rgb[TIMER_ROI][:, x:x+glyph.shape[1]] = glyph[..., None] * 255
            x += glyph.shape[1]+2
        self.assertEqual(read_timer_ms(rgb), 83456)

    def test_exact_pulse_and_staircase_fit(self):
        pulse = StraightPulse(Detector(), "amanda", (16, 15), 1425, 30)
        for step in range(1, 46):
            with patch("mkagent.minimap_pulse.read_timer_ms", return_value=1425+round(step*1000/30)):
                self.assertEqual(pulse.observe(None, step), step == 45)
        result = calibration_result(pulse, np.array([0, 0]), np.array([9, 0]))
        self.assertTrue(result["ocr_confirmed"])
        self.assertEqual(result["ocr_reads"], 45)
        self.assertEqual(result["tracked_steps"], 45)
        self.assertAlmostEqual(result["distance_px"], 7, delta=.25)
        self.assertGreater(result["velocity_px_s"][0], 0)

    def test_missing_hud_cannot_extend_throttle_or_publish_scale(self):
        pulse = StraightPulse(Detector(), "amanda", (16, 15), 1425, 30)
        with patch("mkagent.minimap_pulse.read_timer_ms", return_value=None):
            for step in range(1, 46):
                self.assertEqual(pulse.observe(None, step), step == 45)
        result = calibration_result(pulse, np.array([0, 0]), np.array([9, 0]))
        self.assertFalse(result["ocr_confirmed"])
        self.assertIsNone(result["measured_px_per_m"])


if __name__ == "__main__":
    unittest.main()
