import unittest

import numpy as np

from mkagent.minimap_world import BIN_CENTER, GainCalibration, MotionFilter, RibbonMemory, WorldDrive


class MinimapWorldTest(unittest.TestCase):
    def test_fuses_observed_position_instead_of_teleporting(self):
        model = MotionFilter((40, 40), 0., 6., 7.)
        model.predict(.3, 0., 1/30)
        pred = model.predicted.copy()
        measurement = pred + [1., .2] - BIN_CENTER
        self.assertTrue(model.update(measurement))
        self.assertGreater(model.x[0], pred[0])
        self.assertLess(model.x[0], measurement[0]+BIN_CENTER[0])
        self.assertTrue(np.all(np.linalg.eigvalsh(model.cov) > 0))
        state = model.x.copy()
        self.assertFalse(model.update((76, 80)))
        np.testing.assert_array_equal(state, model.x)

    def test_blind_confidence_grows_and_gas_is_cut(self):
        model = MotionFilter((28, 42), 0., 6., 7.)
        mask = np.zeros((148, 149), dtype=np.uint8)
        mask[39:46, 8:110] = 1
        drive = WorldDrive(model, mask, None, "amanda", 30)
        sigma = model.sigma
        self.assertGreater(drive.action()[0], 0)
        for _ in range(24):
            drive.observe(None, *drive.action(), hide=True)
        self.assertGreater(model.sigma, sigma)
        self.assertEqual(drive.action(), (0., 0.))
        self.assertIsNone(model.sensor)
        self.assertEqual(drive.calibration.updates, 0)

    def test_adapts_gain_when_visible_straight_residual_repeats(self):
        model = MotionFilter((0, 0), 0., 8., 6.)
        trainer = GainCalibration()
        model.sensor = model.x[:2] - BIN_CENTER
        trainer.step(model, .5, 0., 1/30)
        initial = model.gain
        for step in range(1, 38):
            t = step / 30
            # Constant true speed is a little faster than the old model.
            model.sensor = np.array([8.4*t, 0]) - BIN_CENTER
            trainer.step(model, .5, 0., 1/30)
        self.assertGreater(model.gain, initial)
        self.assertLessEqual(model.gain, 1.04*initial+1e-6)

    def test_map_only_learns_uncovered_votes(self):
        mask = np.zeros((148, 149), dtype=np.uint8)
        mask[80:86, 30:64] = mask[80:86, 72:105] = 1
        hud = np.zeros((148, 149, 3), dtype=np.uint8)
        hud[80:86, 30:105] = 128
        memory = RibbonMemory(mask)
        for _ in range(5):
            memory.add(hud, (68, 83))
        self.assertEqual(memory.mask[83, 68], 0)
        for _ in range(12):
            memory.add(hud, (100, 83))
        self.assertEqual(memory.mask[83, 68], 1)


if __name__ == "__main__":
    unittest.main()
