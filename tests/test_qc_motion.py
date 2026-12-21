import unittest
import numpy as np

from qc_motion import motion_qc, power_fd


class MotionQcTest(unittest.TestCase):
    def test_strict_thresholds(self):
        result = motion_qc([np.nan, 0.50, 0.51, 0, 0])
        self.assertTrue(result["motion_qc_pass"])
        self.assertEqual(result["flagged_volume_indices"], [2])
        self.assertEqual(result["flagged_fraction"], 0.2)
        self.assertFalse(motion_qc([np.nan, 0.51, 0.51, 0, 0])["motion_qc_pass"])

    def test_power_fd(self):
        translations = [[0, 0, 0], [0.1, -0.2, 0], [0.1, -0.2, 0]]
        rotations = [[0, 0, 0], [0, 0, -0.01], [0, 0, -0.01]]
        np.testing.assert_allclose(power_fd(translations, rotations), [0, 0.8, 0])

    def test_invalid_fd_fails(self):
        for fd in ([0, np.nan], [0, np.inf], [0, -0.1]):
            with self.subTest(fd=fd), self.assertRaises(ValueError):
                motion_qc(fd)
