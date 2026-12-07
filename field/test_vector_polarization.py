"""Check that axis discovery follows temporal structure and rotates with the field."""
import unittest

import numpy as np

from .vector_polarization import WEAK_DIRECTION, adapt, combination, rotation, trial, vector_trajectory


class VectorPolarizationTests(unittest.TestCase):
    def test_lagged_tensor_rotates_with_observations(self):
        data, _ = vector_trajectory(7100)
        data = data[:1500]
        turn = rotation(np.random.default_rng(9))
        np.testing.assert_allclose(adapt(data @ turn.T), turn @ adapt(data) @ turn.T,
                                   atol=1e-12, rtol=1e-12)

    def test_two_modes_detected_but_white_noise_stays_below_threshold(self):
        result = trial(7100)
        self.assertEqual(result["detected"], 2)
        self.assertEqual(result["noise_detected"], 0)
        self.assertEqual(result["phase_mismatch_detected"], 0)
        self.assertLess(max(result["angles_deg"]), 10)
        self.assertLess(result["forecast_nmse"]["learned_axes"], result["forecast_nmse"]["best_fixed_axes"])

    def test_product_finds_the_third_direction_on_unseen_samples(self):
        result = combination(7100, 12)
        self.assertGreater(result["coupled"]["norm"], WEAK_DIRECTION)
        self.assertLess(result["phase_mismatch"]["norm"], WEAK_DIRECTION)
        self.assertLess(result["uncoupled"]["norm"], WEAK_DIRECTION)
        self.assertLess(result["coupled"]["angle_deg"], 15)
        self.assertGreater(result["coupled"]["future_correlation"], 0.3)


if __name__ == "__main__":
    unittest.main()
