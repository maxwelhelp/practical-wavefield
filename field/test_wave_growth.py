"""Checks for energy exchange and exact restoration of the extended field."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .wave_growth import Growth, harmonic


class GrowthTests(unittest.TestCase):
    def test_reciprocal_harmonic_preserves_the_frequency_weighted_energy(self):
        a = 0.18 * np.exp(0.45j)
        first, second = harmonic(a)
        self.assertGreater(abs(second), 0.005)
        self.assertAlmostEqual(abs(first)**2 + 2 * abs(second)**2, abs(a)**2, places=9)
        rotated = harmonic(a * np.exp(0.37j))
        np.testing.assert_allclose(rotated, [first * np.exp(0.37j), second * np.exp(0.74j)], atol=1e-14)

    def test_resume_preserves_live_wave_delays_and_unfinished_score_window(self):
        start = Path(__file__).parents[1] / "results/wave_memory/long_state.npz"
        if not start.exists():
            self.skipTest("The acquired-parent fixture is saved by the wave-memory experiment")
        system = Growth(start)
        for _ in range(875):
            system.advance()
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "last.npz"
            system.snapshot(checkpoint)
            restored = Growth(checkpoint)
        for _ in range(126):
            self.assertEqual(system.advance(), restored.advance())
        np.testing.assert_array_equal(system.state.body.wave, restored.state.body.wave)
        np.testing.assert_array_equal(system.parent.weights, restored.parent.weights)
        np.testing.assert_array_equal(system.second.weights, restored.second.weights)
        self.assertEqual(system.harmonic_residual, restored.harmonic_residual)


if __name__ == "__main__":
    unittest.main()
