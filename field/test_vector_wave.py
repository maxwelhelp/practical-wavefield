"""Checks for causal propagation, rotation and live read/write of vector memory."""
import unittest

import numpy as np

from .vector_wave import A_SITE, B_SITE, DIM, Grid, advance, first_gate, input_stream, mixer
from .vector_wave_experiment import trial


class VectorWaveTests(unittest.TestCase):
    def test_orthogonal_rotation_preserves_conversion_and_filter_response(self):
        _, axes, _ = input_stream(42, 1)
        rng = np.random.default_rng(18)
        transform, _ = np.linalg.qr(rng.normal(size=(DIM, DIM)))
        pulse = 0.2 * rng.normal(size=DIM)
        expected, difference, error = mixer(pulse, axes)
        converted, shifted, rotated_error = mixer(transform @ pulse, transform @ axes)
        np.testing.assert_allclose(converted, transform @ expected, atol=1e-13)
        np.testing.assert_allclose(shifted, transform @ difference, atol=1e-13)
        self.assertAlmostEqual(error, rotated_error, places=14)
        np.testing.assert_allclose(first_gate(transform @ pulse, transform @ axes[:, :2]),
                                   transform @ first_gate(pulse, axes[:, :2]), atol=1e-13)

    def test_polarized_pulse_obeys_the_lattice_causal_cone(self):
        _, axes, _ = input_stream(42, 1)
        state = Grid()
        advance(state, axes[:, 0], axes, learn_first=False, learn_second=False)
        for tick in range(1, B_SITE + 1):
            np.testing.assert_array_equal(state.wave[tick:], 0)
            advance(state, np.zeros(DIM), axes, learn_first=False, learn_second=False)
        self.assertGreater(np.linalg.norm(state.wave[B_SITE]), 0)
        self.assertEqual(A_SITE, 6)

    def test_counterfactual_keeps_raw_energy_and_identifies_changed_routing(self):
        result, _ = trial(8300)
        arms = result["arms"]
        self.assertTrue(result["criterion_passed"])
        self.assertEqual(arms["no_mixing"]["strength"], 0)
        self.assertEqual(arms["learned"]["ablation"]["trained"]["arrival_tick"], B_SITE + 1)
        for arm in arms.values():
            self.assertLess(abs(arm["energy_residual"]) / arm["input_energy"], 1e-12)


if __name__ == "__main__":
    unittest.main()
