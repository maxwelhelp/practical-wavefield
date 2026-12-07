"""Checks for causal phase normalization and the action-conditioned predictor."""
import unittest

import numpy as np

from .wave_jepa import MODES, TICKS, basis, decode, features, nlms, predict


class WaveJepaTest(unittest.TestCase):
    def test_pilot_and_trigger_preserve_relative_phase(self):
        rng = np.random.default_rng(83)
        state = rng.normal(size=(8, MODES)) + 1j * rng.normal(size=(8, MODES))
        offset = np.arange(len(state))
        pilot = np.exp(1j * offset) * (1 + offset / len(state))
        wave = np.einsum('ntm,nm->nt', basis(offset), state) * pilot[:, None]
        self.assertEqual(wave.shape, (len(state), TICKS))
        np.testing.assert_allclose(decode(wave, offset, pilot), state, atol=1e-12)

    def test_local_update_learns_independent_complex_coefficients(self):
        rng = np.random.default_rng(84)
        x = rng.normal(size=(330, MODES, 3)) + 1j * rng.normal(size=(330, MODES, 3))
        law = rng.normal(size=(MODES, 3)) + 1j * rng.normal(size=(MODES, 3))
        weights = nlms(x[:270], predict(law, x[:270]))
        np.testing.assert_allclose(predict(weights, x[270:]), predict(law, x[270:]), atol=1e-8)

    def test_omitting_action_removes_response_to_its_intervention(self):
        rng = np.random.default_rng(85)
        state = rng.normal(size=(8, 3, MODES)).astype(complex)
        action = np.full(8, 1j)
        np.testing.assert_array_equal(features(state, action, True, False),
                                      features(state, -action, True, False))
        first = features(state, action, True, True)
        second = features(state, -action, True, True)
        np.testing.assert_array_equal(first[..., :2], second[..., :2])
        np.testing.assert_array_equal(first[..., 2:], -second[..., 2:])


if __name__ == '__main__':
    unittest.main()
