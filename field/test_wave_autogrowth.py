import tempfile
from pathlib import Path
import unittest

import numpy as np

from .vector_wave import DIM
from .wave_autogrowth import downstream, load_checkpoint, save_checkpoint
from .wave_choices import Wave, live_tick
from .wave_external import local_wave, online, rotate_triplets


class GrowthProtocolTests(unittest.TestCase):
    def test_checkpoint_reconstructs_the_live_medium(self):
        rng = np.random.default_rng(124)
        geometry = np.eye(DIM)
        state = Wave()
        data = rng.normal(size=(100, DIM))
        for pulse in data[:75]:
            live_tick(state, pulse, geometry)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'last.npz'
            weights = np.ones(DIM)*.15
            save_checkpoint(path, state, geometry, 0, 3, dict(weights=weights, chosen=3))
            recovered, frame, route, plant, action, c = load_checkpoint(path)
            self.assertEqual((route, plant, action), (0, 3, 3))
            np.testing.assert_array_equal(c, weights)
            for pulse in data[75:]:
                live_tick(state, pulse, geometry)
                live_tick(recovered, pulse, frame)
            np.testing.assert_array_equal(recovered.wave, state.wave)
            np.testing.assert_array_equal(recovered.first.tensor, state.first.tensor)
            np.testing.assert_array_equal(recovered.second.weights, state.second.weights)

    def test_c_energy_balance_and_absent_interaction(self):
        geometry = np.eye(DIM)
        selected = 3
        rng = np.random.default_rng(67)
        wave = rng.normal(size=(4, DIM))
        out, delta, ledger = downstream(wave, geometry, 0, selected, selected, .68, np.ones(4),
                                        geometry[:, -1]*.2, False)
        np.testing.assert_array_equal(delta, np.zeros_like(out))
        self.assertAlmostEqual(ledger['residual'], 0, places=12)
        _, delta, ledger = downstream(wave, geometry, 0, selected, selected, .68, np.ones(4),
                                      geometry[:, -1]*.2)
        self.assertGreater(np.linalg.norm(delta), 0)
        self.assertAlmostEqual(ledger['residual'], 0, places=12)

    def test_field_mixing_preserves_local_energy_with_back_action(self):
        wave = np.random.default_rng(37).normal(size=(6, 12))
        before = wave.copy()
        rotate_triplets(wave)
        np.testing.assert_allclose(np.sum(wave**2, axis=1), np.sum(before**2, axis=1), atol=1e-12)
        self.assertGreater(np.linalg.norm(wave[:, :2]-before[:, :2]), 0)

    def test_future_samples_cannot_change_an_issued_forecast(self):
        rng = np.random.default_rng(41)
        raw = rng.normal(size=(380, 4))
        target = rng.normal(size=len(raw))
        point = 295
        altered = raw.copy()
        altered[point+1:] += 3
        other = target.copy()
        other[point+1:] *= -5
        original, _, _ = local_wave(raw, 7, 'plastic_field')
        perturbed, _, _ = local_wave(altered, 7, 'plastic_field')
        np.testing.assert_array_equal(original[:point+1], perturbed[:point+1])
        one, _ = online(original, target, 6, .18, 250, 270)
        two, _ = online(perturbed, other, 6, .18, 250, 270)
        np.testing.assert_array_equal(one[:point+1], two[:point+1])


if __name__ == '__main__':
    unittest.main()
