import unittest

import numpy as np

from .wave_echo import TRIADS, batch, compare_maps, conservative, echo, forward, operators


class EchoTest(unittest.TestCase):
    def test_exact_split_inverse(self):
        rng = np.random.default_rng(101)
        z = batch(rng, 4)
        gain, tones = rng.uniform(.2, .6, 4), rng.uniform(.3, 1.3, 7)
        sequence = operators(TRIADS)
        step, _ = conservative(z, gain, tones, sequence, .15)
        recovered, _ = conservative(step, gain, tones, sequence, -.15)
        np.testing.assert_allclose(recovered, z, atol=1e-14)

    def test_conservation_of_norm_does_not_establish_simple_echo(self):
        map_metrics = compare_maps(102)
        self.assertLess(map_metrics['live_energy_drift'], 1e-12)
        self.assertGreater(map_metrics['live_symplectic_defect'], .01)
        self.assertLess(map_metrics['hamiltonian_symplectic_defect'], 1e-7)

    def test_echo_with_uniform_damping_matches_finite_difference(self):
        rng = np.random.default_rng(106)
        z = batch(rng, 10)
        gain, tones = rng.uniform(.2, .6, 4), rng.uniform(.3, 1.3, 7)
        sequence = operators(TRIADS)
        target = forward(z, gain+.15, tones, sequence, .20)
        def loss(g):
            return np.mean(np.sum((forward(z,g,tones,sequence,.20)[:,:,6]-target[:,:,6])**2,axis=1))
        truth = np.array([(loss(gain+d)-loss(gain-d))/2e-5 for d in np.eye(4)*1e-5])
        predicted, _ = echo(z,target,gain,tones,sequence,.20,'compensated',[6])
        np.testing.assert_allclose(predicted,truth,atol=1e-8,rtol=1e-4)
        self.assertGreater(abs(predicted[0]),1e-7)
