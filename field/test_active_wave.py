"""Verify delayed causal probes and equal-energy policy comparisons."""
import unittest

import numpy as np

from .active_wave import (
    Controller, PAIRS, SIGNS, WIDTH, acquired_field, contrast,
    signed_pulses, timed_probe, transfer,
)
from .vector_wave import DIM


class ActiveWaveTests(unittest.TestCase):
    def test_causal_probe_removes_a_common_source_and_matches_frozen_transfer(self):
        state, geometry, basis, _ = acquired_field(9500)
        background = 0.1 * (basis[:, 2] + basis[:, 3])
        observed = timed_probe(state.copy(), geometry, basis, 0, background, np.zeros((len(SIGNS), DIM)))
        expected = contrast(np.array([transfer(state, background + pulse, geometry)
                                      for pulse in signed_pulses(basis, 0)]))
        np.testing.assert_allclose(observed, expected, atol=1e-15)
        self.assertGreater(np.linalg.norm(observed), 0.001)
        off = timed_probe(state.copy(), geometry, basis, 0, background,
                          np.zeros((len(SIGNS), DIM)), nonlinear=False)
        np.testing.assert_allclose(off, 0, atol=1e-15)

    def test_input_energy_is_equal_for_every_candidate_even_on_a_background_wave(self):
        basis = np.eye(DIM)[:, :WIDTH]
        background = np.arange(DIM) / 40
        energy = [np.sum((signed_pulses(basis, action) + background)**2) for action in range(len(PAIRS))]
        np.testing.assert_allclose(energy, energy[0], atol=1e-14)

    def test_information_moves_to_the_next_uncertain_candidate(self):
        evidence = np.linspace(0, 1, len(PAIRS))
        learner = Controller.start(evidence)
        rng = np.random.default_rng(32)
        first = learner.select("active", rng)
        learner.update(first, np.zeros(DIM))
        self.assertEqual(first, len(evidence) - 1)
        self.assertNotEqual(first, learner.select("active", rng))


if __name__ == "__main__":
    unittest.main()
