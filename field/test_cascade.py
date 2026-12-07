"""Regression checks for the cascade's numerical and intervention boundaries."""
import unittest

import numpy as np

from .cascade import (FIRST, J, K, I, MIN_WEIGHT, SECOND, blank, erased, excitation,
                      evolve, initialize, mixed, phase_probe, redistribute, secondaries)
from .cascade_experiment import history_start, transplantation


class CascadeTests(unittest.TestCase):
    def test_mixing_conserves_energy_for_random_weights_and_complex_state(self):
        rng = np.random.default_rng(29)
        z = rng.normal(size=(4, 14)) + 1j * rng.normal(size=(4, 14))
        w = rng.uniform(0.09, 0.85, size=(len(z), len(I)))
        np.testing.assert_allclose(2 * np.real(np.sum(z.conj() * mixed(z, w), axis=1)),
                                   0, atol=1e-13)
        np.testing.assert_array_equal(I + J + 1, K)

    def test_copy_interventions_and_transplant_leave_the_live_state_intact(self):
        delta, state = initialize(27, (2, 3))
        drift = excitation((2, 3)) + 1j * delta
        split = evolve(state, drift, 20, 0.025)
        snapshot = split.copy()
        compensated = redistribute(split, FIRST, SECOND)
        cut = erased(split, FIRST)
        self.assertGreater(split.w[FIRST], 0.8)
        self.assertEqual(cut.w[FIRST], MIN_WEIGHT)
        self.assertAlmostEqual(compensated.w.sum(), split.w.sum())
        self.assertEqual(compensated.w[SECOND], split.w[SECOND])
        phase_probe(split.z, cut.w, drift, 5, 7, 0.025)
        for key in ("z", "h", "w"):
            np.testing.assert_array_equal(getattr(split, key), getattr(snapshot, key))

    def test_harmonic_phase_rotation_preserves_the_trace_and_weights(self):
        delta, state = initialize(27, (2, 3))
        drift = excitation((2, 3)) + 1j * delta
        rotation = np.exp(1j * np.arange(1, 15) * 0.35)
        left = evolve(state, drift, 20, 0.025)
        right = evolve(blank(state.z * rotation), drift, 20, 0.025)
        np.testing.assert_allclose(right.z, left.z * rotation, atol=1e-13)
        np.testing.assert_allclose(right.h, left.h, atol=1e-13)
        np.testing.assert_allclose(right.w, left.w, atol=1e-13)

    def test_history_gate_zeros_shared_winners_and_preserves_full_profiles(self):
        delta, state = history_start()
        candidates = secondaries((2, 3, 4))
        self.assertEqual(len(candidates), 9)
        winners = np.zeros((2, len(delta)), dtype=int)
        raw, summary = transplantation(state, excitation((2, 3, 4)) + 1j * delta,
                                       candidates, winners, 0.05)
        self.assertEqual(summary["ci95"], [0.0, 0.0])
        self.assertEqual(summary["different_B"], 0)
        self.assertEqual(raw["difference"].shape, (9, 2, 2, 32, 2, 14))
        np.testing.assert_array_equal(raw["address"][:, :, 0], raw["address"][:, :, 1])


if __name__ == "__main__":
    unittest.main()
