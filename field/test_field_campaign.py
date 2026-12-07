"""Check conservation and evidence boundaries for the experiment campaign."""
import unittest

import numpy as np

from .wave_adaptation import plant_map
from .wave_birth import discover
from .wave_interference import coupler
from .wave_mechanisms import phase_binding, relax
from .wave_retention import Bank
from .vector_wave import Polarizer


class CampaignTests(unittest.TestCase):
    def test_difference_port_redistributes_energy(self):
        x = np.array([1+3j, -2j])
        predicted = np.array([1+3j, 2j])
        difference, companion = coupler(x, predicted)
        self.assertEqual(difference[0], 0)
        np.testing.assert_allclose(abs(difference)**2 + abs(companion)**2, abs(x)**2 + abs(predicted)**2)

    def test_context_banks_store_independent_plastic_states(self):
        bank = Bank(Polarizer, 2)
        a = bank.match(np.array([1., 0.]), True)
        b = bank.match(np.array([0., 1.]), True)
        a.tensor[0,1] = 3
        self.assertEqual(b.tensor[0,1], 0)
        self.assertIs(bank.match(np.array([1., .05]), False), a)

    def test_linear_plant_has_no_bilinear_intervention_effect(self):
        null = plant_map(19, 2, 7, nonlinear=False)
        np.testing.assert_allclose(null, 0, atol=1e-13)
        coupled = plant_map(19, 2, 7, nonlinear=True)
        self.assertEqual(int(np.argmax(coupled)), 2)

    def test_admission_cannot_see_held_out_targets(self):
        rng = np.random.default_rng(19)
        raw = rng.normal(size=(1500, 4))
        response = (raw[:, 0]*raw[:, 1])[:, None]
        original = discover(raw, response, True)
        response[1000:] *= -1
        changed = discover(raw, response, True)
        self.assertEqual(original["chosen"], changed["chosen"])
        self.assertEqual(original["pretest_improvements"], changed["pretest_improvements"])
        self.assertGreater(changed["test_error"], original["test_error"])

    def test_asynchronous_relaxation_keeps_the_energy_bound(self):
        rng = np.random.default_rng(19)
        memories = rng.choice([-1., 1.], (6, 64))
        weights = memories.T @ memories / 64
        np.fill_diagonal(weights, 0)
        _, _, stable, max_growth, _ = relax(memories[0], weights, rng.permutation(64))
        self.assertTrue(stable)
        self.assertLessEqual(max_growth, 1e-12)

    def test_phase_binding_matches_the_two_quadrature_control(self):
        for row in phase_binding(9800):
            self.assertEqual(row["accuracy"]["relative_phase"], row["accuracy"]["real_two_quadratures"])


if __name__ == "__main__":
    unittest.main()
