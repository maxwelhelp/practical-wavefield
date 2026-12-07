"""Regression tests for the spatial and causal contracts of the wave prototype."""
import unittest

import numpy as np

from . import wave_network as wave
from .wave_experiment import frozen_probe, threshold_test, trial


class WaveNetworkTests(unittest.TestCase):
    def test_propagates_with_exact_lattice_delay(self):
        state = wave.initial(source=False)
        metrics, data = frozen_probe(state, np.ones(2))
        self.assertEqual(metrics["arrival_ticks"], [11, 23])
        np.testing.assert_array_equal(data[:11, 14, 1], 0)
        np.testing.assert_array_equal(data[:23, 26, 2], 0)
        self.assertEqual(frozen_probe(state, np.ones(2), nonlinear=False)[0]["arrival_ticks"],
                         [None, None])

    def test_quadratic_source_has_reciprocal_energy_exchange(self):
        inputs = np.array([[0.2 + 0.1j, 0.1 + 0.2j], [1 + 0j, 0.9j], [0j, 0j]])
        weights = np.array([0.5, 0.6])
        derivative = wave.triad(inputs, weights)
        np.testing.assert_allclose(derivative[2], -1j * weights * inputs[0] * inputs[1])
        powers = 2 * np.real(inputs.conj() * derivative)
        np.testing.assert_allclose(wave.FREQUENCIES[:2] * powers[0] + wave.PUMP_FREQUENCY * powers[1]
                                   + wave.FREQUENCIES[1:] * powers[2], 0, atol=1e-14)
        inputs[1] = 0
        np.testing.assert_array_equal(wave.triad(inputs, weights), 0)

    def test_threshold_includes_loss_to_the_waveguide(self):
        result = threshold_test()
        self.assertLess(result["0.4"], 1e-8)
        self.assertGreater(result["0.78"], 0.8)

    def test_live_weights_change_the_path_and_enable_next_learning(self):
        result, traces, _ = trial(0, full=True)
        self.assertTrue(result["criterion_passed"])
        split = result["split_tick"]
        branch = traces["erase_A"][0]
        np.testing.assert_array_equal(branch.wave, traces["learn"][split].wave)
        np.testing.assert_array_equal(branch.oscillation, traces["learn"][split].oscillation)
        np.testing.assert_array_equal(branch.flux_trace, traces["learn"][split].flux_trace)
        np.testing.assert_array_equal(branch.carrier, traces["learn"][split].carrier)
        self.assertEqual(result["branches"]["linear"]["weights"], [wave.G_MIN, wave.G_MIN])
        learned = result["branches"]["learn"]
        self.assertLess(abs(learned["numerical_residual"]) / learned["net_pump_work"], 1e-4)

    def test_snapshot_replays_exactly(self):
        live = wave.run(wave.initial(), 150)[-1]
        next_state = wave.tick(live)
        from_copy = wave.tick(live.copy())
        np.testing.assert_array_equal(next_state.wave, from_copy.wave)
        np.testing.assert_array_equal(next_state.weights, from_copy.weights)
        self.assertEqual(from_copy.energy(), next_state.energy())


if __name__ == "__main__":
    unittest.main()
