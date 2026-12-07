import unittest

import numpy as np

from .blind_wave import ACTIONS, HISTORY, PORTS, admit_prediction, local_memory, optimal
from .wave_data_loop import Junction, run
from .wave_wiring import hidden_graph, pulse, recover, verify, BUDGET, CHOICES, WIDTH, PUMPS
from .active_wave import SIGNS


class ClosedGrowthTests(unittest.TestCase):
    def test_online_statistics_match_the_same_sparse_objective(self):
        rng = np.random.default_rng(44)
        x = rng.normal(size=(260, 8))
        actions = np.arange(len(x)) % ACTIONS
        labels = x@rng.normal(size=(8, 3))+.15*rng.normal(size=(len(x), 3))
        stream = local_memory(x, actions, labels, 180, 40)
        batch = optimal(x, actions, labels, 180, 40, True)
        np.testing.assert_allclose(stream[2], batch[2], atol=1e-12)

    def test_prediction_admission_ignores_test_labels(self):
        rng = np.random.default_rng(4)
        action = np.arange(312) % ACTIONS
        known = rng.normal(size=(312, 3*PORTS))
        noise = rng.normal(0, .12, size=known.shape)
        y = known + noise
        other = y.copy()
        other[264:] *= -100
        first, a = admit_prediction({'model': known}, np.zeros_like(y), y, action, 48, 264)
        second, b = admit_prediction({'model': known}, np.zeros_like(y), other, action, 48, 264)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(a, b)

    def test_wiring_cancels_linear_pump_leakage_and_recovers_a_real_edge(self):
        graph = hidden_graph(92)
        _, _, _, addresses = graph
        ordered = np.tile(np.arange(CHOICES), 5)
        amplitude = np.full(BUDGET, .08)
        noise = np.zeros((BUDGET, CHOICES, WIDTH))
        scrambled = np.tile([-1, 1, 1, -1], (BUDGET, 1))
        active = recover(graph, 'uniform', amplitude, ordered, noise, scrambled, int(addresses[0]))[1]
        control = recover(graph, 'linear', amplitude, ordered, noise, scrambled, int(addresses[0]))[1]
        self.assertEqual(verify(graph, active)['functional'], len(addresses))
        self.assertFalse(control.any())
        _, wave = pulse(*graph[:3], int(addresses[0]), .08, np.ones(len(SIGNS)), active[addresses[0]])
        self.assertEqual(wave.shape, (4, WIDTH))

    def test_error_mode_is_causal_and_has_an_energy_balance(self):
        rng = np.random.default_rng(48)
        values = rng.normal(size=(400, 8))
        signal = .7*values[:, 1]-.2*values[:, 2]
        observed = np.ones(len(signal), bool)
        first, node = run(values, signal, 3, .35, 320, observed)
        altered = values.copy()
        later = signal.copy()
        altered[290:] *= 5
        later[290:] += 90
        second, _ = run(altered, later, 3, .35, 320, observed)
        np.testing.assert_array_equal(first[:290], second[:290])
        self.assertLess(node.transfer_residual, 1e-12)
        self.assertLess(node.pairing_residual, 1e-12)
        without_error, _ = run(values, signal, 3, .35, 320, observed, arm='no_error')
        np.testing.assert_equal(without_error, 0)


if __name__ == '__main__':
    unittest.main()
