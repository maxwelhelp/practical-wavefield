import unittest

import numpy as np

from .dynamics import Config, initial, step
from .plastic import (
    assess, correction, independent_bank, learn, masks, permitted_links, shuffled_links, stream,
)


class PlasticityTest(unittest.TestCase):
    def setUp(self):
        self.config = Config(101)
        self.weights, self.state = initial(self.config)

    def test_masked_gradient_and_link_support(self):
        u = stream(101, 31).normal(size=64)
        target = step(u, 0, self.weights, self.config)
        blocked = np.array([0, 3, 15, 30])
        allowed = permitted_links(self.weights)
        row = blocked[0]
        column = next(i for i, valid in enumerate(allowed[row]) if valid and i not in blocked)
        visible = u.copy()
        visible[blocked] = 0

        def loss(residual):
            error = step(visible, 0, self.weights + residual, self.config)[blocked] - target[blocked]
            return np.mean(error**2)

        residual = np.zeros_like(self.weights)
        perturbation = np.zeros_like(residual)
        perturbation[row, column] = 1e-5
        expected = (loss(perturbation) - loss(-perturbation)) / 2e-5
        rate = 0.001
        correction(self.weights, residual, allowed, u, target, blocked, self.config.alpha, rate, 1)
        self.assertAlmostEqual(-residual[row, column] / rate, expected, places=8)
        self.assertTrue(np.all(residual[~allowed] == 0))

    def test_learning_uses_residual_in_next_live_episode(self):
        focus = np.array([3, 7])
        hidden = masks(stream(101, 32), 2)
        first = learn(self.config, self.weights, self.state, focus[:1], hidden[:1], 0.2, 0.01)
        pair = learn(self.config, self.weights, self.state, focus, hidden, 0.2, 0.01)
        replay = learn(self.config, self.weights + first.residual, first.state, focus[1:], hidden[1:], 0, 0)
        np.testing.assert_array_equal(pair.state, replay.state)
        self.assertGreater(np.linalg.norm(first.residual), 0)
        self.assertLessEqual(np.linalg.norm(pair.residual, axis=1).max(), 0.01 + 1e-15)
        permuted = shuffled_links(self.weights, pair.residual, self.config.seed)
        np.testing.assert_allclose(np.linalg.norm(permuted, axis=1), np.linalg.norm(pair.residual, axis=1))

    def test_fixed_full_input_reproduces_closed_bank(self):
        bank = independent_bank(self.config, self.weights, 16, 11)
        score = assess(self.config, self.weights, bank, np.ones(64))
        self.assertEqual(score["full"]["all_mse"], [0, 0])
        self.assertGreater(score["masked"]["hidden_mse"][0], 0)
        np.testing.assert_array_equal(np.count_nonzero(bank.hidden >= 0, axis=1), np.full(16, 16))


if __name__ == "__main__":
    unittest.main()
