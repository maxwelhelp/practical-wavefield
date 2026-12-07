"""Exercise the local selector and the common-history causal controls."""
import unittest

import numpy as np

from .vector_wave import B_SITE, DIM
from .wave_choices import Contest, HISTORY_TICKS, PAIRS, Wave, live_tick, prepare


class WaveChoiceTests(unittest.TestCase):
    def test_terminal_signal_selects_the_matching_candidate_without_labels(self):
        relay = Contest()
        relay.observer.values[:] = [1.0, 0.8, 0.5]
        rng = np.random.default_rng(31)
        for _ in range(1800):
            incident = rng.normal(size=DIM)
            outcome = np.zeros(DIM)
            outcome[5] = 0.6 * incident[0] * incident[2]
            relay.observe(incident, outcome, tick=1)
        chosen, output = relay.chosen()
        np.testing.assert_array_equal(PAIRS[chosen], [0, 2])
        self.assertGreater(output[5], 0.5)
        np.testing.assert_allclose(output[np.arange(DIM) != 5], 0, atol=1e-12)

    def test_histories_differ_before_the_fork_and_share_the_exact_suffix(self):
        geometry, (left, right) = prepare(9000)
        np.testing.assert_allclose(geometry.T @ geometry, np.eye(5), atol=1e-14)
        self.assertGreater(np.linalg.norm(left[:HISTORY_TICKS] - right[:HISTORY_TICKS]), 1)
        np.testing.assert_array_equal(left[HISTORY_TICKS:], right[HISTORY_TICKS:])

    def test_new_rule_preserves_wave_speed_and_energy_ledger(self):
        state = Wave()
        geometry, (stimuli, _) = prepare(9000)
        for t in range(B_SITE + 2):
            live_tick(state, stimuli[0] if t == 0 else np.zeros(DIM), geometry)
            if t < B_SITE:
                np.testing.assert_array_equal(state.wave[B_SITE], 0)
        self.assertAlmostEqual(state.energy_in - state.lost - np.sum(state.wave**2) + state.balance, 0, places=12)
        cloned = state.copy()
        first = live_tick(state, stimuli[1], geometry)
        second = live_tick(cloned, stimuli[1], geometry)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(state.second.scores, cloned.second.scores)


if __name__ == "__main__":
    unittest.main()
