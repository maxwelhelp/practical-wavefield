"""Verify delayed credit assignment, local memory and full restart."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import wave_memory as field
from . import wave_network as lattice
from .wave_memory_experiment import experience, forecast_run


class WaveMemoryTests(unittest.TestCase):
    def test_same_calling_state_can_take_distinct_continuations(self):
        original = field.Medium.start(811, -np.pi / 2)
        original = field.step(original)
        before = original.copy()
        following = field.step(original, source_gain=0)
        alternate = field.step(original, source_gain=1)
        np.testing.assert_array_equal(original.body.wave, before.body.wave)
        np.testing.assert_array_equal(original.body.weights, before.body.weights)
        self.assertNotEqual(following.auxiliary, alternate.auxiliary)

    def test_emitted_forecast_is_delayed_and_cannot_use_new_weights(self):
        model = field.Forecast.create(2)
        model.weights[:] = [1, -1]
        for tick in range(field.HORIZON + 1):
            model.emit(np.array([2, 1], dtype=complex))
            if tick == 0:
                model.weights[:] = [4, 0]
            predicted = model.compare(99j, adapt=False)
            if tick < field.HORIZON:
                self.assertIsNone(predicted)
        self.assertEqual(predicted, 1)
        np.testing.assert_array_equal(model.weights, [4, 0])

    def test_hidden_band_never_enters_the_features(self):
        state = lattice.initial()
        before = field.feature_sets(state, np.zeros(2))
        state.wave[field.OBS_SITE, 2] = 7 + 12j
        after = field.feature_sets(state, np.zeros(2))
        for left, right in zip(before, after):
            np.testing.assert_array_equal(left, right)

    def test_order_memory_and_unprotected_control(self):
        first, _ = experience(5100, "AB")
        second, _ = experience(5100, "BA")
        no_memory, _ = experience(5100, "AB", bistable=False)
        self.assertLess(first.memory, -0.99)
        self.assertGreater(second.memory, 0.99)
        self.assertLess(abs(no_memory.memory), 0.001)

    def test_exact_restart_carries_pending_signals_and_training_state(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            first = folder / "first.npz"
            second = folder / "second.npz"
            direct = folder / "direct.npz"
            forecast_run(6200, 1000, first)
            restarted = forecast_run(6200, 1000, second, resume=first)
            continuous = forecast_run(6200, 2000, direct)
            self.assertEqual(restarted["windows"], continuous["windows"][1:])
            with np.load(second) as restored, np.load(direct) as expected:
                for key in ("body_wave", "rotors", "weights_0", "pending_predictions_0", "wrong_time"):
                    np.testing.assert_array_equal(restored[key], expected[key])


if __name__ == "__main__":
    unittest.main()
