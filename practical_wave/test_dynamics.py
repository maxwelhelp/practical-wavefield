import unittest

import numpy as np
import torch

from .dynamics import RESONATOR_THRESHOLD
from .memory_bench import field_latch, recall_field
from .model import WaveField
from .streaming import FieldDynamics, FieldRunner


class LocalDynamicsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.field = WaveField()
        with torch.no_grad():
            self.field.direct.zero_()
            self.field.coupling.zero_()
            self.field.coupling[1, 0, 0, 0] = 1.

    def test_latch_has_two_basins_even_under_bounded_drive(self):
        samples = np.full((2, 100_001), .08, np.float32)
        samples[:, 0] = [.2, .6]
        samples[1, 1:] *= -1
        values = field_latch(samples, np.array([100_000]))[:, 0, 0]
        self.assertLess(values[0], RESONATOR_THRESHOLD)
        self.assertGreater(values[1], .95)

    def test_rf_hysteresis_selects_branch_before_readout(self):
        run = FieldRunner(self.field, FieldDynamics(bistable=True))
        run.run(np.full(80, .2))
        self.assertLess(run.activation[1], RESONATOR_THRESHOLD)
        self.assertEqual(run.mixed_branches, 0)
        run.run(np.full(80, 3.))
        self.assertGreater(run.activation[1], .95)
        run.run(np.zeros(256))
        self.assertGreater(run.activation[1], .95)
        run.run(np.full(360, .35))
        self.assertLess(run.activation[1], RESONATOR_THRESHOLD)
        self.assertEqual(run.propagated[1], 0j)
        self.assertGreater(run.mixed_branches, 0)
        self.assertEqual(run.gate_switches, 2)
        run.reset()
        self.assertEqual(run.activation[1], 0.)
        self.assertEqual(run.mixed_branches, 0)

    def test_one_strong_rf_pulse_writes_the_gate_and_a_weak_pulse_does_not(self):
        weak = FieldRunner(self.field, FieldDynamics(bistable=True))
        strong = FieldRunner(self.field, FieldDynamics(bistable=True))
        weak.run([.2])
        strong.run([12.])
        silence = np.zeros(1024, np.complex64)
        weak.run(silence)
        strong.run(silence)
        self.assertEqual(weak.activation[1], 0.)
        self.assertGreater(strong.activation[1], .99)
        weak.run([.6])
        strong.run([.6])
        self.assertEqual(weak.propagated[1], 0j)
        self.assertGreater(abs(strong.propagated[1]), .1)

    def test_coactivity_changes_a_future_wave_and_relaxes_in_idle(self):
        plastic = FieldRunner(self.field, FieldDynamics(plastic=True))
        fixed = FieldRunner(self.field)
        stimulus = np.full(2000, 1.5 + .3j)
        first_plastic = plastic.run(stimulus[:1])
        first_fixed = fixed.run(stimulus[:1])
        np.testing.assert_array_equal(first_plastic, first_fixed)
        plastic.run(stimulus[1:])
        fixed.run(stimulus[1:])
        self.assertGreater(plastic.adjustment[1, 0], .03)
        self.assertLessEqual(plastic.adjustment[1, 0], .25)
        self.assertGreater(abs(plastic.propagated[1] - fixed.propagated[1]), .02)
        before = plastic.adjustment[1, 0]
        plastic.run(np.zeros(4096))
        self.assertLess(plastic.adjustment[1, 0], before / 100)

    def test_iir_pole_retains_its_rotation_beyond_fir_support(self):
        live = FieldRunner(self.field, FieldDynamics(iir=True, radius=.995))
        cut = FieldRunner(self.field, FieldDynamics(radius=.995))
        pulse = np.zeros(129, np.complex64)
        pulse[0] = 1.+.6j
        live.run(pulse[:-1])
        previous = live.carrier[1]
        live.run(pulse[-1:])
        cut.run(pulse)
        self.assertGreater(abs(live.carrier[1]), 1e-4)
        np.testing.assert_allclose(live.carrier[1], previous*live.i[1, 0], atol=1e-8)
        self.assertLess(abs(cut.carrier[1]), 1e-9)

    def test_combined_runner_is_chunk_invariant_causal_and_phase_equivariant(self):
        config = FieldDynamics(iir=True, radius=.995, bistable=True, plastic=True)
        rng = np.random.default_rng(14)
        x = (rng.standard_normal(1200) + 1j*rng.standard_normal(1200)).astype(np.complex64)
        x[:80] *= 4
        expected = FieldRunner(self.field, config).run(x)
        self.assertGreater(abs(expected).max(), .1)
        stream = FieldRunner(self.field, config)
        actual = np.concatenate([stream.run(chunk) for chunk in np.split(x, [0, 6, 21, 331])])
        np.testing.assert_array_equal(actual, expected)
        rotated = FieldRunner(self.field, config).run(x * np.exp(.78j))
        np.testing.assert_allclose(rotated, expected * np.exp(.78j), atol=8e-6, rtol=4e-6)
        edit = x.copy()
        edit[331:] *= 2
        np.testing.assert_array_equal(FieldRunner(self.field, config).run(edit)[:331], expected[:331])

    def test_recall_requires_local_write_and_does_not_see_future_target(self):
        keys = np.eye(3, dtype=complex)
        values = np.eye(3, dtype=complex)
        tokens = np.array([1, 4, 2, 5, 1, 0, 2, 0])
        result = recall_field(tokens, keys, values, 4, True, .9995)
        frozen = recall_field(tokens, keys, values, 4, False, .9995)
        self.assertAlmostEqual(result[0, 1], .08)
        self.assertGreater(result[4, 1].real, .85)
        self.assertGreater(result[6, 2].real, .85)
        self.assertAlmostEqual(frozen[4, 1], .08)
        edited = tokens.copy()
        edited[5:] = [3, 1, 4]
        np.testing.assert_array_equal(recall_field(edited, keys, values, 4, True, .9995)[:5],
                                      result[:5])


if __name__ == '__main__':
    unittest.main()
