"""Conservation, phase equivariance and causal propagation of the coherent field."""

import importlib.util
import unittest

if importlib.util.find_spec("torch"):
    import torch

    from wavefield.coherent import CoherentField, coupler, delay_half, saturate
else:
    torch = None


@unittest.skipIf(torch is None, "install the spatial extra")
class CoherentTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)

    def test_couplers_preserve_energy_and_reverse_exactly(self):
        wave = torch.randn(2, 12, 64, dtype=torch.complex64)
        angle = torch.randn(32)
        phase = torch.randn(32)
        for stride in (1, 8, 32):
            result = coupler(wave, angle, phase, stride)
            torch.testing.assert_close(
                result.abs().square().sum(-1), wave.abs().square().sum(-1)
            )
            torch.testing.assert_close(coupler(result, -angle, phase, stride), wave)

    def test_saturation_is_passive_and_preserves_phase(self):
        wave = torch.randn(2, 12, 64, dtype=torch.complex64)
        result = saturate(wave, torch.randn(64))
        self.assertTrue(torch.all(result.abs() <= wave.abs() + 1e-7))
        self.assertLess(float((result * wave.conj()).imag.abs().max()), 1e-6)

    def test_delay_has_no_future_input_and_counts_escaped_energy(self):
        wave = torch.randn(2, 12, 64, dtype=torch.complex64)
        shifted = delay_half(wave)
        self.assertEqual(float(shifted[:, 0, 1::2].abs().sum()), 0.0)
        torch.testing.assert_close(shifted[:, 1:, 1::2], wave[:, :-1, 1::2])
        source, result, escaped = [
            x.abs().square().sum() for x in (wave, shifted, wave[:, -1, 1::2])
        ]
        torch.testing.assert_close(source, result + escaped)

    def test_delay_changes_the_field_at_the_smallest_budget(self):
        wave = torch.randn(3, 12, 16)
        model = CoherentField(16, 500)
        reference = model(wave)
        model.delay = True
        self.assertGreater(float((reference - model(wave)).abs().max()), 1e-2)

    def test_fused_inference_matches_the_same_field(self):
        wave = torch.randn(3, 12, 16)
        for budget in (500, 2000):
            model = CoherentField(16, budget, delay=True)
            fast = model.freeze_blocks()
            torch.testing.assert_close(fast(wave), model(wave), rtol=4e-6, atol=2e-6)

    def test_sensor_is_invariant_to_rotation_and_couplers_train(self):
        wave = torch.randn(3, 12, 16)
        model = CoherentField(16, 500, delay=True)
        outputs = model(wave)
        torch.testing.assert_close(outputs, model(wave, reference_phase=2.51))
        outputs.square().mean().backward()
        self.assertTrue(torch.isfinite(model.angle.grad).all())
        self.assertGreater(float(model.phase.grad.norm()), 0.0)
