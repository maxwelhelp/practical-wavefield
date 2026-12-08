"""Integration tests for the vector state, fractional waveguide and driven echo."""

import importlib.util
import os
import unittest

import numpy as np

if importlib.util.find_spec("torch"):
    import torch

    from wavefield.holographic import HolographicMemory, bind, unbind
    from wavefield.long_echo import DrivenEcho
    from wavefield.mqar_data import mqar
    from wavefield.wave_cuda_general import CudaEngine
else:
    torch = None


@unittest.skipIf(torch is None, "install the spatial extra")
class VectorAndEchoTests(unittest.TestCase):
    def test_binding_exactly_recovers_one_value_in_all_copies(self):
        keys = torch.exp(1j * torch.arange(8.0) * 0.4)
        code = torch.exp(1j * torch.arange(8.0) * 0.71)
        permutations = torch.stack((torch.arange(8), torch.arange(7, -1, -1)))
        torch.testing.assert_close(
            unbind(bind(keys, code, permutations), keys, permutations), code
        )

    def test_vector_memory_chunking_and_budget(self):
        u, _ = mqar(2, 8, 821)
        for variant in ("one", "four_clean"):
            net = HolographicMemory(512, 3984, variant)
            direct, state, end = net(u)
            a, memory, prev = net(u[:, :37])
            b, continuation, last = net(u[:, 37:], memory, prev, position=37)
            torch.testing.assert_close(
                torch.cat((a, b), dim=1), direct, rtol=1e-5, atol=1e-5
            )
            torch.testing.assert_close(state, continuation, rtol=1e-5, atol=2e-6)
            torch.testing.assert_close(end, last)
            self.assertEqual(state[0].numel() * state.element_size() + 16, 3984)

    @unittest.skipUnless(os.environ.get("WAVEFIELD_TEST_CUDA"), "CUDA opt-in")
    def test_driven_echo_matches_nonzero_target_finite_difference(self):
        engine = CudaEngine(".build")
        try:
            field = DrivenEcho(engine, np.array((0.35, 0.41, 0.76)), ((0, 1, 2),), 0.09)
            gen = torch.Generator(device="cuda").manual_seed(31)
            opts = dict(device="cuda", dtype=torch.float64, generator=gen)
            initial = torch.randn((2, 2, 3), **opts) * 0.2
            drive = torch.randn((2, 37, 2), **opts) * 0.01
            target = torch.randn((2, 2, 3), **opts) * 0.14
            params = field.params([0.15], torch.float64)
            final, original, g, error = field.run(
                initial, drive, target, params, stride=8
            )
            torch.testing.assert_close(original, initial, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(final, field.emit(initial, drive, params))
            self.assertLess(float(error.max()), 1e-11)
            shift = torch.zeros_like(params)
            shift[0] = 1e-6
            plus = (
                (field.emit(initial, drive, params + shift) - target)
                .square()
                .sum((1, 2))
            )
            minus = (
                (field.emit(initial, drive, params - shift) - target)
                .square()
                .sum((1, 2))
            )
            torch.testing.assert_close(
                g[:, 0], (plus - minus) / (2e-6), atol=1e-9, rtol=1e-7
            )
        finally:
            engine.close()

    @unittest.skipUnless(importlib.util.find_spec("h5py"), "install the spiking extra")
    def test_fractional_delay_is_causal_and_differentiable(self):
        from wavefield.delay_spikes import delay_wave

        wave = torch.zeros(1, 6, 1)
        wave[:, 1, 0] = 1
        delay = torch.tensor([[1.25]], requires_grad=True)
        observed = delay_wave(wave, delay)[0, :, 0, 0]
        torch.testing.assert_close(
            observed, torch.tensor((0.0, 0.0, 0.75, 0.25, 0.0, 0.0))
        )
        observed[3].backward()
        torch.testing.assert_close(delay.grad, torch.ones_like(delay))

    @unittest.skipUnless(os.environ.get("WAVEFIELD_TEST_CUDA"), "CUDA opt-in")
    @unittest.skipUnless(importlib.util.find_spec("h5py"), "install the spiking extra")
    def test_spiking_cuda_control_matches_torch_recurrence(self):
        from wavefield.delay_snn import CudaLIF, lif

        generator = torch.Generator(device="cuda").manual_seed(787)
        wave = torch.randn(3, 11, 37, device="cuda", generator=generator)
        wave.requires_grad_()
        seed = torch.rand(wave.shape, device="cuda", generator=generator)
        reference, fused = lif(wave), CudaLIF.apply(wave)
        torch.testing.assert_close(fused, reference, atol=0, rtol=0)
        a = torch.autograd.grad((reference * seed).sum(), wave)[0]
        b = torch.autograd.grad((fused * seed).sum(), wave)[0]
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
