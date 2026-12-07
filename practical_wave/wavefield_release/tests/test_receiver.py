"""Check the phase ablation against exact delayed wave inputs."""

import importlib.util
import os
import unittest

if importlib.util.find_spec("torch"):
    import torch

    from wavefield.receiver import (
        AdaptiveReceiver,
        Correlation,
        SAMPLES,
        WaveReceiver,
        delay_phase,
        freqs,
        spectrum,
    )
    from wavefield.receiver_cuda import CudaReceiver
else:
    torch = None


@unittest.skipIf(torch is None, "install the spatial extra")
class ReceiverTests(unittest.TestCase):
    def inputs(self, device="cpu"):
        g = torch.Generator(device=device).manual_seed(91)
        angular = freqs(device)
        grid = torch.tensor((-3.0, -1.0, 0.0, 2.0, 4.0), device=device)
        x = torch.randn(1, SAMPLES, generator=g, dtype=torch.complex64, device=device)
        packet = x.expand(len(grid), -1)
        observed = packet * delay_phase(grid, angular) * torch.exp(grid * 0.4j)[:, None]
        return grid, torch.fft.ifft(
            torch.stack((packet, observed), dim=1), norm="ortho"
        )

    def test_coherent_reader_can_see_what_power_reader_cannot(self):
        grid, wave = self.inputs()
        phase = WaveReceiver(grid)
        power = WaveReceiver(grid, phase=False)
        power.load_state_dict(phase.state_dict())
        self.assertTrue(torch.equal(phase(wave).argmax(1), torch.arange(len(grid))))
        power_logits = power(wave)
        torch.testing.assert_close(
            power_logits, power_logits[0:1].expand_as(power_logits)
        )

    def test_balanced_ports_agree_with_cross_term(self):
        _, wave = self.inputs()
        a, b = spectrum(wave).unbind(dim=1)
        for rotation in (1, -1j):
            interference = (
                (a + b * rotation).abs().square() - (a - b * rotation).abs().square()
            ) / 4
            torch.testing.assert_close(interference, (a.conj() * b * rotation).real)

    def test_frozen_receiver_keeps_scores_and_passive_poles(self):
        grid, wave = self.inputs()
        receiver = WaveReceiver(grid)
        torch.testing.assert_close(receiver(wave), receiver.freeze()(wave))
        weights = receiver.passband(freqs(wave.device))
        self.assertGreater(float(weights.detach().min()), 0.0)
        self.assertLess(float(weights.detach().max()), 1.000001)

    @unittest.skipUnless(os.environ.get("WAVEFIELD_TEST_CUDA"), "CUDA opt-in")
    def test_fused_cuda_kernel_on_caller_stream(self):
        grid, wave = self.inputs("cuda:0")
        normal = WaveReceiver(grid.cpu()).cuda().freeze()
        random = torch.randn(7, 2, SAMPLES, device=wave.device, dtype=wave.dtype)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for source in (
                normal,
                AdaptiveReceiver(normal, 1.5, 1.0),
                Correlation(grid, phat=False).cuda(),
                Correlation(grid, phat=True).cuda(),
            ):
                fused = CudaReceiver(source)
                x = torch.cat((wave, random), dim=0)
                torch.testing.assert_close(fused(x), source(x), rtol=3e-6, atol=1e-5)

    @unittest.skipUnless(os.environ.get("WAVEFIELD_TEST_CUDA"), "CUDA opt-in")
    def test_cuda_forward_and_gradients(self):
        grid, wave = self.inputs("cuda:0")
        receiver = WaveReceiver(grid.cpu()).cuda()
        logits = receiver(wave)
        self.assertTrue(logits.is_cuda)
        torch.nn.functional.cross_entropy(
            logits, torch.arange(len(grid), device=wave.device)
        ).backward()
        self.assertTrue(
            all(
                p.grad is not None and p.grad.isfinite().all()
                for p in receiver.parameters()
            )
        )
        torch.testing.assert_close(receiver.freeze()(wave), logits)
