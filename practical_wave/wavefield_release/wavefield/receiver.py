"""Dispersive resonator banks and balanced interference delay sensors."""

import numpy as np
import torch
from torch import nn

SAMPLES = 64
MODES = 16


def freqs(device):
    return 2 * torch.pi * torch.fft.fftfreq(SAMPLES, device=device)


def delay_phase(delays, angular):
    return torch.exp((-1j * delays[..., None]) * angular)


def spectrum(wave):
    return torch.fft.fft(wave, norm="ortho")


def channel_statistics(wave):
    front, sensor = spectrum(wave).unbind(dim=1)
    return (front.abs().square(), sensor.abs().square(), front.conj() * sensor)


def delay_scores(wave, weights, reference, offset):
    return scores_from_stats(*channel_statistics(wave), weights, reference, offset)


def scores_from_stats(a, b, mutual, weights, reference, offset):
    left, right = a @ weights.T, b @ weights.T
    if reference is not None:
        # Two balanced couplers turn the real and imaginary cross terms into
        # differences of measured intensities.
        quadrature = mutual @ reference.T
        overlap = quadrature.abs() / (left * right + 1e-8).sqrt()
    else:
        # Keep the same poles and sensor weights, with the cross terms blocked.
        overlap = (left + right) / (a + b).mean(dim=1, keepdim=True).clamp_min(1e-8)
    return 18.0 * overlap + offset


class WaveReceiver(nn.Module):
    """Stable passive poles, fixed local delay paths and I/Q energy readout."""

    def __init__(self, delays, *, phase=True, modes=MODES):
        super().__init__()
        self.phase = phase
        self.register_buffer("delays", torch.as_tensor(delays, dtype=torch.float32))
        self.center = nn.Parameter(torch.linspace(-2.75, 2.75, modes))
        self.width = nn.Parameter(torch.full((modes,), -1.05))
        self.coupling = nn.Parameter(torch.zeros(len(delays), modes))
        self.offset = nn.Parameter(torch.zeros(len(delays)))

    def passband(self, angular):
        pole_radius = 0.12 + 0.85 * self.width.sigmoid()
        # Transfer of h[t+1] = rho exp(i omega) h[t] + (1-rho) x[t+1].
        pole_phase = angular[None] - self.center[:, None]
        rho = pole_radius[:, None]
        return (1 - rho).square() / (1 + rho.square() - 2 * rho * pole_phase.cos())

    def weights(self, angular):
        band = self.coupling.softmax(dim=1) @ self.passband(angular)
        return band / band.sum(dim=1, keepdim=True)

    def sensor_templates(self):
        angular = freqs(self.delays.device)
        weights = self.weights(angular)
        reference = delay_phase(-self.delays, angular) * weights if self.phase else None
        return weights, reference

    def forward(self, wave):
        return delay_scores(wave, *self.sensor_templates(), self.offset)

    @torch.no_grad()
    def freeze(self):
        return FixedReceiver(*self.sensor_templates(), self.offset.detach().clone())


class FixedReceiver(nn.Module):
    """Discard training state and cache the calibrated couplings for inference."""

    def __init__(self, bands, reference, offset):
        super().__init__()
        self.register_buffer("bands", bands)
        self.register_buffer("reference", reference)
        self.register_buffer("offset", offset)

    def forward(self, wave):
        return delay_scores(wave, self.bands, self.reference, self.offset)


class AdaptiveReceiver(FixedReceiver):
    """Attenuate locally overpowered bands before the interference couplers."""

    def __init__(self, source, threshold, strength):
        super().__init__(source.bands, source.reference, source.offset)
        self.threshold = threshold
        self.strength = strength

    @staticmethod
    def smooth(power):
        # A local frequency neighborhood, with the periodic FFT bin ordering.
        return sum(power.roll(shift, dims=-1) for shift in (-2, -1, 0, 1, 2)) * 0.2

    def forward(self, wave):
        a, b, mutual = channel_statistics(wave)
        front, sensor = self.smooth(a), self.smooth(b)
        relative = (sensor + 0.06) / (front + 0.06)
        reference = (b.mean(dim=1, keepdim=True) + 0.06) / (
            a.mean(dim=1, keepdim=True) + 0.06
        )
        excess = (relative / reference - self.threshold).clamp_min(0.0)
        gate = (1 + self.strength * excess).reciprocal()
        return scores_from_stats(
            a * gate, b * gate, mutual * gate, self.bands, self.reference, self.offset
        )


def load_receiver(path, device="cuda:0", *, frozen=True):
    state = torch.load(path, map_location="cpu", weights_only=True)
    receiver = WaveReceiver(state["delays"])
    receiver.load_state_dict(state["weights"])
    receiver = receiver.to(device).eval()
    if not frozen:
        return receiver
    fixed = receiver.freeze()
    if "attenuation" in state:
        fixed = AdaptiveReceiver(fixed, **state["attenuation"])
    return fixed


class Correlation(nn.Module):
    """Calibrated delay grid with raw or phase-only generalized correlation."""

    def __init__(self, delays, *, phat):
        super().__init__()
        self.phat = phat
        self.register_buffer("delays", torch.as_tensor(delays, dtype=torch.float32))

    def forward(self, wave):
        mutual = channel_statistics(wave)[-1]
        if self.phat:
            mutual = mutual / mutual.abs().clamp_min(1e-6)
        delay = delay_phase(-self.delays, freqs(wave.device))
        return (mutual @ delay.T).abs() / SAMPLES


class WeightedGCC(nn.Module):
    """Digital control with learned subband windows and a learned PHAT exponent."""

    def __init__(self, delays, modes=MODES):
        super().__init__()
        self.register_buffer("delays", torch.as_tensor(delays, dtype=torch.float32))
        self.register_buffer("center", torch.linspace(-2.85, 2.85, modes))
        self.bandwidth = nn.Parameter(torch.zeros(modes))
        self.whitening = nn.Parameter(torch.zeros(modes))
        self.coupling = nn.Parameter(torch.zeros(len(delays), modes))
        self.offset = nn.Parameter(torch.zeros(len(delays)))

    def forward(self, wave):
        angular = freqs(wave.device)
        cross = channel_statistics(wave)[-1]
        scale = 0.16 + self.bandwidth.sigmoid() * 1.4
        windows = torch.exp(
            -0.5 * ((angular[None] - self.center[:, None]) / scale[:, None]).square()
        )
        exponent = (self.whitening.sigmoid() @ windows) / windows.sum(0).clamp_min(1e-7)
        cross = cross * cross.abs().clamp_min(0.015).pow(-exponent)
        weight = self.coupling.softmax(dim=1) @ windows
        bank = weight / weight.sum(1, keepdim=True)
        sensor = (cross @ (bank * delay_phase(-self.delays, angular)).T).abs()
        return 18.0 * sensor + self.offset


class ComplexFIR(nn.Module):
    """Learned complex circular 1D convolution, energy pool and linear logits."""

    def __init__(self, classes, taps, budget, *, alignment=0):
        super().__init__()
        self.alignment = alignment
        channels = max(1, round((budget - classes) / (4 * taps + classes)))
        self.kernel = nn.Parameter(
            torch.randn(channels, 2, taps, 2) / np.sqrt(4 * taps)
        )
        self.head = nn.Linear(channels, classes)

    def forward(self, wave):
        if self.alignment:
            wave = torch.stack(
                (wave[:, 0].roll(self.alignment, dims=-1), wave[:, 1]), dim=1
            )
        response = torch.fft.fft(torch.view_as_complex(self.kernel), n=SAMPLES)
        modes = torch.einsum("bif,cif->bcf", spectrum(wave), response)
        return self.head(modes.abs().square().mean(dim=-1))
