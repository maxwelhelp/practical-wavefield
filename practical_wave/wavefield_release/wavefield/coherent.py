"""Trainable conservative couplers, passive radial nonlinearities and energy ports."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Layout:
    modes: int
    rounds: int
    planes: int


LAYOUTS = {500: Layout(64, 6, 2), 2000: Layout(128, 12, 3), 16000: Layout(512, 28, 3)}


def coupler(wave, angle, phase, stride):
    """Exact two-mode propagation under a Hermitian coupling."""
    shape = wave.shape
    pairs = wave.reshape(*shape[:-1], -1, 2, stride)
    left, right = pairs.unbind(dim=-2)
    strength = angle.reshape(-1, stride)
    direction = phase.reshape(-1, stride)
    through = strength.cos()
    cross = -1j * strength.sin() * torch.polar(torch.ones_like(direction), direction)
    result = torch.stack(
        (through * left + cross * right, through * right - cross.conj() * left),
        dim=-2,
    )
    return result.reshape(shape)


def saturate(wave, threshold):
    radius = wave.abs()
    response = (radius - F.softplus(threshold)).relu().tanh()
    return wave * (response / radius.clamp_min(1e-8))


def delay_half(wave):
    # Interleave the two paths so that both receive energy after the first coupler.
    paths = wave.reshape(*wave.shape[:-1], -1, 2)
    direct, delayed = paths.unbind(dim=-1)
    delayed = F.pad(delayed[:, :-1], (0, 0, 1, 0))
    return torch.stack((direct, delayed), dim=-1).reshape(wave.shape)


class CoherentField(nn.Module):
    """Local couplers and phase-preserving saturation with ten fixed energy sensors."""

    def __init__(self, inputs, budget, *, delay=False):
        super().__init__()
        layout = LAYOUTS[budget]
        if not 0 < inputs < layout.modes:
            raise ValueError("inputs must leave room for the reference port")
        self.layout = layout
        self.delay = delay
        angles = torch.full((layout.rounds, layout.modes // 2), 0.65)
        self.angle = nn.Parameter(angles + 0.22 * torch.randn_like(angles))
        self.phase = nn.Parameter(1.8 * torch.randn_like(angles))
        self.threshold = nn.Parameter(torch.full((layout.planes, layout.modes), -4.7))
        self.sensor_groups = layout.modes // 10
        self.fused = False
        self.plane_stops = tuple(
            (index + 1) * layout.rounds // layout.planes - 1
            for index in range(layout.planes)
        )

    def freeze_blocks(self):
        """Fuse linear subcircuits into fixed propagation matrices for CPU inference."""
        fixed = deepcopy(self).eval().requires_grad_(False)
        with torch.no_grad():
            begin = 0
            for level, end in enumerate(fixed.plane_stops):
                transfer = torch.eye(
                    fixed.layout.modes, device=fixed.angle.device, dtype=torch.complex64
                )
                for index in range(begin, end + 1):
                    transfer = fixed.mix(transfer, index)
                fixed.register_buffer(f"transfer_{level}", transfer, persistent=False)
                begin = end + 1
        fixed.fused = True
        return fixed

    def mix(self, wave, index):
        stride = 1 << (index % (self.layout.modes.bit_length() - 1))
        return coupler(wave, self.angle[index], self.phase[index], stride)

    def plane(self, wave, level):
        wave = saturate(wave, self.threshold[level])
        if self.delay and level + 1 < self.layout.planes:
            wave = delay_half(wave)
        return wave

    def propagate(self, wave):
        if self.fused:
            for level in range(self.layout.planes):
                wave = self.plane(wave @ getattr(self, f"transfer_{level}"), level)
            return wave
        level = 0
        for index in range(self.layout.rounds):
            wave = self.mix(wave, index)
            if index in self.plane_stops:
                wave = self.plane(wave, level)
                level += 1
        return wave

    def forward(self, frames, *, reference_phase=0.0):
        # The phase argument rotates the entire launched packet, including its reference.
        carrier = torch.ones_like(frames[..., :1]) * 0.5
        wave = torch.cat((frames * 0.38, carrier), dim=-1).to(torch.complex64)
        wave = F.pad(wave, (0, self.layout.modes - wave.shape[-1]))
        if reference_phase:
            wave = wave * torch.exp(wave.new_tensor(1j * reference_phase))
        ports = self.propagate(wave)[..., : 10 * self.sensor_groups]
        intensity = (
            ports.abs().square().reshape(*ports.shape[:-1], self.sensor_groups, 10)
        )
        return 15.0 * intensity.sum(dim=-2).mean(dim=1)
