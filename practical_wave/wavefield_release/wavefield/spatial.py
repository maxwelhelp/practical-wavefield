"""Causal wave lattice with a Hamiltonian mixer and directly sensed output modes."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import lfilter
from torch import nn

from .hamiltonian import operators
from .lattice import advance, flux_update, oscillator
from .wave_echo_fast import QuadratureField, backprop_gradient

BANDS = 12
INPUTS = BANDS + 4
CLASSES = 10
HOP = 160
TICKS = 42
PORTS = tuple(range(INPUTS + 1 + CLASSES, INPUTS + 1 + 2 * CLASSES))
REFERENCE = tuple(range(INPUTS + 1, INPUTS + 1 + CLASSES))
MODES = PORTS[-1] + 1
PATHS = tuple(
    (band, reference, detector)
    for reference, detector in zip(REFERENCE, PORTS)
    for band in range(INPUTS + 1)
)
DECAY = 0.0


def receive(samples):
    """Raw PCM drives damped complex resonators. Sample their envelopes every hop."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("expected finite mono PCM samples")
    frequencies = np.geomspace(120, 3350, BANDS)
    samples = samples[: (TICKS - 4) * HOP]
    samples = np.pad(samples, (0, TICKS * HOP - len(samples)))
    output = []
    for frequency in frequencies:
        bandwidth = 45 + 0.10 * frequency
        pole = np.exp((-np.pi * bandwidth + 2j * np.pi * frequency) / 8000)
        wave = lfilter([1 - abs(pole)], [1, -pole], samples)
        rms = np.sqrt(np.mean(abs(wave.reshape(TICKS, HOP)) ** 2, axis=1))
        output.append(np.tanh(3.0 * np.sqrt(rms)))
    envelope = np.asarray(output, dtype=np.float32).T
    # A common reference cancels correlated excitation across the sensors.
    adjacent = envelope.reshape(TICKS, 4, BANDS // 4).mean(axis=-1)
    delayed = np.pad(adjacent, ((3, 0), (0, 0)))[:TICKS]
    contrast = 1.7 * (envelope - 0.70 * envelope.mean(axis=-1, keepdims=True))
    return np.column_stack((contrast, 1.5 * (adjacent - delayed)))


def plan(factory=None, *, steps=4):
    # Slowly varying amplitudes are represented in the local rotating frames.
    if steps < 1:
        raise ValueError("integration steps must be positive")
    frequency = np.zeros(MODES)
    order = operators(PATHS)
    if factory is None:
        quadratures = [*range(PORTS[0]), *(MODES + port for port in PORTS)]
        return QuadratureField(
            frequency, order, active=quadratures, steps=steps, dt=2.52 / steps
        )
    return factory(frequency, order, steps=steps, dt=2.52 / steps)


def launch(frames):
    ports = np.zeros((np.prod(frames.shape[:-1]), 2, MODES), dtype=np.float32)
    ports[:, 0, :INPUTS] = 0.42 * frames.reshape(-1, INPUTS)
    ports[:, 0, INPUTS] = 0.25
    ports[:, 0, REFERENCE] = 0.62
    return ports


class WaveEcho(torch.autograd.Function):
    """Use the original CUDA echo for the conservative part of the same field."""

    @staticmethod
    def forward(ctx, weights, frames, medium):
        initial = launch(frames.numpy())
        gain = weights.detach().numpy()
        wave = medium.emit(initial, gain, DECAY)
        ctx.medium, ctx.initial, ctx.wave, ctx.gain = medium, initial, wave, gain
        return torch.from_numpy(wave[:, :, PORTS].astype(np.float32)).reshape(
            *frames.shape[:-1], 2, CLASSES
        )

    @staticmethod
    def backward(ctx, seed):
        derivative = np.zeros_like(ctx.wave)
        # The engine averages rows. PyTorch already propagated the loss reduction.
        derivative[:, :, PORTS] = seed.detach().numpy().reshape(-1, 2, CLASSES) * len(
            ctx.wave
        )
        if hasattr(ctx.medium, "gradient_seed"):
            update = ctx.medium.gradient_seed(
                ctx.initial, derivative, ctx.gain, DECAY, PORTS
            )
        else:
            update = backprop_gradient(
                ctx.medium,
                ctx.initial,
                ctx.wave - 0.5 * derivative,
                ctx.gain,
                DECAY,
                PORTS,
            )
        return torch.as_tensor(update, dtype=torch.float32), None, None


@dataclass
class SpatialState:
    line: torch.Tensor
    mode: torch.Tensor
    trace: torch.Tensor
    conductance: torch.Tensor
    sensed: torch.Tensor


class SpatialField(nn.Module):
    """Local nonlinear mixer → forward waveguide → plastic coupling → bistable mode."""

    def __init__(self, medium, *, distance=2, pump=1.0):
        super().__init__()
        if distance < 1:
            raise ValueError("distance must be positive")
        if not 0 < pump <= 1:
            raise ValueError("pump must be in (0, 1]")
        self.pump = pump
        self.medium = medium
        self.distance = distance
        self.weights = nn.Parameter(0.05 * torch.randn(len(PATHS)))

    def empty(self, batch):
        zero = self.weights.new_zeros((batch, CLASSES))
        return SpatialState(
            zero.new_zeros((batch, self.distance, CLASSES)),
            zero,
            zero,
            torch.full_like(zero, 0.38),
            zero,
        )

    def step(self, state, wave, *, delay=True, plastic=True, bistable=True):
        incident = state.line[:, -1] if delay else wave
        line = advance(state.line, wave, torch.cat)
        # Coherent incident quadrature, as from the lattice's local reference wave.
        coupled = state.conductance * incident
        if bistable:
            pumped = 0.985 * oscillator(state.mode)
            mode = self.pump * pumped + (1 - self.pump) * state.mode
        else:
            mode = 0.965 * state.mode
        mode = mode + 0.66 * coupled * (1 - mode.square()).clamp(min=0)
        # Output sensor is the integrated squared amplitude of the local detector.
        sensed = state.sensed + mode.square()
        trace, conductance = flux_update(
            state.trace, state.conductance, coupled.square(), floor=0.38
        )
        if not plastic:
            trace, conductance = state.trace, state.conductance
        return SpatialState(line, mode, trace, conductance, sensed)

    def mixed_wave(self, frames):
        return -WaveEcho.apply(self.weights, frames, self.medium)[:, :, 1]

    def receive_wave(
        self, incident, state=None, *, delay=True, plastic=True, bistable=True
    ):
        if state is None:
            state = self.empty(len(incident))
        for tick in incident.unbind(dim=1):
            state = self.step(
                state, tick, delay=delay, plastic=plastic, bistable=bistable
            )
        return 0.70 * state.sensed, state

    def forward(self, frames, state=None, *, mixing=True, **options):
        incident = (
            self.mixed_wave(frames)
            if mixing
            else frames.new_zeros((*frames.shape[:-1], CLASSES))
        )
        return self.receive_wave(incident, state, **options)


def load_field(path, *, engine=None):
    """Restore the learned physical conductances and waveguide geometry."""
    medium = plan(engine.field) if engine is not None else plan()
    with np.load(path, allow_pickle=False) as checkpoint:
        weights = checkpoint["weights"]
        if weights.shape != (len(PATHS),) or not np.isfinite(weights).all():
            raise ValueError("invalid triad weights in checkpoint")
        field = SpatialField(
            medium,
            distance=int(checkpoint["distance"]),
            pump=float(checkpoint["pump"]) if "pump" in checkpoint else 1.0,
        )
        with torch.no_grad():
            field.weights.copy_(torch.as_tensor(weights))
    return field.eval()


def classify(field, samples):
    """Recognize one 8 kHz PCM clip. Return digit and the ten detector energies."""
    with torch.no_grad():
        scores, _ = field(torch.from_numpy(receive(samples)[None]))
    energies = scores[0].numpy()
    return int(energies.argmax()), energies
