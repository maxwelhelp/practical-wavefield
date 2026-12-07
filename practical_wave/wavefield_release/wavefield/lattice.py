"""Spatial lattice of travelling waves, bistable resonators and live plastic mixers."""

from dataclasses import dataclass

import numpy as np


CELLS = 31
SITES = (2, 14, 26)
JUNCTIONS = (8, 20)
CHANNELS = np.arange(3)
PUMP_FREQUENCY = np.sqrt(2)
FREQUENCIES = 1 + PUMP_FREQUENCY * CHANNELS
G_MIN = 0.04
G_MAX = 1.15
RESONATOR_THRESHOLD = 0.32
MIX = 0.27
DT = 0.20
FLUX_THRESHOLD = 0.00001


@dataclass
class WaveState:
    wave: np.ndarray
    oscillation: np.ndarray
    carrier: np.ndarray
    weights: np.ndarray
    flux_trace: np.ndarray
    tick: int = 0
    pump_work: float = 0.0
    escaped: float = 0.0
    mixing_residual: float = 0.0
    roundoff: float = 0.0

    def copy(self):
        return WaveState(
            self.wave.copy(),
            self.oscillation.copy(),
            self.carrier.copy(),
            self.weights.copy(),
            self.flux_trace.copy(),
            self.tick,
            self.pump_work,
            self.escaped,
            self.mixing_residual,
            self.roundoff,
        )

    def energy(self):
        return float(
            (abs(self.wave) ** 2).sum(axis=0) @ FREQUENCIES
            + abs(self.oscillation) ** 2 @ FREQUENCIES
            + PUMP_FREQUENCY * (abs(self.carrier) ** 2).sum()
        )


def initial(seed=0, source=True):
    rng = np.random.default_rng(seed)
    oscillation = np.zeros(3, complex)
    if source:
        oscillation[0] = np.exp(1j * rng.uniform(-np.pi, np.pi))
    return WaveState(
        np.zeros((CELLS, 3), complex),
        oscillation,
        np.exp(1j * rng.uniform(-np.pi, np.pi, 2)),
        np.full(2, G_MIN),
        np.zeros(2),
    )


def oscillator(z):
    power = abs(z) ** 2
    return z + DT * (power - RESONATOR_THRESHOLD**2) * (1 - power) * z


def triad(values, weights):
    """Reciprocal quadratic conversion at the two local mixing points."""
    a, p, b = values
    return -1j * weights * np.array([p.conj() * b, a.conj() * b, a * p])


def mix_triad(values, weights):
    # Split the local integration so energy residual stays visible and small.
    steps = 4
    width = 1 / steps
    for _ in range(steps):
        k1 = triad(values, weights)
        k2 = triad(values + (width / 2) * k1, weights)
        k3 = triad(values + (width / 2) * k2, weights)
        k4 = triad(values + width * k3, weights)
        values = values + (width / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return values


def flux_update(trace, weights, conversion, *, floor=G_MIN):
    """Shared local rule for the spatial lattice and the sensor coupling."""
    trace = trace + 0.08 * (conversion - trace)
    useful = (trace - FLUX_THRESHOLD).clip(min=0)
    weights = weights + 0.014 * (
        useful / (0.002 + useful) * (G_MAX - weights) - 0.12 * (weights - floor)
    )
    return trace, weights


def advance(wave, injection, concatenate=np.concatenate):
    """Propagate one cell to the right and inject at the left boundary."""
    return concatenate((injection[:, None], wave[:, :-1]), 1)


def tick(s, learning=True, clamp=None, nonlinear=True, resonator_pump=True):
    z = s.oscillation.copy()
    carrier = s.carrier.copy()
    wave = s.wave.copy()
    old_power = abs(z) ** 2
    if resonator_pump:
        z = oscillator(z)
    work = float((abs(z) ** 2 - old_power) @ FREQUENCIES)

    incident = wave[SITES, CHANNELS].copy()
    cosine, sine = np.cos(MIX), np.sin(MIX)
    wave[SITES, CHANNELS] = cosine * incident - 1j * sine * z
    z = cosine * z - 1j * sine * incident

    inputs = wave[JUNCTIONS, CHANNELS[:2]].copy()
    outputs = wave[JUNCTIONS, CHANNELS[1:]].copy()
    before = np.array([inputs, carrier, outputs])
    after = mix_triad(before, s.weights) if nonlinear else before
    powers = abs(after) ** 2 - abs(before) ** 2
    conversion = powers[2]
    mix_error = float(
        FREQUENCIES[:2] @ powers[0]
        + PUMP_FREQUENCY * powers[1].sum()
        + FREQUENCIES[1:] @ powers[2]
    )
    wave[JUNCTIONS, CHANNELS[:2]] = after[0]
    wave[JUNCTIONS, CHANNELS[1:]] = after[2]

    # Carrier amplitudes relax to their internally prescribed pump set point.
    # Every resulting change in wave energy is charged to the pump or loss.
    carrier = after[1]
    if resonator_pump:
        restored = carrier + 0.15 * (1 - abs(carrier) ** 2) * carrier
        work += float(PUMP_FREQUENCY * (abs(restored) ** 2 - abs(carrier) ** 2).sum())
        carrier = restored

    trace, proposed = flux_update(s.flux_trace, s.weights, conversion)
    weights = s.weights.copy()
    if learning:
        weights = proposed
        if clamp is not None:
            junction, value = clamp
            weights[junction] = value

    lost = float(abs(wave[-1]) ** 2 @ FREQUENCIES)
    wave = advance(wave[None], np.zeros_like(wave[:1]))[0]
    new = WaveState(
        wave,
        z,
        carrier,
        weights,
        trace,
        s.tick + 1,
        s.pump_work + work,
        s.escaped + lost,
        s.mixing_residual + mix_error,
        s.roundoff,
    )
    new.roundoff += new.energy() - s.energy() - work + lost - mix_error
    return new


def run(state, count, **options):
    states = [state]
    for _ in range(count):
        state = tick(state, **options)
        states.append(state)
    return states
