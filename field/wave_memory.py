"""History-dependent medium on the spatial wave lattice, with a causal forecast lane."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from . import wave_network as lattice


AUX_SITE = 4
AUX_BAND = 1
OBS_SITE = 17
HORIZON = lattice.SITES[2] - OBS_SITE + 2
MEMORY_BASE = 0.36
MEMORY_SPAN = 0.29
INCIDENT_FLOOR = 0.015


@dataclass
class Medium:
    body: lattice.WaveState
    auxiliary: complex
    context: float = 0.0
    memory: float = 0.0
    auxiliary_work: float = 0.0

    @classmethod
    def start(cls, seed, phase):
        body = lattice.initial(seed)
        body.weights[0] = resonant_weight(0)
        return cls(body, body.oscillation[0] * np.exp(1j * (np.angle(body.carrier[0]) + phase)))

    def copy(self):
        return Medium(self.body.copy(), self.auxiliary, self.context, self.memory, self.auxiliary_work)


@dataclass
class Forecast:
    weights: np.ndarray
    delay: deque
    rate: float = 0.025

    @classmethod
    def create(cls, width):
        return cls(np.zeros(width, dtype=complex), deque())

    def emit(self, features):
        self.delay.append((features.copy(), self.weights @ features))

    def compare(self, target, adapt, alternate=None):
        if len(self.delay) <= HORIZON:
            return None
        features, predicted = self.delay.popleft()
        if adapt:
            residual = (target if alternate is None else alternate) - predicted
            # The stored prediction reaches the detector HORIZON ticks after emission.
            self.weights += self.rate * residual * features.conj() / (0.1 + np.vdot(features, features).real)
        return predicted


def resonant_weight(memory):
    return MEMORY_BASE + MEMORY_SPAN * np.clip(memory, -1, 1)


def step(state, *, source_gain=1.0, rotate=0.0, learn_memory=True, bistable=True,
         nonlinear=True, learn_downstream=True):
    body = state.body
    a, b = body.wave[lattice.JUNCTIONS[0], :2]
    carrier = body.carrier[0]
    # Product of the two incident bands and the local carrier. Above the local
    # presence floor its signed quadrature distinguishes relative phases.
    overlap = abs(a * carrier * b)
    coherence = ((a * carrier * b.conjugate()).imag / overlap if overlap > INCIDENT_FLOOR else 0.0)
    context = state.context + 0.06 * (coherence - state.context)
    memory = state.memory
    if learn_memory:
        drift = 0.33 * memory * (1 - memory**2) if bistable else -0.33 * memory
        memory += 0.035 * (drift + 0.105 * context)

    # Mix the auxiliary oscillator with the forward travelling second band
    # by the same lossless coupling as the original lattice resonators.
    before = state.auxiliary
    auxiliary = lattice.oscillator(before) * np.exp(1j * rotate)
    auxiliary_work = state.auxiliary_work + float(
        lattice.FREQUENCIES[AUX_BAND] * (abs(auxiliary)**2 - abs(before)**2))
    next_body = lattice.tick(body, learning=learn_downstream, nonlinear=nonlinear,
                             clamp=(0, resonant_weight(memory)))
    next_body.weights[0] = resonant_weight(memory)
    incident = next_body.wave[AUX_SITE + 1, AUX_BAND]
    mix = lattice.MIX * source_gain
    cosine, sine = np.cos(mix), np.sin(mix)
    next_body.wave[AUX_SITE + 1, AUX_BAND] = cosine * incident - 1j * sine * auxiliary
    auxiliary = cosine * auxiliary - 1j * sine * incident
    return Medium(next_body, auxiliary, context, memory, auxiliary_work)


def feature_sets(body, previous):
    sample = body.wave[OBS_SITE]
    now = sample[:2]
    # The hidden band is excluded even at the upstream observation site.
    linear = np.r_[1, now, previous, now.conjugate(), previous.conjugate()]
    products = np.r_[now[0] * now[1], now[0].conjugate() * now[1],
                     now[0] * previous[1], previous[0] * now[1],
                     now[0]**2, now[1]**2]
    return now.copy(), linear, np.r_[linear, products]
