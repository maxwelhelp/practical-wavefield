"""Shared gain reservoir with explicit transfer and loss accounting."""

from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class PumpConfig:
    injection: float = 0.46
    saturation: float = 0.8
    steps: int = 96
    dt: float = 0.20

    def __post_init__(self):
        if (
            not 0 <= self.injection <= 3
            or not 0 <= self.saturation <= 3
            or not 1 <= self.steps <= 5000
            or not 0 < self.dt <= 0.25
        ):
            raise ValueError("invalid pump operating point")


@njit
def _settle(scores, injection, saturation, steps, dt):
    count = len(scores)
    # The measured overlap acts as a launch pulse and decreases modal loss.
    initial = 0.06 * scores
    density = initial.copy()
    reservoir = 0.0
    fed = 0.0
    decay = 0.0
    for _ in range(steps):
        fed += dt * injection
        reservoir += dt * injection
        washout = reservoir * (1.0 - np.exp(-0.5 * dt))
        reservoir -= washout
        decay += washout
        total = density.sum()
        transfer = min(reservoir, dt * reservoir * total)
        for i in range(count):
            intensity = density[i]
            remain = intensity * np.exp(
                -dt * (1.15 - 0.95 * scores[i] + saturation * intensity)
            )
            decay += intensity - remain
            density[i] = remain + transfer * intensity / max(1e-15, total)
        reservoir -= transfer
    return density, reservoir, fed, decay, initial.sum()


@njit
def _batch(scores, injection, saturation, steps, dt):
    energy = np.empty_like(scores)
    record = np.zeros((len(scores), 4))
    for i in range(len(scores)):
        energy[i], record[i, 0], record[i, 1], record[i, 2], record[i, 3] = _settle(
            scores[i], injection, saturation, steps, dt
        )
    return energy, record


def settle(scores, config=PumpConfig()):
    """Return output intensities and reservoir, pump, loss, launch energy."""
    scores = np.ascontiguousarray(scores, dtype=np.float64)
    if (
        scores.ndim != 2
        or not scores.shape[1]
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("overlaps must be a finite matrix in [0, 1]")
    return _batch(scores, config.injection, config.saturation, config.steps, config.dt)
