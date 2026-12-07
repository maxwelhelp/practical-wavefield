"""The fast field and its observation boundary."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    seed: int
    radius: float = 1.3
    alpha: float = 0.35
    angle: float = 0.15
    strategy: str = "adaptive"
    warmup: int = 256
    start: int = 0


ACTIONS = 17
OBS = slice(16, 24)
HISTORY = 4
CONTEXT = 32 + 3 * ACTIONS


def initial(config):
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 0]))
    weights = np.zeros((64, 64))
    for row in weights:
        indices = rng.choice(64, 8, replace=False)
        values = rng.normal(size=8)
        row[indices] = values - values.mean()
    weights *= config.radius / max(abs(np.linalg.eigvals(weights)))
    if config.start:
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 0, config.start]))
    return weights, rng.normal(0, 0.01, 64)


def step(x, action, weights, config):
    if action:
        pair = 2 * ((action - 1) // 2)
        angle = config.angle if action % 2 else -config.angle
        cosine, sine = np.cos(angle), np.sin(angle)
        x = x.copy()
        left, right = x[..., pair].copy(), x[..., pair + 1].copy()
        x[..., pair] = cosine * left - sine * right
        x[..., pair + 1] = sine * left + cosine * right
    recurrent = weights @ x if x.ndim == 1 else x @ weights.T
    return (1 - config.alpha) * x + config.alpha * np.tanh(recurrent)


def history(x):
    return np.tile(x[OBS], (HISTORY, 1)), np.zeros(HISTORY - 1, dtype=int)


def context(observations, actions):
    return np.concatenate((observations.ravel(), np.eye(ACTIONS)[actions].ravel()))


def episode(x, action, weights, config):
    base = x[OBS].copy()
    observations = []
    for tick in range(1, 9):
        x = step(x, action if tick == 1 else 0, weights, config)
        if tick == 2:
            early = x[OBS] - base
        if tick >= 5:
            observations.append(x[OBS].copy())
    return x, (np.array(observations), np.zeros(3, dtype=int)), np.array((early, x[OBS] - base))


def plan(x, actions, weights, config):
    """Execute one fixed sequence on one state or a batch of identical branches."""
    for action in actions:
        x = step(x, action, weights, config)
        for _ in range(7):
            x = step(x, 0, weights, config)
    return x
