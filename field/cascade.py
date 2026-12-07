"""Autonomous three-wave field and frozen phase probes."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


N_MODES = 14
TRIPLES = tuple((i, j, i + j) for i, j in combinations(range(1, N_MODES + 1), 2)
                if i + j <= N_MODES)
INDEX = {triple: index for index, triple in enumerate(TRIPLES)}
MIN_WEIGHT = 0.09
MAX_WEIGHT = 0.85
FIRST = INDEX[(2, 3, 5)]
SECOND = INDEX[(2, 5, 7)]
I, J, K = np.array(TRIPLES).T - 1
I_SUM, J_SUM, K_SUM = (np.eye(N_MODES)[nodes] for nodes in (I, J, K))


@dataclass
class State:
    z: np.ndarray
    h: np.ndarray
    w: np.ndarray

    def copy(self):
        return State(self.z.copy(), self.h.copy(), self.w.copy())


def excitation(modes):
    mu = np.full(N_MODES, -1.0)
    mu[np.array(modes) - 1] = 1.0
    return mu


def initialize(seed, modes):
    rng = np.random.default_rng(seed)
    detuning = rng.uniform(-0.18, 0.18, N_MODES)
    phase = rng.uniform(-np.pi, np.pi, N_MODES)
    amplitude = np.where(excitation(modes) > 0, 1.0, 0.005)
    return detuning, blank(amplitude * np.exp(1j * phase))


def blank(z):
    shape = z.shape[:-1] + (len(TRIPLES),)
    return State(z, np.zeros(shape, dtype=np.complex128), np.full(shape, MIN_WEIGHT))


def mixed(z, w):
    i, j, k = z[..., I], z[..., J], z[..., K]
    return ((w * i * j) @ K_SUM
            - (0.5 * w * k * j.conj()) @ I_SUM
            - (0.5 * w * k * i.conj()) @ J_SUM)


def velocity(z, w, drift):
    return (drift - abs(z)**2) * z + mixed(z, w)


def advance(state, drift, dt, clamp=None):
    """Update all variables by Euler from the same old state."""
    z, h, w = state.z, state.h, state.w
    signal = z[..., I] * z[..., J] * z[..., K].conj()
    next_w = w + dt * (0.85 * np.maximum(abs(h) - 0.012, 0) * (MAX_WEIGHT - w)
                       - 0.001 * (w - MIN_WEIGHT))
    if clamp is not None:
        index, value = clamp
        next_w[..., index] = value
    return State(z + dt * velocity(z, w, drift), h + (dt / 3) * (signal - h), next_w)


def steps(duration, dt):
    ticks = round(duration / dt)
    if ticks <= 0 or not np.isclose(ticks * dt, duration, rtol=0, atol=1e-12):
        raise ValueError("duration must be an integer number of positive Euler steps")
    return ticks


def evolve(state, drift, duration, dt, clamp=None, trace=None):
    for _ in range(steps(duration, dt)):
        state = advance(state, drift, dt, clamp=clamp)
        if trace is not None:
            trace.append(state)
    return state


def phase_probe(z, w, drift, driven, receiving, dt, angles=(np.pi / 2, -np.pi / 2)):
    """Compare phased branches with the same reset, frozen weights and no trace state."""
    branches = np.broadcast_to(z[..., None, :], z.shape[:-1] + (1 + len(angles), N_MODES)).copy()
    branches[..., :, receiving - 1] = 0
    branches[..., 1:, driven - 1] *= np.exp(1j * np.array(angles))
    for _ in range(steps(4, dt)):
        branches += dt * velocity(branches, w[..., None, :], drift[..., None, :])
    difference = branches[..., 1:, :] - branches[..., :1, :]
    energy = abs(difference)**2
    directed = energy[..., receiving - 1]
    total = energy.sum(axis=-1)
    eligible_total = total - energy[..., driven - 1]
    address = np.divide(directed, eligible_total, out=np.zeros_like(directed), where=eligible_total >= 1e-8)
    return dict(response=abs(difference[..., receiving - 1]).mean(axis=-1),
                address=address.mean(axis=-1), energy=total.mean(axis=-1),
                eligible_energy=eligible_total.mean(axis=-1),
                unshifted=abs(branches[..., 0, receiving - 1]), difference=difference)


def erased(state, index):
    result = state.copy()
    result.w[..., index] = MIN_WEIGHT
    return result


def redistribute(state, first, second):
    """Preserve total weight at the split, excluding A and B as recipients."""
    result = erased(state, first)
    remaining = float(state.w[first] - MIN_WEIGHT)
    eligible = np.ones(len(TRIPLES), dtype=bool)
    eligible[[first, second]] = False
    while remaining > 1e-12:
        available = eligible & (result.w < MAX_WEIGHT - 1e-12)
        if not available.any():
            raise ValueError("Insufficient headroom for the equal-weight control")
        addition = np.minimum(remaining / available.sum(), MAX_WEIGHT - result.w[available])
        result.w[available] += addition
        remaining -= addition.sum()
    return result


def secondaries(modes):
    return tuple(sorted({tuple(sorted((middle, active))) + (middle + active,)
                         for i, j in combinations(modes, 2) if (middle := i + j) not in modes
                         for active in modes if middle + active <= N_MODES}))
