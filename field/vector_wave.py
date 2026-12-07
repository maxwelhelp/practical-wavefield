"""A spatial polarization learner whose memory changes the waves it transmits."""
from dataclasses import dataclass, field
from collections import deque

import numpy as np

from .vector_polarization import rotation


DIM = 12
CELLS = 26
A_SITE = 6
B_SITE = 17
PASS = 0.90
STOP = 0.16
EQUAL = np.sqrt((2 * PASS**2 + (DIM - 2) * STOP**2) / DIM)
RATE = 0.003
PRODUCT_THRESHOLD = 0.035


@dataclass
class Polarizer:
    tensor: np.ndarray = field(default_factory=lambda: np.zeros((DIM, DIM)))
    delay: deque = field(default_factory=lambda: deque(maxlen=3))
    basis: np.ndarray = field(default_factory=lambda: np.eye(DIM)[:, :2])
    values: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def observe(self, x, tick):
        if len(self.delay) == self.delay.maxlen:
            y = self.delay[0]
            self.tensor += RATE * ((np.outer(x, y) + np.outer(y, x)) / 2 - self.tensor)
            if tick % 32 == 0:
                values, vectors = np.linalg.eigh(self.tensor)
                rank = self.basis.shape[1]
                candidate = vectors[:, -rank:][:, ::-1]
                signs = np.where((self.basis * candidate).sum(axis=0) < 0, -1, 1)
                self.basis = candidate * signs
                self.values = values[-rank:][::-1]
        self.delay.append(x.copy())

    def copy(self):
        return Polarizer(self.tensor.copy(), deque((x.copy() for x in self.delay), maxlen=3),
                         self.basis.copy(), self.values.copy())


@dataclass
class Grid:
    wave: np.ndarray = field(default_factory=lambda: np.zeros((CELLS, DIM)))
    first: Polarizer = field(default_factory=Polarizer)
    local_input: Polarizer = field(default_factory=Polarizer)
    second: np.ndarray = field(default_factory=lambda: np.zeros(DIM))
    tick: int = 0
    supplied: float = 0.0
    rejected: float = 0.0
    escaped: float = 0.0
    exchange_error: float = 0.0
    joint_flux: float = 0.0
    transmitted_a: float = 0.0

    def copy(self):
        return Grid(self.wave.copy(), self.first.copy(), self.local_input.copy(), self.second.copy(),
                    self.tick, self.supplied, self.rejected, self.escaped, self.exchange_error,
                    self.joint_flux, self.transmitted_a)


def input_stream(seed, count):
    rng = np.random.default_rng(seed)
    axes = rotation(rng, DIM)
    unrelated = rotation(rng, DIM)[:, :2]
    phases = rng.uniform(-np.pi, np.pi, 2)
    frequency = rng.uniform([0.12, 0.27], [0.14, 0.31])
    signals = rng.normal(size=(count, DIM))
    signals[:, :2] = np.sqrt(2) * np.cos(np.arange(count)[:, None] * frequency + phases)
    return signals @ axes.T, axes[:, :3], unrelated


def mixer(x, axes, strength=0.26):
    """A reciprocal local triad defined by the test medium, with passive RK4 transport."""
    before = axes.T @ x
    current = before.copy()

    def derivative(state):
        a, b, c = state
        return strength * np.array([-0.5 * b * c, -0.5 * a * c, a * b])

    for _ in range(2):
        k1 = derivative(current)
        k2 = derivative(current + k1 / 4)
        k3 = derivative(current + k2 / 4)
        k4 = derivative(current + k3 / 2)
        current += (k1 + 2 * k2 + 2 * k3 + k4) / 12
    change = axes @ (current - before)
    return x + change, change, float(current @ current - before @ before)


def first_gate(x, basis):
    if basis is None:
        return EQUAL * x
    return STOP * x + (PASS - STOP) * (basis @ (basis.T @ x))


def second_gate(x, direction):
    strength = np.linalg.norm(direction)
    if strength <= PRODUCT_THRESHOLD:
        return 0.28 * x
    unit = direction / strength
    gain = 0.54 * min((strength - PRODUCT_THRESHOLD) / 0.11, 1.0)
    return 0.28 * x + gain * unit * (x @ unit)


def advance(state, pulse, axes, *, mode="learned", static_basis=None, learn_first=True,
            learn_second=True, nonlinear=True, return_amplitude=0.0):
    wave = state.wave
    old_tail = wave[-1].copy()
    a_in = wave[A_SITE].copy()
    b_in = wave[B_SITE].copy()
    basis = None
    if mode == "learned" and state.first.values[1] > 0.20:
        basis = state.first.basis
    elif mode == "static":
        basis = static_basis
    forwarded = first_gate(a_in, basis)
    wave[A_SITE] = forwarded
    state.transmitted_a += float(forwarded @ forwarded)
    if nonlinear:
        transitioned, change, balance = mixer(b_in, axes)
    else:
        transitioned, change, balance = b_in, np.zeros(DIM), 0.0
    output = second_gate(transitioned, state.second)
    wave[B_SITE] = output

    if learn_first:
        state.first.observe(a_in, state.tick)
    if learn_second:
        local = state.local_input
        if local.values[1] > 0.05:
            features = local.basis.T @ b_in
            residual = change - local.basis @ (local.basis.T @ change)
            state.second += RATE * (features[0] * features[1] * residual - state.second)
        local.observe(b_in, state.tick)

    # The return option is a passive ring coupler. The unused port exits.
    retained = np.sqrt(1 - return_amplitude**2)
    arriving = retained * pulse + return_amplitude * old_tail
    escaped = retained * old_tail - return_amplitude * pulse
    wave[1:] = wave[:-1]
    wave[0] = arriving
    state.supplied += float(pulse @ pulse)
    state.rejected += float(a_in @ a_in - forwarded @ forwarded
                            + transitioned @ transitioned - output @ output)
    state.escaped += float(escaped @ escaped)
    state.exchange_error += balance
    state.joint_flux += float((change @ axes[:, 2])**2)
    state.tick += 1
    return output


def frozen_response(state, axes, mode="learned"):
    pulse = 0.15 * (axes[:, 0] + axes[:, 1])
    response = {}
    for name in ("trained", "erased_second"):
        coupled = state.copy()
        if name == "erased_second":
            coupled.second[:] = 0
        coupled.wave[:] = 0
        first_arrival = None
        b_peak = 0.0
        for t in range(CELLS + 1):
            stimulus = pulse if t == 0 else np.zeros(DIM)
            if np.linalg.norm(coupled.wave[B_SITE]) > 1e-12 and first_arrival is None:
                first_arrival = t
            emitted = advance(coupled, stimulus, axes, mode=mode, learn_first=False, learn_second=False)
            b_peak = max(b_peak, abs(emitted @ axes[:, 2]))
        response[name] = dict(arrival_tick=first_arrival, peak=float(b_peak))
    return response


def measure(state, axes, split, pulse_count):
    strength = np.linalg.norm(state.second)
    alignment = abs(state.second @ axes[:, 2]) / max(strength, 1e-15)
    budget_error = (state.supplied - state.escaped - state.rejected - np.sum(state.wave**2)
                    + state.exchange_error)
    return dict(strength=float(strength), alignment=float(min(alignment, 1)),
                angle_deg=float(np.degrees(np.arccos(min(alignment, 1)))),
                generated_energy_per_tick=float((state.joint_flux - split.joint_flux) / pulse_count),
                transmitted_energy_per_tick=float((state.transmitted_a - split.transmitted_a) / pulse_count),
                energy_residual=float(budget_error), input_energy=state.supplied,
                integrator_residual=state.exchange_error)
