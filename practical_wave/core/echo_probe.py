"""A two-hop wave probe using the original reversible CUDA engine."""

import numpy as np

from field.wave_echo import DT, STEPS, operators
from field.wave_echo_fast import FastField, backprop_gradient

# Six local pair differences, and a fixed reference interaction for offset.
PAIRS = ((0, 1), (0, 4), (1, 4), (2, 3), (2, 6), (3, 6), (8, 9))
WIDTH = 8
HIDDEN = tuple(range(10, 17))
OUTPUTS = tuple(range(17, 21))
DECAY = 0.04
INPUT_FREQUENCIES = np.array(
    [0.63, 0.59, 0.65, 0.61, 0.58, 0.62, 0.60, 0.64, 0.63, 0.58]
)


def plan(factory=FastField):
    first = [(a, b, m) for (a, b), m in zip(PAIRS, HIDDEN)]
    paths = first + [(m, 9, output) for output in OUTPUTS for m in HIDDEN]
    freq = np.r_[
        INPUT_FREQUENCIES,
        [INPUT_FREQUENCIES[a] - INPUT_FREQUENCIES[b] for a, b in PAIRS],
        [0.63] * len(OUTPUTS),
    ]
    order = [
        (edge, terms, -sign if edge < len(first) and terms[1][0] == 1 else sign)
        for edge, terms, sign in operators(paths)
    ]
    return factory(freq, order)


def launch(waves):
    """Use the observed eight samples as inputs. Fixed carriers are local."""
    waves = np.asarray(waves, dtype=complex)
    if waves.ndim != 2 or waves.shape[1] != WIDTH:
        raise ValueError("the echo probe expects eight samples per window")
    y = np.zeros((len(waves), 2, len(OUTPUTS) + OUTPUTS[0]))
    y[:, 0, :WIDTH] = 0.36 * waves.real
    y[:, 1, :WIDTH] = 0.36 * waves.imag
    y[:, 0, WIDTH:10] = 0.68
    return y


def target_waves(labels):
    labels = np.asarray(labels, dtype=int)
    target = np.zeros((len(labels), 2, OUTPUTS[-1] + 1))
    desired = -0.10 * np.exp(-1j * 0.63 * DT * STEPS)
    target[np.arange(len(labels)), 0, OUTPUTS[0] + labels] = desired.real
    target[np.arange(len(labels)), 1, OUTPUTS[0] + labels] = desired.imag
    return target


def port_powers(engine, weights, waves):
    final = engine.emit(launch(waves), weights, DECAY)[:, :, OUTPUTS]
    return np.sum(final**2, axis=1)


def fit_echo(model, reference, weights, x, y, batches, *, method, freeze_hidden=False):
    """Same Adam steps for real CUDA echo and independent taped backprop."""
    w = np.array(weights, dtype=float)
    mean = np.zeros_like(w)
    square = np.zeros_like(w)
    for tick, idx in enumerate(batches, 1):
        if method == "cuda_echo":
            g = model.gradient(x[idx], y[idx], w, DECAY, OUTPUTS)
        else:
            g = backprop_gradient(reference, x[idx], y[idx], w, DECAY, OUTPUTS)
        if freeze_hidden:
            g[: len(PAIRS)] = 0.0
        mean = 0.9 * mean + 0.1 * g
        square = 0.98 * square + 0.02 * g * g
        w = np.clip(
            w
            - 0.027
            * (mean / (1 - 0.9**tick))
            / (np.sqrt(square / (1 - 0.98**tick)) + 1e-8),
            -1.3,
            1.3,
        )
    return w
