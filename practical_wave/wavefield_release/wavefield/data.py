"""Synthetic streaming task with independent episode and training seeds."""

import numpy as np

FIRST = np.array([1.0, -1.0, 1.0, -1.0])
SECOND = np.array([1.0, 1.0, -1.0, -1.0])
PROFILES = np.array(
    [
        np.r_[FIRST, FIRST],
        np.r_[FIRST, -FIRST],
        np.r_[SECOND, SECOND],
        np.r_[SECOND, -SECOND],
    ]
)


def profiles(count):
    if count == 4:
        return PROFILES.copy()
    matrix = np.ones((1, 1))
    while len(matrix) < 2 * count:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix[1 : count + 1]


def distort(waves, rng, condition, *, equal_phase=False):
    width = waves.shape[-1]
    active = np.any(waves != 0, axis=1)
    jitter = (0.09 if condition == "nominal" else 0.35) * (
        8 / width if equal_phase else 1.0
    )
    scale = 0.08 if condition == "nominal" else 0.23
    x = waves[active]
    phase = rng.uniform(-np.pi, np.pi, (len(x), 1))
    shift = rng.uniform(-jitter, jitter, (len(x), 1)) * (
        np.arange(width) - 0.5 * (width - 1)
    )
    x = x * np.exp(1j * (phase + shift))
    x += scale * (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape))
    result = np.zeros_like(waves, dtype=complex)
    result[active] = np.sqrt(width) * x / np.linalg.norm(x, axis=1, keepdims=True)
    return result


def training(seed, count, condition):
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.arange(count) % 4)
    wave = PROFILES[labels].astype(complex)
    mixed = rng.random(count) < 0.22
    wave[mixed] += 0.55j * PROFILES[labels[mixed] ^ 1]
    return distort(wave, rng, condition), labels


def random_codes(rng, count, width):
    return np.exp(1j * rng.uniform(-np.pi, np.pi, (count, width))) / np.sqrt(width)


def episode(
    seed, branches, size=24, width=16, condition="nominal", *, equal_phase=False
):
    rng = np.random.default_rng(seed)
    context = profiles(branches)
    dictionary = random_codes(rng, 128, width)
    symbols = random_codes(rng, 128, width)
    current = rng.integers(len(symbols), size=(branches, size))
    rows = []
    changes = np.zeros((branches, size), bool)

    def add(action, b, k, phase=-1, wave="clear"):
        signal = context[b].astype(complex)
        rival = context[(b + 1) % branches]
        if wave == "mixed":
            signal = 0.70 * signal + 0.70j * rival
        elif wave == "wrong":
            signal = 0.45 * signal + 0.89j * rival
        elif wave == "quiet":
            signal *= 0
        rows.append((action, b, k, current[b, k], phase, signal))

    for b, k in rng.permutation(np.array(list(np.ndindex(branches, size)))):
        add(1, b, k)
    for b in rng.permutation(branches):
        for k in rng.permutation(size):
            add(2, b, k, 0)
    for b in rng.permutation(branches):
        for k in rng.permutation(size)[: size // 4]:
            changes[b, k] = True
            current[b, k] = (current[b, k] + rng.integers(1, len(symbols))) % len(
                symbols
            )
            mode = rng.choice(["clear", "mixed", "wrong"], p=[0.28, 0.60, 0.12])
            add(1, b, k, wave=mode)
            if mode != "clear" and rng.random() < 0.7:
                add(2, b, k, 1)
                add(1, b, k)
    for b in rng.permutation(branches):
        for j, k in enumerate(rng.permutation(size)):
            if condition == "quiet" and j % 5 in (1, 2):
                mode = "quiet"
            else:
                mode = "mixed" if rng.random() < 0.37 else "clear"
            add(2, b, k, 2 if changes[b, k] else 3, wave=mode)
    actions, truth, indices, labels, kinds, wave = (np.asarray(v) for v in zip(*rows))
    waves = distort(
        wave,
        rng,
        condition if condition == "phase" else "nominal",
        equal_phase=equal_phase,
    )
    keys = dictionary[indices]
    values = np.zeros((len(keys), width), complex)
    values[actions == 1] = symbols[labels[actions == 1]]
    return waves, keys, values, actions, labels, kinds, truth, symbols
