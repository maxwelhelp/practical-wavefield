"""Zoology MQAR token construction at the pinned upstream revision."""

import numpy as np
import torch

REVISION = "1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb"
VOCAB = 512
LENGTH = 128


def mqar(examples, pairs, seed, *, length=LENGTH, vocab=VOCAB):
    if length % 2 or vocab <= length or not 1 <= pairs <= length // 4:
        raise ValueError(
            "MQAR requires an even length, vocab > length and 4*pairs <= length"
        )
    # Keep NumPy's legacy RNG and the draw order used by the pinned generator.
    rng = np.random.RandomState(seed)
    keys = np.stack(
        [
            rng.choice(np.arange(1, vocab // 2), pairs, replace=False)
            for _ in range(examples)
        ]
    )
    values = np.stack(
        [
            rng.choice(np.arange(vocab // 2, vocab), pairs, replace=False)
            for _ in range(examples)
        ]
    )
    context = 2 * pairs
    slots = (length - context) // 2
    p = 0.01 * np.arange(1, slots + 1) ** (-0.99)
    positions = (
        np.stack(
            [
                rng.choice(slots, pairs, replace=False, p=p / p.sum())
                for _ in range(examples)
            ]
        )
        * 2
        + context
    )
    inputs = np.zeros((examples, length), dtype=np.int64)
    inputs[:, :context:2], inputs[:, 1:context:2] = keys, values
    targets = np.full(inputs.shape, -100, dtype=np.int64)
    np.put_along_axis(inputs, positions, keys, axis=1)
    np.put_along_axis(targets, positions, values, axis=1)
    inputs = torch.from_numpy(inputs)
    mask = inputs == 0
    fill = torch.randint(
        vocab, inputs.shape, generator=torch.Generator().manual_seed(seed + 999)
    )
    inputs[mask] = fill[mask]
    return inputs, torch.from_numpy(targets)
