"""Matched temporal filtering, with a structured transform for Walsh profiles."""

import numpy as np
from numba import njit


@njit
def butterfly(waves):
    result = waves.copy()
    for row in result:
        span = 1
        while span < len(row):
            for start in range(0, len(row), 2 * span):
                for j in range(start, start + span):
                    a, b = row[j], row[j + span]
                    row[j] = a + b
                    row[j + span] = a - b
            span *= 2
    return result


class MatchedProbe:
    def __init__(self, profiles, *, structured=True):
        self.coefficients = np.ascontiguousarray(profiles.conj().T)
        self.norms = (abs(profiles) ** 2).sum(axis=1)
        self.ports = None
        width = profiles.shape[1]
        if structured and width >= 32 and width & (width - 1) == 0:
            shape = np.ones((1, 1))
            while len(shape) < width:
                shape = np.block([[shape, shape], [shape, -shape]])
            indices = {row.tobytes(): i for i, row in enumerate(shape)}
            if np.all(profiles.imag == 0):
                matched = [
                    indices.get(np.ascontiguousarray(row.real, dtype=float).tobytes())
                    for row in profiles
                ]
                if None not in matched:
                    self.ports = np.asarray(matched, dtype=np.int64)

    def powers(self, waves):
        z = (
            waves @ self.coefficients
            if self.ports is None
            else butterfly(waves)[:, self.ports]
        )
        energy = (abs(waves) ** 2).sum(axis=1, keepdims=True)
        return np.clip(abs(z) ** 2 / np.maximum(1e-15, self.norms * energy), 0.0, 1.0)

    def cost(self, windows):
        width, ports = self.coefficients.shape
        if self.ports is None:
            return dict(probe_complex_mac=windows * width * ports)
        return dict(probe_butterflies=windows * (width // 2) * (width.bit_length() - 1))
