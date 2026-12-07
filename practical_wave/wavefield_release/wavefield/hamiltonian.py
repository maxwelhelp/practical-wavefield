"""Symmetric Hamiltonian split used by the CPU and CUDA backends."""

import numpy as np

# Expand Re((q_i+ip_i)(q_j+ip_j)(q_k-ip_k)) into real monomials.
TERMS = ((0, 0, 0, 1), (1, 1, 0, -1), (0, 1, 1, 1), (1, 0, 1, 1))
TRIADS = ((0, 1, 3), (3, 2, 4), (4, 1, 5), (5, 2, 6))
STEPS = 28
DT = 0.09


def rotate(z, omega, duration):
    q, p = z[:, 0, :], z[:, 1, :]
    cos, sin = np.cos(omega * duration), np.sin(omega * duration)
    return np.stack((cos * q + sin * p, cos * p - sin * q), axis=1)


def operators(triads):
    direct = [
        (g, ((a, i), (b, j), (c, k)), sign)
        for g, (i, j, k) in enumerate(triads)
        for a, b, c, sign in TERMS
    ]
    return direct + direct[::-1]
