"""Incremental inverse correlation updates shared by conditioned banks."""

import numpy as np
from numba import njit


@njit(inline="always")
def inverse_direction(matrix, key):
    width = len(key)
    direction = np.zeros(width, dtype=np.complex128)
    for i in range(width):
        for j in range(width):
            direction[i] += matrix[i, j] * key[j]
    return direction


@njit(inline="always")
def record_covariance(matrix, direction, leverage):
    for i in range(len(direction)):
        for j in range(len(direction)):
            matrix[i, j] -= direction[i] * direction[j].conjugate() / (1.0 + leverage)
