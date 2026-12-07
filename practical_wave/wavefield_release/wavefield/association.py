"""Streaming complex associative memory used by synthetic and acoustic experiments."""

import numpy as np
from numba import njit

from .dynamics import local_update


@njit(inline="always")
def read_bank(bank, key):
    answer = np.zeros(bank.shape[0], dtype=np.complex128)
    for port in range(bank.shape[0]):
        for mode in range(bank.shape[1]):
            answer[port] += bank[port, mode] * key[mode]
    return answer


@njit(inline="always")
def advance_bank(bank, key, residual, decay, gain):
    for port in range(bank.shape[0]):
        for mode in range(bank.shape[1]):
            bank[port, mode] = local_update(
                bank[port, mode], residual[port] * key[mode].conjugate(), decay, gain
            )


@njit(inline="always")
def read_sparse_bank(bank, key, support):
    answer = np.zeros(bank.shape[0], dtype=np.complex128)
    for port in range(bank.shape[0]):
        for mode in support:
            answer[port] += bank[port, mode] * key[mode]
    return answer


@njit(inline="always")
def advance_sparse_bank(bank, key, support, residual, gain):
    for port in range(bank.shape[0]):
        for mode in support:
            bank[port, mode] = local_update(
                bank[port, mode], residual[port] * key[mode].conjugate(), 1.0, gain
            )


@njit(inline="always")
def write_at(banks, last_visit, branch, tick, key, value, rule, retention, gain, stats):
    if rule == 0:
        return
    bank = banks[branch]
    elapsed = tick - last_visit[branch]
    if elapsed and retention != 1.0:
        bank *= retention**elapsed
        stats[2] += bank.size
    last_visit[branch] = tick
    residual = value
    if rule == 2:
        residual = residual - read_bank(bank, key)
        stats[0] += bank.size
    advance_bank(bank, key, residual, 1.0, gain)
    stats[1] += bank.size


@njit(inline="always")
def read_at(banks, last_visit, branch, tick, key, retention, stats):
    bank = banks[branch]
    answer = read_bank(bank, key)
    stats[0] += bank.size
    elapsed = tick - last_visit[branch]
    if elapsed and retention != 1.0:
        answer *= retention**elapsed
        stats[2] += len(answer)
    return answer
