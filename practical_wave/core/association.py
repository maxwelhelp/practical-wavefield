"""Streaming complex associative memory used by synthetic and acoustic experiments."""
from dataclasses import dataclass

import numpy as np
from numba import njit

from ..dynamics import RESONATOR_THRESHOLD, local_update, resonator


@dataclass(frozen=True)
class MemoryConfig:
    rule: str = 'delta'
    routing: str = 'dense'
    retention: float = .9995
    gain: float = .8

    def __post_init__(self):
        if self.rule not in ('additive', 'delta', 'frozen'):
            raise ValueError('unknown write rule')
        if self.routing not in ('dense', 'stateless', 'bistable', 'bistable_full', 'unpumped'):
            raise ValueError('unknown routing')
        if not 0. < self.retention <= 1. or not 0. <= self.gain <= 1.:
            raise ValueError('retention and gain must be in their stable ranges')


@njit(inline='always')
def read_bank(bank, key):
    answer = np.zeros(bank.shape[0], dtype=np.complex128)
    for port in range(bank.shape[0]):
        for mode in range(bank.shape[1]):
            answer[port] += bank[port, mode] * key[mode]
    return answer


@njit(inline='always')
def advance_bank(bank, key, residual, decay, gain):
    for port in range(bank.shape[0]):
        for mode in range(bank.shape[1]):
            bank[port, mode] = local_update(
                bank[port, mode], residual[port] * key[mode].conjugate(), decay, gain)


@njit(inline='always')
def read_sparse_bank(bank, key, support):
    answer = np.zeros(bank.shape[0],dtype=np.complex128)
    for port in range(bank.shape[0]):
        for mode in support:
            answer[port] += bank[port,mode]*key[mode]
    return answer


@njit(inline='always')
def advance_sparse_bank(bank, key, support, residual, gain):
    for port in range(bank.shape[0]):
        for mode in support:
            bank[port,mode] = local_update(
                bank[port,mode], residual[port]*key[mode].conjugate(), 1., gain)


@njit(inline='always')
def write_at(banks, last_visit, branch, tick, key, value, rule, retention, gain, stats):
    if rule == 0:
        return
    bank = banks[branch]
    elapsed = tick - last_visit[branch]
    if elapsed and retention != 1.:
        bank *= retention**elapsed
        stats[2] += bank.size
    last_visit[branch] = tick
    residual = value
    if rule == 2:
        residual = residual - read_bank(bank, key)
        stats[0] += bank.size
    advance_bank(bank, key, residual, 1., gain)
    stats[1] += bank.size


@njit(inline='always')
def read_at(banks, last_visit, branch, tick, key, retention, stats):
    bank = banks[branch]
    answer = read_bank(bank, key)
    stats[0] += bank.size
    elapsed = tick - last_visit[branch]
    if elapsed and retention != 1.:
        answer *= retention**elapsed
        stats[2] += len(answer)
    return answer


@njit
def legacy_recall(tokens, keys, values, write_ticks, plastic, retention):
    """Zoology adapter preserving the original benchmark's one-tick key delay."""
    width = keys.shape[1]
    waves = np.zeros((len(tokens), width), dtype=np.complex128)
    conductance = np.zeros((width, width), dtype=np.complex128)
    previous_key = 0
    for tick, token in enumerate(tokens):
        is_key = 0 < token < len(keys)
        if is_key:
            waves[tick] = .08 * keys[token] + read_bank(conductance, keys[token])
        if plastic:
            if tick < write_ticks and token >= len(keys) and previous_key > 0:
                advance_bank(conductance, keys[previous_key], values[token-len(keys)], retention, .8)
            else:
                conductance *= retention
        previous_key = token if is_key else 0
    return waves


@njit
def _run(keys, values, pilots, ticks, actions, references, rule, routing, retention, gain):
    width = keys.shape[1]
    ports = values.shape[1]
    bank_count = len(references)
    banks = np.zeros((bank_count, ports, width), dtype=np.complex128)
    last_visit = np.zeros(bank_count, dtype=np.int64)
    amplitude = np.zeros(bank_count)
    responses = np.zeros_like(values)
    selected = np.full(len(keys), -1, dtype=np.int64)
    stats = np.zeros(5, dtype=np.int64)
    previous_tick = 0
    for i, action in enumerate(actions):
        # For the grouped control, every method receives the same pilot.
        choice = 0
        if bank_count > 1:
            peak = -np.inf
            for branch in range(bank_count):
                score = (pilots[i] * references[branch].conjugate()).real
                if score > peak:
                    peak = score
                    choice = branch
            stats[3] += bank_count
            if routing >= 2:
                # A confident coherent pilot writes the winning mode. Ambiguous
                # pilots leave the pumped mode to its autonomous dynamics.
                confident = peak >= .66 and abs(pilots[i]) >= .82
                pumped = routing != 4
                if not pumped:
                    amplitude *= .98**max(0, ticks[i]-previous_tick-1)
                for branch in range(bank_count):
                    drive = (.85 if branch == choice else -1.) if confident else 0.
                    amplitude[branch] = resonator(amplitude[branch], drive, pumped)
                stats[4] += bank_count
                strongest = amplitude.argmax()
                if amplitude[strongest] >= RESONATOR_THRESHOLD:
                    choice = strongest
        previous_tick = ticks[i]
        if action == 0:
            continue
        selected[i] = choice
        if action == 1:
            write_at(banks,last_visit,choice,ticks[i],keys[i],values[i],rule,retention,gain,stats)
        elif action == 2:
            first, stop = (0, bank_count) if routing in (0, 3) else (choice, choice+1)
            for branch in range(first, stop):
                answer = read_at(banks,last_visit,branch,ticks[i],keys[i],retention,stats)
                if routing != 3 or branch == choice:
                    responses[i] += answer
    return responses, selected, stats


def run_episode(keys, values, actions, *, pilots=None, ticks=None, branches=1, config=MemoryConfig()):
    """Read/write/idle events (2/1/0) at successive or explicitly spaced ticks."""
    keys = np.ascontiguousarray(keys, dtype=np.complex128)
    values = np.ascontiguousarray(values, dtype=np.complex128)
    actions = np.asarray(actions, dtype=np.int64)
    ticks = np.arange(len(actions)) if ticks is None else np.asarray(ticks, dtype=np.int64)
    pilots = np.ones(len(actions), dtype=complex) if pilots is None else np.asarray(pilots, dtype=complex)
    if (keys.ndim != 2 or values.ndim != 2 or actions.ndim != 1 or
            len(keys) != len(actions) or len(values) != len(actions) or
            pilots.shape != actions.shape or ticks.shape != actions.shape or branches < 1 or
            np.any(ticks < 0) or np.any(np.diff(ticks) < 0) or np.any((actions < 0) | (actions > 2))):
        raise ValueError('invalid memory episode')
    references = np.exp(2j*np.pi*np.arange(branches)/branches)
    return _run(keys, values, pilots, ticks, actions, references,
                ('frozen', 'additive', 'delta').index(config.rule),
                ('dense', 'stateless', 'bistable', 'bistable_full', 'unpumped').index(config.routing),
                config.retention, config.gain)
