"""Projection and inverse-covariance routing for the existing associative banks."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..dynamics import RESONATOR_THRESHOLD, resonator
from .association import advance_bank, advance_sparse_bank, read_bank, read_sparse_bank

COSTS = (
    "bank_read_mac",
    "synapse_updates",
    "projection_mac",
    "covariance_mac",
    "feature_route_mac",
    "basis_vector_writes",
)


@dataclass(frozen=True)
class ResidualConfig:
    route: str = "qr"
    rule: str = "guarded"
    ridge: float = 0.02
    novelty_threshold: float = 0.10
    gain: float = 0.8
    rank_limit: int = 0
    sparse: bool = False

    def __post_init__(self):
        if self.route not in ("oracle", "hash", "qr", "ridge", "weighted_qr"):
            raise ValueError("unknown residual router")
        if self.rule not in ("delta", "guarded", "rls", "latest", "sketch"):
            raise ValueError("unknown update")
        if (
            self.ridge <= 0
            or not 0 <= self.gain <= 1
            or self.rank_limit < 0
            or not 0 <= self.novelty_threshold <= 1
        ):
            raise ValueError("invalid rank, ridge or gain")
        if self.rule == "latest" and self.route != "oracle":
            raise ValueError("replacement RLS expects an externally identified bank")
        if self.rule == "sketch" and self.route != "weighted_qr":
            raise ValueError("sketch update needs the weighted orthogonal basis")
        if self.sparse and (self.route != "oracle" or self.rule != "delta"):
            raise ValueError(
                "sparse execution supports normalized delta with known addresses"
            )


@njit(inline="always")
def squared_norm(vector):
    return np.vdot(vector, vector).real


@njit(inline="always")
def project_out(basis, rank, key):
    """Two modified Gram–Schmidt passes against an orthonormal row basis."""
    residual = key.copy()
    for _ in range(2):
        for i in range(rank):
            coef = np.vdot(basis[i], residual)
            residual -= coef * basis[i]
    return residual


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


@njit(inline="always")
def weighted_residual(basis, powers, rank, key, ridge):
    """Diagonal covariance approximation in the bank's orthogonal basis."""
    result = key.copy()
    for mode in range(rank):
        strength = powers[mode] / (powers[mode] + ridge)
        result -= strength * np.vdot(basis[mode], key) * basis[mode]
    return result


@njit
def _episode(
    keys,
    values,
    actions,
    announced,
    known,
    hashes,
    old_values,
    count,
    router,
    rule,
    ridge,
    novelty_threshold,
    gain,
    rank_limit,
    sparse,
):
    width = keys.shape[1]
    ports = values.shape[1]
    banks = np.zeros((count, ports, width), dtype=np.complex128)
    need_qr = router in (2, 4)
    need_cov = router == 3 or rule in (1, 2, 3)
    bases = np.zeros((count, rank_limit if need_qr else 0, width), dtype=np.complex128)
    ranks = np.zeros(count, dtype=np.int64)
    powers = np.zeros((count, rank_limit if router == 4 else 0))
    inverse = np.zeros(
        (count, width if need_cov else 0, width if need_cov else 0), dtype=np.complex128
    )
    if need_cov:
        for b in range(count):
            for j in range(width):
                inverse[b, j, j] = 1.0 / ridge
    load = np.zeros(count, dtype=np.int64)
    result = np.zeros_like(values)
    routes = np.full(len(actions), -1, dtype=np.int64)
    detected = np.zeros(len(actions), dtype=np.bool_)
    novelty = np.zeros((len(actions), count))
    stats = np.zeros(6, dtype=np.int64)
    for t, action in enumerate(actions):
        if action == 0:
            continue
        key = keys[t]
        energy = squared_norm(key)
        if energy < 1e-14:
            continue
        new = announced[t] == 1
        if router == 0:
            branch = known[t]
        elif router == 1:
            scores = read_bank(hashes, key).real
            branch = np.argmax(scores)
            stats[4] += count * width
        else:
            for b in range(count):
                if router == 2:
                    residual = project_out(bases[b], ranks[b], key)
                    stats[2] += 4 * ranks[b] * width
                    novelty[t, b] = min(1.0, squared_norm(residual) / energy)
                elif router == 4:
                    residual = weighted_residual(
                        bases[b], powers[b], ranks[b], key, ridge
                    )
                    stats[2] += (2 * ranks[b] + 1) * width
                    novelty[t, b] = min(
                        1.0, max(0.0, np.vdot(key, residual).real / energy)
                    )
                else:
                    direction = inverse_direction(inverse[b], key)
                    stats[3] += width * (width + 1)
                    leverage = np.vdot(key, direction).real
                    novelty[t, b] = min(1.0, max(0.0, ridge * leverage / energy))
            nearest = novelty[t].argmin()
            new = announced[t] == 1 or (
                announced[t] < 0 and novelty[t, nearest] > novelty_threshold
            )
            branch = nearest
            if action == 1 and new:
                branch = 0
                for b in range(1, count):
                    if novelty[t, b] > novelty[t, branch] + 1e-9 or (
                        abs(novelty[t, b] - novelty[t, branch]) <= 1e-9
                        and load[b] < load[branch]
                    ):
                        branch = b
        routes[t] = branch
        detected[t] = new
        support = np.flatnonzero(key) if sparse else np.empty(0, dtype=np.int64)
        active = len(support) if sparse else width
        if action == 2:
            result[t] = (
                read_sparse_bank(banks[branch], key, support)
                if sparse
                else read_bank(banks[branch], key)
            )
            stats[0] += active * ports
            continue

        if need_qr and new and ranks[branch] < rank_limit:
            r = project_out(bases[branch], ranks[branch], key)
            stats[2] += 4 * ranks[branch] * width
            remaining = squared_norm(r)
            if remaining > 1e-10 * energy:
                bases[branch, ranks[branch]] = r / np.sqrt(remaining)
                ranks[branch] += 1
                stats[5] += width

        if rule == 0:  # normalized delta
            estimate = (
                read_sparse_bank(banks[branch], key, support)
                if sparse
                else read_bank(banks[branch], key)
            )
            residual = values[t] - estimate
            stats[0] += active * ports
            if sparse:
                advance_sparse_bank(
                    banks[branch], key, support, residual, gain / energy
                )
            else:
                advance_bank(banks[branch], key, residual, 1.0, gain / energy)
        elif rule == 4:
            direction = weighted_residual(
                bases[branch], powers[branch], ranks[branch], key, ridge
            )
            leverage = max(1e-15, np.vdot(key, direction).real)
            stats[2] += (2 * ranks[branch] + 1) * width
            residual = values[t] - read_bank(banks[branch], key)
            stats[0] += width * ports
            advance_bank(banks[branch], direction, residual, 1.0, gain / leverage)
        else:
            matrix = inverse[branch]
            direction = inverse_direction(matrix, key)
            leverage = max(1e-15, np.vdot(key, direction).real)
            stats[3] += width * (width + 1)
            add_observation = rule == 2 or new
            if rule == 3 and not new:
                # Target replacement: the normal matrix stays fixed and the
                # cross term changes by (v_new-v_old) times the old key.
                residual = values[t] - old_values[t]
                step = 1.0
            else:
                residual = values[t] - read_bank(banks[branch], key)
                stats[0] += width * ports
                step = 1.0 / (1.0 + leverage) if rule in (2, 3) else gain / leverage
            advance_bank(banks[branch], direction, residual, 1.0, step)
            if add_observation:
                record_covariance(matrix, direction, leverage)
                stats[3] += width * width
        stats[1] += active * ports
        if new:
            load[branch] += 1
            if router == 4:
                for mode in range(ranks[branch]):
                    powers[branch, mode] += abs(np.vdot(bases[branch, mode], key)) ** 2
                stats[2] += ranks[branch] * width
    return result, routes, detected, novelty, stats, ranks, load


def run_memory(
    keys,
    values,
    actions,
    *,
    banks=1,
    config=ResidualConfig(),
    new=None,
    known_banks=None,
    hash_profiles=None,
    replaced_values=None,
):
    """Run a bounded bank of labeled write events and target-free reads.

    Event 1 presents a value, 2 reads. A write flag of -1 asks the router
    to infer insertion versus replacement. Explicit flags are controls.
    """
    keys = np.ascontiguousarray(keys, dtype=np.complex128)
    values = np.ascontiguousarray(values, dtype=np.complex128)
    actions = np.asarray(actions, dtype=np.int64)
    if (
        keys.ndim != 2
        or values.ndim != 2
        or actions.ndim != 1
        or len(actions) != len(keys)
        or len(actions) != len(values)
        or banks < 1
        or not keys.shape[1]
        or not values.shape[1]
        or np.any((actions < 0) | (actions > 2))
    ):
        raise ValueError("invalid memory sequence")
    announced = (
        np.full(len(actions), -1, dtype=np.int64)
        if new is None
        else np.asarray(new, dtype=np.int64)
    )
    known = (
        np.zeros(len(actions), dtype=np.int64)
        if known_banks is None
        else np.asarray(known_banks, dtype=np.int64)
    )
    profiles = (
        np.zeros((banks, keys.shape[1]), dtype=complex)
        if hash_profiles is None
        else np.ascontiguousarray(hash_profiles, dtype=complex)
    )
    old = (
        np.zeros_like(values)
        if replaced_values is None
        else np.ascontiguousarray(replaced_values, dtype=complex)
    )
    if (
        announced.shape != actions.shape
        or known.shape != actions.shape
        or old.shape != values.shape
        or profiles.shape != (banks, keys.shape[1])
        or np.any((announced < -1) | (announced > 1))
        or np.any((known < 0) | (known >= banks))
    ):
        raise ValueError("invalid write flags, bank addresses or control profiles")
    if config.route == "oracle" and banks > 1 and known_banks is None:
        raise ValueError("oracle control needs bank addresses")
    if config.route == "hash" and hash_profiles is None:
        raise ValueError("fixed content control needs hash profiles")
    if config.rule == "latest" and (
        replaced_values is None or np.any(announced[actions == 1] < 0)
    ):
        raise ValueError(
            "replacement control needs insertion flags and previous targets"
        )
    return _episode(
        keys,
        values,
        actions,
        announced,
        known,
        profiles,
        old,
        banks,
        ("oracle", "hash", "qr", "ridge", "weighted_qr").index(config.route),
        ("delta", "guarded", "rls", "latest", "sketch").index(config.rule),
        config.ridge,
        config.novelty_threshold,
        config.gain,
        min(keys.shape[1], config.rank_limit or keys.shape[1]),
        config.sparse,
    )


def allocated_complex(width, outputs, banks, config):
    size = banks * width * outputs
    if config.route == "hash":
        size += banks * width
    if config.route in ("qr", "weighted_qr"):
        size += banks * min(width, config.rank_limit or width) * width
    if config.route == "ridge" or config.rule in ("guarded", "rls", "latest"):
        size += banks * width * width
    return size


@njit
def hold_routes(waves, bases, mode):
    """Subspace familiarity on input waves, with optional novelty-triggered release.

    Mode 0 picks the current best. Mode 1 holds a bistable mode until the
    ordinary confident trigger. Mode 2 also integrates weak, coherent
    evidence for the same new branch. Silence and diffuse novelty clear
    the accumulator without forcing a switch.
    """
    banks = len(bases)
    amplitude = np.zeros(banks)
    route = np.full(len(waves), -1, dtype=np.int64)
    residuals = np.ones((len(waves), banks))
    potential = 0.0
    candidate = -1
    fine_releases = 0
    for tick, wave in enumerate(waves):
        power = squared_norm(wave)
        latched = amplitude.argmax()
        held = amplitude[latched] >= RESONATOR_THRESHOLD
        if power < 0.08:
            potential = 0.0
            candidate = -1
            if mode and held:
                route[tick] = latched
            continue
        for b in range(banks):
            u = project_out(bases[b], len(bases[b]), wave)
            residuals[tick, b] = min(1.0, squared_norm(u) / power)
        best = residuals[tick].argmin()
        strong = 1.0 - residuals[tick, best]
        top_other = 1.0
        for b in range(banks):
            if b != best:
                top_other = min(top_other, residuals[tick, b])
        if mode == 0:
            route[tick] = best
            continue
        confident = strong >= 0.64 and top_other - residuals[tick, best] >= 0.23
        release = False
        if mode == 2 and held and best != latched and not confident:
            advantage = residuals[tick, latched] - residuals[tick, best]
            if strong >= 0.42 and advantage >= 0.06:
                if candidate != best:
                    potential = 0.0
                    candidate = best
                potential = 0.8 * potential + advantage
                release = potential >= 0.27
            else:
                potential = 0.0
                candidate = -1
        else:
            potential = 0.0
            candidate = -1
        if confident or release:
            fine_releases += release
            for b in range(banks):
                amplitude[b] = resonator(
                    amplitude[b], 0.85 if b == best else -1.0, True
                )
            candidate = -1
            potential = 0.0
        chosen = amplitude.argmax()
        route[tick] = chosen if amplitude[chosen] >= RESONATOR_THRESHOLD else best
    return route, residuals, fine_releases
