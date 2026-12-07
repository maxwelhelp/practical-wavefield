"""Temporal coherent probes and gated updates for the shared associative banks."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from .dynamics import RESONATOR_THRESHOLD, resonator
from .association import advance_bank, read_at, read_bank, write_at
from .residual_memory import inverse_direction, record_covariance

COSTS = (
    "bank_read_mac",
    "synapse_updates",
    "decay_scales",
    "probe_mac",
    "profile_energy_terms",
    "resonator_steps",
    "inhibition_stencil_steps",
    "deferred",
    "confirmed",
    "dropped",
    "confirmation_sample_wait",
    "ambiguous_reads",
    "second_bank_reads",
    "probe_samples",
    "confirmation_comparisons",
    "profile_norm_terms",
    "normalized_scores",
    "rank_scan_entries",
)


@dataclass(frozen=True)
class ContentConfig:
    probe: str = "full"
    reader: str = "resonant"
    competition: str = "none"
    inhibition_gain: float = 0.24
    protect: bool = False
    retention: float = 0.9995
    gain: float = 0.8
    defer_samples: int = 192
    confidence_score: float = 0.48
    confidence_margin: float = 0.16
    hold_score: float = 0.24
    conditioned_write: bool = False
    ridge: float = 0.02
    bank_shards: int = 1

    def __post_init__(self):
        if self.probe not in ("energy", "short", "full", "progressive"):
            raise ValueError("unknown probe")
        if self.reader not in (
            "stateless",
            "resonant",
            "matched_full",
            "dense",
            "blend",
        ):
            raise ValueError("unknown reader")
        if self.competition not in ("none", "local", "diffusion"):
            raise ValueError("unknown competition")
        if (
            not 0 < self.retention <= 1
            or not 0 <= self.gain <= 1
            or not 0 <= self.inhibition_gain <= 1
            or self.defer_samples <= 0
        ):
            raise ValueError("invalid memory coefficients or deferral deadline")
        if not all(
            0 <= threshold <= 1
            for threshold in (
                self.confidence_score,
                self.confidence_margin,
                self.hold_score,
            )
        ):
            raise ValueError("invalid probe thresholds")
        if self.ridge <= 0 or self.bank_shards not in (1, 2):
            raise ValueError("ridge must be positive")


class ContentState:
    """Bounded state shared across chronological blocks of one stream."""

    def __init__(self, count, width, ports, config, *, route_only=False):
        self.dimensions = count, width, ports
        self.config = config
        self.route_only = route_only
        physical = 0 if route_only else count * config.bank_shards
        self.banks = np.zeros((physical, ports, width), complex)
        self.last_visit = np.zeros(physical, dtype=np.int64)
        self.amplitude = np.zeros(count)
        self.pending = np.zeros(2, dtype=np.int64)
        self.pending_key = np.zeros(width, complex)
        self.pending_value = np.zeros(ports, complex)
        self.covariance = (
            np.repeat(
                (np.eye(width, dtype=complex) / config.ridge)[None], physical, axis=0
            )
            if config.conditioned_write
            else np.zeros((0, 0, 0), complex)
        )
        self.covariance_mac = np.zeros(1, dtype=np.int64)
        self.position = 0

    @property
    def bytes(self):
        return sum(
            x.nbytes
            for x in (
                self.banks,
                self.last_visit,
                self.amplitude,
                self.pending,
                self.pending_key,
                self.pending_value,
                self.covariance,
                self.covariance_mac,
            )
        )


@njit(inline="always")
def two_largest(scores):
    first, second = 0, 1
    if scores[second] > scores[first]:
        first, second = second, first
    for i in range(2, len(scores)):
        if scores[i] > scores[first]:
            second = first
            first = i
        elif scores[i] > scores[second]:
            second = i
    return first, second


@njit(inline="always")
def decisive(scores, first, second, threshold, margin):
    return scores[first] >= threshold and scores[first] - scores[second] >= margin


@njit
def _run_content(
    waves,
    profiles,
    keys,
    values,
    actions,
    starts,
    probe,
    reader,
    competition,
    inhibition_gain,
    protect,
    retention,
    gain,
    defer_samples,
    measured,
    threshold,
    margin,
    hold_score,
    eligibility,
    finalize,
    banks,
    last_visit,
    amplitude,
    pending_state,
    pending_key,
    pending_value,
    covariance,
    covariance_mac,
    ridge,
    shards,
    route_only,
):
    count, length = profiles.shape
    readout = np.zeros_like(values)
    written = np.full(len(actions), -1, dtype=np.int64)
    chosen = np.full((len(actions), 2), -1, dtype=np.int64)
    used = np.zeros(len(actions), dtype=np.int64)
    confidence = np.zeros(len(actions), dtype=np.bool_)
    scores = np.zeros(count)
    correlations = np.zeros(count, dtype=np.complex128)
    norms = np.zeros(count)
    inhibition = np.zeros(count)
    scratch = np.zeros(count)
    stats = np.zeros(18, dtype=np.int64)
    pending = pending_state[0] != 0
    pending_tick = pending_state[1]
    for i, action in enumerate(actions):
        if action == 0:
            continue
        observed = length
        energy = 0.0
        correlations.fill(0.0)
        norms.fill(0.0)
        if len(measured):
            scores[:] = measured[i]
        for tap in range(0 if len(measured) else length):
            sample = waves[i, tap]
            energy += sample.real**2 + sample.imag**2
            stats[4] += 1
            if probe != 0:
                for branch in range(count):
                    coefficient = profiles[branch, tap]
                    correlations[branch] += sample * coefficient.conjugate()
                    norms[branch] += coefficient.real**2 + coefficient.imag**2
                stats[3] += count
                stats[15] += count
            # Check the shorter readout before observing any later samples.
            checkpoint = tap + 1 == length or (
                probe in (0, 1) and tap + 1 == length // 2
            )
            checkpoint |= probe == 3 and tap + 1 == 3 * length // 4
            if checkpoint:
                if probe == 0:
                    # All modes receive the same energy, as in an envelope-only control.
                    scores.fill(min(1.0, energy / (tap + 1)))
                else:
                    for branch in range(count):
                        scores[branch] = abs(correlations[branch]) ** 2 / max(
                            1e-15, energy * norms[branch]
                        )
                    stats[16] += count
                first, second = two_largest(scores)
                stats[17] += count
                if (
                    probe != 3
                    or tap + 1 == length
                    or decisive(scores, first, second, threshold, margin)
                ):
                    observed = tap + 1
                    break
        stats[13] += observed
        used[i] = observed
        tick = starts[i] + observed
        if pending and tick - pending_tick > defer_samples:
            stats[9] += 1
            pending = False
        if competition:
            # Gate a real inhibitory envelope. The local variant has one
            # nearest-neighbour pass, the diffusive variant two more passes.
            for branch in range(count):
                inhibition[branch] = 0.5 * (
                    scores[(branch - 1) % count] + scores[(branch + 1) % count]
                )
            stats[6] += count
            if competition == 2:
                for _ in range(2):
                    for branch in range(count):
                        scratch[branch] = 0.5 * inhibition[branch] + 0.25 * (
                            inhibition[(branch - 1) % count]
                            + inhibition[(branch + 1) % count]
                        )
                    inhibition[:] = scratch
                    stats[6] += count
            for branch in range(count):
                scores[branch] = max(
                    0.0, scores[branch] - inhibition_gain * inhibition[branch]
                )
        first, second = two_largest(scores)
        stats[17] += count
        certain = decisive(scores, first, second, threshold, margin)
        possible = count
        if len(eligibility):
            possible = 0
            for branch in range(count):
                possible += eligibility[i, branch]
                if not eligibility[i, branch]:
                    scores[branch] = 0.0
            first, second = two_largest(scores)
            stats[17] += count
            certain = possible == 1 and scores[first] >= threshold
        confidence[i] = certain
        if reader in (1, 2, 3):
            for branch in range(count):
                drive = 0.0
                if certain:
                    drive = 0.85 if branch == first else -1.0
                # Free evolution cannot cross the basin boundary, so idle
                # samples need not be simulated one by one for this gate.
                amplitude[branch] = resonator(amplitude[branch], drive, True)
            stats[5] += count
        latched = -1
        if reader in (1, 2, 3):
            latched = amplitude.argmax()
            stats[17] += count
        held = latched >= 0 and amplitude[latched] >= RESONATOR_THRESHOLD
        primary, other = first, -1
        if not certain and reader != 0:
            if scores[first] < hold_score and held:
                primary = latched
            else:
                other = second
                if (
                    held
                    and latched != first
                    and scores[latched] >= 0.8 * scores[second]
                ):
                    other = latched
        if len(eligibility):
            if possible == 0:
                primary = latched if held else -1
                other = -1
            elif possible == 1:
                primary, other = first, -1
            else:
                primary, other = first, second
        chosen[i, 0] = primary
        chosen[i, 1] = other
        if route_only:
            continue
        shard = int(keys[i, 0].real > 0) if shards == 2 else 0

        if action == 1:
            if (protect and not certain) or primary < 0:
                stats[7] += 1
                if pending:
                    stats[9] += 1
                pending_key[:] = keys[i]
                pending_value[:] = values[i]
                pending, pending_tick = True, tick
                continue
            if pending:
                # The repeated key AND value must arrive again on a confident
                # write. An unrelated confident query never authorizes a commit.
                stats[14] += keys.shape[1] + values.shape[1]
                if np.all(keys[i] == pending_key) and np.all(
                    values[i] == pending_value
                ):
                    stats[8] += 1
                    stats[10] += tick - pending_tick
                    pending = False
            written[i] = primary
            address = primary * shards + shard
            if len(covariance):
                bank = banks[address]
                key = keys[i]
                power = np.vdot(key, key).real
                if power < 1e-14:
                    written[i] = -1
                    continue
                elapsed = tick - last_visit[address]
                if elapsed and retention != 1.0:
                    bank *= retention**elapsed
                    stats[2] += bank.size
                last_visit[address] = tick
                matrix = covariance[address]
                direction = inverse_direction(matrix, key)
                leverage = max(1e-15, np.vdot(key, direction).real)
                residual = values[i] - read_bank(bank, key)
                advance_bank(bank, direction, residual, 1.0, gain / leverage)
                stats[0] += bank.size
                stats[1] += bank.size
                width = len(key)
                covariance_mac[0] += width * (width + 1)
                if ridge * leverage / power > 0.10:
                    record_covariance(matrix, direction, leverage)
                    covariance_mac[0] += width * width
            else:
                write_at(
                    banks,
                    last_visit,
                    address,
                    tick,
                    keys[i],
                    values[i],
                    2,
                    retention,
                    gain,
                    stats,
                )
        elif action == 2:
            stats[11] += not certain
            stats[12] += other >= 0
            blend = 0.5 if other >= 0 else 1.0
            for branch in range(count):
                weight = 1.0 if reader == 3 else 0.0
                if reader != 3 and (branch == primary or branch == other):
                    weight = blend
                if weight > 0.0 or reader == 2:
                    answer = read_at(
                        banks,
                        last_visit,
                        branch * shards + shard,
                        tick,
                        keys[i],
                        retention,
                        stats,
                    )
                    if weight > 0.0:
                        readout[i] += weight * answer
    if finalize and pending:
        stats[9] += 1
        pending = False
    pending_state[0] = pending
    pending_state[1] = pending_tick
    return readout, written, chosen, used, confidence, stats


def run_content(
    waves,
    profiles,
    keys,
    values,
    actions,
    *,
    starts=None,
    config=ContentConfig(),
    measured_ports=None,
    eligibility=None,
    state=None,
    finalize=True,
):
    """Observe causal context windows on the input stream, then read or write."""
    waves, profiles, keys, values = (
        np.ascontiguousarray(x, dtype=np.complex128)
        for x in (waves, profiles, keys, values)
    )
    actions = np.asarray(actions, dtype=np.int64)
    if (
        waves.ndim != 2
        or profiles.ndim != 2
        or keys.ndim != 2
        or values.ndim != 2
        or actions.ndim != 1
    ):
        raise ValueError(
            "expected rows of waves, profiles, keys, values and discrete actions"
        )
    length = waves.shape[1]
    position = 0 if state is None else state.position
    starts = (
        position + np.arange(len(actions)) * length
        if starts is None
        else np.asarray(starts, dtype=np.int64)
    )
    if (
        length < 4
        or profiles.shape[1] != length
        or profiles.shape[0] < 2
        or not len(waves) == len(keys) == len(values) == len(actions)
        or starts.shape != actions.shape
        or np.any((actions < 0) | (actions > 2))
        or np.any(starts < position)
        or np.any(np.diff(starts) < length)
    ):
        raise ValueError("incompatible profile, action or stream timing")
    measured = (
        np.empty((0, 0))
        if measured_ports is None
        else np.ascontiguousarray(measured_ports, dtype=float)
    )
    if measured_ports is not None and (
        measured.shape != (len(actions), len(profiles))
        or not np.isfinite(measured).all()
        or np.any((measured < 0) | (measured > 1 + 1e-12))
    ):
        raise ValueError("ports must contain one normalized power per event and branch")
    if measured_ports is not None and config.probe != "full":
        raise ValueError("measured ports use a complete observed window")
    allowed = (
        np.empty((0, 0), dtype=np.bool_)
        if eligibility is None
        else np.ascontiguousarray(eligibility, dtype=bool)
    )
    if eligibility is not None and allowed.shape != (len(actions), len(profiles)):
        raise ValueError("eligibility must contain one flag per event and branch")
    dims = len(profiles), keys.shape[1], values.shape[1]
    if state is None:
        state = ContentState(*dims, config)
    elif state.dimensions != dims or state.config != config:
        raise ValueError("state dimensions or configuration do not match stream")
    result = _run_content(
        waves,
        profiles,
        keys,
        values,
        actions,
        starts,
        ("energy", "short", "full", "progressive").index(config.probe),
        ("stateless", "resonant", "matched_full", "dense", "blend").index(
            config.reader
        ),
        ("none", "local", "diffusion").index(config.competition),
        config.inhibition_gain,
        config.protect,
        config.retention,
        config.gain,
        config.defer_samples,
        measured,
        config.confidence_score,
        config.confidence_margin,
        config.hold_score,
        allowed,
        finalize,
        state.banks,
        state.last_visit,
        state.amplitude,
        state.pending,
        state.pending_key,
        state.pending_value,
        state.covariance,
        state.covariance_mac,
        config.ridge,
        config.bank_shards,
        state.route_only,
    )
    if len(starts):
        state.position = int(starts[-1]) + length
    return result
