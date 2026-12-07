"""Stress the same subspace residual in routing, and expand keys when rank is scarce."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..core.residual_memory import COSTS, ResidualConfig, allocated_complex, hold_routes
from .residual_capacity import (
    SEEDS,
    OUTPUTS,
    batch_oracle,
    complex_codes,
    design_keys,
    present,
    run,
    scores,
    sequence,
)


def held_sequence(seed, condition):
    rng = np.random.default_rng(seed)
    width = 32
    unitary = np.linalg.qr(complex_codes(rng, width, width))[0]
    bases = unitary[:, :16].T.copy().reshape(4, 4, width)
    background = unitary[:, 20]
    true = np.repeat([0, 1, 3, 2], 24)
    waves = np.zeros((len(true), width), complex)
    for i, branch in enumerate(true):
        i_sub = i % 24
        prior = true[max(0, i - i_sub - 1)]
        wanted = bases[branch, i_sub % 4]
        rival = bases[(branch + 1) % 4, i_sub % 4]
        if condition == "silence" and i_sub in (5, 6, 7, 14, 15):
            wave = np.zeros(width, complex)
        elif condition == "change" and i >= 24 and i_sub < 5:
            wave = (
                np.sqrt(0.55) * wanted
                + np.sqrt(0.38) * bases[prior, i_sub % 4]
                + 0.20j * background
            )
        elif condition == "unobservable_change" and i >= 24 and i_sub < 4:
            wave = np.zeros(width, complex)
        elif condition == "impulse" and i_sub in (7, 15):
            wave = np.sqrt(0.54) * rival + np.sqrt(0.41) * wanted + 0.20j * background
        elif condition == "strong_impulse" and i_sub == 9:
            wave = np.sqrt(0.84) * rival + np.sqrt(0.14) * wanted
        elif condition == "diffuse_noise" and i_sub in (7, 8, 15):
            wave = 1.3 * background + np.sqrt(0.25) * rival
        else:
            wave = np.sqrt(0.91) * wanted + 0.25j * background + 0.10 * rival
        waves[i] = wave * np.exp(1j * rng.uniform(-np.pi, np.pi))
    return waves, np.ascontiguousarray(bases), true


def hold_summary(seeds):
    conditions = (
        "silence",
        "change",
        "unobservable_change",
        "impulse",
        "strong_impulse",
        "diffuse_noise",
    )
    report = {}
    for condition in conditions:
        rows = {}
        for mode, name in enumerate(("stateless", "bistable", "novelty_release")):
            correct, count, wrong_switches, releases, found, missed, delay = (
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            )
            short_correct = 0
            for seed in seeds:
                waves, bases, truth = held_sequence(seed, condition)
                predicted, _, weak_releases = hold_routes(waves, bases, mode)
                correct += int((predicted == truth).sum())
                count += len(truth)
                releases += int(weak_releases)
                wrong_switches += int(
                    np.count_nonzero(
                        (predicted[1:] != predicted[:-1])
                        & (predicted[1:] >= 0)
                        & (predicted[1:] != truth[1:])
                        & (truth[1:] == truth[:-1])
                    )
                )
                for boundary in (24, 48, 72):
                    short_correct += int(
                        np.count_nonzero(
                            predicted[boundary : boundary + 5] == truth[boundary]
                        )
                    )
                    matches = np.flatnonzero(
                        predicted[boundary : boundary + 24] == truth[boundary]
                    )
                    if len(matches):
                        found += 1
                        delay += int(matches[0])
                    else:
                        missed += 1
            rows[name] = dict(
                accuracy=correct / count,
                first_five_after_switch=short_correct / (15 * len(seeds)),
                false_switches=wrong_switches,
                mean_detection_delay=delay / max(1, found),
                missed_switches=missed,
                weak_evidence_releases=releases,
                events=count,
            )
        report[condition] = rows
    return report


def contextual_control(seeds):
    """Wave-identical keys have different targets under two contexts."""
    rows = {}
    rank = 16
    for name, cfg, banks in (
        (
            "context_given",
            ResidualConfig(route="oracle", rule="latest", ridge=0.0001),
            2,
        ),
        ("context_absent", ResidualConfig(route="qr", rule="guarded", ridge=0.0001), 2),
    ):
        tallies = np.zeros((4, 3))
        for seed in seeds:
            rng = np.random.default_rng(seed)
            k = complex_codes(rng, rank, 32)
            ep = sequence(np.tile(k, (2, 1)), rng)
            known = ep["ids"] // rank
            prediction, *_ = run(ep, cfg, banks, known, blind=name == "context_absent")
            tallies += scores(prediction, ep)
        rows[name] = present(tallies)
    return rows


def normalized_rows(waves):
    return waves / np.linalg.norm(waves, axis=1, keepdims=True).clip(1e-12)


def expanded_codes(keys, projection, threshold=None):
    z = keys @ projection.conj().T
    if threshold is not None:
        z = np.where(abs(z) >= threshold, z, 0.0)
    return normalized_rows(z)


def expansion_summary(seeds):
    width, expanded = 32, 128
    rng = np.random.default_rng(191)
    mixers = complex_codes(rng, expanded, width)
    isometry = np.linalg.qr(mixers)[0].conj()
    held_calibration = complex_codes(np.random.default_rng(7711), 2048, width)
    threshold = float(
        np.quantile(abs(held_calibration @ mixers.conj().T), 1 - 8 / expanded)
    )
    local = {}
    for fan in (4, 8):
        addresses = np.array(
            [rng.choice(width, fan, replace=False) for _ in range(expanded)]
        )
        weights = np.exp(1j * rng.uniform(-np.pi, np.pi, (expanded, fan))) / np.sqrt(
            fan
        )
        calibration = (held_calibration[:, addresses] * weights.conj()).sum(axis=2)
        local[f"threshold_local{fan}"] = (
            addresses,
            weights,
            float(np.quantile(abs(calibration), 1 - 8 / expanded)),
        )
    variants = {
        "one_bank_native": (1, width, False, False),
        "four_banks_native_oracle": (4, width, False, False),
        "linear_wide": (1, expanded, False, True),
        "threshold_wide": (1, expanded, True, True),
        "threshold_local4": (1, expanded, True, True),
        "threshold_local8": (1, expanded, True, True),
    }
    result = {}
    for count in (64, 128, 256):
        for condition in ("independent", "correlated"):
            rows = {}
            for name, (banks, dim, sparse, project) in variants.items():
                tally = np.zeros((4, 3))
                operations = np.zeros(len(COSTS), int)
                support = 0
                event_count = 0
                ranks = []
                coherence = []
                oracle = np.zeros((4, 3))
                readout_oracle = np.zeros((4, 3))
                config = ResidualConfig(route="oracle", rule="delta", sparse=sparse)
                fan = local[name][0].shape[1] if name in local else width
                for seed in seeds:
                    rng = np.random.default_rng(13001 + seed)
                    keys = design_keys(rng, count, width, condition)
                    if name in local:
                        addresses, weights, limit = local[name]
                        signal = (keys[:, addresses] * weights.conj()).sum(axis=2)
                        keys = normalized_rows(
                            np.where(abs(signal) >= limit, signal, 0.0)
                        )
                    elif project:
                        keys = (
                            expanded_codes(keys, mixers, threshold)
                            if sparse
                            else expanded_codes(keys, isometry)
                        )
                    ep = sequence(keys, rng)
                    known = ep["ids"] % banks
                    out, *rest = run(ep, config, banks, known)
                    operations += rest[3]
                    tally += scores(out, ep)
                    oracle += scores(batch_oracle(ep, np.arange(count) % banks), ep)
                    rls = ResidualConfig(route="oracle", rule="latest", ridge=0.001)
                    readout_oracle += scores(run(ep, rls, banks, known)[0], ep)
                    ranks.append(np.linalg.matrix_rank(keys))
                    gram = abs(keys @ keys.conj().T) ** 2
                    coherence.append(
                        (gram.sum() - np.trace(gram)) / (count * (count - 1))
                    )
                    support += np.count_nonzero(ep["k"])
                    event_count += len(ep["k"])
                rows[name] = present(tally) | dict(
                    mean_active_modes=support / event_count,
                    mean_total_key_rank=float(np.mean(ranks)),
                    mean_squared_coherence=float(np.mean(coherence)),
                    dimensions=dim,
                    banks=banks,
                    learned_bank_complex=allocated_complex(dim, OUTPUTS, banks, config),
                    fixed_projection_complex=dim * fan if project else 0,
                    fixed_projection_indices=dim * fan if name in local else 0,
                    projection_complex_mac=event_count * dim * fan if project else 0,
                    predicate_checks=event_count * dim if sparse else 0,
                    operation_counts=dict(zip(COSTS, operations.tolist())),
                    events=event_count,
                    ideal_latest_linear_fit=present(oracle),
                    rls_latest=present(readout_oracle),
                )
            result[f"{count}_{condition}"] = rows
        print(f"expansion {count} finished", flush=True)
    return dict(
        threshold=threshold,
        local_thresholds={n: contents[2] for n, contents in local.items()},
        modes=expanded,
        native_width=width,
        rows=result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("practical_wave/results/memory/residual_dynamics.json"),
    )
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    args = parser.parse_args()
    if not 1 <= args.seeds <= len(SEEDS):
        parser.error("select between one and six seeds")
    seeds = SEEDS[: args.seeds]
    report = dict(
        seeds=seeds,
        hold=hold_summary(seeds),
        contextual_identifiability=contextual_control(seeds),
        expansion=expansion_summary(seeds),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
