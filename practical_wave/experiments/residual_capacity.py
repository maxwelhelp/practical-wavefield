"""Capacity limits, novelty allocation and associative overwrite benchmarks."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..core.residual_memory import COSTS, ResidualConfig, allocated_complex, run_memory

SEEDS = (11, 31, 59, 71, 101, 149)
OUTPUTS = 32


def complex_codes(rng, rows, width):
    z = rng.standard_normal((rows, width)) + 1j * rng.standard_normal((rows, width))
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def design_keys(rng, count, width, condition):
    actual_width = width // 2 if condition == "half_rank" else width
    keys = complex_codes(rng, count, actual_width)
    if condition == "correlated":
        common = complex_codes(rng, 1, actual_width)
        keys = np.sqrt(0.35) * keys + np.sqrt(0.65) * common
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    if actual_width != width:
        keys = np.pad(keys, ((0, 0), (0, width - actual_width)))
    return keys


def sequence(keys, rng):
    count = len(keys)
    book = complex_codes(rng, 2 * count, OUTPUTS)
    changed = rng.permutation(count)[: count // 4]
    before = np.arange(count)
    after = before.copy()
    after[changed] = count + np.arange(len(changed))
    ids = np.r_[np.arange(count), np.arange(count), changed, np.arange(count)]
    actions = np.repeat([1, 2, 1, 2], [count, count, len(changed), count])
    target_ids = np.r_[before, before, after[changed], after]
    values = np.zeros((len(ids), OUTPUTS), complex)
    values[actions == 1] = book[target_ids[actions == 1]]
    old = np.zeros_like(values)
    old[2 * count : 2 * count + len(changed)] = book[changed]
    flags = np.r_[
        np.ones(count, int),
        np.full(count, -1, int),
        np.zeros(len(changed), int),
        np.full(count, -1, int),
    ]
    kinds = np.r_[
        np.full(count, -1, int),
        np.zeros(count, int),
        np.full(len(changed), -1, int),
        np.where(np.isin(np.arange(count), changed), 1, 2),
    ]
    return dict(
        k=keys[ids],
        v=values,
        actions=actions,
        flags=flags,
        keys=keys,
        ids=ids,
        targets=target_ids,
        book=book,
        old=old,
        kinds=kinds,
    )


def scores(prediction, ep):
    queries = ep["actions"] == 2
    target = ep["targets"][queries]
    answer = prediction[queries]
    y = ep["book"][target]
    classification = (answer @ ep["book"].conj().T).real.argmax(axis=1) == target
    error = np.sum(abs(answer - y) ** 2, axis=1)
    energy = np.sum(abs(y) ** 2, axis=1)
    category = ep["kinds"][queries]
    return np.array(
        [
            np.bincount(category, weights=quantity, minlength=3)
            for quantity in (np.ones(len(target)), classification, error, energy)
        ]
    )


def present(tally):
    n, hits, error, energy = tally
    names = ("initial", "rewritten", "untouched")
    return dict(
        accuracy=dict(zip(names, (hits / n).tolist())),
        nmse=dict(zip(names, (error / energy).tolist())),
        counts=n.astype(int).tolist(),
    )


def run(ep, config, banks=1, known=None, blind=False, profiles=None):
    flags = ep["flags"] if not blind else None
    return run_memory(
        ep["k"],
        ep["v"],
        ep["actions"],
        banks=banks,
        config=config,
        new=flags,
        known_banks=known,
        hash_profiles=profiles,
        replaced_values=ep["old"],
    )


def batch_oracle(ep, banks=None):
    """Gold latest targets, global refit, used only as a linear capacity bound."""
    keys = ep["keys"]
    count = len(keys)
    if banks is None:
        banks = np.zeros(count, int)
    before = np.arange(count)
    after = ep["targets"][-count:]
    result = np.zeros_like(ep["v"])
    for b in np.unique(banks):
        local = np.flatnonzero(banks == b)
        for stage, target in ((count, before), (len(result) - count, after)):
            values = ep["book"][target[local]]
            weights = np.linalg.lstsq(keys[local], values, rcond=None)[0]
            result[stage + local] = keys[local] @ weights
    return result


def diagnosis(seeds):
    reports = {}
    configs = {
        name: ResidualConfig(route="oracle", rule=rule, ridge=0.0001)
        for name, rule in (
            ("delta", "delta"),
            ("rls_history", "rls"),
            ("rls_latest", "latest"),
        )
    }
    for width in (16, 32, 64):
        for condition in ("independent", "correlated", "half_rank"):
            for ratio in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
                count = int(width * ratio)
                amounts = {
                    name: np.zeros((4, 3)) for name in (*configs, "batch_oracle")
                }
                ranks = []
                correlations = []
                conditions = []
                for seed in seeds:
                    rng = np.random.default_rng(171 * seed + width + count)
                    keys = design_keys(rng, count, width, condition)
                    ep = sequence(keys, rng)
                    spectrum = np.linalg.svd(keys, compute_uv=False)
                    ranks.append(np.linalg.matrix_rank(keys))
                    nonzero = spectrum[spectrum > 1e-10]
                    conditions.append(nonzero[0] / nonzero[-1])
                    near = abs(keys @ keys.conj().T) ** 2
                    correlations.append((near.sum() - count) / (count * (count - 1)))
                    for name, config in configs.items():
                        amounts[name] += scores(run(ep, config)[0], ep)
                    amounts["batch_oracle"] += scores(batch_oracle(ep), ep)
                reports[f"{width}_{condition}_{ratio:g}"] = dict(
                    width=width,
                    pairs=count,
                    ratio=ratio,
                    condition=condition,
                    mean_rank=float(np.mean(ranks)),
                    mean_nonzero_condition=float(np.mean(conditions)),
                    mean_pair_squared_coherence=float(np.mean(correlations)),
                    methods={name: present(amount) for name, amount in amounts.items()},
                )
        print(f"diagnosis N={width} finished", flush=True)
    return reports


def balance(seeds):
    variants = {
        "oracle_delta": (ResidualConfig(route="oracle", rule="delta"), False),
        "oracle_guarded": (ResidualConfig(route="oracle", rule="guarded"), False),
        "oracle_rls_latest": (ResidualConfig(route="oracle", rule="latest"), False),
        "hash_delta": (ResidualConfig(route="hash", rule="delta"), False),
        "qr_blind_delta": (ResidualConfig(route="qr", rule="delta"), True),
        "qr_blind_guarded": (ResidualConfig(route="qr", rule="guarded"), True),
        "qr_blind_rank16": (
            ResidualConfig(route="qr", rule="delta", rank_limit=16),
            True,
        ),
        "ridge_blind_guarded": (
            ResidualConfig(route="ridge", rule="guarded", ridge=0.02),
            True,
        ),
        "ridge_announced_guarded": (
            ResidualConfig(route="ridge", rule="guarded", ridge=0.02),
            False,
        ),
        "qr_announced_guarded": (ResidualConfig(route="qr", rule="guarded"), False),
        "weighted_qr_blind": (ResidualConfig(route="weighted_qr", rule="sketch"), True),
        "weighted_qr_blind_rank16": (
            ResidualConfig(route="weighted_qr", rule="sketch", rank_limit=16),
            True,
        ),
        "weighted_qr_announced": (
            ResidualConfig(route="weighted_qr", rule="sketch"),
            False,
        ),
    }
    report = {}
    for count in (64, 128, 256):
        for condition in ("independent", "correlated"):
            rows = {}
            for seed in seeds:
                rng = np.random.default_rng(12011 + 19 * seed + count)
                keys = design_keys(rng, count, 32, condition)
                ep = sequence(keys, rng)
                writes = ep["actions"] == 1
                edits = writes & (ep["flags"] == 0)
                first = writes & (ep["flags"] == 1)
                queries = ep["actions"] == 2
                known = ep["ids"] % 4
                profiles = complex_codes(np.random.default_rng(79), 4, 32)
                for name, (config, blind) in variants.items():
                    started = perf_counter()
                    y, routed, detected, novelty, cost, ranks, loads = run(
                        ep, config, 4, known, blind, profiles
                    )
                    runtime = perf_counter() - started
                    original = routed[first]
                    actual = original[ep["ids"]]
                    row = rows.setdefault(
                        name,
                        dict(
                            metrics=np.zeros((4, 3)),
                            cost=np.zeros(len(COSTS), int),
                            prefix_routes=0,
                            edit_routes=0,
                            query_routes=0,
                            recognized=0,
                            inserted=0,
                            load=[],
                            ranks=[],
                            seconds=0.0,
                            empty_residual=0,
                            read_attempts=0,
                            edits=0,
                            firsts=0,
                            memory_complex=allocated_complex(32, OUTPUTS, 4, config),
                        ),
                    )
                    row["metrics"] += scores(y, ep)
                    row["cost"] += cost
                    row["prefix_routes"] += np.count_nonzero((routed == actual) & first)
                    row["edit_routes"] += np.count_nonzero((routed == actual) & edits)
                    row["query_routes"] += np.count_nonzero(
                        (routed == actual) & queries
                    )
                    row["recognized"] += np.count_nonzero(~detected[edits])
                    row["inserted"] += np.count_nonzero(detected[first])
                    row["firsts"] += int(first.sum())
                    row["edits"] += int(edits.sum())
                    row["read_attempts"] += int(queries.sum())
                    row["load"].append(np.bincount(original, minlength=4).tolist())
                    row["ranks"].append(ranks.tolist())
                    if config.route in ("qr", "ridge", "weighted_qr"):
                        row["empty_residual"] += np.count_nonzero(
                            novelty[first].max(axis=1) < 1e-8
                        )
                    row["seconds"] += runtime
            out = {}
            for name, row in rows.items():
                out[name] = present(row["metrics"]) | dict(
                    config=asdict(variants[name][0]),
                    blind=variants[name][1],
                    average_initial_load=np.mean(row["load"], axis=0).tolist(),
                    worst_bank_load=max(map(max, row["load"])),
                    average_q_rank=np.mean(row["ranks"], axis=0).tolist(),
                    insertion_recall=row["inserted"] / row["firsts"],
                    rewrite_recognition=row["recognized"] / row["edits"],
                    original_bank_rewrites=row["edit_routes"] / row["edits"],
                    original_bank_reads=row["query_routes"] / row["read_attempts"],
                    insertions_with_no_residual=int(row["empty_residual"]),
                    write_delay_events=0,
                    complex_state=row["memory_complex"],
                    weighted_basis_real_state=(
                        4 * (variants[name][0].rank_limit or 32)
                        if variants[name][0].route == "weighted_qr"
                        else 0
                    ),
                    external_old_value_complex=count * OUTPUTS
                    if name == "oracle_rls_latest"
                    else 0,
                    operation_counts=dict(zip(COSTS, row["cost"].tolist())),
                    seconds=float(row["seconds"]),
                )
            report[f"{count}_{condition}"] = out
        print(f"allocation {count} finished", flush=True)
    return report


def rewrite_tradeoff(seeds):
    """Compare fixed gain sweeps at overlapping measured rewrite accuracy."""
    methods = (
        ("oracle", "delta", False),
        ("oracle", "guarded", False),
        ("hash", "delta", False),
        ("qr", "guarded", True),
        ("ridge", "guarded", True),
        ("ridge", "guarded", False),
        ("weighted_qr", "sketch", True),
    )
    result = {}
    profiles = complex_codes(np.random.default_rng(79), 4, 32)
    for condition in ("independent", "correlated"):
        for count in (64, 128, 256):
            rows = {}
            for route, rule, blind in methods:
                name = f"{route}_{rule}_{'blind' if blind else 'marked'}"
                points = []
                for gain in (0.25, 0.50, 0.80, 1.0):
                    cfg = ResidualConfig(route=route, rule=rule, gain=gain)
                    tally = np.zeros((4, 3))
                    for seed in seeds:
                        rng = np.random.default_rng(12011 + 19 * seed + count)
                        ep = sequence(design_keys(rng, count, 32, condition), rng)
                        prediction = run(ep, cfg, 4, ep["ids"] % 4, blind, profiles)[0]
                        tally += scores(prediction, ep)
                    points.append(dict(gain=gain, **present(tally)))
                efficiency = {}
                for row in points:
                    x = row["accuracy"]["rewritten"]
                    efficiency[x] = max(
                        efficiency.get(x, 0.0), row["accuracy"]["untouched"]
                    )
                coordinates = np.array(sorted(efficiency.items()))
                comparable = {
                    str(target): float(
                        np.interp(target, coordinates[:, 0], coordinates[:, 1])
                    )
                    if coordinates[0, 0] <= target <= coordinates[-1, 0]
                    else None
                    for target in (0.5, 0.75, 0.90, 0.95, 0.995, 1.0)
                }
                rows[name] = dict(
                    points=points, untouched_at_matched_rewrite_accuracy=comparable
                )
            result[f"{count}_{condition}"] = rows
    return result


def exact_lookup_control(seeds):
    totals = {name: np.zeros((4, 3)) for name in ("identical_key", "small_query_noise")}
    for seed in seeds:
        rng = np.random.default_rng(771 + seed)
        ep = sequence(design_keys(rng, 128, 32, "independent"), rng)
        for noise, name in ((0.0, "identical_key"), (0.025, "small_query_noise")):
            table = {}
            answer = np.zeros_like(ep["v"])
            for i, (action, k) in enumerate(zip(ep["actions"], ep["k"])):
                if action == 1:
                    table[k.tobytes()] = ep["v"][i]
                elif action == 2:
                    query = k + noise * complex_codes(rng, 1, len(k))[0] if noise else k
                    stored = table.get(query.tobytes())
                    if stored is not None:
                        answer[i] = stored
            totals[name] += scores(answer, ep)
    return dict(
        complex_state_payload=128 * (32 + OUTPUTS),
        excludes_index_overhead=True,
        cases={name: present(row) for name, row in totals.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("practical_wave/results/memory/residual_capacity.json"),
    )
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    parser.add_argument("--only", choices=("diagnosis", "balance"), default=None)
    args = parser.parse_args()
    if args.seeds < 1 or args.seeds > len(SEEDS):
        parser.error("select between one and six seeds")
    seeds = SEEDS[: args.seeds]
    tiny = sequence(np.eye(4, dtype=complex), np.random.default_rng(1))
    run(tiny, ResidualConfig(route="oracle", rule="delta"))
    result = dict(seeds=seeds, value_width=OUTPUTS)
    if args.only != "balance":
        result["diagnosis"] = diagnosis(seeds)
    if args.only != "diagnosis":
        result["allocation"] = balance(seeds)
        result["rewrite_gain_sweep"] = rewrite_tradeoff(seeds)
        result["exact_key_digital_table"] = exact_lookup_control(seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
