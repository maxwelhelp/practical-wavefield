"""Causal benchmarks with paired episodes, oracle and equal-state controls."""

import argparse
from hashlib import blake2b
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .content import ContentConfig, ContentState, run_content
from .data import episode, profiles
from .echo_probe import plan, port_powers
from .pump import PumpConfig, settle

SEEDS = (11, 31, 59, 71, 101)
LEVELS = (0.5, 1.0, 2.0)


def measure(waves, profile, front, echo, weights):
    energy = (abs(waves) ** 2).sum(axis=1, keepdims=True)
    if front == "matched":
        z = waves @ profile.conj().T
        return abs(z) ** 2 / np.maximum(1e-15, energy * (abs(profile) ** 2).sum(axis=1))
    p = port_powers(echo, weights, waves)
    return np.minimum(1.0, energy / 0.96) * p / (p.sum(axis=1, keepdims=True) + 0.0025)


def eligibility(scores, method, tuning):
    peak = scores.max(axis=1, keepdims=True)
    if method == "margin":
        floor, gap = tuning
        return (peak >= floor) & (peak - scores <= gap)
    injection, fraction, absolute = tuning
    response, _ = settle(scores, PumpConfig(injection, 0.4, 96))
    return (response >= absolute) & (
        response >= fraction * response.max(axis=1, keepdims=True)
    )


def pick(scores, truth, actions, method):
    # Exactly twelve frozen candidates for each selector, same data/objective.
    grid = (
        [(f, m) for f in (0.28, 0.42, 0.55) for m in (0.06, 0.12, 0.18, 0.24)]
        if method == "margin"
        else [
            (p, r, a)
            for p in (0.26, 0.34, 0.48)
            for r, a in ((0.24, 0.008), (0.40, 0.008), (0.58, 0.006), (0.40, 0.018))
        ]
    )
    best = None
    for option in grid:
        allowed = eligibility(scores, method, option)
        correct = allowed[np.arange(len(scores)), truth]
        count = allowed.sum(axis=1)
        single = count == 1
        writes = actions == 1
        cost = (
            -correct.mean()
            + 1.5 * np.mean(writes & single & ~correct)
            + 0.12 * np.maximum(count - 1, 0).mean()
            + 0.16 * np.mean(writes & ~single)
        )
        row = (float(cost), option)
        if best is None or row < best:
            best = row
    return best[1]


def score_change(scores, waves, condition, seed, normalized):
    rng = np.random.default_rng(seed)
    if condition == "half":
        scores = scores * 0.5
    if condition == "double":
        scores = scores * 2.0
    if condition == "score_noise":
        scores = np.maximum(0.0, scores + rng.normal(0.0, 0.075, scores.shape))
    if normalized:
        peak = scores.max(axis=1, keepdims=True)
        power = np.minimum(1.0, (abs(waves) ** 2).sum(axis=1, keepdims=True))
        scores = power * scores / np.maximum(1e-15, peak)
    return np.clip(scores, 0.0, 1.0)


def digital_store(
    keys, values, actions, routes, confident, banks, state_budget, method
):
    width = keys.shape[1]
    capacity = max(1, state_budget // (banks * (32 * width + 8)))
    key_store = np.zeros((banks, capacity, width), complex)
    val_store = np.zeros_like(key_store)
    last = np.full((banks, capacity), -1, np.int64)
    answer = np.zeros_like(values)
    written = np.full(len(keys), -1, int)
    cost = 0
    for t, action in enumerate(actions):
        if routes[t, 0] < 0:
            continue
        bank = routes[t, 0]
        key = keys[t]
        bucket = (
            int.from_bytes(blake2b(key.tobytes(), digest_size=8).digest(), "little")
            % capacity
        )
        if action == 1 and confident[t]:
            index = bucket
            if method == "cache":
                # Prefer an exact replacement, then reuse the oldest slot.
                existing = np.flatnonzero(
                    np.all(key_store[bank] == key, axis=-1) & (last[bank] >= 0)
                )
                index = existing[0] if len(existing) else last[bank].argmin()
                cost += width * capacity
            key_store[bank, index] = key
            val_store[bank, index] = values[t]
            last[bank, index] = t
            written[t] = bank
        elif action == 2:
            branches = routes[t][routes[t] >= 0]
            for target in branches:
                if method == "hash":
                    if last[target, bucket] >= 0 and np.array_equal(
                        key_store[target, bucket], key
                    ):
                        answer[t] += val_store[target, bucket] / len(branches)
                    cost += width
                else:
                    valid = last[target] >= 0
                    if np.any(valid):
                        score = (key_store[target, valid].conj() @ key).real
                        a = np.exp(18.0 * (score - score.max()))
                        answer[t] += (
                            (a @ val_store[target, valid]) / a.sum() / len(branches)
                        )
                        cost += 2 * width * int(valid.sum())
    return answer, written, cost, key_store.nbytes + val_store.nbytes + last.nbytes


def memory(
    ep,
    profile,
    scores,
    allowed,
    conditioned=True,
    shards=1,
    route_only=False,
    retention=0.9999,
):
    waves, keys, values, actions, *_ = ep
    config = ContentConfig(
        protect=True,
        retention=retention,
        confidence_score=0.0,
        conditioned_write=conditioned,
        bank_shards=shards,
    )
    state = ContentState(
        len(profile), keys.shape[1], values.shape[1], config, route_only=route_only
    )
    out = run_content(
        waves,
        profile,
        keys,
        values,
        actions,
        config=config,
        state=state,
        measured_ports=scores,
        eligibility=allowed,
    )
    cost = out[-1][0] + out[-1][1] + int(state.covariance_mac[0])
    return out, state.bytes, int(cost)


def evaluate(
    ep,
    profile,
    scores,
    allowed,
    variant,
    probe_mac=0,
    gate_steps=0,
    *,
    retention=0.9999,
):
    _, keys, values, actions, labels, kinds, truth, book = ep
    start = perf_counter()
    out, bytes_, operation = memory(
        ep,
        profile,
        scores,
        allowed,
        variant != "double_delta",
        shards=2 if variant == "double_delta" else 1,
        route_only=variant in ("cache", "hash"),
        retention=retention,
    )
    answer, written, routes, _, confidence, _ = out
    if variant in ("cache", "hash"):
        answer, written, operation, payload = digital_store(
            keys,
            values,
            actions,
            routes,
            confidence,
            len(profile),
            32 * len(profile) * keys.shape[1] * values.shape[1],
            variant,
        )
        bytes_ += payload
    elapsed = perf_counter() - start
    tested = actions == 2
    logits = (answer[tested] @ book.conj().T).real
    predicted = logits.argmax(axis=1)
    qkind = kinds[tested]
    true = labels[tested]
    matches = predicted == true
    chosen = written >= 0
    raw = scores[tested].argmax(axis=1)
    return dict(
        initial=float(matches[qkind == 0].mean()),
        updated=float(matches[qkind == 2].mean()),
        untouched=float(matches[qkind == 3].mean()),
        probe_top1=float((raw == truth[tested]).mean()),
        post_selector_top1=float((routes[tested, 0] == truth[tested]).mean()),
        selected_contains_true=float(
            np.any(routes[tested] == truth[tested, None], axis=1).mean()
        ),
        wrong_rate=float(
            np.count_nonzero(written[chosen] != truth[chosen]) / max(1, chosen.sum())
        ),
        wrong_writes=int(np.count_nonzero(written[chosen] != truth[chosen])),
        commits=int(chosen.sum()),
        attempts=int(np.count_nonzero(actions == 1)),
        bank_reads=float(np.count_nonzero(routes[tested] >= 0) / tested.sum()),
        state_bytes=int(bytes_),
        mode_steps=int(gate_steps),
        probe_mac=int(probe_mac),
        memory_mac=int(operation),
        seconds=elapsed,
    )


def paired(rows, first, second, metric):
    by_seed = {}
    for row in rows:
        key = row["seed"]
        values = row["methods"]
        by_seed.setdefault(key, []).append(
            values[first][metric] - values[second][metric]
        )
    data = list(by_seed.values())
    rng = np.random.default_rng(83)
    seeded = np.asarray([rng.choice(v, (2000, len(v))).mean(axis=1) for v in data])
    chosen = rng.integers(len(data), size=(2000, len(data)))
    samples = seeded[chosen, np.arange(2000)[:, None]].mean(axis=1)
    return dict(
        mean=float(np.mean([np.mean(v) for v in data])),
        interval_95=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


def case_settings(n, seed, echo, params):
    p = profiles(n)
    ep = episode(40001 + seed, n, size=12)
    out = {}
    names = ("matched", "mse", "route") if n == 4 else ("matched",)
    for front in names:
        w = params.get(f"{seed}_{'route_echo' if front == 'route' else 'mse_echo'}")
        raw = measure(ep[0], p, front, echo, w)
        for normalized in (False, True):
            reading = score_change(raw, ep[0], "nominal", 0, normalized)
            for gate in ("margin", "pump"):
                out[(front, normalized, gate)] = pick(reading, ep[-2], ep[3], gate)
    return out


def run(n, sizes, seeds, echo, params):
    p = profiles(n)
    settings = {seed: case_settings(n, seed, echo, params) for seed in seeds}
    cases = (
        ("nominal", "half", "double", "score_noise", "phase", "quiet")
        if n == 4
        else ("nominal", "phase")
    )
    saved = {}
    for condition in cases:
        measurements = []
        for seed in seeds:
            for trial in range(sizes):
                ep = episode(seed + 510361 + 73 * trial, n, condition=condition)
                waves, _, _, actions, _, _, truth, _ = ep
                models = ("matched", "mse", "route") if n == 4 else ("matched",)
                rows = {}
                for front in models:
                    key = f"{seed}_{'route_echo' if front == 'route' else 'mse_echo'}"
                    raw = measure(waves, p, front, echo, params.get(key))
                    comparisons = (
                        (False, True)
                        if n == 4 and front in ("matched", "route")
                        else (False,)
                    )
                    for normalize in comparisons:
                        score = score_change(
                            raw, waves, condition, seed + trial * 139, normalize
                        )
                        for method in ("margin", "pump"):
                            tuned = settings[seed][(front, normalize, method)]
                            allowed = eligibility(score, method, tuned)
                            label = f"{front}_{method}" + (
                                "_normalized" if normalize else ""
                            )
                            rows[label] = evaluate(
                                ep,
                                p,
                                score,
                                allowed,
                                label,
                                probe_mac=p.size * len(waves)
                                if front == "matched"
                                else 0,
                                gate_steps=96 * score.size if method == "pump" else 0,
                            )
                            if (
                                front == "matched"
                                and not normalize
                                and method == "margin"
                            ):
                                for alternative in ("double_delta", "cache", "hash"):
                                    rows[alternative] = evaluate(
                                        ep,
                                        p,
                                        score,
                                        allowed,
                                        alternative,
                                        probe_mac=p.size * len(waves),
                                    )
                known = np.eye(n)[truth]
                rows["oracle"] = evaluate(ep, p, known, known.astype(bool), "oracle")
                measurements.append(dict(seed=seed, trial=trial, methods=rows))
        summary = {
            name: {
                metric: float(
                    np.mean([x["methods"][name][metric] for x in measurements])
                )
                for metric in row
            }
            for name, row in measurements[0]["methods"].items()
        }
        pairs = [("matched_pump", "matched_margin")]
        if n == 4:
            pairs += [
                ("route_pump", "route_margin"),
                ("mse_pump", "mse_margin"),
                ("route_pump_normalized", "route_margin_normalized"),
                ("route_margin", "mse_margin"),
            ]
        saved[condition] = dict(
            summary=summary,
            episodes=measurements,
            paired={
                f"{a}_minus_{b}": {
                    k: paired(measurements, a, b, k)
                    for k in ("untouched", "updated", "wrong_rate")
                }
                for a, b in pairs
            },
        )
        print(n, condition, flush=True)
    encoded = {
        str(s): {
            f"{f}:{normalized}:{m}": v for (f, normalized, m), v in setting.items()
        }
        for s, setting in settings.items()
    }
    return dict(results=saved, validation=encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episode count must be positive")
    with np.load(args.results / "probes.npz", allow_pickle=False) as data:
        params = {key: data[key] for key in data.files}
    result = {
        str(n): run(
            n,
            args.episodes if n == 4 else max(2, args.episodes // 3),
            SEEDS,
            plan(),
            params,
        )
        for n in (4, 16, 64)
    }
    (args.results / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(args.results / "audit.json")


if __name__ == "__main__":
    main()
