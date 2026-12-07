"""Bounded admission of residual-induced products from a reciprocal triad chain."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from .active_wave import save
from .vector_wave import mixer


SEEDS = range(10100, 10116)
WIDTH = 4
LIMIT = 5
PENALTY = .013
FIT = 600
VALID = 1000
SAMPLES = 1500


def synthesize(seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(WIDTH)
    raw = rng.uniform(-.94, .94, (SAMPLES, WIDTH))
    values = np.zeros((SAMPLES, 3))
    coordinates = np.eye(7)
    for index, row in enumerate(raw):
        wave = np.r_[row, 0., 0., 0.]
        for triplet in ([order[0], order[1], 4], [4, order[2], 5], [5, order[3], 6]):
            wave, _, _ = mixer(wave, coordinates[:, triplet], strength=.68)
        values[index] = wave[-3:]
    return raw, values, order, rng


def table(raw, output):
    centered = output[:FIT].mean(0)
    baseline = np.maximum(.003, np.std(output[:FIT], axis=0))
    scaled = (output-centered) / baseline
    linear = np.column_stack((np.ones(len(raw)), raw))
    cached = {}

    def errors(parts):
        for part in parts:
            if part not in cached:
                cached[part] = np.prod(raw[:, part], axis=1)
        design = np.column_stack((linear, *(cached[part] for part in parts)))
        x = design[:FIT]
        model = np.linalg.solve(x.T @ x + 1e-4*np.eye(x.shape[1]), x.T @ scaled[:FIT])
        residual = (design @ model - scaled)**2
        return float(residual[FIT:VALID].mean()), float(residual[VALID:].mean())
    return errors


def discover(raw, output, expand):
    evaluate = table(raw, output)
    initial, test = evaluate([])
    chosen = []
    scores = []
    candidates = set(combinations(range(WIDTH), 2))
    score = initial
    for _ in range(LIMIT):
        if not candidates:
            break
        value, candidate = min((evaluate(chosen + [part])[0], part) for part in candidates)
        improvement = score-value
        if improvement <= PENALTY:
            break
        chosen.append(candidate)
        candidates.remove(candidate)
        score = value
        scores.append(improvement)
        if expand:
            for entry in range(WIDTH):
                if entry not in candidate:
                    new = tuple(sorted((*candidate, entry)))
                    if new not in chosen:
                        candidates.add(new)
    end, new_test = evaluate(chosen)
    return dict(chosen=chosen, depth=max(map(len, chosen), default=1),
                pretest_improvements=scores, baseline_test=test, test_error=new_test,
                validated_error=end)


def trial(seed):
    raw, observed, true_order, rng = synthesize(seed)
    noise = rng.normal(size=observed.shape)
    normal = discover(raw, observed + .006*noise, True)
    no_growth = discover(raw, observed + .006*noise, False)
    heavy = discover(raw, observed + .055*noise, True)
    noise_only = discover(raw, .03*noise, True)
    scrambled = discover(raw, observed[rng.permutation(len(observed))] + .006*noise, True)
    periodic_raw = raw.copy()
    periodic_raw[:, 1:] = 0
    periodic_raw[:, 0] = np.cos(np.arange(len(raw)) * .17)
    one = discover(periodic_raw, periodic_raw[:, :1] @ np.array([[.7, -.3, .4]]) + .006*noise, True)
    return dict(seed=seed, actual_order=true_order.tolist(), expanded=normal, pair_limit=no_growth,
                high_noise=heavy, noise_only=noise_only, shuffled=scrambled, one_mode=one)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/field_campaign/birth_confirmed"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(seeds=list(SEEDS), samples=SAMPLES, fit=FIT, validation_end=VALID,
                    max_admissions=LIMIT, penalty=PENALTY)
    import json
    path = root / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Existing results have a different protocol")
    save(path, protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(seed, pool.submit(trial, seed)) for seed in SEEDS if not (root/f"{seed}.json").exists()]
        for seed, future in jobs:
            save(root/f"{seed}.json", future.result())
    rows = [json.loads((root/f"{seed}.json").read_text()) for seed in SEEDS]
    result = {}
    for mode in ("expanded", "pair_limit", "high_noise", "noise_only", "shuffled", "one_mode"):
        group = [r[mode] for r in rows]
        result[mode] = dict(
            depth_counts={i: sum(x["depth"]==i for x in group) for i in range(1,5)},
            mean_test_error=float(np.mean([x["test_error"] for x in group])),
            mean_admitted=float(np.mean([len(x["chosen"]) for x in group])),
        )
    save(root/"metrics.json", {"summary": result, "runs":rows})


if __name__ == "__main__":
    main()
