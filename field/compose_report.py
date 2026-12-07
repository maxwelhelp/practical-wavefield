"""Validate compositional discoveries and compare equal-budget plan searches."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .compose import LOOKAHEAD, MAX_LENGTH, padded, variants
from .dynamics import ACTIONS, OBS, plan, step
from .evaluate import bank, branches, measurements
from .report import interval
from .run import load


def end(composer, states, operation):
    return plan(states, operation, composer.weights, composer.config)[..., OBS]


def interaction(composer, states, pair):
    ab, a0, b0, idle = [end(composer, states, operation) for operation in variants(*pair)]
    return (ab - a0 - b0 + idle) / composer.scale[1]


def distinct(composer, states, contexts):
    profiles, rows = [], []
    for ticks, pair, internal in composer.confirmations:
        effect = interaction(composer, states, pair)
        backwards = interaction(composer, states, pair[::-1])
        source = getattr(composer, "discovery", {}).get((ticks, pair))
        idle = end(composer, states, (0,) * sum(map(len, pair))) / composer.scale[1]
        if source is None:
            midpoint = len(effect) // 2
            direction = effect[:midpoint].mean(0)
            direction /= max(np.linalg.norm(direction), 1e-15)
            eligible = np.arange(len(effect)) >= midpoint
            direction_source = "independent bank first split"
        else:
            center, direction = source
            eligible = np.sum((composer.primitive.normalized(contexts) - center)**2, axis=1) <= composer.threshold
            direction_source = "training probes"
        projection = effect[eligible] @ direction
        interval95 = interval(projection) if len(projection) >= 16 else None
        idle_std = (idle[eligible] @ direction).std(ddof=1) if len(projection) >= 16 else None
        confirmed = interval95 is not None and interval95[0] > 0 and projection.mean() > 0.25 * idle_std
        profile = effect.ravel()
        size = np.linalg.norm(profile)
        novel = confirmed and all(
            not (0.8 <= size / old_norm <= 1.25 and (old @ profile) / (size * old_norm) > 0.95)
            for old, old_norm in profiles
        )
        if novel:
            profiles.append((profile, size))
        rows.append(dict(ticks=ticks, pair=pair, internal_lower=internal,
                         closed_mean=float(projection.mean()) if len(projection) else None, closed_ci95=interval95,
                         support=int(eligible.sum()), direction_source=direction_source,
                         confirmed=bool(confirmed), distinct=bool(novel),
                         reverse_difference_rms=float(np.sqrt(np.mean((effect - backwards)**2)))))
    return rows


def allocation(composer, rng, length, count, dictionary_size):
    library = []
    if composer.strategy == "hierarchy":
        library = sorted(operation for operation in composer.library if len(operation) == length)
    elif composer.strategy == "dictionary":
        library = [operation for operation in composer.random_dictionary[:dictionary_size] if len(operation) == length]
    candidates = list(library[:count])
    while len(candidates) < count:
        operation = tuple(map(int, rng.integers(ACTIONS, size=length)))
        if operation not in candidates:
            candidates.append(operation)
    rng.shuffle(candidates)
    return candidates


def batch_outcome(composer, states, actions):
    x = states.copy()
    for index in range(actions.shape[1]):
        column = actions[:, index]
        active = column >= 0
        if not active.any():
            break
        for action in np.unique(column[active]):
            mask = column == action
            x[mask] = step(x[mask], int(action), composer.weights, composer.config)
        current = x[active]
        for _ in range(7):
            current = step(current, 0, composer.weights, composer.config)
        x[active] = current
    return x[:, OBS]


def compare(composers, count=256):
    leader = composers["hierarchy"]
    states, contexts = bank(leader, count, stream=71)
    rng = np.random.default_rng(np.random.SeedSequence([leader.config.seed, 72]))
    tasks = [(rng.integers(2, 5), int(rng.integers(2**31))) for _ in range(count)]
    target_plans = [tuple(map(int, np.random.default_rng(seed).integers(ACTIONS, size=length)))
                    for length, seed in tasks]
    goals = batch_outcome(leader, states, padded(target_plans))
    common_primitives = branches(leader, states)
    out = {}
    for strategy, composer in composers.items():
        curves = {}
        for budget in (4, LOOKAHEAD, 64):
            plans = [op for length, seed in tasks
                     for op in allocation(composer, np.random.default_rng(seed + 1), length, budget, len(leader.library))]
            actions = padded(plans)
            states_repeated = np.repeat(states, budget, axis=0)
            context_encoded = np.repeat(composer.primitive.normalized(contexts), budget, axis=0)
            action_encoded = np.eye(ACTIONS + 1, dtype=np.float32)[actions + 1].reshape(len(actions), -1)
            lengths = (actions >= 0).sum(axis=1, keepdims=True).astype(np.float32)
            inputs = np.concatenate((context_encoded, action_encoded, lengths / MAX_LENGTH), axis=1)
            predicted = composer.long.predict(inputs)[:, 8:] * composer.scale[1] + states_repeated[:, OBS]
            true = batch_outcome(composer, states_repeated, actions)
            target = np.repeat(goals, budget, axis=0)

            def distances(values):
                return np.linalg.norm((values - target) / composer.scale[1], axis=1).reshape(count, budget)

            distance = distances(true)
            selected = distances(predicted).argmin(axis=1)
            error = distance[np.arange(count), selected]
            regret = error - distance.min(axis=1)
            curves[budget] = dict(error=float(error.mean()), regret=float(regret.mean()))
        primitive_q = measurements(composer.primitive, states, contexts, common_primitives)["q"]
        out[strategy] = dict(curves=curves, ticks=composer.ticks, model_evaluations=composer.model_evaluations,
                             gradient_updates=composer.long.updates, primitive_q=primitive_q,
                             library_size=len(composer.library),
                             nominations=len(getattr(composer, "nominations", ())),
                             confirmations=distinct(composer, states, contexts))
    return out


def usage(path, composer):
    counts = {(ticks, pair): 0 for ticks, pair, _ in composer.confirmations}
    for segment in sorted(path.glob("segment-*"))[1:]:
        with np.load(segment / "trace.npz") as trace:
            operations, ticks, reasons = (trace[key] for key in ("action", "tick", "mechanism"))
            for introduced, pair in counts:
                encoded = padded([pair[0] + pair[1]])[0]
                selected = (ticks > introduced) & (reasons == "plan") & np.all(operations == encoded, axis=1)
                counts[introduced, pair] += int(selected.sum())
    return counts


def evaluate_seed(paths, bank_count):
    composers = {path.name.split("-", 1)[1]: load(sorted(path.glob("segment-*"))[-1] / "state.pkl")
                 for path in paths}
    results = compare(composers, bank_count)
    for path in paths:
        strategy = path.name.split("-", 1)[1]
        composer = composers[strategy]
        results[strategy]["decisions"] = composer.n
        counts = usage(path, composer)
        for row in results[strategy]["confirmations"]:
            row["uses_after_admission"] = counts[row["ticks"], row["pair"]]
    return composers["hierarchy"].config.seed, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--bank", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--complete-only", action="store_true")
    args = parser.parse_args()
    paired = {}
    for folder in sorted(args.root.glob("s*-*")):
        checkpoints = sorted(folder.glob("segment-*"))
        if len(checkpoints) < (5 if args.complete_only else 2):
            continue
        paired.setdefault(folder.name.split("-", 1)[0], []).append(folder)
    valid = [folders for folders in paired.values() if any(p.name.endswith("-hierarchy") for p in folders)]
    with ProcessPoolExecutor(max_workers=6) as executor:
        results = dict(executor.map(evaluate_seed, valid, [args.bank] * len(valid)))
    groups = [values for values in results.values() if "flat" in values
              and values["flat"]["ticks"] == values["hierarchy"]["ticks"]]
    gains = [values["flat"]["curves"][LOOKAHEAD]["error"] - values["hierarchy"]["curves"][LOOKAHEAD]["error"]
             for values in groups]
    novel = [sum(row["distinct"] for row in trial["hierarchy"]["confirmations"]) for trial in groups]
    interval95 = interval(gains) if gains else None
    supported = bool(interval95 and interval95[0] > 0 and sum(n >= 2 for n in novel) > len(novel) / 2)
    hierarchy = any(row["distinct"] and any(len(part) > 1 for part in row["pair"])
                    for trial in groups for row in trial["hierarchy"]["confirmations"])
    aggregate = dict(pairs=len(gains), gain_ci95=interval95, composition_supported=supported,
                     hierarchy_supported=supported and hierarchy)
    args.output.write_text(json.dumps(dict(runs=results, paired=aggregate), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
