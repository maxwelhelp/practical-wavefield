"""Evaluate persisted checkpoints with read-only model access."""
import argparse
import json
from pathlib import Path

import numpy as np

from .dynamics import ACTIONS
from .evaluate import bank, branches, measurements, visited
from .run import load


def trace(run):
    parts = sorted(run.glob("segment-*"))[1:]
    if not parts:
        raise ValueError(f"No completed trace in {run}")
    contexts, actions, targets, held_out, mechanisms = [], [], [], [], []
    for part in parts:
        with np.load(part / "trace.npz") as log:
            contexts.append(log["context"])
            actions.append(log["action"])
            targets.append(log["target"])
            held_out.append(log["held_out"])
            mechanisms.append(log["mechanism"])
    return tuple(np.concatenate(values) for values in (contexts, actions, targets, held_out, mechanisms))


def evaluate_run(path, count, common=None, policy_bank=None, states_union=None):
    segments = sorted(path.glob("segment-*"))
    final = load(segments[-1] / "state.pkl")
    if common is None:
        states, contexts = bank(final, count)
        actual = branches(final, states)
    else:
        states, contexts, actual = common
    results = []
    for segment in segments:
        checkpoint = load(segment / "state.pkl")
        checkpoint.observation_scale = final.observation_scale
        checkpoint.scale = final.scale
        results.append(dict(episodes=checkpoint.n, **measurements(checkpoint, states, contexts, actual)))
    training_c, actions, targets, reserve, mechanisms = trace(path)
    if final.config.strategy == "shuffled":
        rng = np.random.default_rng(np.random.SeedSequence([final.config.seed, 44]))
        for action in range(ACTIONS):
            indices = np.flatnonzero((actions == action) & ~reserve)
            targets[indices] = targets[rng.permutation(indices)]
    design = np.concatenate((final.normalized(training_c[~reserve]), np.eye(ACTIONS)[actions[~reserve]]), axis=1)
    design = np.pad(design, ((0, 0), (0, 1)), constant_values=1)
    test = np.pad(final.candidate_inputs(contexts), ((0, 0), (0, 0), (0, 1)), constant_values=1)
    beta = np.linalg.lstsq(design, targets[~reserve].reshape(-1, 16), rcond=1e-6)[0]
    linear = measurements(final, states, contexts, actual, (test @ beta).reshape(-1, ACTIONS, 2, 8))
    if policy_bank is None:
        policy_bank = visited(final, count)
    policy_metrics = measurements(final, *policy_bank)
    union_metrics = measurements(final, *states_union) if states_union is not None else None
    mechanisms, counts = np.unique(mechanisms, return_counts=True)
    effect_amplitudes = np.linalg.norm(actual[:, 1:, 1] - actual[:, :1, 1], axis=-1)
    best_action = effect_amplitudes.argmax(axis=1)
    return dict(seed=final.config.seed, radius=final.config.radius, strategy=final.config.strategy, start=final.config.start,
                checkpoints=results, linear=linear, visited=policy_metrics, visited_union=union_metrics,
                action_counts=np.bincount(actions, minlength=ACTIONS).tolist(),
                mechanism_counts=dict(zip(mechanisms.tolist(), counts.tolist())),
                distinct_best_addresses=len(np.unique(best_action // 2)))


def interval(values, seed=788, repetitions=10000):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    samples = rng.choice(values, (repetitions, len(values)))
    return np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist()


def paired(results):
    adaptive = {r["seed"]: r for r in results if r["strategy"] == "adaptive" and r["start"] == 0}
    controls = {r["seed"]: r for r in results if r["strategy"] == "random"}
    seeds = sorted(adaptive.keys() & controls.keys())
    if not seeds:
        return None
    active = np.array([adaptive[s]["checkpoints"][-1]["goal_error"] for s in seeds])
    random = np.array([controls[s]["checkpoints"][-1]["goal_error"] for s in seeds])
    gain = random - active
    q_final = np.array([adaptive[s]["checkpoints"][-1]["q"][1] for s in seeds], dtype=float)
    q_start = np.array([adaptive[s]["checkpoints"][0]["q"][1] for s in seeds], dtype=float)
    baseline = np.array([adaptive[s]["checkpoints"][-1]["random_error"] for s in seeds])
    ci = interval(gain)
    rng = np.random.default_rng(788)
    bootstrap_ids = rng.integers(len(seeds), size=(10000, len(seeds)))
    control_means = random[bootstrap_ids].mean(axis=1)
    valid = control_means > 0
    relative_ci = (np.quantile(gain[bootstrap_ids].mean(axis=1)[valid] / control_means[valid],
                               [0.025, 0.975]).tolist() if valid.any() else None)
    relative_gain = float(gain.mean() / random.mean()) if random.mean() else None
    average_q = float(np.nanmean(q_final)) if np.isfinite(q_final).any() else None
    supported = (average_q is not None and average_q > 0 and np.nanmean(q_final - q_start) > 0
                 and active.mean() < baseline.mean() and relative_gain is not None
                 and relative_gain >= 0.10 and ci[0] > 0)
    return dict(seeds=seeds, adaptive_error=float(active.mean()), random_error=float(random.mean()),
                relative_gain=relative_gain, paired_gain_ci95=ci, relative_gain_ci95=relative_ci,
                q_h8_mean=average_q, q_h8_median=float(np.nanmedian(q_final)), q_h8_positive=int((q_final > 0).sum()),
                first_hypothesis_supported=bool(supported), random_choice_error=float(baseline.mean()))


def evaluate_group(paths, count, union):
    finals = [load(sorted(path.glob("segment-*"))[-1] / "state.pkl") for path in paths]
    states, contexts = bank(finals[0], count)
    common = states, contexts, branches(finals[0], states)
    policies = [visited(final, count) for final in finals]
    combined = tuple(np.concatenate(values) for values in zip(*policies)) if union else None
    return [evaluate_run(path, count, common, policy, combined) for path, policy in zip(paths, policies)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--bank", type=int, default=256)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--complete-only", action="store_true")
    parser.add_argument("--union", action="store_true")
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    minimum = 5 if args.complete_only else 2
    paths = [path for path in sorted(args.root.iterdir())
             if path.is_dir() and len(list(path.glob("segment-*"))) >= minimum]
    if args.primary_only:
        paths = [path for path in paths if path.name.endswith(("-adaptive", "-random"))]
    from concurrent.futures import ProcessPoolExecutor
    from collections import defaultdict
    by_seed = defaultdict(list)
    for path in paths:
        final = load(sorted(path.glob("segment-*"))[-1] / "state.pkl")
        by_seed[(final.config.radius, final.config.seed)].append(path)
    groups = list(by_seed.values())
    with ProcessPoolExecutor(max_workers=6) as workers:
        results = [row for group in workers.map(evaluate_group, groups, [args.bank] * len(groups),
                                                 [args.union] * len(groups)) for row in group]
    output = json.dumps(dict(runs=results, paired=paired(results)), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
