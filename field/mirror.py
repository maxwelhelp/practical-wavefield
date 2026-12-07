"""Frozen-weight diagnostics on exact mirrored contexts and training-only baselines."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .dynamics import ACTIONS
from .evaluate import bank, branches
from .report import interval
from .run import load


def causal_effects(predictions):
    return predictions[:, 1:, 1] - predictions[:, :1, 1]


def orient(states, contexts, reference):
    sign = np.where(states @ reference < 0, -1, 1)
    positive_contexts = contexts.copy()
    positive_contexts[:, :32] *= sign[:, None]
    mirrored_contexts = positive_contexts.copy()
    mirrored_contexts[:, :32] *= -1
    return states * sign[:, None], positive_contexts, mirrored_contexts


def baseline(trainer, segments, reference):
    counts = np.zeros(ACTIONS, dtype=int)
    totals = np.zeros((ACTIONS, 8))
    all_counts = counts.copy()
    all_totals = totals.copy()
    recorded = []
    for segment in segments:
        with np.load(segment / "trace.npz") as trace:
            x = trace["x"]
            local = x @ reference > 0.8 * np.linalg.norm(x, axis=1)
            train = ~trace["held_out"]
            action = trace["action"]
            target = trace["target"][:, 1]
            np.add.at(all_totals, action[train], target[train])
            np.add.at(all_counts, action[train], 1)
            np.add.at(totals, action[train & local], target[train & local])
            np.add.at(counts, action[train & local], 1)
            recorded.append(x[train & local])
    fallback = all_totals / np.maximum(all_counts[:, None], 1)
    means = np.divide(totals, np.maximum(counts[:, None], 1))
    means[counts == 0] = fallback[counts == 0]
    x = np.concatenate(recorded)
    if len(x):
        indices = np.linspace(0, len(x) - 1, min(512, len(x)), dtype=int)
        paired_mean = causal_effects(branches(trainer, x[indices])).mean(0)
    else:
        paired_mean = None
    return means[1:] - means[:1], paired_mean, counts.tolist(), len(x)


def measurements(actual, predicted, scale):
    diff = actual - predicted
    error = np.sum((diff / scale)**2)
    denominator = np.sum((actual / scale)**2)
    return dict(q=float(1 - error / denominator) if denominator > 1e-12 else None,
                truth_energy=float(np.mean(np.sum(actual**2, axis=-1))) if actual.size else None,
                normalized_truth_energy=float(np.mean(np.sum((actual / scale)**2, axis=-1))) if actual.size else None,
                mae=float(np.mean(abs(diff))) if diff.size else None,
                normalized_mae=float(np.mean(abs(diff) / scale)) if diff.size else None)


def probe(path):
    segments = sorted(path.glob("segment-*"))
    trainer = load(segments[-1] / "state.pkl")
    reference = trainer.x / max(np.linalg.norm(trainer.x), 1e-15)
    states, contexts = bank(trainer, 256)
    states, near_contexts, mirrored_contexts = orient(states, contexts, reference)
    local = states @ reference > 0.8 * np.linalg.norm(states, axis=1)
    actual = causal_effects(branches(trainer, states))
    mirrored = causal_effects(branches(trainer, -states))
    np.testing.assert_allclose(mirrored, -actual, atol=1e-13, rtol=1e-12)

    near_predictions = causal_effects(trainer.predict(near_contexts))
    mirrored_predictions = causal_effects(trainer.predict(mirrored_contexts))
    observed_mean, paired_mean, counts, training_states = baseline(trainer, segments[1:], reference)
    scale = trainer.scale[1]
    predictions = {}
    for label, truth, forecast in (("oriented", actual, near_predictions),
                                   ("mirrored", mirrored, mirrored_predictions)):
        table = {}
        for name, selected in (("all", np.ones(len(states), dtype=bool)), ("local", local)):
            metrics = dict(states=int(selected.sum()), network=measurements(truth[selected], forecast[selected], scale),
                           observed_mean=measurements(truth[selected], observed_mean, scale))
            if paired_mean is not None:
                metrics["paired_training_mean"] = measurements(truth[selected], paired_mean, scale)
            table[name] = metrics
        predictions[label] = table
    asymmetry = near_predictions + mirrored_predictions
    return dict(seed=trainer.config.seed, measurements=predictions,
                truth_symmetry_max=float(np.max(np.abs(actual + mirrored))),
                forecast_symmetry_max=float(np.max(np.abs(asymmetry))),
                forecast_symmetry_mae=float(np.mean(np.abs(asymmetry))),
                training_rows_per_action=counts, paired_training_starts=min(512, training_states))


def summary(rows):
    result = {}
    for bank in ("oriented", "mirrored"):
        result[bank] = {}
        for region in ("all", "local"):
            values = [row["measurements"][bank][region] for row in rows]
            stats = {}
            for estimator in ("network", "observed_mean", "paired_training_mean"):
                stats[estimator] = {}
                for key in ("q", "truth_energy", "mae", "normalized_mae"):
                    entries = [part[estimator][key] for part in values
                               if estimator in part and part[estimator][key] is not None]
                    stats[estimator][key] = float(np.mean(entries)) if entries else None
            stats["states"] = sum(part["states"] for part in values)
            for estimator in ("observed_mean", "paired_training_mean"):
                differences = [part["network"]["q"] - part[estimator]["q"] for part in values
                               if estimator in part and part["network"]["q"] is not None
                               and part[estimator]["q"] is not None]
                stats[estimator]["paired_seeds"] = len(differences)
                stats[estimator]["delta_q_network_ci95"] = interval(differences) if differences else None
            result[bank][region] = stats
    return {"groups": result, "truth_symmetry_max": max(row["truth_symmetry_max"] for row in rows),
            "forecast_symmetry_mae": float(np.mean([row["forecast_symmetry_mae"] for row in rows]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(path for path in args.root.glob("s*-adaptive")
                   if len(list(path.glob("segment-*"))) == 5)
    if not paths:
        parser.error("No complete adaptive runs found")
    with ProcessPoolExecutor(max_workers=3) as workers:
        rows = list(workers.map(probe, paths))
    args.output.write_text(json.dumps(dict(runs=rows, summary=summary(rows)), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
