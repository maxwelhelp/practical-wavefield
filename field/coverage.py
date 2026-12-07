"""Exploratory check for state coverage and odd-symmetry generalization."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .evaluate import bank, branches
from .run import load


def quality(actual, estimates, keep):
    truth = actual[keep, 1:, 1] - actual[keep, :1, 1]
    predicted = estimates[keep, 1:, 1] - estimates[keep, :1, 1]
    denominator = np.sum(truth**2)
    return float(1 - np.sum((truth - predicted)**2) / denominator) if denominator > 1e-12 else None


def coverage(path):
    segments = sorted(path.glob("segment-*"))
    trainer = load(segments[-1] / "state.pkl")
    states, contexts = bank(trainer, 256)
    actual = branches(trainer, states)
    np.testing.assert_allclose(branches(trainer, -states), -actual, atol=1e-13)
    guesses = trainer.predict(contexts)
    mirror = contexts.copy()
    mirror[:, :32] *= -1
    projected = (guesses - trainer.predict(mirror)) / 2
    reference = trainer.x / max(np.linalg.norm(trainer.x), 1e-15)

    def cosine(x):
        return (x @ reference) / np.maximum(np.linalg.norm(x, axis=1), 1e-15)

    test_similarity = cosine(states)
    with np.load(segments[-1] / "trace.npz") as trace:
        training_similarity = cosine(trace["x"])
    actual_scaled = actual / trainer.scale
    guesses_scaled = guesses / trainer.scale
    regions = {}
    for name, keep in (("similar", test_similarity > 0.8), ("opposite", test_similarity < -0.8),
                       ("all", np.ones(len(states), dtype=bool))):
        regions[name] = dict(states=int(keep.sum()), q=quality(actual_scaled, guesses_scaled, keep),
                             q_with_odd_projection=quality(actual_scaled, projected / trainer.scale, keep))
    return dict(seed=trainer.config.seed,
                recent_training_similar=float(np.mean(training_similarity > 0.8)),
                recent_training_opposite=float(np.mean(training_similarity < -0.8)), regions=regions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [path for path in sorted(args.root.glob("s*-adaptive"))
             if len(list(path.glob("segment-*"))) == 5]
    with ProcessPoolExecutor(max_workers=3) as executor:
        outcomes = list(executor.map(coverage, paths))
    args.output.write_text(json.dumps(outcomes, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
