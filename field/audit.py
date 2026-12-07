"""Post-training interventions on isolated copies of primitive checkpoints."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from .dynamics import ACTIONS
from .evaluate import bank, branches, measurements
from .run import load


def audit(folder, count):
    checkpoints = [load(path / "state.pkl") for path in sorted(folder.glob("segment-*"))]
    early, late = checkpoints[0], checkpoints[-1]
    states, contexts = bank(late, count, stream=61)
    actual = branches(late, states)
    reset = copy.deepcopy(late)
    reset.predictor = early.predictor
    reset.observation_scale = late.observation_scale
    reset.scale = late.scale
    rng = np.random.default_rng(np.random.SeedSequence([late.config.seed, 62]))
    shuffled = copy.deepcopy(late)
    size = min(late.review_count, 512)
    shuffled.review_scores[:size] = late.review_scores[rng.permutation(size)]
    draws = rng.integers(ACTIONS, size=len(states))
    guesses = late.predict(contexts)
    active = []
    scrambled = []
    for c, predicted in zip(contexts, guesses):
        late.nonexploratory = shuffled.nonexploratory = len(active) % 4
        active.append(late.select(c, (predicted / late.scale).reshape(ACTIONS, 16))[0])
        scrambled.append(shuffled.select(c, (predicted / late.scale).reshape(ACTIONS, 16))[0])

    def impact(actions):
        effects = actual[np.arange(count), actions, 1] - actual[:, 0, 1]
        return float(np.linalg.norm(effects / late.scale[1], axis=1).mean())

    signed = actual[:, :, 1] - actual[:, :1, 1]
    forecast = guesses[:, :, 1] - guesses[:, :1, 1]
    examples = []
    for source in range(len(states) // 2):
        action = active[source]
        if not action:
            continue
        candidates = np.arange(len(states) // 2, len(states))
        differences = late.normalized(contexts[candidates]) - late.normalized(contexts[source])
        other = candidates[np.argmin(np.sum(differences**2, axis=1))]
        left, right = signed[source, action], signed[other, action]
        if (left @ right > 0 and forecast[source, action] @ left > 0
                and forecast[other, action] @ right > 0):
            examples.append(dict(action=int(action), seed=late.config.seed,
                                 first_context=contexts[source, :32].reshape(4, 8).tolist(),
                                 second_context=contexts[other, :32].reshape(4, 8).tolist(),
                                 first=dict(effect=left.tolist(), estimated=forecast[source, action].tolist(),
                                            idle=actual[source, 0, 1].tolist(), action=actual[source, action, 1].tolist()),
                                 second=dict(effect=right.tolist(), estimated=forecast[other, action].tolist(),
                                             idle=actual[other, 0, 1].tolist(), action=actual[other, action, 1].tolist())))
            break
    return dict(seed=late.config.seed, decisions=late.n,
                learned=measurements(late, states, contexts, actual),
                reset=measurements(reset, states, contexts, actual),
                frozen_memory_effect=impact(active), shuffled_associations_effect=impact(scrambled),
                random_effect=impact(draws), frequency_matched_effect=impact(rng.permutation(active)), example=examples[0] if examples else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bank", type=int, default=256)
    args = parser.parse_args()
    folders = [folder for folder in sorted(args.root.glob("*"))
               if folder.is_dir() and len(list(folder.glob("segment-*"))) == 5
               and load(sorted(folder.glob("segment-*"))[-1] / "state.pkl").config.strategy == "adaptive"
               and not folder.name.endswith("-donor")]
    args.output.write_text(json.dumps([audit(folder, args.bank) for folder in folders], indent=2) + "\n")


if __name__ == "__main__":
    main()
