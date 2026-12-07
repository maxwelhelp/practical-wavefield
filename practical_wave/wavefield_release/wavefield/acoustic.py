"""Held-out speaker benchmark using acoustic observations as route context."""

import argparse
import json
from pathlib import Path

import numpy as np

from .audit import eligibility, evaluate, pick
from .data import PROFILES, episode

from .recordings import REVISION, recordings
from .recordings import log_filterbank as features

NOISE_DB = (None, 10, 0)


DIGITS = (0, 1, 2, 3)


def evaluator(archive, repeats):
    raw = {
        key: record for key, record in recordings(archive).items() if key[1] in DIGITS
    }
    speakers = sorted({k[0] for k in raw})
    feat = {k: features(v) for k, v in raw.items()}
    result = {}
    for speaker in speakers:
        training = [k for k in feat if k[0] != speaker and k[2] >= 5]
        validation = [k for k in feat if k[0] != speaker and k[2] < 5]
        matrix = np.stack([feat[k] for k in training])
        mean = matrix.mean(axis=0)
        scale = matrix.std(axis=0).clip(0.15)
        x = (matrix - mean) / scale
        labels = np.array([k[1] for k in training])
        w = np.linalg.solve(
            x.T @ x + 12.0 * np.eye(x.shape[1]), x.T @ (np.eye(4)[labels] - 0.25)
        )

        def read(views):
            logits = 7.0 * ((views - mean) / scale) @ w
            soft = np.exp(logits - logits.max(axis=1, keepdims=True))
            return soft / soft.sum(axis=1, keepdims=True)

        v = read(np.stack([feat[k] for k in validation]))
        labelled = np.array([k[1] for k in validation])
        settings = {
            m: pick(v, labelled, np.ones(len(v)), m) for m in ("margin", "pump")
        }
        speaker_results = {}
        for noise in (None, 10, 0):
            extracted = {}
            rng = np.random.default_rng(1049)
            for k, z in raw.items():
                if k[0] != speaker or k[2] >= 5:
                    continue
                waveform = z
                if noise is not None:
                    std = np.sqrt(np.mean(z * z)) * 10 ** (-noise / 20)
                    waveform = z + rng.normal(0.0, std, len(z))
                extracted[k] = features(waveform)
            scores = []
            for i in range(repeats):
                ep = episode(731 + 19 * i, 4, size=16)
                waves, keys, values, actions, targets, kinds, truth, symbols = ep
                IDs = [
                    (
                        speaker,
                        int(b),
                        int(rng.integers(5, 50) if action == 1 else rng.integers(5)),
                    )
                    for b, action in zip(truth, actions)
                ]
                views = np.stack(
                    [
                        feat[k] if action == 1 else extracted[k]
                        for k, action in zip(IDs, actions)
                    ]
                )
                sensed = read(views)
                # Acoustic features produce the measured ports. The 8-column
                # envelope only carries event time through the shared memory.
                audio_ep = (
                    waves,
                    keys,
                    values,
                    actions,
                    targets,
                    kinds,
                    truth,
                    symbols,
                )
                row = {}
                for method in ("margin", "pump"):
                    allowed = eligibility(sensed, method, settings[method])
                    row[method] = evaluate(
                        audio_ep,
                        PROFILES,
                        sensed,
                        allowed,
                        method,
                        gate_steps=96 * sensed.size if method == "pump" else 0,
                    )
                    if method == "margin":
                        for other in ("cache", "double_delta"):
                            row[other] = evaluate(
                                audio_ep, PROFILES, sensed, allowed, other
                            )
                oracle = np.eye(4)[truth]
                row["oracle"] = evaluate(
                    audio_ep, PROFILES, oracle, oracle.astype(bool), "oracle"
                )
                scores.append(row)
            speaker_results[str(noise)] = {
                m: {
                    field: float(np.mean([r[m][field] for r in scores]))
                    for field in scores[0][m]
                }
                for m in scores[0]
            }
        result[speaker] = speaker_results
        print(speaker, flush=True)
    return dict(
        revision=REVISION,
        recording_count=len(raw),
        speakers=speakers,
        episodes=repeats,
        results=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path(".data/fsdd.tar.gz"))
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--output", type=Path, default=Path("results/acoustic.json"))
    args = p.parse_args()
    if args.episodes < 1:
        p.error("episode count must be positive")
    report = evaluator(args.archive, args.episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
