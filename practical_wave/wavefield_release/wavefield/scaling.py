"""Separate bank scale from observation width and history decay."""

import argparse
import json
from pathlib import Path

import numpy as np

from .audit import eligibility, evaluate, pick
from .data import episode, profiles
from .matched import MatchedProbe


def run(repeats):
    output = {}
    for n in (4, 16, 64):
        shapes = profiles(n)
        probe = MatchedProbe(shapes)
        validation = episode(7491, n, size=12, equal_phase=True)
        readings = probe.powers(validation[0])
        margin = pick(readings, validation[-2], validation[3], "margin")
        pump = pick(readings, validation[-2], validation[3], "pump")
        rows = {}
        for condition in ("nominal", "phase"):
            collected = {}
            for i in range(repeats):
                ep = episode(19271 + 97 * i, n, condition=condition, equal_phase=True)
                score = probe.powers(ep[0])
                oracle = np.eye(n)[ep[-2]]
                for name, chosen, mask, retention in (
                    ("oracle_sample_decay", oracle, oracle.astype(bool), 0.9999),
                    (
                        "oracle_event_decay",
                        oracle,
                        oracle.astype(bool),
                        0.9999 ** (8 / shapes.shape[1]),
                    ),
                    ("oracle_no_decay", oracle, oracle.astype(bool), 1.0),
                    (
                        "margin_no_decay",
                        score,
                        eligibility(score, "margin", margin),
                        1.0,
                    ),
                    ("pump_no_decay", score, eligibility(score, "pump", pump), 1.0),
                ):
                    row = evaluate(
                        ep,
                        shapes,
                        chosen,
                        mask,
                        name,
                        retention=retention,
                        gate_steps=(96 * score.size if name == "pump_no_decay" else 0),
                    )
                    collected.setdefault(name, []).append(row)
            rows[condition] = {
                k: {f: float(np.mean([e[f] for e in data])) for f in data[0]}
                for k, data in collected.items()
            }
        output[str(n)] = rows
        print(n, flush=True)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--output", type=Path, default=Path("results/scaling.json"))
    args = p.parse_args()
    if args.episodes < 1:
        p.error("positive episode count required")
    report = run(args.episodes)
    args.output.write_text(
        json.dumps(dict(episodes=args.episodes, results=report), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
