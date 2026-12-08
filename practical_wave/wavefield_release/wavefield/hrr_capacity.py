"""A zero-fit capacity curve for random-phase, additive HRR."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_ndtr


def predicted_accuracy(width, pairs, vocabulary):
    # Correct score has mean one. Distractors have variance pairs / (2 * width).
    nodes, weights = np.polynomial.hermite.hermgauss(96)
    z = np.sqrt(2.0) * nodes
    separation = np.sqrt(2 * width / pairs) + z * np.sqrt((pairs - 1) / pairs)
    return float(
        weights @ np.exp((vocabulary - 1) * log_ndtr(separation)) / np.sqrt(np.pi)
    )


@torch.no_grad()
def random_phase(width, pairs, vocabulary, samples, seed, device):
    rng = torch.Generator(device=device).manual_seed(seed)

    def codes(*shape):
        phase = 2 * torch.pi * torch.rand(*shape, width, device=device, generator=rng)
        return torch.polar(torch.ones_like(phase), phase)

    correct = []
    for batch in torch.empty(samples).split(16):
        size = len(batch)
        dictionary = codes(size, vocabulary)
        k = codes(size, pairs)
        v = dictionary[:, :pairs]
        h = (k * v).sum(1)
        read = h[:, None] * k.conj()
        predicted = (read @ dictionary.conj().transpose(1, 2)).real.argmax(-1)
        correct.extend(
            (predicted == torch.arange(pairs, device=device)).float().mean(1).tolist()
        )
    return correct


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--budgets", nargs="+", type=int, default=(1936, 3984, 8080))
    p.add_argument("--loads", nargs="+", type=int, default=(16, 32, 64, 128, 192, 256))
    p.add_argument("--vocabulary", type=int, default=256)
    p.add_argument("--samples", type=int, default=480)
    p.add_argument(
        "--output", type=Path, default=Path("results/rebinding/capacity.json")
    )
    args = p.parse_args()
    if not 1 <= min(args.loads) <= max(args.loads) <= args.vocabulary:
        p.error("pairs must fit the value vocabulary")
    if args.samples < 1 or min(args.budgets) < 24:
        p.error(
            "sample count must be positive and each budget must hold a complex mode"
        )
    rng = np.random.default_rng(3121)
    rows = []
    for budget in args.budgets:
        width = (budget - 16) // 8
        for n in args.loads:
            prediction = predicted_accuracy(width, n, args.vocabulary)
            correct = np.asarray(
                random_phase(
                    width,
                    n,
                    args.vocabulary,
                    args.samples,
                    3083 + budget + n,
                    args.device,
                )
            )
            replicates = rng.choice(correct, (1500, len(correct))).mean(1)
            rows.append(
                dict(
                    bytes=8 * width + 16,
                    width=width,
                    pairs=n,
                    predicted=prediction,
                    measured=float(correct.mean()),
                    interval_95=np.quantile(replicates, [0.025, 0.975]).tolist(),
                )
            )
    report = dict(
        vocabulary=args.vocabulary,
        samples=args.samples,
        mae=float(np.mean([abs(r["predicted"] - r["measured"]) for r in rows])),
        rows=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["mae"], flush=True)


if __name__ == "__main__":
    main()
