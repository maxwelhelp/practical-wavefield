"""Compare holographic state shapes on exactly the existing Zoology MQAR split."""

import argparse
import json
from pathlib import Path

from .holographic import HolographicMemory
from .mqar_benchmark import run, paired_delta
from .mqar_data import LENGTH, REVISION, VOCAB

METHODS = ("one", "one_clean", "four", "four_clean")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--budgets", type=int, nargs="+", default=(3984,))
    p.add_argument("--seeds", type=int, nargs="+", default=(17, 61, 91))
    p.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    p.add_argument("--steps", type=int, default=480)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--train", type=int, default=4096)
    p.add_argument("--valid", type=int, default=128)
    p.add_argument("--test", type=int, default=512)
    p.add_argument("--key-input", type=int, default=64)
    p.add_argument("--output", type=Path, default=Path("results/hrr_equal"))
    p.add_argument("--reference", type=Path, default=Path("results/mqar/standard.json"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.checkpoints = True
    base = json.loads(args.reference.read_text())
    protocol = dict(
        length=LENGTH,
        vocabulary=VOCAB,
        generator_revision=REVISION,
        key_input=args.key_input,
        test_per_load=args.test,
        training_per_load=args.train,
        steps=args.steps,
        batch=args.batch,
    )
    for field, value in protocol.items():
        if base.get(field) != value:
            raise ValueError(f"reference mismatch: {field}")
    report = run(args, factory=HolographicMemory)
    merged = dict(
        rows=report["rows"] + [r for r in base["rows"] if r["method"] == "delta"]
    )
    methods = sorted({row["method"] for row in report["rows"]})
    intervals = {method: paired_delta(merged, candidate=method) for method in methods}
    (args.output / "paired.json").write_text(json.dumps(intervals, indent=2) + "\n")


if __name__ == "__main__":
    main()
