"""Run resumable experiments with immutable append-only checkpoint segments."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import shutil
import tempfile

import numpy as np

from .dynamics import Config
from .train import Trainer


class CheckpointReader(pickle.Unpickler):
    def find_class(self, module, name):
        # Early composition pilots executed the class definitions as a CLI module.
        if module == "__main__" and name in {"Composer", "Candidate"}:
            module = "field.compose"
        return super().find_class(module, name)


def load(path):
    with path.open("rb") as file:
        return CheckpointReader(file).load()


def run(config, total, root, segments=4, replay=None):
    root.mkdir(parents=True, exist_ok=True)
    complete = sorted(root.glob("segment-*"))
    if complete:
        trainer = load(complete[-1] / "state.pkl")
        if trainer.config != config:
            raise ValueError(f"Checkpoint configuration differs in {root}")
    else:
        trainer = Trainer(config)
        if replay:
            trainer.phase_tied_actions = np.concatenate([
                np.load(path / "trace.npz")["action"] for path in sorted(replay.glob("segment-*"))[1:]
            ])
            if len(trainer.phase_tied_actions) < total:
                raise ValueError("Source trace is shorter than target run")
    stops = [0, *[total * index // segments for index in range(1, segments + 1)]]
    for stop in sorted(set(stops)):
        if trainer.n > stop or (root / f"segment-{stop:07}").exists():
            continue
        records = [trainer.advance() for _ in range(trainer.n, stop)]
        write_segment(root, stop, trainer, records)
        print(f"{root} {stop}/{total}", flush=True)


def write_segment(root, stop, trainer, records):
    temporary = Path(tempfile.mkdtemp(prefix=".incomplete-", dir=root))
    try:
        with (temporary / "state.pkl").open("wb") as file:
            pickle.dump(trainer, file)
        fields = ("x", "context", "action", "probabilities", "prediction", "older_prediction",
                  "target", "held_out", "mechanism")
        if hasattr(trainer, "ticks"):
            fields += ("offered", "tick", "eligible")
        arrays = {}
        for key in fields:
            values = [getattr(record, key) for record in records]
            if key in {"probabilities", "offered"} and hasattr(trainer, "ticks"):
                shape = (len(values), 33) + ((4,) if key == "offered" else ())
                arrays[key] = np.full(shape, -1, dtype=np.int8 if key == "offered" else float)
                for i, value in enumerate(values):
                    arrays[key][i, :len(value)] = value
            else:
                arrays[key] = np.array(values)
        np.savez_compressed(temporary / "trace.npz", **arrays)
        composition = hasattr(trainer, "ticks")
        (temporary / "metadata.json").write_text(json.dumps({
            "config": asdict(trainer.config), "decisions": trainer.n,
            "ticks": trainer.ticks if composition else 8 * stop,
            "gradient_updates": trainer.long.updates if composition else trainer.predictor.updates,
            "strategy": trainer.strategy if composition else trainer.config.strategy,
            "model_evaluations": trainer.model_evaluations if composition else None,
        }, indent=2) + "\n")
        temporary.rename(root / f"segment-{stop:07}")
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--radius", type=float, default=1.3)
    parser.add_argument("--strategy", choices=("adaptive", "random", "frozen", "progress", "error",
                                                "replay", "shuffled"), default="adaptive")
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.strategy in {"replay", "shuffled"} and not args.replay:
        parser.error("--replay is required for replay and shuffled controls")
    run(Config(args.seed, args.radius, strategy=args.strategy, start=args.start), args.episodes, args.output, replay=args.replay)


if __name__ == "__main__":
    main()
