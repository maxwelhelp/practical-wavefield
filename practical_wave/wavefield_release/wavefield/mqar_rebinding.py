"""GPU benchmark for latest and untouched associations at matched recurrent state."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .hrr_rebinding import RebindingMemory
from .mqar_benchmark import evaluate, fit
from .mqar_data import VOCAB
from .mqar_fla import NativeMamba2
from .sequence_memory import SequenceMemory
from .rebinding_baselines import Gated2Memory, IsotropicKDN, RidgeMemory

LOADS = (32, 64, 128)
SEEDS = (17, 61, 91, 127, 173)
METHODS = (
    "add",
    "delta",
    "decay",
    "diag",
    "sparse",
    "gated",
    "ssd",
    "mamba2",
    "gated2",
    "kalman",
    "mesa",
    "write_gate",
)


def episodes(size, count, seed, *, rewrite):
    """Prefix, optional rebindings of half the keys, and shuffled queries."""
    if not 0 < count <= (VOCAB // 2) * 2 // 3 or count % 2:
        raise ValueError("use an even load with room for unique old and new values")
    rng = np.random.default_rng(seed)
    shape = (size, count)
    keys = rng.random((size, VOCAB // 2 - 1)).argsort(1)[:, :count] + 1
    values = rng.random((size, VOCAB // 2)).argsort(1) + VOCAB // 2
    half = count // 2
    old = values[:, :count]
    latest = old.copy()
    tokens = np.zeros((size, count * 5), dtype=np.int64)
    tokens[:, : 2 * count : 2] = keys
    tokens[:, 1 : 2 * count : 2] = old
    chosen = rng.random(shape).argsort(1)[:, :half]
    if rewrite:
        next_value = values[:, count : count + half]
        tokens[:, 2 * count : 3 * count : 2] = np.take_along_axis(keys, chosen, axis=1)
        tokens[:, 2 * count + 1 : 3 * count : 2] = next_value
        np.put_along_axis(latest, chosen, next_value, axis=1)
    order = rng.random(shape).argsort(1)
    query = np.arange(3 * count, 5 * count, 2)
    tokens[:, query] = np.take_along_axis(keys, order, axis=1)
    labels = np.full_like(tokens, -100)
    labels[:, query] = np.take_along_axis(latest, order, axis=1)
    lookup = np.zeros(shape, dtype=bool)
    if rewrite:
        np.put_along_axis(lookup, chosen, True, axis=1)
    return tuple(
        torch.from_numpy(x)
        for x in (tokens, labels, np.take_along_axis(lookup, order, axis=1))
    )


def factory(method, budget, device):
    if method == "mamba2":
        model = NativeMamba2(VOCAB, budget, method, key_input=64).to(device)
        model.verify_cache(device)
    elif method == "gated2":
        model = Gated2Memory(VOCAB, budget, method, key_input=64).to(device)
    elif method == "kalman":
        model = IsotropicKDN(VOCAB, budget, method, key_input=64).to(device)
    elif method == "mesa":
        model = RidgeMemory(VOCAB, budget, method, key_input=64).to(device)
    elif method in ("gated", "ssd"):
        model = SequenceMemory(VOCAB, budget, method, key_input=64).to(device)
    else:
        model = RebindingMemory(VOCAB, budget, method).to(device)
    return model


def run(args):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.full_solve = False
    settings = dict(
        loads=LOADS,
        seeds=args.seeds,
        steps=args.steps,
        batch=args.batch,
        train=args.train,
        valid=args.valid,
        test=args.test,
        budget=args.budget,
        device=torch.cuda.get_device_name(device),
        generator=1,
    )
    settings = json.loads(json.dumps(settings))
    report = dict(settings=settings, rows=[])
    if args.output.exists():
        report = json.loads(args.output.read_text())
        if report["settings"] != settings:
            raise ValueError("benchmark settings differ from saved results")
    done = {(r["method"], r["seed"]) for r in report["rows"]}

    def split(size, seed):
        return {
            (load, rewrite): tuple(
                t.to(device)
                for t in episodes(
                    size, load, seed + load * 19 + 7 * rewrite, rewrite=rewrite
                )
            )
            for load in LOADS
            for rewrite in (False, True)
        }

    train, valid, test = (
        split(size, seed)
        for size, seed in ((args.train, 3011), (args.valid, 7151), (args.test, 10177))
    )
    for method in args.methods:
        for seed in args.seeds:
            if (method, seed) in done:
                continue
            torch.manual_seed(seed)
            model = factory(method, args.budget, device)
            started = perf_counter()
            training = fit(
                model,
                {k: x[:2] for k, x in train.items()},
                {str(k): x[:2] for k, x in valid.items()},
                args,
                seed,
            )
            results = {}
            for (load, rewrite), (tokens, labels, mask) in test.items():
                correct = evaluate(model, (tokens, labels), args.batch)
                by_sequence = dict(all=correct.mean(1).tolist())
                if rewrite:
                    selected = mask.cpu().numpy()
                    by_sequence["latest"] = (
                        correct[selected].reshape(len(correct), -1).mean(1).tolist()
                    )
                    by_sequence["untouched"] = (
                        correct[~selected].reshape(len(correct), -1).mean(1).tolist()
                    )
                results[f"{load}:{int(rewrite)}"] = by_sequence
            row = dict(
                method=method,
                seed=seed,
                bytes=model.state_bytes,
                params=sum(p.numel() for p in model.parameters()),
                scores=results,
                validation=training["validation"],
                seconds=perf_counter() - started,
            )
            report["rows"].append(row)
            temp = args.output.with_suffix(".pending")
            temp.write_text(json.dumps(report) + "\n")
            temp.replace(args.output)
            print(
                method,
                seed,
                {
                    k: {x: round(float(np.mean(y)), 4) for x, y in v.items()}
                    for k, v in results.items()
                },
                round(row["seconds"], 2),
                flush=True,
            )


def summarize(path):
    report = json.loads(path.read_text())
    reference_seeds = report["settings"]["seeds"]
    methods = {r["method"] for r in report["rows"]}
    runs = {(r["method"], r["seed"]): r for r in report["rows"]}
    rng = np.random.default_rng(8771)
    result = {}
    for method in sorted(methods):
        if any((method, seed) not in runs for seed in reference_seeds):
            continue
        rows = [runs[method, seed] for seed in reference_seeds]
        metrics = {}
        for cell, groups in rows[0]["scores"].items():
            metrics[cell] = {}
            for name in groups:
                values = np.asarray([r["scores"][cell][name] for r in rows])
                sid = rng.integers(len(rows), size=(1800, len(rows), 1))
                sample = rng.integers(values.shape[1], size=(1800, 1, values.shape[1]))
                draws = values[sid, sample].mean(axis=(1, 2))
                data = dict(
                    accuracy=float(values.mean()),
                    interval_95=np.quantile(draws, (0.025, 0.975)).tolist(),
                )
                for other in ("add", "gated"):
                    if all((other, seed) in runs for seed in reference_seeds):
                        base = np.asarray(
                            [
                                runs[other, seed]["scores"][cell][name]
                                for seed in reference_seeds
                            ]
                        )
                        difference = values - base
                        d = difference[sid, sample].mean(axis=(1, 2))
                        data[f"versus_{other}"] = dict(
                            delta=float(difference.mean()),
                            interval_95=np.quantile(d, (0.025, 0.975)).tolist(),
                        )
                metrics[cell][name] = data
        result[method] = dict(
            bytes=rows[0]["bytes"], params=rows[0]["params"], scores=metrics
        )
    path.with_name(path.stem + "_summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--budget", type=int, default=3984)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--train", type=int, default=1536)
    parser.add_argument("--valid", type=int, default=96)
    parser.add_argument("--test", type=int, default=384)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--output", type=Path, default=Path("results/rebinding/mqar.json")
    )
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
    else:
        run(args)
        summarize(args.output)


if __name__ == "__main__":
    main()
