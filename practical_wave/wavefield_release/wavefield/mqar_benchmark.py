"""Train matrix-state reference layers on the pinned Zoology MQAR distribution."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .mqar_data import LENGTH, REVISION, VOCAB, mqar
from .sequence_memory import METHODS, SequenceMemory

PAIRS = (8, 16, 32)


@torch.no_grad()
def evaluate(model, samples, batch, *, packed=True):
    x, y = samples
    result = []
    for tokens, targets in zip(x.split(batch), y.split(batch)):
        mask = targets != -100
        out, _, _ = model(tokens, score_mask=mask, mqar_packed=packed)
        result.append(
            (out.argmax(-1) == targets[mask]).reshape(len(tokens), -1).cpu().numpy()
        )
    return np.concatenate(result)


def fit(model, train, validation, args, seed):
    packed = not getattr(args, "full_solve", False)
    groups = tuple(train)
    rng = torch.Generator(device=args.device).manual_seed(seed + 20)
    adam = torch.optim.AdamW(model.parameters(), lr=0.004)
    selected = None
    log = []
    start = perf_counter()
    for step in range(args.steps):
        x, y = train[groups[step % len(groups)]]
        ix = torch.randint(len(x), (args.batch,), device=x.device, generator=rng)
        tokens, targets = x[ix], y[ix]
        mask = targets != -100
        adam.zero_grad(set_to_none=True)
        logits, _, _ = model(tokens, score_mask=mask, mqar_packed=packed)
        loss = F.cross_entropy(logits, targets[mask])
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 3.0, error_if_nonfinite=True
        )
        adam.step()
        if (step + 1) % max(1, args.steps // 3) == 0 or (step + 1) == args.steps:
            accuracy = {
                p: float(evaluate(model, dataset, args.batch, packed=packed).mean())
                for p, dataset in validation.items()
            }
            log.append(
                dict(
                    step=step + 1,
                    loss=float(loss.detach()),
                    gradient=float(gradient),
                    validation=accuracy,
                )
            )
            average = np.mean(list(accuracy.values()))
            if selected is None or average > selected[0]:
                selected = (
                    average,
                    {k: v.detach().clone() for k, v in model.state_dict().items()},
                )
    model.load_state_dict(selected[1])
    return dict(validation=log, seconds=perf_counter() - start)


def run(args, factory=SequenceMemory):
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("the benchmark requires CUDA")
    torch.cuda.set_device(device)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        device=torch.cuda.get_device_name(device),
        generator_revision=REVISION,
        length=LENGTH,
        key_input=args.key_input,
        vocabulary=VOCAB,
        steps=args.steps,
        batch=args.batch,
        training_per_load=args.train,
        test_per_load=args.test,
        rows=[],
    )

    completed = set()
    if getattr(args, "resume", False) and (args.output / "standard.json").exists():
        recorded = json.loads((args.output / "standard.json").read_text())
        if any(
            recorded.get(key) != value
            for key, value in metadata.items()
            if key != "rows"
        ):
            raise ValueError("checkpoint protocol differs from arguments")
        metadata["rows"] = recorded["rows"]
        completed = {(r["method"], r["budget"], r["seed"]) for r in recorded["rows"]}

    def datasets(size, seed):
        return {
            p: tuple(t.to(device) for t in mqar(size, p, seed + 9 * p)) for p in PAIRS
        }

    train = datasets(args.train, 92011)
    valid = datasets(args.valid, 53021)
    test = datasets(args.test, 84011)
    for budget in args.budgets:
        for method in args.methods:
            for seed in args.seeds:
                if (method, budget, seed) in completed:
                    continue
                torch.manual_seed(seed)
                model = factory(VOCAB, budget, method, key_input=args.key_input).to(
                    device
                )
                fit_result = fit(model, train, valid, args, seed)
                results = {}
                for pairs, data in test.items():
                    correct = evaluate(
                        model,
                        data,
                        args.batch,
                        packed=not getattr(args, "full_solve", False),
                    )
                    results[str(pairs)] = dict(
                        accuracy=float(correct.mean()),
                        per_sequence=correct.mean(1).tolist(),
                    )
                row = dict(
                    method=method,
                    seed=seed,
                    budget=budget,
                    state_bytes=model.state_bytes,
                    params=sum(p.numel() for p in model.parameters()),
                    results=results,
                    training=fit_result,
                    solver="full" if getattr(args, "full_solve", False) else "packed",
                )
                metadata["rows"].append(row)
                if args.checkpoints:
                    torch.save(
                        dict(
                            method=method,
                            budget=budget,
                            key_input=args.key_input,
                            weights=model.state_dict(),
                        ),
                        args.output / f"{method}_{budget}_{seed}.pt",
                    )
                staged = args.output / ".standard.pending.json"
                staged.write_text(json.dumps(metadata, indent=2) + "\n")
                staged.replace(args.output / "standard.json")
                print(
                    budget,
                    method,
                    seed,
                    {p: round(r["accuracy"], 4) for p, r in results.items()},
                    round(fit_result["seconds"], 2),
                    flush=True,
                )
    return metadata


def paired_delta(report, candidate="phase", baseline="delta"):
    index = {(r["method"], r["budget"], r["seed"]): r for r in report["rows"]}
    budgets = sorted({r["budget"] for r in report["rows"]})
    seeds = sorted({r["seed"] for r in report["rows"]})
    rng = np.random.default_rng(7241)
    results = {}
    for a in budgets:
        for b in budgets:
            if not all(
                (candidate, a, s) in index and (baseline, b, s) in index for s in seeds
            ):
                continue
            for n in map(str, PAIRS):
                values = np.array(
                    [
                        np.array(index[candidate, a, s]["results"][n]["per_sequence"])
                        - np.array(index[baseline, b, s]["results"][n]["per_sequence"])
                        for s in seeds
                    ]
                )
                draws = [
                    values[
                        np.ix_(
                            rng.integers(len(seeds), size=len(seeds)),
                            rng.integers(values.shape[1], size=values.shape[1]),
                        )
                    ].mean()
                    for _ in range(2500)
                ]
                results[f"{a}:{b}:{n}"] = dict(
                    candidate_bytes=index[candidate, a, seeds[0]]["state_bytes"],
                    baseline_bytes=index[baseline, b, seeds[0]]["state_bytes"],
                    delta=float(values.mean()),
                    interval_95=np.quantile(draws, [0.025, 0.975]).tolist(),
                )
    return results


def extrapolate(args):
    """Evaluate the loaded checkpoints on 64 pairs and 256 tokens, without adaptation."""
    report = json.loads((args.output / "standard.json").read_text())
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("select a CUDA device")
    data = tuple(x.to(device) for x in mqar(args.test, 64, 921831, length=256))
    rows = []
    for row in report["rows"]:
        method, budget, seed = (row[k] for k in ("method", "budget", "seed"))
        checkpoint = torch.load(
            args.output / f"{method}_{budget}_{seed}.pt",
            map_location="cpu",
            weights_only=True,
        )
        model = SequenceMemory(
            VOCAB, budget, method, key_input=checkpoint["key_input"]
        ).to(device)
        model.load_state_dict(checkpoint["weights"])
        correct = evaluate(model, data, min(16, args.batch))
        rows.append(
            dict(
                method=method,
                budget=budget,
                seed=seed,
                state_bytes=row["state_bytes"],
                accuracy=float(correct.mean()),
                per_sequence=correct.mean(1).tolist(),
            )
        )
    destination = args.output / "extrapolation.json"
    destination.write_text(
        json.dumps(dict(length=256, pairs=64, test=args.test, rows=rows), indent=2)
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--budgets", nargs="+", type=int, default=(1024, 2048, 4096))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 61, 91))
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--train", type=int, default=4096)
    parser.add_argument("--valid", type=int, default=128)
    parser.add_argument("--key-input", type=int, default=64)
    parser.add_argument("--test", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path("results/mqar"))
    parser.add_argument("--checkpoints", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full-solve", action="store_true")
    parser.add_argument("--extrapolate", action="store_true")
    args = parser.parse_args()
    if (
        min(args.steps, args.batch, args.train, args.valid, args.test, args.key_input)
        < 1
    ):
        parser.error("counts must be positive")
    if args.extrapolate:
        extrapolate(args)
        return
    if args.summarize:
        report = json.loads((args.output / "standard.json").read_text())
    else:
        report = run(args)
    (args.output / "paired.json").write_text(
        json.dumps(paired_delta(report), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
