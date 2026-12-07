"""Speaker-disjoint real digit recognition with standard neural controls."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .recordings import log_filterbank, recordings
from .spatial import INPUTS, CLASSES, TICKS, SpatialField, load_field, plan, receive
from .wave_cuda_general import CudaEngine
from .wave_echo_fast import FastField


class LinearMixerField(SpatialField):
    """Small-signal approximation with undepleted fixed reference modes."""

    def mixed_wave(self, frames):
        bias = torch.full_like(frames[..., :1], 0.25)
        launched = torch.cat((0.42 * frames, bias), dim=-1)
        return (2.52 * 0.62) * F.linear(
            launched, self.weights.reshape(CLASSES, INPUTS + 1)
        )


class Recurrent(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.network = nn.GRU(INPUTS, width, batch_first=True)
        self.head = nn.Linear(width, CLASSES)

    def forward(self, x):
        sequence, _ = self.network(x)
        active = x.square().sum(-1) > 0.006
        pooled = (sequence * active.unsqueeze(-1)).sum(1) / active.sum(1).clamp(min=1)[
            :, None
        ]
        return self.head(pooled)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(INPUTS, 16)
        self.position = nn.Parameter(torch.randn(TICKS, 16) * 0.05)
        self.encoder = nn.TransformerEncoderLayer(
            16, 2, 32, dropout=0, batch_first=True
        )
        self.output = nn.Linear(16, CLASSES)

    def forward(self, x):
        active = x.square().sum(-1) > 0.006
        active[:, 0] = True
        z = self.encoder(self.input(x) + self.position, src_key_padding_mask=~active)
        return self.output((z * active.unsqueeze(-1)).sum(1) / active.sum(1)[:, None])


def predict(model, x, **options):
    result = model(x, **options)
    return result[0] if isinstance(result, tuple) else result


def evaluate(model, x, y, **options):
    with torch.no_grad():
        score = torch.cat([predict(model, batch, **options) for batch in x.split(64)])
    return float(F.cross_entropy(score, y)), (score.argmax(1) == y).numpy()


def fit(model, train, valid, *, epochs, size, rate, seed, options):
    x, y = train
    generator = torch.Generator().manual_seed(seed + 31)
    adam = torch.optim.Adam(model.parameters(), lr=rate)
    best = None
    start = perf_counter()
    trajectory = []
    for _ in range(epochs):
        for index in torch.randperm(len(x), generator=generator).split(size):
            adam.zero_grad(set_to_none=True)
            F.cross_entropy(predict(model, x[index], **options), y[index]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            adam.step()
            if isinstance(model, SpatialField):
                with torch.no_grad():
                    model.weights.clamp_(-1.35, 1.35)
        loss, correct = evaluate(model, *valid, **options)
        trajectory.append(float(correct.mean()))
        if best is None or (correct.mean(), -loss) > best[:2]:
            best = (
                correct.mean(),
                -loss,
                {k: v.detach().clone() for k, v in model.state_dict().items()},
            )
    model.load_state_dict(best[2])
    return dict(
        fit_seconds=perf_counter() - start,
        validation=float(best[0]),
        trajectory=trajectory,
        params=sum(p.numel() for p in model.parameters()),
    )


def bootstrap(rows, a, b, condition, seed=901, *, comparison=None):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for run in rows:
        left = np.array(run["models"][a][condition]["correct"])
        right = np.array(run["models"][b][comparison or condition]["correct"])
        groups[run["speaker"]].append(left.astype(float) - right)
    delta = np.array([np.mean(group, axis=0) for group in groups.values()])
    result = []
    for _ in range(2500):
        speakers = rng.integers(len(delta), size=len(delta))
        result.append(
            np.mean([rng.choice(delta[s], size=len(delta[s])).mean() for s in speakers])
        )
    return dict(
        delta=float(delta.mean()),
        interval_95=np.quantile(result, [0.025, 0.975]).tolist(),
    )


def run(archive, engine, args):
    data = recordings(archive)
    ids = sorted(data)
    samples = torch.from_numpy(np.stack([receive(data[key]) for key in ids]))
    labels = torch.tensor([key[1] for key in ids])
    speakers = sorted({key[0] for key in ids})
    requested = speakers if args.speakers is None else args.speakers
    if not set(requested) <= set(speakers):
        raise ValueError(f"available speakers: {speakers}")
    medium = plan(engine.field) if engine else plan()
    runs = []
    args.output.mkdir(parents=True, exist_ok=True)
    for speaker in requested:
        fit_ids = [
            i
            for i, (person, _, clip) in enumerate(ids)
            if person != speaker and clip >= 5
        ]
        if args.train_limit:
            rng = np.random.default_rng(100)
            fit_ids = sorted(
                rng.choice(fit_ids, min(args.train_limit, len(fit_ids)), replace=False)
            )
        val_ids = [
            i
            for i, (person, _, clip) in enumerate(ids)
            if person != speaker and clip < 5
        ]
        test_ids = [i for i, (person, _, _) in enumerate(ids) if person == speaker]
        train = samples[fit_ids], labels[fit_ids]
        valid = samples[val_ids], labels[val_ids]
        clean = samples[test_ids], labels[test_ids]
        rng = np.random.default_rng(28499)
        noisy = []
        for i in test_ids:
            wave = data[ids[i]]
            noise = rng.normal(
                0, np.sqrt(np.mean(wave**2)) * (10 ** (-10 / 20)), len(wave)
            )
            noisy.append(receive(wave + noise))
        stressed = torch.from_numpy(np.stack(noisy)), labels[test_ids]
        for seed in args.seeds:
            row = dict(speaker=speaker, seed=seed, models={})
            models = (
                (("linear_mixer", lambda: LinearMixerField(medium), 0.009),)
                if args.linear_reference
                else (
                    ("field", lambda: SpatialField(medium), 0.009),
                    ("gru_small", lambda: Recurrent(2), 0.01),
                    ("gru", lambda: Recurrent(16), 0.006),
                    ("transformer", Encoder, 0.003),
                )
            )
            for name, factory, rate in models:
                torch.manual_seed(seed)
                model = factory()
                info = fit(
                    model,
                    train,
                    valid,
                    epochs=args.epochs,
                    size=args.batch,
                    rate=rate,
                    seed=seed,
                    options={},
                )
                results = [("clean", clean, {}), ("noise_10db", stressed, {})]
                if name == "field":
                    results.extend(
                        (f"without_{part}", clean, {part: False})
                        for part in ("mixing", "bistable", "plastic", "delay")
                    )
                    np.savez_compressed(
                        args.output / f"field_{speaker}_{seed}.npz",
                        weights=model.weights.detach().numpy(),
                        distance=model.distance,
                    )
                for case, pair, options in results:
                    loss, correct = evaluate(model, *pair, **options)
                    info[case] = dict(
                        accuracy=float(correct.mean()),
                        loss=loss,
                        correct=correct.astype(int).tolist(),
                    )
                model.eval()
                sample = clean[0][:16]
                with torch.no_grad():
                    predict(model, sample)
                    start = perf_counter()
                    for _ in range(3):
                        predict(model, sample)
                info["eval_ms_per_clip_batch16"] = (perf_counter() - start) * 1000 / 48
                row["models"][name] = info
                print(speaker, seed, name, info["clean"]["accuracy"], flush=True)
            runs.append(row)
            if not args.linear_reference:
                (args.output / "runs.json").write_text(json.dumps(runs))
    return dict(
        backend="cuda_echo" if engine else "cpu_taped_backprop",
        seeds=args.seeds,
        speakers=requested,
        epochs=args.epochs,
        batch=args.batch,
        train_limit=args.train_limit,
        corpus_clips=len(ids),
        runs=runs,
        paired={
            base: {
                cond: bootstrap(runs, "field", base, cond)
                for cond in ("clean", "noise_10db")
            }
            for base in (
                () if args.linear_reference else ("gru_small", "gru", "transformer")
            )
        },
    )


def calibrate_pump(archive, args):
    """Tune the local oscillator relaxation while retaining both attractors."""
    data = recordings(archive)
    ids = sorted(data)
    samples = torch.from_numpy(np.stack([receive(data[k]) for k in ids]))
    labels = torch.tensor([k[1] for k in ids])
    rows = []
    strengths = (0.125, 0.25, 0.5, 1.0)
    for speaker in args.speakers or sorted({k[0] for k in ids}):
        train_val = [
            i for i, (name, _, index) in enumerate(ids) if name != speaker and index < 5
        ]
        test = [i for i, (name, _, _) in enumerate(ids) if name == speaker]
        valid = samples[train_val], labels[train_val]
        clean = samples[test], labels[test]
        generator = np.random.default_rng(28499)
        copies = []
        for i in test:
            original = data[ids[i]]
            std = np.sqrt(np.mean(original**2)) * (10 ** (-10 / 20))
            copies.append(receive(original + generator.normal(0, std, len(original))))
        noisy = torch.from_numpy(np.stack(copies)), labels[test]
        for seed in args.seeds:
            checkpoint = args.output / f"field_{speaker}_{seed}.npz"
            field = load_field(checkpoint)
            with torch.no_grad():
                waves = torch.cat(
                    [field.mixed_wave(chunk) for chunk in valid[0].split(64)]
                )
            validation = {}
            for pump in strengths:
                field.pump = pump
                loss, correct = evaluate(field.receive_wave, waves, valid[1])
                validation[pump] = dict(loss=loss, accuracy=float(correct.mean()))
            field.pump = max(
                strengths,
                key=lambda p: (validation[p]["accuracy"], -validation[p]["loss"]),
            )
            info = dict(pump=field.pump, validation=validation)
            for condition, task in (("clean", clean), ("noise_10db", noisy)):
                loss, correct = evaluate(field, *task)
                info[condition] = dict(
                    loss=loss,
                    accuracy=float(correct.mean()),
                    correct=correct.astype(int).tolist(),
                )
            rows.append(
                dict(speaker=speaker, seed=seed, models={"field_calibrated": info})
            )
            np.savez_compressed(
                args.output / f"calibrated_{speaker}_{seed}.npz",
                weights=field.weights.detach().numpy(),
                distance=field.distance,
                pump=field.pump,
            )
            print(speaker, seed, field.pump, info["clean"]["accuracy"], flush=True)
    return dict(strengths=strengths, runs=rows)


def digital_reference(archive, args):
    """A conventional audio network with the established log-filterbank frontend."""
    data = recordings(archive)
    ids = sorted(data)
    samples = torch.tensor(
        np.stack([log_filterbank(data[key][:6080]) for key in ids]), dtype=torch.float32
    )
    labels = torch.tensor([key[1] for key in ids])
    results = []
    for speaker in args.speakers or sorted({key[0] for key in ids}):
        fit_ids = [
            i
            for i, (person, _, clip) in enumerate(ids)
            if person != speaker and clip >= 5
        ]
        val_ids = [
            i
            for i, (person, _, clip) in enumerate(ids)
            if person != speaker and clip < 5
        ]
        test_ids = [i for i, (person, _, _) in enumerate(ids) if person == speaker]
        center = samples[fit_ids].mean(0)
        scale = samples[fit_ids].std(0).clamp(min=0.15)
        x = (samples - center) / scale
        rng = np.random.default_rng(28499)
        stressed = []
        for i in test_ids:
            wave = data[ids[i]]
            noise = rng.normal(
                0, np.sqrt(np.mean(wave**2)) * (10 ** (-10 / 20)), len(wave)
            )
            stressed.append(log_filterbank((wave + noise)[:6080]))
        noisy = (torch.tensor(np.stack(stressed), dtype=torch.float32) - center) / scale
        for seed in args.seeds:
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(x.shape[1], 64), nn.GELU(), nn.Linear(64, CLASSES)
            )
            info = fit(
                model,
                (x[fit_ids], labels[fit_ids]),
                (x[val_ids], labels[val_ids]),
                epochs=args.epochs,
                size=args.batch,
                rate=0.002,
                seed=seed,
                options={},
            )
            model.eval()
            for condition, features in (("clean", x[test_ids]), ("noise_10db", noisy)):
                loss, correct = evaluate(model, features, labels[test_ids])
                info[condition] = dict(
                    accuracy=float(correct.mean()),
                    loss=loss,
                    correct=correct.astype(int).tolist(),
                )
            results.append(
                dict(seed=seed, speaker=speaker, models={"digital_mlp": info})
            )
            print(speaker, seed, "digital_mlp", info["clean"]["accuracy"], flush=True)
    return dict(epochs=args.epochs, batch=args.batch, runs=results)


def compare_solvers(archive, checkpoint, speaker):
    """Test the shorter numerical integration against a finer discretization."""
    data = recordings(archive)
    ids = sorted(key for key in data if key[0] == speaker)
    if not ids:
        raise ValueError("speaker has no recordings")
    x = torch.from_numpy(np.stack([receive(data[key]) for key in ids]))
    y = np.array([key[1] for key in ids])
    field = load_field(checkpoint)
    scores = {}
    timings = {}
    with torch.no_grad():
        for name, medium in (
            ("compact_4", plan()),
            ("general_4", plan(FastField)),
            ("general_28", plan(FastField, steps=28)),
        ):
            field.medium = medium
            predict(field, x[:16])
            scores[name] = torch.cat(
                [predict(field, part) for part in x.split(16)]
            ).numpy()
            start = perf_counter()
            for _ in range(12):
                predict(field, x[:16])
            timings[name] = 1000 * (perf_counter() - start) / (12 * 16)
    fine, fast = scores["general_28"], scores["compact_4"]
    np.testing.assert_allclose(fast, scores["general_4"], rtol=3e-6, atol=1e-6)
    return dict(
        speaker=speaker,
        clips=len(x),
        checkpoint=checkpoint.name,
        trainable_conductances=len(field.weights),
        dynamic_state_floats=sum(v.numel() for v in vars(field.empty(1)).values()),
        accuracy={k: float((s.argmax(1) == y).mean()) for k, s in scores.items()},
        classification_agreement=float((fast.argmax(1) == fine.argmax(1)).mean()),
        relative_l2_energy=float(np.linalg.norm(fast - fine) / np.linalg.norm(fine)),
        cpu_ms_per_clip_batch16=timings,
    )


def summarize(output):
    """Join paired seed/speaker runs and measure sample-level differences."""
    joined = {}
    for path in (
        "benchmark.json",
        "linear_reference.json",
        "calibrated.json",
        "digital_reference.json",
    ):
        data = json.loads((output / path).read_text())
        for row in data["runs"]:
            key = row["speaker"], row["seed"]
            bucket = joined.setdefault(
                key, dict(speaker=key[0], seed=key[1], models={})
            )
            bucket["models"].update(row["models"])
    rows = [joined[key] for key in sorted(joined)]
    models = (
        "field",
        "field_calibrated",
        "linear_mixer",
        "gru_small",
        "gru",
        "transformer",
        "digital_mlp",
    )
    conditions = ("clean", "noise_10db")

    def averages(subset):
        return {
            name: {
                condition: float(
                    np.mean([r["models"][name][condition]["accuracy"] for r in subset])
                )
                for condition in conditions
            }
            for name in models
        }

    return dict(
        folds=len({row["speaker"] for row in rows}),
        fits=len(rows),
        models=averages(rows),
        excluding_pilot_jackson=averages(
            [r for r in rows if r["speaker"] != "jackson"]
        ),
        field_minus_reference={
            name: {
                condition: bootstrap(rows, "field", name, condition)
                for condition in conditions
            }
            for name in models
            if name != "field"
        },
        field_minus_cut={
            mechanism: bootstrap(
                rows, "field", "field", "clean", comparison=f"without_{mechanism}"
            )
            for mechanism in ("delay", "bistable", "plastic", "mixing")
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".data/fsdd.tar.gz"))
    parser.add_argument("--output", type=Path, default=Path("results/spatial"))
    parser.add_argument("--arch", default="sm_61")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--speakers", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 61])
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--solver-check", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--digital-reference", action="store_true")
    parser.add_argument("--calibrate-pump", action="store_true")
    parser.add_argument("--linear-reference", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.train_limit < 0:
        parser.error(
            "epochs and batch must be positive; train-limit must be nonnegative"
        )
    torch.set_num_threads(1)
    if args.summarize:
        report = summarize(args.output)
        (args.output / "comparison.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        return
    if args.calibrate_pump:
        result = calibrate_pump(args.archive, args)
        (args.output / "calibrated.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        return
    if args.digital_reference:
        if args.train_limit:
            parser.error("the digital reference requires the full training split")
        result = digital_reference(args.archive, args)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "digital_reference.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        return
    if args.solver_check:
        if args.speakers is None or len(args.speakers) != 1:
            parser.error("--solver-check requires exactly one --speakers entry")
        result = compare_solvers(args.archive, args.solver_check, args.speakers[0])
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "solver.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    engine = (
        None if args.cpu or args.linear_reference else CudaEngine(".build", args.arch)
    )
    try:
        report = run(args.archive, engine, args)
        filename = (
            "linear_reference.json" if args.linear_reference else "benchmark.json"
        )
        if args.linear_reference:
            report["backend"] = "linear_backprop"
        (args.output / filename).write_text(json.dumps(report, indent=2) + "\n")
    finally:
        if engine:
            engine.close()


if __name__ == "__main__":
    main()
