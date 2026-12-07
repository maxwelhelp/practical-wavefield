"""GPU-only receiver benchmark under phase ablation, noise, multipath and clock drift."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .receiver import (
    ComplexFIR,
    Correlation,
    SAMPLES,
    WaveReceiver,
    WeightedGCC,
    delay_phase,
    freqs,
)

DELAY_GRID = {
    "two_sensors": (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
    "echo": (5.0, 7.5, 10.0, 12.5, 15.0),
}
CONDITIONS = {
    "clean": (None, "ordinary"),
    "20db": (20, "ordinary"),
    "10db": (10, "ordinary"),
    "0db": (0, "ordinary"),
    "-5db": (-5, "ordinary"),
    "-10db": (-10, "ordinary"),
    "jam0": (0, "jam"),
    "new_jam0": (0, "new_jam"),
    "drift0": (0, "drift"),
    "multipath0": (0, "multipath"),
    "phase_scrambled": (None, "scramble"),
}


def trials(generator, device, delays, count, task, snr, nuisance, *, labels=None):
    def uniform(shape):
        return torch.rand(shape, device=device, generator=generator)

    def normal(shape):
        return torch.randn(shape, device=device, generator=generator)

    angular = freqs(device)
    if labels is None:
        idx = torch.arange(count, device=device) % len(delays)
        idx = idx[torch.randperm(count, device=device, generator=generator)]
    else:
        idx = labels
    actual = delays[idx] + 0.3 * (uniform((count,)) - 0.5)
    center = 0.9 * (uniform((count, 1)) - 0.5)
    spread = 0.95 + 1.2 * uniform((count, 1))
    shaped = 0.18 + torch.exp(-0.5 * ((angular - center) / spread).square())
    packet = shaped * torch.polar(
        0.45 + uniform((count, SAMPLES)), 2 * torch.pi * uniform((count, SAMPLES))
    )
    # Common clock origin and gain vary independently of the true delay.
    packet = packet * delay_phase(42 * uniform((count,)), angular)
    packet = packet / packet.abs().square().mean(1, keepdim=True).sqrt()
    offset = 0.55 * normal((count,)) if nuisance == "drift" else 0.0
    target = delay_phase(actual + offset, angular)
    phase = torch.polar(
        torch.ones(count, 1, device=device), 2 * torch.pi * uniform((count, 1))
    )
    if task == "echo":
        another = 4 + 14 * uniform((count,))
        target = target * (0.56 + 0.44 * uniform((count, 1))) * phase
        leak = 0.14 + 0.31 * uniform((count, 1))
        reflector = (0.08 + 0.22 * uniform((count, 1))) * delay_phase(another, angular)
        target = target + leak + reflector
    else:
        target = target * (0.70 + 0.6 * uniform((count, 1))) * phase
    if nuisance in ("jam", "new_jam", "train", "sweep_jam", "edge_jam"):
        # Delayed coherent interference in a band. Closed shift moves the band.
        if nuisance == "sweep_jam":
            interfere_center = 4.5 * (uniform((count, 1)) - 0.5)
        else:
            interfere_center = {"new_jam": -1.55, "edge_jam": -2.40}.get(nuisance, 1.5)
        center_jam = interfere_center + 0.25 * normal((count, 1))
        notch = torch.exp(-0.5 * ((angular[None] - center_jam) / 0.32).square())
        distance = torch.randint(
            1, len(delays), (count,), device=device, generator=generator
        )
        competing = delays[(idx + distance) % len(delays)]
        strength = 1.5 + 2 * uniform((count, 1))
        if nuisance == "train":
            strength = strength * (uniform((count, 1)) < 0.5)
        target = target + strength * notch * delay_phase(competing, angular)
    if nuisance == "multipath":
        distance = torch.randint(
            1, len(delays), (count,), device=device, generator=generator
        )
        competing = delays[(idx + distance) % len(delays)]
        target = target + (0.45 + 0.24 * uniform((count, 1))) * delay_phase(
            competing, angular
        )
    spec = torch.stack((packet, packet * target), dim=1)
    if nuisance == "scramble":
        rotation = torch.polar(
            torch.ones_like(packet.real), 2 * torch.pi * uniform(packet.shape)
        )
        spec[:, 1] *= rotation
    signal = torch.fft.ifft(spec, norm="ortho")
    if snr is not None:
        level = -7 + 21 * uniform((count, 1, 1)) if snr == "train" else snr
        power = signal.abs().square().mean(-1, keepdim=True)
        scale = (power * 10 ** (-level / 10) / 2).sqrt()
        noise = torch.complex(normal(signal.shape), normal(signal.shape))
        signal = signal + scale * noise
    signal /= signal.abs().square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-7)
    return signal, idx, actual


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def evaluate(model, data, grid, batch):
    wave, label, actual = data
    with torch.no_grad():
        predicted = torch.cat([model(x).argmax(1) for x in wave.split(batch)])
        absolute = (grid[predicted] - actual).abs()
        error = predicted != label
    return dict(
        accuracy=float((~error).float().mean()),
        mae=float(absolute.mean()),
        mae_p90=float(absolute.kthvalue(int(0.9 * len(absolute))).values),
        correct=(~error).int().cpu().tolist(),
    )


def fit(model, grid, task, seed, steps, batch, device):
    train = generator(device, seed + 861)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.022)
    log = []
    start = perf_counter()
    for tick in range(1, steps + 1):
        wave, y, _ = trials(train, device, grid, batch, task, "train", "train")
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(wave), y)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(
            model.parameters(), 5.0, error_if_nonfinite=True
        )
        optimizer.step()
        if tick in (1, steps // 2, steps):
            log.append(
                dict(step=tick, loss=float(loss.detach()), gradient_norm=float(norm))
            )
    torch.cuda.synchronize(device)
    return dict(loss=log, seconds=perf_counter() - start)


def benchmark_time(model, wave):
    with torch.no_grad():
        for _ in range(10):
            model(wave)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(7):
            begin.record()
            for _ in range(30):
                model(wave)
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end) / 30)
    return dict(
        batch=len(wave), us_per_frame=1e3 * float(np.median(samples)) / len(wave)
    )


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("select a CUDA device")
    torch.cuda.set_device(device)
    report = dict(
        device=torch.cuda.get_device_name(device),
        mode="complex64",
        batch=args.batch,
        steps=args.steps,
        test_cases=args.test_cases,
        seeds=args.seeds,
        tasks={},
    )
    for task in args.tasks:
        delays = DELAY_GRID[task]
        grid = torch.tensor(delays, device=device)
        sets = {
            name: trials(
                generator(device, 84091),
                device,
                grid,
                args.test_cases,
                task,
                snr,
                nuisance,
            )
            for name, (snr, nuisance) in CONDITIONS.items()
        }
        fixed = {}
        for name, model in (
            ("gcc", Correlation(delays, phat=False)),
            ("gcc_phat", Correlation(delays, phat=True)),
            ("phase_fixed", WaveReceiver(delays)),
        ):
            model = model.to(device)
            fixed[name] = dict(
                cases={
                    key: evaluate(model, data, grid, args.batch)
                    for key, data in sets.items()
                },
                timing={
                    i: benchmark_time(model, sets["0db"][0][:i])
                    for i in (1, args.batch)
                },
            )
        rows = {}
        for seed in args.seeds:
            torch.manual_seed(seed)
            reference = WaveReceiver(delays)
            budget = sum(p.numel() for p in reference.parameters())
            row = {}
            models = (
                ("phase", reference),
                ("power", WaveReceiver(delays, phase=False)),
                ("gcc_learned", WeightedGCC(delays)),
                (
                    "complex_fir",
                    ComplexFIR(
                        len(delays),
                        7 if task == "two_sensors" else 13,
                        budget,
                        alignment=int(delays[len(delays) // 2]),
                    ),
                ),
            )
            for name, model in models:
                if name not in args.trained_models:
                    continue
                model = model.to(device)
                train = fit(model, grid, task, seed, args.steps, args.batch, device)
                cases = {
                    key: evaluate(model, values, grid, args.batch)
                    for key, values in sets.items()
                }
                row[name] = dict(
                    params=sum(p.numel() for p in model.parameters()),
                    train=train,
                    cases=cases,
                    timing={
                        i: benchmark_time(model, sets["0db"][0][:i])
                        for i in (1, args.batch)
                    },
                )
                if name == "phase":
                    torch.save(
                        dict(delays=delays, weights=model.state_dict()),
                        args.output / f"{task}_{seed}.pt",
                    )
                print(
                    task,
                    seed,
                    name,
                    {
                        c: round(cases[c]["accuracy"], 3)
                        for c in ("clean", "0db", "jam0", "phase_scrambled")
                    },
                    flush=True,
                )
            rows[str(seed)] = row
        report["tasks"][task] = dict(delays=delays, fixed=fixed, trained=rows)
    return report


def paired_summary(report):
    """Resample common test frames and paired training seeds."""
    result = {}
    rng = np.random.default_rng(8367)
    for name, task in report["tasks"].items():
        cases = tuple(task["fixed"]["gcc"]["cases"])
        seeds = tuple(task["trained"].values())
        models = {key: [row["cases"]] for key, row in task["fixed"].items()}
        for key in seeds[0]:
            models[key] = [row[key]["cases"] for row in seeds]
        rows = {
            method: {
                case: {
                    metric: float(np.mean([row[case][metric] for row in fitted]))
                    for metric in ("accuracy", "mae", "mae_p90")
                }
                for case in cases
            }
            for method, fitted in models.items()
        }
        intervals = {}
        for other in ("power", "gcc", "gcc_learned"):
            intervals[other] = {}
            for case in cases:
                delta = np.array(
                    [p[case]["correct"] for p in models["phase"]], dtype=float
                ) - np.array([q[case]["correct"] for q in models[other]])
                samples = []
                for _ in range(2000):
                    selected_seeds = rng.integers(len(delta), size=len(delta))
                    selected_inputs = rng.integers(delta.shape[1], size=delta.shape[1])
                    samples.append(
                        delta[np.ix_(selected_seeds, selected_inputs)].mean()
                    )
                intervals[other][case] = dict(
                    gain=float(delta.mean()),
                    interval_95=np.quantile(samples, [0.025, 0.975]).tolist(),
                )
        result[name] = dict(rows=rows, intervals=intervals)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--steps", type=int, default=400)
    cli.add_argument("--batch", type=int, default=48)
    cli.add_argument("--test-cases", type=int, default=1024)
    cli.add_argument("--seeds", nargs="+", type=int, default=(17, 61, 91))
    cli.add_argument(
        "--tasks", nargs="+", choices=DELAY_GRID, default=tuple(DELAY_GRID)
    )
    cli.add_argument("--output", type=Path, default=Path("results/receiver"))
    cli.add_argument("--summarize", action="store_true")
    cli.add_argument(
        "--trained-models",
        nargs="+",
        choices=("phase", "power", "gcc_learned", "complex_fir"),
        default=("phase", "power", "gcc_learned", "complex_fir"),
    )
    args = cli.parse_args()
    if min(args.steps, args.batch) < 1 or args.test_cases < max(2, args.batch):
        cli.error("positive batch and steps required; test-cases must cover a batch")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        recorded = json.loads((args.output / "gpu.json").read_text())
        summary = paired_summary(recorded)
        (args.output / "comparison.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        return
    report = run(args)
    (args.output / "gpu.json").write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
