"""Train the same Hamiltonian probe with MSE or direct routing-loss echo seeds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import PROFILES, training
from .echo_probe import DECAY, OUTPUTS, launch, plan, target_waves, port_powers
from .wave_cuda_general import CudaEngine
from .wave_echo_fast import backprop_gradient

SEEDS = (11, 31, 59, 71, 101)


def routing_loss(final, labels):
    ports = final[:, :, OUTPUTS].astype(float)
    powers = (ports * ports).sum(axis=1)
    total = powers.sum(axis=1, keepdims=True) + 0.0025
    logits = 12.0 * powers / total
    shifted = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(shifted)
    probability = ex / ex.sum(axis=1, keepdims=True)
    error = probability.copy()
    error[np.arange(len(labels)), labels] -= 1.0
    gradient_power = (
        12.0 / total * (error - (error * powers).sum(axis=1, keepdims=True) / total)
    )
    seed = np.zeros_like(final, dtype=float)
    seed[:, :, OUTPUTS] = 2.0 * ports * gradient_power[:, None, :]
    loss = float(-np.log(probability[np.arange(len(labels)), labels]).mean())
    # Each sample derivative is unaveraged; the wave engine averages batch gradients.
    return loss, seed


def run(engine, steps, count):
    gpu, cpu = plan(engine.field), plan()
    weights = {}
    report = {}
    for number in SEEDS:
        rng = np.random.default_rng(number)
        x, labels = training(79001 + number, 1280, "nominal")
        observed = launch(x)
        target = target_waves(labels)
        initial = rng.uniform(-0.48, 0.48, len(gpu.plan) // 8)
        batches = rng.integers(len(x), size=(steps, 48))
        rows = {}
        first = batches[0]
        forward = cpu.emit(observed[first], initial, DECAY)
        _, adjoint = routing_loss(forward, labels[first])
        seeded = gpu.gradient_seed(observed[first], adjoint, initial, DECAY, OUTPUTS)
        taped = backprop_gradient(
            cpu, observed[first], forward - 0.5 * adjoint, initial, DECAY, OUTPUTS
        )
        relative = float(np.linalg.norm(seeded - taped) / np.linalg.norm(taped))
        np.testing.assert_allclose(seeded, taped, atol=1e-6, rtol=3e-4)
        delta = np.zeros_like(initial)
        index = int(np.argmax(abs(taped)))
        delta[index] = 1e-5
        lo = routing_loss(
            cpu.emit(observed[first], initial - delta, DECAY), labels[first]
        )[0]
        hi = routing_loss(
            cpu.emit(observed[first], initial + delta, DECAY), labels[first]
        )[0]
        finite_error = abs((hi - lo) / (2e-5) - taped[index])
        assert finite_error < 1e-7, finite_error
        for mode in ("mse_echo", "route_echo", "route_backprop"):
            w = initial.copy()
            mean, variance = np.zeros_like(w), np.zeros_like(w)
            t0 = perf_counter()
            for tick, idx in enumerate(batches, 1):
                if mode == "mse_echo":
                    grad = gpu.gradient(observed[idx], target[idx], w, DECAY, OUTPUTS)
                else:
                    model = gpu if mode == "route_echo" else cpu
                    out = model.emit(observed[idx], w, DECAY)
                    _, gradient = routing_loss(out, labels[idx])
                    grad = (
                        gpu.gradient_seed(observed[idx], gradient, w, DECAY, OUTPUTS)
                        if mode == "route_echo"
                        else backprop_gradient(
                            cpu, observed[idx], out - 0.5 * gradient, w, DECAY, OUTPUTS
                        )
                    )
                mean = 0.9 * mean + 0.1 * grad
                variance = 0.98 * variance + 0.02 * grad**2
                w = np.clip(
                    w
                    - 0.024
                    * (mean / (1 - 0.9**tick))
                    / (np.sqrt(variance / (1 - 0.98**tick)) + 1e-8),
                    -1.3,
                    1.3,
                )
            rows[mode] = dict(train_seconds=perf_counter() - t0)
            weights[f"{number}_{mode}"] = w
            for condition in ("nominal", "phase"):
                query, truth = training(90173 + number, count, condition)
                p = port_powers(gpu, w, query)
                assessment = routing_loss(gpu.emit(launch(query), w, DECAY), truth)[0]
                rows[mode][condition] = dict(
                    accuracy=float((p.argmax(axis=1) == truth).mean()), loss=assessment
                )
        for condition in ("nominal", "phase"):
            query, truth = training(90173 + number, count, condition)
            rows.setdefault("matched", {})[condition] = dict(
                accuracy=float(
                    ((abs(query @ PROFILES.T) ** 2).argmax(axis=1) == truth).mean()
                )
            )
        drift = float(
            abs(
                weights[f"{number}_route_echo"] - weights[f"{number}_route_backprop"]
            ).max()
        )
        report[str(number)] = dict(
            seeded_gradient_relative=relative,
            finite_difference_absolute=float(finite_error),
            route_training_max_weight_difference=drift,
            models=rows,
        )
        print(
            number,
            relative,
            {n: round(r["phase"]["accuracy"], 4) for n, r in rows.items()},
            flush=True,
        )
    return report, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--holdout", type=int, default=768)
    parser.add_argument("--arch", default="sm_61")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.steps, args.holdout) < 1:
        parser.error("positive step and holdout counts required")
    engine = CudaEngine(".build", arch=args.arch)
    try:
        rows, weights = run(engine, args.steps, args.holdout)
    finally:
        engine.close()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "training.json").write_text(
        json.dumps(dict(steps=args.steps, holdout=args.holdout, seeds=rows), indent=2)
        + "\n"
    )
    np.savez_compressed(args.output / "probes.npz", **weights)


if __name__ == "__main__":
    main()
