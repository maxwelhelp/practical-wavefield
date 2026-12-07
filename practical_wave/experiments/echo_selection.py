"""Train the two-hop Hamiltonian probe on temporal context and audit CUDA echo."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from field.wave_cuda_general import CudaEngine
from field.wave_echo_fast import backprop_gradient
from ..core.echo_probe import (
    DECAY,
    OUTPUTS,
    PAIRS,
    fit_echo,
    launch,
    plan,
    port_powers,
    target_waves,
)
from .content_routing import PROFILES

SEEDS = (11, 31, 59)


def training_waveforms(seed, count, stress=False):
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.arange(count) % 4)
    wave = PROFILES[labels].astype(complex)
    overlap = rng.random(count) < 0.22
    wave[overlap] += (0.52j if not stress else 0.75j) * PROFILES[labels[overlap] ^ 1]
    wave *= np.exp(1j * rng.uniform(-np.pi, np.pi, count))[:, None]
    jitter = (
        rng.uniform(-0.24, 0.24, count) if stress else rng.uniform(-0.06, 0.06, count)
    )
    wave *= np.exp(1j * jitter[:, None] * (np.arange(8) - 3.5))
    wave += (0.19 if stress else 0.09) * (
        rng.standard_normal(wave.shape) + 1j * rng.standard_normal(wave.shape)
    )
    wave *= np.sqrt(8) / np.linalg.norm(wave, axis=1, keepdims=True)
    return wave, labels


def variants(steps, count, engine):
    gpu = plan(engine.field)
    cpu = plan()
    result = {}
    tensors = {}
    for seed in SEEDS:
        train, train_labels = training_waveforms(79001 + seed, 1024)
        hold, l_hold = training_waveforms(87001 + seed, count)
        shifted, l_shifted = training_waveforms(97301 + seed, count, True)
        x, y = launch(train), target_waves(train_labels)
        rng = np.random.default_rng(seed)
        weights = rng.uniform(-0.48, 0.48, len(gpu.plan) // 8)
        batches = rng.integers(len(train), size=(steps, 48))
        samples = batches[0]
        gpu_grad = gpu.gradient(x[samples], y[samples], weights, DECAY, OUTPUTS)
        cpu_grad = backprop_gradient(
            cpu, x[samples], y[samples], weights, DECAY, OUTPUTS
        )
        gradient_error = np.linalg.norm(gpu_grad - cpu_grad) / max(
            1e-15, np.linalg.norm(cpu_grad)
        )
        np.testing.assert_allclose(gpu_grad, cpu_grad, rtol=2e-4, atol=5e-8)
        forward_max = float(
            abs(
                gpu.emit(x[samples], weights, DECAY)
                - cpu.emit(x[samples], weights, DECAY)
            ).max()
        )
        times = {}
        tuned = {}
        for method, freeze in (
            ("cuda_echo", False),
            ("backprop", False),
            ("cuda_echo_frozen_hidden", True),
        ):
            start = perf_counter()
            tuned[method] = fit_echo(
                gpu,
                cpu,
                weights,
                x,
                y,
                batches,
                method="cuda_echo" if freeze else method,
                freeze_hidden=freeze,
            )
            times[method] = perf_counter() - start
        max_weight_difference = float(abs(tuned["cuda_echo"] - tuned["backprop"]).max())
        tuned["untrained"] = weights
        out = {}
        for method, w in tuned.items():
            scores = port_powers(gpu, w, hold)
            other = port_powers(gpu, w, shifted)
            w_hidden = w.copy()
            w_hidden[: len(PAIRS)] = 0
            mute = port_powers(gpu, w_hidden, hold)
            out[method] = dict(
                held_out_accuracy=float((scores.argmax(axis=1) == l_hold).mean()),
                shifted_accuracy=float((other.argmax(axis=1) == l_shifted).mean()),
                held_out_mean_true_port_power=float(
                    scores[np.arange(count), l_hold].mean()
                ),
                mean_port_power_hidden_muted=float(mute.mean()),
                fit_seconds=times.get(method),
            )
            tensors[f"{seed}_{method}"] = w

        def fixed(z):
            return abs(z @ PROFILES.T) ** 2 / 64

        out["fixed_matched"] = dict(
            held_out_accuracy=float((fixed(hold).argmax(axis=1) == l_hold).mean()),
            shifted_accuracy=float((fixed(shifted).argmax(axis=1) == l_shifted).mean()),
        )
        result[str(seed)] = dict(
            gradient_relative_error=float(gradient_error),
            hidden_gradient_norm=float(np.linalg.norm(gpu_grad[: len(PAIRS)])),
            forward_max_difference=forward_max,
            trained_max_weight_difference=max_weight_difference,
            comparisons=out,
        )
        print(
            seed,
            gradient_error,
            {
                k: (round(v["held_out_accuracy"], 3), round(v["shifted_accuracy"], 3))
                for k, v in out.items()
            },
            flush=True,
        )
    return result, tensors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--examples", type=int, default=768)
    p.add_argument(
        "--output", type=Path, default=Path("practical_wave/results/final/echo.json")
    )
    p.add_argument(
        "--build", type=Path, default=Path("practical_wave/results/audit_build")
    )
    args = p.parse_args()
    if min(args.steps, args.examples) < 1:
        p.error("step and test counts must be positive")
    with_engine = CudaEngine(args.build)
    try:
        rows, tensors = variants(args.steps, args.examples, with_engine)
    finally:
        with_engine.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(steps=args.steps, test_count=args.examples, rows=rows), indent=2
        )
        + "\n"
    )
    np.savez_compressed(args.output.with_suffix(".npz"), **tensors)
    print(args.output)


if __name__ == "__main__":
    main()
