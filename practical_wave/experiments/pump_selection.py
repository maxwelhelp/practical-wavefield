"""Compare shared pumping to digital selection with equal measured branch evidence."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..core.pump import PumpConfig, settle

KINDS = ("one", "two", "silence", "noise", "impulse", "switch")


def suite(width, seed, size):
    rng = np.random.default_rng(seed)
    observations = []
    targets = []
    kinds = []
    for kind in KINDS:
        obs = rng.uniform(0.005, 0.23, (size, width))
        truth = np.zeros((size, width), bool)
        for i in range(size):
            main, other = rng.choice(width, 2, replace=False)
            if kind in ("one", "two", "impulse", "switch"):
                truth[i, main] = True
                obs[i, main] = rng.uniform(0.65, 0.96)
            if kind == "two":
                truth[i, other] = True
                obs[i, other] = obs[i, main] - rng.uniform(0, 0.095)
            if kind == "silence":
                obs[i, :] = 0.0
            elif kind == "noise":
                # Broadband noise and occasional stronger false evidence.
                obs[i, other] = rng.uniform(0.15, 0.47)
            elif kind == "impulse":
                obs[i, other] = rng.uniform(0.40, 0.66)
            elif kind == "switch":
                # Old branch contaminates first probes after a change.
                obs[i, other] = obs[i, main] - rng.uniform(0.08, 0.25)
            if kind == "one":
                obs[i, other] = rng.uniform(0.20, 0.43)
        observations.append(obs)
        targets.append(truth)
        kinds.extend([kind] * size)
    return np.concatenate(observations), np.concatenate(targets), np.asarray(kinds)


def choice(scores, name, peak_floor, parameter):
    peak = scores.max(axis=1, keepdims=True)
    if name == "top1":
        active = np.zeros_like(scores, dtype=bool)
        active[np.arange(len(scores)), scores.argmax(axis=1)] = True
    elif name == "margin":
        active = (peak - scores) <= parameter
    else:
        e = np.exp((scores - peak) / 0.12)
        active = e / e.sum(axis=1, keepdims=True) >= parameter
    return active & (peak >= peak_floor)


def pumped_choice(output, relative, absolute):
    return (output >= absolute) & (
        output >= relative * output.max(axis=1, keepdims=True)
    )


def classification(selected, target, kinds):
    right = selected & target
    error = selected ^ target
    false = selected & ~target
    return dict(
        exact_set=float((~error.any(axis=1)).mean()),
        mean_open=float(selected.sum(axis=1).mean()),
        true_recall=float(right.sum() / max(1, target.sum())),
        false_opens=int(false.sum()),
        by_case={
            k: dict(
                exact=float((~error[kinds == k].any(axis=1)).mean()),
                open=float(selected[kinds == k].sum(axis=1).mean()),
                missed_targets=int((target[kinds == k] & ~selected[kinds == k]).sum()),
                false_opens=int(false[kinds == k].sum()),
            )
            for k in KINDS
        },
    )


def select_configurations(width, sizes):
    scores, truth, kinds = suite(width, 16109, sizes)

    def loss(selection):
        return (float((selection ^ truth).sum()), float(selection.sum()))

    chosen = {}
    for method in ("top1", "margin", "softmax"):
        params = (
            [0]
            if method == "top1"
            else (
                [0.06, 0.10, 0.15, 0.20, 0.24]
                if method == "margin"
                else [0.15, 0.22, 0.28, 0.34, 0.44]
            )
        )
        trials = [
            (loss(choice(scores, method, floor, param)), floor, param)
            for floor in (0.25, 0.38, 0.48, 0.57, 0.62)
            for param in params
        ]
        _, floor, param = min(trials)
        chosen[method] = dict(floor=floor, parameter=param)
    for kind, saturations in (("shared", (0.0,)), ("local", (0.4, 0.8, 1.4))):
        best = None
        for sat in saturations:
            for injection in (0.20, 0.34, 0.46, 0.62, 0.86):
                # Same candidates at any branch count. Select only on validation.
                cfg = PumpConfig(injection, sat, 96)
                result, _ = settle(scores, cfg)
                for relative in (0.25, 0.45, 0.65, 0.82):
                    for absolute in (0.003, 0.008, 0.02, 0.05):
                        merit = loss(pumped_choice(result, relative, absolute))
                        if best is None or merit < best[0]:
                            best = (merit, cfg, relative, absolute)
        _, cfg, relative, absolute = best
        chosen[kind] = dict(pump=asdict(cfg), relative=relative, absolute=absolute)
    return chosen


def evaluate(width, sizes):
    settings = select_configurations(width, max(12, sizes // 3))
    scores, truth, kinds = suite(width, 314891, sizes)
    rows = {}
    for name, cfg in settings.items():
        if "pump" in cfg:
            method = PumpConfig(**cfg["pump"])
            begin = perf_counter()
            response, energy = settle(scores, method)
            selected = pumped_choice(response, cfg["relative"], cfg["absolute"])
            seconds = perf_counter() - begin
            after = response.sum(axis=1) + energy[:, 0] + energy[:, 2]
            before = energy[:, 1] + energy[:, 3]
            np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-12)
            work = dict(
                mode_integration_steps=method.steps * width * len(scores),
                reservoir_steps=method.steps * len(scores),
                mean_injected_energy=float(energy[:, 1].mean()),
                max_budget_error=float(abs(after - before).max()),
            )
        else:
            begin = perf_counter()
            selected = choice(scores, name, cfg["floor"], cfg["parameter"])
            seconds = perf_counter() - begin
            work = dict(modal_scores_examined=width * len(scores))
        rows[name] = classification(selected, truth, kinds) | dict(
            config=cfg, seconds=seconds, work=work
        )
    # A fixed equal-input scene, showing the role of local saturation and pump.
    overlaps = np.full((3, width), 0.03)
    overlaps[0, 0] = 0.91
    overlaps[0, 1] = 0.38
    overlaps[1, :2] = [0.82, 0.80]
    sweep = {}
    for sat in (0.0, 0.8):
        pts = []
        for power in (0.0, 0.10, 0.20, 0.34, 0.46, 0.62, 0.86, 1.20):
            output, _ = settle(overlaps, PumpConfig(power, sat, 224))
            open_ = pumped_choice(output, 0.40, 0.008)
            pts.append(
                dict(
                    injection=power,
                    open=open_.sum(axis=1).tolist(),
                    intensities=output[:, :2].tolist(),
                )
            )
        sweep[str(sat)] = pts
    settling = {}
    for saturation in (0.0, 0.8):
        settling[str(saturation)] = []
        for steps in (12, 24, 48, 96, 224, 4096):
            response, _ = settle(overlaps, PumpConfig(0.34, saturation, steps))
            settling[str(saturation)].append(
                dict(
                    steps=steps,
                    open=pumped_choice(response, 0.40, 0.008).sum(axis=1).tolist(),
                    intensities=response[:, :2].tolist(),
                )
            )
    return dict(
        count=len(scores),
        comparisons=rows,
        pump_sweep=sweep,
        settling_sweep=settling,
        sweep_scenes=["dominant", "two_close", "noise"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=int, default=128)
    p.add_argument(
        "--output", type=Path, default=Path("practical_wave/results/final/pump.json")
    )
    args = p.parse_args()
    if args.cases < 1:
        p.error("case count must be positive")
    result = {}
    for width in (4, 16, 64):
        result[str(width)] = evaluate(width, args.cases)
        print(f"{width} modes complete", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
