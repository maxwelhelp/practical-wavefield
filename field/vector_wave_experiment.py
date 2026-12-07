"""Paired tests of live vector-wave feedback and optional spatial recirculation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .vector_wave import (CELLS, DIM, Grid, PRODUCT_THRESHOLD, advance, frozen_response, input_stream, measure)


SEEDS = range(8300, 8316)
SPLIT = 3500
END = 8500


def trial(seed, retain=False):
    stream, geometry, scrambled = input_stream(seed, END)
    original = Grid()
    for pulse in stream[:SPLIT]:
        advance(original, pulse, geometry, learn_second=False)
    rows, snapshots = {}, {}
    for name in ("learned", "isotropic", "wrong_plane", "no_mixing", "ring", "continuous"):
        state = original.copy() if name != "continuous" else Grid()
        baseline = original if name != "continuous" else Grid()
        pulses = stream[SPLIT:] if name != "continuous" else stream
        mode = {"isotropic": "silent", "wrong_plane": "static"}.get(name, "learned")
        series = []
        for pulse in pulses:
            advance(state, pulse, geometry, mode=mode, static_basis=scrambled,
                    learn_first=name == "continuous", nonlinear=name != "no_mixing",
                    return_amplitude=0.2 if name == "ring" else 0)
            if retain and state.tick % 32 == 0:
                series.append((state.tick, np.linalg.norm(state.second), state.joint_flux,
                               state.transmitted_a, *state.first.values))
        result = measure(state, geometry, baseline, len(pulses))
        result["ablation"] = frozen_response(state, geometry)
        if name in {"learned", "continuous"}:
            result["ablate_first"] = frozen_response(state, geometry, mode="silent")["trained"]
        result["first_plane_alignment"] = float(np.linalg.norm(state.first.basis.T @ geometry[:, :2], ord="fro") / np.sqrt(2))
        rows[name] = result
        if retain:
            snapshots.update({f"{name}_trace": np.asarray(series), f"{name}_wave": state.wave,
                              f"{name}_A": state.first.tensor, f"{name}_B": state.second,
                              f"{name}_A_basis": state.first.basis, f"{name}_A_values": state.first.values})
    learned = rows["learned"]
    criterion = (
        learned["strength"] > PRODUCT_THRESHOLD
        and learned["alignment"] > 0.9
        and learned["strength"] > 2 * rows["isotropic"]["strength"]
        and learned["strength"] > 2 * rows["wrong_plane"]["strength"]
        and learned["ablation"]["trained"]["peak"] > 1.2 * learned["ablation"]["erased_second"]["peak"]
        and rows["continuous"]["strength"] > PRODUCT_THRESHOLD
        and rows["continuous"]["first_plane_alignment"] > 0.95
    )
    return dict(seed=seed, criterion_passed=bool(criterion), arms=rows), snapshots


def retention(ticks, seed=8400):
    if ticks < 10000 or ticks % 10000:
        raise ValueError("Retention budget must be a multiple of 10000 ticks")
    waves, axes, _ = input_stream(seed, ticks)
    state = Grid()
    reference = state.copy()
    rows = []
    for tick, pulse in enumerate(waves, 1):
        advance(state, pulse, axes)
        if tick % 10000 == 0:
            row = measure(state, axes, reference, 10000)
            row["tick"] = tick
            row["plane_alignment"] = float(np.linalg.norm(state.first.basis.T @ axes[:, :2], "fro") / np.sqrt(2))
            rows.append(row)
            reference = state.copy()
    return dict(seed=seed, ticks=ticks, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/vector_wave"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retention-ticks", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.retention_ticks is not None:
        result = retention(args.retention_ticks)
        (args.output / "retention.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return
    protocol = dict(dim=DIM, cells=CELLS, seeds=list(SEEDS), split=SPLIT, end=END,
                    product_threshold=PRODUCT_THRESHOLD, ring_amplitude=0.2,
                    first_response_requires_alignment=0.95, second_requires_alignment=0.9,
                    minimum_strength_ratio=2, minimum_probe_ratio=1.2)
    protocol["sha256"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(trial, seed, index == 0) for index, seed in enumerate(SEEDS)]
        result = []
        for future in jobs:
            row, trace = future.result()
            result.append(row)
            if trace:
                np.savez_compressed(args.output / "example.npz", **trace)
            print(row["seed"], row["criterion_passed"], flush=True)
    means = {}
    for arm in result[0]["arms"]:
        rows = [entry["arms"][arm] for entry in result]
        means[arm] = dict(
            strength=float(np.mean([r["strength"] for r in rows])),
            angle=float(np.median([r["angle_deg"] for r in rows])),
            transmitted_energy=float(np.mean([r["transmitted_energy_per_tick"] for r in rows])),
            generated_energy=float(np.mean([r["generated_energy_per_tick"] for r in rows])),
            first_plane_alignment=float(np.mean([r["first_plane_alignment"] for r in rows])),
            trained_response=float(np.mean([r["ablation"]["trained"]["peak"] for r in rows])),
            erased_B_response=float(np.mean([r["ablation"]["erased_second"]["peak"] for r in rows])),
            max_relative_budget_residual=float(max(abs(r["energy_residual"]) / r["input_energy"] for r in rows)),
            max_relative_integrator_residual=float(max(abs(r["integrator_residual"]) / r["input_energy"] for r in rows)),
        )
    summary = dict(passed=sum(r["criterion_passed"] for r in result), means=means, trials=result)
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
