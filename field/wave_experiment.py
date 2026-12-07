"""Run and persist the spatial field's causal verification suite."""
import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path

import numpy as np

from . import wave_network as field


TICKS = 1200
SEEDS = list(range(2000, 2016))
SPLIT_WEIGHT = 0.4


def register(root):
    protocol = dict(cells=field.CELLS, oscillator_sites=field.SITES, junction_sites=field.JUNCTIONS,
                    frequencies=field.FREQUENCIES.tolist(), initial_weight=field.G_MIN,
                    weight_ceiling=field.G_MAX, oscillator_step=field.DT,
                    oscillator_radial_threshold=field.RESONATOR_THRESHOLD,
                    oscillator_coupling=field.MIX, local_flux_threshold=field.FLUX_THRESHOLD,
                    seeds=SEEDS, reference_seed=0, training_ticks=TICKS,
                    amplitude_perturbation_fraction=0.02, initial_phase_range=[-np.pi, np.pi],
                    split_A_weight=SPLIT_WEIGHT,
                    split_B_cap=0.08, split_relay_amplitude_cap=0.45,
                    acquired_B=0.65, weak_B=0.16, probe_amplitude=0.2,
                    probe_start_cell=3, probe_ticks=35, threshold_test_ticks=500,
                    threshold_kicks=[0.40, 0.78], signal_delay_rule="one cell per tick")
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol["sha256"] = digest
    path = root / "protocol.json"
    if path.exists() and json.loads(path.read_text())["sha256"] != digest:
        raise ValueError(f"Protocol differs from the existing registration in {root}")
    path.write_text(json.dumps(protocol, indent=2) + "\n")
    return protocol


def perturbed(seed):
    state = field.initial(seed)
    if seed:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 21]))
        state.oscillation[0] *= rng.uniform(0.98, 1.02)
        state.carrier *= rng.uniform(0.98, 1.02, 2)
    return state


def summarize(states):
    first, last = states[0], states[-1]
    energy_in = last.pump_work - first.pump_work
    escaped = last.escaped - first.escaped
    discrepancy = last.energy() - first.energy() - energy_in + escaped
    return dict(weights=last.weights.tolist(), amplitudes=abs(last.oscillation).tolist(),
                initial_energy=first.energy(), final_energy=last.energy(),
                net_pump_work=energy_in, escaped_energy=escaped, numerical_residual=discrepancy,
                triad_residual=last.mixing_residual - first.mixing_residual)


def cut(state, junction):
    paused = state.copy()
    paused.weights[junction] = field.G_MIN
    return paused


def frozen_probe(source, weights, nonlinear=True):
    probe = field.initial(source=False)
    probe.carrier = source.carrier.copy()
    probe.weights = weights.copy()
    probe.wave[3, 0] = 0.2
    states = field.run(probe, 35, learning=False, nonlinear=nonlinear, resonator_pump=False)
    data = np.array([state.wave for state in states])
    readings = data[:, field.SITES, field.CHANNELS]
    times = []
    for index in (1, 2):
        above_noise = np.flatnonzero(abs(readings[:, index]) > 1e-12)
        times.append(int(above_noise[0]) if len(above_noise) else None)
    result = dict(arrival_ticks=times,
                  received_energy=((abs(readings)**2).sum(axis=0) * field.FREQUENCIES).tolist(),
                  peak_resonator_amplitude=abs(np.array([x.oscillation for x in states])).max(axis=0).tolist())
    return result, data


def threshold_test():
    output = {}
    for kick in (0.40, 0.78):
        state = field.initial(source=False)
        state.oscillation[1] = kick
        end = field.run(state, 500, learning=False, nonlinear=False)[-1]
        output[str(kick)] = float(abs(end.oscillation[1]))
    return output


def trial(seed, full=False):
    free = field.run(perturbed(seed), TICKS)
    split = next((s for s in free if s.weights[0] >= SPLIT_WEIGHT and s.weights[1] < 0.08
                  and abs(s.oscillation[1]) < 0.45), None)
    traces = {"learn": free}
    if split is not None:
        remaining = TICKS - split.tick
        traces["erase_A"] = field.run(cut(split, 0), remaining, clamp=(0, field.G_MIN))
        if full:
            traces["freeze_at_split"] = field.run(split, remaining, learning=False)
            traces["hold_acquired_A"] = field.run(split, remaining, clamp=(0, split.weights[0]))
    if full:
        traces["frozen"] = field.run(free[0], TICKS, learning=False)
        traces["linear"] = field.run(free[0], TICKS, nonlinear=False)
    end = free[-1]
    weights = {"initial": free[0].weights, "learned": end.weights,
               "erase_A": cut(end, 0).weights, "erase_B": cut(end, 1).weights}
    probes, wave_data = {}, {}
    for name, values in weights.items():
        probes[name], wave_data[name] = frozen_probe(end, values)
    if full:
        probes["linear"], wave_data["linear"] = frozen_probe(end, end.weights, nonlinear=False)
        latched = next((s for s in free if s.weights[0] >= 0.65 and abs(s.oscillation[1]) >= 0.8), None)
        if latched is not None:
            traces["late_erase_A"] = field.run(cut(latched, 0), TICKS - latched.tick, clamp=(0, field.G_MIN))

    off = traces.get("erase_A")
    detected = (off is not None and end.weights[1] > 0.65 and off[-1].weights[1] < 0.16
                and probes["learned"]["received_energy"][1] > 4 * probes["initial"]["received_energy"][1]
                and probes["learned"]["received_energy"][2] > 4 * probes["erase_B"]["received_energy"][2]
                and probes["erase_B"]["received_energy"][1] == probes["learned"]["received_energy"][1])
    result = dict(seed=seed, split_tick=split.tick if split else None,
                  split_weights=split.weights.tolist() if split else None,
                  split_amplitudes=abs(split.oscillation).tolist() if split else None,
                  branches={name: summarize(value) for name, value in traces.items()},
                  probe=probes, criterion_passed=bool(detected))
    return result, traces, wave_data


def write_states(root, traces, wave_data):
    arrays = {f"probe_{name}_wave": data for name, data in wave_data.items()}
    for name, states in traces.items():
        for item in fields(states[0]):
            key = item.name
            arrays[f"{name}_{key}"] = np.array([getattr(state, key) for state in states])
    np.savez_compressed(root / "states.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/wave_network"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = register(args.output)
    base, traces, waves = trial(0, full=True)
    write_states(args.output, traces, waves)
    results = []
    for seed in SEEDS:
        result, _, _ = trial(seed)
        results.append(result)
        print(seed, result["split_tick"], result["criterion_passed"], flush=True)
    outcome = dict(protocol_sha256=protocol["sha256"], reference=base, threshold=threshold_test(),
                   starts=results, passed_count=sum(row["criterion_passed"] for row in results))
    (args.output / "metrics.json").write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
