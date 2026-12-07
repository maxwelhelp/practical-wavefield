"""Reproduce the reference cascade, then test the prespecified history gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .cascade import (FIRST, INDEX, K, MIN_WEIGHT, N_MODES, SECOND, TRIPLES, blank,
                      erased, evolve, excitation, initialize, mixed, phase_probe,
                      redistribute, secondaries, steps)


HISTORY_MODES = (2, 3, 4)
HISTORY_TIMES = (120, 240, 480)
HISTORY_SEEDS = list(range(2000, 2032))
BOOTSTRAPS = 50000


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def register(root, history_step=0.05):
    protocol = dict(model=dict(modes=N_MODES, triples=TRIPLES, min_weight=MIN_WEIGHT,
                               max_weight=0.85, eta=0.85, tau=3, theta=0.012, decay=0.001),
                    reference=dict(seed=27, driven_modes=[2, 3], split=20, final=120,
                                   integration_steps=[0.05, 0.025, 0.0125, 0.00625], tolerance=0.01),
                    history=dict(detuning_seeds=HISTORY_SEEDS, offsets=[4000, 8000],
                                 excited=HISTORY_MODES, dt=history_step, times=HISTORY_TIMES,
                                 amplitude_range=[0.5, 1.5], bootstrap_seed=70527,
                                 bootstrap_samples=BOOTSTRAPS, required_positive_lower=[120, 480],
                                 probe_angles=[np.pi / 2, -np.pi / 2], probe_duration=4,
                                 threshold_energy=1e-8, numerical_profile_tolerance=1e-12,
                                 ties="first in lexicographic order"),
                    gated_series=dict(seeds=list(range(1000, 1064)), pair_seed_offset=100000))
    data = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    protocol["sha256"] = hashlib.sha256(data).hexdigest()
    path = root / "protocol.json"
    if path.exists() and json.loads(path.read_text())["sha256"] != protocol["sha256"]:
        raise ValueError(f"Existing protocol in {root} differs")
    save_json(path, protocol)
    return protocol


def record(traces, root, dt, drift):
    arrays = {"dt": dt, "drift": drift, "triples": TRIPLES}
    for name, trace in traces.items():
        begin = 0 if name in {"initial", "continuous"} else 20
        arrays[f"{name}_time"] = begin + np.arange(len(trace)) * dt
        for key in ("z", "w", "h"):
            arrays[f"{name}_{key}"] = np.stack([getattr(state, key) for state in trace])
    np.savez_compressed(root / "reference_frames.npz", **arrays)


def scalar_probe(state, weights, drift, driven, receiving, dt, angles):
    result = phase_probe(state.z, weights, drift, driven, receiving, dt, angles)
    return {key: float(result[key]) for key in ("response", "address", "energy", "unshifted")}


def reference(root):
    detuning, initial = initialize(27, (2, 3))
    drift = excitation((2, 3)) + 1j * detuning
    output = []
    for dt in (0.05, 0.025, 0.0125, 0.00625):
        initial_trace = [initial]
        split = evolve(initial, drift, 20, dt, trace=initial_trace)
        kept_start = split
        erased_start = erased(split, FIRST)
        compensated_start = redistribute(split, FIRST, SECOND)
        starts = (kept_start, erased_start, compensated_start, split)
        clamps = ((FIRST, split.w[FIRST]), (FIRST, MIN_WEIGHT), (FIRST, MIN_WEIGHT), None)
        names = ("kept", "erased", "compensated", "continuous")
        traces = {"initial": initial_trace}
        rows = {}
        collateral = {2, 3, 5, 7}
        comparison_mode = min(set(range(1, N_MODES + 1)) - collateral,
                              key=lambda mode: (abs(abs(split.z[mode - 1]) - abs(split.z[6])), mode))
        for name, start, clamp in zip(names, starts, clamps):
            trace = [start] if name != "continuous" else initial_trace.copy()
            end = evolve(start, drift, 100, dt, clamp=clamp, trace=trace)
            traces[name] = trace
            cut_b = erased(end, SECOND)
            cut_a = erased(end, FIRST)
            def probe(weights, driven, receiving, angles=(np.pi / 2, -np.pi / 2)):
                return scalar_probe(end, weights, drift, driven, receiving, dt, angles)
            rows[name] = dict(A=float(end.w[FIRST]), B=float(end.w[SECOND]),
                              weight_sum_initial=float(start.w.sum()), weight_sum_final=float(end.w.sum()),
                              B_pi=probe(end.w, 5, 7, (np.pi,)),
                              B_pi_erased=probe(cut_b.w, 5, 7, (np.pi,)),
                              B_half_turns=probe(end.w, 5, 7), B_half_turns_erased=probe(cut_b.w, 5, 7),
                              A_half_turns=probe(end.w, 2, 5), A_half_turns_erased=probe(cut_a.w, 2, 5),
                              control_output=comparison_mode,
                              control_probe=probe(end.w, 5, comparison_mode))
        if dt == 0.025:
            record(traces, root, dt, drift)
        nonlinear_balance = max(float(np.max(abs(2 * np.real(
            np.sum(frame.z.conj() * mixed(frame.z, frame.w), axis=-1)))))
            for frame in traces["continuous"][::max(1, steps(1, dt))])
        row = dict(dt=dt, A_t10=float(initial_trace[steps(10, dt)].w[FIRST]),
                   A_t20=float(split.w[FIRST]), branches=rows, nonlinear_energy_residual=nonlinear_balance)
        if dt == 0.05:
            t35 = traces["continuous"][steps(35, dt)]
            t170 = evolve(traces["continuous"][-1], drift, 50, dt)
            row.update(B_t35=float(t35.w[SECOND]), A_t170=float(t170.w[FIRST]), B_t170=float(t170.w[SECOND]))
        output.append(row)

    rng = np.random.default_rng(719)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi) * np.arange(1, N_MODES + 1))
    rotated = blank(initial.z * phase)
    ordinary = evolve(initial, drift, 120, 0.025)
    rotated = evolve(rotated, drift, 120, 0.025)
    symmetry = dict(z=float(max(abs(rotated.z - ordinary.z * phase))),
                    h=float(max(abs(rotated.h - ordinary.h))), w=float(max(abs(rotated.w - ordinary.w))))
    passes = True
    for row, target in zip(output, ((0.8330, 0.0988), (0.8325, 0.0986), (0.8323, 0.0985))):
        branches = row["branches"]
        passes &= bool(np.allclose([branches["kept"]["B"], branches["erased"]["B"]], target, rtol=0.01))
    primary = output[1]["branches"]["kept"]
    passes &= bool(np.allclose([primary["B_pi"]["response"], primary["B_pi_erased"]["response"],
                               primary["B_pi"]["unshifted"], primary["B_pi_erased"]["unshifted"]],
                              [0.1031, 0.0136, 0.2663, 0.0350], rtol=0.01))
    passes &= bool(np.allclose([output[0][key] for key in ("A_t10", "A_t20", "A_t170", "B_t35", "B_t170")],
                              [0.434, 0.817, 0.846, 0.178, 0.840], rtol=0.01))
    passes &= max(symmetry.values()) < 1e-10
    result = dict(passed=passes, symmetry_residual=symmetry, steps=output)
    save_json(root / "reference.json", result)
    return result


def history_start():
    delta, histories = [], []
    for seed in HISTORY_SEEDS:
        delta.append(np.random.default_rng(seed).uniform(-0.18, 0.18, N_MODES))
        pair = []
        for offset in (4000, 8000):
            rng = np.random.default_rng(offset + seed)
            phases = rng.uniform(-np.pi, np.pi, N_MODES)
            module = np.full(N_MODES, 0.005)
            module[np.array(HISTORY_MODES) - 1] = rng.uniform(0.5, 1.5, len(HISTORY_MODES))
            pair.append(module * np.exp(1j * phases))
        histories.append(pair)
    return np.array(delta), blank(np.array(histories).swapaxes(0, 1))


def bootstrap(values):
    rng = np.random.default_rng(70527)
    sampled = rng.integers(len(values), size=(BOOTSTRAPS, len(values)))
    return np.quantile(np.mean(values[sampled], axis=1), [0.025, 0.975]).tolist()


def transplantation(state, drift, candidates, winners, dt):
    count = len(HISTORY_SEEDS)
    z = np.broadcast_to(state.z[:, None], (2, 2, count, N_MODES))
    w = np.broadcast_to(state.w[None], (2, 2, count, len(TRIPLES)))
    shape = (len(candidates), 2, 2, count)
    raw = {key: np.empty(shape) for key in ("response", "address", "energy", "eligible_energy", "unshifted")}
    raw["difference"] = np.empty(shape + (2, N_MODES), dtype=np.complex128)
    for index, (i, j, k) in enumerate(candidates):
        driven = i if i not in HISTORY_MODES else j
        result = phase_probe(z, w, drift, driven, k, dt)
        for key, values in raw.items():
            values[index] = result[key]
    address = raw["address"].mean(axis=1)
    selected = address[winners[:, None, :], np.arange(2)[None, :, None], np.arange(count)]
    specific = (selected[0, 0] + selected[1, 1] - selected[0, 1] - selected[1, 0]) / 2
    differs = winners[0] != winners[1]
    specific[~differs] = 0.0
    profile_gap = abs(address[:, 0] - address[:, 1]).max(axis=0)
    energy_gap = abs(raw["energy"].mean(axis=1)[:, 0] - raw["energy"].mean(axis=1)[:, 1]).max(axis=0)
    weight_gap = abs(state.w[0] - state.w[1]).max(axis=-1)
    rows = [dict(seed=seed, B1=candidates[winners[0, i]], B2=candidates[winners[1, i]],
                 D11=float(selected[0, 0, i]), D12=float(selected[0, 1, i]),
                 D21=float(selected[1, 0, i]), D22=float(selected[1, 1, i]),
                 specificity=float(specific[i]), max_address_gap=float(profile_gap[i]),
                 max_energy_gap=float(energy_gap[i]), max_weight_gap=float(weight_gap[i]))
            for i, seed in enumerate(HISTORY_SEEDS)]
    return raw, dict(mean=float(specific.mean()), ci95=bootstrap(specific),
                     different_B=int(differs.sum()), median_weight_gap=float(np.median(weight_gap)),
                     count_weight_gap_over_015=int((weight_gap > 0.15).sum()),
                     different_address_profiles=int((profile_gap > 1e-12).sum()),
                     median_address_gap=float(np.median(profile_gap)),
                     median_energy_gap=float(np.median(energy_gap)), starts=rows)


def history(root, dt):
    candidates = secondaries(HISTORY_MODES)
    edges = [INDEX[item] for item in candidates]
    deltas, state = history_start()
    drift = excitation(HISTORY_MODES) + 1j * deltas
    previous = 0
    summaries = {}
    arrays = {"delta": deltas, "drift": drift, "candidates": candidates, "seeds": HISTORY_SEEDS}
    for instant in (0, 20, *HISTORY_TIMES):
        if instant:
            state = evolve(state, drift, instant - previous, dt)
        previous = instant
        for key in ("z", "h", "w"):
            arrays[f"t{instant}_{key}"] = getattr(state, key)
        if instant not in HISTORY_TIMES:
            continue
        if instant == 120:
            winners = np.argmax(state.w[..., edges], axis=-1)
            arrays["chosen_at_120"] = winners
        profiles, stats = transplantation(state, drift, candidates, winners, dt)
        summaries[str(instant)] = stats
        for key, values in profiles.items():
            arrays[f"t{instant}_{key}"] = values
        print(f"t={instant}, different B={stats['different_B']}/32, specificity={stats['mean']:.7g}, CI={stats['ci95']}", flush=True)
    passed = all(summaries[str(t)]["ci95"][0] > 0 and summaries[str(t)]["different_B"] > 0 for t in (120, 480))
    np.savez_compressed(root / "history_profiles.npz", **arrays)
    result = dict(passed=passed, candidates=candidates, dt=dt, checkpoints=summaries)
    save_json(root / "history.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/cascade"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = register(args.output)
    reproduced = reference(args.output)
    if not reproduced["passed"]:
        raise SystemExit("Reference differs beyond the registered tolerance")
    outcome = history(args.output, protocol["history"]["dt"])
    print("History gate:", "passed" if outcome["passed"] else "stopped", flush=True)
    save_json(args.output / "decision.json", dict(reference_passed=True, history_gate_passed=outcome["passed"],
                                                 series_64_authorized_by_protocol=outcome["passed"],
                                                 series_64_started=False,
                                                 outcome=("history gate passed" if outcome["passed"] else
                                                          "two-stage amplification reproduced; persistent individual functional memory not confirmed")))


if __name__ == "__main__":
    main()
