"""Controlled checks of phase binding, associative writing and relaxation."""
import argparse
from pathlib import Path

import numpy as np

from .active_wave import save


def phase_binding(seed):
    rng = np.random.default_rng(seed)
    count = 4096
    label = np.arange(count) % 2
    signs = np.where(label == 0, 1, -1)
    global_phase = rng.uniform(-np.pi, np.pi, count)
    anchor = np.exp(1j * global_phase)
    color = anchor[:, None] * signs[:, None] * np.array([1, -1])
    noise = (rng.normal(size=(count, 2)) + 1j * rng.normal(size=(count, 2))) / np.sqrt(2)
    rows = []
    for sigma in (0, 0.25, 0.5, 1, 1.5):
        signal = color + sigma * noise
        cross = np.real(anchor.conj()[:, None] * signal)
        real_pair = anchor.real[:, None] * signal.real + anchor.imag[:, None] * signal.imag
        methods = dict(relative_phase=cross, real_two_quadratures=real_pair,
                       magnitude_only=abs(signal), absolute_phase=signal.real)
        rows.append(dict(noise=sigma, accuracy={name: float(np.mean(score.argmax(axis=1) == label))
                                               for name, score in methods.items()}))
    return rows


def train_associations(training, values, algorithm, matrix, rng, repeats):
    for _ in range(repeats):
        for index in rng.permutation(len(training)):
            key, desired = training[index], values[index]
            if algorithm == "hebb":
                matrix += np.outer(desired, key.conj()) / repeats
            else:
                residual = desired - matrix @ key
                matrix += 0.65 * np.outer(residual, key.conj()) / (0.05 + np.vdot(key, key).real)


def associative_seed(seed, count):
    rng = np.random.default_rng(seed)
    width = 24
    value_width = 8
    phases = rng.uniform(-np.pi, np.pi, (2, count, width))
    # Similar rays intentionally produce interference with direct Hebbian writing.
    phase_reference = rng.uniform(-np.pi, np.pi, width)
    shared = np.exp(1j * (0.45 * phase_reference + 0.75 * phases)) / np.sqrt(width)
    directions = rng.normal(size=(2, count, value_width)) + 1j * rng.normal(size=(2, count, value_width))
    directions /= np.linalg.norm(directions, axis=2, keepdims=True)
    query_noise = rng.normal(0, .19, phases.shape)
    queries = shared * np.exp(1j * query_noise)
    local = shared[:, :, :width//2] * np.sqrt(2)
    local_queries = queries[:, :, :width//2] * np.sqrt(2)
    output = {}
    for mode in ("hebb", "delta", "two_bands"):
        network = np.zeros((value_width, width), complex)
        rng_order = np.random.default_rng(seed + 67)
        keys, tests = (local, local_queries) if mode == "two_bands" else (shared, queries)
        parts = (network[:, :width//2], network[:, width//2:]) if mode == "two_bands" else (network, network)
        def retrieval(domain):
            predictions = tests[domain] @ parts[domain].T
            scores = np.real(predictions @ directions[domain].conj().T)
            return float(np.mean(scores.argmax(axis=1) == np.arange(count)))
        train_associations(keys[0], directions[0], mode, parts[0], rng_order, 4)
        first = retrieval(0)
        train_associations(keys[1], directions[1], mode, parts[1], rng_order, 4)
        output[mode] = [first, retrieval(0), retrieval(1)]
    return output


def relax(start, weights, order, limit=22):
    state = start.copy()
    energies = [-float(state @ weights @ state) / 2]
    stable = False
    prefix = None
    for sweep in range(1, limit + 1):
        change = False
        for index in order:
            field = weights[index] @ state
            candidate = np.sign(field) if abs(field) > 1e-12 else state[index]
            if candidate != state[index]:
                change = True
                state[index] = candidate
        energies.append(-float(state @ weights @ state) / 2)
        if sweep == 2:
            prefix = state.copy()
        if not change:
            stable = True
            break
    return state, sweep, stable, max(np.diff(energies)), state if prefix is None else prefix


def relaxation(seed):
    rng = np.random.default_rng(seed)
    width = 64
    rows = []
    for load in (6, 14):
        stored = rng.choice([-1.0, 1.0], size=(load, width))
        weights = stored.T @ stored / width
        np.fill_diagonal(weights, 0)
        for damage in (.05, .15, .25, .35, .50):
            scores = []
            for _ in range(40):
                expected = stored[rng.integers(load)]
                noisy = expected.copy()
                noisy[rng.choice(width, round(width * damage), replace=False)] *= -1
                state, steps, stable, growth, short = relax(noisy, weights, rng.permutation(width))
                scores.append((np.mean(state == expected), steps, stable, growth, np.mean(short == expected),
                               float(np.array_equal(state, expected))))
            means = np.mean(scores, axis=0)
            rows.append(dict(load=load, damage=damage, overlap=float(means[0]), sweeps=float(means[1]),
                             settled=float(means[2]), max_energy_increase=float(max(q[3] for q in scores)),
                             fixed_two_overlap=float(means[4]), exact=float(means[5])))
    return rows


def resonator():
    rows = []
    for duration in (24, 96, 384):
        t = np.arange(duration)
        for detuning in (0, .02, .07, .17):
            products = np.exp(1j * detuning * t)
            rows.append(dict(ticks=duration, detuning=detuning, leakage=float(abs(products.mean())**2)))
    return rows


def phase_lock(seed):
    """Measure the capture range of one online frequency tracker."""
    rng = np.random.default_rng(seed)
    ticks = 1200
    t = np.arange(ticks)
    phase = rng.uniform(-np.pi, np.pi)
    signal = np.exp(1j*(0.31*t + phase))
    noise_tape = (rng.normal(size=ticks) + 1j*rng.normal(size=ticks)) / np.sqrt(2)
    rows = []
    for detuning in (.04, .14, .30, .48):
        for disturbance in (0., .30, .75):
            for competing in (False, True):
                drive = signal + disturbance*noise_tape
                if competing:
                    drive = drive + np.exp(1j*(.49*t - phase))
                value = {"detuning": detuning, "noise": disturbance, "competing": competing}
                for adapting in (False, True):
                    omega, current = .31 + detuning, 0.0
                    trace = []
                    for observation in drive:
                        error = np.angle(observation * np.exp(-1j*current))
                        if adapting:
                            omega = np.clip(omega + .0025*error, .03, 1.0)
                        trace.append(np.exp(1j*current))
                        current += omega + (.10*error if adapting else 0.0)
                    coherence = abs(np.mean(np.array(trace[-300:])*signal[-300:].conj()))
                    value["adaptive" if adapting else "fixed"] = dict(
                        frequency=float(omega), coherence=float(coherence),
                        locked=bool(coherence > .9 and abs(omega - .31) < .025))
                rows.append(value)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/field_campaign/mechanisms.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds = list(range(9800, 9810))
    binding = [phase_binding(seed) for seed in seeds]
    binding_average = [dict(noise=r["noise"], accuracy={
        k: float(np.mean([seed[i]["accuracy"][k] for seed in binding])) for k in r["accuracy"]
    }) for i,r in enumerate(binding[0])]
    memory = {}
    for load in (8, 16, 24, 40):
        trials = [associative_seed(seed, load) for seed in seeds]
        memory[str(load)] = {key: np.mean([r[key] for r in trials], axis=0).tolist() for key in trials[0]}
    trials = [relaxation(seed) for seed in seeds]
    attractors = [dict(load=r["load"], damage=r["damage"], **{
            k: float(np.mean([run[i][k] for run in trials])) for k in r if k not in {"load", "damage", "max_energy_increase"}
        }, max_energy_increase=max(run[i]["max_energy_increase"] for run in trials))
        for i,r in enumerate(trials[0])]
    pll_trials = [phase_lock(seed) for seed in seeds]
    pll = [dict(detuning=row["detuning"], noise=row["noise"], competing=row["competing"],
                fixed_locked=sum(r[index]["fixed"]["locked"] for r in pll_trials),
                adaptive_locked=sum(r[index]["adaptive"]["locked"] for r in pll_trials),
                adaptive_coherence=float(np.mean([r[index]["adaptive"]["coherence"] for r in pll_trials])))
           for index, row in enumerate(pll_trials[0])]
    save(args.output, dict(seeds=seeds, binding=binding_average, associative=memory,
                           adaptive_resonance=pll,
                           relaxation=attractors, resonator=resonator(),
                           associative_fields=["accuracy_a_before_b", "accuracy_a_after_b", "accuracy_b_after_b"]))


if __name__ == "__main__":
    main()
