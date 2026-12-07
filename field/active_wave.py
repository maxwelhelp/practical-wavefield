"""Matched-budget autonomous probing of a spatial wave field with a common-source decoy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .vector_wave import B_SITE, CELLS, DIM, first_gate, mixer, second_gate
from .wave_choices import Wave, live_tick, prepare, probe


WIDTH = 6
PAIRS = np.array(list(combinations(range(WIDTH), 2)))
SIGNS = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
AMPLITUDE = 0.13
BACKGROUND = 0.1
SENSOR_STD = 0.00065
CALIBRATION = 400
BUDGET = 32
SEEDS = list(range(9500, 9520))
ASSESSMENT = 20
CUTS = (4, 8, 16, 24, 32)


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def acquired_field(seed):
    geometry, histories = prepare(seed)
    route = seed % 2
    state = Wave()
    for stimulus in histories[route][:2400]:
        live_tick(state, stimulus, geometry, consolidate=True)
    values, axes = np.linalg.eigh(state.first.tensor)
    basis = axes[:, np.argsort(values)[-WIDTH:][::-1]]
    return state, geometry, basis, route


def transfer(state, stimulus, geometry):
    """Response at the arrival tick of one pulse on a frozen forward grid."""
    x = first_gate(stimulus, state.first.basis)
    x, _, _ = mixer(x, geometry[:, [0, 1, 3]])
    x, _, _ = mixer(x, geometry[:, [0, 2, 4]])
    return second_gate(x, state.second.chosen()[1])


def confound(source, basis):
    # The common generator sends this separate signal directly to the read port.
    # Altering the input wave later never changes the source state.
    projection = basis.T @ source
    return 1.25 * projection[2] * projection[3] * basis[:, 5]


def training_prior(state, geometry, basis, background):
    incoming = background @ basis.T
    observed = np.array([transfer(state, x, geometry) + confound(x, basis) for x in incoming])
    feature = background[:, PAIRS[:, 0]] * background[:, PAIRS[:, 1]]
    feature -= feature.mean(axis=0)
    readout = np.linalg.solve(feature.T @ feature + np.eye(len(PAIRS)) * 1e-4,
                              feature.T @ observed)
    exposure = np.linalg.norm(readout, axis=1)
    return exposure, readout


def signed_pulses(basis, action):
    pair = PAIRS[action]
    return AMPLITUDE * (SIGNS @ basis[:, pair].T)


def contrast(responses):
    return (SIGNS[:, 0] * SIGNS[:, 1]) @ responses / 4


@dataclass
class Controller:
    prior_precision: np.ndarray
    count: np.ndarray
    total: np.ndarray

    @classmethod
    def start(cls, exposure):
        scale = max(float(exposure.max()), 1e-15)
        prior_variance = 0.10 + 14 * (exposure / scale)**1.4
        return cls(1 / prior_variance, np.zeros(len(exposure), dtype=int), np.zeros((len(exposure), DIM)))

    def select(self, strategy, rng):
        if strategy == "random":
            return int(rng.integers(len(self.count)))
        if strategy == "ranked":
            order = np.argsort(self.prior_precision, kind="stable")
            return int(order[self.count.sum() % len(order)])
        # With Gaussian probe noise, log(1+posterior variance) ranks expected information gain.
        value = 1 / (self.prior_precision + self.count)
        return int(np.argmax(value))

    def update(self, action, response):
        self.count[action] += 1
        self.total[action] += response

    def estimate(self):
        return self.total / (self.count + self.prior_precision)[:, None]

    def decision(self):
        strength = np.linalg.norm(self.estimate(), axis=1)
        return int(np.argmax(strength))


def timed_probe(state, geometry, basis, action, background, noise, *, nonlinear=True):
    nuisance = confound(background, basis)
    readings = []
    silence = np.zeros(DIM)
    for pulse, sensor in zip(signed_pulses(basis, action), noise):
        for tick in range(CELLS + 1):
            result = live_tick(state, background + pulse if tick == 0 else silence, geometry,
                               training_a=False, training_b=False, nonlinear=nonlinear)
            if tick == B_SITE + 1:
                readings.append(result + nuisance + sensor)
    return contrast(np.array(readings))


def evaluate(learner, truth):
    estimated = learner.estimate()
    truth_size = np.linalg.norm(truth, axis=1)
    chosen = learner.decision()
    expected = int(truth_size.argmax())
    top_quality = float(truth_size[chosen] / max(truth_size[expected], 1e-15))
    return dict(chosen=chosen, correct=chosen == expected, quality=top_quality,
                response_nmse=float(np.sum(abs(estimated - truth)**2) / np.sum(abs(truth)**2)),
                counts=learner.count.tolist())


def trial(seed, strategies=("active", "random")):
    start, geometry, basis, route = acquired_field(seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    access = BACKGROUND * rng.normal(size=(CALIBRATION, WIDTH))
    exposure, _ = training_prior(start, geometry, basis, access)
    sample = BACKGROUND * rng.normal(size=(BUDGET, WIDTH)) @ basis.T
    noise = SENSOR_STD * rng.normal(size=(BUDGET, len(SIGNS), DIM))
    independent = np.random.default_rng(np.random.SeedSequence([seed, 9]))
    holdout = BACKGROUND * independent.normal(size=(ASSESSMENT, WIDTH)) @ basis.T
    truth = np.mean([[contrast(np.array([transfer(start, base + kick, geometry)
                                       for kick in signed_pulses(basis, action)]))
                      for action in range(len(PAIRS))] for base in holdout], axis=0)
    strongest = int(np.linalg.norm(truth, axis=1).argmax())
    record = dict(seed=seed, route=route, expected=strongest,
                  passive_choice=int(exposure.argmax()), chosen_before_probe=start.second.chosen()[0],
                  actual_strength=np.linalg.norm(truth, axis=1).tolist(), arms={})
    for strategy in strategies:
        traveler = start.copy()
        estimator = Controller.start(exposure)
        choice_rng = np.random.default_rng(np.random.SeedSequence([seed, 4]))
        history, actions = [], []
        for index, (base, sensor) in enumerate(zip(sample, noise), 1):
            action = estimator.select(strategy, choice_rng)
            response = timed_probe(traveler, geometry, basis, action, base, sensor)
            estimator.update(action, response)
            actions.append(action)
            if index in CUTS:
                history.append(dict(probes=index, **evaluate(estimator, truth)))
        before = probe(start, geometry)[route]["whole"][route]
        after = probe(traveler, geometry)[route]["whole"][route]
        record["arms"][strategy] = dict(
            scores=history, actions=actions, energy=traveler.energy_in-start.energy_in,
            original_response=[before, after], old_a_unchanged=np.array_equal(start.first.tensor, traveler.first.tensor),
            old_b_unchanged=np.array_equal(start.second.weights, traveler.second.weights),
            final_estimate=estimator.estimate().tolist())
    return record


def actuation(record):
    """Use the acquired causal map on new wave states after eight probes."""
    seed = record["seed"]
    start, geometry, basis, _ = acquired_field(seed)
    target = start.second.chosen()[1]
    target = target / max(np.linalg.norm(target), 1e-15)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    calibration = BACKGROUND * rng.normal(size=(CALIBRATION, WIDTH))
    exposure, _ = training_prior(start, geometry, basis, calibration)
    sample = BACKGROUND * rng.normal(size=(BUDGET, WIDTH)) @ basis.T
    noise = SENSOR_STD * rng.normal(size=(BUDGET, len(SIGNS), DIM))
    independent = np.random.default_rng(np.random.SeedSequence([seed, 23]))
    holdout = BACKGROUND * independent.normal(size=(12, WIDTH)) @ basis.T
    physical = np.mean([[contrast(np.array([transfer(start, base + kick, geometry)
                                          for kick in signed_pulses(basis, action)]))
                         for action in range(len(PAIRS))] for base in holdout], axis=0)
    target_amplitude = abs(physical @ target)
    result = {"seed": seed, "target_is_acquired": bool(np.linalg.norm(target) > 0.9),
              "oracle": float(target_amplitude.max())}
    for name in ("active", "random"):
        learner = Controller.start(exposure)
        traveler = start.copy()
        for action, background, sensor in zip(record["arms"][name]["actions"][:8], sample, noise):
            response = timed_probe(traveler, geometry, basis, action, background, sensor)
            learner.update(action, response)
        chosen = int(np.argmax(abs(learner.estimate() @ target)))
        verification = start.copy()
        quiet_sensor = np.zeros((len(SIGNS), DIM))
        launched = np.mean([timed_probe(verification, geometry, basis, chosen, base, quiet_sensor)
                            for base in holdout], axis=0)
        observed = abs(float(launched @ target))
        result[name] = dict(chosen=chosen, measured=observed,
                            relative_to_oracle=float(observed / max(target_amplitude.max(), 1e-15)))
    return result


def audit_actuation(root, workers):
    saved = json.loads((root / "metrics.json").read_text())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(actuation, saved["runs"]))
    scores = {name: float(np.mean([r[name]["relative_to_oracle"] for r in rows]))
              for name in ("active", "random")}
    results = dict(after_probes=8, hidden_target="stored vector from old B", rows=rows,
                   relative_to_oracle=scores)
    save(root / "actuation.json", results)
    print(scores, flush=True)


def ranked_trial(seed):
    return trial(seed, ("ranked",))


def audit_ranking(root, workers):
    recorded = json.loads((root / "metrics.json").read_text())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(ranked_trial, [record["seed"] for record in recorded["runs"]]))
    curves = []
    for index, budget in enumerate(CUTS):
        values = [row["arms"]["ranked"]["scores"][index] for row in rows]
        curves.append(dict(probes=budget, correct=sum(v["correct"] for v in values),
                           mean_nmse=float(np.mean([v["response_nmse"] for v in values]))))
    save(root / "ranked_control.json", dict(curve=curves, runs=rows))
    print(curves, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/active_wave/validation"))
    parser.add_argument("--workers", type=int, default=5)
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--actuation-audit", action="store_true")
    extra.add_argument("--ranked-control", action="store_true")
    args = parser.parse_args()
    root = args.output
    if args.actuation_audit:
        audit_actuation(root, args.workers)
        return
    if args.ranked_control:
        audit_ranking(root, args.workers)
        return
    folder = root / "seeds"
    folder.mkdir(parents=True, exist_ok=True)
    protocol = dict(seeds=SEEDS, probe_budget=BUDGET, sensors=SENSOR_STD, amplitude=AMPLITUDE,
                    calibration_samples=CALIBRATION, assessment_samples=ASSESSMENT, pairs=PAIRS.tolist(),
                    checkpoints=list(CUTS), background=BACKGROUND)
    path = root / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Existing checkpoints use a different protocol")
    save(path, protocol)
    pending = [(seed, folder / f"{seed}.json") for seed in SEEDS if not (folder / f"{seed}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [(pool.submit(trial, seed), destination) for seed, destination in pending]
        for future, destination in futures:
            row = future.result()
            save(destination, row)
            print(row["seed"], row["expected"], row["passive_choice"], flush=True)
    records = [json.loads((folder / f"{seed}.json").read_text()) for seed in SEEDS]
    table = []
    for index, size in enumerate(CUTS):
        entry = {"probes": size}
        for strategy in ("active", "random"):
            rows = [r["arms"][strategy]["scores"][index] for r in records]
            entry[strategy] = dict(correct=sum(x["correct"] for x in rows),
                                   quality=float(np.mean([x["quality"] for x in rows])),
                                   nmse=float(np.mean([x["response_nmse"] for x in rows])))
        table.append(entry)
    results = dict(runs=records, table=table,
                   passive_correct=sum(r["passive_choice"] == r["expected"] for r in records),
                   max_energy_difference=max(abs(r["arms"]["active"]["energy"]-r["arms"]["random"]["energy"])
                                             for r in records),
                   old_path_retained=all(w["old_a_unchanged"] and w["old_b_unchanged"]
                                         and abs(w["original_response"][1] - w["original_response"][0]) < 1e-12
                                         for r in records for w in r["arms"].values()))
    save(root / "metrics.json", results)
    print(json.dumps({key: value for key, value in results.items() if key != "runs"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
