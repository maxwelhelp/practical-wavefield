"""A bounded spatial wave field that can select between competing local products."""
from dataclasses import dataclass, field
from itertools import combinations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .vector_polarization import rotation
from .vector_wave import A_SITE, B_SITE, CELLS, DIM, Polarizer, first_gate, mixer, second_gate


PAIRS = np.array(list(combinations(range(3), 2)))
HISTORY_TICKS = 4000
COMMON_TICKS = 5000
SEEDS = range(9000, 9016)
RATE = 0.004
MIN_GAIN = 0.003
MIN_SAMPLES = 350


@dataclass
class Contest:
    observer: Polarizer = field(default_factory=lambda: Polarizer(
        basis=np.eye(DIM)[:, :3], values=np.zeros(3)))
    weights: np.ndarray = field(default_factory=lambda: np.zeros((len(PAIRS), DIM)))
    scores: np.ndarray = field(default_factory=lambda: np.zeros(len(PAIRS)))
    trials: int = 0

    def observe(self, incident, change, tick):
        axes = self.observer.basis
        if self.observer.values[1] > 0.045:
            components = axes.T @ incident
            products = components[PAIRS[:, 0]] * components[PAIRS[:, 1]]
            # Candidate output is tested against the same newly arrived residual.
            residual = change - axes[:, :2] @ (axes[:, :2].T @ change)
            estimate = products[:, None] * self.weights
            error = residual - estimate
            gain = residual @ residual - np.sum(error**2, axis=1)
            self.scores += RATE * (gain - self.scores)
            self.weights += RATE * error * (products / (0.15 + products**2))[:, None]
            self.trials += 1
        self.observer.observe(incident, tick)

    def chosen(self):
        best = self.scores.argmax()
        if self.trials < MIN_SAMPLES or self.scores[best] < MIN_GAIN:
            return None, np.zeros(DIM)
        value = self.weights[best]
        return int(best), value

    def copy(self):
        return Contest(self.observer.copy(), self.weights.copy(), self.scores.copy(), self.trials)


@dataclass
class Wave:
    wave: np.ndarray = field(default_factory=lambda: np.zeros((CELLS, DIM)))
    first: Polarizer = field(default_factory=Polarizer)
    second: Contest = field(default_factory=Contest)
    tick: int = 0
    energy_in: float = 0.0
    lost: float = 0.0
    balance: float = 0.0
    passed: float = 0.0
    stable_blocks: int = 0
    locked_at: int | None = None

    def copy(self):
        return Wave(self.wave.copy(), self.first.copy(), self.second.copy(), self.tick,
                    self.energy_in, self.lost, self.balance, self.passed, self.stable_blocks, self.locked_at)


def live_tick(s, stimulus, geometry, *, training_a=True, training_b=True,
              express_a=True, nonlinear=True, express_b=True, consolidate=False):
    w = s.wave
    a, b = w[A_SITE].copy(), w[B_SITE].copy()
    basis = s.first.basis if express_a and s.first.values[1] > 0.2 else None
    sent = first_gate(a, basis)
    converted = b
    if nonlinear:
        converted, _, error_one = mixer(converted, geometry[:, [0, 1, 3]])
        converted, _, error_two = mixer(converted, geometry[:, [0, 2, 4]])
        s.balance += error_one + error_two
    _, direction = s.second.chosen()
    outgoing = second_gate(converted, direction if express_b else np.zeros(DIM))
    if training_a and s.locked_at is None:
        if consolidate and s.tick % 32 == 0:
            previous = s.first.basis.copy()
            s.first.observe(a, s.tick)
            overlap = np.sum((previous.T @ s.first.basis)**2) / 2
            stable = s.first.values[1] > 0.23 and overlap > 0.985
            s.stable_blocks = s.stable_blocks + 1 if stable else 0
            if s.stable_blocks >= 16:
                s.locked_at = s.tick
        else:
            s.first.observe(a, s.tick)
    if training_b:
        s.second.observe(b, converted - b, s.tick)
    s.energy_in += float(stimulus @ stimulus)
    s.passed += float(sent @ sent)
    s.lost += float(a @ a - sent @ sent + converted @ converted - outgoing @ outgoing + w[-1] @ w[-1])
    w[A_SITE], w[B_SITE] = sent, outgoing
    w[1:] = w[:-1]
    w[0] = stimulus
    s.tick += 1
    return outgoing


def prepare(seed, kind=None):
    rng = np.random.default_rng(seed)
    coords = rotation(rng, DIM)
    geometry = coords[:, :5]
    phases = rng.uniform(-np.pi, np.pi, size=3)
    frequencies = rng.uniform([0.12, 0.26, 0.38], [0.14, 0.29, 0.42])
    moment = np.arange(HISTORY_TICKS + COMMON_TICKS)
    signals = np.sqrt(2) * np.cos(moment[:, None] * frequencies + phases)
    noise = rng.normal(size=(len(moment), DIM))
    histories = []
    for pair in ([0, 1], [0, 2]):
        samples = noise.copy()
        if kind != "noise":
            active = [0] if kind == "one_mode" else pair
            samples[:, active] = signals[:, active]
            if kind != "one_mode":
                samples[HISTORY_TICKS:, :3] = signals[HISTORY_TICKS:]
        histories.append(samples @ coords.T)
    return geometry, histories


def assess(s, geometry):
    index, direction = s.second.chosen()
    length = float(np.linalg.norm(direction))
    alignment = abs(geometry[:, 3:5].T @ direction) / max(length, 1e-15)
    return dict(chosen_candidate=index, scores=s.second.scores.tolist(), strength=length,
                physical_output=int(np.argmax(alignment)) if length else None,
                alignment=alignment.tolist(), trials=s.second.trials,
                first_plane=(np.sum((s.first.basis.T @ geometry[:, :3])**2, axis=0)).tolist(),
                input_energy=s.energy_in, passed_energy=s.passed, first_consolidated_at=s.locked_at,
                numeric_residual=float(s.energy_in - s.lost - np.sum(s.wave**2) + s.balance))


def probe(s, geometry):
    """Four phase signs isolate the bilinear response from linear leakage."""
    response = []
    for other in (1, 2):
        phase_responses = []
        for keep in (True, False):
            difference = np.zeros(2)
            for x in (1, -1):
                for y in (1, -1):
                    state = s.copy()
                    state.wave[:] = 0
                    pulse = 0.14 * (x * geometry[:, 0] + y * geometry[:, other])
                    for tick in range(B_SITE + 2):
                        out = live_tick(state, pulse if tick == 0 else np.zeros(DIM), geometry,
                                        training_a=False, training_b=False, express_b=keep)
                    difference += x * y * (out @ geometry[:, 3:5]) / 4
            phase_responses.append(abs(difference).tolist())
        response.append(dict(whole=phase_responses[0], removed_b=phase_responses[1]))
    return response


def experiment(seed, control=None):
    geometry, paths = prepare(seed, control)
    histories = []
    last_states = []
    for route, stream in enumerate(paths):
        base = Wave()
        trace = []
        for pulse in stream[:HISTORY_TICKS]:
            live_tick(base, pulse, geometry, training_b=False)
        branches = {}
        states = {}
        for name in ("closed_loop", "suppress_a", "linear", "continuous", "consolidated"):
            if name in {"continuous", "consolidated"}:
                branch = Wave()
                pulses = stream
            else:
                branch = base.copy()
                pulses = stream[HISTORY_TICKS:]
            for pulse in pulses:
                live_tick(branch, pulse, geometry, training_a=name in {"continuous", "consolidated"},
                          express_a=name != "suppress_a", nonlinear=name != "linear",
                          consolidate=name == "consolidated")
                if seed == SEEDS.start and name == "closed_loop" and branch.tick % 100 == 0:
                    trace.append([branch.tick, *branch.second.scores])
            branches[name] = assess(branch, geometry)
            states[name] = branch
        learned = states["closed_loop"]
        draws = probe(learned, geometry)
        side = branches["closed_loop"]
        input_ratio = draws[route]["whole"][route] / max(draws[route]["removed_b"][route], 1e-15)
        held = side["physical_output"] == route and side["alignment"][route] > 0.9
        preserves_a = side["first_plane"][0] > 0.9 and side["first_plane"][route+1] > 0.9
        passed = (held and preserves_a and input_ratio > 1.3
                  and branches["suppress_a"]["chosen_candidate"] is None
                  and branches["linear"]["chosen_candidate"] is None)
        bound = branches["consolidated"]
        protected = (bound["first_consolidated_at"] is not None
                     and bound["first_consolidated_at"] < HISTORY_TICKS
                     and bound["physical_output"] == route and bound["alignment"][route] > 0.9)
        protected_probe = probe(states["consolidated"], geometry)
        protected &= protected_probe[route]["whole"][route] > 1.3 * protected_probe[route]["removed_b"][route]
        histories.append(dict(history=route, branches=branches, probe=draws, passed=bool(passed),
                              consolidated_passed=bool(protected), consolidated_probe=protected_probe,
                              probe_ratio=input_ratio, trace=trace))
        last_states.append(learned)

    # Identical fast wave, location and A; transplant only B from the two histories.
    common = last_states[0].copy()
    transplanted = []
    # Isotropic A makes both probe products available to the detector.
    common.first.values[:] = 0
    for state in last_states:
        common.second = state.second.copy()
        transplanted.append(probe(common, geometry))
    transplant_passed = all(transplanted[route][route]["whole"][route]
                            > 1.3 * transplanted[1-route][route]["whole"][route] for route in (0, 1))
    return dict(seed=seed, control=control, histories=histories, common_probe=transplanted,
                transplant_passed=bool(transplant_passed),
                autonomous_pair_passed=all(h["consolidated_passed"] for h in histories),
                passed=all(h["passed"] for h in histories) and bool(transplant_passed))


def audit_continuous(seed):
    """Intervene during unbroken local learning, then transplant the late B memories."""
    geometry, paths = prepare(seed)
    ends, histories = [], []
    for route, stream in enumerate(paths):
        primary = Wave()
        alternate = None
        split_at = None
        for pulse in stream:
            live_tick(primary, pulse, geometry, consolidate=True)
            if alternate is not None:
                live_tick(alternate, pulse, geometry, express_a=False, consolidate=True)
            elif (primary.first.values[1] > 0.23
                  and primary.second.chosen()[0] is None):
                split_at = primary.tick
                alternate = primary.copy()
        intact = assess(primary, geometry)
        ablated = assess(alternate, geometry) if alternate is not None else None
        profiles = probe(primary, geometry)
        successful = (ablated is not None and ablated["chosen_candidate"] is None
                      and intact["physical_output"] == route and intact["alignment"][route] > 0.9
                      and profiles[route]["whole"][route] > 1.3 * profiles[route]["removed_b"][route])
        histories.append(dict(history=route, split_tick=split_at, intact=intact, suppressed=ablated,
                              probe=profiles, passed=bool(successful)))
        ends.append(primary)
    common = ends[0].copy()
    common.first.values[:] = 0
    profiles = []
    for version in ends:
        common.second = version.second.copy()
        profiles.append(probe(common, geometry))
    transfer = all(profiles[route][route]["whole"][route]
                   > 1.3 * profiles[1-route][route]["whole"][route] for route in (0, 1))
    return dict(seed=seed, histories=histories, common_probe=profiles,
                passed=all(h["passed"] for h in histories) and bool(transfer))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/wave_choices"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--audit-auto", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.audit_auto:
        with ProcessPoolExecutor(max_workers=min(args.workers, 4)) as workers:
            rows = list(workers.map(audit_continuous, range(9200, 9204)))
        report = dict(runs=rows, passed=sum(row["passed"] for row in rows))
        (args.output / "continuous_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    protocol = dict(seeds=list(SEEDS), history_ticks=HISTORY_TICKS, common_ticks=COMMON_TICKS,
                    model_dim=DIM, candidate_pairs=PAIRS.tolist(), gain=MIN_GAIN, samples=MIN_SAMPLES,
                    min_alignment=0.9, min_response_ratio=1.3, control_seeds=list(range(9100, 9104)),
                    consolidation=dict(blocks=16, cadence=32, minimum_eigenvalue=0.23, minimum_overlap=0.985))
    protocol["sha256"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        futures = [workers.submit(experiment, seed) for seed in SEEDS]
        controls = [workers.submit(experiment, seed, kind) for seed in range(9100, 9104)
                    for kind in ("noise", "one_mode")]
        results = []
        for future in futures:
            row = future.result()
            results.append(row)
            print(row["seed"], row["passed"], flush=True)
        control_results = [future.result() for future in controls]
    summary = dict(passed=sum(row["passed"] for row in results),
                   autonomous_passed=sum(row["autonomous_pair_passed"] for row in results),
                   runs=results, controls=control_results)
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
