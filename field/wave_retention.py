"""Test context-sensitive plasticity across repeated changes in live wave activity."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .active_wave import save
from .vector_polarization import rotation
from .vector_wave import A_SITE, B_SITE, CELLS, DIM, Polarizer
from .wave_choices import Contest, Wave, assess, live_tick, probe


PHASES = [(0, 2200), (1, 2200), (0, 640), (1, 640)] + [(i % 2, 160) for i in range(12)]
SEEDS = range(9700, 9712)
VARIANTS = ("shared", "slots", "noisy_slots", "hidden_context", "no_feedback")
SPECTRAL_VARIANTS = ("spectral_context", "detuned_context", "spectral_single")


@dataclass
class Slot:
    key: np.ndarray
    learner: object
    visits: int = 0


class Bank:
    def __init__(self, learner, capacity):
        self.capacity = capacity
        self.learner = learner
        self.slots = []

    def match(self, cue, learn):
        if not self.slots:
            self.slots.append(Slot(cue.copy(), self.learner()))
        distances = [np.linalg.norm(cue - s.key) for s in self.slots]
        selected = int(np.argmin(distances))
        if learn and distances[selected] > 0.8 and len(self.slots) < self.capacity:
            selected = len(self.slots)
            self.slots.append(Slot(cue.copy(), self.learner()))
        item = self.slots[selected]
        if learn:
            item.visits += 1
            item.key += 0.01 * (cue - item.key)
        return item.learner


def episode_data(seed):
    rng = np.random.default_rng(seed)
    axes = rotation(rng, DIM)
    phases = rng.uniform(-np.pi, np.pi, 3)
    rates = np.array([0.126, 0.274, 0.38])
    schedule = np.repeat([k for k, _ in PHASES], [n for _, n in PHASES])
    clock = np.arange(len(schedule))[:, None]
    coherent = np.sqrt(2) * np.cos(clock * rates + phases)
    raw = rng.normal(size=(len(schedule), DIM))
    raw[:, 0] = coherent[:, 0]
    raw[schedule == 0, 1] = coherent[schedule == 0, 1]
    raw[schedule == 1, 2] = coherent[schedule == 1, 2]
    return raw @ axes.T, axes[:, :5], schedule, rng.normal(size=(len(schedule), 2))


def test_slots(grid, a, b, axes):
    results = []
    for expected in range(2):
        cue = np.eye(2)[expected]
        state = grid.copy()
        state.first = a.match(cue, False).copy()
        state.second = b.match(cue, False).copy()
        weights = assess(state, axes)
        response = probe(state, axes)[expected]
        ratio = response["whole"][expected] / max(response["removed_b"][expected], 1e-15)
        results.append(dict(direction=weights["physical_output"], alignment=weights["alignment"][expected],
                            gain=ratio, strength=weights["strength"],
                            functional=bool(weights["physical_output"] == expected and
                                            weights["alignment"][expected] > 0.9 and ratio > 1.25)))
    return results


def trial(seed, mode):
    data, axes, schedule, cue_noise = episode_data(seed)
    capacity = 1 if mode in ("shared", "spectral_single") else 2
    grid = Wave()
    a, b = Bank(Polarizer, capacity), Bank(Contest, capacity)
    cues = np.zeros((CELLS, 2))
    cuts = set(np.cumsum([n for _, n in PHASES]).tolist())
    snapshots = []
    sigma = {"noisy_slots": 0.46, "hidden_context": 0.46}.get(mode, 0.08)
    rates = np.array([0.274, 0.38])
    if mode == "detuned_context":
        rates += [0.018, -0.018]
    filters = np.zeros((2, DIM), complex)
    # The envelope travels through the same delay as the wave. In the
    # spectral branches it is inferred from the input, without regime labels.
    for tick, (stimulus, label, noise) in enumerate(zip(data, schedule, cue_noise), 1):
        grid.first = a.match(cues[A_SITE], tick > A_SITE + 1)
        grid.second = b.match(cues[B_SITE], tick > B_SITE + 1)
        live_tick(grid, stimulus, axes, express_a=mode != "no_feedback")
        cues[1:] = cues[:-1]
        if mode in SPECTRAL_VARIANTS:
            filters = 0.95 * filters + 0.05 * np.exp(-1j * tick * rates[:, None]) * stimulus
            power = np.sum(abs(filters)**2, axis=1)
            cues[0] = np.eye(2)[power.argmax()]
        else:
            cues[0] = (np.zeros(2) if mode == "hidden_context" else np.eye(2)[label]) + sigma * noise
        if tick in cuts:
            # Capture copies so testing does not alter wave or learned state.
            if mode == "hidden_context":
                original = Bank(Polarizer, 1)
                original.slots = [Slot(np.zeros(2), grid.first)]
                local = Bank(Contest, 1)
                local.slots = [Slot(np.zeros(2), grid.second)]
            else:
                original, local = a, b
            probes = test_slots(grid, original, local, axes)
            snapshots.append(dict(tick=tick, regime=int(label), paths=probes))
    return dict(seed=seed, mode=mode, snapshots=snapshots, allocated_a=len(a.slots),
                allocated_b=len(b.slots), visits_a=[s.visits for s in a.slots],
                visits_b=[s.visits for s in b.slots],
                energy_residual=float(grid.energy_in - grid.lost - np.sum(grid.wave**2) + grid.balance))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--spectral", action="store_true")
    args = parser.parse_args()
    variants = SPECTRAL_VARIANTS if args.spectral else VARIANTS
    root = args.output or Path("results/field_campaign") / ("spectral_context" if args.spectral else "retention")
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(seeds=list(SEEDS), variants=variants, phases=PHASES, memory_capacity=[1, 2],
                    wave_dimensions=DIM, criterion=dict(alignment=.9, response_gain=1.25))
    import json
    protocol = json.loads(json.dumps(protocol))
    path = root / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Existing run has a different protocol")
    save(path, protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = []
        for seed in SEEDS:
            for mode in variants:
                target = root / f"{seed}-{mode}.json"
                if not target.exists():
                    jobs.append((target, pool.submit(trial, seed, mode)))
        for target, future in jobs:
            row = future.result()
            save(target, row)
            print(row["seed"], row["mode"], [r["functional"] for r in row["snapshots"][-1]["paths"]], flush=True)
    result = {}
    for mode in variants:
        rows = [json.loads((root / f"{seed}-{mode}.json").read_text()) for seed in SEEDS]
        def count(checkpoint):
            return [sum(r["snapshots"][checkpoint]["paths"][k]["functional"] for r in rows) for k in range(2)]
        result[mode] = dict(after_a=count(0), after_b=count(1), final=count(-1),
                            both_final=sum(all(p["functional"] for p in r["snapshots"][-1]["paths"]) for r in rows),
                            max_energy_residual=max(abs(r["energy_residual"]) for r in rows))
    save(root / "metrics.json", result)


if __name__ == "__main__":
    main()
