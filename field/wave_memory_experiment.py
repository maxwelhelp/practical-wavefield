"""History transplantation and forecast of a hidden spatial resonator."""
import argparse
from collections import deque
from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path

import numpy as np

from . import wave_memory as field
from . import wave_network as lattice
from .wave_experiment import frozen_probe


HISTORY_SEEDS = range(5100, 5112)
PREDICTION_SEEDS = (6200, 6201, 6202)
PHASE_TICKS = 350
WASHOUT = 900
SHORT = 4000
LONG = 50000
STRIDE = 1000
HOLDOUT = 250
NAMES = ("online_products", "online_linear", "time_shifted", "persistence", "zero")


@dataclass
class InternalDrive:
    phase: np.ndarray

    @classmethod
    def create(cls, seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 47]))
        return cls(np.exp(1j * rng.uniform(-np.pi, np.pi, 3)))

    def advance(self):
        self.phase *= np.exp(1j * np.array([0.017, 0.031, 0.011]))
        a, b, c = self.phase
        return 0.82 + 0.16 * c.real, 0.047 + 0.036 * a.real + 0.022 * b.imag


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def protocol(root):
    data = dict(history_seeds=list(HISTORY_SEEDS), prediction_seeds=list(PREDICTION_SEEDS),
                phase_ticks=PHASE_TICKS, washout_ticks=WASHOUT, prediction_horizon=field.HORIZON,
                short_ticks=SHORT, long_ticks=LONG, block=STRIDE, holdout=HOLDOUT,
                forecast_rate=0.025, hidden_site=lattice.SITES[2], hidden_band=2,
                pilot_prediction_seeds=[6100, 6101, 6102],
                minimum_memory_weight_gap=0.4, minimum_probe_energy_ratio=4,
                prediction_vs_persistence_ratio=0.9, prediction_vs_time_shift_ratio=0.9)
    data["sha256"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    path = root / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != data:
        raise ValueError("The existing experiment directory contains a different protocol")
    save(path, data)
    return data


def experience(seed, order, bistable=True, mixed=False):
    phase = np.pi / 2 if order == "AB" else -np.pi / 2
    state = field.Medium.start(seed, phase)
    trace = []
    rng = np.random.default_rng(np.random.SeedSequence([seed, 19]))
    current_sign = 1
    if mixed:
        blocks = np.repeat(rng.permutation(np.tile([1, -1], PHASE_TICKS // 10)), 10)
    for index in range(2 * PHASE_TICKS + WASHOUT):
        if mixed and index < 2 * PHASE_TICKS and index % 10 == 0:
            sign = blocks[index]
            state.auxiliary *= sign / current_sign
            current_sign = sign
        elif not mixed and index == PHASE_TICKS:
            state.auxiliary *= -1
        state = field.step(state, source_gain=float(index < 2 * PHASE_TICKS), bistable=bistable)
        trace.append((state.memory, state.body.weights[0], state.body.weights[1], state.context,
                      state.body.energy() + lattice.FREQUENCIES[field.AUX_BAND] * abs(state.auxiliary)**2))
    return state, np.array(trace)


def history_experiment(root, rules):
    rows = []
    snapshot = lattice.initial(713, source=False)
    traces = {}
    for seed in HISTORY_SEEDS:
        record = {"seed": seed}
        for label, bistable, mixed in (("plastic", True, False), ("unprotected", False, False),
                                       ("phase_mixed", True, True)):
            weights, energy = [], []
            for order in ("AB", "BA"):
                state, trace = experience(seed, order, bistable=bistable, mixed=mixed)
                weights.append(float(state.body.weights[0]))
                # Only the candidate weight is transplanted. Downstream weight
                # and all oscillations are identical in the two probe branches.
                result, _ = frozen_probe(snapshot, np.array([weights[-1], 0.60]))
                energy.append(result["received_energy"][1])
                if seed == HISTORY_SEEDS[0]:
                    traces[f"{label}_{order}"] = trace
            gap = abs(weights[0] - weights[1])
            record[label] = dict(weights=weights, probe_energy=energy, weight_gap=gap,
                                 probe_ratio=max(energy) / max(min(energy), 1e-20))
        rows.append(record)
    weights = np.array([row["plastic"]["weights"] for row in rows])
    passed = all(row["plastic"]["weight_gap"] > rules["minimum_memory_weight_gap"]
                 and row["plastic"]["probe_ratio"] > rules["minimum_probe_energy_ratio"]
                 and row["unprotected"]["weight_gap"] < 0.01 for row in rows)
    np.savez_compressed(root / "history_traces.npz", **traces)
    result = dict(passed=passed, same_history_max_spread=float(np.ptp(weights, axis=0).max()), rows=rows)
    save(root / "history.json", result)
    return result


def write_checkpoint(path, state, drive, previous, models, persistence, wrong_time, elapsed,
                     activity, predictions):
    arrays = {f"body_{item.name}": getattr(state.body, item.name) for item in fields(state.body)}
    arrays.update({key: getattr(state, key) for key in ("auxiliary", "context", "memory", "auxiliary_work")})
    arrays.update(rotors=drive.phase, previous=previous, persistence=np.array(persistence),
                  wrong_time=np.array(wrong_time), elapsed=elapsed, observations=np.array(activity),
                  predictions=np.array(predictions))
    for n, model in enumerate(models):
        arrays[f"weights_{n}"] = model.weights
        arrays[f"pending_features_{n}"] = np.array([item[0] for item in model.delay])
        arrays[f"pending_predictions_{n}"] = np.array([item[1] for item in model.delay])
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def read_checkpoint(path):
    with np.load(path) as data:
        values = [
            data[f"body_{item.name}"].item() if data[f"body_{item.name}"].ndim == 0
            else data[f"body_{item.name}"]
            for item in fields(lattice.WaveState)
        ]
        state = field.Medium(lattice.WaveState(*values), *(data[key].item() for key in
                             ("auxiliary", "context", "memory", "auxiliary_work")))
        models = tuple(field.Forecast(data[f"weights_{n}"], deque(zip(data[f"pending_features_{n}"],
                                     data[f"pending_predictions_{n}"]))) for n in range(3))
        return (state, InternalDrive(data["rotors"]), data["previous"], models,
                deque(data["persistence"]), deque(data["wrong_time"], maxlen=251), int(data["elapsed"]))


def forecast_run(seed, ticks, save_trace=None, resume=None):
    if ticks < STRIDE or ticks % STRIDE:
        raise ValueError("Forecast budget must be a multiple of the holdout block")
    if resume is not None:
        state, drive, previous, models, persistence, wrong_time, elapsed = read_checkpoint(resume)
    else:
        state, _ = experience(seed, "BA")
        drive = InternalDrive.create(seed)
        previous = np.zeros(2, complex)
        models = (field.Forecast.create(15), field.Forecast.create(9), field.Forecast.create(15))
        persistence, wrong_time, elapsed = deque(), deque(maxlen=251), 0
    rows, window = [], []
    activity = []
    prediction_trace = []
    for index in range(elapsed, elapsed + ticks):
        gain, rotation = drive.advance()
        state = field.step(state, source_gain=gain, rotate=rotation)
        previous, linear, products = field.feature_sets(state.body, previous)
        target = state.body.wave[lattice.SITES[2], 2]
        if save_trace is not None:
            activity.append([state.memory, *state.body.weights, state.body.energy(), abs(target)])
        persistence.append(target)
        wrong_time.append(target)
        testing = index % STRIDE >= STRIDE - HOLDOUT
        predictions = []
        for n, (model, features) in enumerate(zip(models, (products, linear, products))):
            model.emit(features)
            predictions.append(model.compare(target, not testing and (n != 2 or len(wrong_time) == 251),
                                             wrong_time[0] if n == 2 else None))
        if len(persistence) <= field.HORIZON:
            continue
        estimates = predictions + [persistence.popleft(), 0j]
        if testing:
            window.append((target, *estimates))
            if save_trace is not None:
                prediction_trace.append((index + 1, target, *estimates))
        if (index + 1) % STRIDE == 0:
            values = np.array(window)
            power = np.mean(abs(values[:, 0] - values[:, 0].mean())**2)
            if power < 1e-10:
                raise ValueError("Hidden mode collapsed to a constant in the forecast window")
            errors = np.mean(abs(values[:, 1:] - values[:, :1])**2, axis=0)
            rows.append(dict(tick=index + 1, hidden_variance=float(power),
                             nmse=dict(zip(NAMES, (errors / power).tolist())),
                             mse=dict(zip(NAMES, errors.tolist())),
                             memory=state.memory, live_weights=state.body.weights.tolist()))
            window.clear()
    if save_trace is not None:
        write_checkpoint(save_trace, state, drive, previous, models, persistence, wrong_time,
                         elapsed + ticks, activity, prediction_trace)
    return dict(seed=seed, ticks=elapsed + ticks, started_at=elapsed, windows=rows)



def short_gate(rows, rules):
    def passes(row):
        final = row["windows"][-1]["mse"]
        return (final["online_products"] < rules["prediction_vs_persistence_ratio"] * final["persistence"]
                and final["online_products"] < rules["prediction_vs_time_shift_ratio"] * final["time_shifted"])
    return all(passes(row) for row in rows)


def compare_frozen_checkpoints(paths, ticks=1000):
    """Compare acquired forecasts on one new physical continuation."""
    elapsed = {}
    models = {}
    for path in paths:
        state, drive, previous, snapshots, _, _, time = read_checkpoint(path)
        elapsed[path.stem] = time
        models[path.stem] = field.Forecast(snapshots[0].weights.copy(), deque())
    # The last checkpoint is the common source of all physical variables.
    rows = []
    for _ in range(ticks + field.HORIZON):
        gain, rotation = drive.advance()
        state = field.step(state, source_gain=gain, rotate=rotation)
        previous, _, features = field.feature_sets(state.body, previous)
        target = state.body.wave[lattice.SITES[2], 2]
        predictions = []
        for model in models.values():
            model.emit(features)
            predictions.append(model.compare(target, adapt=False))
        if predictions[0] is not None:
            rows.append([target, *predictions])
    values = np.array(rows)
    baseline = np.mean(abs(values[:, 0] - values[:, 0].mean()) ** 2)
    errors = np.mean(abs(values[:, 1:] - values[:, :1]) ** 2, axis=0)
    return dict(common_start_tick=time, samples=len(rows), variance=float(baseline),
                weights_from=elapsed, nmse=dict(zip(models, (errors / baseline).tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/wave_memory"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--ticks", type=int, default=LONG, help="additional ticks when resuming")
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if args.resume is not None:
        output = root / "continued_state.npz"
        data = forecast_run(PREDICTION_SEEDS[0], args.ticks, output, resume=args.resume)
        save(root / "continued.json", data)
        print(f"Resumed from {data['started_at']} to {data['ticks']}", flush=True)
        return
    rules = protocol(root)
    history = history_experiment(root, rules)
    print("History passed:", history["passed"], flush=True)
    if not history["passed"]:
        return
    short = [forecast_run(seed, SHORT) for seed in PREDICTION_SEEDS]
    passed = short_gate(short, rules)
    save(root / "short.json", dict(runs=short, passed=passed))
    print("Forecast passed:", passed, [r["windows"][-1]["nmse"] for r in short], flush=True)
    if not passed:
        return
    long_run = forecast_run(PREDICTION_SEEDS[0], LONG, root / "long_state.npz")
    save(root / "long.json", long_run)
    print("Long run completed:", long_run["windows"][-1], flush=True)


if __name__ == "__main__":
    main()
