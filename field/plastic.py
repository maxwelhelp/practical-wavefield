"""Paired pilot of masked reconstruction by the live recurrent operator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .dynamics import ACTIONS, Config, initial, step
from .model import Predictor


NODES = 64
MASK_SIZE = 16
HORIZONS = (1, 8)
GRIDS = {
    "initial": ((0.05, 0.15), (0.05, 0.30), (0.20, 0.15), (0.20, 0.30)),
    "conservative": ((0.0001, 0.003), (0.0001, 0.008), (0.001, 0.003),
                     (0.001, 0.008), (0.001, 0.02), (0.005, 0.02)),
}
MIN_GAIN = 0.05
MAX_FULL_HARM = 0.02


@dataclass(frozen=True)
class Bank:
    starts: np.ndarray
    actions: np.ndarray
    hidden: np.ndarray
    targets: np.ndarray


@dataclass
class Learning:
    state: np.ndarray
    residual: np.ndarray
    inputs: np.ndarray
    outcomes: np.ndarray


def stream(seed, key):
    return np.random.default_rng(np.random.SeedSequence([seed, 925, key]))


def masks(rng, count):
    return np.argsort(rng.random((count, NODES)), axis=1)[:, :MASK_SIZE]


def permitted_links(weights):
    allowed = weights != 0
    np.fill_diagonal(allowed, False)
    return allowed


def correction(weights, residual, allowed, u, outcome, hidden, alpha, rate, cap):
    """Differentiate the masked, one-step loss with the live outcome held fixed."""
    visible = u.copy()
    visible[hidden] = 0
    activation = np.tanh((weights + residual) @ visible)
    predicted = (1 - alpha) * visible + alpha * activation
    delta = (2 * alpha / len(hidden)) * (predicted[hidden] - outcome[hidden])
    gradients = (delta * (1 - activation[hidden] ** 2))[:, None] * visible
    rows = residual[hidden] - rate * gradients * allowed[hidden]
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    residual[hidden] = rows * (cap / np.maximum(cap, lengths))


def learn(config, weights, start, focus, hidden, rate, cap):
    residual = np.zeros_like(weights)
    allowed = permitted_links(weights)
    state = start.copy()
    inputs = np.empty((len(focus), NODES))
    outcomes = np.empty_like(inputs)
    for index, action in enumerate(focus):
        operator = weights + residual
        state = step(state, int(action), operator, config)
        for _ in range(6):
            state = step(state, 0, operator, config)
        inputs[index] = state
        state = step(state, 0, operator, config)
        outcomes[index] = state
        if rate:
            correction(weights, residual, allowed, inputs[index], state, hidden[index],
                       config.alpha, rate, cap)
    return Learning(state, residual, inputs, outcomes)


def shuffled_learning(config, weights, learned, hidden, rate, cap):
    residual = np.zeros_like(weights)
    allowed = permitted_links(weights)
    order = stream(config.seed, 4).permutation(len(hidden))
    for u, y, masked in zip(learned.inputs, learned.outcomes[order], hidden):
        correction(weights, residual, allowed, u, y, masked, config.alpha, rate, cap)
    return residual


def shuffled_links(weights, residual, seed):
    rng = stream(seed, 5)
    result = np.zeros_like(residual)
    for row, valid in enumerate(permitted_links(weights)):
        result[row, valid] = rng.permutation(residual[row, valid])
    return result


def batch_step(x, actions, operator, config):
    updated = np.empty_like(x)
    for action in np.unique(actions):
        keep = actions == action
        updated[keep] = step(x[keep], int(action), operator, config)
    return updated


def rollout(config, operator, starts, actions, revise=None):
    x = starts.copy()
    watched = []
    for tick in range(HORIZONS[-1]):
        following = batch_step(x, actions[:, tick], operator, config)
        if tick == 0 and revise is not None:
            following = revise(x, following)
        x = following
        if tick + 1 in HORIZONS:
            watched.append(x)
    return np.stack(watched, axis=1)


def shaped_schedule(rng, count):
    # The probe begins immediately before the eighth live tick. The next action
    # is the focus pulse at the start of the following eight-tick block.
    actions = np.zeros((count, HORIZONS[-1]), dtype=int)
    actions[:, 1] = rng.integers(ACTIONS, size=count)
    return actions


def independent_bank(config, weights, count, key):
    rng = stream(config.seed, key)
    x = rng.normal(0, 0.01, (count, NODES))
    for _ in range(96):
        x = batch_step(x, rng.integers(ACTIONS, size=count), weights, config)
        for _ in range(7):
            x = step(x, 0, weights, config)
    x = batch_step(x, rng.integers(ACTIONS, size=count), weights, config)
    for _ in range(6):
        x = step(x, 0, weights, config)
    actions = shaped_schedule(rng, count)
    return Bank(x, actions, masks(rng, count), rollout(config, weights, x, actions))


def continuation_bank(config, operator, start, count):
    # Both continuation sources receive the same new focus tape and masks.
    rng = stream(config.seed, 9)
    x = start.copy()
    for _ in range(32):
        x = step(x, int(rng.integers(ACTIONS)), operator, config)
        for _ in range(7):
            x = step(x, 0, operator, config)
    x = step(x, int(rng.integers(ACTIONS)), operator, config)
    for _ in range(6):
        x = step(x, 0, operator, config)
    actions = shaped_schedule(rng, count)
    starts = []
    for moves in actions:
        starts.append(x)
        for action in moves:
            x = step(x, int(action), operator, config)
    x = np.array(starts)
    return Bank(x, actions, masks(rng, count), rollout(config, operator, x, actions))


def hidden_flags(hidden):
    flags = np.zeros((len(hidden), NODES), dtype=bool)
    np.put_along_axis(flags, hidden, True, axis=1)
    return flags


def summarize(actual, expected, scale, hidden):
    error = ((actual - expected) / scale) ** 2
    rows = np.arange(len(actual))[:, None]
    return {
        "hidden_mse": [float(error[rows, horizon, hidden].mean()) for horizon in range(len(HORIZONS))],
        "all_mse": error.mean(axis=(0, 2)).tolist(),
        "energy": (actual**2).mean(axis=(0, 2)).tolist(),
        "spread": actual.var(axis=0).mean(axis=1).tolist(),
    }


def assess(config, operator, bank, scale, reader=None):
    flags = hidden_flags(bank.hidden)
    masked = np.where(flags, 0, bank.starts)

    def recover(x, y):
        return np.where(flags, reader(x, flags, y), y)

    reconstruction = rollout(config, operator, masked, bank.actions, None if reader is None else recover)
    full = rollout(config, operator, bank.starts, bank.actions)
    return {
        "masked": summarize(reconstruction, bank.targets, scale, bank.hidden),
        "full": summarize(full, bank.targets, scale, bank.hidden),
        "reference": summarize(bank.targets, bank.targets, scale, bank.hidden),
    }


def reader_controls(config, weights, fixed, learned, hidden):
    flags = hidden_flags(hidden)
    x = np.where(flags, 0, learned.inputs)
    means = learned.outcomes.mean(axis=0)
    linear = np.zeros((NODES + 1, NODES))
    augmented = np.column_stack((x, np.ones(len(x))))
    for channel, selected in enumerate(flags.T):
        linear[:, channel] = np.linalg.lstsq(augmented[selected], learned.outcomes[selected, channel],
                                             rcond=1e-5)[0]

    def average(inputs, _flags, _step):
        return np.broadcast_to(means, inputs.shape)

    def regression(inputs, _flags, _step):
        return inputs @ linear[:-1] + linear[-1]

    # The separate reader learns one-step residuals on the fixed-W0 history.
    # Visible channels receive zero loss. At test this reader intervenes once,
    # then the control field itself completes the same remaining schedule.
    model = Predictor(stream(config.seed, 6), 2 * NODES, NODES)
    visible = np.where(flags, 0, fixed.inputs)
    base = step(visible, 0, weights, config)
    net_inputs = np.column_stack((visible, flags)).astype(np.float32)
    outcomes = (fixed.outcomes - base).astype(np.float32)
    for features, residual, masked in zip(net_inputs, outcomes, flags):
        features = features[None, :]
        model.fit(features, np.where(masked, residual, model.predict(features)))

    def network(inputs, masks, next_step):
        features = np.column_stack((inputs, masks)).astype(np.float32)
        return next_step + model.predict(features)

    return {"mean_reader": average, "linear_reader": regression, "fixed_network_reader": network}


def change(measurements):
    baseline = np.array(measurements["fixed"]["masked"]["hidden_mse"])
    learned = np.array(measurements["plastic"]["masked"]["hidden_mse"])
    full_base = np.array(measurements["fixed"]["full"]["hidden_mse"])
    full_learned = np.array(measurements["plastic"]["full"]["hidden_mse"])
    all_base = np.array(measurements["fixed"]["full"]["all_mse"])
    all_learned = np.array(measurements["plastic"]["full"]["all_mse"])
    shuffled = np.array(measurements["shuffled_targets"]["masked"]["hidden_mse"])
    return {
        "relative_gain": ((baseline - learned) / np.maximum(baseline, 1e-15)).tolist(),
        "full_input_harm": np.maximum(full_learned - full_base, all_learned - all_base).tolist(),
        "advantage_over_shuffled_targets": (shuffled - learned).tolist(),
    }


def checkpoint(path, config, weights, fixed, learned, hidden, focus, scale, banks, rate, cap):
    arrays = {
        "weights": weights, "plastic_residual": learned.residual, "fixed_state": fixed.state,
        "plastic_state": learned.state, "training_inputs": learned.inputs,
        "training_outcomes": learned.outcomes, "training_hidden": hidden, "training_focus": focus,
        "channel_scale": scale, "episode_cursor": len(focus),
        "config_json": json.dumps(dict(asdict(config), learning_rate=rate, row_cap=cap)),
    }
    for name, bank in banks.items():
        for key in Bank.__dataclass_fields__:
            arrays[f"{name}_{key}"] = getattr(bank, key)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def prepare(seed, updates, count, with_calibration, bank_generation):
    config = Config(seed, strategy="random")
    weights, start = initial(config)
    calibration = independent_bank(config, weights, count, key=10) if with_calibration else None
    locked = independent_bank(config, weights, count, key=11 + bank_generation)
    focus = stream(seed, 1).integers(ACTIONS, size=updates)
    hidden = masks(stream(seed, 2), updates)
    fixed = learn(config, weights, start, focus, hidden, 0, 0)
    return config, weights, start, calibration, locked, focus, hidden, fixed


def evaluate_trial(trial, scale, rate, cap, count, folder):
    config, weights, start, _, locked, focus, hidden, fixed = trial
    learned = learn(config, weights, start, focus, hidden, rate, cap)
    operator = weights + learned.residual
    arms = {"fixed": weights, "plastic": operator,
            "shuffled_targets": weights + shuffled_learning(config, weights, learned, hidden, rate, cap),
            "shuffled_links": weights + shuffled_links(weights, learned.residual, config.seed)}
    readers = reader_controls(config, weights, fixed, learned, hidden)
    banks = {"fixed_origin": locked,
             "fresh_fixed": continuation_bank(config, weights, fixed.state, count),
             "fresh_plastic": continuation_bank(config, operator, learned.state, count)}
    results = {}
    for key, bank in banks.items():
        measurements = {name: assess(config, matrix, bank, scale) for name, matrix in arms.items()}
        measurements.update({name: assess(config, weights, bank, scale, reader)
                             for name, reader in readers.items()})
        results[key] = {"arms": measurements, "relative_to_fixed": change(measurements)}
    result = dict(seed=config.seed, max_row_norm=float(np.linalg.norm(learned.residual, axis=1).max()),
                  masked_bank_sources=results)
    checkpoint(folder / f"seed-{config.seed}.npz", config, weights, fixed, learned, hidden, focus, scale, banks, rate, cap)
    print(f"plastic seed={config.seed}: fixed-origin gain {results['fixed_origin']['relative_to_fixed']['relative_gain']}",
          flush=True)
    return result


def paired_summary(rows, protocol):
    common = [row["masked_bank_sources"]["fixed_origin"]["relative_to_fixed"] for row in rows]
    sample = stream(0, 14).integers(len(rows), size=(10000, len(rows)))
    metrics = {key: np.asarray([row[key] for row in common]) for key in common[0]}
    means = {key: values.mean(axis=0).tolist() for key, values in metrics.items()}
    intervals = {key: np.quantile(values[sample].mean(axis=1), [0.025, 0.975], axis=0).T.tolist()
                 for key, values in metrics.items()}
    return {
        "protocol": protocol, "runs": rows, "fixed_origin_means": means,
        "fixed_origin_paired_ci95_by_horizon": intervals,
        "fixed_origin_gate_by_horizon": [
            gain >= MIN_GAIN and cost_ci[1] <= MAX_FULL_HARM and gain_ci[0] > 0 and shuffle_ci[0] > 0
            for gain, cost_ci, gain_ci, shuffle_ci in zip(
                means["relative_gain"], intervals["full_input_harm"], intervals["relative_gain"],
                intervals["advantage_over_shuffled_targets"])
        ],
    }


def pilot(seeds, updates, count, folder, grid_name):
    # Disjoint RNG streams isolate the scale/tuning bank from the locked bank.
    bank_generation = int(grid_name == "conservative")
    trials = [prepare(seed, updates, count, with_calibration=True, bank_generation=bank_generation)
              for seed in seeds]
    scale = np.maximum(np.concatenate([trial[3].targets for trial in trials]).std(axis=(0, 1)), 0.01)

    tuning = []
    for rate, cap in GRIDS[grid_name]:
        losses, costs = [], []
        for config, weights, start, calibration, _, focus, hidden, _ in trials:
            result = learn(config, weights, start, focus, hidden, rate, cap)
            before = assess(config, weights, calibration, scale)
            after = assess(config, weights + result.residual, calibration, scale)
            losses.append(1 - np.mean(after["masked"]["hidden_mse"]) /
                          max(np.mean(before["masked"]["hidden_mse"]), 1e-15))
            costs.append(max(after["full"]["hidden_mse"] + after["full"]["all_mse"]))
        tuning.append(dict(rate=rate, row_cap=cap, mean_calibration_gain=float(np.mean(losses)),
                           max_calibration_full_harm=float(max(costs))))
    selected = max(tuning, key=lambda row: (row["max_calibration_full_harm"] <= MAX_FULL_HARM,
                                            row["mean_calibration_gain"]))
    rate, cap = selected["rate"], selected["row_cap"]
    protocol = {"seeds": seeds, "updates_per_seed": updates, "real_ticks_per_seed": updates * 8,
                "bank_size": count, "horizons": HORIZONS, "minimum_useful_gain": MIN_GAIN,
                "maximum_full_input_harm": MAX_FULL_HARM, "tuning_grid": tuning, "selected": selected,
                "channel_scale": scale.tolist(), "grid": grid_name, "locked_bank_generation": bank_generation,
                "learning_action_schedule": "one uniform pulse followed by seven idle ticks, shared across arms",
                "tuning_objective": "highest mean gain across both horizons with calibration full-input harm <= limit"}
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    rows = [evaluate_trial(trial, scale, rate, cap, count, folder) for trial in trials]
    return paired_summary(rows, protocol)


def evaluate_frozen(args):
    seed, updates, count, scale, rate, cap, folder, generation = args
    trial = prepare(seed, updates, count, with_calibration=False, bank_generation=generation)
    return evaluate_trial(trial, scale, rate, cap, count, folder)


def fixed_protocol(seeds, registered_path, folder, workers):
    registered = json.loads(registered_path.read_text())
    selected = registered["selected"]
    if set(registered["seeds"]).intersection(seeds):
        raise ValueError("pilot and confirmatory seeds must be disjoint")
    if selected["max_calibration_full_harm"] > registered["maximum_full_input_harm"]:
        raise ValueError("the pilot did not yield a configuration within the full-input harm guard")
    protocol = {key: value for key, value in registered.items() if key != "tuning_grid"}
    protocol.update(seeds=seeds, pilot_seeds=registered["seeds"], calibration_frozen_from=str(registered_path))
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    jobs = [(seed, protocol["updates_per_seed"], protocol["bank_size"], np.array(protocol["channel_scale"]),
             selected["rate"], selected["row_cap"], folder, protocol["locked_bank_generation"]) for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(evaluate_frozen, jobs))
    return paired_summary(rows, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    parser.add_argument("--updates", type=int, default=4096)
    parser.add_argument("--bank", type=int, default=128)
    parser.add_argument("--grid", choices=tuple(GRIDS), default="conservative")
    parser.add_argument("--use-protocol", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path, default=Path("results/plastic-pilot"))
    args = parser.parse_args()
    if args.updates < 64 or args.bank < 16:
        parser.error("--updates must be at least 64 and --bank at least 16")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("--seeds must be unique nonnegative numbers")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.use_protocol:
        result = fixed_protocol(args.seeds, args.use_protocol, args.output, args.workers)
    else:
        result = pilot(args.seeds, args.updates, args.bank, args.output, args.grid)
    temporary = args.output / ".metrics.tmp.json"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output / "metrics.json")


if __name__ == "__main__":
    main()
