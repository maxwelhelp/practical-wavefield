"""Stress tests for changing causal paths and local learning-progress signals."""
import argparse
from pathlib import Path

import numpy as np

from .active_wave import AMPLITUDE, PAIRS, SIGNS, WIDTH, contrast, save
from .vector_polarization import rotation
from .vector_wave import DIM, mixer


SEEDS = range(9900, 9932)
LENGTH = 110
ROUNDS = 4
POLICIES = ("adaptive", "no_forgetting", "fixed_order", "random")


def plant_map(seed, strongest, secondary, nonlinear=True):
    rng = np.random.default_rng(seed)
    axes = rotation(rng, DIM)
    legal = axes[:, :WIDTH]
    outputs = axes[:, WIDTH:WIDTH+2]
    result = []
    a, b = PAIRS[strongest]
    c, d = PAIRS[secondary]
    primary_axes = np.column_stack((legal[:, a], legal[:, b], outputs[:, 0]))
    secondary_axes = np.column_stack((legal[:, c], legal[:, d], outputs[:, 1]))
    for candidate in PAIRS:
        inputs = AMPLITUDE * (SIGNS @ legal[:, candidate].T)
        waves = []
        for pulse in inputs:
            x, _, _ = mixer(pulse, primary_axes, strength=.34 if nonlinear else 0)
            x, _, _ = mixer(x, secondary_axes, strength=.11 if nonlinear else 0)
            waves.append(x)
        response = contrast(np.array(waves)) @ outputs
        result.append(np.linalg.norm(response) / AMPLITUDE**2)
    return np.array(result)


def path_task(seed, sigma, nonlinear):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 13]))
    routes = rng.choice(len(PAIRS), size=3, replace=False)
    side = [int(rng.choice(np.flatnonzero(np.arange(len(PAIRS)) != main))) for main in routes]
    maps = [plant_map(seed, main, other, nonlinear) for main, other in zip(routes, side)]
    schedule = np.repeat([0, 1, 2, 0], LENGTH)
    disturbance = rng.normal(0, sigma, (len(schedule), len(PAIRS)))
    order = rng.permutation(len(PAIRS))
    maximum = max(float(m.max()) for m in maps) if nonlinear else 1
    rows = {}
    for name in POLICIES:
        means = np.zeros(len(PAIRS))
        information = np.zeros(len(PAIRS))
        scores = []
        claims = []
        random = np.random.default_rng(np.random.SeedSequence([seed, 21]))
        for t, regime in enumerate(schedule):
            if name == "random":
                action = int(random.integers(len(PAIRS)))
            elif name == "fixed_order":
                action = int(order[t % len(order)])
            else:
                # A forgotten observation releases exploration on its route.
                indices = means + .20 / np.sqrt(information + .12)
                action = int(np.argmax(indices))
            actual = maps[regime][action]
            observed = actual + disturbance[t, action]
            if name == "adaptive":
                information *= .963
                means *= .975
            information[action] += 1
            means[action] += (observed - means[action]) / max(information[action], 1)
            best = int(np.argmax(means))
            confidence = means[best] - 2.4 * sigma / np.sqrt(max(information[best], 1))
            claims.append((bool(confidence > .10), best == routes[regime]))
            scores.append(actual / max(maximum, 1e-15))
        variants = []
        for j in range(ROUNDS):
            a = j*LENGTH
            b = (j+1)*LENGTH
            accepted = [(strong, right) for strong, right in claims[a:b] if strong]
            variants.append(dict(yield_fraction=float(np.mean(scores[a:b])),
                                 late_yield=float(np.mean(scores[b-20:b])),
                                 correct_confident=float(sum(right for _, right in accepted)/LENGTH),
                                 declared=float(len(accepted)/LENGTH)))
        rows[name] = variants
    return rows


POLICIES_CURIOSITY = ("uniform", "surprise", "progress", "boredom")


def curiosity_task(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8]))
    steps = 2400
    key_count = 24
    task_count = 4
    keys = rng.integers(key_count, size=(steps, task_count))
    values = np.vstack((np.full(key_count, .04), np.full(key_count, .5),
                        np.where(rng.random(key_count) < .5, .1, .9),
                        np.where(rng.random(key_count) < .5, .18, .82)))
    real_prob = np.broadcast_to(values, (steps, *values.shape)).copy()
    real_prob[:1000, 3] = .5
    results = rng.random(keys.shape) < real_prob[np.arange(steps)[:, None],
                                                np.arange(task_count), keys]
    rows = {}
    for mode in POLICIES_CURIOSITY:
        probability = np.full((task_count, key_count), .5)
        probability[0] = .04
        previous = probability.copy()
        recent = np.zeros(task_count)
        surprise = np.ones(task_count)*.7
        choices = np.zeros((2, task_count), dtype=int)
        evaluation = []
        trials = np.random.default_rng(np.random.SeedSequence([seed, 22]))
        for t in range(steps):
            epsilon = .19
            if mode == "boredom":
                epsilon += .56 * np.exp(-80 * np.maximum(recent, 0).mean())
            if mode == "uniform" or trials.random() < epsilon:
                action = int(trials.integers(task_count))
            elif mode == "surprise":
                action = int(np.argmax(surprise))
            else:
                action = int(np.argmax(recent + trials.normal(0, .002, task_count)))
            case = keys[t, action]
            actual = results[t, action]
            current = probability[action, case]
            before = previous[action, case]
            latest_loss = -np.log(current if actual else 1-current)
            older_loss = -np.log(before if actual else 1-before)
            recent *= .995
            recent[action] += .037*(older_loss-latest_loss-recent[action])
            surprise[action] += .037*(latest_loss-surprise[action])
            probability[action, case] += .18*(actual-current)
            probability[action, case] = np.clip(probability[action, case], .015, .985)
            choices[int(t >= 1000), action] += 1
            if (t+1)%80 == 0:
                previous = probability.copy()
            if t in (999, steps-1):
                true = real_prob[t]
                loss = -(true*np.log(probability) + (1-true)*np.log(1-probability))
                evaluation.append(loss.mean(axis=1).tolist())
        rows[mode] = dict(choices=choices.tolist(), independent_log_loss=evaluation)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/field_campaign/adaptation.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    paths = {}
    for label, sigma, nonlinear in (("moderate_noise", .07, True), ("high_noise", .17, True),
                                    ("linear_control", .07, False)):
        trials = [path_task(seed, sigma, nonlinear) for seed in SEEDS]
        paths[label] = {policy: [
            {key: float(np.mean([r[policy][i][key] for r in trials])) for key in trials[0][policy][i]}
            for i in range(ROUNDS)] for policy in POLICIES}
    routes = [curiosity_task(seed) for seed in SEEDS]
    curiosity = {policy: dict(
        choices=np.mean([r[policy]["choices"] for r in routes], axis=0).tolist(),
        independent_log_loss=np.mean([r[policy]["independent_log_loss"] for r in routes], axis=0).tolist())
        for policy in POLICIES_CURIOSITY}
    save(args.output, dict(seeds=list(SEEDS), paths=paths, curiosity=curiosity, route_interval=LENGTH,
                           route_order=["first", "second", "third", "first"],
                           curiosity_tasks=["known_low_entropy", "noise", "learnable", "late_learnable"]))


if __name__ == "__main__":
    main()
