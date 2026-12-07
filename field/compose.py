"""Continued learning with reusable operations and budgeted flat controls."""
import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
import copy

import numpy as np

from .dynamics import ACTIONS, CONTEXT, OBS, context, episode
from .model import Predictor
from .run import load, write_segment


PRIMITIVES = tuple((action,) for action in range(ACTIONS))
LOOKAHEAD = 16
MAX_LENGTH = 4


def variants(left, right):
    return (left + right, left + (0,) * len(right),
            (0,) * len(left) + right, (0,) * (len(left) + len(right)))


@dataclass
class Candidate:
    center: np.ndarray
    last: int
    samples: tuple
    reviews: int = 0

    @classmethod
    def create(cls, center, last):
        return cls(center, last, tuple([] for _ in range(4)))

    def contrast(self, scale):
        count = min(map(len, self.samples))
        if self.reviews >= 5 or count < 16 * (2 ** self.reviews):
            return None
        self.reviews += 1
        count = 16 * (2 ** (self.reviews - 1))
        raw = [np.array(branch[:count]) / scale for branch in self.samples]
        first = [branch[:len(branch) // 2] for branch in raw]
        second = [branch[len(branch) // 2:] for branch in raw]
        means = [branch.mean(axis=0) for branch in first]
        direction = means[0] - means[1] - means[2] + means[3]
        norm = np.linalg.norm(direction)
        if norm <= 1e-12:
            return None
        scores = [branch @ (direction / norm) for branch in second]
        gain = sum(sign * values.mean() for sign, values in zip((1, -1, -1, 1), scores))
        variance = sum(values.var(ddof=1) / len(values) for values in scores)
        lower = gain - 2.37 * np.sqrt(variance)
        if lower > 0 and gain > 0.25 * scores[-1].std(ddof=1):
            return float(lower), direction / norm
        return None


@dataclass
class CompositionRecord:
    x: np.ndarray
    context: np.ndarray
    action: np.ndarray
    probabilities: np.ndarray
    prediction: np.ndarray
    older_prediction: np.ndarray
    target: np.ndarray
    held_out: bool
    mechanism: str
    offered: np.ndarray
    tick: int
    eligible: str


def padded(operations):
    values = np.full((len(operations), MAX_LENGTH), -1, dtype=np.int8)
    for i, operation in enumerate(operations):
        values[i, :len(operation)] = operation
    return values


class Composer:
    def __init__(self, primitive, strategy, budget, dictionary_schedule=()):
        self.primitive = primitive
        self.config = primitive.config
        self.strategy = strategy
        self.weights = primitive.weights
        self.scale = primitive.scale
        self.x = primitive.x.copy()
        self.memory = copy.deepcopy(primitive.memory)
        self.rng = np.random.default_rng(np.random.SeedSequence([self.config.seed, 6]))
        self.long = Predictor(self.rng, CONTEXT + MAX_LENGTH * (ACTIONS + 1) + 1)
        self.inputs = np.zeros((4096, self.long.params[0].shape[0]), dtype=np.float32)
        self.targets = np.zeros((4096, 16), dtype=np.float32)
        self.learned = 0
        self.n = 0
        self.ticks = 0
        self.budget = budget
        self.model_evaluations = 0
        self.candidates = {}
        self.library = {}
        self.confirmations = []
        self.discovery = {}
        self.nominations = []
        self.dictionary_schedule = dictionary_schedule
        self.evictions = []
        self.random_dictionary = tuple(self.random_plans(LOOKAHEAD))
        self.repeats = defaultdict(deque)
        self.order = deque()
        self.last = None
        self.old = [p.copy() for p in self.long.params]
        warm = primitive.warm_contexts
        i, j = self.rng.integers(len(warm), size=(2, 2048))
        self.threshold = np.quantile(np.sum((warm[i] - warm[j])**2, axis=1), 0.25)

    def random_plans(self, count, max_length=4, exclude=()):
        plans = list(exclude)
        while len(plans) < count + len(exclude):
            length = int(self.rng.integers(2, max_length + 1))
            candidate = tuple(map(int, self.rng.integers(ACTIONS, size=length)))
            if candidate not in plans:
                plans.append(candidate)
        return plans[len(exclude):]

    def encoded(self, c, operations):
        actions = padded(operations)
        encoding = np.eye(ACTIONS + 1, dtype=np.float32)[actions + 1].reshape(len(actions), -1)
        length = (actions >= 0).sum(axis=1, keepdims=True).astype(np.float32)
        return np.concatenate((np.broadcast_to(self.primitive.normalized(c), (len(actions), CONTEXT)),
                               encoding, length / MAX_LENGTH), axis=1)

    def estimate(self, c, operations):
        outputs = np.empty((len(operations), 2, 8))
        short = [i for i, operation in enumerate(operations) if len(operation) == 1]
        if short:
            outputs[short] = self.primitive.predict(c)[0, [operations[i][0] for i in short]]
        long = [i for i, operation in enumerate(operations) if len(operation) > 1]
        if long:
            inputs = self.encoded(c, [operations[i] for i in long])
            outputs[long] = self.long.predict(inputs).reshape(-1, 2, 8) * self.scale
        return outputs

    def offered(self, maximum):
        if maximum == 1:
            return list(PRIMITIVES)
        if self.strategy == "hierarchy":
            return list(PRIMITIVES) + [branch for branch in self.library if len(branch) <= maximum]
        elif self.strategy == "dictionary":
            size = sum(delta for tick, delta in self.dictionary_schedule if tick <= self.ticks)
            stored = [branch for branch in self.random_dictionary[:size] if len(branch) <= maximum]
        else:
            stored = []
        plans = stored + self.random_plans(LOOKAHEAD - len(stored), maximum, tuple(stored))
        return list(PRIMITIVES) + plans

    def probe(self, c, maximum):
        if self.n % 5 or self.strategy != "hierarchy":
            return None
        for pair, candidate in sorted(self.candidates.items(), key=lambda item: item[1].last):
            if (candidate.reviews < 5 and sum(map(len, pair)) <= maximum
                    and np.sum((c - candidate.center)**2) <= self.threshold):
                candidate.last = self.n
                return pair, candidate
        return None

    def nominate(self, previous, current):
        if previous is None or self.strategy != "hierarchy":
            return
        left, c = previous
        if not any(left) or not any(current) or len(left) + len(current) > MAX_LENGTH:
            return
        pair = left, current
        if left + current in self.library:
            return
        while self.order and self.order[0][0] < self.n - 4096:
            _, expired = self.order.popleft()
            self.repeats[expired].popleft()
            if not self.repeats[expired]:
                del self.repeats[expired]
        visits = self.repeats[pair]
        visits.append(c)
        self.order.append((self.n, pair))
        if pair not in self.candidates and len(visits) >= 8:
            distances = np.sum((np.array(visits) - c)**2, axis=1)
            if np.count_nonzero(distances <= self.threshold) >= 8:
                if len(self.candidates) == 32:
                    oldest = min(self.candidates, key=lambda key: self.candidates[key].last)
                    del self.candidates[oldest]
                self.candidates[pair] = Candidate.create(c, self.n)
                self.nominations.append((self.ticks, pair))

    def advance(self, stop):
        maximum = min(MAX_LENGTH, (stop - self.ticks) // 8)
        if maximum < 1:
            raise ValueError("Composition budgets must be multiples of eight ticks")
        if self.n % 128 == 0:
            self.old = [p.copy() for p in self.long.params]
        raw = context(*self.memory)
        c = self.primitive.normalized(raw)
        initial = self.x
        eligible = self.probe(c, maximum)
        operations = self.offered(maximum)
        if eligible is not None:
            pair, candidate = eligible
            operations = list(variants(*pair))
            probabilities = np.full(4, 0.25)
            chosen = int(self.rng.integers(4))
            mechanism = "probe"
        else:
            predictions = self.estimate(raw, operations)
            same_length_idle = self.estimate(raw, [(0,) * length for length in range(1, maximum + 1)])
            self.model_evaluations += len(operations) + maximum
            contrasts = predictions[:, 1] - same_length_idle[[len(op) - 1 for op in operations], 1]
            scores = np.linalg.norm(contrasts / self.scale[1], axis=1)
            best = np.flatnonzero(scores == scores.max())
            probabilities = np.full(len(operations), 0.25 / len(operations))
            probabilities[best] += 0.75 / len(best)
            chosen = int(self.rng.integers(len(operations)) if self.rng.random() < 0.25
                         else self.rng.choice(best))
            mechanism = "plan"
        operation = operations[chosen]
        prediction = self.estimate(raw, [operation])[0] if eligible is not None else predictions[chosen]
        self.model_evaluations += int(eligible is not None)
        held_out = (self.n + 1) % 8 == 0
        older = np.full((2, 8), np.nan)
        if held_out and len(operation) > 1:
            older = self.long.predict(self.encoded(raw, [operation]), self.old).reshape(2, 8) * self.scale
        targets = []
        middle = (len(operation) + 1) // 2
        for index, action in enumerate(operation, 1):
            self.x, self.memory, primitive_targets = episode(self.x, action, self.weights, self.config)
            if index == middle:
                targets.append(self.x[OBS] - initial[OBS] if len(operation) > 1 else primitive_targets[0])
        targets = np.array([targets[0], self.x[OBS] - initial[OBS]])
        self.n += 1
        self.ticks += 8 * len(operation)
        if eligible is not None:
            if len(candidate.samples[chosen]) < 256:
                candidate.samples[chosen].append(self.x[OBS].copy())
            contrast = candidate.contrast(self.scale[1])
            if contrast is not None:
                gain, direction = contrast
                if len(self.library) == LOOKAHEAD:
                    removed = min(self.library, key=lambda key: self.library[key][0])
                    self.evictions.append((self.ticks, removed))
                    del self.library[removed]
                self.library[pair[0] + pair[1]] = (gain, pair, c.copy())
                self.confirmations.append((self.ticks, pair, gain))
                self.discovery[self.ticks, pair] = (candidate.center.copy(), direction)
                del self.candidates[pair]
            self.last = None
        else:
            mastered = operation in self.library
            if len(operation) == 1:
                mastered = self.primitive.scores(raw)[1][operation[0]]
            if mastered:
                self.nominate(self.last, operation)
            self.last = (operation, c) if mastered else None
        if len(operation) > 1 and not held_out:
            index = self.learned % 4096
            self.inputs[index] = self.encoded(raw, [operation])[0]
            self.targets[index] = (targets / self.scale).ravel()
            self.learned += 1
        if self.learned >= 32:
            batch = self.rng.choice(min(self.learned, 4096), 32, replace=False)
            self.long.fit(self.inputs[batch], self.targets[batch])
        return CompositionRecord(initial, raw, padded([operation])[0], probabilities, prediction,
                                 older, targets, held_out, mechanism, padded(operations), self.ticks,
                                 str(eligible[0]) if eligible else "")


def run_composition(primitive, strategy, ticks, output, hierarchy=None):
    if ticks < 32 or ticks % 32:
        raise ValueError("Composition budget must be a positive multiple of 32")
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(output.glob("segment-*"))
    if checkpoints:
        composer = load(checkpoints[-1] / "state.pkl")
        if composer.strategy != strategy or composer.budget != ticks:
            raise ValueError("Checkpoint strategy or budget differs")
    else:
        schedule = ()
        if hierarchy is not None:
            reference = load(hierarchy)
            schedule = sorted([(tick, 1) for tick, *_ in reference.confirmations]
                              + [(tick, -1) for tick, _ in reference.evictions])
        composer = Composer(load(primitive), strategy, ticks, schedule)
    if not hasattr(composer, "discovery"):
        composer.discovery, composer.nominations = {}, []
    for stop in range(0, ticks + 1, ticks // 4):
        if (output / f"segment-{stop:07}").exists():
            continue
        records = []
        while composer.ticks < stop:
            records.append(composer.advance(stop))
        write_segment(output, stop, composer, records)
        print(f"{output} {stop}/{ticks} ticks, {len(composer.confirmations)} confirmations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primitive", type=Path)
    parser.add_argument("--strategy", choices=("hierarchy", "flat", "dictionary"), required=True)
    parser.add_argument("--ticks", type=int, default=640000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hierarchy", type=Path)
    args = parser.parse_args()
    if args.strategy == "dictionary" and args.hierarchy is None:
        parser.error("--hierarchy is required to match the dictionary size trajectory")
    run_composition(args.primitive, args.strategy, args.ticks, args.output, args.hierarchy)


if __name__ == "__main__":
    from .compose import main as cli_main

    cli_main()
