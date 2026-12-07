"""Online primitive learning. This module never imports the evaluator."""
from dataclasses import dataclass

import numpy as np

from .dynamics import ACTIONS, CONTEXT, OBS, context, episode, history, initial
from .model import Predictor


@dataclass
class Record:
    x: np.ndarray
    context: np.ndarray
    action: int
    probabilities: np.ndarray
    prediction: np.ndarray
    older_prediction: np.ndarray
    target: np.ndarray
    held_out: bool
    mechanism: str


class Trainer:
    def __init__(self, config):
        self.config = config
        self.weights, self.x = initial(config)
        self.memory = history(self.x)
        self.choice_rng, self.batch_rng, self.model_rng = [
            np.random.default_rng(np.random.SeedSequence([config.seed, key]))
            for key in (1, 2, 3)
        ]
        self.predictor = Predictor(self.model_rng, CONTEXT + ACTIONS)
        self.older = [p.copy() for p in self.predictor.params]
        self.observation_scale = np.ones(8)
        self.scale = np.ones((2, 8))
        self.inputs = np.empty((4096, CONTEXT + ACTIONS), dtype=np.float32)
        self.targets = np.empty((4096, 16), dtype=np.float32)
        self.training_count = 0
        self.review_context = np.empty((512, CONTEXT), dtype=np.float32)
        self.review_action = np.empty(512, dtype=int)
        self.review_scores = np.empty((512, 3))
        self.review_count = 0
        self.calibration = []
        self.n = 0
        self.nonexploratory = 0
        self.phase_tied_actions = None

    def normalized(self, contexts):
        return np.concatenate((
            contexts[..., :32] / np.tile(self.observation_scale, 4),
            contexts[..., 32:],
        ), axis=-1).astype(np.float32)

    def candidate_inputs(self, contexts):
        contexts = self.normalized(np.atleast_2d(contexts))
        return np.concatenate((
            np.repeat(contexts[:, None, :], ACTIONS, axis=1),
            np.broadcast_to(np.eye(ACTIONS, dtype=np.float32), (len(contexts), ACTIONS, ACTIONS)),
        ), axis=-1)

    def neighborhood(self, c):
        count = min(self.review_count, 512)
        if not count:
            return np.zeros((ACTIONS, 3)), np.zeros(ACTIONS, dtype=int)
        distance = np.sum((self.normalized(c) - self.review_context[:count])**2, axis=1)
        actions = self.review_action[:count]
        order = np.lexsort((distance, actions))
        available = np.bincount(actions, minlength=ACTIONS)
        offsets = np.cumsum(available) - available
        near = order[np.arange(count) - offsets[actions[order]] < 8]
        totals = np.zeros((ACTIONS, 3))
        np.add.at(totals, actions[near], self.review_scores[near])
        return totals, np.minimum(available, 8)

    def scores(self, c):
        totals, counts = self.neighborhood(c)
        means = totals[:, 0] / np.maximum(counts, 1)
        return means * (counts / (counts + 8)), (counts == 8) & (totals[:, 1] < totals[:, 2])

    def select(self, c, guesses):
        uniform = np.full(ACTIONS, 1 / ACTIONS)
        strategy = self.config.strategy
        if self.n < self.config.warmup or strategy in {"random", "frozen"}:
            return self.choice_rng.integers(ACTIONS), uniform, "uniform"
        if strategy in {"replay", "shuffled"}:
            action = int(self.phase_tied_actions[self.n])
            return action, np.eye(ACTIONS)[action], "replay"
        totals, counts = self.neighborhood(c)
        if strategy == "error":
            scores = totals[:, 1] / (counts + 8)
        else:
            scores = (totals[:, 0] / np.maximum(counts, 1)) * (counts / (counts + 8))
        mastered = (counts == 8) & (totals[:, 1] < totals[:, 2])
        use_exploitation = strategy == "adaptive" and (self.nonexploratory + 1) % 4 == 0
        mastered[0] = False
        if use_exploitation and mastered.any():
            effects = np.linalg.norm(guesses[:, 8:] - guesses[0, 8:], axis=1)
            scores = np.where(mastered, effects, -np.inf)
        best = np.flatnonzero(scores == scores.max())
        probabilities = 0.25 * uniform
        probabilities[best] += 0.75 / len(best)
        if self.choice_rng.random() < 0.25:
            return self.choice_rng.integers(ACTIONS), probabilities, "explore"
        self.nonexploratory += 1
        return self.choice_rng.choice(best), probabilities, "effect" if use_exploitation and mastered.any() else "progress"

    def advance(self):
        if self.n % 128 == 0:
            self.older = [p.copy() for p in self.predictor.params]
        old_x = self.x
        c = context(*self.memory)
        inputs = self.candidate_inputs(c)[0]
        guesses = self.predictor.predict(inputs)
        action, probabilities, mechanism = self.select(c, guesses)
        held_out = (self.n + 1) % 8 == 0
        older = self.predictor.predict(inputs[action], self.older) if held_out else np.full(16, np.nan)
        self.x, self.memory, target = episode(old_x, action, self.weights, self.config)
        prediction = (guesses[action].reshape(2, 8) * self.scale).copy()
        older = (older.reshape(2, 8) * self.scale).copy()
        self.n += 1
        if self.n <= self.config.warmup:
            self.calibration.append((c[:32].reshape(4, 8).copy(), target.copy(), action, held_out))
            if self.n == self.config.warmup:
                self.calibrate()
        elif held_out:
            self.review(c, action, prediction, older, target)
        else:
            self.insert(inputs[action], target)
        size = min(self.training_count, 4096)
        if size >= 32 and self.config.strategy != "frozen":
            ids = self.batch_rng.choice(size, 32, replace=False)
            targets = self.targets[ids]
            if self.config.strategy == "shuffled":
                actions = np.argmax(self.inputs[:size, -ACTIONS:], axis=1)
                source_ids = ids.copy()
                for action_id in np.unique(actions[ids]):
                    pool = np.flatnonzero(actions == action_id)
                    mask = actions[ids] == action_id
                    offset = self.batch_rng.integers(1, len(pool)) if len(pool) > 1 else 0
                    positions = np.searchsorted(pool, ids[mask])
                    source_ids[mask] = pool[(positions + offset) % len(pool)]
                targets = self.targets[source_ids]
            self.predictor.fit(self.inputs[ids], targets)
        return Record(old_x, c, action, probabilities, prediction, older, target, held_out, mechanism)

    def calibrate(self):
        observations, targets, actions, held_out = zip(*self.calibration)
        self.observation_scale = np.maximum(np.std(np.concatenate(observations), axis=0), 0.01)
        self.scale = np.maximum(np.std(targets, axis=0), 0.01)
        for obs, target, action, reserve in self.calibration:
            if not reserve:
                self.insert(self.candidate_inputs(context(obs, np.zeros(3, dtype=int)))[0, action], target)
        self.warm_contexts = np.array([
            self.normalized(context(obs, np.zeros(3, dtype=int))) for obs in observations
        ])
        self.calibration.clear()

    def insert(self, inputs, target):
        index = self.training_count % 4096
        self.inputs[index] = inputs
        self.targets[index] = (target / self.scale).ravel()
        self.training_count += 1

    def review(self, c, action, prediction, older, target):
        index = self.review_count % 512
        self.review_context[index] = self.normalized(c)
        self.review_action[index] = action
        current_error = np.mean(((prediction - target) / self.scale)**2)
        older_error = np.mean(((older - target) / self.scale)**2)
        persistence = np.mean((target / self.scale)**2)
        self.review_scores[index] = older_error - current_error, current_error, persistence
        self.review_count += 1

    def predict(self, contexts):
        guesses = self.predictor.predict(self.candidate_inputs(contexts))
        return guesses.reshape(-1, ACTIONS, 2, 8) * self.scale
