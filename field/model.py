"""A small conditional predictor and its checkpointable Adam state."""
import numpy as np


class Predictor:
    def __init__(self, rng, inputs, outputs=16):
        layers = (inputs, 64, 64, outputs)
        self.params = []
        for before, after in zip(layers, layers[1:]):
            self.params.extend([
                rng.normal(0, (2 / (before + after)) ** 0.5, (before, after)).astype(np.float32),
                np.zeros(after, dtype=np.float32),
            ])
        self.first = [np.zeros_like(p) for p in self.params]
        self.second = [np.zeros_like(p) for p in self.params]
        self.updates = 0

    def predict(self, inputs, params=None):
        w1, b1, w2, b2, w3, b3 = self.params if params is None else params
        first = np.tanh(inputs @ w1 + b1)
        second = np.tanh(first @ w2 + b2)
        return second @ w3 + b3

    def fit(self, inputs, targets):
        w1, b1, w2, b2, w3, b3 = self.params
        first = np.tanh(inputs @ w1 + b1)
        second = np.tanh(first @ w2 + b2)
        error = (second @ w3 + b3 - targets) * (2 / targets.size)
        middle = (error @ w3.T) * (1 - second**2)
        start = (middle @ w2.T) * (1 - first**2)
        grads = (inputs.T @ start, start.sum(0), first.T @ middle,
                 middle.sum(0), second.T @ error, error.sum(0))
        self.updates += 1
        correction = 0.001 * np.sqrt(1 - 0.999**self.updates) / (1 - 0.9**self.updates)
        for param, mean, variance, grad in zip(self.params, self.first, self.second, grads):
            mean *= 0.9
            mean += 0.1 * grad
            variance *= 0.999
            variance += 0.001 * grad**2
            param -= correction * mean / (np.sqrt(variance) + 1e-8)
