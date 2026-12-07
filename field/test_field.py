"""Regression checks for the experimental boundaries and exact continuation."""
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .compose import Candidate, Composer, variants
from .dynamics import Config, OBS, episode, initial, plan, step
from .evaluate import bank, branches, measurements
from .mirror import causal_effects, orient
from .run import load, run
from .train import Trainer


class FieldTests(unittest.TestCase):
    def test_transition_and_measurement_boundary(self):
        config = Config(100)
        weights, x = initial(config)
        np.testing.assert_allclose(weights.sum(axis=1), 0, atol=1e-14)
        np.testing.assert_array_equal((weights != 0).sum(axis=1), 8)
        self.assertAlmostEqual(max(abs(np.linalg.eigvals(weights))), config.radius)
        np.testing.assert_array_equal(step(x, 1, weights, Config(100, alpha=0))[OBS], x[OBS])
        self.assertAlmostEqual(np.linalg.norm(step(x, 1, weights, Config(100, alpha=0))), np.linalg.norm(x))
        result, recent, targets = episode(x, 1, weights, config)
        np.testing.assert_array_equal(result, plan(x, (1,), weights, config))
        np.testing.assert_array_equal(recent[0][-1], result[OBS])
        np.testing.assert_array_equal(targets[1], result[OBS] - x[OBS])

    def test_evaluation_uses_closed_branches_without_state_mutation(self):
        model = Trainer(Config(100, warmup=32))
        for _ in range(80):
            model.advance()
        before = pickle.dumps(model)
        states, contexts = bank(model, 12)
        actual = branches(model, states)
        perfect = measurements(model, states, contexts, actual, actual)
        self.assertEqual(perfect["q"], [1, 1])
        self.assertEqual(perfect["goal_error"], 0)
        self.assertEqual(before, pickle.dumps(model))

    def test_exact_mirror_keeps_history_actions_and_reverses_field_effects(self):
        model = Trainer(Config(100))
        states, contexts = bank(model, 8)
        x, original, mirrored = orient(states, contexts, states[0])
        np.testing.assert_array_equal(mirrored[:, :32], -original[:, :32])
        np.testing.assert_array_equal(mirrored[:, 32:], original[:, 32:])
        np.testing.assert_allclose(causal_effects(branches(model, -x)),
                                   -causal_effects(branches(model, x)), atol=1e-13)

    def test_reserved_reviews_excluded_from_gradient_buffer(self):
        model = Trainer(Config(100, warmup=32))
        records = [model.advance() for _ in range(96)]
        self.assertEqual(model.training_count, 84)
        self.assertEqual(model.review_count, 8)
        self.assertEqual(sum(record.held_out for record in records), 12)
        np.testing.assert_allclose([sum(record.probabilities) for record in records], 1)

    def test_exact_resume(self):
        config = Config(100, warmup=32)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            run(config, 64, path / "resumed", segments=1)
            run(config, 128, path / "resumed", segments=2)
            run(config, 128, path / "continuous", segments=1)
            filename = "segment-0000128/state.pkl"
            resumed = load(path / "resumed" / filename)
            direct = load(path / "continuous" / filename)
            self.assertEqual(resumed.choice_rng.bit_generator.state, direct.choice_rng.bit_generator.state)
            np.testing.assert_array_equal(resumed.x, direct.x)
            for a, b in zip(resumed.predictor.params, direct.predictor.params):
                np.testing.assert_array_equal(a, b)

    def test_shuffled_control_keeps_the_adaptive_trajectory(self):
        active = Trainer(Config(100, warmup=32))
        tape = np.array([active.advance().action for _ in range(128)])
        control = Trainer(Config(100, strategy="shuffled", warmup=32))
        control.phase_tied_actions = tape
        self.assertEqual([control.advance().action for _ in tape], tape.tolist())
        np.testing.assert_array_equal(control.x, active.x)
        self.assertEqual(control.predictor.updates, active.predictor.updates)

    def test_equal_length_four_branch_probe_and_split_filter(self):
        self.assertEqual(variants((1, 2), (3,)), ((1, 2, 3), (1, 2, 0), (0, 0, 3), (0, 0, 0)))
        candidate = Candidate.create(np.zeros(83), 0)
        for arm, samples in enumerate(candidate.samples):
            samples.extend([np.ones(8) * (arm == 0)] * 16)
        self.assertGreater(candidate.contrast(np.ones(8))[0], 0)
        candidate.reviews = 0
        candidate.samples[0][8:] = [np.zeros(8)] * 8
        self.assertIsNone(candidate.contrast(np.ones(8)))

    def test_composition_respects_tick_budget_and_keeps_primitive_head(self):
        model = Trainer(Config(100, warmup=32))
        for _ in range(64):
            model.advance()
        composer = Composer(model, "flat", 640)
        snapshot = pickle.dumps(model)
        while composer.ticks < 640:
            record = composer.advance(640)
            self.assertAlmostEqual(sum(record.probabilities), 1)
        self.assertEqual(composer.ticks, 640)
        self.assertEqual(pickle.dumps(model), snapshot)


if __name__ == "__main__":
    unittest.main()
