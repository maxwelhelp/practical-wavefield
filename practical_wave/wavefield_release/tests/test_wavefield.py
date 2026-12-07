import unittest
from pathlib import Path

import numpy as np

from wavefield.audit import eligibility, evaluate, memory, score_change
from wavefield.content import ContentConfig
from wavefield.data import PROFILES, episode, profiles
from wavefield.echo_probe import DECAY, OUTPUTS, launch, plan
from wavefield.matched import MatchedProbe
from wavefield.pump import PumpConfig, settle
from wavefield.system import FieldSession, load_system
from wavefield.train import routing_loss
from wavefield.wave_echo_fast import backprop_gradient


class WavefieldTests(unittest.TestCase):
    def test_route_loss_seed_matches_end_to_end_finite_difference(self):
        model = plan()
        x = launch(PROFILES.astype(complex))
        w = np.linspace(0.04, 0.3, len(model.plan) // 8)
        target = np.arange(4)
        output = model.emit(x, w, DECAY)
        _, seed = routing_loss(output, target)
        gradient = backprop_gradient(model, x, output - 0.5 * seed, w, DECAY, OUTPUTS)
        index = int(np.argmax(abs(gradient)))
        delta = np.zeros_like(w)
        delta[index] = 1e-5
        hi = routing_loss(model.emit(x, w + delta, DECAY), target)[0]
        lo = routing_loss(model.emit(x, w - delta, DECAY), target)[0]
        self.assertAlmostEqual(gradient[index], (hi - lo) / (2e-5), places=7)

    def test_shared_reservoir_remains_nonnegative_and_conserves_accounted_energy(self):
        scores = np.array([[0.84, 0.78, 0.16, 0.0], [0.0, 0.0, 0.0, 0.0]])
        z, ledger = settle(scores, PumpConfig(saturation=0.6))
        self.assertTrue((z >= 0).all())
        np.testing.assert_allclose(
            z.sum(axis=1) + ledger[:, 0] + ledger[:, 2],
            ledger[:, 1] + ledger[:, 3],
            atol=1e-12,
        )
        np.testing.assert_array_equal(z[1], 0.0)

    def test_normalizing_score_gain_works_without_test_recalibration(self):
        waves = PROFILES.astype(complex)
        score = np.array(
            [
                [0.6, 0.26, 0.07, 0.2],
                [0.15, 0.75, 0, 0.08],
                [0.08, 0.2, 0.64, 0.05],
                [0.2, 0, 0.15, 0.71],
            ]
        )
        for test in ("half", "double"):
            np.testing.assert_allclose(
                score_change(score, waves, test, 11, True),
                score_change(score, waves, "nominal", 11, True),
                atol=1e-15,
            )

    def test_reservoir_and_margin_share_the_latch(self):
        ep = list(episode(19, 4, size=4))
        ep[0] = PROFILES[[1, 1]].copy()
        ep[1] = ep[1][:2]
        ep[2] = ep[2][:2]
        ep[3] = np.array([1, 2])
        np.testing.assert_array_equal(
            eligibility(
                np.array([[0.0, 0.9, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
                "margin",
                (0.4, 0.12),
            ),
            [[False, True, False, False], [False] * 4],
        )
        score = np.array([[0.0, 0.9, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
        for gate, params in (("margin", (0.4, 0.12)), ("pump", (0.34, 0.4, 0.008))):
            selection = eligibility(score, gate, params)
            result, _, _ = memory(ep, PROFILES, score, selection, route_only=True)
            np.testing.assert_array_equal(result[2][:, 0], [1, 1])

    def test_walsh_probe_numerically_matches_dense(self):
        p = profiles(64).astype(complex)
        rng = np.random.default_rng(7)
        x = rng.normal(size=(5, p.shape[1])) + 1j * rng.normal(size=(5, p.shape[1]))
        probe = MatchedProbe(p)
        self.assertIsNotNone(probe.ports)
        np.testing.assert_allclose(
            probe.powers(x), MatchedProbe(p, structured=False).powers(x), atol=2e-15
        )
        self.assertLess(probe.cost(len(x))["probe_butterflies"], p.size * len(x))

    def test_stream_has_same_state_and_answer_after_chunking(self):
        windows = PROFILES[[0, 1, 0, 1, 0, 1]]
        keys = np.eye(2)[[0, 0, 0, 0, 0, 0]]
        vals = np.eye(3)[[0, 1, 0, 0, 2, 0]]
        acts = [1, 1, 2, 2, 1, 2]
        cfg = ContentConfig(
            protect=True,
            conditioned_write=True,
            retention=1.0,
            gain=1.0,
            confidence_score=0.0,
        )

        def session():
            return FieldSession(PROFILES, 2, 3, memory=cfg, margin_gate=(0.55, 0.12))

        a = session()
        expected, _ = a.run(windows, keys, vals, acts, finalize=True)
        b = session()
        front, _ = b.run(windows[:2], keys[:2], vals[:2], acts[:2])
        back, _ = b.run(windows[2:], keys[2:], vals[2:], acts[2:], finalize=True)
        np.testing.assert_array_equal(np.concatenate([front[0], back[0]]), expected[0])
        np.testing.assert_array_equal(b.state.banks, a.state.banks)
        np.testing.assert_array_equal(b.state.covariance, a.state.covariance)
        self.assertGreater(expected[0][2, 0].real, 0.9)
        self.assertGreater(expected[0][3, 1].real, 0.9)

    def test_equal_state_control_and_oracle(self):
        ep = episode(81, 4, size=12)
        exact = np.eye(4)[ep[-2]]
        one = evaluate(ep, PROFILES, exact, exact.astype(bool), "oracle")
        split = evaluate(ep, PROFILES, exact, exact.astype(bool), "double_delta")
        self.assertEqual(one["wrong_writes"], 0)
        self.assertEqual(one["post_selector_top1"], 1.0)
        self.assertLessEqual(abs(one["state_bytes"] - split["state_bytes"]), 64)

    def test_shipped_presets_load_without_cuda(self):
        root = Path(__file__).resolve().parents[1] / "results"
        for name in ("field_fast", "field_echo"):
            net = load_system(root / f"{name}.npz")
            ep = episode(7, 4, size=4)
            result, _ = net.run(*ep[:4], finalize=True)
            self.assertEqual(result[0].shape, ep[2].shape)
            self.assertTrue(np.isfinite(result[0]).all())
