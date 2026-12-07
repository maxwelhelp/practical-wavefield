import unittest

import numpy as np

from .core.content import COSTS, ContentConfig
from .core.echo_probe import DECAY, OUTPUTS, launch, plan, target_waves
from .core.pump import PumpConfig, settle
from .core.system import FieldSession
from .experiments.content_routing import PROFILES


class FinalSystemTests(unittest.TestCase):
    def test_pump_accounts_for_energy_and_blank_does_not_create_response(self):
        input_ = np.array([[0.8, 0.74, 0.1, 0.0], [0.0, 0.0, 0.0, 0.0]])
        response, ledger = settle(input_, PumpConfig(0.34, 0.8, 143))
        np.testing.assert_allclose(
            response.sum(axis=1) + ledger[:, 0] + ledger[:, 2],
            ledger[:, 1] + ledger[:, 3],
            rtol=1e-12,
        )
        np.testing.assert_array_equal(response[1], 0.0)
        self.assertGreater(response[0, 0], response[0, 1])
        with self.assertRaises(ValueError):
            settle([[2.0]])

    def test_echo_delivers_error_to_hidden_stages_without_hidden_targets(self):
        field = plan()
        x = launch(PROFILES.astype(complex) * np.exp(0.42j))
        y = target_waves(np.arange(4))
        w = np.linspace(0.05, 0.3, len(field.plan) // 8)
        gradient = field.gradient(x, y, w, DECAY, OUTPUTS)
        self.assertGreater(abs(gradient[0]), 1e-6)

        def error(values):
            predicted = field.emit(x, values, DECAY)
            return (((predicted - y)[:, :, OUTPUTS]) ** 2).sum(axis=(1, 2)).mean()

        offset = np.zeros_like(w)
        offset[0] = 1e-5
        numerical = (error(w + offset) - error(w - offset)) / (2e-5)
        self.assertAlmostEqual(gradient[0], numerical, places=8)

    def test_conditioned_stream_preserves_another_key_on_same_branch(self):
        profiles = PROFILES[[0, 0, 0, 0, 0]]
        k = np.array([[1.0, 0.0], [0.94, 0.341], [1.0, 0.0], [1.0, 0.0], [0.94, 0.341]])
        values = np.eye(3)[[0, 1, 2, 0, 0]]
        actions = [1, 1, 1, 2, 2]
        config = ContentConfig(
            protect=True, conditioned_write=True, retention=1.0, gain=1.0, ridge=0.0001
        )
        s = FieldSession(PROFILES, 2, 3, memory=config)
        result, cost = s.run(profiles, k, values, actions, finalize=True)
        np.testing.assert_allclose(result[0][3:], np.eye(3)[[2, 1]], atol=0.006)
        self.assertGreater(cost["covariance_mac"], 0)

    def test_deferral_and_covariance_survive_blocks_and_empty_finish(self):
        profiles = PROFILES[[0, 0, 1, 0, 1]].astype(complex)
        profiles[1] = (PROFILES[0] + 1j * PROFILES[1]) / np.sqrt(2)
        keys = np.ones((5, 1))
        values = np.array([[1.0], [2.0], [0.0], [2.0], [0.0]])
        actions = np.array([1, 1, 2, 1, 2])
        cfg = ContentConfig(protect=True, conditioned_write=True)
        complete = FieldSession(PROFILES, 1, 1, memory=cfg)
        expected, _ = complete.run(profiles, keys, values, actions, finalize=True)
        streaming = FieldSession(PROFILES, 1, 1, memory=cfg)
        first, _ = streaming.run(profiles[:2], keys[:2], values[:2], actions[:2])
        after, _ = streaming.run(profiles[2:], keys[2:], values[2:], actions[2:])
        tail, _ = streaming.run(
            np.empty((0, 8)), keys[:0], values[:0], actions[:0], finalize=True
        )
        np.testing.assert_array_equal(np.concatenate((first[0], after[0])), expected[0])
        np.testing.assert_array_equal(first[-1] + after[-1] + tail[-1], expected[-1])
        self.assertEqual(expected[-1][COSTS.index("confirmed")], 1)
        self.assertEqual(streaming.state.position, 40)
