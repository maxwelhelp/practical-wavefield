import unittest

import numpy as np

from .core.residual_memory import (
    COSTS,
    ResidualConfig,
    hold_routes,
    project_out,
    run_memory,
    weighted_residual,
)
from .experiments.residual_capacity import complex_codes, sequence
from .experiments.residual_dynamics import held_sequence


class ResidualMemoryTests(unittest.TestCase):
    def test_projection_accounts_for_mass_and_full_rank_is_zero(self):
        rng = np.random.default_rng(4)
        key = complex_codes(rng, 1, 6)[0]
        basis = np.linalg.qr(complex_codes(rng, 6, 6))[0].T.copy()
        residual = project_out(basis, 3, key)
        captured = np.linalg.norm(basis[:3].conj() @ key) ** 2
        self.assertAlmostEqual(captured + np.linalg.norm(residual) ** 2, 1.0)
        np.testing.assert_allclose(basis[:3].conj() @ residual, 0.0, atol=1e-13)
        np.testing.assert_allclose(project_out(basis, 6, key), 0.0, atol=1e-13)

    def test_weighted_basis_matches_inverse_covariance_when_diagonal(self):
        q = np.eye(3, dtype=complex)
        key = np.array([1.0, 0.7j, 0.3])
        powers = np.array([8.0, 3.0, 0.0])
        ridge = 0.04
        expected = ridge * np.linalg.solve(np.diag(powers + ridge), key)
        np.testing.assert_allclose(
            weighted_residual(q, powers, 3, key, ridge), expected, atol=1e-14
        )

    def test_rls_history_matches_batch_and_latest_replaces_the_target(self):
        rng = np.random.default_rng(8)
        ep = sequence(complex_codes(rng, 8, 5), rng)
        ridge = 0.05
        for rule in ("rls", "latest"):
            config = ResidualConfig(route="oracle", rule=rule, ridge=ridge)
            output, *_ = run_memory(
                ep["k"],
                ep["v"],
                ep["actions"],
                config=config,
                new=ep["flags"],
                replaced_values=ep["old"],
            )
            written = []
            for i, act in enumerate(ep["actions"]):
                if act == 1:
                    if rule == "latest":
                        written = [j for j in written if ep["ids"][j] != ep["ids"][i]]
                    written.append(i)
                else:
                    x = ep["k"][written]
                    y = ep["v"][written]
                    w = np.linalg.solve(
                        x.conj().T @ x + ridge * np.eye(5), x.conj().T @ y
                    )
                    np.testing.assert_allclose(output[i], ep["k"][i] @ w, atol=8e-13)

    def test_novelty_inserts_and_later_finds_the_same_bank(self):
        k = np.eye(4, dtype=complex)
        keys = k[[0, 1, 2, 3, 1, 1, 2]]
        actions = [1, 1, 1, 1, 2, 1, 2]
        val = np.arange(1, 8)[:, None].astype(complex)
        for route, rule in (
            ("qr", "guarded"),
            ("ridge", "guarded"),
            ("weighted_qr", "sketch"),
        ):
            config = ResidualConfig(route=route, rule=rule, gain=1.0)
            out, bank, new, _, stats, _, _ = run_memory(
                keys, val, actions, banks=2, config=config
            )
            self.assertTrue(new[:4].all())
            self.assertFalse(new[5])
            self.assertEqual(bank[1], bank[4])
            self.assertEqual(bank[1], bank[5])
            self.assertAlmostEqual(out[4, 0], 2.0)
            self.assertAlmostEqual(out[6, 0], 3.0)
            if route == "weighted_qr":
                self.assertEqual(stats[COSTS.index("covariance_mac")], 0)

    def test_sparse_execution_matches_dense_and_counts_fewer_products(self):
        keys = np.array(
            [
                [0.0, 2.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 3.0, 0.0],
            ]
        )
        values = np.ones((3, 1))
        actions = [1, 2, 1]
        dense = run_memory(
            keys, values, actions, config=ResidualConfig(route="oracle", rule="delta")
        )
        sparse = run_memory(
            keys,
            values,
            actions,
            config=ResidualConfig(route="oracle", rule="delta", sparse=True),
        )
        np.testing.assert_array_equal(dense[0], sparse[0])
        self.assertLess(sparse[4][0] + sparse[4][1], dense[4][0] + dense[4][1])

    def test_weak_novelty_requires_repeated_evidence_to_release(self):
        for condition in ("silence", "impulse", "unobservable_change", "change"):
            waves, bases, truth = held_sequence(11, condition)
            baseline, _, _ = hold_routes(waves, bases, 1)
            adaptive, _, releases = hold_routes(waves, bases, 2)
            if condition == "change":
                self.assertGreater(releases, 0)
                self.assertGreater(
                    np.count_nonzero(adaptive == truth),
                    np.count_nonzero(baseline == truth),
                )
                self.assertEqual(adaptive[24], truth[23])
                self.assertEqual(adaptive[25], truth[25])
            else:
                self.assertEqual(releases, 0)
                np.testing.assert_array_equal(adaptive, baseline)
