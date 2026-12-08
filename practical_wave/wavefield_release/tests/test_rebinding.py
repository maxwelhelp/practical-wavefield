"""Causality, unit-phase delta algebra and the latest-value protocol."""

import importlib.util
import unittest

if importlib.util.find_spec("torch"):
    import torch

    from wavefield.holographic import HolographicMemory
    from wavefield.hrr_rebinding import RebindingMemory, affine_prefix
    from wavefield.mqar_rebinding import episodes
    from wavefield.mqar_data import VOCAB
    from wavefield.rebinding_baselines import (
        RidgeMemory,
        asymmetric_reads,
        isotropic_gain,
    )
else:
    torch = None


@unittest.skipIf(torch is None, "install the spatial extra")
class RebindingTests(unittest.TestCase):
    def test_unit_phase_delta_is_a_global_contraction(self):
        theta = torch.linspace(-2, 2, 53)
        key = torch.polar(torch.ones_like(theta), theta)
        memory = torch.randn(53, dtype=torch.complex64)
        value = torch.randn_like(memory)
        beta = 0.3
        delta = memory + beta * key * (value - key.conj() * memory)
        torch.testing.assert_close(delta, (1 - beta) * memory + beta * key * value)
        torch.testing.assert_close(
            memory + key * (value - key.conj() * memory), key * value
        )

    def test_affine_scan_matches_tick_loop(self):
        log_keep = -torch.rand(2, 61, 4) * 0.15
        values = torch.randn(2, 61, 4, dtype=torch.complex64)
        state = torch.zeros(2, 4, dtype=torch.complex64)
        reference = []
        for keep, value in zip(log_keep.unbind(1), values.unbind(1)):
            state = keep.exp() * state + value
            reference.append(state)
        torch.testing.assert_close(
            affine_prefix(log_keep, values, torch.zeros_like(state)),
            torch.stack(reference, 1),
            rtol=1e-5,
            atol=2e-6,
        )

    def test_packed_equals_streaming_and_add_matches_existing_memory(self):
        tokens, labels, _ = episodes(2, 32, 17, rewrite=True)
        mask = labels != -100
        for method in ("add", "delta", "diag", "sparse", "write_gate"):
            mode = RebindingMemory(VOCAB, 528, method)
            if method == "diag":
                with torch.no_grad():
                    mode.frequency.uniform_(-1, 1)
            full, state, _ = mode(tokens)
            initial, partial, prev = mode(tokens[:, :39])
            final, carried, _ = mode(tokens[:, 39:], partial, prev, position=39)
            packed, solved, _ = mode(tokens, score_mask=mask, mqar_packed=True)
            torch.testing.assert_close(
                torch.cat((initial, final), 1), full, rtol=1e-5, atol=1e-5
            )
            torch.testing.assert_close(packed, full[mask], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(solved, state, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(carried, state, rtol=1e-5, atol=1e-5)
            if method == "add":
                previous = HolographicMemory(VOCAB, 528, "one")
                previous.load_state_dict(mode.state_dict())
                old_logits, _, _ = previous(tokens)
                torch.testing.assert_close(old_logits, full, rtol=1e-5, atol=2e-5)

    def test_gated2_chunk_solve_matches_direct_updates(self):
        rng = torch.Generator().manual_seed(43)
        batch, ticks, width, depth = 3, 24, 9, 4
        q = torch.rand(batch, ticks, width, generator=rng)
        k = 0.2 * torch.rand(batch, ticks, width, generator=rng)
        erase = k * torch.rand(batch, ticks, width, generator=rng)
        value = torch.rand(batch, ticks, depth, generator=rng)
        decay = 0.92 + 0.07 * torch.rand(batch, ticks, width, generator=rng)
        erase[:, ::2] = 0
        value[:, ::2] = 0
        selected = torch.zeros(batch, ticks, dtype=torch.bool)
        selected[:, [1, 4, 5, 13, 15, 23]] = True
        matrix = torch.zeros(batch, width, depth)
        rows = []
        for i in range(ticks):
            matrix = decay[:, i, :, None] * matrix
            residual = value[:, i, None, :] - erase[:, i, None, :] @ matrix
            matrix = matrix + k[:, i, :, None] * residual
            rows.append((q[:, i, None, :] @ matrix).squeeze(1))
        expected = torch.stack(rows, 1)[selected]
        actual = asymmetric_reads(
            q, k, erase, value, decay, selected, torch.arange(1, ticks, 2), block=8
        ).flatten(0, 1)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def test_isotropic_kalman_scan_matches_scalar_recursion(self):
        rng = torch.Generator().manual_seed(719)
        shape = (3, 73, 1)
        decay = 0.98 + 0.02 * torch.rand(shape, generator=rng)
        process = 0.02 * torch.rand(shape, generator=rng)
        noise = 0.1 + 0.1 * torch.rand(shape, generator=rng)
        mask = (torch.rand(shape, generator=rng) > 0.3).float()
        covariance = torch.ones((3, 1))
        reference = []
        for tick in range(shape[1]):
            estimate = decay[:, tick].square() * covariance + process[:, tick]
            reference.append(mask[:, tick] * estimate / (noise[:, tick] + estimate))
            precision = mask[:, tick] / (7 * noise[:, tick])
            covariance = estimate / (1 + estimate * precision)
        torch.testing.assert_close(
            isotropic_gain(decay, process, noise, mask, 7),
            torch.stack(reference, dim=1),
        )

    def test_rebinding_labels_follow_last_value_without_touching_other_keys(self):
        tokens, labels, changed = episodes(4, 128, 61, rewrite=True)
        self.assertTrue((changed.sum(1) == 64).all())
        for seq, answers, expected in zip(
            tokens.tolist(), labels.tolist(), changed.tolist()
        ):
            first = dict(zip(seq[:256:2], seq[1:256:2]))
            updates = dict(zip(seq[256:384:2], seq[257:384:2]))
            for i, is_new in zip(range(384, 640, 2), expected):
                key = seq[i]
                self.assertEqual(is_new, key in updates)
                self.assertEqual(answers[i], updates.get(key, first[key]))
                if is_new:
                    self.assertNotEqual(answers[i], first[key])

    def test_ridge_post_write_read_does_not_depend_on_future_queries(self):
        tokens, labels, _ = episodes(2, 32, 991, rewrite=True)
        first_query = 3 * 32
        net = RidgeMemory(VOCAB, 3984, "mesa")
        expected, _, _ = net(tokens, score_mask=labels != -100)
        swapped = tokens.clone()
        swapped[:, first_query + 2 :: 2] = swapped[:, first_query + 2 :: 2].flip(1)
        actual, _, _ = net(swapped, score_mask=labels != -100)
        torch.testing.assert_close(
            actual.reshape(2, 32, VOCAB)[:, 0],
            expected.reshape(2, 32, VOCAB)[:, 0],
        )


if __name__ == "__main__":
    unittest.main()
