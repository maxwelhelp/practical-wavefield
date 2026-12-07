"""Pin MQAR data and compare the parallel solve with one-token state dynamics."""

import hashlib
import importlib.util
import os
import unittest

if importlib.util.find_spec("torch"):
    import torch

    from wavefield.context_memory import simulate
    from wavefield.mqar_data import mqar
    from wavefield.sequence_memory import METHODS, SequenceMemory, normalize, recurrence
else:
    torch = None


@unittest.skipIf(torch is None, "install the spatial extra")
class SequenceMemoryTests(unittest.TestCase):
    def test_official_mqar_distribution_and_targets(self):
        tokens, targets = mqar(64, 16, 61)
        digest = hashlib.sha256(tokens.numpy().tobytes() + targets.numpy().tobytes())
        self.assertEqual(
            digest.hexdigest(),
            "1aa213c5951b3bdf2c0070d662e8e9e1a29b4a487748f479a588069f367c0168",
        )
        self.assertTrue(((targets != -100).sum(1) == 16).all())
        self.assertTrue((targets[:, :32] == -100).all())

    def check_recurrence(self, device):
        for dtype in (torch.float32, torch.complex64):
            g = torch.Generator(device=device).manual_seed(17)
            opts = dict(device=device, generator=g, dtype=dtype)
            q = normalize(torch.randn(2, 17, 6, **opts))
            k = normalize(torch.randn(2, 17, 6, **opts))
            v = torch.randn(2, 17, 3, **opts).real
            rates = v.new_full((2, 17, 1), 0.72)
            alpha = v.new_full((2, 17, 1), 0.988)
            for additive in (False, True):
                cached = k.new_zeros((2, 6, 3))
                expected = []
                for nr in range(17):
                    wave = k[:, nr, :, None]
                    cached = cached * alpha[:, nr, None]
                    residual = v[:, nr, None]
                    if not additive:
                        residual = residual - wave.conj().transpose(-1, -2) @ cached
                    cached = cached + rates[:, nr, None] * wave * residual
                    expected.append(q[:, nr, None].conj() @ cached)
                got, state = recurrence(
                    q, k, v, rates, alpha, additive=additive, chunk=5
                )
                torch.testing.assert_close(
                    got, torch.cat(expected, dim=1), atol=1e-6, rtol=1e-5
                )
                torch.testing.assert_close(state, cached, atol=1e-6, rtol=1e-5)

    def test_parallel_recurrences_match_serial(self):
        self.check_recurrence("cpu")

    @unittest.skipUnless(os.environ.get("WAVEFIELD_TEST_CUDA"), "CUDA opt-in")
    def test_parallel_recurrences_match_serial_on_gpu(self):
        self.check_recurrence("cuda:0")

    def test_packed_training_preserves_logits_and_gradients(self):
        x, y = mqar(3, 16, 71)
        mask = y != -100
        for method in METHODS:
            model = SequenceMemory(512, 1024, method)
            dense, dense_state, _ = model(x, score_mask=mask)
            grads = torch.autograd.grad(
                dense.square().mean(), tuple(model.parameters())
            )
            sparse, sparse_state, _ = model(x, score_mask=mask, mqar_packed=True)
            actual = torch.autograd.grad(
                sparse.square().mean(), tuple(model.parameters())
            )
            torch.testing.assert_close(sparse, dense, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(sparse_state, dense_state, atol=2e-6, rtol=1e-5)
            for a, b in zip(actual, grads):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=3e-4)

    def test_context_replacement_uses_old_and_new_targets(self):
        for variant in ("phase_sparse", "protected", "load_decay"):
            row = simulate(
                torch.device("cpu"), 17, 8, 4, 1024, variant, 0.12, overwrite=True
            )
            self.assertLessEqual(row["state_bytes"], 1024)
            self.assertAlmostEqual(
                row["accuracy"],
                0.25 * row["rewritten_accuracy"] + 0.75 * row["untouched_accuracy"],
                places=6,
            )

    def test_constant_phase_rotation_does_not_create_context(self):
        model = SequenceMemory(512, 1024, "phase")
        x, _ = mqar(2, 8, 17)
        plain, state, _ = model(x)
        carrier = state.new_full((2, x.shape[1], state.shape[1]), complex(0, 1))
        bound, rotated, _ = model(x, carrier=carrier)
        torch.testing.assert_close(plain, bound, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(state * 1j, rotated, atol=2e-6, rtol=1e-5)

    def test_streaming_and_state_bytes(self):
        tokens, _ = mqar(2, 8, 17)
        for method in METHODS:
            model = SequenceMemory(512, 2048, method)
            full, state, last = model(tokens)
            y, before, prev = model(tokens[:, :39])
            z, final, end = model(tokens[:, 39:], before, prev, position=39)
            torch.testing.assert_close(
                torch.cat((y, z), dim=1), full, atol=2e-5, rtol=1e-5
            )
            torch.testing.assert_close(final, state, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(end, last)
            stored = state[0].numel() * state.element_size() + last.element_size() + 8
            self.assertEqual(stored, model.state_bytes)
