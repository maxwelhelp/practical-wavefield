"""Integration checks of the complete field, separate from the legacy memory audit."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

if all(importlib.util.find_spec(name) for name in ("scipy", "torch")):
    import torch
    from wavefield.spatial import (
        INPUTS,
        CLASSES,
        SpatialField,
        launch,
        load_field,
        plan,
        receive,
    )
    from wavefield.wave_cuda_general import CudaEngine
    from wavefield.wave_echo_fast import FastField
else:
    torch = None


@unittest.skipIf(torch is None, "install the spatial extra")
class SpatialIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        cls.field = SpatialField(plan())

    def test_stream_and_checkpoint(self):
        x = torch.from_numpy(receive(np.sin(np.arange(1120) / 10))[None])
        net = self.field
        with torch.no_grad(), tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "test.npz"
            np.savez(file, weights=net.weights.numpy(), distance=net.distance)
            other = load_field(file)
            whole, state = net(x)
            _, partial = other(x[:, :7])
            chunked, actual = other(x[:, 7:], partial)
            torch.testing.assert_close(whole, chunked)
            torch.testing.assert_close(state.conductance, actual.conductance)

    def test_compact_quadratures_are_equivalent_to_general_engine(self):
        initial = launch(np.random.default_rng(70).uniform(-0.2, 0.8, (2, 8, INPUTS)))
        weights = np.random.default_rng(72).uniform(-1.3, 1.3, len(self.field.weights))
        np.testing.assert_allclose(
            plan().emit(initial, weights, 0),
            plan(FastField).emit(initial, weights, 0),
            rtol=2e-6,
            atol=5e-7,
        )

    def test_wave_travel_plasticity_and_latch_are_in_same_state(self):
        net = self.field
        s = net.empty(1)
        carrier = torch.full((1, CLASSES), 0.7)
        zero = torch.zeros_like(carrier)
        first = net.step(s, carrier)
        second = net.step(first, zero)
        third = net.step(second, zero)
        self.assertEqual(first.mode.abs().max().item(), 0.0)
        self.assertEqual(second.mode.abs().max().item(), 0.0)
        self.assertGreater(third.mode.abs().min().item(), 0.0)
        self.assertGreater(third.conductance.min().item(), 0.38)
        for _ in range(20):
            s = net.step(s, carrier)
        lease = s
        for _ in range(80):
            s = net.step(s, zero)
            lease = net.step(lease, zero, bistable=False)
        recent_conductance = s.conductance.clone()
        for _ in range(160):
            s = net.step(s, zero)
            lease = net.step(lease, zero, bistable=False)
        self.assertGreater(s.mode.abs().min().item(), 0.5)
        self.assertLess(lease.mode.abs().max().item(), 0.02)
        self.assertTrue(torch.all(s.conductance < recent_conductance))
        self.assertTrue(torch.all(s.conductance >= 0.38))

    def test_mixing_and_supervised_derivative(self):
        x = torch.full((1, 5, INPUTS), 0.29)
        net = self.field
        net.zero_grad()
        score, _ = net(x)
        score[0, 0].backward()
        derivative = net.weights.grad.numpy().copy()
        self.assertGreater(np.linalg.norm(derivative), 1e-5)
        i = int(np.abs(derivative).argmax())
        with torch.no_grad():
            old = net.weights[i].item()
            net.weights[i] = old + 0.0002
            hi = net(x)[0][0, 0].item()
            net.weights[i] = old - 0.0002
            lo = net(x)[0][0, 0].item()
            net.weights[i] = old
            cut, _ = net(x, mixing=False)
        self.assertAlmostEqual((hi - lo) / 0.0004, derivative[i], delta=3e-4)
        self.assertEqual(cut.abs().sum(), 0.0)

    @unittest.skipUnless(os.getenv("WAVEFIELD_TEST_CUDA"), "CUDA opt-in")
    def test_echo_matches_taped_gradient_of_end_task(self):
        engine = CudaEngine(".build")
        try:
            echo = SpatialField(plan(engine.field))
            echo.load_state_dict(self.field.state_dict())
            x = torch.rand(3, 12, INPUTS)
            labels = torch.tensor([0, 4, 5])
            rows = []
            for model in (self.field, echo):
                model.zero_grad()
                score, _ = model(x)
                torch.nn.functional.cross_entropy(score, labels).backward()
                rows.append(model.weights.grad.detach().numpy().copy())
            relative = np.linalg.norm(rows[0] - rows[1]) / np.linalg.norm(rows[0])
            print(f"end-task echo relative error {relative:.3g}")
            self.assertLess(relative, 2e-5)
        finally:
            engine.close()
