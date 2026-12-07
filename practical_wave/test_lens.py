import unittest

import numpy as np

from .core.content import run_content
from .core.lens import (
    DriftCalibrator,
    ReferencePort,
    fractional_shift,
    normalized_power,
    phase_field,
    phase_ports,
    tilt,
)
from .experiments.content_routing import PROFILES


class LensTests(unittest.TestCase):
    def test_phase_lens_preserves_energy_and_cross_inner_products(self):
        rng = np.random.default_rng(24)
        waves = rng.normal(size=(3, 16)) + 1j * rng.normal(size=(3, 16))
        phases = rng.normal(size=(2, 16))
        visible = phase_field(waves, phases)
        np.testing.assert_allclose(
            visible @ visible.conj().T, waves @ waves.conj().T, atol=1e-12
        )
        ports = [0, 4, 8, 12]
        transfer = phase_ports(np.eye(16), phases, ports)
        np.testing.assert_allclose(waves @ transfer, visible[:, ports], atol=1e-12)
        self.assertTrue(
            np.all(
                normalized_power(visible[:, ports], waves).sum(axis=1) <= 1.0 + 1e-12
            )
        )

    def test_measured_ports_use_the_same_routing_and_synapses(self):
        waves = PROFILES[[0, 1, 0, 1]].astype(complex)
        keys = np.ones((4, 1), complex)
        values = np.array([1.0, 3.0, 0.0, 0.0])[:, None]
        actions = [1, 1, 2, 2]
        internal = run_content(waves, PROFILES, keys, values, actions)
        power = normalized_power(waves @ PROFILES.T / np.sqrt(8), waves)
        external = run_content(
            waves, PROFILES, keys, values, actions, measured_ports=power
        )
        for expected, actual in zip(internal[:-1], external[:-1]):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(
            external[-1][3], 0
        )  # no double charging the probe in the memory kernel

    def test_reference_is_subtracted_before_current_blank_changes_it(self):
        port = ReferencePort(3, rate=0.5)
        background = np.array([1.0, 1j, 2.0])
        query = np.array([0.2j, 3.0, 1.0])
        np.testing.assert_array_equal(port.step(background, blank=True), background)
        np.testing.assert_allclose(port.step(background + query), query, atol=1e-15)
        new = 3 * background
        np.testing.assert_array_equal(port.step(new, blank=True), 2 * background)
        np.testing.assert_array_equal(port.step(new), background)
        self.assertEqual(port.observations, 2)

    def test_drift_recovers_delay_and_phase_from_reference_then_stays_fixed(self):
        reference = np.zeros(16, complex)
        reference[4:10] = [1, 2j, -3, 1 + 0.5j, 2 - 1j, 1j]
        cal = DriftCalibrator(reference, [-2.0, 0.0, 2.0], [-0.2, 0.0, 0.2])
        shifted = tilt(fractional_shift(reference, 2.0), 0.2) * np.exp(0.53j)
        before = cal.apply(shifted)
        np.testing.assert_array_equal(before, shifted)
        fit = cal.observe_reference(shifted)
        self.assertEqual((fit.delay, fit.slope), (2.0, 0.2))
        np.testing.assert_allclose(
            cal.apply(shifted), reference * np.exp(0.53j), atol=1e-12
        )
        self.assertEqual(cal.current, fit)
        impulse = np.r_[np.zeros(15), 1.0]
        np.testing.assert_array_equal(fractional_shift(impulse, 1.0), np.zeros(16))
