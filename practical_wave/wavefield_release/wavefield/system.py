"""Streaming composition of a wave probe, selector and shared memory."""

from dataclasses import dataclass

import numpy as np

from .content import ContentConfig, ContentState, run_content
from .echo_probe import port_powers
from .matched import MatchedProbe
from .pump import PumpConfig, settle


@dataclass(frozen=True)
class PumpGate:
    dynamics: PumpConfig
    relative: float
    absolute: float

    def __post_init__(self):
        if not 0 < self.relative <= 1 or self.absolute <= 0:
            raise ValueError("invalid pump read thresholds")


class FieldSession:
    """Fixed probe geometry and causally maintained memory across input blocks."""

    def __init__(
        self,
        profiles,
        key_width,
        ports,
        *,
        memory=ContentConfig(protect=True),
        echo_model=None,
        echo_weights=None,
        pump=None,
        margin_gate=None,
        normalize_ports=False,
    ):
        self.profiles = np.ascontiguousarray(profiles, dtype=complex)
        if self.profiles.ndim != 2 or min(self.profiles.shape) < 2:
            raise ValueError("expected a matrix of branch profiles")
        self.state = ContentState(len(self.profiles), key_width, ports, memory)
        self.matched_probe = MatchedProbe(self.profiles)
        self.echo_model = echo_model
        self.echo_weights = (
            None
            if echo_weights is None
            else np.array(echo_weights, dtype=float, copy=True)
        )
        if (echo_model is None) != (echo_weights is None):
            raise ValueError("an echo probe needs both its model and weights")
        if echo_model is not None and self.profiles.shape != (4, 8):
            raise ValueError(
                "the supplied Hamiltonian probe has four ports and eight samples"
            )
        if pump is not None and margin_gate is not None:
            raise ValueError("pick one explicit selector")
        self.pump = pump
        self.margin_gate = margin_gate
        self.normalize_ports = normalize_ports

    def powers(self, waves):
        if not len(waves):
            return np.empty((0, len(self.profiles)))
        wave_energy = (abs(waves) ** 2).sum(axis=1, keepdims=True)
        if self.echo_model is None:
            return self.matched_probe.powers(waves)
        powered = port_powers(self.echo_model, self.echo_weights, waves)
        observed = np.minimum(1.0, wave_energy / 0.96)
        return observed * powered / (powered.sum(axis=1, keepdims=True) + 0.0025)

    def run(self, waves, keys, values, actions, *, finalize=False):
        waves = np.ascontiguousarray(waves, dtype=complex)
        keys = np.ascontiguousarray(keys, dtype=complex)
        if (
            waves.ndim != 2
            or waves.shape[1] != self.profiles.shape[1]
            or keys.ndim != 2
        ):
            raise ValueError("invalid windows or keys")
        normalized = keys / np.maximum(
            1e-15, np.linalg.norm(keys, axis=1, keepdims=True)
        )
        covariance_start = int(self.state.covariance_mac[0])
        powers = self.powers(waves)
        if self.normalize_ports:
            power = np.minimum(1.0, (abs(waves) ** 2).sum(axis=1, keepdims=True))
            powers = (
                power * powers / np.maximum(1e-15, powers.max(axis=1, keepdims=True))
            )
        budget = {}
        eligible = None
        if self.pump is not None:
            gate = self.pump
            powered, ledgers = settle(powers, gate.dynamics)
            eligible = (powered >= gate.absolute) & (
                powered >= gate.relative * powered.max(axis=1, keepdims=True)
            )
            budget = dict(
                pump_mode_steps=gate.dynamics.steps * powers.size,
                pump_energy=float(ledgers[:, 1].sum()),
                passed_pump_ports=int(eligible.sum()),
            )
        elif self.margin_gate is not None:
            floor, margin = self.margin_gate
            peak = powers.max(axis=1, keepdims=True)
            eligible = (peak >= floor) & (peak - powers <= margin)
        result = run_content(
            waves,
            self.profiles,
            normalized,
            values,
            actions,
            config=self.state.config,
            measured_ports=powers,
            eligibility=eligible,
            state=self.state,
            finalize=finalize,
        )
        budget["covariance_mac"] = int(self.state.covariance_mac[0]) - covariance_start
        if self.echo_model is None:
            budget.update(self.matched_probe.cost(len(waves)))
        else:
            from .hamiltonian import STEPS

            budget["probe_hamiltonian_shears"] = (
                len(waves) * STEPS * len(self.echo_model.plan)
            )
            budget["probe_modal_rotations"] = (
                len(waves) * STEPS * 2 * len(self.echo_model.frequency)
            )
        return result, budget


def load_system(checkpoint, *, echo_engine=None):
    """Restore an inference configuration with empty, bounded stream state."""
    import json

    from .echo_probe import plan

    with np.load(checkpoint, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        state = ContentConfig(**metadata["memory"])
        gate = metadata["pump"]
        pump = (
            None
            if gate is None
            else PumpGate(
                PumpConfig(**gate["dynamics"]), gate["relative"], gate["absolute"]
            )
        )
        weights = data["echo_weights"] if "echo_weights" in data else None
        model = (
            None
            if weights is None
            else (plan() if echo_engine is None else plan(echo_engine.field))
        )
        return FieldSession(
            data["profiles"],
            metadata["key_width"],
            metadata["ports"],
            memory=state,
            echo_model=model,
            echo_weights=weights,
            pump=pump,
            margin_gate=metadata["margin"],
            normalize_ports=metadata.get("normalize_ports", False),
        )
