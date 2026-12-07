"""Phase-only mixing, a causal reference port and bounded channel compensation."""

from dataclasses import dataclass

import numpy as np


def phase_field(waves, phases):
    """Two local phase masks between three unitary propagation steps."""
    waves = np.asarray(waves, dtype=complex)
    phases = np.asarray(phases, dtype=float)
    if waves.ndim < 1 or phases.ndim != 2 or phases.shape != (2, waves.shape[-1]):
        raise ValueError("expected two phase masks spanning the input modes")
    propagated = np.fft.fft(waves, axis=-1, norm="ortho")
    propagated = np.fft.ifft(propagated * np.exp(1j * phases[0]), axis=-1, norm="ortho")
    return np.fft.fft(propagated * np.exp(1j * phases[1]), axis=-1, norm="ortho")


def phase_ports(waves, phases, ports):
    return phase_field(waves, phases)[..., ports]


def normalized_power(output, waves):
    energy = np.sum(np.abs(waves) ** 2, axis=-1, keepdims=True)
    return abs(output) ** 2 / np.maximum(1e-15, energy)


def fractional_shift(wave, delay):
    """Finite-window linear interpolation with zero fill, without wraparound."""
    indices = np.arange(len(wave), dtype=float)
    return np.interp(indices - delay, indices, wave, left=0.0, right=0.0)


def tilt(wave, slope):
    positions = np.arange(len(wave)) - (len(wave) - 1) / 2
    return wave * np.exp(1j * slope * positions)


def compensate(wave, delay, slope):
    """Correct a completed, observed window using earlier fitted coefficients."""
    aligned = tilt(wave, -slope) if slope else wave
    return fractional_shift(aligned, -delay) if delay else aligned


class ReferencePort:
    """Subtract a reference from earlier blank windows of the same input."""

    def __init__(self, width, rate=0.30):
        if width < 1 or not 0 < rate <= 1:
            raise ValueError("invalid reference port settings")
        self.estimate = np.zeros(width, complex)
        self.rate = rate
        self.observations = 0

    def step(self, wave, *, blank=False, update=True):
        wave = np.asarray(wave, dtype=complex)
        if wave.shape != self.estimate.shape:
            raise ValueError("invalid reference sample shape")
        residual = wave - self.estimate
        if blank and update:
            if self.observations == 0:
                self.estimate[:] = wave
            else:
                self.estimate += self.rate * residual
            self.observations += 1
        return residual


@dataclass(frozen=True)
class DriftEstimate:
    delay: float
    slope: float


class DriftCalibrator:
    """Matched fit of delay and linear phase from known reference windows."""

    def __init__(self, reference, delays, slopes):
        self.reference = np.asarray(reference, dtype=complex)
        self.delays = np.asarray(delays, dtype=float)
        self.slopes = np.asarray(slopes, dtype=float)
        if (
            self.reference.ndim != 1
            or len(self.reference) < 2
            or self.delays.ndim != 1
            or self.slopes.ndim != 1
            or not len(self.delays)
            or not len(self.slopes)
        ):
            raise ValueError("invalid calibration grid")
        self.templates = np.array(
            [
                tilt(fractional_shift(self.reference, d), s)
                for d in self.delays
                for s in self.slopes
            ]
        )
        norms = np.linalg.norm(self.templates, axis=1)
        if np.any(norms < 1e-12):
            raise ValueError("calibration grid includes an empty reference")
        self.templates /= norms[:, None]
        self.current = DriftEstimate(0.0, 0.0)

    def observe_reference(self, measured):
        measured = np.asarray(measured, dtype=complex)
        if measured.shape != self.reference.shape:
            raise ValueError("invalid reference window")
        if np.linalg.norm(measured) < 1e-12:
            return self.current
        index = int((abs(self.templates.conj() @ measured) ** 2).argmax())
        delay, slope = divmod(index, len(self.slopes))
        self.current = DriftEstimate(
            float(self.delays[delay]), float(self.slopes[slope])
        )
        return self.current

    def apply(self, wave):
        return compensate(wave, self.current.delay, self.current.slope)
