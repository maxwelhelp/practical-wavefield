"""Local dynamics shared by the streaming field and memory experiments."""

from numba import njit

RESONATOR_THRESHOLD = 0.32


@njit(cache=True, inline="always")
def resonator(amplitude, drive, pumped):
    """Bounded envelope of a pumped resonator, with equilibria at 0 and 1."""
    amplitude = min(1.0, max(0.0, amplitude + drive))
    if pumped:
        power = amplitude * amplitude
        return (
            amplitude
            + 0.20 * (power - RESONATOR_THRESHOLD**2) * (1.0 - power) * amplitude
        )
    return 0.98 * amplitude


@njit(cache=True, inline="always")
def rf_drive(envelope):
    # Strong incident waves excite the mode. Weak waves can drain it.
    # In silence the autonomous pump either sustains the mode or leaves it off.
    strong = max(0.0, envelope - 0.90)
    return (
        0.35 * max(0.0, envelope - 0.65)
        + 95.0 * strong**2
        - 4.5 * envelope * max(0.0, 0.22 - envelope)
    )


@njit(cache=True, inline="always")
def local_update(weight, coincidence, retention, gain):
    """In the absence of coincidence the fast part returns to its anchor."""
    return retention * weight + gain * coincidence
