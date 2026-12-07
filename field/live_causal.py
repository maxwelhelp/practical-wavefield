"""Batched deterministic ablation checks for the unchanged live field."""
import numpy as np

from . import wave_endogenous_growth as wave

try:
    from numba import njit
except ImportError:
    njit = None


def packed(field):
    cells, weights, phases = wave.prepared(field)
    if not cells:
        return np.empty((0, 3), dtype=np.int64), np.empty(0), np.empty(0, dtype=complex)
    return np.concatenate(cells, axis=1).T.copy(), np.concatenate(weights), np.concatenate(phases)


def _iterate(z, factors, routes, gains, phases, muted):
    for k in range(len(z)):
        z[k] *= factors[k]
    for group in range(len(routes)):
        i, j, target = routes[group]
        if muted == i or muted == j or muted == target:
            continue
        scale, phase = gains[group], phases[group]
        for step in range(3):
            source, pump, share = (j, i, .50) if step == 1 else (i, j, .25)
            carrier = z[pump]*phase
            magnitude = abs(carrier)
            angle = share*scale*magnitude
            sine = np.sin(angle)*carrier/max(1e-15,magnitude)
            cosine = np.cos(angle)
            start, end = z[source], z[target]
            z[source] = cosine*start - sine.conjugate()*end
            z[target] = sine*start + cosine*end


if njit is not None:
    _iterate = njit(cache=True)(_iterate)


def _effects(initial, factors, routes, gains, phases, ports, roots):
    output = np.empty(len(ports))
    for idx in range(len(ports)):
        port = ports[idx]
        strongest = np.inf
        for direction in (-.38,.38):
            first = initial.copy()
            first[port] *= np.exp(1j*direction)
            second = first.copy()
            for _ in range(7):
                _iterate(first, factors, routes, gains, phases, -1)
                _iterate(second, factors, routes, gains, phases, port)
            delta = np.linalg.norm(first[:roots] - second[:roots])
            strongest = min(strongest, delta/max(1e-8,np.linalg.norm(first[:roots])))
        output[idx] = strongest
    return output


if njit is not None:
    _effects = njit(cache=True)(_effects)


def effects(field, ports):
    keys = np.asarray(ports, dtype=np.int64)
    if not len(keys):
        return np.empty(0)
    if njit is None:
        return np.array([min(wave.fork_error(field, port, -.38),wave.fork_error(field, port, .38))
                         for port in keys])
    routes, gains, phases = packed(field)
    factors = np.exp(1j*field.freq-field.damping)*field.active
    return _effects(field.z, factors, routes, gains, phases, keys, wave.ROOTS)


def advance(field, routes, rng, variation):
    """Equivalent powered live step using the compiled triad interactions."""
    if njit is None:
        return wave.dynamics(field, routes, rng, scaled=True, variation=variation)
    cells, gains, phases = routes
    initial = field.z
    old_energy = float(np.sum(abs(initial)**2))
    factors = np.exp(1j*(field.freq+variation)-field.damping)*field.active
    linear_energy = float(np.sum(abs(initial*factors)**2))
    z = initial.copy()
    _iterate(z, factors, cells, gains, phases, -1)
    after_mixing = float(np.sum(abs(z)**2))
    work = wave.PUMP*(int(field.active.sum())/wave.ROOTS)
    field.external += work
    shares = np.maximum(.12, field.utility[:len(z)]) * field.active
    shares /= shares.sum()
    vacancy = abs(z)<1e-14
    phase = z/np.maximum(abs(z),1e-14)
    phase[vacancy] = np.exp(2j*np.pi*rng.random(vacancy.sum()))
    fluctuation = np.minimum(shares*work,wave.NOISE**2) * field.active
    steady = shares*work-fluctuation
    z = phase*np.sqrt(abs(z)**2+steady)+1j*phase*rng.choice((-1.,1.),size=len(z))*np.sqrt(fluctuation)
    field.heat += old_energy-linear_energy
    end_energy = float(np.sum(abs(z)**2))
    field.numeric = max(field.numeric, abs(end_energy-after_mixing-work), abs(after_mixing-linear_energy))
    return z


def power_plan(field):
    return packed(field) if njit is not None else wave.prepared(field)
