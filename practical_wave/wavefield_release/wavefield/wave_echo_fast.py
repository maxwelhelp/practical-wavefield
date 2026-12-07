"""Compiled FP64 echo and forward path for arbitrary small Hamiltonian graphs."""

import numpy as np

from numba import njit

from .hamiltonian import DT, STEPS


def encode(order, modes):
    rows = [
        [edge, *(part * modes + i for part, i in cells), sign]
        for edge, cells, sign in order
    ]
    return np.asarray(rows, dtype=np.int64).reshape(-1, 5)


def rotate_inplace(state, c, s, direction):
    for idx in range(len(c)):
        q, p = state[idx], state[idx + len(c)]
        sine = direction * s[idx]
        state[idx] = c[idx] * q + sine * p
        state[idx + len(c)] = c[idx] * p - sine * q


def step(state, tangent, gain, c, s, sequence, reverse, correction, momentum, dt):
    direction = -1 if reverse else 1
    modes = len(c)
    rotate_inplace(state, c, s, direction)
    if reverse:
        rotate_inplace(tangent, c, s, direction)
    for row in sequence:
        edge, i, j, k, sign = row
        h = sign * direction * dt / 2
        a, b, d = state[i], state[j], state[k]
        i2, j2, k2 = (
            (i + modes) % (2 * modes),
            (j + modes) % (2 * modes),
            (k + modes) % (2 * modes),
        )
        ai, bi, di = (
            (h if i >= modes else -h) * gain[edge],
            (h if j >= modes else -h) * gain[edge],
            (h if k >= modes else -h) * gain[edge],
        )
        if reverse:
            da, db, dd = tangent[i], tangent[j], tangent[k]
            momentum[edge] -= correction * h * (da * b * d + a * db * d + a * b * dd)
            tangent[i2] += ai * (db * d + b * dd)
            tangent[j2] += bi * (da * d + a * dd)
            tangent[k2] += di * (da * b + a * db)
        state[i2] += ai * b * d
        state[j2] += bi * a * d
        state[k2] += di * a * b
    rotate_inplace(state, c, s, direction)
    if reverse:
        rotate_inplace(tangent, c, s, direction)


def integrate(
    start, target, gain, c, s, order, contract, observed, derivative, steps, dt
):
    result = start.copy()
    gradient = np.zeros(len(gain))
    modes = len(c)
    for sample in range(len(start)):
        state = result[sample]
        tangent = np.zeros(2 * modes)
        for _ in range(steps):
            step(state, tangent, gain, c, s, order, False, 1.0, gradient, dt)
            state *= contract
        if derivative:
            for index in observed:
                tangent[index] = -2 * (
                    state[index + modes] - target[sample, index + modes]
                )
                tangent[index + modes] = 2 * (state[index] - target[sample, index])
            correction = 1.0
            for _ in range(steps):
                correction *= contract**2
                state /= contract
                tangent /= contract
                step(state, tangent, gain, c, s, order, True, correction, gradient, dt)
    return result, gradient / max(1, len(start))


rotate_inplace = njit(cache=True)(rotate_inplace)
step = njit(cache=True)(step)
integrate = njit(cache=True)(integrate)


class FastField:
    def __init__(self, frequency, order, *, steps=STEPS, dt=DT):
        self.steps, self.dt = steps, dt
        self.frequency = np.asarray(frequency)
        self.order = order
        self.cos = np.cos(self.frequency * dt / 2)
        self.sin = np.sin(self.frequency * dt / 2)
        self.plan = encode(order, len(self.frequency))

    def gradient(self, start, y, weights, decay, observed):
        _, g = integrate(
            start.reshape(len(start), -1),
            y.reshape(len(y), -1),
            weights,
            self.cos,
            self.sin,
            self.plan,
            np.exp(-decay * self.dt),
            np.asarray(observed),
            True,
            self.steps,
            self.dt,
        )
        return g

    def emit(self, start, weights, decay):
        x = start.reshape(len(start), -1)
        result, _ = integrate(
            x,
            x,
            weights,
            self.cos,
            self.sin,
            self.plan,
            np.exp(-decay * self.dt),
            np.empty(0, dtype=np.int64),
            False,
            self.steps,
            self.dt,
        )
        return result.reshape(start.shape)


def taped_grad(start, target, gain, c, s, order, contract, observed, steps, dt):
    """Exact discrete backprop with an activation tape, independent of echo."""
    modes = len(c)
    gradient = np.zeros(len(gain))
    for sample in range(len(start)):
        state = start[sample].copy()
        tape = np.empty((steps, len(order), 3))
        for tick in range(steps):
            rotate_inplace(state, c, s, 1)
            for ix in range(len(order)):
                edge, i, j, k, sign = order[ix]
                a, b, d = state[i], state[j], state[k]
                tape[tick, ix, 0], tape[tick, ix, 1], tape[tick, ix, 2] = a, b, d
                h = sign * dt / 2 * gain[edge]
                state[(i + modes) % (2 * modes)] += (h if i >= modes else -h) * b * d
                state[(j + modes) % (2 * modes)] += (h if j >= modes else -h) * a * d
                state[(k + modes) % (2 * modes)] += (h if k >= modes else -h) * a * b
            rotate_inplace(state, c, s, 1)
            state *= contract
        delta = np.zeros(2 * modes)
        for i in observed:
            delta[i] = 2 * (state[i] - target[sample, i])
            delta[i + modes] = 2 * (state[i + modes] - target[sample, i + modes])
        for tick in range(steps - 1, -1, -1):
            delta *= contract
            rotate_inplace(delta, c, s, -1)
            for ix in range(len(order) - 1, -1, -1):
                edge, i, j, k, sign = order[ix]
                a, b, d = tape[tick, ix]
                h = sign * dt / 2
                li = (h if i >= modes else -h) * delta[(i + modes) % (2 * modes)]
                lj = (h if j >= modes else -h) * delta[(j + modes) % (2 * modes)]
                lk = (h if k >= modes else -h) * delta[(k + modes) % (2 * modes)]
                gradient[edge] += li * b * d + lj * a * d + lk * a * b
                delta[i] += gain[edge] * (lj * d + lk * b)
                delta[j] += gain[edge] * (li * d + lk * a)
                delta[k] += gain[edge] * (li * b + lj * a)
            rotate_inplace(delta, c, s, -1)
    return gradient / len(start)


taped_grad = njit(cache=True)(taped_grad)


def backprop_gradient(model, x, y, weights, decay, observed):
    return taped_grad(
        x.reshape(len(x), -1),
        y.reshape(len(y), -1),
        weights,
        model.cos,
        model.sin,
        model.plan,
        np.exp(-decay * model.dt),
        np.asarray(observed),
        model.steps,
        model.dt,
    )


@njit(cache=True)
def integrate_quadratures(start, weights, updates, steps, contraction):
    result = start.copy()
    for row in result:
        for _ in range(steps):
            for op in range(len(updates)):
                target, left, right = updates[op]
                row[target] += weights[op] * row[left] * row[right]
            if contraction != 1:
                row *= contraction
    return result


class QuadratureField(FastField):
    """Exact forward specialization for invariant real/imaginary quadratures."""

    def __init__(self, frequency, order, *, active, **options):
        super().__init__(frequency, order, **options)
        if np.any(self.frequency):
            raise ValueError("fixed quadratures require a stationary rotating frame")
        modes = len(self.frequency)
        self.active = np.array(active, dtype=np.int64)
        self.inactive = np.setdiff1d(np.arange(2 * modes), self.active)
        index = {coordinate: slot for slot, coordinate in enumerate(self.active)}
        updates = []
        for edge, i, j, k, sign in self.plan:
            for output, left, right in ((i, j, k), (j, i, k), (k, i, j)):
                if left in index and right in index:
                    target = (output + modes) % (2 * modes)
                    if target not in index:
                        raise ValueError(
                            "quadrature subspace is not invariant under the plan"
                        )
                    updates.append(
                        (
                            edge,
                            index[target],
                            index[left],
                            index[right],
                            sign if output >= modes else -sign,
                        )
                    )
        updates = np.asarray(updates, dtype=np.int64).reshape(-1, 5)
        self.update_indices = np.ascontiguousarray(updates[:, 1:4])
        self.update_edges = updates[:, 0]
        self.update_steps = updates[:, 4] * (self.dt / 2)

    def emit(self, start, weights, decay):
        expanded = start.reshape(len(start), -1)
        if np.any(expanded[:, self.inactive]):
            return super().emit(start, weights, decay)
        result = np.zeros_like(expanded)
        result[:, self.active] = integrate_quadratures(
            np.ascontiguousarray(expanded[:, self.active]),
            self.update_steps * weights[self.update_edges],
            self.update_indices,
            self.steps,
            np.exp(-decay * self.dt),
        )
        return result.reshape(start.shape)
