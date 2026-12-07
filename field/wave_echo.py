"""An exact symplectic wave split and its numerical Hamiltonian echo."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_endogenous_growth import rotation

# Expand Re((q_i+ip_i)(q_j+ip_j)(q_k-ip_k)) into real monomials.
TERMS = ((0, 0, 0, 1), (1, 1, 0, -1), (0, 1, 1, 1), (1, 0, 1, 1))
TRIADS = ((0, 1, 3), (3, 2, 4), (4, 1, 5), (5, 2, 6))
STEPS = 28
DT = .09
EPS = 1e-6


def rotate(z, omega, duration):
    q, p = z[:, 0, :], z[:, 1, :]
    cos, sin = np.cos(omega * duration), np.sin(omega * duration)
    return np.stack((cos * q + sin * p, cos * p - sin * q), axis=1)


def operators(triads):
    direct = [(g, ((a, i), (b, j), (c, k)), sign)
              for g, (i, j, k) in enumerate(triads) for a, b, c, sign in TERMS]
    return direct + direct[::-1]


def conservative(z, gain, omega, order, duration, trace=False):
    z = rotate(z, omega, duration / 2)
    momentum = np.zeros((len(z), len(gain))) if trace else None
    for edge, cells, sign in order:
        coeff = sign * duration / 2
        values = [z[:, part, i] for part, i in cells]
        if trace:
            momentum[:, edge] -= coeff * values[0] * values[1] * values[2]
        for c, (part, i) in enumerate(cells):
            z[:, 1 - part, i] += (2 * part - 1) * coeff * gain[edge] * values[(c+1)%3] * values[(c+2)%3]
    return rotate(z, omega, duration / 2), momentum


def forward(z, gain, omega, order, decay):
    for _ in range(STEPS):
        z, _ = conservative(z, gain, omega, order, DT)
        z *= np.exp(-decay * DT)
    return z


def j_operator(z):
    return np.stack((z[:, 1, :], -z[:, 0, :]), axis=1)


def echo(z, target, gain, omega, order, decay, branch, out):
    last = forward(z, gain, omega, order, decay)
    target_wave = np.zeros_like(last)
    target_wave[:, :, out] = 2 * (last[:, :, out] - target[:, :, out])
    a, b = last, last - EPS * j_operator(target_wave)
    g = np.zeros(len(gain))
    growth = np.exp((1 if branch != 'passive' else -1)*decay*DT)
    for tick in range(1, STEPS+1):
        a, ma = conservative(a * growth, gain, omega, order, -DT, trace=True)
        b, mb = conservative(b * growth, gain, omega, order, -DT, trace=True)
        weight = np.exp(-2 * decay * DT * tick) if branch == 'compensated' else 1.
        g += weight * (mb - ma).mean(axis=0) / EPS
    return g, j_operator(b-a)/EPS * (np.exp(-2 * decay * DT * STEPS)
                                     if branch == 'compensated' else 1.)


def backprop(z, target, gain, omega, order, decay, out):
    import torch

    dtype = torch.float64
    initial = torch.tensor(z, dtype=dtype, requires_grad=True)
    weights = torch.tensor(gain, dtype=dtype, requires_grad=True)
    cos = torch.as_tensor(np.cos(omega*DT/2))
    sin = torch.as_tensor(np.sin(omega*DT/2))
    indices = [torch.nn.functional.one_hot(torch.tensor(i), z.shape[-1]).to(dtype)
               for i in range(z.shape[-1])]

    def rot(q, p):
        return cos*q + sin*p, cos*p - sin*q

    parts = rot(initial[:, 0, :], initial[:, 1, :])
    for step in range(STEPS):
        if step:
            parts = rot(*parts)
        for edge, cells, sign in order:
            values = [parts[part][:, i] for part, i in cells]
            changed = list(parts)
            for c, (part, i) in enumerate(cells):
                term = (2*part-1) * sign * DT / 2 * weights[edge] * values[(c+1)%3] * values[(c+2)%3]
                changed[1-part] = changed[1-part] + term[:, None] * indices[i]
            parts = tuple(changed)
        parts = tuple(value * np.exp(-decay*DT) for value in rot(*parts))
    final = torch.stack(parts, dim=1)
    loss = ((final[:, :, out] - torch.tensor(target[:, :, out]))**2).sum((1, 2)).mean()
    g, state = torch.autograd.grad(loss, (weights, initial))
    return g.detach().numpy(), state.detach().numpy() * len(z)


def chain_rule(z, target, gain, omega, order, decay, out):
    """Reference BPTT using the explicit Jacobian of each conservative shear."""
    contract = np.exp(-decay*DT)
    record = []
    for _ in range(STEPS):
        z = rotate(z, omega, DT/2)
        tapes = []
        for edge, cells, sign in order:
            h = sign*DT/2
            values = tuple(z[:, part, i].copy() for part, i in cells)
            tapes.append((edge, cells, h, values))
            for c, (part, i) in enumerate(cells):
                z[:, 1-part, i] += (2*part-1)*h*gain[edge]*values[(c+1)%3]*values[(c+2)%3]
        z = rotate(z, omega, DT/2) * contract
        record.append(tapes)
    error = np.zeros_like(z)
    error[:, :, out] = 2*(z[:, :, out]-target[:, :, out])
    grad = np.zeros(len(gain))
    for step in reversed(record):
        error = rotate(error*contract, omega, -DT/2)
        for edge, cells, h, values in reversed(step):
            for c, (part, i) in enumerate(cells):
                a, b = (c+1)%3, (c+2)%3
                coeff = (2*part-1)*h*error[:, 1-part, i]
                grad[edge] += np.mean(coeff*values[a]*values[b])
                error[:, cells[a][0], cells[a][1]] += coeff*gain[edge]*values[b]
                error[:, cells[b][0], cells[b][1]] += coeff*gain[edge]*values[a]
        error = rotate(error, omega, -DT/2)
    return grad, error


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(1e-10, np.linalg.norm(b)))


def metrics(result, truth):
    g, state = result
    expected, expected_state = truth
    return dict(parameter_error=relative(g, expected), code_error=relative(state, expected_state),
                per_edge=(abs(g-expected)/np.maximum(1e-8, abs(expected))).tolist(),
                deep_absolute_error=float(abs(g[0]-expected[0])),
                deep_true=float(expected[0]), deep_estimate=float(g[0]),
                correct_signs=int(np.sum(np.sign(g) == np.sign(expected))))


def map_defect(transform, x):
    n = len(x) // 2
    eye = np.eye(n)
    j = np.block([[np.zeros_like(eye), eye], [-eye, np.zeros_like(eye)]])
    jac = np.stack([(transform(x+h)-transform(x-h))/2e-5 for h in np.eye(len(x))*1e-5], axis=1)
    return relative(jac.T @ j @ jac, j)


def compare_maps(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(0., .44, 6)
    gain = np.array([.4])
    tone = np.array([.2,.6,.9])
    cells = tuple(np.array([i]) for i in range(3))
    def old(v):
        z = v[:3]+1j*v[3:]
        rotation(z,*cells,gain,np.exp(-.35j)*np.ones(1))
        return np.r_[z.real,z.imag]
    def hamiltonian(v):
        state = v.reshape(1, 2, 3)
        return conservative(state,gain,tone,operators(((0,1,2),)),1.)[0].ravel()
    return dict(live_symplectic_defect=map_defect(old,x),
                hamiltonian_symplectic_defect=map_defect(hamiltonian,x),
                live_energy_drift=float(abs(np.sum(old(x)**2)-np.sum(x**2))))


def batch(rng, n):
    z = rng.normal(0., .44, (n, 2, 7))
    z[:, :, 3:] *= .2
    return z


def audit(seed):
    rng = np.random.default_rng(seed)
    order = operators(TRIADS)
    omega = rng.uniform(.3, 1.15, 7)
    start = batch(rng, 8)
    gain = rng.uniform(.30, .65, 4)
    teacher = rng.uniform(.58, .92, 4)
    rows={}
    for decay in (0., .05, .20):
        target = forward(start, teacher, omega, order, decay)
        truth = backprop(start, target, gain, omega, order, decay, [6])
        direct = chain_rule(start, target, gain, omega, order, decay, [6])
        for obtained, expected in zip(direct, truth):
            np.testing.assert_allclose(obtained, expected, atol=2e-12, rtol=2e-10)
        rows[str(decay)] = {
            mode: metrics(echo(start,target,gain,omega,order,decay,mode,[6]),truth)
            for mode in ('passive','inverse','compensated')
        }
    return dict(seed=seed, maps=compare_maps(seed), comparison=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/wave_echo'))
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--workers', type=int, default=4)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    seeds = range(87200, 87200+args.seeds)
    missing = [s for s in seeds if not (args.output/f'{s}.json').exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(audit, missing):
            save(args.output/f"{row['seed']}.json", row)
            print('checked', row['seed'], flush=True)
    rows = [json.loads((args.output/f'{s}.json').read_text()) for s in seeds]
    ranges={}
    for decay in rows[0]['comparison']:
        ranges[decay]={}
        for mode in rows[0]['comparison'][decay]:
            cohort=[r['comparison'][decay][mode] for r in rows]
            ranges[decay][mode]={k: float(np.median([r[k] for r in cohort]))
                                  for k in ('parameter_error','code_error','deep_absolute_error')}
            ranges[decay][mode]['median_relative_each_edge']=np.median(
                [r['per_edge'] for r in cohort],axis=0).tolist()
    save(args.output/'summary.json',dict(rows=rows, median=ranges,
         maps={k:float(np.median([r['maps'][k] for r in rows])) for k in rows[0]['maps']}))
    print(ranges,flush=True)


if __name__=='__main__':
    main()
