"""Learn an addressable sparse graph between physical ports without being told its wires."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .active_wave import SIGNS, save
from .blind_wave import mixed
from .vector_polarization import rotation
from .vector_wave import second_gate

PARENTS, PUMPS, OUTPUTS = 3, 8, 7
WIDTH = PARENTS+PUMPS+OUTPUTS
CHOICES = PARENTS*PUMPS
BUDGET = 112
PUMP = .74
ADMISSION = .031
SEEDS = range(33000, 33024)
MODES = ('field', 'uniform', 'linear', 'phase_null', 'silence_one', 'replay_one')


def hidden_graph(seed):
    rng = np.random.default_rng(seed)
    slots = rng.choice(CHOICES, 6, replace=False)
    parents, pumps = np.divmod(slots, PUMPS)
    targets = rng.integers(OUTPUTS, size=len(slots))+PARENTS+PUMPS
    strength = rng.uniform(.9, 1.7, len(slots))
    frame = rotation(rng, WIDTH)
    edges = np.column_stack((parents, PARENTS+pumps, targets))
    return frame, edges, strength, slots


def pulse(frame, edges, strength, action, amplitude, lag, weight, linear=False):
    parent, pump = divmod(action, PUMPS)
    incident = (amplitude*SIGNS[:, 0,None]*frame[:, parent]
                + PUMP*lag[:, None]*SIGNS[:, 1,None]*frame[:, PARENTS+pump])
    latent = incident@frame
    if not linear:
        for edge, value in zip(edges, strength):
            mixed(latent, edge[None, :], np.array([value]))
    altered = latent@frame.T
    outgoing = np.stack([second_gate(row, weight) for row in altered])
    return altered-incident, outgoing


def recover(graph, mode, amplitudes, order, sensor, signs, missing):
    frame, edges, strength, _ = graph
    visits = np.zeros(CHOICES, int)
    estimates = np.zeros((CHOICES, WIDTH))
    weights = np.zeros_like(estimates)
    first = None
    received_energy = 0.
    for t in range(BUDGET):
        if mode == 'uniform':
            action = int(order[t])
        else:
            # Admit supported persistent correlations and visit less examined
            # addresses. Once a link is admitted, focus stays on others.
            confidence = .105/np.sqrt(visits+.25)
            promise = np.minimum(np.linalg.norm(estimates, axis=1), .04)
            transferred = np.linalg.norm(weights, axis=1)>0
            action = int(np.argmax(confidence+.30*promise-.044*transferred))
        amp = amplitudes[t] if amplitudes.ndim == 1 else amplitudes[t, action//PUMPS]
        if action == missing and mode in ('silence_one', 'replay_one'):
            # Suppress the expressed parent signal on a single phase address.
            nominal = amp
            amp = .24*nominal
            if mode == 'replay_one':
                amp += .76*nominal
        lag = signs[t] if mode == 'phase_null' else np.ones(4)
        changed, outgoing = pulse(frame, edges, strength, action, amp, lag, weights[action],
                                  linear=mode == 'linear')
        received_energy += float(np.sum(outgoing**2))
        residual = (SIGNS[:,0]*SIGNS[:,1])@changed/4+sensor[t, action]
        visits[action] += 1
        estimates[action] += (residual-estimates[action])/visits[action]
        if visits[action] >= 3 and np.linalg.norm(estimates[action]) > ADMISSION:
            if first is None:
                first = t+1
            weights[action] = estimates[action]*1.85
    return visits, weights, first, received_energy


def verify(graph, weights):
    frame, edges, strength, slots = graph
    truth = set(slots.tolist())
    predicted = set(np.flatnonzero(np.linalg.norm(weights, axis=1)).tolist())
    precise, gains, addresses = 0, [], []
    for k, tensor in enumerate(weights):
        if not np.any(tensor):
            continue
        direction = tensor/np.linalg.norm(tensor)
        for amplitude in (.062, .10):
            transformed, out = pulse(frame, edges, strength, k, amplitude, np.ones(4), tensor)
            _, neutral = pulse(frame, edges, strength, k, amplitude, np.ones(4), np.zeros(WIDTH))
            change = (SIGNS[:,0]*SIGNS[:,1])@transformed/4
            alignment = abs(change@direction)/max(np.linalg.norm(change), 1e-15)
            gain = np.sum((out@direction)**2)/max(np.sum((neutral@direction)**2), 1e-15)
            gains.append(float(gain))
            if amplitude == .062 and k in truth and alignment > .9 and gain > 1.4:
                precise += 1
                addresses.append(k)
    return dict(admitted=sorted(predicted), true=sorted(truth), false=len(predicted-truth),
                identified=len(predicted&truth), functional=precise, addresses=addresses, gain=gains)


def trial(seed):
    rng = np.random.default_rng(seed+70000)
    graph = hidden_graph(seed)
    # Random ground truth is used only to specify the surgical control.
    missing = int(rng.choice(graph[3]))
    amp = rng.uniform(.076, .10, BUDGET)
    order = np.concatenate([rng.permutation(CHOICES) for _ in range(BUDGET//CHOICES+1)])
    sensor = rng.normal(0, .00055, (BUDGET, CHOICES, WIDTH))
    phases = np.array([rng.permutation([-1,-1,1,1]) for _ in range(BUDGET)])
    arms = {}
    for mode in MODES:
        visits, weights, first, energy = recover(graph, mode, amp, order, sensor, phases, missing)
        arms[mode] = dict(**verify(graph, weights), visits=visits.tolist(), first=first, output_energy=energy)
    return dict(seed=seed, ablated_address=missing, arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/wave_wiring/verified'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    import json
    protocol = dict(seeds=list(SEEDS), probes=BUDGET, threshold=ADMISSION, modes=list(MODES), alternatives=CHOICES)
    path = root/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Existing run uses a different protocol')
    save(path, protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(s, pool.submit(trial,s)) for s in SEEDS if not (root/f'{s}.json').exists()]
        for seed, future in jobs:
            row = future.result()
            save(root/f'{seed}.json', row)
            print(seed, {a:(d['identified'],d['false']) for a,d in row['arms'].items()}, flush=True)
    rows = [json.loads((root/f'{key}.json').read_text()) for key in SEEDS]
    summary = {}
    for m in MODES:
        arms = [r['arms'][m] for r in rows]
        first = [r['first'] for r in arms if r['first'] is not None]
        summary[m] = dict(mean_identified=float(np.mean([r['identified'] for r in arms])),
                          mean_functional=float(np.mean([r['functional'] for r in arms])),
                          total_false=sum(r['false'] for r in arms),
                          detected_surgical=sum(r['ablated_address'] in r['arms'][m]['admitted'] for r in rows),
                          median_first=float(np.median(first)) if first else None)
    save(root/'summary.json', dict(n=len(rows), arms=summary))


if __name__ == '__main__':
    main()
