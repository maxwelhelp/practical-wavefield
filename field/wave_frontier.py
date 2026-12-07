"""Admit a new physical coupling from an undisclosed local triad library."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .active_wave import SIGNS, save
from .blind_wave import mixed
from .vector_polarization import rotation
from .vector_wave import second_gate
from .wave_autogrowth import PUMP, downstream, incoming, load_checkpoint
from .wave_choices import assess, probe

DRIVES = 8
MODES = 17
PROBES = 40
ADMIT = .046
FRONTIER_PUMP = .74
ARMS = ('active', 'uniform', 'without_c', 'replay_c', 'scrambled_phase',
        'disconnected', 'frozen', 'no_admission', 'no_return')
SOURCE = Path('results/field_autogrowth')


@dataclass(frozen=True)
class Habitat:
    frame: np.ndarray
    edges: np.ndarray
    coupling: np.ndarray
    active: np.ndarray


def habitat(seed):
    rng = np.random.default_rng(seed)
    frame = rotation(rng, MODES)
    drives = rng.choice(DRIVES, size=3, replace=False)
    daughters = rng.choice(np.arange(DRIVES+1, MODES), size=3, replace=False)
    main = np.column_stack((np.zeros(3, int), 1+drives, daughters))
    decoys = np.column_stack((rng.integers(DRIVES+1, MODES, 4),
                              1+rng.integers(DRIVES, size=4),
                              rng.integers(DRIVES+1, MODES, 4)))
    keep = decoys[:, 0] != decoys[:, 2]
    edges = np.vstack((main, decoys[keep]))
    coupling = np.r_[rng.uniform(1.25, 2.05, 3), rng.uniform(.08, .18, keep.sum())]
    order = rng.permutation(len(edges))
    return Habitat(frame, edges[order], coupling[order], np.isin(order, np.arange(3)))


def step(hab, carriers, drive, phase, weight, return_wave, *, disconnected=False):
    """Add pump, mix locally, and apply the acquired gate to the live waveform."""
    rows = len(carriers)
    drive_phase = SIGNS[:, 1]*phase
    incident = carriers[:, None]*hab.frame[:, 0] + return_wave
    powered = incident + FRONTIER_PUMP*drive_phase[:, None]*hab.frame[:, drive+1]
    local = powered@hab.frame
    before = local.copy()
    # Random triads can share a parent. Sequential reciprocal rotations retain
    # a separate physical interaction for each entry instead of overwriting it.
    for edge, coupling, inherited in zip(hab.edges, hab.coupling, hab.active):
        if not (disconnected and inherited):
            mixed(local, edge[None, :], np.array([coupling]))
    converted = local@hab.frame.T
    output = np.array([second_gate(wave, weight) for wave in converted])
    delta = (local-before)@hab.frame.T
    measured = (SIGNS[:, 0]*SIGNS[:, 1]) @ delta / rows
    work = float(np.sum(powered**2)-np.sum(incident**2))
    loss = float(np.sum(converted**2)-np.sum(output**2))
    balance = float(np.sum(incident**2)+work-loss-np.sum(output**2))
    return output, measured, balance


def learn(arm, env, in_live, in_ablation, amplitudes, ordering, phases, sensor, test_carriers):
    visits = np.zeros(DRIVES)
    signals = np.zeros((DRIVES, MODES))
    last = np.zeros((len(SIGNS), MODES))
    weight = np.zeros(MODES)
    winner = None
    admission = None
    discrepancy = 0.
    for n in range(PROBES):
        if arm == 'uniform':
            action = int(ordering[n])
        else:
            # The policy sees previous response vectors and counts. No medium
            # edge, preferred pump, or target amplitude is given to it.
            utility = np.linalg.norm(signals, axis=1)+.038/np.sqrt(visits+.14)
            action = int(np.argmax(utility))
        parent = in_ablation if arm in ('without_c', 'replay_c') else in_live
        incoming_wave = SIGNS[:, 0]*amplitudes[n]*parent
        if arm == 'replay_c':
            incoming_wave += SIGNS[:, 0]*amplitudes[n]*(in_live-in_ablation)
        phase = phases[n] if arm == 'scrambled_phase' else np.ones(len(SIGNS))
        return_wave = .035*last if arm != 'no_return' else np.zeros_like(last)
        output, measured, balance = step(env, incoming_wave, action, phase, weight, return_wave,
                                         disconnected=arm == 'disconnected')
        discrepancy = max(discrepancy, abs(balance))
        if arm != 'frozen':
            visits[action] += 1
            signals[action] += ((measured+sensor[n, action])-signals[action])/visits[action]
        strengths = np.where(visits >= 4, np.linalg.norm(signals, axis=1), 0)
        index = int(np.argmax(strengths))
        if strengths[index] > ADMIT and arm != 'no_admission':
            winner = index
            admission = (n+1 if admission is None else admission)
            weight = signals[index]*1.7
        last = output.copy()

    ratings, gains, transfer = [], [], []
    for carrier, test in test_carriers:
        if winner is None:
            break
        # Independent evaluation over the library. This is deliberately outside
        # the controller. The transplant replaces only D's coupling vector.
        empty = np.zeros_like(last)
        truth = []
        for pump in range(DRIVES):
            _, delta, _ = step(env, SIGNS[:, 0]*carrier, pump, np.ones(4), np.zeros(MODES), empty)
            truth.append(np.linalg.norm(delta))
        ratings.append(float(truth[winner]/max(truth)))
        yes = step(env, SIGNS[:, 0]*carrier, winner, np.ones(4), weight, empty)[0]
        no = step(env, SIGNS[:, 0]*carrier, winner, np.ones(4), np.zeros(MODES), empty)[0]
        other = step(env, SIGNS[:, 0]*test, winner, np.ones(4), weight, empty)[0]
        reference = step(env, SIGNS[:, 0]*test, winner, np.ones(4), np.zeros(MODES), empty)[0]
        axis = weight/np.linalg.norm(weight)
        for a, b, out in ((yes, no, gains), (other, reference, transfer)):
            out.append(float(np.sum((a@axis)**2)/max(np.sum((b@axis)**2), 1e-16)))
    passed = bool(ratings and min(ratings) >= .72 and min(gains) > 1.6 and min(transfer) > 1.6)
    return dict(admitted=admission, action=winner, pass_d=passed, ratings=ratings, gains=gains,
                transplant=transfer, weight=weight.tolist(), probe_energy=PROBES*len(SIGNS)*FRONTIER_PUMP**2,
                max_energy_residual=discrepancy, visits=visits.tolist())


def carrier(snapshot, amplitude, ablated=False):
    state, geometry, route, plant, action, weight = snapshot
    wave, _ = incoming(state, geometry, route, amplitude)
    out, _, _ = downstream(wave, geometry, route, plant, action, PUMP, np.ones(len(SIGNS)),
                          np.zeros_like(weight) if ablated else weight)
    axis = weight/np.linalg.norm(weight)
    # Read the acquired phase port, which exists before adding any late medium.
    # The deliberately new world is connected to this accessible port.
    return float(np.mean(out@axis))


def old_skills(snapshot):
    state, geometry, route, _, _, _ = snapshot
    a = assess(state, geometry)['first_plane']
    b = probe(state, geometry)[route]
    return dict(a=bool(min(a[0], a[route+1])>.90),
                b=bool(b['whole'][route] > 1.3*b['removed_b'][route]),
                c=bool(abs(carrier(snapshot, .91)) > 1.6*abs(carrier(snapshot, .91, True))))


def trial(seed, source):
    rng = np.random.default_rng(seed)
    snapshot = load_checkpoint(source)
    env = habitat(seed+5)
    active, bypass = carrier(snapshot, .99), carrier(snapshot, .99, True)
    pulse = rng.uniform(.86, 1.14, PROBES)
    order = np.concatenate([rng.permutation(DRIVES) for _ in range(PROBES//DRIVES)])
    phases = np.array([rng.permutation([-1, -1, 1, 1]) for _ in range(PROBES)])
    sensor = rng.normal(0, .00055, (PROBES, DRIVES, MODES))
    held = [(carrier(snapshot, a), carrier(snapshot, b)) for a, b in ((.91, 1.06), (1.12, .82))]
    branches = {arm: learn(arm, env, active, bypass, pulse, order, phases, sensor, held) for arm in ARMS}
    return dict(seed=seed, source=str(source), active_carrier=active, ablated_carrier=bypass,
                retained=old_skills(snapshot), edges_hash=hashlib.sha256(env.edges.tobytes()).hexdigest(),
                branches=branches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    root = args.output or Path('results/wave_frontier')/('pilot' if args.pilot else 'blind')
    root.mkdir(parents=True, exist_ok=True)
    candidates = ([(32000+i, SOURCE/'verified'/f'{10900+i}-last.npz') for i in range(4)] if args.pilot else
                  [(32100+i, SOURCE/'verified'/f'{10904+i%20}-last.npz') for i in range(20)]
                  + [(32200+i, SOURCE/'internal'/f'{11000+i}-last.npz') for i in range(12)])
    protocol = dict(cases=[[k, str(path)] for k, path in candidates], threshold=ADMIT,
                    arms=list(ARMS), probes=PROBES, version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = root/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Existing experiment uses different conditions')
    save(path, protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(k, pool.submit(trial, k, p)) for k, p in candidates if not (root/f'{k}.json').exists()]
        for key, future in jobs:
            row = future.result()
            save(root/f'{key}.json', row)
            print(key, {a: (v['admitted'], v['pass_d']) for a, v in row['branches'].items()}, flush=True)
    rows = [json.loads((root/f'{k}.json').read_text()) for k, _ in candidates]
    stats = {}
    for arm in ARMS:
        branches = [r['branches'][arm] for r in rows]
        admitted = [b['admitted'] for b in branches if b['admitted'] is not None]
        stats[arm] = dict(success=sum(b['pass_d'] for b in branches), admitted=len(admitted),
                          median_probe=float(np.median(admitted)) if admitted else None)
    save(root/'summary.json', dict(n=len(rows), branches=stats,
                                 a_b_c_d=sum(all(r['retained'].values()) and r['branches']['active']['pass_d']
                                             for r in rows)))


if __name__ == '__main__':
    main()
