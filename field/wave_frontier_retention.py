"""Continue plasticity in all four levels and retest old and new physical skills."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .active_wave import SIGNS, save
from .wave_autogrowth import PUMP, downstream, incoming, internal_stream, load_checkpoint
from .wave_choices import live_tick
from .wave_frontier import ADMIT, MODES, carrier, habitat, old_skills, step

TICKS = 3200
INTERVAL = 40


def assay(snapshot, env, action, weight):
    probes = []
    for amplitude in (.84, 1.09):
        incoming_wave = SIGNS[:, 0]*carrier(snapshot, amplitude)
        active = step(env, incoming_wave, action, np.ones(4), weight, np.zeros((4, MODES)))[0]
        neutral = step(env, incoming_wave, action, np.ones(4), np.zeros(MODES), np.zeros((4, MODES)))[0]
        direction = weight/max(np.linalg.norm(weight), 1e-16)
        probes.append(float(np.sum((active@direction)**2)/max(np.sum((neutral@direction)**2), 1e-16)))
    return dict(**old_skills(snapshot), d=bool(min(probes) > 1.6), d_gain=min(probes))


def trial(path):
    evidence = json.loads(path.read_text())
    seed = evidence['seed']
    rng = np.random.default_rng(seed+670000)
    old = load_checkpoint(evidence['source'])
    state, geometry, route, plant, c_action, c_gain = old
    env = habitat(seed+5)
    action = evidence['branches']['active']['action']
    weight = np.array(evidence['branches']['active']['weight'])
    initial = assay(old, env, action, weight)
    continuation = internal_stream(rng, route)[:TICKS]@geometry.T
    echo = np.zeros((4, MODES))
    for t, strike in enumerate(continuation, 1):
        live_tick(state, strike, geometry)
        if t%INTERVAL != 0:
            continue
        amplitude = float(rng.uniform(.85, 1.14))
        wave, _ = incoming(state, geometry, route, amplitude)
        _, delta, _ = downstream(wave, geometry, route, plant, c_action, PUMP, np.ones(4), c_gain)
        # Reinforce the previously addressed physical route, without giving a
        # fixed target vector or freezing the old gates.
        c_gain += .016*(4*delta.mean(axis=0)-c_gain)
        snapshot = state, geometry, route, plant, c_action, c_gain
        incoming_wave = SIGNS[:, 0]*carrier(snapshot, amplitude)
        current, measured, _ = step(env, incoming_wave, action, np.ones(4), weight, .035*echo)
        echo = current
        if np.linalg.norm(measured) > ADMIT:
            weight += .026*(1.7*measured-weight)
    final = assay((state, geometry, route, plant, c_action, c_gain), env, action, weight)
    return dict(seed=seed, initial=initial, final=final, final_c=c_gain.tolist(), final_d=weight.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    base = Path('results/wave_frontier')
    output = base/'retention'
    output.mkdir(exist_ok=True, parents=True)
    paths = sorted((base/'blind').glob('32[12]*.json'))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(path, pool.submit(trial, path)) for path in paths if not (output/path.name).exists()]
        for path, job in jobs:
            row = job.result()
            save(output/path.name, row)
            print(row['seed'], row['final'], flush=True)
    rows = [json.loads((output/path.name).read_text()) for path in paths]
    save(output/'summary.json', dict(ticks=TICKS, probes=TICKS//INTERVAL, starts=len(rows),
                    retained={skill:sum(r['final'][skill] for r in rows) for skill in ('a','b','c','d')},
                    jointly=sum(all(r['final'][skill] for skill in ('a','b','c','d')) for r in rows),
                    median_d_gain=float(np.median([r['final']['d_gain'] for r in rows]))))


if __name__ == '__main__':
    main()
