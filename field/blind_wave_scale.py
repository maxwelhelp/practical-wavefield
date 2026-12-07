"""Scale the simulated body while bounding the width of each learned output junction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import save
from .blind_wave import (ACTIONS, PORTS, PULSE, TRAIN, VALID, TEST, World, admit_prediction, intervals,
                         lag_features, lasso_features, local_memory, make_world, metrics, normalized,
                         optimal, records, reservoir, wave_online, wave_state)

SIZES = (32, 64, 128, 256, 512)
STARTS = 8
MODELS = ('lasso', 'esn', 'local_memory', 'physical_body', 'field_admitted', 'lasso_admitted', 'esn_admitted')


def guard(repo):
    d = json.loads((repo/'blind_wave/v5/blind/summary.json').read_text())
    for family in ('32_quadratic', '64_quadratic', '64_shift'):
        for reference in ('vs_lasso', 'vs_esn'):
            if d[family][reference]['field_admitted']['ci'][1] > 1.05:
                raise ValueError('The blinded quality margin must be verified before scaling')
    for family in ('64_linear', '64_shuffled'):
        if d[family]['admitted_worlds']['field_admitted'] != 0:
            raise ValueError('The blinded null controls must pass before scaling')
    late = json.loads((repo/'wave_frontier/blind/summary.json').read_text())
    wiring = json.loads((repo/'wave_wiring/verified/summary.json').read_text())
    if late['a_b_c_d'] != late['n'] or wiring['arms']['field']['total_false'] != 0:
        raise ValueError('The fourth skill and the unseen wiring must pass before scaling')


def patch_world(seed, size):
    """A fixed observed neighborhood inside a larger, sparsely connected medium."""
    cells = [make_world(seed+103*k, 32, 'quadratic') for k in range(size//32)]
    observation = np.zeros((size, PORTS))
    observation[:32] = cells[0].ports
    neighbors = np.concatenate([c.neighbors+32*k for k,c in enumerate(cells)])
    # Swap two links at each patch boundary. Each site still has one delayed
    # neighbor and each boundary sends a wave in both directions.
    for k in range(len(cells)-1):
        a, b = 32*k+31, 32*(k+1)+30
        neighbors[a], neighbors[b] = neighbors[b], neighbors[a]
    return World(observation, neighbors, np.concatenate([c.attenuation for c in cells]),
                 np.concatenate([c.directions for c in cells]),
                 np.concatenate([c.groups+32*k for k,c in enumerate(cells)]),
                 np.concatenate([c.strength for c in cells]), cells[0].delay, cells[0].noise, 'quadratic')


def trial(size, seed, local=False):
    world = patch_world(seed, size) if local else make_world(seed, size, 'quadratic')
    splits = [records(world, seed+58000+k, count) for k, count in enumerate((TRAIN, VALID, TEST))]
    h, action, observed, truth = [np.concatenate([sp[k] for sp in splits]) for k in range(4)]
    cut = TRAIN+VALID
    mean = np.stack([np.mean(observed[:TRAIN][action[:TRAIN] == p], axis=0) for p in range(ACTIONS)])
    ref = mean[action]
    setup = {}
    forecasts = {}
    outcomes = {}
    body_width = 32 if local else size
    bounded = min(body_width, 64)
    def pooled_wave():
        wave = wave_state(h, body_width, seed+71400)
        groups = min(body_width//PORTS, bounded//PORTS)
        sections = np.array_split(wave.reshape(len(wave), -1, PORTS), groups, axis=1)
        return np.column_stack([section.mean(1) for section in sections])

    for model, build, fit in (
        ('lasso', lambda: lasso_features(h, bounded), lambda x: optimal(x, action, observed, TRAIN, VALID//2, True)),
        ('esn', lambda: reservoir(h, bounded, seed+71400), lambda x: optimal(x, action, observed, TRAIN, VALID//2, False)),
        ('local_memory', lambda: lasso_features(h, bounded), lambda x: local_memory(x, action, observed, TRAIN, VALID//2)),
        ('physical_body', pooled_wave, lambda x: wave_online(x, action, observed, TRAIN, VALID//2)),
    ):
        clock = perf_counter()
        x = normalized(build(), TRAIN)
        setup[model] = dict(lanes=x.shape[1], representation_seconds=perf_counter()-clock)
        clock = perf_counter()
        _, _, pred, w = fit(x)
        setup[model].update(fit_seconds=perf_counter()-clock, coefficients=w.size+ACTIONS*truth.shape[1])
        forecasts[model] = pred
        outcomes[model] = metrics(pred, truth, ref, cut, action)
    for model, sources in (('field_admitted', ('physical_body','local_memory')),
                           ('lasso_admitted', ('lasso',)), ('esn_admitted', ('esn',))):
        pred, seen = admit_prediction({key:forecasts[key] for key in sources}, ref, observed, action, TRAIN, cut)
        outcomes[model] = dict(**metrics(pred, truth, ref, cut, action), admissions=seen)
    return dict(size=size, seed=seed, models=outcomes, resources=setup, probes=TRAIN,
                physical_energy=TRAIN*2*PULSE**2, max_world_slots=(TRAIN+VALID+TEST)*size,
                max_wave_slots=(TRAIN+VALID+TEST)*body_width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--local-sensors', action='store_true')
    args = parser.parse_args()
    repo = Path('results')
    guard(repo)
    root = repo/'blind_wave'/('localized_scale' if args.local_sensors else 'bounded_scale')
    root.mkdir(exist_ok=True, parents=True)
    cases = ([(size, 37500+i) for i in range(STARTS) for size in SIZES] if args.local_sensors else
             [(size, 36500+j*100+i) for j, size in enumerate(SIZES) for i in range(STARTS)])
    def identifier(size, seed):
        return f'{size}-{seed}' if args.local_sensors else str(seed)
    save(root/'protocol.json', dict(cases=cases, train=TRAIN, validation=VALID, test=TEST,
                                   max_history_modes=32 if args.local_sensors else 64,
                                   models=list(MODELS), local_sensors=args.local_sensors))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [(identifier(width,seed), pool.submit(trial,width,seed,args.local_sensors))
                 for width, seed in cases if not (root/f'{identifier(width,seed)}.json').exists()]
        for key, job in tasks:
            r = job.result()
            save(root/f'{key}.json', r)
            print(key,r['size'],{k:round(r['models'][k]['energy_skill'],4) for k in MODELS},flush=True)
    messages = {}
    for size in SIZES:
        rows = [json.loads((root/f'{identifier(width,seed)}.json').read_text()) for width, seed in cases if width==size]
        messages[str(size)] = dict(n=len(rows),
                skills={k:float(np.mean([r['models'][k]['energy_skill'] for r in rows])) for k in MODELS},
                against_lasso=intervals(rows, 'field_admitted', 'lasso_admitted'),
                physical_only_against_lasso=intervals(rows, 'physical_body', 'lasso_admitted'),
                physical_lanes=rows[0]['resources']['physical_body']['lanes'],
                physical_trace_seconds=float(np.mean([r['resources']['physical_body']['representation_seconds'] for r in rows])),
                max_wave_slots=max(r['max_wave_slots'] for r in rows))
    save(root/'summary.json', messages)


if __name__ == '__main__':
    main()
