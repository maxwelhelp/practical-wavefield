"""Separate terminal information, readout training, and delay placement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_external import (COLUMNS, FIELD_SEEDS, FIELD_TAPS, HORIZONS, RATES, WIDTH,
                            hourly, inputs, local_wave, online, ridge, scores)


def evaluate(name, path, output):
    hours, data, valid, _ = hourly(path, name)
    n = len(hours)
    train, test = int(.60*n), int(.80*n)
    raw, lag, target, scale = inputs(hours, data, train)
    result = {}
    for seed in FIELD_SEEDS:
        original, _, _ = local_wave(raw, seed, 'plastic_field')
        shorter_at_end, _, _ = local_wave(raw, seed, 'plastic_field', taps=FIELD_TAPS[::-1])
        projection = np.linalg.qr(np.random.default_rng(seed+900).normal(size=(original.shape[1], WIDTH)))[0]
        def port(x):
            return np.column_stack((np.ones(n), x))

        models = {
            'original_terminal': port(original[:, -WIDTH:]),
            'reversed_terminal': port(shorter_at_end[:, -WIDTH:]),
            'distributed_matched_width': port(original @ projection),
            'all_field': port(original),
            'original_lags': lag,
        }
        for h in HORIZONS:
            origin = np.arange(n-h)
            valid_pairs = valid[:-h] & valid[h:]
            val = (origin >= train) & (origin+h < test) & valid_pairs
            hold = (origin >= test) & valid_pairs
            truth = target[h:]
            rows = result.setdefault(str(h), {})
            for mode, x in models.items():
                batch, penalty = ridge(x, target, h, train, val, valid)
                row = dict(width=x.shape[1], ridge=scores(batch, truth, hold, scale), ridge_penalty=penalty)
                if mode in ('original_terminal', 'reversed_terminal'):
                    choices = []
                    for rate in RATES:
                        forecast, _ = online(x, target, h, rate, train, valid=valid)
                        choices.append((np.mean((forecast[val]-truth[val])**2), rate, forecast))
                    _, rate, frozen = min(choices, key=lambda run: run[0])
                    continued, _ = online(x, target, h, rate, train, test, valid=valid)
                    row.update(local_frozen=scores(frozen, truth, hold, scale),
                               local_online=scores(continued, truth, hold, scale), rate=rate)
                rows[f'{mode}_{seed}'] = row
        print(name, seed, 'complete', flush=True)

    summary = {}
    for horizon, rows in result.items():
        summary[horizon] = {}
        for mode in ('original_terminal', 'reversed_terminal', 'distributed_matched_width',
                     'all_field', 'original_lags'):
            runs = [rows[f'{mode}_{seed}'] for seed in FIELD_SEEDS]
            summary[horizon][mode] = {kind: float(np.mean([run[kind]['rmse'] for run in runs]))
                                      for kind in ('ridge', 'local_frozen', 'local_online') if kind in runs[0]}
    save(output/(name+'.json'), dict(dataset=name, original_taps=FIELD_TAPS,
                                    reversed_taps=FIELD_TAPS[::-1], held_hours=int(n-test),
                                    seed_set=FIELD_SEEDS, rmse_means=summary, runs=result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/field_external/readout_audit'))
    parser.add_argument('--data', type=Path, default=Path('results/field_external/data'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=len(COLUMNS)) as pool:
        futures = [pool.submit(evaluate, name, args.data/(name+'.zip'), args.output) for name in COLUMNS]
        for future in futures:
            future.result()


if __name__ == '__main__':
    main()
