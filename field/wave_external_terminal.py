"""Evaluate a local terminal forecast, alone and correcting a causal reference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_external import (COLUMNS, FIELD_SEEDS, HORIZONS, MODES, WIDTH, block_ci,
                            hourly, inputs, local_wave, online, ridge, scores)

RATES = (0.0, .005, .02, .06, .18)


def variant(x, y, h, train, test, validation, valid, anchor=None):
    target = y.copy()
    if anchor is not None:
        target[h:] -= anchor
    candidates = []
    for rate in RATES:
        forecast, weights = online(x, target, h, rate, train, valid=valid)
        if anchor is not None:
            forecast += anchor
        loss = np.mean((forecast[validation]-y[h:][validation])**2)
        candidates.append((loss, rate, forecast, weights))
    _, rate, forecast, weights = min(candidates, key=lambda row: row[0])
    continued, updated = online(x, target, h, rate, train, test, valid=valid)
    if anchor is not None:
        continued += anchor
    return rate, forecast, continued, weights, updated


def evaluate(name, source, output):
    hours, data, valid, _ = hourly(source, name)
    n = len(data)
    train, test = int(.6*n), int(.8*n)
    raw, lag, y, scale = inputs(hours, data, train)
    results, contexts, parameters = {}, {}, {}
    for h in HORIZONS:
        idx = np.arange(n-h)
        paired = valid[:-h] & valid[h:]
        val = (idx >= train) & (idx+h < test) & paired
        hold = (idx >= test) & paired
        refs = {'persistence': y[:-h], 'daily': y[np.maximum(idx+h-24, 0)],
                'weekly': y[np.maximum(idx+h-168, 0)]}
        basic = np.column_stack((refs['persistence'], refs['daily'], refs['weekly']))
        calibration = np.ones((len(idx), 4))
        calibration[:, :3] = basic
        fit = (idx >= 168) & (idx+h < train) & paired
        coefficients = np.linalg.lstsq(calibration[fit], y[h:][fit], rcond=None)[0]
        refs['blend'] = calibration@coefficients
        refs['lag_ridge'] = ridge(lag, y, h, train, val, valid)[0]
        selected = min(refs, key=lambda m: np.mean((refs[m][val]-y[h:][val])**2))
        base = refs[selected]
        results[str(h)] = dict(anchor=selected, test_rows=int(hold.sum()),
                               anchors={key: scores(p, y[h:], hold, scale) for key, p in refs.items()},
                               variants={})
        contexts[h] = selected, base, val, hold
        parameters[f'{h}_blend'] = coefficients
    for seed in FIELD_SEEDS:
        for mode in MODES:
            trace, _, _ = local_wave(raw, seed, mode)
            x = np.column_stack((np.ones(n), trace[:, -WIDTH:]))
            for h in HORIZONS:
                _, base, val, hold = contexts[h]
                for kind in ('terminal', 'terminal_residual'):
                    if kind == 'terminal' and mode != 'plastic_field':
                        continue
                    anchor = base if kind == 'terminal_residual' else None
                    rate, predicted, continued, weights, updated = variant(x, y, h, train, test, val, valid, anchor)
                    key = f'{kind}_{mode}_{seed}'
                    results[str(h)]['variants'][key] = dict(
                        rate=rate, frozen=scores(predicted, y[h:], hold, scale),
                        prequential=scores(continued, y[h:], hold, scale),
                        frozen_gain_ci=block_ci(predicted, base, y[h:], hold),
                        prequential_gain_ci=block_ci(continued, base, y[h:], hold))
                    parameters[f'{key}_{h}'] = weights
                    parameters[f'{key}_{h}_prequential'] = updated
            print('terminal', name, seed, mode, flush=True)
    for row in results.values():
        row['averages'] = {}
        for variant_name in ('terminal_plastic_field', *(f'terminal_residual_{m}' for m in MODES)):
            runs = [row['variants'][f'{variant_name}_{seed}'] for seed in FIELD_SEEDS]
            row['averages'][variant_name] = {mode: float(np.mean([r[mode]['rmse'] for r in runs]))
                                             for mode in ('frozen', 'prequential')}
    path = output / (name+'-terminal-weights.npz')
    with path.with_suffix('.tmp').open('wb') as handle:
        np.savez_compressed(handle, **parameters)
    path.with_suffix('.tmp').replace(path)
    save(output/(name+'-terminal.json'), dict(dataset=name, selected_seeds=list(FIELD_SEEDS), results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('results/field_external/data'))
    parser.add_argument('--output', type=Path, default=Path('results/field_external/confirmed'))
    parser.add_argument('--dataset', choices=('all', *COLUMNS), default='all')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = list(COLUMNS) if args.dataset == 'all' else [args.dataset]
    with ProcessPoolExecutor(max_workers=len(datasets)) as pool:
        futures = [pool.submit(evaluate, name, args.data/(name+'.zip'), args.output) for name in datasets]
        for future in futures:
            future.result()


if __name__ == '__main__':
    main()
