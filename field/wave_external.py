"""Chronological forecasting comparisons for a wave field on external measurements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from io import TextIOWrapper
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import csv
import hashlib

import numpy as np

from .active_wave import save

HORIZONS = (1, 6, 24)
LAGS = (0, 1, 2, 3, 6, 12, 24, 48, 168)
CELLS = 6
WIDTH = 12
FIELD_TAPS = (0, 1, 3, 12, 24, 168)
FIELD_SEEDS = (203, 419, 853)
RATES = (.015, .06, .18)
RIDGE = (.001, .03, .3, 3.)
COLUMNS = {'jena': (2, 1, 5, 4), 'tetouan': (6, 7, 8, 1, 2, 3, 4, 5)}
MODES = ('linear_field', 'fixed_field', 'plastic_field')


def hourly(path, name):
    observed = {}
    with ZipFile(path) as archive:
        member = next(s for s in archive.namelist() if s.endswith('.csv') and not s.startswith('__MACOSX'))
        with archive.open(member) as stream:
            rows = csv.reader(TextIOWrapper(stream, encoding='utf-8-sig', newline=''))
            header = next(rows)
            for row in rows:
                dt = datetime.strptime(row[0], '%d.%m.%Y %H:%M:%S' if name == 'jena' else '%m/%d/%Y %H:%M')
                if dt.minute != 0 or dt.second != 0:
                    continue
                observed[np.datetime64(dt, 'h')] = [float(row[i]) for i in COLUMNS[name]]
    hours = np.arange(min(observed), max(observed)+np.timedelta64(1, 'h'), dtype='datetime64[h]')
    valid = np.array([hour in observed for hour in hours])
    values = np.empty((len(hours), len(COLUMNS[name])))
    previous = observed[hours[0]]
    for i, hour in enumerate(hours):
        previous = observed.get(hour, previous)
        values[i] = previous
    names = [header[i].strip() for i in COLUMNS[name]]
    return hours, values, valid, names


def inputs(hours, values, train):
    center, scale = values[:train].mean(axis=0), values[:train].std(axis=0)
    z = (values-center) / scale
    t = hours.astype(np.int64)
    calendar = np.column_stack([func(2*np.pi*t/period) for period in (24, 168, 8765.82)
                                for func in (np.cos, np.sin)])
    lag = np.maximum(np.arange(len(z))[:, None]-LAGS, 0)
    features = np.column_stack((np.ones(len(z)), calendar, z[lag].reshape(len(z), -1)))
    raw = np.column_stack((calendar, z))
    return raw, features, z[:, 0], float(scale[0])


def rotate_triplets(u):
    """Energy-preserving split of a reciprocal three-wave interaction."""
    a, b, c = u[:, ::3], u[:, 1::3], u[:, 2::3]
    for first, pump, factor in ((a, b, .14), (b, a, .28), (a, b, .14)):
        theta = factor*pump
        cosine, sine = np.cos(theta), np.sin(theta)
        first[:], c[:] = cosine*first - sine*c, sine*first + cosine*c


def local_wave(raw, seed, mode, *, taps=FIELD_TAPS):
    """Nearest-neighbour transport, phase rotations and reciprocal product mixing."""
    rng = np.random.default_rng(seed)
    channels = raw.shape[1]
    coupling = rng.normal(size=(CELLS, channels, WIDTH)) / np.sqrt(channels)
    wave = np.zeros((CELLS, WIDTH))
    memory = np.full_like(wave, .3)
    angle = rng.uniform(.035, .8, (CELLS, WIDTH//2))
    cosine, sine = np.cos(angle), np.sin(angle)
    d = np.maximum(np.arange(len(raw))[:, None]-taps, 0)
    drive = np.einsum('tci,ciw->tcw', np.clip(raw[d], -5, 5), coupling)
    trace = np.empty((len(raw), CELLS*WIDTH))
    for i, force in enumerate(drive):
        # The end cells reflect; edges only couple adjacent cells.
        left = np.vstack((wave[:1], wave[:-1]))
        right = np.vstack((wave[1:], wave[-1:]))
        u = .56*wave + .12*(left+right)
        odd, even = u[:, 1::2].copy(), u[:, ::2].copy()
        u[:, ::2], u[:, 1::2] = cosine*even-sine*odd, sine*even+cosine*odd
        u += .34 * (force if mode == 'linear_field' else np.tanh(force))
        if mode != 'linear_field':
            rotate_triplets(u)
        if mode == 'plastic_field':
            # Local slow power traces change each lane's transmission.
            memory += .0025*(u*u-memory)
            loss = .82 + .16 / (1 + memory/.32)
            u *= loss
        else:
            u *= .92
        wave = u
        trace[i] = wave.ravel()
    return trace, wave, memory


def online(x, target, horizon, rate, train_end, online_start=None, valid=None):
    """Causal local update of the terminal coupler, using delayed observations."""
    end = len(target)-horizon
    w = np.zeros(x.shape[1])
    if rate == 0:
        return np.zeros(end), w
    pred = np.empty(end)
    norm = .25 + np.sum(x[:end]**2, axis=1)
    observed = np.ones(len(target), dtype=bool) if valid is None else valid
    for clock in range(len(target)):
        origin = clock-horizon
        if (origin >= 168 and observed[clock] and observed[origin]
                and (clock < train_end or (online_start is not None and clock >= online_start))):
            error = target[clock] - x[origin] @ w
            w += (rate*error/norm[origin]) * x[origin]
        if clock < end:
            pred[clock] = x[clock] @ w
    return pred, w


def ridge(x, y, h, train, validation_mask, valid):
    keep = valid[168:train-h] & valid[168+h:train]
    a, b = x[168:train-h][keep], y[168+h:train][keep]
    covariance, cross = a.T@a, a.T@b
    projections = []
    for strength in RIDGE:
        w = np.linalg.solve(covariance + strength*np.eye(len(cross)), cross)
        forecast = x[:-h] @ w
        projections.append((np.mean((forecast-y[h:])[validation_mask]**2), strength, forecast))
    _, strength, forecast = min(projections, key=lambda pair: pair[0])
    return forecast, strength


def scores(prediction, truth, mask, scale):
    error = prediction[mask]-truth[mask]
    return dict(rmse=float(np.sqrt(np.mean(error**2))*scale), mae=float(np.mean(abs(error))*scale),
                nmse=float(np.mean(error**2)/np.var(truth[mask])))


def block_ci(pred, reference, truth, mask, window=168):
    """Paired week-block bootstrap of relative mean squared error improvement."""
    idx = np.flatnonzero(mask)
    boundaries = np.flatnonzero(np.diff(idx//window))+1
    selected = np.split(idx, boundaries)
    diff = np.array([np.sum((truth[i]-pred[i])**2) for i in selected])
    base = np.array([np.sum((truth[i]-reference[i])**2) for i in selected])
    if len(base) < 2:
        return None
    rng = np.random.default_rng(635)
    blocks = rng.integers(len(base), size=(2000, len(base)))
    gains = 1-diff[blocks].sum(1)/base[blocks].sum(1)
    return np.quantile(gains, [.025, .975]).tolist()


def evaluate(name, source, output):
    started = perf_counter()
    hours, data, valid, columns = hourly(source, name)
    size = len(data)
    train, test = int(.6*size), int(.8*size)
    raw, lag, y, scale = inputs(hours, data, train)
    rows = {}
    weights = {}
    contexts = {}
    for h in HORIZONS:
        idx = np.arange(size-h)
        valid_pair = valid[:-h] & valid[h:]
        val = (idx >= train) & (idx+h < test) & valid_pair
        hold = (idx >= test) & valid_pair
        truth = y[h:]
        forecasts = {'persistence': y[:-h]}
        for shift in (24, 168):
            forecasts[f'seasonal_{shift}h'] = y[np.maximum(idx+h-shift, 0)]
        forecasts['lag_ridge'], ridge_strength = ridge(lag, y, h, train, val, valid)
        lag_runs = []
        for rate in RATES:
            lag_forecast, _ = online(lag, y, h, rate, train, valid=valid)
            lag_runs.append((np.mean((lag_forecast[val]-truth[val])**2), rate, lag_forecast))
        _, rate, forecasts['lag_online_frozen'] = min(lag_runs, key=lambda row: row[0])
        forecasts['lag_online_prequential'] = online(lag, y, h, rate, train, test, valid=valid)[0]
        rows[str(h)] = dict(validation_rows=int(val.sum()), test_rows=int(hold.sum()),
                            baselines={mode: scores(pred, truth, hold, scale) for mode, pred in forecasts.items()},
                            lag_ridge_strength=ridge_strength, models={})
        contexts[h] = val, hold, truth, forecasts['lag_ridge']
    for seed in FIELD_SEEDS:
        for mode in MODES:
            start = perf_counter()
            waves, last, memory = local_wave(raw, seed, mode)
            # Input and delayed signals are also physical lanes of the terminal
            # cell. The controlled variants use exactly the same number of lanes.
            x = np.column_stack((lag, waves))
            weights[f'{seed}_{mode}_body'] = last
            weights[f'{seed}_{mode}_power'] = memory
            for h in HORIZONS:
                val, hold, truth, ref = contexts[h]
                candidates = []
                for rate in RATES:
                    prediction, w = online(x, y, h, rate, train, valid=valid)
                    candidates.append((np.mean((prediction[val]-truth[val])**2), rate, prediction, w))
                _, rate, pred, w = min(candidates, key=lambda row: row[0])
                resumed, updated = online(x, y, h, rate, train, test, valid=valid)
                frozen_weights = f'{seed}_{mode}_{h}'
                weights[frozen_weights] = w
                weights[frozen_weights+'_prequential'] = updated
                rows[str(h)]['models'][f'{mode}_{seed}'] = dict(
                    rate=rate, frozen=scores(pred, truth, hold, scale),
                    prequential=scores(resumed, truth, hold, scale),
                    frozen_gain_ci=block_ci(pred, ref, truth, hold),
                    prequential_gain_ci=block_ci(resumed, ref, truth, hold))
                if mode == 'plastic_field':
                    diagnostic, regularization = ridge(x, y, h, train, val, valid)
                    rows[str(h)]['models'][f'field_global_fit_{seed}'] = dict(
                        frozen=scores(diagnostic, truth, hold, scale), ridge_strength=regularization,
                        frozen_gain_ci=block_ci(diagnostic, ref, truth, hold))
            print(name, seed, mode, round(perf_counter()-start, 1), flush=True)
    for row in rows.values():
        row['averages'] = {}
        for mode in (*MODES, 'field_global_fit'):
            models = [row['models'][f'{mode}_{seed}'] for seed in FIELD_SEEDS]
            row['averages'][mode] = {key: {m: float(np.mean([r[key][m] for r in models]))
                                         for m in ('rmse', 'mae', 'nmse')}
                                    for key in ('frozen', 'prequential') if key in models[0]}
    path = output / (name+'-weights.npz')
    with path.with_suffix('.tmp').open('wb') as handle:
        np.savez_compressed(handle, **weights)
    path.with_suffix('.tmp').replace(path)
    save(output/(name+'.json'), dict(dataset=name, columns=columns, first=str(hours[0]), last=str(hours[-1]),
                                   validation_start=str(hours[train]), test_start=str(hours[test]),
                                   missing_hours=int((~valid).sum()), hours=size,
                                   input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                   field_cells=CELLS, cell_width=WIDTH, results=rows,
                                   elapsed_seconds=perf_counter()-started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/field_external/confirmed'))
    parser.add_argument('--data', type=Path, default=Path('results/field_external/data'))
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
