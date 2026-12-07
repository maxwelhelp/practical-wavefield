"""Forecast and learn inside a reciprocal output junction with a wave error port."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_external import (COLUMNS, HORIZONS, block_ci, hourly, inputs, ridge, rotate_triplets, scores)
from .wave_interference import coupler

OUTPUT_SCALE = 4.
RATES = (.9, .35)
ARMS = ('field', 'no_return', 'no_error', 'no_mixing')
DATASETS = (*COLUMNS, 'etth1')


def incident(raw, y, horizon):
    """Causal delay lines into a single reciprocal terminal junction."""
    t = np.arange(len(y))
    delays = (0, 1, 2, 3, 6, 12, 24, 48, 168, 24-horizon, 168-horizon)
    delays = tuple(dict.fromkeys(delays))
    lanes = [np.ones(len(y)), *[y[np.maximum(t-d, 0)] for d in delays]]
    # Calendar, current observables and short change rates originate at
    # distinct input ports. All are available at the forecasting clock.
    lanes.extend(raw[:, 1:6].T)
    for ch in range(7, raw.shape[1]):
        now = raw[:, ch]
        lanes.extend((now, now-now[np.maximum(t-3, 0)]))
    return np.column_stack(lanes)


@dataclass
class Junction:
    gain: np.ndarray
    memory: np.ndarray
    body: np.ndarray
    phase_error: float = 0.
    comparison_energy: float = 0.
    error_energy: float = 0.
    pairing_residual: float = 0.
    transfer_residual: float = 0.

    @classmethod
    def new(cls, width):
        return cls(np.zeros(width), np.eye(width)*2.0, np.zeros(width))

    def emit(self, feed):
        size = np.linalg.norm(self.gain)
        projected = float(feed@self.gain)
        if size > 0:
            sin = size/OUTPUT_SCALE
            cosine = np.sqrt(1-sin*sin)
            self.body = feed+((cosine-1)*projected/size**2)*self.gain
        else:
            self.body = feed.copy()
        port = projected/OUTPUT_SCALE
        self.transfer_residual = max(self.transfer_residual,
                                     abs(float(feed@feed - self.body@self.body - port*port)))
        return port

    def observe(self, feature, prediction, measurement, rate, learning, error_port):
        received = measurement/OUTPUT_SCALE
        residual, companion = coupler(received, prediction)
        self.comparison_energy += received*received+prediction*prediction
        self.error_energy += residual*residual
        self.pairing_residual = max(self.pairing_residual,
                                    abs(received*received+prediction*prediction-residual*residual-companion*companion))
        self.phase_error = residual if error_port else 0.
        if learning and error_port:
            # Re-excite the stored phase packet with the current reciprocal
            # coupler before its paired online update, compensating for delay.
            current = float(feature@self.gain)/OUTPUT_SCALE
            current_error, _ = coupler(received, current)
            direction = self.memory@feature
            weight = 1/(1+feature@direction)
            self.gain += rate*OUTPUT_SCALE*np.sqrt(2)*current_error*weight*direction
            self.memory -= weight*np.outer(direction, direction)
            size = np.linalg.norm(self.gain)
            if size > OUTPUT_SCALE*.95:
                self.gain *= (OUTPUT_SCALE*.95)/size


def wave_packet(lanes, mix, calibration):
    # A small independent packet of cross-band modes is generated in the
    # body, alongside the delayed carriers needed by the junction.
    if mix:
        source = np.stack((lanes[:, 1], lanes[:, -1], np.zeros(len(lanes))), axis=1)
        rotate_triplets(source)
        table = np.column_stack((lanes, source[:, -1]))
    else:
        table = np.column_stack((lanes, np.zeros(len(lanes))))
    scale = np.maximum(table[:calibration].std(axis=0), .25)
    scale[0] = 1.
    return table/scale


def run(lanes, target, horizon, rate, train, valid, end=None, arm='field', adapt=None):
    calibration = max(1, min(train//6, 500))
    table = wave_packet(lanes, arm != 'no_mixing', calibration)
    if end is None:
        end = len(target)
    node = Junction.new(table.shape[1])
    past = np.zeros((horizon, table.shape[1]))
    port = np.zeros(horizon)
    out = np.empty(end)
    feedback = 0. if arm == 'no_return' else .018
    feedback_axis = np.linspace(-1, 1, table.shape[1])
    feedback_axis /= np.linalg.norm(feedback_axis)
    start = max(168, calibration)
    for t in range(end):
        pos = t % horizon
        learn = t < train or (adapt is not None and t >= adapt)
        if t >= horizon and valid[t] and valid[t-horizon]:
            node.observe(past[pos], port[pos], target[t], rate, learn and t-horizon >= start, arm != 'no_error')
        else:
            node.phase_error = 0.
        feed = table[t] + feedback*node.phase_error*feedback_axis
        prediction = node.emit(feed)
        past[pos], port[pos] = feed, prediction
        out[t] = OUTPUT_SCALE*prediction
    return out, node


def baseline(lags, y, h, train, val, valid):
    idx = np.arange(len(y)-h)
    y1 = y[:-h]
    day = y[np.maximum(idx+h-24, 0)]
    week = y[np.maximum(idx+h-168, 0)]
    design = np.column_stack((np.ones(len(idx)), y1, day, week))
    fit = (idx>=168) & (idx+h<train) & valid[:-h] & valid[h:]
    w = np.linalg.lstsq(design[fit], y[h:][fit], rcond=None)[0]
    baseline = {'persistence': y1, 'daily': day, 'weekly': week, 'seasonal_blend': design@w,
                'lag_ridge': ridge(lags, y, h, train, val, valid)[0]}
    key = min(baseline, key=lambda key: np.mean((baseline[key][val]-y[h:][val])**2))
    return key, baseline


def matched_ridge(lanes, y, h, train, val, valid):
    """Offline comparator with identical carrier accesses and feature count."""
    calibration = max(1, min(train//6, 500))
    table = wave_packet(lanes, True, calibration)
    start = max(168, calibration)
    mask = valid[start:train-h] & valid[start+h:train]
    x = table[start:train-h][mask]
    labels = y[start+h:train][mask]
    gram, target = x.T@x, x.T@labels
    options = []
    for penalty in (.01, .1, 1., 10.):
        weights = np.linalg.solve(gram+penalty*np.eye(len(target)), target)
        prediction = table[:-h]@weights
        options.append((np.mean((prediction[val]-y[h:][val])**2), prediction))
    return min(options, key=lambda row: row[0])[1]


def load_series(file, name):
    if name != 'etth1':
        return hourly(file, name)
    with file.open(newline='') as fp:
        reader = csv.DictReader(fp)
        columns = ['OT', *(key for key in reader.fieldnames if key not in ('date', 'OT'))]
        rows = list(reader)
    hours = np.array([np.datetime64(row['date'], 'h') for row in rows])
    if not np.all(np.diff(hours) == np.timedelta64(1, 'h')):
        raise ValueError('Expected contiguous hourly observations')
    data = np.array([[float(row[column]) for column in columns] for row in rows])
    return hours, data, np.ones(len(rows), bool), columns


def evaluate(name, file, root):
    hours, data, valid, columns = load_series(file, name)
    train, test = int(.60*len(data)), int(.80*len(data))
    raw, lags, y, unit = inputs(hours, data, train)
    results, states = {}, {}
    for h in HORIZONS:
        idx = np.arange(len(data)-h)
        pairs = valid[:-h] & valid[h:]
        val = (idx>=train) & (idx+h<test) & pairs
        hold = (idx>=test) & pairs
        chosen, references = baseline(lags, y, h, train, val, valid)
        reference = references[chosen]
        table = incident(raw, y, h)
        references['matched_terminal_ridge'] = matched_ridge(table, y, h, train, val, valid)
        arms = {}
        for arm in ARMS:
            choices = []
            for rate in (RATES if arm in ('field', 'no_return', 'no_mixing') else RATES[:1]):
                prediction, node = run(table, y, h, rate, train, valid, arm=arm)
                forecast = prediction[:-h]
                choices.append((scores(forecast, y[h:], val, unit)['rmse'], rate, forecast, node))
            _, rate, forecast, frozen = min(choices, key=lambda item: item[0])
            if arm != 'no_error':
                prediction, online_node = run(table, y, h, rate, train, valid, arm=arm, adapt=test)
                online_forecast = prediction[:-h]
            else:
                online_node, online_forecast = frozen, forecast
            arms[arm] = dict(rate=rate, frozen=scores(forecast, y[h:], hold, unit),
                             online=scores(online_forecast, y[h:], hold, unit),
                             frozen_ci=block_ci(forecast, reference, y[h:], hold),
                             online_ci=block_ci(online_forecast, reference, y[h:], hold),
                             parameters=len(frozen.gain), comparison_residual=frozen.pairing_residual,
                             transfer_residual=frozen.transfer_residual,
                             residual_fraction=frozen.error_energy/max(frozen.comparison_energy, 1e-20))
            for key, node in (('frozen', frozen), ('online', online_node)):
                states[f'h{h}_{arm}_{key}_gain'] = node.gain
                states[f'h{h}_{arm}_{key}_local_memory'] = node.memory
        results[str(h)] = dict(reference=chosen, references={k:scores(x,y[h:],hold,unit) for k,x in references.items()},
                               test_rows=int(hold.sum()), arms=arms)
        save(root/f'{name}.json', dict(columns=columns, train_start=str(hours[0]), test_start=str(hours[test]),
                                     source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(), results=results))
        filename = root/f'{name}-last.npz'
        with filename.with_suffix('.tmp').open('wb') as fp:
            np.savez_compressed(fp, **states)
        filename.with_suffix('.tmp').replace(filename)
        print(name, h, {label: round(row['online']['rmse'], 4) for label, row in arms.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/wave_data_loop'))
    parser.add_argument('--dataset', choices=('all', *DATASETS), default='all')
    parser.add_argument('--matched-only', action='store_true',
                        help='Audit the matched batch baseline for completed rows without rerunning the field')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = Path('results/field_external/data')
    names = list(COLUMNS) if args.dataset == 'all' else [args.dataset]
    suffix = lambda name: '.csv' if name == 'etth1' else '.zip'
    if args.matched_only:
        for name in names:
            audit_matched(name, data/(name+suffix(name)), args.output)
        return
    with ProcessPoolExecutor(max_workers=len(names)) as pool:
        for future in [pool.submit(evaluate, name, data/(name+suffix(name)), args.output) for name in names]:
            future.result()


def audit_matched(name, path, output):
    hours, data, valid, _ = load_series(path, name)
    train, test = int(.60*len(data)), int(.80*len(data))
    raw, _, y, unit = inputs(hours, data, train)
    baseline = {}
    for h in HORIZONS:
        idx = np.arange(len(data)-h)
        pairs = valid[:-h] & valid[h:]
        val = (idx>=train) & (idx+h<test) & pairs
        hold = (idx>=test) & pairs
        prediction = matched_ridge(incident(raw,y,h), y, h, train, val, valid)
        baseline[str(h)] = scores(prediction, y[h:], hold, unit)
    save(output/f'{name}-matched.json', baseline)


if __name__ == '__main__':
    main()
