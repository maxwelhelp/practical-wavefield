"""Specimen- and speed-held benchmark on the Paderborn bearing subset."""
import argparse
from itertools import product
from io import BytesIO
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import loadmat
from scipy.signal import hilbert, sosfiltfilt, butter
from sklearn.metrics import roc_auc_score

from .active_wave import save
from .wave_jepa import nlms, nmse, predict, ridge

HEALTHY = ('K001', 'K002', 'K003')
DEFECT = ('KA04', 'KB23', 'KI04')
FOLLOW_HEALTHY = ('K004', 'K005', 'K006')
FOLLOW_DEFECT = ('KA05', 'KB24', 'KI05')
HOLD_SPEED = 'N09'
RATE = 64000
TURNS = 6
BLOCKS = 8
ORDER = np.arange(1., 25.5, .5)
SOS = butter(4, (1600, 10000), btype='bandpass', fs=RATE, output='sos')


def transform(vibration, speed):
    size = round(TURNS * RATE * 60 / speed)
    wave = vibration[:size * BLOCKS].reshape(BLOCKS, size)
    envelope = abs(hilbert(sosfiltfilt(SOS, wave), axis=-1))
    centered = envelope - envelope.mean(axis=-1, keepdims=True)
    window = np.hanning(size)
    spectrum = abs(np.fft.rfft(centered * window, n=2 * size)) / window.sum()
    order = np.fft.rfftfreq(2 * size) * 60 * RATE / speed
    modes = np.array([np.interp(ORDER, order, row) for row in spectrum])
    return np.log1p(14 * modes), np.log1p(10 * np.sqrt(np.mean(wave ** 2, axis=1)))


def acquire(archives, destination, healthy, defect):
    destination.parent.mkdir(parents=True, exist_ok=True)
    spectra, energy, labels, codes, settings, files = [], [], [], [], [], []
    for code in healthy + defect:
        path = archives / f'{code}.rar'
        names = subprocess.check_output(['unrar', 'lb', path], text=True).splitlines()
        for name in sorted(n for n in names if n.endswith('.mat')):
            raw = subprocess.check_output(['unrar', 'p', '-inul', path, name])
            values = loadmat(BytesIO(raw), simplify_cells=True)
            body = next(v for k, v in values.items() if not k.startswith('_'))
            channels = {ch['Name']: ch['Data'] for ch in body['Y']}
            spec, amp = transform(channels['vibration_1'], np.median(channels['speed']))
            spectra.append(spec)
            energy.append(amp)
            labels.append(int(code in defect))
            codes.append(code)
            settings.append(Path(name).stem[:11])
            files.append(name)
        print(code, len(spectra), flush=True)
    np.savez_compressed(destination, spectra=spectra, energy=energy, labels=labels,
                        bearings=codes, settings=settings, files=files)


def forecast_design(x):
    recent = x[:, 1:-1]
    previous = x[:, :-2]
    neighbors = np.pad(recent, ((0, 0), (0, 0), (1, 1)), mode='edge')
    return np.stack((np.ones_like(recent), recent, previous,
                     neighbors[..., :-2], neighbors[..., 2:]), axis=-1)


def classification_fit(x, train, y):
    center = x[train].mean(axis=0)
    scale = np.maximum(x[train].std(axis=0), .005)
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    return design @ ridge(design[train], y[train], 8.)


def evaluate(cache, output, external=None):
    keys = ('spectra', 'energy', 'labels', 'bearings', 'settings')
    with np.load(cache) as data:
        spec, energy, y, bearings, settings = (data[k] for k in keys)
    if external is not None:
        with np.load(external) as data:
            spec, energy, y, bearings, settings = [
                np.concatenate((first, data[k])) for first, k in
                zip((spec, energy, y, bearings, settings), keys)
            ]
    x = forecast_design(spec)
    actual = spec[:, 2:]
    test_speed = np.char.startswith(settings, HOLD_SPEED)
    rows = []
    envelope = np.column_stack((spec.mean(axis=1), spec.std(axis=1), energy.mean(axis=1)))
    new_bearings = set(FOLLOW_HEALTHY + FOLLOW_DEFECT)
    groups = (product(HEALTHY, DEFECT) if external is None
              else [FOLLOW_HEALTHY + FOLLOW_DEFECT])
    for group in groups:
        chosen = np.isin(bearings, group)
        train = (~chosen if external is None else ~np.isin(bearings, list(new_bearings))) & ~test_speed
        hold = chosen & test_speed
        if not np.all(np.bincount(y[hold], minlength=2) >= 10):
            raise ValueError('Insufficient closed measurements')
        train_healthy = train & (y == 0)
        waves = x[train_healthy].reshape(-1, len(ORDER), x.shape[-1])
        targets = actual[train_healthy].reshape(-1, len(ORDER))
        w = nlms(waves, targets, rate=.14, epochs=5)
        local = predict(w, x.reshape(-1, len(ORDER), x.shape[-1])).real.reshape(actual.shape)
        normal = ridge(waves.reshape(len(waves), -1), targets, 2.)
        digital = (x.reshape(-1, len(ORDER) * x.shape[-1]) @ normal).reshape(actual.shape)
        outcomes = {}
        for method, v in [('envelope_ridge', None), ('local_residual', local),
                          ('digital_residual', digital), ('persistence_residual', spec[:, 1:-1])]:
            features = envelope if v is None else np.column_stack(
                (envelope, np.mean(abs(actual - v), axis=1)))
            scores = classification_fit(features, train, y)
            outcomes[method] = dict(auc=float(roc_auc_score(y[hold], scores[hold])),
                                    correct_at_half=float(np.mean((scores[hold] >= .5) == y[hold])))
            if v is not None:
                clean_hold = hold & (y == 0)
                outcomes[method]['forecast_nmse'] = nmse(actual[clean_hold], v[clean_hold])
        if external is not None:
            residual_candidates = dict(local_residual_only=local, digital_residual_only=digital,
                                       persistence_residual_only=spec[:, 1:-1])
            for method, guess in residual_candidates.items():
                absolute = np.mean(abs(actual - guess), axis=1)
                score = np.mean(absolute / np.maximum(np.median(absolute[train_healthy], axis=0), .005),
                                axis=1)
                limit = np.quantile(score[train_healthy], .95)
                outcomes[method] = dict(auc=float(roc_auc_score(y[hold], score[hold])),
                                        sensitivity=float(np.mean(score[hold & (y == 1)] > limit)),
                                        false_alarm=float(np.mean(score[hold & (y == 0)] > limit)))
        rows.append(dict(held_bearings=list(group), train=int(train.sum()),
                         test=int(hold.sum()), outcomes=outcomes))
    means = {method: {key: float(np.mean([r['outcomes'][method][key] for r in rows])) for key in stat}
             for method, stat in rows[0]['outcomes'].items()}
    summary = dict(closed_speed=HOLD_SPEED, bearings=sorted(set(bearings)), recordings=len(spec),
                   paired_folds=rows, means=means)
    output.mkdir(exist_ok=True, parents=True)
    save(output / 'summary.json', summary)
    print(means, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/wave_jepa/data/bearings'))
    parser.add_argument('--output', type=Path, default=Path('results/wave_jepa/bearings'))
    parser.add_argument('--followup', action='store_true')
    args = parser.parse_args()
    cache = args.root / 'features.npz'
    if not cache.exists():
        acquire(args.root, cache, HEALTHY, DEFECT)
    external = None
    if args.followup:
        external = args.root / 'followup_features.npz'
        if not external.exists():
            acquire(args.root, external, FOLLOW_HEALTHY, FOLLOW_DEFECT)
    evaluate(cache, args.output, external)


if __name__ == '__main__':
    main()
