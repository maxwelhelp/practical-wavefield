"""Frozen, group-split forecast and replay on real ultrasonic probe recordings."""
import argparse
from pathlib import Path

import h5py
import numpy as np
from sklearn.metrics import roc_auc_score

from .active_wave import save
from .wave_jepa import nlms, nmse, predict, ridge

REFERENCE = np.array([0, 5, 10])
WIDTH = 160
START = 640
STOP = 6720


def compact(trace, period):
    time = np.arange(START, STOP)
    carrier = np.exp(-2j * np.pi * time / period)
    taps = (trace[..., START:STOP] * carrier).reshape(*trace.shape[:-1], -1, WIDTH)
    return 2 * (taps @ np.hanning(WIDTH)) / np.hanning(WIDTH).sum()


def load(root, damages, frequency_khz):
    rows = []
    for label in ('healthy', *damages):
        folder = root / label
        for path in sorted(folder.glob('*.h5')):
            with h5py.File(path) as source:
                fs = float(source['command/pitchcatch/sampling_frequency'][0])
                frequency = float(source['command/pitchcatch/signal_frequency'][0])
                if not np.isclose(frequency, 1000 * frequency_khz):
                    raise ValueError(f'Unexpected frequency in {path}')
                period = fs / frequency
                temperature = source['Temperature/values'][:].mean()
                # Normalize the drive using the measured launch on that route.
                t = np.arange(500)
                carrier = np.exp(-2j * np.pi * t / period)
                drive = source['pitchcatch/pitch'][:, :500] @ carrier / len(t)
                if np.any(abs(drive) < 1):
                    raise ValueError(f'Missing launch signal in {path}')
                trace = source['pitchcatch/catch'][:, :STOP]
                pair = source['command/pitchcatch/channels'][:]
            rows.append((label, path.stem, temperature, trace, drive))
    condition, stamps, temperature, trace, drive = map(np.asarray, zip(*rows))
    return condition, stamps, temperature, trace, drive, pair, period


def linear_interpolation(training_temp, training, temp):
    # First-order interpolation between nearest temperatures, with clipped
    # extrapolation to avoid learning from the closed test set.
    order = np.argsort(training_temp)
    sorted_temp = training_temp[order]
    upper = np.searchsorted(sorted_temp, temp).clip(1, len(order) - 1)
    lower = upper - 1
    lo, hi = sorted_temp[lower], sorted_temp[upper]
    blend = np.clip((temp - lo) / np.maximum(hi - lo, 1e-6), 0., 1.)
    blend = blend.reshape(-1, *([1] * (training.ndim - 1)))
    return (1 - blend) * training[order[lower]] + blend * training[order[upper]]


def standard_score(calibration, actual, predicted):
    residual = np.mean(abs(actual - predicted) ** 2, axis=-1)
    floor = np.quantile(calibration, .25) * .20 + 1e-15
    return residual / np.maximum(np.median(calibration, axis=0), floor)


def replay(scores, routes, count, policy, statistic='peak'):
    result = []
    for row in scores:
        taken = [0]
        while len(taken) < count:
            if policy == 'fixed':
                nxt = len(taken)
            else:
                strongest = taken[int(np.argmax(row[taken]))]
                shared = (routes[strongest, :, None] == routes[:, None, :]).any(axis=(1, 2))
                available = np.ones(len(row), bool)
                available[taken] = False
                options = np.flatnonzero(available & shared)
                nxt = int(options[0] if len(options) else np.flatnonzero(available)[0])
            taken.append(nxt)
        observed = row[taken]
        peak = observed.max()
        if statistic == 'contrast':
            peak = np.log1p(peak) - np.log1p(np.median(observed))
        result.append(peak)
    return np.array(result)


def metrics(cal, test, test_label, damages):
    cutoff = float(np.quantile(cal, .95, method='higher'))
    measured = test > cutoff
    return dict(cutoff=cutoff, false_alarm=float(measured[test_label == 'healthy'].mean()),
                sensitivity={d: float(measured[test_label == d].mean()) for d in damages},
                auc=float(roc_auc_score(test_label != 'healthy', test)))


def evaluate(args):
    condition, stamps, temp, raw, drive, pairs, period = load(args.data, args.damages, args.frequency)
    day = np.array([s[:8] for s in stamps])
    healthy = condition == 'healthy'
    fit = healthy & (day <= '20181217')
    validation = healthy & np.isin(day, ['20181218', '20181219'])
    test = ~(fit | validation)
    if min(fit.sum(), validation.sum(), (test & healthy).sum()) < 6 or len(set(condition[test])) != 3:
        raise ValueError('Insufficient independent dates or conditions')
    routes = np.setdiff1d(np.arange(raw.shape[1]), REFERENCE)
    # All methods can observe the launch and the same three reference routes.
    z = compact(raw, period) / drive[..., None]
    raw_real = raw / abs(drive[..., None])
    t_scaled = (temp - temp[fit].mean()) / max(temp[fit].std(), 1.)
    base = z[fit].mean(axis=0)
    ref = np.einsum('nrm,rm->nr', z[:, REFERENCE], base[REFERENCE].conj())
    ref /= (abs(base[REFERENCE]) ** 2).sum(axis=-1)
    triggers = np.column_stack((np.ones(len(temp)), t_scaled, t_scaled ** 2, ref.real, ref.imag))
    # Interaction admitted at the expense of a wider local trace.
    grown = np.column_stack((triggers, ref.real * t_scaled[:, None], ref.imag * t_scaled[:, None]))
    truth = z[:, routes]
    target = truth.reshape(len(temp), -1)
    scale = np.maximum(abs(target[fit]).mean(axis=0), np.quantile(abs(target[fit]), .12))
    scale = np.maximum(scale, 1e-10)

    def local(x):
        x = np.broadcast_to(x[:, None, :], (len(temp), target.shape[1], x.shape[-1]))
        w = nlms(x[fit], target[fit] / scale, rate=.39, epochs=25)
        return (predict(w, x) * scale).reshape(truth.shape), w

    compact_local, short_weights = local(triggers)
    grown_local, grown_weights = local(grown)
    # Validate growth by day. Validation is healthy-only and never sees defect labels.
    def relative(predicted, mask):
        return nmse(truth[mask], predicted[mask])
    fit_gain = relative(compact_local, fit) - relative(grown_local, fit)
    val_gain = relative(compact_local, validation) - relative(grown_local, validation)
    added = fit_gain > .003 and val_gain > .003
    digital = (grown @ ridge(grown[fit], target[fit], .12)).reshape(truth.shape)
    # Project the raw ridge's prediction through the same physical measurement.
    # Linear projection commutes with this linear readout, saving a large tensor.
    target_raw = compact(raw_real[:, routes], period)
    raw_coeff = ridge(grown[fit], target_raw[fit].reshape(fit.sum(), -1), .12)
    raw_prediction = (grown @ raw_coeff).reshape(truth.shape)
    raw_prediction *= (abs(drive[:, routes]) / drive[:, routes])[..., None]
    interpolation = linear_interpolation(temp[fit], truth[fit], temp)
    # Frozen per-route target subspace learned exclusively from healthy training waveforms.
    train_truth = truth[fit]
    latent_mean = train_truth.mean(axis=0)
    _, _, unitary = np.linalg.svd((train_truth - latent_mean).transpose(1, 0, 2),
                                  full_matrices=False)
    vector = unitary[:, :6, :].conj().transpose(0, 2, 1)
    latent = np.einsum('nrt,rtk->nrk', truth - latent_mean, vector)
    latent_shape = latent.shape
    latent_flat = latent.reshape(len(temp), -1)
    trace = np.broadcast_to(grown[:, None, :], (len(temp), latent_flat.shape[1], grown.shape[-1]))
    latent_weights = nlms(trace[fit], latent_flat[fit], rate=.39, epochs=25)
    latent_prediction = predict(latent_weights, trace).reshape(latent_shape)
    reconstructed = np.einsum('nrk,rtk->nrt', latent_prediction, vector.conj()) + latent_mean
    forecast = dict(fixed_template=np.broadcast_to(base[routes], truth.shape),
                    temperature_interp=interpolation, raw_ridge=raw_prediction,
                    local_compact=compact_local, local_grown=grown_local,
                    local_admitted=grown_local if added else compact_local, compact_digital=digital,
                    learned_local_target=reconstructed)
    methods = {}
    for key, pred in forecast.items():
        base_error = np.mean(abs(truth[validation] - pred[validation]) ** 2, axis=-1)
        scaled = standard_score(base_error, truth, pred)
        replay_stats = {}
        # Each additional scored route is charged as a probe, on top of three references.
        for n in (1, 3, 6, 12, len(routes)):
            replay_stats[str(n + len(REFERENCE))] = {}
            for policy in ('fixed', 'adaptive'):
                response = replay(scaled, pairs[routes], n, policy)
                replay_stats[str(n + len(REFERENCE))][policy] = metrics(
                    response[validation], response[test], condition[test], args.damages)
        # Secondary, fixed diagnostic contrast across the same observed routes.
        contrast_stats = {}
        for n in (3, 6, 12, len(routes)):
            contrast_stats[str(n + len(REFERENCE))] = {}
            for policy in ('fixed', 'adaptive'):
                response = replay(scaled, pairs[routes], n, policy, 'contrast')
                contrast_stats[str(n + len(REFERENCE))][policy] = metrics(
                    response[validation], response[test], condition[test], args.damages)
        methods[key] = dict(nmse_healthy=relative(pred, healthy & test), replay=replay_stats,
                            localized_contrast=contrast_stats)
    summary = dict(frequency_hz=1000 * args.frequency, references=REFERENCE.tolist(), candidate_routes=len(routes),
                   timestamps={name: stamps[mask].tolist() for name, mask in
                               [('fit', fit), ('calibration', validation), ('closed', test)]},
                   test_days={label: {d: int(np.count_nonzero((day == d) & (condition == label) & test))
                                      for d in sorted(set(day[(condition == label) & test]))}
                              for label in ('healthy', *args.damages)},
                   temperature={label: [float(np.min(temp[(condition == label) & test])),
                                        float(np.max(temp[(condition == label) & test]))]
                                for label in ('healthy', *args.damages)},
                   growth=dict(admitted=bool(added), fit_gain=fit_gain, independent_gain=val_gain),
                   methods=methods)
    args.output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output / 'weights.npz', short=short_weights, grown=grown_weights, target=latent_weights, basis=vector, target_mean=latent_mean)
    save(args.output / 'summary.json', summary)
    print('sessions', [(label, int(((condition == label) & test).sum())) for label in set(condition)],
          'growth', summary['growth'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('results/wave_jepa/data/ogw'))
    parser.add_argument('--output', type=Path, default=Path('results/wave_jepa/ogw'))
    parser.add_argument('--frequency', type=int, default=100)
    parser.add_argument('--damages', nargs=2, default=('D04', 'D12'))
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
