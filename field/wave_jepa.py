"""Action-conditioned complex wave prediction with prospective shift tests."""
import argparse
import json
from pathlib import Path

import numpy as np

from .active_wave import save

HISTORY = 3
MODES = 5
TICKS = 64
FREQUENCIES = 2 * np.pi * np.arange(3, 3 + MODES) / TICKS
SEEDS = range(65701, 65721)
GATE_GAIN = .025
OLD_TOLERANCE = .01
ACTIONS = np.exp(2j * np.pi * np.arange(4) / 4)


def nmse(y, yhat):
    return float(np.sum(abs(y - yhat) ** 2) / max(float(np.sum(abs(y) ** 2)), 1e-15))


def rank(z):
    singular = np.linalg.svd(z - z.mean(axis=0), compute_uv=False) ** 2
    p = singular / max(singular.sum(), 1e-15)
    return float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-15))))) if p.sum() else 0.


def nlms(x, y, rate=.27, epochs=6):
    """Each target mode owns its coefficients and receives its own residual."""
    weights = np.zeros(x.shape[1:], complex)
    denominator = .08 + (abs(x) ** 2).sum(axis=-1)
    for epoch in range(epochs):
        for i in range(epoch % 2, len(x)):
            source = x[i]
            error = y[i] - np.einsum('mp,mp->m', source, weights)
            weights += (rate * error / denominator[i])[:, None] * source.conj()
    return weights


def predict(weight, x):
    return np.einsum('nmp,mp->nm', x, weight)


def ridge(x, y, penalty=.25):
    return np.linalg.solve(x.conj().T @ x + penalty * np.eye(x.shape[-1]), x.conj().T @ y)


def basis(offset):
    return np.exp(1j * (np.arange(TICKS)[None, :, None] - offset[..., None, None]) * FREQUENCIES)


def decode(wave, offset, reference):
    """Causal quadrature on a supplied trigger, relative to a measured pilot."""
    coeff = np.einsum('...t,...tm->...m', wave, basis(offset).conj()) / TICKS
    return coeff / reference[..., None]


def packets(rng, n, law, case):
    width = 4 if case == 'familiar' else 12
    delay = rng.integers(1, width, (n, HISTORY + 1))
    phase = rng.uniform(-.18, .18, n) if case == 'familiar' else rng.uniform(-np.pi, np.pi, n)
    gain = rng.uniform(.82, 1.18, n) if case == 'familiar' else rng.uniform(.45, 1.75, n)
    reference = np.broadcast_to((gain * np.exp(1j * phase))[:, None], delay.shape)
    raw = rng.normal(size=(n, HISTORY, MODES)) + 1j * rng.normal(size=(n, HISTORY, MODES))
    history = .65 * raw / np.sqrt(1 + abs(raw) ** 2)
    action = ACTIONS[rng.integers(len(ACTIONS), size=n)]
    terms = features(history, action, True, True)
    target = np.einsum('nmp,mp->nm', terms, law)
    if case == 'noise':
        target = target[rng.permutation(n)]
    states = np.concatenate([history, target[:, None]], axis=1)
    wave = np.einsum('nstm,nsm->nst', basis(delay), states) * reference[..., None]
    noise = .19 if case == 'familiar' else .34 if case == 'variation' else .47
    wave += noise * (rng.normal(size=wave.shape) + 1j * rng.normal(size=wave.shape))
    measured = decode(wave, delay, reference)
    return dict(wave=wave, offset=delay, pilot=reference, context=measured[:, :-1],
                measured=measured[:, -1], target=target, history=history, action=action)


def features(history, action, nonlinear, conditioned):
    """Three causal taps plus neighbor input, with optional local products."""
    previous, middle, recent = history.transpose(1, 0, 2)
    neighbor = np.roll(middle, 1, axis=1)
    factor = action[:, None] if conditioned else np.ones((len(action), 1))
    signals = [recent, previous, factor * neighbor]
    if nonlinear:
        signals.extend((factor * recent * neighbor, factor.conj() * previous * middle.conj()))
    return np.stack(signals, axis=-1)


def design(batch, nonlinear, conditioned=True):
    return features(batch['context'], batch['action'], nonlinear, conditioned)


def dense(batch):
    return design(batch, True).reshape(len(batch['action']), -1)


def raw_aligned(batch):
    wave = batch['wave']
    indices = (np.arange(TICKS) + batch['offset'][..., None]) % TICKS
    return np.take_along_axis(wave, indices, axis=-1) / batch['pilot'][..., None]


def raw_design(batch, aligned=False):
    wave = (raw_aligned(batch) if aligned else batch['wave'])[:, :-1]
    action = batch['action'][:, None, None]
    return np.concatenate((wave, wave * action, wave * action.conj()), axis=1).reshape(len(action), -1)


def evaluate(seed):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(-.35, .35, (MODES, 5))
    law = np.exp(1j * phase) * np.array([.60, .22, .24, .55, .44])
    fit = packets(rng, 1450, law, 'familiar')
    familiar = packets(rng, 330, law, 'familiar')
    variant = packets(rng, 400, law, 'variation')
    confirm = packets(rng, 400, law, 'variation')
    compact = nlms(design(fit, False), fit['measured'])
    grown = nlms(design(fit, True), fit['measured'])
    no_action = nlms(design(fit, True, False), fit['measured'])
    ordinary = ridge(dense(fit), fit['measured'])
    raw = ridge(raw_design(fit), fit['wave'][:, -1])
    aligned = ridge(raw_design(fit, True), raw_aligned(fit)[:, -1])
    def losses(batch):
        return [nmse(batch['measured'], predict(w, design(batch, p)))
                for w, p in ((compact, False), (grown, True))]
    old = losses(familiar)
    shift = losses(variant)
    independent = losses(confirm)
    admitted = (shift[0] - shift[1] > GATE_GAIN and independent[0] - independent[1] > GATE_GAIN
                and old[1] <= old[0] + OLD_TOLERANCE)
    record = {}
    interventions = {}
    for case in ('familiar', 'hold_shift', 'noise'):
        hold = packets(rng, 520, law, case)
        raw_state = decode(raw_design(hold) @ raw, hold['offset'][:, -1], hold['pilot'][:, -1])
        aligned_state = decode(raw_design(hold, True) @ aligned, np.zeros(len(hold['action'])),
                               np.ones(len(hold['action'])))
        compact_state = predict(compact, design(hold, False))
        grown_state = predict(grown, design(hold, True))
        body = {
            'raw_ridge': raw_state, 'raw_aligned_ridge': aligned_state,
            'compact_local': compact_state, 'grown_local': grown_state,
            'ablate_products': predict(grown[:, :3], design(hold, False)),
            'admitted_local': grown_state if admitted else compact_state,
            'compact_digital_ridge': dense(hold) @ ordinary,
            'without_action': predict(no_action, design(hold, True, False)),
            'persistence': hold['context'][:, -1], 'constant': np.zeros_like(grown_state),
        }
        record[case] = {k: {'physical_nmse': nmse(hold['target'], v), 'rank': rank(v)}
                        for k, v in body.items()}
        if case == 'hold_shift':
            observed = hold['context']
            actual = hold['history']
            action = hold['action']
            true_delta = predict(law, features(actual, action, True, True)
                                 - features(actual, -action, True, True))
            observed_delta = features(observed, action, True, True) - features(observed, -action, True, True)
            interventions = dict(compact_local=nmse(true_delta, predict(compact, observed_delta[..., :3])),
                                 grown_local=nmse(true_delta, predict(grown, observed_delta)),
                                 compact_digital_ridge=nmse(true_delta, observed_delta.reshape(len(action), -1)
                                                            @ ordinary),
                                 without_action=1.)
    return dict(seed=seed, admitted=bool(admitted), familiar=old, variation=shift,
                confirmation=independent, evaluation=record, interventions=interventions,
                weights={'compact': compact, 'grown': grown, 'no_action': no_action})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/wave_jepa/simulation'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        row = evaluate(seed)
        np.savez_compressed(args.output / f'{seed}_weights.npz', **row.pop('weights'))
        save(args.output / f'{seed}.json', row)
        rows.append(row)
    outcomes = {case: {method: {key: float(np.mean([r['evaluation'][case][method][key] for r in rows]))
                                for key in ('physical_nmse', 'rank')}
                       for method in methods}
                for case, methods in rows[0]['evaluation'].items()}
    summary = dict(seeds=list(SEEDS), admitted=sum(r['admitted'] for r in rows),
                   gain=GATE_GAIN, old_tolerance=OLD_TOLERANCE, outcomes=outcomes,
                   interventions={key: float(np.mean([r['interventions'][key] for r in rows]))
                                  for key in rows[0]['interventions']})
    save(args.output / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
