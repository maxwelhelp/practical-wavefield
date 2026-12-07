"""Evaluate physical mechanisms and sparse polynomial controls on fixed RF splits."""
import argparse
from dataclasses import asdict, replace
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numba import njit

from .benchmark import db, nmse
from .data import load
from .model import WaveField
from .sparse_polynomial import sparse_path, terms
from .streaming import FieldDynamics, FieldRunner

CAPTURES = ('APA_200MHz', 'DPA_200MHz')
RADII = (None, .92, .97, .99, .995)
WARMUP = 2048
RIDGE = 1e-8
TIMING_REPEATS = 20


def assign(model, weights):
    taps = len(model.direct)
    with torch.no_grad():
        w = torch.from_numpy(np.ascontiguousarray(weights, dtype=np.complex64))
        model.direct.copy_(torch.view_as_real(w[:taps]))
        model.coupling.copy_(torch.view_as_real(w[taps:].reshape(model.coupling.shape[:-1])))


def field_columns(model, signals, config, active):
    """Probe calibrated conductances in the same runner used for inference."""
    taps = len(model.direct)
    width = taps + model.coupling[..., 0].numel()
    frames = {split: np.zeros((len(x) - WARMUP, width), np.complex64)
              for split, x in signals.items()}
    dummy = WaveField(len(model.delays))
    dummy.load_state_dict(model.state_dict())
    for split, x in signals.items():
        for tap in range(taps):
            frames[split][:, tap] = x[WARMUP-tap:len(x)-tap]
    for mode in active:
        for column in range(taps+6*mode, taps+6*(mode+1)):
            probe = np.zeros(width, np.complex64)
            probe[column] = 1.
            assign(dummy, probe)
            runner = FieldRunner(dummy, config)
            for split, x in signals.items():
                runner.reset()
                frames[split][:, column] = runner.run(x)[WARMUP:]
    return frames


def fit_field(frames, target, taps, active):
    indices = list(range(taps))
    for mode in active:
        indices.extend(range(taps+6*mode, taps+6*(mode+1)))
    design = frames['train'][:, indices].astype(np.complex128)
    gram = design.conj().T @ design
    cross = design.conj().T @ target['train']
    penalty = RIDGE * gram.diagonal().real.clip(.01)
    weights = np.zeros(frames['train'].shape[1], np.complex128)
    weights[indices] = np.linalg.solve(gram + np.diag(penalty), cross)
    error = db(nmse(target['val'], frames['val'] @ weights))
    return error, weights


def polynomial_program(long):
    program = terms((26, 3, 2))
    if long:
        lags = (*range(26, 33), *range(36, 129, 4))
        additional = [(tap, tap, p) for tap in lags for p in range(4)]
        additional += [(tap, 0, p) for tap in lags for p in (1, 2)]
        additional += [(0, tap, p) for tap in lags for p in (1, 2)]
        program = np.vstack((program, additional))
    return program


@njit(cache=True)
def evaluate_polynomial(samples, program, weights):
    """Compute only selected terms and read delayed samples directly."""
    output = np.zeros(len(samples), np.complex64)
    for t in range(len(samples)):
        total = 0j
        for i in range(len(program)):
            lag, envelope, degree = program[i]
            if t < lag or t < envelope:
                continue
            feature = samples[t-lag]
            if degree > 0:
                z = samples[t-envelope]
                power = z.real*z.real+z.imag*z.imag
                for _ in range(degree):
                    feature *= power
            total += weights[i] * feature
        output[t] = total
    return output


def polynomial_statistics(x, y, program):
    gram = np.zeros((len(program), len(program)), np.complex128)
    cross = np.zeros(len(program), np.complex128)
    for start in range(WARMUP, len(x), 2048):
        positions = np.arange(start, min(start+2048, len(x)))[:, None]
        design = x[positions-program[:, 0]]
        energy = np.abs(x[positions-program[:, 1]])**2
        design *= energy**program[:, 2]
        gram += design.conj().T @ design
        cross += design.conj().T @ y[positions[:, 0]-WARMUP]
    return gram, cross, float(np.vdot(y, y).real)


def fit_polynomial(signals, target, budget, long):
    program = polynomial_program(long)
    stats = [polynomial_statistics(signals[split], target[split], program)
             for split in ('train', 'val')]
    error, indices, weights = min(sparse_path(*stats, budget//2), key=lambda row: row[0])
    return db(error), program[indices], weights.astype(np.complex64)


def paired_profiles(methods):
    timings = {name: [] for name in methods}
    for method in methods.values():
        method()
    rng = np.random.default_rng(912)
    for _ in range(TIMING_REPEATS):
        for name in rng.permutation(list(methods)):
            begin = perf_counter()
            methods[name]()
            timings[name].append(perf_counter()-begin)
    return {name: float(np.median(times)) for name, times in timings.items()}


def impulse_probe(model, config):
    pulse = np.zeros(2049, np.complex64)
    pulse[0] = 1.+.25j
    runner = FieldRunner(model, replace(config, bistable=False, plastic=False))
    values = {}
    previous = 0
    for tick in (0, 26, 64, 128, 512, 1024, 2048):
        y = runner.run(pulse[previous:tick+1])
        values[str(tick)] = dict(
            output=float(abs(y[-1])),
            largest_carrier=float(abs(runner.carrier).max()),
            largest_propagating_wave=float(abs(runner.propagated).max()))
        previous = tick + 1
    return values


def evaluate(capture, data, checkpoints, output):
    splits, metadata = load(capture, data)
    base = WaveField()
    base.load_state_dict(torch.load(checkpoints/capture/'compressed.pt', map_location='cpu', weights_only=True))
    original = FieldRunner(base)
    active = original.active.tolist()
    taps = len(base.direct)
    signals = {split: splits[split][0] for split in ('train', 'val')}
    target = {split: splits[split][1][WARMUP:] for split in signals}
    cases = {'original': (FieldDynamics(), None, None)}

    def fit(config, branches):
        frames = field_columns(base, signals, config, branches)
        return fit_field(frames, target, taps, branches)

    def register(name, config, result):
        val, weights = result
        cases[name] = config, weights, val

    register('fir_refit', FieldDynamics(), fit(FieldDynamics(), active))
    iir_candidates = []
    for radius in RADII:
        config = FieldDynamics(iir=True, radius=radius)
        iir_candidates.append((config, fit(config, active)))
    iir, best = min(iir_candidates, key=lambda candidate: candidate[1][0])
    register('iir_refit', iir, best)
    cases['iir_refit_tail_cut'] = replace(iir, iir=False), best[1], None
    gate = replace(iir, bistable=True)
    plastic = replace(iir, plastic=True)
    strict = replace(gate, plastic=True)
    register('iir_bistable_refit', gate, fit(gate, active))
    register('iir_plastic_refit', plastic, fit(plastic, active))
    strict_result = fit(strict, active)
    register('strict_refit', strict, strict_result)
    cases['strict_no_gate'] = plastic, strict_result[1], None
    cases['strict_no_plasticity'] = gate, strict_result[1], None
    cases['strict_tail_cut'] = replace(strict, iir=False), strict_result[1], None

    selected = WaveField()
    selected.load_state_dict(base.state_dict())
    assign(selected, strict_result[1])
    gated = FieldRunner(selected, strict)
    gated.run(signals['val'])
    mean_branches = gated.mixed_branches/len(signals['val'])
    maximum_fixed = min(len(active), max(1, int(np.floor(mean_branches))))
    fixed_columns = field_columns(base, signals, plastic, active)
    fixed = min((fit_field(fixed_columns, target, taps, subset)
                 for subset in combinations(active, maximum_fixed)), key=lambda case: case[0])
    register('fixed_branch_budget', plastic, fixed)

    programs = {name: fit_polynomial(signals, target, original.effective_parameters, long)
                for name, long in [('sparse_short', False), ('sparse_long', True)]}
    # Test data is scored only after validation has selected every candidate.
    wave, measured = splits['test']
    samples = np.ascontiguousarray(wave, dtype=np.complex64)
    methods, rows = {}, {}
    folder = output/capture
    folder.mkdir(parents=True, exist_ok=True)
    for name, (config, weights, validation) in cases.items():
        model = WaveField()
        model.load_state_dict(base.state_dict())
        if weights is not None:
            assign(model, weights)
        runner = FieldRunner(model, config)
        def compute(run=runner):
            run.reset()
            return run.run(samples)

        methods[name] = compute
        measured_output = compute()
        if validation is not None:
            runner.reset()
            actual = db(nmse(target['val'], runner.run(signals['val'])[WARMUP:]))
            np.testing.assert_allclose(actual, validation, atol=.002, rtol=0)
            compute()
        rows[name] = dict(dynamics=asdict(config), val_db=validation,
                          active_parameters=runner.effective_parameters,
                          state_bytes=runner.state_bytes,
                          mixed_branches=runner.mixed_branches, possible_branches=len(runner.active)*len(wave),
                          gate_switches=runner.gate_switches)
        if name in ('strict_refit', 'iir_refit'):
            torch.save(dict(field=model.state_dict(), dynamics=asdict(config)), folder/f'{name}.pt')
        rows[name]['test_db'] = db(nmse(measured[WARMUP:], measured_output[WARMUP:]))
    for name, (validation, program, weights) in programs.items():

        def compute(code=program, g=weights):
            return evaluate_polynomial(samples, code, g)

        methods[name] = compute
        rows[name] = dict(val_db=validation, active_parameters=2*len(weights),
                          horizon=int(program[:, :2].max()), evaluated_terms=len(wave)*len(weights),
                          test_db=db(nmse(measured[WARMUP:], compute()[WARMUP:])))
        np.savez_compressed(folder/f'{name}.npz', terms=program, weights=weights)

    peak = np.quantile(abs(signals['train']), .9)
    mask = abs(wave[WARMUP:]) >= peak
    for name, seconds in paired_profiles(methods).items():
        response = methods[name]()[WARMUP:]
        rows[name].update(seconds=seconds, peak_db=db(nmse(measured[WARMUP:][mask], response[mask])))
    probe_config = FieldDynamics(iir=True, radius=max(r for r in RADII if r is not None))
    result = dict(capture=capture, data=metadata, warmup=WARMUP, comparisons=rows,
                  iir_validation=[dict(radius=config.radius, nmse_db=fit_result[0])
                                  for config, fit_result in iir_candidates],
                  fixed_mean_branch_budget=mean_branches, timing_repetitions=TIMING_REPEATS,
                  physical_tail=dict(long=impulse_probe(selected, probe_config),
                                     cut=impulse_probe(selected, replace(probe_config, iir=False))))
    (folder/'dynamics.json').write_text(json.dumps(result, indent=2)+'\n')
    for name, row in rows.items():
        print(f'{capture} {name:22s} {row["test_db"]:7.2f} dB {1000*row["seconds"]:7.3f} ms', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', choices=CAPTURES, action='append')
    parser.add_argument('--data', type=Path, default=Path('practical_wave/data'))
    parser.add_argument('--output', type=Path, default=Path('practical_wave/results'))
    parser.add_argument('--checkpoints', type=Path, default=Path('practical_wave/results'))
    args = parser.parse_args()
    torch.manual_seed(11)
    torch.set_num_threads(1)
    for capture in args.capture or CAPTURES:
        evaluate(capture, args.data, args.checkpoints, args.output)


if __name__ == '__main__':
    main()
