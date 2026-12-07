"""Check whether a learned wave transition makes a further physical skill learnable."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .active_wave import SIGNS, save
from .vector_polarization import rotation
from .vector_wave import DIM, Polarizer, mixer, second_gate
from .wave_choices import Contest, Wave, assess, live_tick, probe

SEEDS = range(10900, 10924)
INTERNAL_SEEDS = range(11000, 11012)
BUDGET = 36
PUMPS = 6
PUMP = 0.68
MIX = 0.80
ADMIT = 0.042
C_SITE = 22
MODES = ("active", "uniform", "without_a", "without_b", "replay_b", "scrambled_phase",
         "no_birth", "without_mixing")


def incoming(state, geometry, history, amplitude):
    """Send four fresh pulses through the same upstream field and record B's two ports."""
    normal, ablated = [], []
    for x, y in SIGNS:
        pulse = amplitude * (x * geometry[:, 0] + y * geometry[:, history+1])
        outputs = []
        for express in (True, False):
            copy = state.copy()
            copy.wave.fill(0)
            for tick in range(C_SITE+1):
                live_tick(copy, pulse if tick == 0 else np.zeros(DIM), geometry,
                          training_a=False, training_b=False, express_b=express)
            outputs.append(copy.wave[C_SITE].copy())
        normal.append(outputs[0])
        ablated.append(outputs[1])
    return np.array(normal), np.array(ablated)


def downstream(incident, geometry, history, plant, action, amplitude, pump_signs, weight, mixing=True):
    """The B wave travels to C, where a phased local pump enters a reciprocal mixer."""
    direction = geometry[:, 3+history]
    target = geometry[:, -1]
    local = geometry[:, 5:11]
    triad = np.column_stack((direction, local[:, plant], target))
    ports, change = [], []
    injected, removed, integration_error = 0.0, 0.0, 0.0
    for i, wave in enumerate(incident):
        # Use opposite pump phases for +/- parent product. This distinguishes
        # an actual B-mediated interaction from any linear pump leakage.
        sign = SIGNS[i, 0] * SIGNS[i, 1] * pump_signs[i]
        powered = wave + sign * amplitude * local[:, action]
        converted, delta, error = mixer(powered, triad, strength=MIX if mixing else 0)
        expressed = second_gate(converted, weight)
        injected += float(powered @ powered - wave @ wave)
        removed += float(converted @ converted - expressed @ expressed)
        integration_error += error
        ports.append(expressed)
        change.append(delta)
    ports = np.array(ports)
    ledger = dict(injected=injected, removed=removed, integration_error=integration_error,
                  residual=float(np.sum(incident**2) + injected + integration_error - removed - np.sum(ports**2)))
    return ports, np.array(change), ledger


def diagnostic(incident, geometry, history, plant, action, amplitude, pump_signs, mixing):
    _, changes, _ = downstream(incident, geometry, history, plant, action, amplitude,
                               pump_signs, np.zeros(DIM), mixing)
    # Average all four signed physical changes in the entire local space.
    # No plant index or target direction is given to the local update.
    return amplitude * changes.mean(axis=0) / PUMP


def run_arm(name, plant, history, geometry, ports, probes, signs, orders, noise):
    visits = np.zeros(PUMPS, int)
    estimates = np.zeros((PUMPS, DIM))
    weights = np.zeros(DIM)
    selected = None
    learned_at = None
    history_actions = []
    pump_energy = 0.0
    expressed_energy = 0.0
    pump_work = 0.0
    energy_residual = 0.0
    for step in range(BUDGET):
        if name == 'uniform':
            action = int(orders[step])
        else:
            score = np.linalg.norm(estimates, axis=1) + .036 / np.sqrt(visits + .12)
            action = int(np.argmax(score))
        pump_energy += len(SIGNS) * PUMP**2
        selected_port = ports[step][int(name in ('without_b', 'replay_b'))]
        if name == 'replay_b':
            # Add back exactly the missing projection, with no extra cross terms.
            selected_port = selected_port + (ports[step][0] - ports[step][1])
        signs_used = signs[step] if name == 'scrambled_phase' else np.ones(len(SIGNS))
        effect = diagnostic(selected_port, geometry, history, plant, action, PUMP, signs_used,
                            name != 'without_mixing') + noise[step, action]
        visits[action] += 1
        estimates[action] += (effect - estimates[action]) / visits[action]
        strength = np.linalg.norm(estimates, axis=1)
        best = int(np.argmax(np.where(visits >= 4, strength, 0)))
        if name != 'no_birth' and visits[best] >= 4 and strength[best] > ADMIT:
            selected = best
            if learned_at is None:
                learned_at = step+1
            # The learned physical gate uses the direction and magnitude of
            # measured local response. This is the only new trainable coupling.
            weights = estimates[best] * 4.0
        history_actions.append(action)
        # Apply the current weight to the live wave even before evaluation.
        outgoing, _, ledger = downstream(selected_port, geometry, history, plant, action, PUMP, signs_used,
                                         weights, name != 'without_mixing')
        expressed_energy += float(np.sum(outgoing**2))
        pump_work += ledger['injected']
        energy_residual = max(energy_residual, abs(ledger['residual']))
    test_arm = int(name == 'without_b')
    paired = []
    transplant = []
    observations = []
    for waves, amplitude, neutral in probes:
        # A different physical pump route counts as a different action.
        action = selected if selected is not None else 0
        physical = downstream(waves[test_arm], geometry, history, plant, action, amplitude,
                              np.ones(4), weights, name != 'without_mixing')[0]
        removed = downstream(waves[test_arm], geometry, history, plant, action, amplitude,
                             np.ones(4), np.zeros(DIM), name != 'without_mixing')[0]
        added = downstream(neutral, geometry, history, plant, action, amplitude,
                           np.ones(4), weights, name != 'without_mixing')[0]
        plain = downstream(neutral, geometry, history, plant, action, amplitude,
                           np.ones(4), np.zeros(DIM), name != 'without_mixing')[0]
        axis = geometry[:, -1]
        p, q = np.mean((physical @ axis)**2), np.mean((removed @ axis)**2)
        t, n = np.mean((added @ axis)**2), np.mean((plain @ axis)**2)
        paired.append(p / max(q, 1e-20))
        transplant.append(t / max(n, 1e-20))
        observations.append([float(p), float(q), float(t), float(n)])
    success = selected == plant and min(paired) > 1.35 and min(transplant) > 1.35
    return dict(chosen=selected, success=bool(success), admitted_at=learned_at,
                true_probes=int(np.sum(np.array(history_actions) == plant)), pump_energy=float(pump_energy),
                gain=float(np.median(paired)), transplant_gain=float(np.median(transplant)),
                observations=observations, weights=weights.tolist(), actions=history_actions,
                expressed_energy=expressed_energy, pump_work=pump_work, energy_residual=energy_residual)


def save_checkpoint(path, state, geometry, history, plant, c):
    arrays = dict(wave=state.wave, geometry=geometry, tick=state.tick, history=history, plant=plant,
                  a_tensor=state.first.tensor, a_basis=state.first.basis, a_values=state.first.values,
                  a_delay=np.array(state.first.delay), b_tensor=state.second.observer.tensor,
                  b_basis=state.second.observer.basis, b_values=state.second.observer.values,
                  b_delay=np.array(state.second.observer.delay), b_weights=state.second.weights,
                  b_scores=state.second.scores, b_trials=state.second.trials, c_weights=c['weights'],
                  c_action=-1 if c['chosen'] is None else c['chosen'],
                  energy_in=state.energy_in, lost=state.lost, passed=state.passed, balance=state.balance)
    with path.with_suffix('.tmp').open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    path.with_suffix('.tmp').replace(path)


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        def polarizer(prefix):
            return Polarizer(data[prefix+'_tensor'], deque(data[prefix+'_delay'], maxlen=3),
                             data[prefix+'_basis'], data[prefix+'_values'])

        contest = Contest(polarizer('b'), data['b_weights'], data['b_scores'], int(data['b_trials']))
        state = Wave(data['wave'], polarizer('a'), contest, int(data['tick']),
                     float(data['energy_in']), float(data['lost']), float(data['balance']), float(data['passed']))
        return state, data['geometry'], int(data['history']), int(data['plant']), int(data['c_action']), data['c_weights']


def internal_stream(rng, history):
    rates = rng.uniform([.12, .26], [.14, .30])
    phase = rng.uniform(-np.pi, np.pi, 2)
    # The drive evolves by phase rotation from initial conditions, with no
    # observations or fresh noise arriving after the initial state.
    drive = np.exp(1j*phase)
    background = np.exp(1j*rng.uniform(-np.pi, np.pi, (4, DIM)))
    turn = np.exp(1j*rates)
    other = np.exp(1j*rng.uniform(.75, 2.6, background.shape))
    signal = np.empty((7000, DIM))
    for row in signal:
        row[:] = .25*background.real.sum(axis=0)
        row[[0, history+1]] = np.sqrt(2)*drive.real
        background *= other
        drive *= turn
    return signal


def trial(seed, checkpoint=None, internal=False):
    rng = np.random.default_rng(seed+330)
    history = int(rng.integers(2))
    plant = int(rng.integers(PUMPS))
    geometry = rotation(rng, DIM)
    # Preserve the original confirmation stream and its independent random
    # phases. The closed-information branch uses its own initial conditions.
    if internal:
        inputs = internal_stream(rng, history) @ geometry.T
    else:
        moment = np.arange(7000)[:, None]
        frequencies = rng.uniform([.12, .26], [.14, .30])
        signal = rng.normal(0, .7, size=(len(moment), DIM))
        signal[:, [0, history+1]] = np.sqrt(2) * np.cos(moment*frequencies + rng.uniform(-np.pi, np.pi, 2))
        inputs = signal @ geometry.T
    s, without_a = Wave(), Wave()
    for pulse in inputs[:4900]:
        live_tick(s, pulse, geometry)
        live_tick(without_a, pulse, geometry, express_a=False)
    before = assess(s, geometry)
    port_bank = []
    port_bank_without_a = []
    for j, amplitude in enumerate(rng.uniform(.83, 1.06, BUDGET)):
        # A and B continue to learn on the common, identical background.
        for pulse in inputs[4900+j*55:4900+(j+1)*55]:
            live_tick(s, pulse, geometry)
            live_tick(without_a, pulse, geometry, express_a=False)
        port_bank.append(incoming(s, geometry, history, float(amplitude)))
        port_bank_without_a.append(incoming(without_a, geometry, history, float(amplitude)))
    after = assess(s, geometry)
    physical = probe(s, geometry)[history]
    a_retained = min(after['first_plane'][0], after['first_plane'][history+1]) > .9
    b_ratio = physical['whole'][history] / max(physical['removed_b'][history], 1e-15)
    b_retained = after['alignment'][history] > .9 and b_ratio > 1.3
    validation = []
    validation_without_a = []
    for amplitude in (.76, 1.13):
        waves = incoming(s, geometry, history, amplitude)
        recipient = incoming(s, geometry, history, .88*amplitude)[0]
        validation.append((waves, PUMP*.87, recipient))
        ablated_waves = incoming(without_a, geometry, history, amplitude)
        validation_without_a.append((ablated_waves, PUMP*.87, recipient))
    phase = np.array([rng.permutation([-1, -1, 1, 1]) for _ in range(BUDGET)])
    controls = np.concatenate([rng.permutation(PUMPS) for _ in range(BUDGET//PUMPS)])
    noise = np.zeros((BUDGET, PUMPS, DIM)) if internal else rng.normal(0, .0018, (BUDGET, PUMPS, DIM))
    branches = {m: run_arm(m, plant, history, geometry,
                           port_bank_without_a if m == 'without_a' else port_bank,
                           validation_without_a if m == 'without_a' else validation,
                           phase, controls, noise)
                for m in MODES}
    if checkpoint is not None:
        save_checkpoint(checkpoint, s, geometry, history, plant, branches['active'])
    return dict(seed=seed, history=history, plant=plant, before=before, after=after,
                a_retained=bool(a_retained), b_retained=bool(b_retained), b_ratio=float(b_ratio),
                joint=bool(a_retained and b_retained and branches['active']['success']), branches=branches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--pilot', action='store_true')
    modes.add_argument('--internal-source', action='store_true')
    args = parser.parse_args()
    folder = 'pilot_checkpointed' if args.pilot else 'internal' if args.internal_source else 'verified'
    root = args.output or Path('results/field_autogrowth') / folder
    root.mkdir(parents=True, exist_ok=True)
    import json
    seeds = range(10890, 10894) if args.pilot else INTERNAL_SEEDS if args.internal_source else SEEDS
    protocol = dict(seeds=list(seeds), arms=list(MODES), budget=BUDGET, gate_threshold=ADMIT, site=C_SITE,
                    checkpoint='wave-plastic-restorable-v1', energy_ledger=True)
    if args.internal_source:
        protocol['initial_oscillators'] = True
    path = root / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Output contains a different experimental protocol')
    save(path, protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [(seed, pool.submit(trial, seed, root/f'{seed}-last.npz', args.internal_source)) for seed in seeds
                   if not (root/f'{seed}.json').exists() or not (root/f'{seed}-last.npz').exists()]
        for seed, future in pending:
            row = future.result()
            save(root/f'{seed}.json', row)
            print(seed, row['joint'], {m: (v['success'], v['admitted_at'], round(v['gain'], 2))
                                      for m, v in row['branches'].items()}, flush=True)
    rows = [json.loads((root/f'{seed}.json').read_text()) for seed in seeds]
    aggregate = {}
    for mode in MODES:
        arms = [row['branches'][mode] for row in rows]
        admission = [row['admitted_at'] for row in arms if row['admitted_at'] is not None]
        aggregate[mode] = dict(success=sum(row['success'] for row in arms), admitted=len(admission),
                               median_admitted_at=float(np.median(admission)) if admission else None,
                               mean_true_probes=float(np.mean([row['true_probes'] for row in arms])))
    save(root/'metrics.json', dict(arms=aggregate, joint=sum(row['joint'] for row in rows),
                                  a_retained=sum(row['a_retained'] for row in rows),
                                  b_retained=sum(row['b_retained'] for row in rows)))


if __name__ == '__main__':
    main()
