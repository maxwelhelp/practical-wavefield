"""Train a four-edge wave chain from the final mode only."""
import argparse
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_echo import TRIADS, batch, chain_rule, echo, forward, operators

MODES = ('backprop', 'compensated', 'passive', 'output_local')
UPDATES = 32
STEP = .035


def loss(actual, target):
    return ((actual[:, :, 6]-target[:, :, 6])**2).sum(1).mean()


def evaluate(seed, decay, device=None):
    rng = np.random.default_rng(seed)
    tone = rng.uniform(.3, .85, 7)
    teacher = rng.uniform(.66, .96, 4)
    initial = rng.uniform(.31, .48, 4)
    topology = operators(TRIADS)
    train, held = batch(rng, 10), 1.19*batch(rng, 36)
    train[:, :, 3:] *= .20
    held[:, :, 3:] *= .20
    target = forward(train, teacher, tone, topology, decay)
    held_target = forward(held, teacher, tone, topology, decay)
    normal = float((held_target[:, :, 6]**2).sum(1).mean())
    before = float(loss(forward(held, initial, tone, topology, decay), held_target)/normal)
    arms = {}
    for mode in MODES:
        weights = initial.copy()
        first, second = np.zeros(4), np.zeros(4)
        trace = []
        for count in range(1, UPDATES+1):
            if mode == 'backprop':
                grad = chain_rule(train, target, weights, tone, topology, decay, [6])[0]
            elif mode == 'compensated' and device is not None:
                grad = device.gradient(train, target, weights, tone, decay)[0]
            elif mode == 'output_local':
                # A generous shallow control gets an accurate derivative for
                # the edge it can directly observe. It cannot update its ancestors.
                offset = np.array([0., 0., 0., 1e-5])
                delta = (loss(forward(train, weights+offset, tone, topology, decay), target)
                         - loss(forward(train, weights-offset, tone, topology, decay), target))
                grad = np.array([0., 0., 0., delta/(2e-5)])
            else:
                grad = echo(train, target, weights, tone, topology, decay, mode, [6])[0]
            first = .88*first + .12*grad
            second = .96*second + .04*grad**2
            corrected = (first/(1-.88**count))/(np.sqrt(second/(1-.96**count))+1e-8)
            weights = np.clip(weights-STEP*corrected, .12, 1.1)
            if count in (1, 8, 16, 24, UPDATES):
                estimate = forward(held, weights, tone, topology, decay)
                trace.append((count, float(loss(estimate, held_target)/normal)))
        arms[mode] = dict(held_nmse=trace[-1][1], trace=trace, weights=weights.tolist(),
                          first_edge_delta=float(weights[0]-initial[0]))
    return dict(seed=seed, damping=decay, start_nmse=before, branches=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/wave_echo'))
    parser.add_argument('--cuda', action='store_true', help='use the Pascal kernel for compensated echo')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    device = None
    if args.cuda:
        from .wave_echo_p40 import PascalEcho
        device = PascalEcho(args.output / 'build')
    rows = []
    for decay in (0., .20):
        for seed in range(88115, 88119):
            row = evaluate(seed, decay, device)
            rows.append(row)
            print(decay,seed,{k:round(v['held_nmse'],6) for k,v in row['branches'].items()},flush=True)
            save(args.output/'training.json',dict(rows=rows))
    aggregate = {str(decay): {
        mode: float(np.median([r['branches'][mode]['held_nmse'] for r in rows if r['damping']==decay]))
        for mode in MODES} for decay in (0., .20)}
    save(args.output/'training.json',dict(rows=rows, median=aggregate, echo_device='P40 FP32' if device is not None else 'CPU FP64'))


if __name__=='__main__':
    main()
