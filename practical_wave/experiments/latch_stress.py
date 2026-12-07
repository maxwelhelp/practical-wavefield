"""Sweep bounded write-channel noise and account normalized pump work."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from numba import njit

from ..dynamics import RESONATOR_THRESHOLD, resonator
from ..memory_bench import fit_latch_gru, latch_inputs

NOISE = (0., .08, .14, .18, .22, .26, .32, .40, .50, .60)
HORIZONS = (128, 1024, 4096)
SEEDS = (11, 31, 59)


@njit
def observe_pump(samples, horizons):
    accuracy_input = np.zeros((len(samples), len(horizons)))
    work = np.zeros((len(samples), 2))
    for trial in range(len(samples)):
        amplitude = 0.
        cursor = 0
        for tick, sample in enumerate(samples[trial]):
            drive = 4.*sample**3
            after_input = min(1.,max(0.,amplitude+drive))
            amplitude = resonator(amplitude, drive, True)
            change = amplitude**2 - after_input**2
            if change > 0:
                work[trial,0] += change
            else:
                work[trial,1] -= change
            if tick == horizons[cursor]:
                accuracy_input[trial,cursor] = amplitude
                cursor += 1
                if cursor == len(horizons):
                    break
    return accuracy_input, work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('practical_wave/results/memory/latch_stress.json'))
    parser.add_argument('--trials', type=int, default=128)
    parser.add_argument('--gru-steps', type=int, default=350)
    args = parser.parse_args()
    if args.trials < 2 or args.gru_steps < 1:
        parser.error('need at least 2 trials and a positive step count')
    torch.set_num_threads(1)
    nets = [fit_latch_gru(seed,args.gru_steps) for seed in SEEDS]
    results = {}
    for noise in NOISE:
        samples, bits = latch_inputs(np.random.default_rng(791), args.trials, HORIZONS[-1], noise)
        levels, work = observe_pump(samples,np.array(HORIZONS))
        with torch.no_grad():
            predictions = [
                torch.cat([net(torch.from_numpy(batch))[:, HORIZONS] > 0
                           for batch in np.array_split(samples, max(1, len(samples)//16))]).numpy()
                for net in nets]
        results[str(noise)] = dict(
            bistable=((levels >= RESONATOR_THRESHOLD) == bits[:,None]).mean(axis=0).tolist(),
            gru_by_seed={seed:(p == bits[:,None]).mean(axis=0).tolist()
                         for seed,p in zip(SEEDS,predictions)},
            positive_and_negative_pump_work_by_bit=[work[bits==bit].mean(axis=0).tolist() for bit in (0,1)])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(noise_half_range=NOISE,horizons=HORIZONS,trials=args.trials,
                                           gru_training_steps=args.gru_steps,
                                           energy_unit='dimensionless amplitude squared, no physical loss or supply model',
                                           results=results),indent=2)+'\n')
    print(args.output)


if __name__ == '__main__':
    main()
