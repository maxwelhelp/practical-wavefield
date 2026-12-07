"""Fixed synthetic protocols for one-bit retention and multi-query recall."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from numba import njit
from torch import nn

from .core.association import legacy_recall as recall_field
from .dynamics import RESONATOR_THRESHOLD, resonator

HORIZONS = (8, 32, 128, 512, 2048, 4096)
LATCH_NOISE = (.035, .08, .14)
TRAIN_NOISE = (.035, .08)
POLES = np.array([.90, .97, .995])
RECALL_CONFIGS = ((64, 4), (128, 16), (256, 32))
RECALL_WIDTHS = (8, 16, 32)
RECALL_VOCAB = 512


def latch_inputs(rng, count, length, noise):
    bits = np.arange(count) % 2
    rng.shuffle(bits)
    samples = rng.uniform(-noise, noise, (count, length + 1)).astype(np.float32)
    samples[:, 0] = .20 + .40 * bits
    return samples, bits


@njit
def field_latch(samples, horizons, nonlinear_input=True):
    amplitudes = np.empty((len(samples), len(horizons), 2 + len(POLES)))
    for example in range(len(samples)):
        pumped = 0.
        damped = 0.
        bank = np.zeros(len(POLES))
        cursor = 0
        for t, sample in enumerate(samples[example]):
            # Cubic coupling is a local wave product. It attenuates small
            # disturbances continuously and uses no write clock or noise label.
            drive = 4. * sample**3 if nonlinear_input else sample
            pumped = resonator(pumped, drive, True)
            damped = resonator(damped, drive, False)
            bank = POLES * bank + drive
            if t == horizons[cursor]:
                amplitudes[example, cursor, 0] = pumped
                amplitudes[example, cursor, 1] = damped
                amplitudes[example, cursor, 2:] = bank
                cursor += 1
                if cursor == len(horizons):
                    break
    return amplitudes


class LatchGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrence = nn.GRU(1, 8, batch_first=True)
        self.sensor = nn.Linear(8, 1)

    def forward(self, samples):
        states, _ = self.recurrence(samples.unsqueeze(-1))
        return self.sensor(states).squeeze(-1)


def fit_latch_gru(seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = LatchGRU()
    optimizer = torch.optim.Adam(net.parameters(), lr=.01)
    for _ in range(steps):
        horizon = int(rng.choice(HORIZONS[:3]))
        samples, bits = latch_inputs(rng, 48, horizon, rng.uniform(*TRAIN_NOISE))
        predictions = net(torch.from_numpy(samples))
        targets = torch.from_numpy(bits.astype(np.float32))[:, None].expand_as(predictions)
        loss = nn.functional.binary_cross_entropy_with_logits(predictions, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


def latch_report(steps):
    seeds = (11, 31, 59)
    training, labels = latch_inputs(np.random.default_rng(101), 768, 128, .08)
    features = field_latch(training, np.array(HORIZONS[:3]))[:, :, 2:]
    features = features.reshape(-1, len(POLES))
    # Give the decaying bank a supervised sensor, fitted only on short trials.
    design = np.column_stack((np.ones(len(features)), features))
    readout = np.linalg.lstsq(design, np.repeat(labels, 3), rcond=None)[0]
    nets = [fit_latch_gru(seed, steps) for seed in seeds]
    cases = {}
    for noise in LATCH_NOISE:
        samples, bits = latch_inputs(np.random.default_rng(991), 512, HORIZONS[-1], noise)
        amplitudes = field_latch(samples, np.array(HORIZONS))
        direct = field_latch(samples, np.array(HORIZONS), nonlinear_input=False)

        def correct(predictions):
            return np.mean(predictions == bits[:, None], axis=0).tolist()

        with torch.no_grad():
            gru = [correct(torch.cat([net(torch.from_numpy(batch))[:, HORIZONS] > 0
                                      for batch in np.array_split(samples, 16)]).numpy())
                   for net in nets]
        cases[str(noise)] = dict(
            bistable=correct(amplitudes[:, :, 0] >= RESONATOR_THRESHOLD),
            bistable_direct_drive=correct(direct[:, :, 0] >= RESONATOR_THRESHOLD),
            same_mode_pump_off=correct(amplitudes[:, :, 1] >= RESONATOR_THRESHOLD),
            decaying_bank=correct(readout[0] + amplitudes[:, :, 2:] @ readout[1:] > .5),
            gru_by_seed=dict(zip(seeds, gru)),
            bistable_end_by_bit=[np.quantile(amplitudes[bits == bit, -1, 0], [0, .5, 1]).tolist()
                                 for bit in (0, 1)])
    return dict(horizons=HORIZONS, trials=512, train_steps=steps, train_max_delay=128,
                comparison='same cubic input coupling for field bank and pumped/unpumped mode',
                gru_parameters=sum(p.numel() for p in nets[0].parameters()), accuracy=cases)


def recall_sequences(seed, length, pairs, examples):
    """Zoology MQAR layout with distinct key/value ranges and random fillers."""
    rng = np.random.default_rng(seed)
    half = RECALL_VOCAB // 2
    tokens = rng.integers(RECALL_VOCAB, size=(examples, length))
    labels = np.full_like(tokens, -1)
    slots = (length - 2 * pairs) // 2
    probabilities = np.arange(1, slots + 1)**(-.99)
    probabilities /= probabilities.sum()
    for n in range(examples):
        keys = rng.choice(np.arange(1, half), pairs, replace=False)
        values = rng.choice(np.arange(half, RECALL_VOCAB), pairs, replace=False)
        tokens[n, :2*pairs:2] = keys
        tokens[n, 1:2*pairs:2] = values
        queries = 2*pairs + 2*rng.choice(slots, pairs, replace=False, p=probabilities)
        tokens[n, queries] = keys
        labels[n, queries] = values - half
    return tokens, labels


def recall_report():
    result = {}
    for length, pairs in RECALL_CONFIGS:
        tokens, targets = recall_sequences(932 + length, length, pairs, 128)
        row = {}
        for width in RECALL_WIDTHS:
            totals = dict(plastic=0, frozen=0, blind_write=0, fast_weights=0)
            for seed in (11, 31, 59):
                rng = np.random.default_rng(seed)
                phases = rng.uniform(-np.pi, np.pi, (RECALL_VOCAB, width))
                keys, values = np.split(np.exp(1j * phases) / np.sqrt(width), 2)
                for sequence, labels in zip(tokens, targets):
                    query = np.flatnonzero(labels >= 0)
                    for name, learn, writes in (
                            ('plastic', True, 2*pairs), ('frozen', False, 2*pairs),
                            ('blind_write', True, length)):
                        waves = recall_field(sequence, keys, values, writes, learn, .9995)[query]
                        estimates = (waves @ values.conj().T).real.argmax(axis=1)
                        totals[name] += np.count_nonzero(estimates == labels[query])
                        if name == 'plastic':
                            field_waves = waves
                    # Same local rule as an ordinary digital outer-product sum.
                    previous_keys = keys[sequence[:2*pairs:2]]
                    written_values = values[sequence[1:2*pairs:2] - len(keys)]
                    ages = query[:, None] - 1 - np.arange(1, 2*pairs, 2)
                    query_modes = keys[sequence[query]]
                    similarity = query_modes @ previous_keys.conj().T
                    digital = .08 * query_modes + (.8 * .9995**ages * similarity) @ written_values
                    np.testing.assert_allclose(field_waves, digital, atol=1e-12, rtol=1e-10)
                    estimates = (digital @ values.conj().T).real.argmax(axis=1)
                    totals['fast_weights'] += np.count_nonzero(estimates == labels[query])
            count = len(tokens) * pairs * 3
            row[str(width)] = dict(queries=count, complex_synapses=width**2,
                                   accuracy={name: hits/count for name, hits in totals.items()})
        result[str(length)] = dict(pairs=pairs, widths=row)
    return dict(vocabulary=RECALL_VOCAB, decay=.9995, encoder_seeds=[11, 31, 59],
                write_window='known prefix, with a blind-write control', cases=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('practical_wave/results/memory_bench.json'))
    parser.add_argument('--gru-steps', type=int, default=350)
    args = parser.parse_args()
    if args.gru_steps < 1:
        parser.error('--gru-steps must be positive')
    torch.set_num_threads(1)
    latch = latch_report(args.gru_steps)
    print('Latch complete', flush=True)
    recall = recall_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(latch=latch, mqar=recall), indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
