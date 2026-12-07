"""Controlled tests of overwrite, phase addressing and pumped route retention."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..core.association import MemoryConfig, run_episode

CODE_SEEDS = (11, 31, 59)
PAIR_COUNTS = (32, 64, 128)
VOCAB = 256
PORTS = 32


def codes(seed, width):
    rng = np.random.default_rng(seed)
    key = rng.uniform(-np.pi, np.pi, (VOCAB, width))
    val = rng.uniform(-np.pi, np.pi, (2*VOCAB, PORTS))
    return key, val


def phase_vectors(phases):
    return np.exp(1j*phases) / np.sqrt(phases.shape[-1])


def train_codes(seed, width, steps):
    """Learn phase codes from overwrite episodes, with held-out episode seeds."""
    angles = [torch.nn.Parameter(torch.tensor(p, dtype=torch.float32)) for p in codes(seed, width)]
    opt = torch.optim.Adam(angles, lr=.025)
    rng = np.random.default_rng(401+seed)
    for _ in range(steps):
        count = 16
        k = rng.random((16, VOCAB)).argsort(axis=1)[:, :count]
        v = rng.random((16, 2*VOCAB)).argsort(axis=1)[:, :count+4]
        key = torch.exp(1j*angles[0]) / np.sqrt(width)
        val = torch.exp(1j*angles[1]) / np.sqrt(PORTS)
        keys = key[k]
        bank = torch.zeros((len(k), PORTS, width), dtype=torch.complex64)
        for j in range(count+4):
            drive = keys[:, j % count, :]
            bank = .9995*bank
            current = (bank @ drive[..., None]).squeeze(-1)
            residual = val[v[:, j]] - current
            bank = bank + .8*residual[..., None]*drive.conj()[:, None, :]
        labels = np.concatenate((v[:, count:], v[:, 4:count]), axis=1)
        estimate = bank @ keys.transpose(1, 2)
        logits = 15.*(estimate.transpose(1, 2) @ val.conj().T).real
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), torch.as_tensor(labels.flatten()))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return tuple(phase_vectors(p.detach().numpy().astype(np.float64)) for p in angles)


def episode(seed, count, branches=1, condition='clean'):
    rng = np.random.default_rng(seed)
    keys = rng.choice(VOCAB, count, replace=False)
    assigned = rng.choice(2*VOCAB, count+count//4, replace=False)
    grouping = np.arange(count) % branches
    rng.shuffle(grouping)
    current = assigned[:count].copy()
    revised = rng.choice(count, count//4, replace=False)
    events = []

    def add(action, slot, value, category, pilot, gap=1):
        events.append((action, keys[slot], value, category, pilot, gap, grouping[slot]))

    # A reliable pilot accompanies a write. It does not identify the key.
    for slot in rng.permutation(count):
        add(1, slot, current[slot], -1, np.exp(2j*np.pi*grouping[slot]/branches))
    for group in range(branches):
        reference = np.exp(2j*np.pi*group/branches)
        slots = np.flatnonzero(grouping == group)
        add(0, slots[0], 0, -1, reference, 24)
        for slot in rng.permutation(slots):
            add(2, slot, current[slot], 0, reference)
    for step, slot in enumerate(revised):
        current[slot] = assigned[count+step]
        add(1, slot, current[slot], -1, np.exp(2j*np.pi*grouping[slot]/branches))
    for group in rng.permutation(branches):
        reference = np.exp(2j*np.pi*group/branches)
        slots = np.flatnonzero(grouping == group)
        cue = .0j if condition == 'unannounced_switch' else reference
        add(0, slots[0], 0, -1, cue, 80)
        add(0, slots[0], 0, -1, 0j, 64)
        for number, slot in enumerate(rng.permutation(slots)):
            hidden_transition = condition == 'unannounced_switch' and number < 4
            if hidden_transition or (condition != 'clean' and rng.random() < .6):
                pilot = .45 * np.exp(1j*rng.uniform(-np.pi, np.pi))
            else:
                pilot = reference * np.exp(1j*rng.normal(0., .10))
            add(2, slot, current[slot], 1 if slot in revised else 2, pilot)
    return [np.asarray(column, dtype=dtype) for column, dtype in zip(
        zip(*events), (int, int, int, int, complex, int, int))]


def digital_delta(keys, values, actions, ticks, routes, branches):
    """Independent NumPy fast-weight reference, given the same route decisions."""
    state = np.zeros((branches, values.shape[1], keys.shape[1]), dtype=complex)
    answers = np.zeros_like(values)
    previous = 0
    for i, action in enumerate(actions):
        state *= .9995**(ticks[i]-previous)
        previous = ticks[i]
        if action == 1:
            bank = state[routes[i]]
            bank += .8 * np.outer(values[i] - bank @ keys[i], keys[i].conj())
        elif action == 2:
            answers[i] = state[routes[i]] @ keys[i]
    return answers


def digital_routes(pilots, actions, ticks, branches, routing):
    references = np.exp(2j*np.pi*np.arange(branches)/branches)
    scores = (pilots[:, None] * references.conj()).real
    routes = scores.argmax(axis=1)
    last = -1
    amplitude = 0.
    last_tick = 0
    for i in range(len(pilots)):
        if routing != 'stateless':
            if routing == 'unpumped':
                amplitude *= .98**max(0, ticks[i]-last_tick-1)
            if scores[i, routes[i]] >= .66 and abs(pilots[i]) >= .82:
                amplitude = min(1., amplitude + .85) if last == routes[i] else .85
                last = routes[i]
            if routing == 'unpumped':
                amplitude *= .98
            if last >= 0 and amplitude >= .32:
                routes[i] = last
        if actions[i] == 0:
            routes[i] = -1
        last_tick = ticks[i]
    return routes


def evaluate(episodes, codebooks, settings, branches):
    stats = {name: dict(hits=np.zeros(3, int), queries=np.zeros(3, int), route_hits=0,
                        operations=np.zeros(5, int), seconds=0., digital_max_error=0.)
             for name in settings}
    for seed, keybook, valuebook in codebooks:
        for number, ep in enumerate(episodes):
            actions, ids, labels, category, pilots, gaps, actual_routes = ep
            keys = keybook[ids]
            values = np.zeros((len(keys), valuebook.shape[1]), complex)
            values[actions == 1] = valuebook[labels[actions == 1]]
            ticks = np.cumsum(gaps)
            queries = actions == 2
            config_order = list(settings)
            np.random.default_rng(seed+number).shuffle(config_order)
            for name in config_order:
                config = settings[name]
                start = perf_counter()
                answer, routed, cost = run_episode(keys, values, actions, pilots=pilots, ticks=ticks,
                                                  branches=branches, config=config)
                stats[name]['seconds'] += perf_counter()-start
                decoded = (answer[queries] @ valuebook.conj().T).real.argmax(axis=1)
                hits = decoded == labels[queries]
                for kind in range(3):
                    mask = category[queries] == kind
                    stats[name]['queries'][kind] += mask.sum()
                    stats[name]['hits'][kind] += hits[mask].sum()
                stats[name]['route_hits'] += int(np.count_nonzero(routed[queries] == actual_routes[queries]))
                stats[name]['operations'] += cost
                if config.rule == 'delta' and (config.routing != 'dense' or branches == 1):
                    independent_routes = (digital_routes(pilots, actions, ticks, branches, config.routing)
                                          if branches > 1 else np.where(actions == 0, -1, 0))
                    np.testing.assert_array_equal(routed, independent_routes)
                    digital = digital_delta(keys, values, actions, ticks, independent_routes, branches)
                    precision = float(abs(answer-digital).max())
                    np.testing.assert_allclose(answer, digital, atol=3e-12, rtol=1e-10)
                    stats[name]['digital_max_error'] = max(precision, stats[name]['digital_max_error'])
    result = {}
    for name, row in stats.items():
        result[name] = dict(
            accuracy=dict(zip(('first', 'rewritten', 'untouched'), (row['hits']/row['queries']).tolist())),
            query_counts=row['queries'].tolist(),
            route_accuracy=row['route_hits']/int(row['queries'].sum()),
            operations=dict(zip(('read_complex_mac', 'synapse_updates', 'decay_scales',
                                 'pilot_projections', 'resonator_steps'), row['operations'].tolist())),
            field_seconds=row['seconds'],
            digital_max_error=row['digital_max_error']
            if settings[name].rule == 'delta' and (settings[name].routing != 'dense' or branches == 1) else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('practical_wave/results/memory/overwrite.json'))
    parser.add_argument('--episodes', type=int, default=24)
    parser.add_argument('--train-steps', type=int, default=100)
    args = parser.parse_args()
    if min(args.episodes,args.train_steps) < 1:
        parser.error('episodes and train steps must be positive')
    torch.set_num_threads(1)
    rng = np.random.default_rng(111)
    # Warm compilation before timing. Independent digital checks run outside the timer.
    run_episode(np.eye(2), np.eye(2), np.array([1, 2]))
    random_books = {w: [(seed, *(phase_vectors(p) for p in codes(seed,w))) for seed in CODE_SEEDS]
                    for w in (16, 32, 64)}
    learned = [(seed, *train_codes(seed, 16, args.train_steps)) for seed in CODE_SEEDS]
    result = dict(episodes=args.episodes, training_steps=args.train_steps, encoder_seeds=CODE_SEEDS,
                  named_query_counts=['first', 'rewritten', 'untouched'], overwrite={}, routing={})
    for count in PAIR_COUNTS:
        seeds = rng.integers(100_000, 10_000_000, args.episodes)
        eps = [episode(int(seed),count) for seed in seeds]
        row = {}
        for width in (16, 32, 64):
            row[str(width)] = evaluate(eps, random_books[width],
                                       {rule: MemoryConfig(rule=rule) for rule in ('frozen','additive','delta')},1)
        row['learned_16'] = evaluate(eps, learned, {'delta': MemoryConfig()}, 1)
        result['overwrite'][str(count)] = row
        conditions = ('clean', 'noisy_pilot', 'unannounced_switch') if count == 64 else ('clean', 'noisy_pilot')
        for condition in conditions:
            grouped = [episode(int(seed),count,branches=4,condition=condition) for seed in seeds]
            result['routing'][f'{count}_{condition}'] = evaluate(
                grouped, random_books[32],
                {name: MemoryConfig(routing=name)
                 for name in ('dense', 'stateless', 'bistable', 'bistable_full', 'unpumped')},4)
        print(f'{count} associations checked', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(args.output)


if __name__ == '__main__':
    main()
