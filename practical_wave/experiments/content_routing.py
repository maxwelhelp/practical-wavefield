"""Matched temporal contexts, overwrite protection and lateral inhibition."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from ..core.content import COSTS, ContentConfig, run_content
from .overwrite import codes, phase_vectors

FIRST = np.array([1., -1., 1., -1.])
SECOND = np.array([1., 1., -1., -1.])
PROFILES = np.array([np.r_[FIRST,FIRST], np.r_[FIRST,-FIRST],
                     np.r_[SECOND,SECOND], np.r_[SECOND,-SECOND]])
CONFIGS = {
    'energy': ContentConfig(probe='energy', reader='stateless'),
    'short': ContentConfig(probe='short'),
    'stateless': ContentConfig(reader='stateless'),
    'blend_no_hold': ContentConfig(reader='blend'),
    'bistable': ContentConfig(),
    'dense_sum': ContentConfig(reader='dense'),
    'matched_full': ContentConfig(reader='matched_full'),
    'progressive': ContentConfig(probe='progressive'),
    'protected': ContentConfig(protect=True),
    'protected_local': ContentConfig(protect=True, competition='local'),
    'protected_diffusion': ContentConfig(protect=True, competition='diffusion'),
}
CATEGORIES = ('initial', 'before_confirmation', 'updated', 'untouched')
KEY_WIDTH = 32


def episode(seed, pairs, condition):
    """Identical key in all four contexts; only the temporal prefix disambiguates."""
    rng = np.random.default_rng(seed)
    keys = rng.choice(256, pairs, replace=False)
    current = rng.choice(512, 5*pairs, replace=False).reshape(5,pairs)
    changed = np.zeros((4,pairs),bool)
    for branch in range(4):
        changed[branch,rng.choice(pairs,pairs//4,replace=False)] = True
    rows = []
    challenge = {'clean':.07, 'overlap':.14, 'quiet':.14, 'unannounced':.22}[condition]

    def event(action, branch, slot, value, category=-1, waveform='clear'):
        signal = PROFILES[branch].astype(complex)
        competitor = PROFILES[(branch+(1 if branch%2==0 else -1))%4]
        if waveform == 'mixed':
            signal = .70*signal + .70j*competitor
        if waveform == 'misleading':
            signal = .48*signal + .88j*competitor
        if waveform == 'unobserved':
            signal = np.zeros(8,complex)
        signal *= np.exp(1j*rng.uniform(-np.pi,np.pi))
        if waveform != 'unobserved':
            signal += challenge*(rng.normal(size=8)+1j*rng.normal(size=8))/np.sqrt(2)
            signal *= np.sqrt(8)/np.linalg.norm(signal)
        rows.append((action,keys[slot],value,category,signal,branch))

    for branch,slot in rng.permutation(np.array(list(np.ndindex(4,pairs)))):
        event(1,branch,slot,current[branch,slot])
    for branch in rng.permutation(4):
        for slot in rng.permutation(pairs):
            event(2,branch,slot,current[branch,slot],0)
    for branch in rng.permutation(4):
        for slot in rng.permutation(np.flatnonzero(changed[branch])):
            new_index = len(rows) % pairs
            # Values are disjoint from the initial dictionary. New assignments
            # at different keys may legitimately share a value code.
            current[branch,slot] = current[4,new_index]
            mode = 'clear'
            if condition != 'clean':
                mode = rng.choice(['clear','mixed','misleading'],p=[.2,.7,.1])
            event(1,branch,slot,current[branch,slot],waveform=mode)
            event(2,branch,slot,current[branch,slot],1)
            if mode != 'clear' and rng.random() < .70:
                # Only an actual subsequent write presents the target again.
                event(2,branch,(slot+1)%pairs,current[branch,(slot+1)%pairs],1)
                event(1,branch,slot,current[branch,slot])
    for branch in rng.permutation(4):
        for rank,slot in enumerate(rng.permutation(pairs)):
            mode = 'clear'
            if condition == 'unannounced' and rank < 4:
                mode = 'unobserved'
            elif condition == 'quiet' and rank % 4 in (1,2):
                mode = 'unobserved'
            elif condition != 'clean' and rng.random() < .45:
                mode = 'mixed'
            event(2,branch,slot,current[branch,slot],2 if changed[branch,slot] else 3,mode)
    return tuple(np.asarray(col) for col in zip(*rows))


def digital_reference(waves, keys, values, actions, starts):
    """Independent digital matched filter, register and sparse matrix memory."""
    cross = waves @ PROFILES.conj().T
    normalizer = np.maximum(1e-15, np.sum(abs(waves)**2,axis=1)*8)
    scores = abs(cross)**2/normalizer[:,None]
    bank = np.zeros((4,values.shape[1],keys.shape[1]),complex)
    last_visit = np.zeros(4,int)
    answer = np.zeros_like(values)
    chosen = np.full((len(actions),2),-1,int)
    written = np.full(len(actions),-1,int)
    register = -1
    for i, action in enumerate(actions):
        first, second = np.argsort(-scores[i],kind='stable')[:2]
        strength = scores[i,first]
        sure = strength >= .48 and strength-scores[i,second] >= .16
        if sure:
            register = first
        elif strength < .24 and register >= 0:
            first,second = register,-1
        else:
            if register >= 0 and register != first and scores[i,register] >= .8*scores[i,second]:
                second = register
        if sure:
            second = -1
        chosen[i] = first,second
        tick = starts[i]+8
        if action == 1:
            w = bank[first]
            w *= .9995**(tick-last_visit[first])
            last_visit[first] = tick
            w += .8*np.outer(values[i]-w@keys[i],keys[i].conj())
            written[i] = first
        else:
            branches = [first] if second < 0 else [first,second]
            for branch in branches:
                answer[i] += (.9995**(tick-last_visit[branch])/len(branches))*(bank[branch]@keys[i])
    return answer,written,chosen


def summarize_row(total):
    n = total['counts']
    stats = dict(zip(COSTS,total['cost'].tolist()))
    actions = int(total['writes'])
    return dict(accuracy=dict(zip(CATEGORIES,(total['hits']/n).tolist())),
                choice_accuracy=total['route_hits']/int(n.sum()),
                included_accuracy=total['route_included']/int(n.sum()),
                wrong_bank_writes=int(total['wrong']), committed_writes=int(total['committed']),
                write_attempts=actions, false_extra_reads=int(total['false_extras']),
                counts=dict(zip(CATEGORIES,n.tolist())), measured_configs=total['config'],
                operation_counts=stats, compute_seconds=total['seconds'],
                mean_probe_samples=stats['probe_samples']/(int(n.sum())+actions),
                mean_confirmation_sample_wait=stats['confirmation_sample_wait']/max(1,stats['confirmed']),
                deferred_correct_without_guard=int(total['deferred_correct']),
                deferred_wrong_without_guard=int(total['deferred_wrong']),
                max_digital_difference=total['digital_error'])


def evaluate(num_episodes,pairs,condition):
    settings = dict(CONFIGS)
    if condition == 'overlap':
        settings['time_shuffled_queries'] = ContentConfig()
        for gain in (.12,.36):
            settings[f'protected_diffusion_{gain:.2f}'] = ContentConfig(
                protect=True, competition='diffusion', inhibition_gain=gain)
    totals = {name:dict(counts=np.zeros(4,int),hits=np.zeros(4,int),cost=np.zeros(len(COSTS),int),
                        route_hits=0,route_included=0,wrong=0,committed=0,writes=0,false_extras=0,
                        deferred_correct=0,deferred_wrong=0,
                        config=asdict(config),seconds=0.,digital_error=None)
              for name,config in settings.items()}
    quantiles = {}
    for i in range(num_episodes):
        actions, ids, labels, kind, waves, expected = episode(7191+31*pairs+i,pairs,condition)
        phase_k,phase_v = codes((11,31,59)[i%3],KEY_WIDTH)
        k = phase_vectors(phase_k)[ids]
        book = phase_vectors(phase_v)
        v = np.zeros((len(ids),book.shape[1]),complex)
        writes = actions == 1
        queries = actions == 2
        v[writes] = book[labels[writes]]
        starts = np.arange(len(actions))*8
        order = list(settings)
        np.random.default_rng(13+i).shuffle(order)
        outputs = {}
        write_decisions = {}
        for name in order:
            config = settings[name]
            sensed = waves
            if name == 'time_shuffled_queries':
                rng = np.random.default_rng(i+710)
                permutation = rng.random((queries.sum(),8)).argsort(axis=1)
                sensed = waves.copy()
                sensed[queries] = np.take_along_axis(sensed[queries],permutation,axis=1)
                np.testing.assert_allclose(np.sum(abs(sensed)**2,axis=1),np.sum(abs(waves)**2,axis=1),
                                           rtol=1e-14,atol=1e-14)
            time0 = perf_counter()
            answer,written,routed,_,_,cost = run_content(sensed,PROFILES,k,v,actions,starts=starts,config=config)
            row = totals[name]
            row['seconds'] += perf_counter()-time0
            row['cost'] += cost
            outputs[name] = answer
            write_decisions[name] = written
            decoded = (answer[queries] @ book.conj().T).real.argmax(axis=1)
            good = decoded == labels[queries]
            actual_kind = kind[queries]
            row['counts'] += np.bincount(actual_kind,minlength=4)
            row['hits'] += np.bincount(actual_kind[good],minlength=4)
            route = routed[queries]
            right = expected[queries]
            row['route_hits'] += np.count_nonzero(route[:,0] == right)
            row['route_included'] += np.count_nonzero(np.any(route == right[:,None],axis=1))
            row['false_extras'] += np.count_nonzero((route[:,1] >= 0) & (route[:,1] != right))
            committed = written >= 0
            row['committed'] += np.count_nonzero(committed)
            row['wrong'] += np.count_nonzero(written[committed] != expected[committed])
            row['writes'] += writes.sum()
            if name == 'bistable':
                control, control_w, control_r = digital_reference(waves,k,v,actions,starts)
                np.testing.assert_array_equal(control_w,written)
                np.testing.assert_array_equal(control_r,routed)
                np.testing.assert_allclose(control,answer,atol=2e-12,rtol=1e-10)
                row['digital_error'] = max(row['digital_error'] or 0., float(abs(answer-control).max()))
            quantiles.setdefault(name,[]).append(float(good.mean()))
        np.testing.assert_array_equal(outputs['bistable'],outputs['matched_full'])
        default_right = write_decisions['bistable'] == expected
        for name, config in settings.items():
            if config.protect:
                deferred = writes & (write_decisions[name] < 0)
                totals[name]['deferred_correct'] += np.count_nonzero(deferred & default_right)
                totals[name]['deferred_wrong'] += np.count_nonzero(deferred & ~default_right)
    results = {name:summarize_row(row) for name,row in totals.items()}
    for name,row in results.items():
        row['median_episode_query_accuracy'] = median(quantiles[name])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('practical_wave/results/memory/content_routing.json'))
    parser.add_argument('--episodes',type=int,default=24)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('episodes must be positive')
    run_content(np.ones((2,8)),PROFILES,np.ones((2,1)),np.ones((2,1)),[1,2])
    rows = {}
    for pairs in (16,32):
        for condition in ('clean','overlap','quiet','unannounced'):
            rows[f'{4*pairs}_{condition}'] = evaluate(args.episodes,pairs,condition)
            print(f'{4*pairs} {condition} complete',flush=True)
    result = dict(episodes_per_condition=args.episodes, banks=4, key_width=KEY_WIDTH,
                  value_width=32, bank_complex_coefficients=4*KEY_WIDTH*32,
                  profile_complex_coefficients=4*8,
                  extra_state=dict(resonator_real_amplitudes=4, buffered_write_complex_terms=2*KEY_WIDTH,
                                   buffered_writes=1, buffer_deadline_samples=192),
                  written_value_visible_only_on_write=True, conditions=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(args.output)


if __name__ == '__main__':
    main()
