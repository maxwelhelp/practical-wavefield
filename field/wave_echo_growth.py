"""Blind single-slot structural admission after fixed-size echo training."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from .active_wave import save
from .echo_live import OBSERVED, wave_data
from .wave_echo import TRIADS, operators
from .wave_echo_fast import FastField

ADDRESS = [(i,j,sign) for i,j in combinations((0,1,2),2) for sign in (1,-1)]
DECAY = .20
OBS_NOISE = .027
GAIN = .10
OLD_LIMIT = .02
UPDATES = 48
BATCH = 72
PHASES = ('familiar','phase','amplitude','combined')


def construction(frequency, route=None):
    if route is None:
        return FastField(frequency,operators(TRIADS))
    i,j,sign=route
    plan=operators((*TRIADS,(i,j,7)))
    # Difference-frequency branch conjugates the second source quadrature.
    plan=[(g,c,s*sign if g==4 and c[1][0]==1 else s) for g,c,s in plan]
    return FastField(np.r_[frequency,frequency[i]+sign*frequency[j]],plan)


def with_slot(x):
    return np.pad(x, ((0,0),(0,0),(0,1)))


def local_error(y,pred):
    return float(np.mean((y[:,:,OBSERVED]-pred[:,:,OBSERVED])**2))


def packet(seed, bank, n, carrier, truth, condition, background):
    rng=np.random.default_rng(np.random.SeedSequence([seed,bank]))
    x=wave_data(rng,n,condition)
    planted=carrier.emit(with_slot(x) if len(truth)==5 else x,truth,DECAY)[:,:,:7]
    noisy=planted+background*rng.normal(size=planted.shape)
    return x,noisy


def fit(initial,model,samples):
    gain=initial.copy()
    first=np.zeros_like(gain)
    second=np.zeros_like(gain)
    for t,(x,y) in enumerate(samples,1):
        if len(gain)==5:
            x,y=with_slot(x),with_slot(y)
        delta=model.gradient(x,y,gain,DECAY,OBSERVED)
        first=.90*first+.10*delta
        second=.97*second+.03*delta**2
        gain=np.clip(gain-.034*(first/(1-.90**t))/(np.sqrt(second/(1-.97**t))+1e-8),0.,1.2)
    return gain


def scores(model,gain,observations):
    return {name:local_error(y,model.emit(with_slot(x) if len(gain)==5 else x,gain,DECAY))
            for name,(x,y) in observations.items()}


def gains(base,candidate):
    return {key:1-candidate[key]/max(1e-12,base[key]) for key in PHASES}


def eligible(benefit):
    return benefit['familiar']>=-OLD_LIMIT and min(benefit[key] for key in PHASES[1:])>=GAIN


def experiment(seed,guide):
    rng=np.random.default_rng(seed)
    f=rng.uniform(.37,.87,7)
    old_truth=rng.uniform(.57,.88,4)
    route=ADDRESS[rng.integers(len(ADDRESS))]
    emitter=construction(f,route if guide else None)
    truth=np.r_[old_truth,rng.uniform(.64,.94)] if guide else old_truth
    parent=construction(f)
    start=rng.uniform(.36,.59,4)
    # Let the compact ancestor first learn on the field it already knows.
    origin=[packet(seed,1000+i,BATCH,parent,old_truth,'familiar',OBS_NOISE) for i in range(UPDATES)]
    initial=fit(start,parent,origin)
    new_train=[packet(seed,2000+i,BATCH,emitter,truth,'familiar',OBS_NOISE) for i in range(UPDATES)]
    valid={p:packet(seed,3300+i,256,emitter,truth,p,OBS_NOISE) for i,p in enumerate(PHASES)}
    hold={p:packet(seed,4600+i,384,emitter,truth,p,OBS_NOISE) for i,p in enumerate(PHASES)}
    fixed=fit(initial,parent,new_train)
    val_fixed,hold_fixed=scores(parent,fixed,valid),scores(parent,fixed,hold)
    candidates=[]
    for proposal in ADDRESS:
        model=construction(f,proposal)
        trained=fit(np.r_[initial,.15],model,new_train)
        val_gain=gains(val_fixed,scores(model,trained,valid))
        candidates.append((proposal,model,trained,val_gain))
    def score(row):
        b=row[3]
        return min(b[k] for k in PHASES[1:]) if b['familiar']>=-OLD_LIMIT else -np.inf
    chosen=max(candidates,key=score)
    proposal,model,trained,val_gain=chosen
    hold_error=scores(model,trained,hold)
    closed_gain=gains(hold_fixed,hold_error)
    muted=trained.copy()
    muted[-1]=0.
    affected=gains(scores(model,muted,hold),hold_error)
    passed=eligible(val_gain) and eligible(closed_gain) and min(affected[k] for k in PHASES[1:])>=GAIN
    return dict(seed=seed, hidden=route if guide else None, selected=proposal, correct=bool(guide and proposal==route),
                born=bool(passed), closed_gain=closed_gain, validation_gain=val_gain, ablation_gain=affected,
                closed_fixed=hold_fixed, closed_candidate=hold_error,
                candidates=[{'address':c[0],'validation_gain':c[3]} for c in candidates])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/wave_echo_live/growth'))
    parser.add_argument('--starts',type=int,default=12)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    seeds=range(85100,85100+args.starts)
    save(args.output/'protocol.json',dict(seeds=list(seeds), candidates=ADDRESS, gain=GAIN,
                                         old_margin=OLD_LIMIT, updates=UPDATES, conditions=PHASES))
    rows=[[],[]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j in (0,1):
            cases=pool.map(experiment,seeds,[bool(j)]*len(seeds))
            for row in cases:
                rows[j].append(row)
                save(args.output/f'{row["seed"]}-{j}.json',row)
                print(row['seed'],j,row['selected'],row['correct'],row['born'],
                      round(row['closed_gain']['combined'],3),flush=True)
    summary=dict(plant_births=sum(r['born'] for r in rows[1]),
                 null_births=sum(r['born'] for r in rows[0]),
                 true_births=sum(r['born'] and r['correct'] for r in rows[1]),
                 candidate_budget=len(ADDRESS), cohorts=rows)
    save(args.output/'summary.json',summary)


if __name__=='__main__':
    main()
