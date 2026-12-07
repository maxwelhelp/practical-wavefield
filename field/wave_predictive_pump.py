"""Compare allocating equal total pump by predictive usefulness or amplitude."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_endogenous_growth import (ROOTS, add, dynamics, fork_error, information, initialize, local_pairs, prepared)

SEEDS=range(49600,49608)
METHODS=('uniform','amplitude','predictive')
PERIODS=24
SPAN=96


def trial(seed,method):
    rng=np.random.default_rng(seed)
    field=initialize(rng)
    for stage in range(12):
        offers=local_pairs(field)
        j=int(rng.integers(len(offers)))
        add(field,(*offers[j],0.,0.,0.),stage,rng)
    root_energy=field.initial+3450.
    graph=prepared(field)
    i,j,k=np.array([(e.i,e.j,e.k) for e in field.edges]).T
    time=[]
    utility=np.ones(len(field.z))
    coeff=np.zeros(len(i),complex)
    for block in range(PERIODS):
        old=np.empty((SPAN,len(field.z)),complex)
        actual=np.empty_like(old)
        predicted=np.empty_like(old)
        field.utility[:len(utility)]=utility
        for tick in range(SPAN):
            wave=field.z
            expected=wave*np.exp(1j*field.freq-field.damping)
            np.add.at(expected,k,coeff*(wave[i]*wave[j]))
            old[tick]=wave
            predicted[tick]=expected
            field.z=dynamics(field,graph,rng)
            actual[tick]=field.z
        feature=old[:,i]*old[:,j]
        e=actual-predicted
        e_low=e[:48,k]
        train=feature[:48]
        coeff+=.20*np.sum(train.conj()*e_low,0)/(np.sum(abs(train)**2,0)+.035)
        if method=='amplitude':
            mass=np.mean(abs(actual)**2,0)
            weight=.12+mass/np.maximum(1e-9,np.mean(mass))
        elif method=='predictive':
            held=e[48:,k]
            removing=coeff*feature[48:]
            reward=np.mean(abs(held+removing)**2-abs(held)**2,0)
            denom=np.maximum(1e-8,np.mean(abs(actual[48:,k])**2,0))
            earned=np.maximum(0,reward/denom)
            indicator=np.zeros_like(utility)
            for where in (i,j,k):
                np.add.at(indicator,where,earned/3)
            weight=.12+indicator/max(.015,float(indicator.mean()))
        else:
            weight=np.ones_like(utility)
        target=np.minimum(5.,weight/weight.mean())
        utility=.82*utility+.18*target
        if block%4==3:
            observed=np.mean(abs(actual[:, :ROOTS]-predicted[:,:ROOTS])**2)
            total=np.mean(abs(actual[:,:ROOTS])**2)
            modes_held=sum(min(fork_error(field,port,.38),fork_error(field,port,-.38))>.008
                           for port in range(ROOTS,len(field.z)))
            time.append(dict(tick=(block+1)*SPAN,bits=information(actual),
                             relative_error=float(observed/max(total,1e-12)),retained=modes_held,
                             energy=float(np.sum(abs(field.z)**2))))
    return dict(seed=seed,method=method,history=time,pump=3450.-field.remaining,
                ledger=float(abs(root_energy-field.remaining-field.heat-np.sum(abs(field.z)**2))),
                final_weights=utility.tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    root=Path('results/wave_endogenous_growth/pump_policy')
    root.mkdir(exist_ok=True,parents=True)
    save(root/'protocol.json',dict(seeds=list(SEEDS),methods=METHODS,ticks=PERIODS*SPAN))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(s,m,pool.submit(trial,s,m)) for s in SEEDS for m in METHODS if not (root/f'{s}-{m}.json').exists()]
        for s,m,job in jobs:
            row=job.result()
            save(root/f'{s}-{m}.json',row)
            print(s,m,row['history'][-1],flush=True)
    result={}
    for m in METHODS:
        rows=[json.loads((root/f'{s}-{m}.json').read_text()) for s in SEEDS]
        result[m]=dict(n=len(rows),region={k:float(np.mean([v['history'][-1][k] for v in rows]))
                          for k in rows[0]['history'][-1]},
                       max_ledger=max(v['ledger'] for v in rows),
                       mean_pump=float(np.mean([v['pump'] for v in rows])))
    save(root/'summary.json',result)


if __name__=='__main__':
    main()
