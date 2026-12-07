"""Spend new candidate evaluations on the most recently acquired ports."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import save
from .wave_compositional import (ADMISSION, CERTIFY, DEPTH, FIT, SELECT, Medium, candidate_pairs,
                                 candidate_waves, create, fit_one, grow, summarize_prediction)


def qualify(candidate, targets, sensors):
    means = candidate[:FIT].mean(0)
    centers = targets[:FIT,sensors].mean(0)
    centered = candidate-means
    scale = np.maximum(np.sqrt(np.mean(centered[:FIT]**2,axis=0)),1e-12)
    z=centered/scale
    values=targets[:,sensors]-centers
    gain=z[:FIT].T@values[:FIT]/FIT
    validation=z[FIT:FIT+SELECT]
    valid_y=values[FIT:FIT+SELECT]
    fit_var=np.maximum(.015,np.mean(values[:FIT]**2,axis=0))
    support=(2*gain*(validation.T@valid_y/SELECT)-np.mean(validation**2,axis=0)[:,None]*gain**2)/fit_var
    keep=set(np.flatnonzero(np.max(support,axis=1)>ADMISSION*.80).tolist())
    for flat in np.argsort(support.ravel())[::-1][:8]:
        i,j=np.unravel_index(flat,support.shape)
        if support[i,j]<ADMISSION:
            break
        truth=values[FIT+SELECT:,j]
        pred=z[FIT+SELECT:,i]*gain[i,j]
        check=np.mean(truth**2-(truth-pred)**2)/fit_var[j]
        if check>=ADMISSION:
            return (i,j),keep
    return None,keep


def lazy(raw,targets,physical):
    clock=perf_counter()
    stop=FIT+SELECT+CERTIFY
    m=Medium(raw.shape[1])
    sensors=list(range(targets.shape[1]))
    shortlist=set()
    work=packets=expensive=0
    try_count=0
    for stage in range(m.reserve):
        catalog=candidate_pairs(m,DEPTH)
        if not catalog or not sensors:
            break
        available,_=m.forward(raw[:stop],physical=physical)
        new_slot=m.width+len(m.ports)-1
        subset=[item for item in catalog if stage==0 or new_slot in item[1] or item[0] in shortlist]
        retries=[subset]
        used={s for s,_ in subset}
        rest=[item for item in catalog if item[0] not in used]
        if rest:
            retries.append(rest)
        proposed=None
        updated=set()
        for number,choices in enumerate(retries):
            if not choices:
                continue
            trials=candidate_waves(available,choices,physical)
            work+=len(choices)
            packets+=trials.size
            expensive+=FIT*len(choices)*len(sensors)+SELECT*len(choices)*len(sensors)
            try_count+=number
            winner,keep=qualify(trials,targets[:stop],sensors)
            updated.update(choices[k][0] for k in keep)
            if winner is not None:
                i,out=winner
                signature,parents=choices[i]
                proposed=(signature,parents,sensors.pop(out))
                break
        if proposed is None:
            break
        leaves,parents,truth=proposed
        m.register(parents,truth,leaves)
        shortlist=updated-{leaves}
    states,ledger=m.forward(raw,physical=physical)
    fitted=np.broadcast_to(targets[:FIT].mean(0),targets.shape).copy()
    for i,slot in enumerate(m.ports):
        values=states[:,m.width+i]
        gain,bias=fit_one(values[:FIT],targets[:FIT,slot.sensor])
        fitted[:,slot.sensor]=gain*values+bias
    return dict(est=fitted,candidate_checks=work,probed_values=packets,score_products=expensive,
                seconds=perf_counter()-clock,rechecks=try_count,
                supports=[p.leaves for p in m.ports],ledger=ledger)


def trial(seed,width):
    raw,y,expected=create(seed,width,'tree' if seed%2 else 'chain','intermediates')
    arms={}
    for physical in (True,False):
        style='physical' if physical else 'symbolic'
        base=grow(raw,y,physical)
        prod=base.pop('construct')
        arms[style+'_repeated']=dict(**summarize_prediction(base.pop('est'),y,expected),
                                     checks=base['total_candidates'],operations=base['score_products'],
                                     seconds=base['elapsed'],supports=[s.leaves for s in prod.ports])
        frontier=lazy(raw,y,physical)
        arms[style+'_incremental']=dict(**summarize_prediction(frontier['est'],y,expected),
                                       checks=frontier['candidate_checks'],operations=frontier['score_products'],
                                       seconds=frontier['seconds'],supports=frontier['supports'],
                                       rechecks=frontier['rechecks'])
    return dict(seed=seed,width=width,arms=arms)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    root=Path('results/wave_compositional/incremental')
    root.mkdir(exist_ok=True,parents=True)
    cases=[(base+i,width) for base,width in ((47500,12),(47600,24),(47700,48)) for i in range(10)]
    save(root/'protocol.json',dict(cases=cases,admission=ADMISSION,depth=DEPTH))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending=[(s,pool.submit(trial,s,w)) for s,w in cases if not (root/f'{s}.json').exists()]
        for s,call in pending:
            rec=call.result()
            save(root/f'{s}.json',rec)
            print(s,{n:(a['checks'],round(a['nmse_deep'],4)) for n,a in rec['arms'].items()},flush=True)
    data=[json.loads((root/f'{s}.json').read_text()) for s,_ in cases]
    out={}
    for width in (12,24,48):
        rows=[r['arms'] for r in data if r['width']==width]
        types={}
        for name in rows[0]:
            trials=[r[name] for r in rows]
            types[name]=dict(**{k:float(np.mean([r[k] for r in trials]))
                                for k in ('checks','operations','seconds','nmse_deep')},
                             recovered=sum(any(len(s)==DEPTH for s in r['supports']) for r in trials),
                             n=len(trials))
        out[str(width)]=types
    save(root/'summary.json',out)


if __name__=='__main__':
    main()
