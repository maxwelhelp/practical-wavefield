"""Exploratory out-of-time audit of growing products on real forecast residuals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import save
from .wave_compositional import Medium, candidate_pairs, candidate_waves
from .wave_data_loop import DATASETS, baseline, load_series
from .wave_external import HORIZONS, block_ci, inputs, scores

MIN_GAIN = .012
RESERVE = 5


def indexes(mask, cap):
    indices=np.flatnonzero(mask)
    if len(indices)>cap:
        return indices[np.linspace(0,len(indices)-1,cap,dtype=int)]
    return indices


def first_order(raw,y,h):
    t=np.arange(len(y))
    entries=[y[np.maximum(0,t-d)] for d in (0,1,3,24,168,24-h,168-h)]
    entries.extend(raw[:,[0,1,2,3]].T)
    entries.extend(raw[:,7:min(raw.shape[1],11)].T)
    return .90*np.tanh(np.column_stack(entries)/1.35)


def linfit(x,y,fit):
    scale=np.maximum(.001,x[fit].std(0))
    center=x[fit].mean(0)
    u=(x-center)/scale
    fitted=u[fit]
    mean=np.mean(y[fit])
    w=np.linalg.solve(fitted.T@fitted+np.eye(fitted.shape[1])*.70,fitted.T@(y[fit]-mean))
    return u@w+mean


def adaptive(raw,target,fit,choose,qualify,physical):
    medium=Medium(raw.shape[1],reserve=RESERVE)
    observed=target[fit]
    validation=target[choose]
    certification=target[qualify]
    fit_errors=np.full_like(observed,observed.mean())
    validation_guess=np.full_like(validation,observed.mean())
    cert_guess=np.full_like(certification,observed.mean())
    examined=0
    for _ in range(RESERVE):
        choices=candidate_pairs(medium,5)
        if not choices:
            break
        pack=np.r_[fit,choose,qualify]
        local,_=medium.forward(raw[pack],physical=physical)
        terms=candidate_waves(local,choices,physical)
        examined+=len(choices)
        mean=terms[:len(fit)].mean(0)
        terms-=mean
        spread=np.maximum(terms[:len(fit)].std(0),1e-5)
        terms/=spread
        ch_start=len(fit)
        test_start=ch_start+len(choose)
        amp=terms[:ch_start].T@(observed-fit_errors)/len(fit)
        predicted=terms[ch_start:test_start]*amp
        old=validation-validation_guess
        potential=np.mean(old[:,None]**2-(old[:,None]-predicted)**2,axis=0)
        selected=None
        # Selection and certification are separate physical-observation periods.
        for i in np.argsort(potential)[-6:][::-1]:
            if potential[i]<MIN_GAIN*np.mean(validation**2):
                break
            missing=certification-cert_guess
            correction=terms[test_start:,i]*amp[i]
            if np.mean(missing**2-(missing-correction)**2)>MIN_GAIN*np.mean(certification**2):
                selected=int(i)
                break
        if selected is None:
            break
        support,parents=choices[selected]
        medium.register(parents,0,support)
        updated=medium.forward(raw[pack],physical=physical)[0][:,raw.shape[1]:]
        predictions=linfit(updated,target[pack],np.arange(len(fit)))
        fit_errors,validation_guess,cert_guess=np.split(predictions,[ch_start,test_start])
    if not medium.ports:
        return np.full(len(raw),observed.mean()),medium,examined
    finished=medium.forward(raw,physical=physical)[0][:,raw.shape[1]:]
    return linfit(finished,target,fit),medium,examined


def evaluate(name,path,out):
    hours,data,valid,_=load_series(path,name)
    n=len(hours)
    end,border,hold=int(.60*n),int(.70*n),int(.80*n)
    raw,history,y,scale=inputs(hours,data,end)
    result={}
    for h in HORIZONS:
        idx=np.arange(n-h)
        valid_pair=valid[:-h]&valid[h:]
        val=(idx>=end)&(idx+h<border)&valid_pair
        cert=(idx>=border)&(idx+h<hold)&valid_pair
        test=(idx>=hold)&valid_pair
        variants=baseline(history,y,h,end,val,valid)
        which,report=variants
        reference=report[which]
        r=y[h:]-reference
        lanes=first_order(raw,y,h)[:-h]
        fit=indexes((idx>=168)&(idx+h<end)&valid_pair,8000)
        choose,qualify=indexes(val,4800),indexes(cert,4800)
        if len(qualify)==0 or len(choose)==0:
            raise ValueError('Insufficient holdout data')
        rows={}
        for model,flag in (('physical_growing',True),('symbolic_growing',False)):
            start=perf_counter()
            update,network,examined=adaptive(lanes,r,fit,choose,qualify,flag)
            forecast=reference+update
            if not network.ports:
                forecast=reference
            rows[model]=dict(**scores(forecast,y[h:],test,scale),tested=examined,
                             formed=len(network.ports),degree=max((len(k.leaves) for k in network.ports),default=0),
                             seconds=perf_counter()-start,gain_ci=block_ci(forecast,reference,y[h:],test))
        pairs=np.array(list(combinations(range(lanes.shape[1]),2)))
        flat=lanes[:,pairs[:,0]]*lanes[:,pairs[:,1]]
        update=linfit(flat,r,fit)
        # Apply the same independent certification discipline to the fixed
        # library. Without certified improvement keep the original forecast.
        old=r[qualify]
        gain=np.mean(old**2-(old-update[qualify])**2)
        corrected=reference+update if gain>MIN_GAIN*np.mean(old**2) else reference
        rows['fixed_quadratic']=dict(**scores(corrected,y[h:],test,scale),tested=len(pairs),
                                    gain_ci=block_ci(corrected,reference,y[h:],test))
        result[str(h)]=dict(reference=which,reference_scores=scores(reference,y[h:],test,scale),
                            test_examples=int(test.sum()),models=rows)
        print(name,h,which,{k:(round(v['rmse'],4),v.get('degree')) for k,v in rows.items()},flush=True)
    save(out/f'{name}.json',result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    root=Path('results/wave_external/compositional_audit')
    root.mkdir(exist_ok=True,parents=True)
    source=Path('results/field_external/data')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        completed=[pool.submit(evaluate,n,source/(n+('.csv' if n=='etth1' else '.zip')),root) for n in DATASETS]
        for future in completed:
            future.result()


if __name__=='__main__':
    main()
