"""Matched optimizers, product regression and out-of-class false births."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import beta

from .active_wave import save
from .echo_live import OBSERVED, wave_data
from .wave_echo_fast import backprop_gradient
from .wave_echo_growth import (ADDRESS, BATCH, DECAY, GAIN, OBS_NOISE, OLD_LIMIT, PHASES, UPDATES,
                              construction, eligible, gains, local_error, scores, with_slot)

MATCH=range(85100,85112)
NULL=range(87500,87560)
MISMATCH=range(87700,87724)


def interval(n,total):
    return [float(beta.ppf(.025,n,total-n+1)) if n else 0.,
            float(beta.ppf(.975,n+1,total-n)) if n<total else 1.]


def optimize(initial,model,samples,method):
    w=initial.copy()
    m,v=np.zeros_like(w),np.zeros_like(w)
    for i,(x,y) in enumerate(samples,1):
        if len(w)==5:
            x,y=with_slot(x),with_slot(y)
        if method=='echo':
            g=model.gradient(x,y,w,DECAY,OBSERVED)
        else:
            g=backprop_gradient(model,x,y,w,DECAY,OBSERVED)
        m=.90*m+.10*g
        v=.97*v+.03*g*g
        w=np.clip(w-.034*(m/(1-.90**i))/(np.sqrt(v/(1-.97**i))+1e-8),0.,1.2)
    return w


def plant(seed,bank,count,mode,carrier,w,condition):
    r=np.random.default_rng(np.random.SeedSequence([seed,bank]))
    x=wave_data(r,count,condition)
    y=carrier.emit(with_slot(x) if len(w)==5 else x,w,DECAY)[:,:,:7]
    if mode=='kerr':
        z=y[:,0]+1j*y[:,1]
        z[:,:3]*=np.exp(-.78j*abs(z[:,:3])**2)
        y=np.stack((z.real,z.imag),axis=1)
    elif mode=='quartic':
        # Flow of H=.75*q0*q1*q2*p6, exact because these four coordinates
        # are mutually commuting. The matching conjugate roles update too.
        a,b,c,p=(y[:,0,0].copy(),y[:,0,1].copy(),y[:,0,2].copy(),y[:,1,6].copy())
        y[:,1,0]-=.75*b*c*p
        y[:,1,1]-=.75*a*c*p
        y[:,1,2]-=.75*a*b*p
        y[:,0,6]+=.75*a*b*c
    return x,y+OBS_NOISE*r.normal(size=y.shape)


def choice_score(b):
    return min(b[k] for k in PHASES[1:]) if b['familiar']>=-OLD_LIMIT else -np.inf


def flow_arm(parent,initial,train,valid,hold,f,method):
    start=perf_counter()
    fixed=optimize(initial,parent,train,method)
    valid_fixed,held_fixed=scores(parent,fixed,valid),scores(parent,fixed,hold)
    rows=[]
    for route in ADDRESS:
        model=construction(f,route)
        w=optimize(np.r_[initial,.15],model,train,method)
        rows.append((route,model,w,gains(valid_fixed,scores(model,w,valid))))
    route,model,w,inner=max(rows,key=lambda row:choice_score(row[-1]))
    after=scores(model,w,hold)
    kept=gains(held_fixed,after)
    muted=gains(scores(model,np.r_[w[:-1],0.],hold),after)
    return dict(selected=route,born=eligible(inner) and eligible(kept)
                and min(muted[k] for k in PHASES[1:])>=GAIN,
                held_gain=kept, held_mse=after, fixed_mse=held_fixed, seconds=perf_counter()-start,
                weights=w.tolist())


def features(x,route):
    z=x[:,0]+1j*x[:,1]
    i,j,sign=route
    p=z[:,i]*(z[:,j] if sign>0 else z[:,j].conj())
    # Candidate group includes parent envelopes and real/imaginary components
    # of the lowest-order reciprocal products.
    products=np.column_stack((p,p*z[:,i].conj(),p*z[:,j].conj(),p*z[:,j]))
    return np.column_stack((products.real,products.imag))


def product_arm(parent,initial,train,valid,hold):
    start=perf_counter()
    fixed=optimize(initial,parent,train,'echo')
    x=np.concatenate([x for x,_ in train])
    y=np.concatenate([y for _,y in train])
    residual=(y-parent.emit(x,fixed,DECAY))[:,:,OBSERVED].reshape(len(x),-1)
    val_fixed,hold_fixed=scores(parent,fixed,valid),scores(parent,fixed,hold)
    def eval_at(model,route,parts):
        losses={}
        for name,(source,target) in parts.items():
            guess=parent.emit(source,fixed,DECAY)
            guess[:,:,OBSERVED]+=(features(source,route)@model).reshape(len(source),2,len(OBSERVED))
            losses[name]=local_error(target,guess)
        return losses
    rows=[]
    for route in ADDRESS:
        bank=features(x,route)
        w=np.linalg.solve(bank.T@bank+.08*np.eye(bank.shape[1]),bank.T@residual)
        rows.append((route,w,gains(val_fixed,eval_at(w,route,valid))))
    route,w,inner=max(rows,key=lambda row:choice_score(row[-1]))
    after=eval_at(w,route,hold)
    gain=gains(hold_fixed,after)
    return dict(selected=route,born=eligible(inner) and eligible(gain),held_mse=after,
                held_gain=gain,fixed_mse=hold_fixed,seconds=perf_counter()-start)


def work(item):
    seed,mode=item
    r=np.random.default_rng(seed)
    freq=r.uniform(.37,.87,7)
    truth=r.uniform(.57,.88,4)
    route=ADDRESS[r.integers(len(ADDRESS))]
    guided=mode=='matched'
    target=construction(freq,route if guided else None)
    w=np.r_[truth,r.uniform(.64,.94)] if guided else truth
    compact=construction(freq)
    origin=[plant(seed,1000+i,BATCH,'null',compact,truth,'familiar') for i in range(UPDATES)]
    initial=optimize(r.uniform(.36,.59,4),compact,origin,'echo')
    train=[plant(seed,2000+i,BATCH,mode,target,w,'familiar') for i in range(UPDATES)]
    valid={p:plant(seed,3300+i,256,mode,target,w,p) for i,p in enumerate(PHASES)}
    hold={p:plant(seed,4600+i,384,mode,target,w,p) for i,p in enumerate(PHASES)}
    models={'echo':flow_arm(compact,initial,train,valid,hold,freq,'echo')}
    if guided:
        models['bptt']=flow_arm(compact,initial,train,valid,hold,freq,'bptt')
        models['products']=product_arm(compact,initial,train,valid,hold)
    for row in models.values():
        row['correct']=bool(guided and row['selected']==route and row['born'])
    return dict(seed=seed,world=mode,truth=route if guided else None,models=models)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/wave_echo_live/growth_audit'))
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    jobs=[(s,'matched') for s in MATCH]+[(s,'null') for s in NULL]+[
        (s,'kerr' if s%2==0 else 'quartic') for s in MISMATCH]
    save(args.output/'protocol.json',dict(jobs=jobs,gain=GAIN,old_margin=OLD_LIMIT,addresses=ADDRESS,
                                         training_probes=BATCH*UPDATES,comparison='same input data',
                                         interval='two-sided exact Clopper–Pearson 95%'))
    rows=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(work,jobs,chunksize=1):
            rows.append(row)
            save(args.output/f'{row["seed"]}.json',row)
            print(row['seed'],row['world'],[(m,v['born']) for m,v in row['models'].items()],flush=True)
    table={}
    for mode in ('matched','null','kerr','quartic'):
        group=[r['models'] for r in rows if r['world']==mode]
        table[mode]={}
        for name in group[0]:
            values=[run[name] for run in group]
            born=sum(int(v['born']) for v in values)
            correct=sum(int(v['correct']) for v in values)
            table[mode][name]=dict(born=born,n=len(values),correct=correct,
                 interval=interval(born,len(values)),median_gain=float(np.median([r['held_gain']['combined'] for r in values])),
                 seconds=float(np.median([r['seconds'] for r in values])))
    save(args.output/'summary.json',dict(table=table,rows=rows))


if __name__=='__main__':
    main()
