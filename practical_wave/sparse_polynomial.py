"""An exactly budgeted complex orthogonal-matching-pursuit GMP baseline."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numba import njit

from .benchmark import WARMUP, db, nmse, polynomial
from .data import CAPTURES, load
from .model import WaveField
from .streaming import FieldRunner


def terms(config):
    taps,degree,spread=config
    rows=[(i,i,0) for i in range(taps)]
    for power in range(1,degree+1):
        rows.extend((i,i,power) for i in range(taps))
        for d in range(1,min(taps,spread+1)):
            rows.extend((i+d,i,power) for i in range(taps-d))
            rows.extend((i,i+d,power) for i in range(taps-d))
    return np.array(rows,dtype=np.int64)


@njit(cache=True)
def stream(x,program,weights):
    y=np.zeros(len(x),np.complex64)
    max_lag=program[:,:2].max()+1
    degree=program[:,2].max()
    power=np.empty((max_lag,degree+1),dtype=np.float32)
    lag=np.empty(max_lag,dtype=np.complex64)
    for t in range(len(x)):
        for k in range(max_lag):
            z=x[t-k] if t>=k else 0j
            lag[k]=z
            power[k,0]=1.
            energy=z.real*z.real+z.imag*z.imag
            for order in range(1,degree+1):
                power[k,order]=power[k,order-1]*energy
        value=0j
        for i in range(len(program)):
            signal,envelope,d=program[i]
            value+=weights[i]*lag[signal]*power[envelope,d]
        y[t]=value
    return y


def statistics(x,y,config,ids):
    gram=np.zeros((len(ids),len(ids)),complex)
    rhs=np.zeros(len(ids),complex)
    target=0.
    for i in range(WARMUP,len(x),4096):
        j=min(i+4096,len(x))
        design=polynomial(x[i-WARMUP:j],config)[WARMUP:][:,ids]
        yy=y[i:j]
        gram+=design.conj().T@design
        rhs+=design.conj().T@yy
        target+=float(np.vdot(yy,yy).real)
    return gram,rhs,target


def sparse_path(train,val,maximum):
    gx,bx,_=train
    gv,bv,norm=val
    scale=np.sqrt(gx.diagonal().real.clip(1e-14))
    a=gx/scale[:,None]/scale[None,:]
    b=bx/scale
    active=[]
    residual=b.copy()
    solutions=[]
    for _ in range(min(maximum,len(scale))):
        choice=np.abs(residual)
        choice[active]=-1
        active.append(int(np.argmax(choice)))
        pos=np.asarray(active)
        c=np.linalg.solve(a[np.ix_(pos,pos)]+1e-7*np.eye(len(pos)),b[pos])
        residual=b-a[:,pos]@c
        w=c/scale[pos]
        error=float(np.real(norm-2*np.vdot(w,bv[pos])+np.vdot(w, gv[np.ix_(pos,pos)]@w)))
        solutions.append((error/max(norm,1e-15),pos,w))
    return solutions


def evaluate(cap,data,output):
    folder=output/cap
    signals,_=load(cap,data)
    with np.load(folder/'polynomial_full.npz') as f:
        library=tuple(int(k) for k in f['config'])
        seed=f['weights']
    full=len(seed)
    # Full dense covariance is affordable on the 200 MHz captures. On the
    # longest capture, pre-screen by training fit before constructing it.
    if len(signals['train'][0])>100_000:
        scale=np.zeros(full)
        x=signals['train'][0]
        for i in range(WARMUP,len(x),4096):
            quad=polynomial(x[i-WARMUP:i+4096],library)[WARMUP:]
            scale+=np.sum(abs(quad)**2,axis=0)
        ids=np.sort(np.argsort(abs(seed)*np.sqrt(scale))[-160:])
    else:
        ids=np.arange(full)
    train=statistics(*signals['train'],library,ids)
    valid=statistics(*signals['val'],library,ids)
    compressed=json.loads((folder/'compressed.json').read_text())
    budgets=sorted(set((64,124,compressed['effective_parameters'])))
    path=sparse_path(train,valid,max(budgets)//2)
    wave,target=signals['test']
    model=WaveField()
    model.load_state_dict(torch.load(folder/'compressed.pt',map_location='cpu',weights_only=True))
    runner=FieldRunner(model)
    def field():
        runner.reset()
        return runner.run(wave)
    field_loss=db(nmse(target[WARMUP:],field()[WARMUP:]))
    x=np.ascontiguousarray(wave,np.complex64)
    description=terms(library)
    result={}
    for budget in budgets:
        val,pos,w=min(path[:budget//2],key=lambda row:row[0])
        code=np.ascontiguousarray(description[ids[pos]])
        g=np.ascontiguousarray(w,np.complex64)
        estimate=stream(x,code,g)
        oracle=polynomial(wave[:512],library)[:,ids[pos]]@w
        np.testing.assert_allclose(estimate[:512],oracle,atol=3e-4,rtol=1e-5)
        durations=[[],[]]
        order=np.random.default_rng(339)
        for _ in range(24):
            for method in order.permutation(2):
                t=perf_counter()
                field() if method else stream(x,code,g)
                durations[method].append(perf_counter()-t)
        result[str(budget)]=dict(active_real=2*len(pos),val_db=db(val),
            test_db=db(nmse(target[WARMUP:],estimate[WARMUP:])),
            seconds=float(np.median(durations[0])),field_seconds=float(np.median(durations[1])),
            speedup_field=float(np.median(np.array(durations[0])/durations[1])))
        np.savez_compressed(folder/f'sparse_{budget}.npz', terms=code, weights=w)
    report=dict(library=library,candidate_terms=len(ids),original_terms=full,field_nmse_db=field_loss,
                field_effective=compressed['effective_parameters'],results=result)
    (folder/'sparse_control.json').write_text(json.dumps(report,indent=2)+'\n')
    print(cap,json.dumps(report),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',choices=CAPTURES,required=True)
    parser.add_argument('--data',type=Path,default=Path('practical_wave/data'))
    parser.add_argument('--output',type=Path,default=Path('practical_wave/results'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.capture,args.data,args.output)


if __name__=='__main__':
    main()
