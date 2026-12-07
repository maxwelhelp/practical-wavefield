"""Forecast measured complex RF output, using official held-out captures."""
import argparse
from pathlib import Path
import json
from time import perf_counter

import numpy as np
import torch

from .data import CAPTURES, load
from .model import WARMUP, SmallGRU, WaveField, parameters

SEEDS=(11,31,59)
CASES=((4,2,1),(6,3,1),(8,3,1),(8,4,1),(10,4,2),(12,4,3),(16,4,3))


def memory(x,taps):
    padded = np.pad(x, (taps-1,0))
    return np.lib.stride_tricks.sliding_window_view(padded,taps)[:,::-1]


def polynomial(x,config):
    taps,degree,spread=config
    xlag=memory(x,taps)
    energy=abs(xlag)**2
    features=[xlag]
    for order in range(1,degree+1):
        envelope=energy**order
        features.append(xlag*envelope)
        for d in range(1,spread+1):
            if d<taps:
                features.extend((xlag[:,d:]*envelope[:,:-d],xlag[:,:-d]*envelope[:,d:]))
    return np.ascontiguousarray(np.concatenate(features,axis=1))


def nmse(y,forecast):
    return float(np.mean(abs(y-forecast)**2)/max(float(np.mean(abs(y)**2)),1e-15))


def db(ratio):
    return float(10*np.log10(max(1e-15,ratio)))


def fitted_polynomial(splits, configurations, budget):
    candidates=[]
    for config in configurations:
        train=polynomial(splits['train'][0],config)[WARMUP:]
        if budget and 2*train.shape[1]>budget:
            continue
        predict=polynomial(splits['val'][0],config)[WARMUP:]
        covariance=train.conj().T@train
        rhs=train.conj().T@splits['train'][1][WARMUP:]
        media=(np.diag(covariance).real/len(train)).clip(.01)
        for penalty in (1e-7,1e-5,1e-3):
            w=np.linalg.solve(covariance+np.diag(media*penalty*len(train)),rhs)
            value=nmse(splits['val'][1][WARMUP:],predict@w)
            candidates.append((value,config,penalty,w))
    return min(candidates,key=lambda cand:cand[0])


def forecast(model,x,device,**kwargs):
    model.eval()
    with torch.no_grad():
        values=torch.from_numpy(np.asarray(x,dtype=np.complex64)[None]).to(device)
        return model(values,**kwargs)[0].cpu().numpy()


def fit(model_type,splits,device,seed,steps,directory):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=model_type().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.012 if isinstance(model,WaveField) else .008,
                          weight_decay=1e-4)
    wave,target=splits['train']
    block=WARMUP+104
    columns=np.arange(block)
    x=torch.tensor(wave.astype(np.complex64),device=device)
    y=torch.tensor(target.astype(np.complex64),device=device)
    best=float('inf')
    state=None
    begin=perf_counter()
    for step in range(steps):
        idx=rng.integers(0,len(wave)-block+1,(16,1))+columns
        indices=torch.as_tensor(idx,device=device)
        opt.zero_grad(set_to_none=True)
        z=model(x[indices])[:,WARMUP:]
        target=y[indices][:,WARMUP:]
        objective=(z-target).abs().square().mean()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (step+1)%40==0 or step+1==steps:
            result=forecast(model,splits['val'][0],device)
            score=nmse(splits['val'][1][WARMUP:],result[WARMUP:])
            if score<best:
                best=score
                state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            model.train()
        if step+1 in (steps//2,3*steps//4):
            for criterion in opt.param_groups:
                criterion['lr']*=.45
    model.load_state_dict(state)
    torch.save(state,directory/f'{model_type.__name__}-{seed}.pt')
    return model,best,perf_counter()-begin


def timed(callback, repeat=6):
    response=callback()
    spans=[]
    for _ in range(repeat):
        start=perf_counter()
        callback()
        spans.append(perf_counter()-start)
    return response,float(np.median(spans))


def measure(y,x,output,peak,seconds):
    y,x,output=[a[WARMUP:] for a in (y,x,output)]
    select=abs(x)>=peak
    return dict(test_nmse_db=db(nmse(y,output)),peak_nmse_db=db(nmse(y[select],output[select])),
                test_samples=len(y),peak_samples=int(select.sum()),inference_seconds=seconds)


def evaluate(args):
    if args.steps<1:
        raise ValueError('steps must be positive')
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    splits,source=load(args.capture,args.data)
    folder=args.output/args.capture
    folder.mkdir(parents=True,exist_ok=True)
    peak=np.quantile(abs(splits['train'][0]),.90)
    results={}
    parameter_budget=parameters(WaveField())
    for label,configurations,budget in [('linear',((8,0,0),),None),
                                        ('polynomial_matched',CASES,parameter_budget),
                                        ('polynomial_full',CASES,None)]:
        val,cfg,penalty,w=fitted_polynomial(splits,configurations,budget)
        def predict():
            return polynomial(splits['test'][0],cfg)@w
        result,seconds=timed(predict)
        results[label]=dict(**measure(splits['test'][1],splits['test'][0],result,peak,seconds),
                            val_nmse_db=db(val),parameters=2*len(w),config=cfg,penalty=penalty)
        np.savez_compressed(folder/f'{label}.npz',weights=w,config=cfg)
        print(args.capture,label,results[label]['test_nmse_db'],flush=True)
    for family in (WaveField,) if args.field_only else (WaveField,SmallGRU):
        outcomes=[]
        for seed in args.seeds:
            model,val,elapsed=fit(family,splits,device,seed,args.steps,folder)
            result,seconds=timed(lambda:forecast(model,splits['test'][0],device))
            row=dict(seed=seed,**measure(splits['test'][1],splits['test'][0],result,peak,seconds),
                     val_nmse_db=db(val),parameters=parameters(model),training_seconds=elapsed)
            if family is WaveField:
                for key,opts in [('no_synapses',dict(mute=True)),('no_resonant_memory',dict(instantaneous=True))]:
                    ablated=forecast(model,splits['test'][0],device,**opts)
                    row[key]=db(nmse(splits['test'][1][WARMUP:],ablated[WARMUP:]))
            print(args.capture,family.__name__,seed,row,flush=True)
            outcomes.append(row)
        results[family.__name__]=dict(runs=outcomes,median={
            key:float(np.median([row[key] for row in outcomes])) for key in outcomes[0] if key!='seed'
        })
    protocol=dict(dataset=args.capture,data=source,warmup=WARMUP,device=str(device),
                  torch_threads=args.threads,steps=args.steps,seeds=args.seeds,results=results,
                  task='predict real measured output I/Q from present and past input I/Q',
                  no_test_selection=True)
    path=folder/'summary.json'
    path.write_text(json.dumps(protocol,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',choices=CAPTURES,default=CAPTURES[0])
    parser.add_argument('--data',type=Path,default=Path('practical_wave/data'))
    parser.add_argument('--output',type=Path,default=Path('practical_wave/results'))
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--steps',type=int,default=480)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--field-only',action='store_true',help='omit the GRU comparator')
    parser.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    evaluate(parser.parse_args())


if __name__=='__main__':
    main()
