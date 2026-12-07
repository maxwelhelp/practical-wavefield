"""Held-out transfer of a small active vibration diagnostic."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import SIGNS, save

TICKS = 144
FREQ = np.array([.92, 1.27, 1.61])
T = np.arange(TICKS)
LABELS = 3
SEEDS = range(49900, 49920)
TRAIN = 270
INNER = 210
HOLD = 300
PROBES = 4
PULSE = .72
GAP = .10
ADVANTAGE = .06
WORLDS = ('nominal', 'all_shifts', 'amplitude', 'phase', 'delay', 'frequency', 'noise_only', 'linear')

@dataclass
class Sample:
    response: np.ndarray
    group: np.ndarray


def waveform(delay,frequency,phase,decay):
    t=T[None,:]-delay[:,None]
    return np.exp(-np.maximum(0,t)/decay[:,None])*np.cos(frequency[:,None]*t+phase[:,None])*(t>=0)


def draw(rng,n,mode):
    label=np.resize(np.arange(LABELS),n)
    rng.shuffle(label)
    delay=np.full(n,21)
    phase=rng.uniform(-.18,.18,n)
    strength=rng.uniform(.76,1.22,n)
    delta=rng.uniform(-.027,.027,n)
    noise=.15
    if mode in ('delay','all_shifts','internal'):
        delay=rng.integers(30,54,n) if mode!='internal' else rng.integers(23,43,n)
    if mode in ('amplitude','all_shifts','internal'):
        strength=rng.uniform(.43,1.85,n)
    if mode in ('phase','all_shifts','internal'):
        phase=rng.uniform(-np.pi,np.pi,n)
    if mode in ('frequency','all_shifts'):
        delta=rng.uniform(-.080,.080,n)
    if mode=='all_shifts':
        noise=.21
    causal=waveform(delay,FREQ[label]+delta,phase,rng.uniform(10.,22.,n))*strength[:,None]
    linear_a=2.2*waveform(delay-rng.integers(4,12,n),rng.uniform(.48,1.70,n),
                          rng.uniform(-np.pi,np.pi,n),rng.uniform(14,24,n))
    linear_b=1.7*waveform(delay+rng.integers(-2,9,n),rng.uniform(.55,1.75,n),
                          rng.uniform(-np.pi,np.pi,n),rng.uniform(9,25,n))
    reference=.4*waveform(delay+8,rng.uniform(.3,1.1,n),rng.uniform(-np.pi,np.pi,n),np.full(n,12.))
    if mode in ('noise_only','linear'):
        causal*=0
    if mode=='noise_only':
        linear_a*=0
        linear_b*=0
        reference*=0
    responses=(SIGNS[None,:,0,None]*PULSE*linear_a[:,None,:]
               +SIGNS[None,:,1,None]*PULSE*linear_b[:,None,:]
               +(SIGNS[:,0]*SIGNS[:,1])[None,:,None]*PULSE**2*causal[:,None,:]
               +reference[:,None,:]+noise*rng.normal(size=(n,PROBES,TICKS)))
    return Sample(responses,label)


def contrast(response):
    return np.einsum('r,brt->bt',SIGNS[:,0]*SIGNS[:,1],response)/(4*PULSE**2)


def bank_kernel(shifts,bins,quadrature):
    tap=T[None,:]-np.asarray(shifts)[:,None]
    amp=np.exp(-np.maximum(tap,0)/17.)*(tap>=0)
    carrier=np.asarray(bins)[None,:,None]*tap[:,None,:]
    envelope=amp[:,None,:]
    cosine=np.cos(carrier)*envelope
    sine=np.sin(carrier)*envelope if quadrature else np.zeros_like(cosine)
    scale=np.maximum(1e-12,np.sqrt(np.sum(cosine**2+sine**2,axis=-1)/2))
    return cosine/scale[:,:,None],sine/scale[:,:,None]


PINNED=bank_kernel([21],FREQ,False)
PACKET_DELAYS=(16,22,28,34,40,46,52,58)
COHERENT=bank_kernel(PACKET_DELAYS,FREQ,True)
BROAD=bank_kernel(PACKET_DELAYS,np.array([f+d for f in FREQ for d in (-.055,0.,.055)]),True)
MATCHED=bank_kernel(PACKET_DELAYS,np.array([f+d for f in FREQ for d in (-.055,0.,.055)]),True)


def pool(y,kernel,absolute):
    cos,sin=kernel
    u=y@cos.reshape(-1,TICKS).T
    if absolute:
        v=y@sin.reshape(-1,TICKS).T
        response=np.sqrt(u*u+v*v)
    else:
        response=u
    response=response.reshape(len(y),cos.shape[0],LABELS,-1).max((1,3))
    return response


def describe(sample,name):
    signal=contrast(sample.response)
    if name=='pinned':
        return pool(signal,PINNED,False)
    if name=='quadrature':
        return pool(signal,COHERENT,True)
    if name in ('wave','ordinary_matched'):
        energy=np.linalg.norm(signal,axis=1)
        spectrum=pool(signal,BROAD if name=='wave' else MATCHED,True)
        return spectrum/np.maximum(energy[:,None],1e-6)
    if name=='without_contrast':
        signal=sample.response[:,0]
        return pool(signal,BROAD,True)/np.maximum(1e-6,np.linalg.norm(signal,axis=1))[:,None]
    raise ValueError(name)


def calibration(data,method):
    features=describe(data,method)
    design=np.column_stack((np.ones(len(features)),features))
    desired=np.eye(LABELS)[data.group]
    weights=np.linalg.solve(design.T@design+.025*np.eye(design.shape[1]),design.T@desired)
    return weights


def predict(data,method,weights,reject):
    features=describe(data,method)
    scores=np.column_stack((np.ones(len(features)),features))@weights
    decision=scores.argmax(1)
    # A cheap common rejection gate. Its cutoff sees only the calibration
    # null probes; identical information and pulse energy are used by all arms.
    observed=np.linalg.norm(contrast(data.response),axis=1)/np.sqrt(TICKS)
    decision[observed<reject] = -1
    return decision


def rates(pred,data):
    return dict(accuracy=float(np.mean(pred==data.group)),accepted=float(np.mean(pred>=0)))


def trial(seed):
    rng=np.random.default_rng(seed)
    base=draw(rng,TRAIN,'nominal')
    relevant=draw(rng,INNER,'internal')
    check=draw(rng,INNER,'internal')
    nominal_check=draw(rng,INNER,'nominal')
    noise_check=draw(rng,INNER,'noise_only')
    gate=draw(rng,INNER,'noise_only')
    threshold=float(np.quantile(np.linalg.norm(contrast(gate.response),axis=1)/np.sqrt(TICKS),.985))
    methods=('pinned','quadrature','wave','ordinary_matched','without_contrast')
    weights={m:calibration(base,m) for m in methods}
    pinned_nom=rates(predict(nominal_check,'pinned',weights['pinned'],threshold),nominal_check)['accuracy']
    pinned_shift=rates(predict(relevant,'pinned',weights['pinned'],threshold),relevant)['accuracy']
    pinned_check=rates(predict(check,'pinned',weights['pinned'],threshold),check)['accuracy']
    selected='pinned'
    cost=0
    for label in ('quadrature','wave'):
        variation=rates(predict(relevant,label,weights[label],threshold),relevant)['accuracy']
        durable=rates(predict(check,label,weights[label],threshold),check)['accuracy']
        keep=rates(predict(nominal_check,label,weights[label],threshold),nominal_check)['accuracy']
        false=rates(predict(noise_check,label,weights[label],threshold),noise_check)['accepted']
        if (pinned_nom-pinned_shift > GAP and variation-pinned_shift > ADVANTAGE
                and durable-pinned_check > ADVANTAGE and keep>=pinned_nom-.035 and false<.06):
            selected=label
            cost=1
            break
    outcomes={}
    max_difference=0.
    for case in WORLDS:
        hold=draw(rng,HOLD,case)
        measures={}
        for model in methods:
            start=perf_counter()
            verdict=predict(hold,model,weights[model],threshold)
            measures[model]=dict(**rates(verdict,hold),seconds=perf_counter()-start)
        measures['variation_admitted']=measures[selected].copy()
        max_difference=max(max_difference,float(np.max(np.abs(describe(hold,'wave')-describe(hold,'ordinary_matched')))))
        outcomes[case]=measures
    return dict(seed=seed,chosen=selected,added=cost,baseline_gap=pinned_nom-pinned_shift,results=outcomes,
                matched_difference=max_difference,measured_energy=PROBES*2*PULSE**2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    root=Path('results/wave_vibration_transfer/verified')
    root.mkdir(exist_ok=True,parents=True)
    protocol=dict(seeds=list(SEEDS),probes=PROBES,train=TRAIN,hold=HOLD,shift_gap=GAP,
                  admission_margin=ADVANTAGE,code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    p=root/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:
        raise ValueError('Existing output belongs to a different protocol')
    save(p,protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks=[(s,pool.submit(trial,s)) for s in SEEDS if not (root/f'{s}.json').exists()]
        for seed,future in tasks:
            row=future.result()
            save(root/f'{seed}.json',row)
            print(seed,row['chosen'],row['results']['all_shifts']['variation_admitted']['accuracy'],flush=True)
    rows=[json.loads((root/f'{s}.json').read_text()) for s in SEEDS]
    stats={}
    for case in WORLDS:
        stats[case]={m:{key:float(np.mean([r['results'][case][m][key] for r in rows]))
                       for key in ('accuracy','accepted','seconds')}
                     for m in rows[0]['results'][case]}
    save(root/'summary.json',dict(worlds=stats,starts=len(rows),
                                 selected={m:sum(r['chosen']==m for r in rows) for m in ('pinned','quadrature','wave')},
                                 matched_max_difference=max(r['matched_difference'] for r in rows)))


if __name__=='__main__':
    main()
