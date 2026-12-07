"""Two budget curves for held-out phase and delay signatures of a common medium."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import save

SIZES=(32,64,128,256,512)
TRACKS=('equal_adaptive_links','equal_probe_work')
FREQUENCIES=np.array([.54,.83,1.13,1.41])
DELAYS=np.array([8,15,22,29])
ANCHOR=1.93
TICKS=135
T=np.arange(TICKS)
FEATURES=1+len(FREQUENCIES)+len(DELAYS)
CLASSES=len(FREQUENCIES)*len(DELAYS)
SEEDS=range(50300,50312)
REFERENCE=np.arange(14,77,4)
LIMIT=8
TRAIN=384
HOLD=416


def packet(at,freq,phase,width):
    d=T[None,:]-at[:,None]
    return np.exp(-d*d/(2*width**2))*np.cos(d*freq[:,None]+phase[:,None])


def example(seed,n,shift=False,null=False):
    rng=np.random.default_rng(seed)
    y=np.resize(np.arange(CLASSES),n)
    rng.shuffle(y)
    fc,dc=np.divmod(y,len(DELAYS))
    time=rng.uniform(16,71,n) if shift else rng.uniform(30,61,n)
    d=DELAYS[dc]+rng.uniform(-1.7,1.7,n)
    orient=rng.uniform(-np.pi,np.pi,(2,n))
    main=packet(time,np.full(n,ANCHOR),orient[0],3.6)*rng.uniform(.9,1.5,n)[:,None]
    added=packet(time+d,FREQUENCIES[fc]+rng.uniform(-.027,.027,n),orient[1],5.5)
    added*=rng.uniform(.55,1.28,n)[:,None] if shift else rng.uniform(.85,1.14,n)[:,None]
    if null:
        added.fill(0.)
    return main+added+.16*rng.normal(size=(n,TICKS)),y


def kernels(positions,frequency,width):
    delta=T[None,:]-np.asarray(positions)[:,None]
    amp=np.exp(-delta**2/(2*width**2))
    scale=np.maximum(1e-9,np.sqrt(np.sum(amp**2,axis=1)/2))
    return np.cos(frequency*delta)*amp/scale[:,None],np.sin(frequency*delta)*amp/scale[:,None]


def response(tape,pair):
    x,y=pair
    return np.sqrt((tape@x.T)**2+(tape@y.T)**2)


def prepare_bank(size):
    addresses=np.linspace(18,108,size//len(FREQUENCIES))
    anchor=kernels(REFERENCE,ANCHOR,4.0)
    return addresses,anchor,tuple(kernels(addresses,tone,5.8) for tone in FREQUENCIES)


def features(tape,size,track,limit=LIMIT,bank=None):
    addresses,anchor,ports=prepare_bank(size) if bank is None else bank
    width=len(addresses)
    center=REFERENCE[response(tape,anchor).argmax(1)]
    modes=[]
    meter=0
    for ks in ports:
        if track=='equal_adaptive_links':
            observed=response(tape,ks)
            relevant=(addresses[None,:]>=center[:,None]+4)&(addresses[None,:]<=center[:,None]+35)
            observed=np.where(relevant,observed,0.)
            located=observed.argmax(1)
            mode_delay=addresses[located]-center
            peak=observed[np.arange(len(tape)),located]
            meter+=len(tape)*len(addresses)
        else:
            # Spend the same eight local measurements near the coarse
            # timing cue, regardless of the number of available resonators.
            targeted=center[:,None]+np.linspace(4,34,limit)
            slots=np.minimum(width-1,np.maximum(0,np.rint((targeted-addresses[0])/
                       (addresses[1]-addresses[0])).astype(int)))
            # Always count all attempted accesses including a duplicated
            # nearest mode at resolutions that cannot realize both requests.
            real=np.einsum('bt,bkt->bk',tape,ks[0][slots])
            imag=np.einsum('bt,bkt->bk',tape,ks[1][slots])
            observed=np.sqrt(real**2+imag**2)
            located=observed.argmax(1)
            mode_delay=addresses[slots[np.arange(len(tape)),located]]-center
            peak=observed[np.arange(len(tape)),located]
            meter+=len(tape)*limit
        modes.append((peak,mode_delay))
    magnitude=np.column_stack([v for v,_ in modes])
    deltas=np.column_stack([v for _,v in modes])
    take=magnitude.argmax(1)
    delay=deltas[np.arange(len(tape)),take]
    groups=np.exp(-.5*((delay[:,None]-DELAYS[None,:])/2.6)**2)
    ratio=magnitude/np.maximum(np.sum(magnitude,axis=1)[:,None],1e-12)
    return np.column_stack((np.ones(len(tape)),ratio,groups)),magnitude.max(1),meter


def trial(seed,size):
    raw,y=example(seed,TRAIN)
    h,yh=example(seed+230,HOLD,True)
    null,_=example(seed+900,HOLD,True,True)
    calib,_=example(seed+1100,192,False,True)
    output={}
    for track in TRACKS:
        start=perf_counter()
        x,_,count0=features(raw,size,track)
        prediction=np.linalg.solve(x.T@x+.04*np.eye(FEATURES),x.T@np.eye(CLASSES)[y])
        threshold=np.quantile(features(calib,size,track)[1],.975)
        xh,s,c=features(h,size,track)
        out=(xh@prediction).argmax(1)
        out[s<threshold]=-1
        x0,s0,c0=features(null,size,track)
        by_label=[float(np.mean(out[yh==k]==k)) for k in range(CLASSES)]
        output[track]=dict(accuracy=float(np.mean(out==yh)),recovered=sum(r>=.8 for r in by_label),
                           null_acceptance=float(np.mean(s0>=threshold)),class_recall=by_label,
                           trainable_scalars=prediction.size, fixed_resonators=size,
                           target_filter_reads_test=c, target_dot_multiplications_test=2*TICKS*c,
                           reference_filter_reads_test=len(REFERENCE)*len(h),seconds=perf_counter()-start)
    return dict(seed=seed,mode_count=size,tracks=output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    root=Path('results/wave_phase_scale')
    root.mkdir(exist_ok=True,parents=True)
    protocol=dict(seeds=list(SEEDS),sizes=list(SIZES),classes=CLASSES,trained=FEATURES*CLASSES,
                  tracks=list(TRACKS),train_examples=TRAIN,hold_examples=HOLD)
    p=root/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:
        raise ValueError('Existing scale series has a different protocol')
    save(p,protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks=[(s,n,pool.submit(trial,s,n)) for s in SEEDS for n in SIZES if not (root/f'{n}-{s}.json').exists()]
        for s,n,f in tasks:
            row=f.result()
            save(root/f'{n}-{s}.json',row)
            print(s,n,{a:t['recovered'] for a,t in row['tracks'].items()},flush=True)
    summary={}
    for n in SIZES:
        cases=[json.loads((root/f'{n}-{s}.json').read_text()) for s in SEEDS]
        summary[str(n)]={}
        for track in TRACKS:
            summary[str(n)][track]={key:float(np.mean([row['tracks'][track][key] for row in cases]))
                                 for key in ('accuracy','recovered','null_acceptance','trainable_scalars',
                                             'target_filter_reads_test','target_dot_multiplications_test','seconds')}
    save(root/'summary.json',summary)


if __name__=='__main__':
    main()
