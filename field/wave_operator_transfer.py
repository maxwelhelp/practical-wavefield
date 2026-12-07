"""Compose learned delay and phase operators and transfer to unseen programs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .active_wave import save

LENGTH=144
CLOCK=np.arange(LENGTH)
SEEDS=range(50700,50716)
PRIMITIVES=8
TRAIN_PROBES=6
PROGRAMS=24


@dataclass(frozen=True)
class Port:
    lag:int
    mod:int
    phase:float

    def emit(self,wave):
        output=np.zeros_like(wave)
        taper=np.exp(1j*(2*np.pi*self.mod*CLOCK/LENGTH+self.phase))
        if self.lag==0:
            return wave*taper
        if self.lag<LENGTH:
            output[...,self.lag:]=wave[...,:-self.lag]*taper[self.lag:]
        return output

    def followed_by(self,other,ordered=True):
        transport=-2*np.pi*self.mod*other.lag/LENGTH if ordered else 0.
        return Port(self.lag+other.lag,self.mod+other.mod,self.phase+other.phase+transport)


def make_sources(rng,n,held=False):
    center=rng.uniform(19,49,n) if held else rng.uniform(32,36,n)
    phase=rng.uniform(-np.pi,np.pi,n)
    freq=rng.uniform(.15,.9,n) if held else rng.uniform(.40,.56,n)
    amp=rng.uniform(.47,1.42,n) if held else rng.uniform(.87,1.14,n)
    time=CLOCK[None,:]-center[:,None]
    width=rng.uniform(4.,8.7,n) if held else rng.uniform(6.,8.,n)
    return amp[:,None]*np.exp(-.5*(time/width[:,None])**2+1j*(freq[:,None]*time+phase[:,None]))


def infer(source,observed):
    best=None
    for lag in range(8):
        for mod in range(-4,5):
            trial=Port(lag,mod,0.).emit(source)
            moment=np.vdot(trial,observed)
            loss=np.sum(abs(observed)**2+abs(trial)**2)-2*abs(moment)
            if best is None or loss<best[0]:
                best=(loss,Port(lag,mod,float(np.angle(moment))))
    return best[1]


def chain(operations,wave):
    for stage in operations:
        wave=stage.emit(wave)
    return wave


def folded(operations,ordered=True):
    root=Port(0,0,0.)
    for operation in operations:
        root=root.followed_by(operation,ordered=ordered)
    return root


def test(seed):
    rng=np.random.default_rng(seed)
    plant=[Port(int(rng.integers(1,8)),int(rng.integers(-4,5)),float(rng.uniform(-1.1,1.1)))
           for _ in range(PRIMITIVES)]
    fitted=[]
    for local in plant:
        source=make_sources(rng,TRAIN_PROBES)
        sensing=local.emit(source)+.045*(rng.normal(size=source.shape)+1j*rng.normal(size=source.shape))
        fitted.append(infer(source,sensing))
    counts={}
    for depth in (3,4,5):
        cases=[]
        for _ in range(PROGRAMS):
            order=rng.choice(PRIMITIVES,depth,replace=False)
            source=make_sources(rng,16,held=True)
            truth=chain([plant[i] for i in order],source)
            reference=np.mean(abs(truth)**2)
            known=[fitted[i] for i in order]
            orderless=folded(known,False).emit(source)
            composition=folded(known).emit(source)
            ordinary=chain(known,source)
            reversed_path=folded(known[::-1]).emit(source)
            errors={k:float(np.mean(abs(x-truth)**2)/reference)
                    for k,x in (('field_macro',composition),('ordinary_sequence',ordinary),
                                ('without_order_phase',orderless),('wrong_order',reversed_path))}
            cases.append(dict(order=order.tolist(),errors=errors,
                              max_digital_difference=float(np.max(abs(composition-ordinary)))))
        counts[str(depth)]=cases
    return dict(seed=seed,learned=[p.__dict__ for p in fitted],fit_probes=TRAIN_PROBES*PRIMITIVES,depth=counts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    root=Path('results/wave_operator_transfer')
    root.mkdir(exist_ok=True,parents=True)
    save(root/'protocol.json',dict(seeds=list(SEEDS),fit_probes=TRAIN_PROBES*PRIMITIVES,programs=PROGRAMS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        todo=[(seed,pool.submit(test,seed)) for seed in SEEDS if not (root/f'{seed}.json').exists()]
        for seed,job in todo:
            row=job.result()
            save(root/f'{seed}.json',row)
            print(seed,round(np.mean([x['errors']['field_macro'] for x in row['depth']['5']]),5),flush=True)
    rows=[json.loads((root/f'{seed}.json').read_text()) for seed in SEEDS]
    summary={}
    for depth in ('3','4','5'):
        cases=[x for row in rows for x in row['depth'][depth]]
        summary[depth]=dict(no_program_training=True,programs=len(cases),
                            errors={k:float(np.mean([c['errors'][k] for c in cases])) for k in cases[0]['errors']},
                            max_difference=max(r['max_digital_difference'] for r in cases))
    save(root/'summary.json',summary)


if __name__=='__main__':
    main()
