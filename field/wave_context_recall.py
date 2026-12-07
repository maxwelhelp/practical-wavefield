"""Recall conflicting learned responses from local feedback without a task cue."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_compositional import Medium
from .wave_stream_growth import (BLOCK, PORTS, RESERVE, WIDTH, Stream, anatomy,
                                 discover, drive, observe)

PROBE = 16
ARMS = ('physical_recall','symbolic_recall','shared')
CUES = (np.array([1.,0.]), np.array([-1.,0.]))


def pick(stream, wave, witness):
    """Use only observed local responses from a short prefix."""
    available = max(1,len(stream.carriers))
    scores=[]
    for bank in range(available):
        forecasts = stream.predict(wave,bank)
        error = np.mean((forecasts-witness)**2)/max(float(np.mean(witness**2)),1e-12)
        scores.append(error)
    selected=int(np.argmin(scores))
    return selected,scores[selected]


def evaluate(seed,mode):
    random = np.random.default_rng(seed)
    world=anatomy(seed+20)
    _,_,order,_ = world
    deep=int(np.flatnonzero(order==PORTS-1)[0])
    sequence=[]
    for condition, length in [(0,12),(1,12)]:
        sequence.extend([condition]*length)
    # Switches happen at irregular times and aren't passed to the learner.
    for index in range(12):
        length=int(random.integers(3,7))
        sequence.extend([index%2]*length)
    stream=Stream(Medium(WIDTH,reserve=RESERVE),mode!='shared',mode!='symbolic_recall')
    recall_count=0
    readings=[]
    for block,task in enumerate(sequence):
        raw=drive(random,BLOCK)
        y=observe(world,raw,task)+random.normal(0,.009,(BLOCK,PORTS))
        local_port,_=stream.medium.forward(raw[:PROBE],physical=stream.physical)
        bank,error=pick(stream,local_port,y[:PROBE])
        if stream.addressed and len(stream.carriers)==1 and len(stream.medium.ports)>=4 and error>1.20:
            bank=1
        if mode=='shared':
            bank=0
        live,_=stream.medium.forward(raw[PROBE:],physical=stream.physical)
        pred=stream.predict(live,bank)
        score=float(np.mean((pred[:,deep]-y[PROBE:,deep])**2)/
                    max(np.mean(y[PROBE:,deep]**2),1e-12))
        if block>=24:
            recall_count+=int(score<.20)
        # After issuing the forecasts, update from the labeled local outputs.
        # The 16 comparison packets are not reused as training examples.
        discover(stream,raw[PROBE:],y[PROBE:],CUES[bank],(block+1)*BLOCK)
        readings.append(dict(index=block,task=int(task),bank=bank,loss=score,
                             probes=PROBE if mode!='shared' else 0))
    held=[]
    for task in (0,1):
        x=drive(random,400)
        y=observe(world,x,task)
        lanes,_=stream.medium.forward(x,physical=stream.physical)
        bank,error=pick(stream,lanes[:PROBE],y[:PROBE]) if mode!='shared' else (0,0.)
        pred=stream.predict(lanes[PROBE:],bank)[:,deep]
        nmse=float(np.mean((pred-y[PROBE:,deep])**2)/max(np.mean(y[PROBE:,deep]**2),1e-12))
        held.append(dict(task=task,phase_address=bank,nmse=nmse))
    return dict(seed=seed,arm=mode,reserve=RESERVE,recalls=recall_count,total_recalls=len(sequence)-24,
                held=held,both=all(p['nmse']<.20 for p in held),trace=readings,
                maps=len(stream.carriers),formed=len(stream.medium.ports))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    root=Path('results/wave_stream_growth/unmarked_context')
    root.mkdir(exist_ok=True,parents=True)
    seeds=range(48100,48116)
    protocol=dict(seeds=list(seeds),arms=list(ARMS),comparison_packets=PROBE,reserve=RESERVE,
                  code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    p=root/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:
        raise ValueError('Existing test uses different settings')
    save(p,protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(s,a,pool.submit(evaluate,s,a)) for s in seeds for a in ARMS if not (root/f'{s}-{a}.json').exists()]
        for s,a,task in jobs:
            result=task.result()
            save(root/f'{s}-{a}.json',result)
            print(s,a,result['recalls'],result['total_recalls'],[round(p['nmse'],3) for p in result['held']],flush=True)
    totals={}
    for a in ARMS:
        rows=[json.loads((root/f'{s}-{a}.json').read_text()) for s in seeds]
        totals[a]=dict(n=len(rows),both=sum(r['both'] for r in rows),correct_recall=sum(r['recalls'] for r in rows),
                       opportunities=sum(r['total_recalls'] for r in rows),
                       mean_final=[float(np.mean([r['held'][k]['nmse'] for r in rows])) for k in (0,1)])
    save(root/'summary.json',totals)


if __name__=='__main__':
    main()
