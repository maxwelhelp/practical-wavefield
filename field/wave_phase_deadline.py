"""Measure the same phase bank under a common empirical CPU deadline."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from .active_wave import save
from .wave_phase_scale import CLASSES, FEATURES, SIZES, example, features, prepare_bank

SEEDS=range(50680,50688)
BATCH=104
TRACK='equal_probe_work'


def get(tape,width,queries,weights=None,bank=None):
    start=process_time()
    x,power,meter=features(tape,width,TRACK,queries,bank)
    result=x if weights is None else x@weights
    return process_time()-start,result,power,meter


def evaluate(seed,deadline=None,cached=False,conservative=False):
    calibration,_=example(seed+9,BATCH)
    # The policy selects timing only on unused calibration packets. Each
    # width shares the measured budget of the reference (128 modes, 8 queries).
    if deadline is None:
        for _ in range(3):
            get(calibration,128,8)
        base=float(np.median([get(calibration,128,8)[0] for _ in range(7)]))
        deadline=1.22*base
    raw,labels=example(seed+230,384)
    held,target=example(seed+430,BATCH*6,True)
    zero,_=example(seed+630,192,null=True)
    data={}
    for width in SIZES:
        start=process_time()
        bank=prepare_bank(width) if cached else None
        setup=process_time()-start
        choices=[level for level in (4,6,8,12,16,24) if level<=width//4]
        times={level:[get(calibration,width,level,bank=bank)[0] for _ in range(7)] for level in choices}
        timings={level:float(np.median(samples)) for level,samples in times.items()}
        threshold_fraction=.87 if conservative else 1.
        percentile=.93 if conservative else .50
        admissible=[level for level,samples in times.items()
                    if np.quantile(samples,percentile)<=deadline*threshold_fraction]
        queries=max(admissible,default=min(timings,key=timings.get))
        _,x,_,_=get(raw,width,queries,bank=bank)
        w=np.linalg.solve(x.T@x+.04*np.eye(FEATURES),x.T@np.eye(CLASSES)[labels])
        threshold=float(np.quantile(get(zero,width,queries,bank=bank)[2],.975))
        predicted=[]
        raw_accuracy=[]
        cycles=[]
        for window in range(0,len(held),BATCH):
            elapsed,score,power,_=get(held[window:window+BATCH],width,queries,w,bank=bank)
            choice=score.argmax(1)
            choice[power<threshold]=-1
            raw_accuracy.append(np.mean(choice==target[window:window+BATCH]))
            # A missed deadline abstains on the whole packet block.
            predicted.extend((choice if elapsed<=deadline else np.full(BATCH,-1)).tolist())
            cycles.append(elapsed)
        allowed=np.asarray(predicted)
        data[str(width)]=dict(queries=queries,deadline=deadline,calibration_seconds=timings[queries],
                              median_holdout_seconds=float(np.median(cycles)),timeout_blocks=sum(x>deadline for x in cycles),
                              setup_seconds=setup,
                              raw_accuracy=float(np.mean(raw_accuracy)),within_deadline_accuracy=float(np.mean(allowed==target)),
                              recovered=sum(bool(np.mean(allowed[target==label]==label)>=.80) for label in range(CLASSES)))
    return dict(seed=seed,tracks=data)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cached',action='store_true')
    parser.add_argument('--conservative',action='store_true')
    options=parser.parse_args()
    original=Path('results/wave_phase_scale/cpu_deadline')
    cached=options.cached or options.conservative
    suffix='cpu_deadline_margin' if options.conservative else 'cpu_deadline_cached'
    root=original.with_name(suffix) if cached else original
    root.mkdir(exist_ok=True,parents=True)
    for s in SEEDS:
        p=root/f'{s}.json'
        if not p.exists():
            deadline=json.loads((original/f'{s}.json').read_text())['tracks']['32']['deadline'] if cached else None
            save(p,evaluate(s,deadline,cached,options.conservative))
            print(s,flush=True)
    rows=[json.loads((root/f'{s}.json').read_text()) for s in SEEDS]
    summary={}
    for width in SIZES:
        report=[r['tracks'][str(width)] for r in rows]
        summary[str(width)]={k:float(np.mean([v[k] for v in report])) for k in report[0]}
    save(root/'summary.json',summary)


if __name__=='__main__':
    main()
