"""Run one local sparse terminal memory at the same feature budget as Lasso."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import save
from .blind_wave import (ACTIONS, PULSE, TRAIN, VALID, TEST, admit_prediction, intervals,
                         lasso_features, local_memory, make_world, metrics, normalized, optimal, records)


def trial(case):
    seed, width, model_width, kind = case
    world = make_world(seed, width, kind)
    simulation = [records(world, seed+220000+i, count) for i,count in enumerate((TRAIN,VALID,TEST))]
    histories, actions, observations, truth = [
        np.concatenate([segment[i] for segment in simulation],axis=0) for i in range(4)]
    cut = TRAIN+VALID
    ref = np.stack([observations[:TRAIN][actions[:TRAIN]==k].mean(0) for k in range(ACTIONS)])[actions]
    if kind == 'shuffled':
        random = np.random.default_rng(seed+1)
        for act in range(ACTIONS):
            for first,last in ((0,TRAIN),(TRAIN,cut)):
                indices = first+np.flatnonzero(actions[first:last]==act)
                observations[indices] = observations[random.permutation(indices)]
    features = normalized(lasso_features(histories,model_width),TRAIN)
    rs = {}
    learned = {}
    for name, fit in (('fast_field', local_memory), ('lasso', None)):
        start = perf_counter()
        if fit is None:
            _,_,prediction,weights = optimal(features,actions,observations,TRAIN,VALID//2,True)
        else:
            _,_,prediction,weights = fit(features,actions,observations,TRAIN,VALID//2)
        admitted, labels = admit_prediction({name:prediction},ref,observations,actions,TRAIN,cut)
        elapsed = perf_counter()-start
        learned[name] = admitted
        rs[name] = dict(**metrics(admitted,truth,ref,cut,actions), seconds=elapsed,
                        gates=sum(ad['gain']>0 for ad in labels), width=features.shape[1],
                        weight_count=int(weights.size))
    max_difference = float(np.max(abs(learned['fast_field'][cut:]-learned['lasso'][cut:])))
    return dict(seed=seed,width=width,kind=kind,models=rs,max_abs_delta=max_difference,
                probe_energy=TRAIN*2*PULSE**2, nominal_covariance=features.shape[1]**2*ACTIONS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    parent=Path('results/blind_wave/v5/blind/protocol.json')
    cases=json.loads(parent.read_text())['cases']
    root=Path('results/blind_wave/fast')
    root.mkdir(exist_ok=True,parents=True)
    save(root/'protocol.json',dict(parent=str(parent),cases=cases,workers=args.workers,train=TRAIN))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(c[0],pool.submit(trial,c)) for c in cases if not (root/f'{c[0]}.json').exists()]
        for key,task in jobs:
            row=task.result()
            save(root/f'{key}.json',row)
            print(key,row['max_abs_delta'],flush=True)
    rows=[json.loads((root/f'{c[0]}.json').read_text()) for c in cases]
    totals={}
    for w,k in sorted({(c[1],c[3]) for c in cases}):
        group=[r for r in rows if r['width']==w and r['kind']==k]
        totals[f'{w}_{k}']=dict(samples=len(group),mse=intervals(group,'fast_field','lasso'),
                               max_abs_delta=max(r['max_abs_delta'] for r in group),
                               mean_fit_seconds={m:float(np.mean([r['models'][m]['seconds'] for r in group]))
                                                 for m in ('fast_field','lasso')},
                               gates={m:sum(r['models'][m]['gates'] for r in group) for m in ('fast_field','lasso')})
    save(root/'summary.json',totals)


if __name__=='__main__':
    main()
