"""Check whether a nonlinear observer reads more of each frozen field's future."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_endogenous_growth import Edge, Field, GAMMA, ROOTS, dynamics, prepared

WINDOW=1600
HORIZONS=(1,4,12)


def continuation(row):
    data=row['snapshot']
    wave=np.asarray(data['real'])+1j*np.asarray(data['imag'])
    depth=np.zeros(len(wave),int)
    for port in row['births']:
        depth[port['port']]=port['depth']
    action=np.asarray(data['active'],bool)
    medium=Field(wave,np.asarray(data['frequency']),GAMMA*np.where(depth>=2,.70,1.),
                 depth,action,[Edge(**e) for e in data['edges']],remaining=row['quality']['remaining'],
                 kappa=row['quality']['kappa'])
    geometry=prepared(medium)
    rng=np.random.default_rng(row['seed']+810000)
    observed=[]
    for _ in range(WINDOW):
        medium.z=dynamics(medium,geometry,rng,scaled=row['mode'].startswith('scaled'))
        observed.append(medium.z[:ROOTS].copy())
    array=np.asarray(observed)
    return np.column_stack((array.real,array.imag))


def fit(x,y,fit,validation,hold):
    mean=x[fit].mean(0)
    scale=np.maximum(1e-5,x[fit].std(0))
    a=(x-mean)/scale
    a=np.column_stack((np.ones(len(x)),a))
    s=a[fit]
    g=s.T@s
    u=s.T@y[fit]
    metric=[]
    for alpha in (.08,.8,8.,40.):
        coefficients=np.linalg.solve(g+alpha*np.eye(g.shape[0]),u)
        prediction=a@coefficients
        metric.append((np.mean((prediction[validation]-y[validation])**2),prediction))
    _,model=min(metric,key=lambda r:r[0])
    error=np.mean((model[hold]-y[hold])**2,0)
    base=np.mean((y[hold]-y[fit].mean(0))**2,0)
    return dict(mse=float(error.mean()),bits_per_real_component=float(.5*np.mean(np.log2(
        np.maximum(base,1e-10)/np.maximum(error,1e-10)))))


def test(path):
    row=json.loads(path.read_text())
    waves=continuation(row)
    keys=np.arange(3,WINDOW-max(HORIZONS))
    recent=waves[keys]
    i,j=np.triu_indices(recent.shape[1])
    x=np.column_stack((recent,waves[keys-1],waves[keys-3]))
    q=np.column_stack((x,recent[:,i]*recent[:,j]))
    values={}
    for h in HORIZONS:
        y=waves[keys+h]
        shift=len(keys)
        fit_idx=np.arange(int(.55*shift))
        validate_idx=np.arange(int(.55*shift)+h,int(.75*shift))
        hold_idx=np.arange(int(.75*shift)+h,shift)
        values[str(h)]={k:fit(z,y,fit_idx,validate_idx,hold_idx) for k,z in
                        (('linear',x),('polynomial_observer',q))}
    return dict(seed=row['seed'],mode=row['mode'],horizons=values,field_state_preserved=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    base=Path('results/wave_endogenous_growth')
    root=base/'information_audit'
    root.mkdir(exist_ok=True,parents=True)
    paths=sorted((base/'long').glob('495[0-9]*.json'))
    save(root/'protocol.json',dict(source=[str(p) for p in paths],horizons=HORIZONS,
                                   fixed_observed_modes=ROOTS,ticks=WINDOW))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks=[(p,pool.submit(test,p)) for p in paths if not (root/p.name).exists()]
        for p,j in tasks:
            row=j.result()
            save(root/p.name,row)
            print(row['seed'],row['mode'],row['horizons']['4']['polynomial_observer']['bits_per_real_component'],flush=True)
    data=[json.loads((root/p.name).read_text()) for p in paths]
    summary={}
    for mode in sorted({r['mode'] for r in data}):
        rows=[r['horizons'] for r in data if r['mode']==mode]
        summary[mode]={str(h):{k:float(np.mean([r[str(h)][k]['bits_per_real_component'] for r in rows]))
                              for k in ('linear','polynomial_observer')} for h in HORIZONS}
    save(root/'summary.json',summary)


if __name__=='__main__':
    main()
