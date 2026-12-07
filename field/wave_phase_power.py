"""Use a retrieved phase address to energize only the relevant physical subgraph."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_compositional import Medium, fit_one
from .wave_stream_growth import PORTS, WIDTH, anatomy, drive, observe

BANDS = ('ordinary','strong_drive')
ARMS = ('all_ports','addressed','all_ports_calibrated','addressed_calibrated')


def subgraph(ports,roots,width,pump):
    active=set()
    todo=[int(index) for index in roots if index>=width]
    while todo:
        full=todo.pop()
        if full in active:
            continue
        active.add(full)
        todo.extend(i for i in ports[full-width]['parents'] if i>=width)
    model=Medium(width,pump=pump)
    translate={i:i for i in range(width)}
    for full in sorted(active):
        port=ports[full-width]
        a,b=port['parents']
        created=model.register((translate[a],translate[b]),port['sensor'],tuple(port['leaves']))
        if not created:
            raise ValueError('A required causal port could not be allocated')
        translate[full]=width+len(model.ports)-1
    return model,translate


def trial(path):
    source=json.loads(path.read_text())
    seed=source['seed']
    random=np.random.default_rng(seed+410000)
    world=anatomy(seed+9)
    _,roles,order,_=world
    deep=int(np.flatnonzero(order==PORTS-1)[0])
    banks=source['readout']
    ports=source['ports']
    rows={}
    for band in BANDS:
        test=[]
        for family in (0,1):
            # Retrieve the relevant memory by the two recorded operating
            # contexts; the hidden world is used only for scoring outputs.
            template=np.array([.45,.89])*(1 if family==0 else -1)
            address=int(np.argmax(np.asarray(source['phase_templates'])@template))
            mapping=banks[address]
            raw=drive(random,512)
            if band=='strong_drive':
                raw=np.sign(raw)*random.uniform(.85,1.03,size=raw.shape)
            truth=observe(world,raw,family)
            for arm in ARMS:
                requested=[z['port'] for z in mapping if z is not None] if arm.startswith('addressed') else list(range(WIDTH,WIDTH+len(ports)))
                model,translate=subgraph(ports,requested,WIDTH,2.6)
                live,ledger=model.forward(raw)
                predicted=np.zeros((len(raw)-64,PORTS))
                for j,item in enumerate(mapping):
                    if item is None:
                        continue
                    lane=translate[item['port']]
                    slope,bias=(fit_one(live[:64,lane],truth[:64,j]) if arm.endswith('calibrated') else item['gain'])
                    predicted[:,j]=slope*live[64:,lane]+bias
                nmse=np.mean((predicted-truth[64:])**2,0)/np.maximum(np.mean(truth[64:]**2,0),1e-15)
                test.append(dict(arm=arm,family=family,deep_nmse=float(nmse[deep]),
                                 mean_nmse=float(nmse.mean()),active=len(model.ports),**ledger))
        rows[band]=test
    return dict(seed=seed,bands=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    root=Path('results/wave_stream_growth')
    out=root/'phase_power'
    out.mkdir(exist_ok=True,parents=True)
    files=sorted((root/'blind').glob('*-physical_addressed.json'))
    protocol=dict(sources=[str(p) for p in files],arms=list(ARMS),bands=list(BANDS),
                  code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    p=out/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:
        raise ValueError('Existing comparison has different settings')
    save(p,protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(src,pool.submit(trial,src)) for src in files if not (out/src.name).exists()]
        for src,job in jobs:
            row=job.result()
            save(out/src.name,row)
            print(row['seed'],flush=True)
    rows=[json.loads((out/src.name).read_text()) for src in files]
    stats={}
    for band in BANDS:
        for arm in ARMS:
            group=[a for row in rows for a in row['bands'][band] if a['arm']==arm]
            stats[f'{band}_{arm}']=dict(n=len(group),**{k:float(np.mean([v[k] for v in group])) for k in
                      ('deep_nmse','mean_nmse','active','pumps_per_packet','sample_links','exhausted','residual')})
    save(out/'summary.json',stats)


if __name__=='__main__':
    main()
