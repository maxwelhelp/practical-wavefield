"""Fresh versus stale local inputs and equal-budget optimization on ETTh2."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import save
from .wave_data_loop import OUTPUT_SCALE, baseline, incident, load_series, wave_packet
from .wave_external import HORIZONS, block_ci, inputs, scores

OPTIMIZERS = ('nlms','diagonal','block4')
TRACKS = ('equal_parameters','equal_update_work')
RATES = {'nlms':(.018,.055,.15),'diagonal':(.018,.055,.15),'block4':(.055,.20,.60)}
SPLITS = ((.50,.65,.80),(.65,.80,1.0))
OLD = 6


def local_online(table,y,valid,h,stop,learn_until,method,rate,track):
    width=table.shape[1]
    gain=np.zeros(width)
    diag=np.ones(width)
    pad=(-width)%4
    blocks=np.repeat(np.eye(4)[None,:,:],(width+pad)//4,axis=0)
    budgets={'nlms':6*width,'diagonal':11*width,'block4':6*width+104*len(blocks)}
    charge=0
    ops=0
    updates=0
    forecast=np.zeros(stop)
    max_balance=0.
    for t in range(stop):
        start=t-h
        if start>=320 and t<learn_until and valid[t] and valid[start]:
            cost=budgets[method]
            if track=='equal_update_work':
                charge+=budgets['nlms']
            if track!='equal_update_work' or charge>=cost:
                x=table[start]
                error=(y[t]-x@gain)/np.sqrt(2)
                if method=='nlms':
                    drive=x
                elif method=='diagonal':
                    diag=.994*diag+.006*x*x
                    drive=x/(.15+diag)
                else:
                    packet=np.pad(x,(0,pad)).reshape(-1,4)
                    transformed=(blocks@packet[:,:,None])[:,:,0]
                    norm=1+np.sum(packet*transformed,axis=1)
                    blocks=.9995*blocks+.0005*np.eye(4)
                    blocks-=.028*(transformed[:,:,None]*transformed[:,None,:])/norm[:,None,None]
                    drive=transformed.ravel()[:width]
                gain+=rate*np.sqrt(2)*error*drive/(.3+x@drive)
                size=np.linalg.norm(gain)
                if size>.97*OUTPUT_SCALE:
                    gain*=.97*OUTPUT_SCALE/size
                charge=max(0,charge-cost)
                ops+=cost
                updates+=1
        arriving=table[t]
        y_hat=arriving@gain
        forecast[t]=y_hat
        # Account for the reciprocal terminal coupler on a periodic audit.
        if t%128==0:
            norm=np.linalg.norm(gain)
            if norm>0:
                cos=np.sqrt(1-(norm/OUTPUT_SCALE)**2)
                body=arriving+((cos-1)*y_hat/norm**2)*gain
                max_balance=max(max_balance,abs(arriving@arriving-body@body-(y_hat/OUTPUT_SCALE)**2))
    return forecast,dict(updates=updates,estimated_update_ops=ops,active_weights=width,
                         auxiliary_floats={'nlms':0,'diagonal':width,'block4':16*len(blocks)}[method],
                         available_auxiliary_floats=16*len(blocks),roundoff=max_balance)


def evaluate(args):
    split, h, file=args
    hours,data,valid,_=load_series(file,'etth1')
    end,validation,stop=(int(p*len(data)) for p in split)
    hours,data,valid=hours[:stop],data[:stop],valid[:stop]
    raw,lags,y,unit=inputs(hours,data,end)
    xidx=np.arange(stop-h)
    before=(xidx>=end)&(xidx+h<validation)&valid[:-h]&valid[h:]
    test=(xidx>=validation)&valid[:-h]&valid[h:]
    anchor,forecasts=baseline(lags,y,h,end,before,valid)
    ref=forecasts[anchor]
    rows={}
    for access in ('fresh','stale'):
        delay=0 if access=='fresh' else OLD
        old_index=np.maximum(np.arange(stop)-delay,0)
        local=raw.copy()
        local[:,6:]=raw[old_index,6:]
        table=wave_packet(incident(local,y[old_index],h),True,min(500,end//6))
        for track in TRACKS:
            for method in OPTIMIZERS:
                clock=perf_counter()
                runs=[]
                for rate in RATES[method]:
                    prediction,meter=local_online(table,y,valid,h,stop,end,method,rate,track)
                    issued=prediction[:-h]
                    err=np.mean((issued[before]-y[h:][before])**2)
                    runs.append((err,rate,issued,meter))
                _,rate,issued,meter=min(runs,key=lambda item:item[0])
                rows[f'{access}_{track}_{method}']=dict(**scores(issued,y[h:],test,unit),
                    against_ordinary_ci=block_ci(issued,ref,y[h:],test),rate=rate,search_seconds=perf_counter()-clock,**meter)
    return dict(split=list(split),horizon=h,ordinary=anchor,rmse=scores(ref,y[h:],test,unit)['rmse'],
                n=int(test.sum()),models=rows,test_begins=str(hours[validation]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    f=Path('results/field_external/data/etth2.csv')
    root=Path('results/field_external/local_readout_etth2/budgeted')
    root.mkdir(exist_ok=True,parents=True)
    save(root/'protocol.json',dict(dataset_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),split=SPLITS,
                                   horizons=HORIZONS,stale_hours=OLD,methods=OPTIMIZERS,tracks=TRACKS,
                                   update_costs=['6p','11p','6p+104ceil(p/4)']))
    variants=[(split,h,f) for split in SPLITS for h in HORIZONS]
    def name(conditions):
        split,h,_=conditions
        return root/f'{int(split[1]*100)}-{h}.json'
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(v,pool.submit(evaluate,v)) for v in variants if not name(v).exists()]
        for v,task in jobs:
            row=task.result()
            save(name(v),row)
            print(v[:2],{m:round(d['rmse'],3) for m,d in row['models'].items() if m.startswith('fresh')},flush=True)
    results=[json.loads(name(v).read_text()) for v in variants]
    save(root/'summary.json',results)


if __name__=='__main__':
    main()
