"""Refit the wave field's existing physical conductances at fixed learned poles."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .benchmark import db, measure, nmse, timed, forecast
from .data import CAPTURES, load
from .model import WARMUP, WaveField, parameters
from .streaming import FieldRunner, polynomial_fast


def design(model,values):
    windows=[]
    with torch.no_grad():
        for i in range(0,len(values),2048):
            piece=values[max(0,i-WARMUP):i+2048]
            features=model.port_design(torch.tensor(piece[None],dtype=torch.complex64))[0]
            windows.append(features[min(i,WARMUP):].numpy())
    return np.vstack(windows)


def run(capture,root,destination):
    splits,_=load(capture,root)
    target=destination/capture
    rate=np.quantile(abs(splits['train'][0]),.90)
    rows=[]
    for path in sorted(target.glob('WaveField-*.pt')):
        seed=int(path.stem.split('-')[-1])
        model=WaveField()
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        start=perf_counter()
        x=design(model,splits['train'][0])[WARMUP:].astype(complex)
        v=design(model,splits['val'][0])[WARMUP:]
        gram=x.conj().T@x
        cross=x.conj().T@splits['train'][1][WARMUP:]
        scale=np.diag(gram).real.clip(.01)/len(x)
        candidates=[]
        for penalty in (1e-8,1e-6,1e-4,1e-2):
            w=np.linalg.solve(gram+np.diag(scale*len(x)*penalty),cross)
            candidates.append((nmse(splits['val'][1][WARMUP:],v@w),penalty,w))
        val,penalty,w=min(candidates,key=lambda option:option[0])
        with torch.no_grad():
            taps=len(model.direct)
            model.direct.copy_(torch.from_numpy(np.column_stack((w[:taps].real,w[:taps].imag))))
            coupled=w[taps:].reshape(model.coupling.shape[:-1])
            model.coupling.copy_(torch.from_numpy(np.stack((coupled.real,coupled.imag),axis=-1)))
        elapsed=perf_counter()-start
        test=splits['test'][0]
        reference=forecast(model,test,'cpu')
        result,seconds=timed(lambda: FieldRunner(model).run(test))
        np.testing.assert_allclose(result,reference,atol=4e-5,rtol=1e-5)
        row=dict(seed=seed, parameters=parameters(model), calibration_seconds=elapsed,
                 regularization=penalty, val_nmse_db=db(val),
                 **measure(splits['test'][1],test,result,rate,seconds))
        rows.append(row)
        torch.save(model.state_dict(),target/f'calibrated-{seed}.pt')
        print(capture,row,flush=True)
    polynomial={}
    for name in ('linear','polynomial_matched','polynomial_full'):
        with np.load(target/f'{name}.npz') as f:
            w=f['weights']; config=tuple(int(i) for i in f['config'])
        test=splits['test'][0]
        result,seconds=timed(lambda:polynomial_fast(test,w,config))
        polynomial[name]=dict(real_parameters=len(w)*2,config=config,**measure(splits['test'][1],test,result,rate,seconds))
    (target/'streaming.json').write_text(json.dumps(dict(ports=rows,baselines=polynomial),indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',choices=CAPTURES,required=True)
    parser.add_argument('--data',type=Path,default=Path('practical_wave/data'))
    parser.add_argument('--output',type=Path,default=Path('practical_wave/results'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    run(args.capture,args.data,args.output)


if __name__=='__main__':
    main()
