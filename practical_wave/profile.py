"""Paired single-thread inference timings on identical measured segments."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .benchmark import nmse
from .data import CAPTURES,load
from .model import WARMUP,WaveField
from .streaming import FieldRunner,polynomial_fast


def profile(capture,data,out):
    folder=out/capture
    model=WaveField()
    model.load_state_dict(torch.load(folder/'compressed.pt',weights_only=True,map_location='cpu'))
    series,_=load(capture,data)
    wave,goal=series['test']
    runner=FieldRunner(model)
    def replay():
        runner.reset()
        return runner.run(wave)
    callbacks={'field':replay}
    for name in ('polynomial_matched','polynomial_full'):
        with np.load(folder/f'{name}.npz') as file:
            w=np.asarray(file['weights'])
            cfg=tuple(map(int,file['config']))
        callbacks[name]=lambda w=w,cfg=cfg:polynomial_fast(wave,w,cfg)
    predicted={k:fn()[WARMUP:] for k,fn in callbacks.items()}
    truth=goal[WARMUP:]
    error={k:10*np.log10(nmse(truth,y)) for k,y in predicted.items()}
    segments=len(truth)//512
    block_loss={key:(abs(values-truth)**2)[:segments*512].reshape(segments,512).sum(1)
                for key,values in predicted.items()}
    sampled=np.random.default_rng(909).integers(0,segments,(4000,segments))
    bands={}
    for name in ('polynomial_matched','polynomial_full'):
        delta=10*np.log10(block_loss['field'][sampled].sum(1)/block_loss[name][sampled].sum(1))
        bands[name]=np.quantile(delta,[.025,.975]).tolist()
    rng=np.random.default_rng(729)
    samples={key:[] for key in callbacks}
    for _ in range(24):
        for key in rng.permutation(list(callbacks)):
            start=perf_counter()
            callbacks[key]()
            samples[key].append(perf_counter()-start)
    gain={name:float(np.median(np.asarray(samples[name])/samples['field']))
          for name in ('polynomial_matched','polynomial_full')}
    report=dict(samples=len(wave),nmse_db=error,speedup_field=gain,
                block_bootstrap_512_samples_db=bands, complete_blocks=segments,
                seconds_median={k:float(np.median(v)) for k,v in samples.items()},
                seconds_all=samples)
    (folder/'paired_timing.json').write_text(json.dumps(report,indent=2)+'\n')
    print(capture,gain,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',choices=CAPTURES,required=True)
    parser.add_argument('--data',type=Path,default=Path('practical_wave/data'))
    parser.add_argument('--output',type=Path,default=Path('practical_wave/results'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    profile(args.capture,args.data,args.output)

if __name__=='__main__':
    main()
