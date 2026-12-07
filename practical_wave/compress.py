"""Compress the mixing bank by validation-controlled deletion of whole modes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .benchmark import db, measure, nmse, timed
from .calibrate import design
from .data import CAPTURES, load
from .model import MODES,WARMUP,WaveField
from .streaming import FieldRunner


def run(capture, data, directory):
    splits,_=load(capture,data)
    folder=directory/capture
    fit=json.loads((folder/'streaming.json').read_text())['ports']
    seed=min(fit,key=lambda r:r['val_nmse_db'])['seed']
    model=WaveField()
    model.load_state_dict(torch.load(folder/f'calibrated-{seed}.pt',weights_only=True,map_location='cpu'))
    x=design(model,splits['train'][0])[WARMUP:].astype(complex)
    val=design(model,splits['val'][0])[WARMUP:]
    y=splits['train'][1][WARMUP:]
    check=splits['val'][1][WARMUP:]
    gram=x.conj().T@x
    cross=x.conj().T@y
    taps=len(model.direct)
    penalty=1e-8*np.diag(gram).real.clip(.01)
    groups=(x.shape[1]-taps)//MODES
    assert taps+MODES*groups==x.shape[1]
    def solve(modes):
        keep=np.r_[np.arange(taps),np.array([taps+m*groups+i for m in modes for i in range(groups)],dtype=int)]
        w=np.zeros(x.shape[1],complex)
        w[keep]=np.linalg.solve(gram[np.ix_(keep,keep)]+np.diag(penalty[keep]),cross[keep])
        return db(nmse(check,val@w)),w
    active=list(range(MODES))
    baseline,w=solve(active)
    frontier=[dict(active=active.copy(),val_nmse_db=baseline)]
    margin=.20
    while len(active)>1:
        options=[[k for k in active if k!=m] for m in active]
        candidate,score,weights=min(((modes,*solve(modes)) for modes in options),key=lambda row:row[1])
        if score>baseline+margin:
            break
        active,w=candidate,weights
        frontier.append(dict(active=active.copy(),val_nmse_db=score))
    with torch.no_grad():
        def ri(v):
            return torch.from_numpy(np.stack((v.real,v.imag),axis=-1))
        model.direct.copy_(ri(w[:taps]))
        model.coupling.copy_(ri(w[taps:].reshape(model.coupling.shape[:-1])))
    path=folder/'compressed.pt'
    torch.save(model.state_dict(),path)
    peak=np.quantile(abs(splits['train'][0]),.9)
    wave=splits['test'][0]
    profile=FieldRunner(model)
    output,elapsed=timed(lambda:FieldRunner(model).run(wave))
    r=dict(seed=seed,limit_db=margin,active_mixing_ports=len(profile.active),
           active_propagating_modes=len(profile.sources),effective_parameters=profile.effective_parameters,
           **measure(splits['test'][1],wave,output,peak,elapsed),selection=frontier)
    (folder/'compressed.json').write_text(json.dumps(r,indent=2)+'\n')
    print(capture,r,flush=True)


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
