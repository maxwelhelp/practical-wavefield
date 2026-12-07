"""A real-measurement check of the bounded residual conductance update."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .benchmark import db, nmse, WARMUP
from .calibrate import design
from .data import load
from .delta import guarded_delta
from .model import WaveField


def evaluate(data, result):
    source,_=load('DPA_200MHz',data)
    target,_=load('APA_200MHz',data)
    folder=result/'DPA_200MHz'
    fits=json.loads((folder/'streaming.json').read_text())['ports']
    seed=min(fits,key=lambda row:row['val_nmse_db'])['seed']
    field=WaveField()
    field.load_state_dict(torch.load(folder/f'calibrated-{seed}.pt',weights_only=True,map_location='cpu'))
    direct=torch.view_as_complex(field.direct).detach().numpy()
    base=torch.view_as_complex(field.coupling).detach().numpy().reshape(-1)

    def bank(split,selection=slice(None)):
        x,y=(w[selection] for w in split)
        frame=design(field,x)[WARMUP:].astype(complex)
        fixed=frame[:,:len(direct)]@direct
        return frame[:,len(direct):],y[WARMUP:]-fixed,y[WARMUP:],fixed

    def inputs(bank):
        return bank[:2]

    validation,confirmation=[bank(target['val'],s) for s in
                             (slice(0,len(target['val'][0])//2),slice(len(target['val'][0])//2,None))]
    train=bank(target['train'],slice(0,4096))
    old=bank(source['val'])
    attempts={}
    for name,guards in [('guarded',[inputs(old)]),('without_retention',[])]:
        update=guarded_delta(base,inputs(train),inputs(validation),inputs(confirmation),guards)
        active=base+update.delta
        row=dict(accepted=update.accepted,shift_gain_confirmed=update.shift_gain,
                 old_validation_damage=float(np.mean(abs(old[0]@active-old[1])**2)/
                                             np.mean(abs(old[0]@base-old[1])**2)-1),relative_update=float(
                 np.linalg.norm(update.delta)/np.linalg.norm(base)))
        for key,split in [('source',source['test']),('target',target['test'])]:
            features,_,truth,fixed=bank(split)
            row[key]=dict(before=db(nmse(truth,fixed+features@base)),
                          after=db(nmse(truth,fixed+features@active)))
        attempts[name]=row
    value=dict(source='DPA_200MHz',target='APA_200MHz',seed=seed,new_training_samples=4096-WARMUP,
               adjusted='complex mixing conductances only',thresholds=dict(retention=.02,min_gain=.05),
               results=attempts)
    (result/'adaptation.json').write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('practical_wave/data'))
    parser.add_argument('--output',type=Path,default=Path('practical_wave/results'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.data,args.output)

if __name__=='__main__':
    main()
