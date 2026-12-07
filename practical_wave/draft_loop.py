"""Vertical drafts update the field's own conductances under a response constraint."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from .benchmark import db, nmse, WARMUP
from .calibrate import design
from .data import load
from .delta import guarded_delta, mse
from .model import WaveField

PENALTIES=(0.,.03,.3,3.,30.,300.,3000.)
SCALES=(1.,.5,.25,.125,.0625)
OLD_LIMIT=.02
NEW_GAIN=.05


@dataclass(frozen=True)
class Draft:
    values: np.ndarray
    accepted: bool
    passes: list
    old_shift: float


def projected_draft(base,blocks,validation,confirmation,old_training,protected):
    """Solve successive residual drafts relative to the same immutable weights.

    Old inputs shape the direction via A_old^H A_old. Only the final, confirmed
    draft leaves this routine. Nothing about the memory banks is needed at inference.
    """
    base=np.asarray(base,dtype=complex)
    val_x,val_y=validation
    val0=max(1e-15,mse(val_x,base,val_y))
    old_cov=np.zeros((len(base),len(base)),complex)
    for x in old_training:
        old_cov+=x.conj().T@x/len(x)
    scale=max(1e-15,float(np.trace(old_cov).real))
    old_cov/=scale
    base_errors=[max(1e-9,mse(x,base,y)) for x,y in protected]
    def old_cost(w):
        return max((mse(x,w,y)/e-1 for (x,y),e in zip(protected,base_errors)),default=0.)
    def observed_shift(w):
        return max((float(np.mean(abs(x@(w-base))**2))/e for (x,_),e in zip(protected,base_errors)),default=0.)
    gram=np.zeros_like(old_cov)
    rhs=np.zeros_like(base)
    journal=[]
    final=base.copy()
    used=0
    for x,y in blocks:
        used+=len(x)
        gram+=x.conj().T@x
        rhs+=x.conj().T@(y-x@base)
        new_cov=gram/used
        balance=max(1e-14,float(np.trace(new_cov).real))
        options=[]
        for strength in PENALTIES:
            matrix=new_cov+balance*(.0001*np.eye(len(base))+strength*old_cov)
            raw=np.linalg.solve(matrix,rhs/used)
            for fraction in SCALES:
                proposal=base+fraction*raw
                damage=old_cost(proposal)
                shift=observed_shift(proposal)
                if damage<=OLD_LIMIT and shift<=OLD_LIMIT:
                    options.append((mse(val_x,proposal,val_y),strength,fraction,damage,shift,proposal))
        if options:
            best=min(options,key=lambda c:c[0])
            val,strength,fraction,damage,shift,proposal=best
            final=proposal
            journal.append(dict(rows=used, validation_gain=1-val/val0,
                                old_error_change=damage, response_shift=shift,
                                penalty=strength,fraction=fraction))
        else:
            final=base.copy()
            journal.append(dict(rows=used,validation_gain=0.,old_error_change=0.,response_shift=0.))
    cx,cy=confirmation
    gain=1-mse(cx,final,cy)/max(1e-15,mse(cx,base,cy))
    accepted=bool(journal and journal[-1]['validation_gain']>=NEW_GAIN and gain>=NEW_GAIN)
    return Draft(final if accepted else base.copy(),accepted,journal,
                 observed_shift(final) if accepted else 0.)


def apply_conductance(field,values):
    mode=values.reshape(field.coupling.shape[:-1])
    weight=torch.from_numpy(np.stack((mode.real,mode.imag),axis=-1))
    with torch.no_grad():
        field.coupling.copy_(weight)


def evaluate(target_name,directory,data):
    source,_=load('DPA_200MHz',data)
    target,_=load(target_name,data)
    path=directory/'DPA_200MHz'
    selected=min(json.loads((path/'streaming.json').read_text())['ports'],key=lambda row:row['val_nmse_db'])
    field=WaveField()
    field.load_state_dict(torch.load(path/f"calibrated-{selected['seed']}.pt",weights_only=True,map_location='cpu'))
    base=torch.view_as_complex(field.coupling).detach().numpy().reshape(-1).astype(complex)
    direct=torch.view_as_complex(field.direct).detach().numpy().astype(complex)
    def bank(split,selection=slice(None)):
        x,y=(w[selection] for w in split)
        frame=design(field,x)[WARMUP:].astype(complex)
        linear=frame[:,:len(direct)]@direct
        measured=y[WARMUP:]
        return (frame[:,len(direct):],measured-linear),linear,measured
    validation=bank(target['val'],slice(0,4096))[0]
    confirmation=bank(target['val'],slice(4096,7680))[0]
    old=bank(source['val'])[0]
    old_geometry=bank(source['train'],slice(0,8192))[0][0]
    training=bank(target['train'],slice(0,4096))[0]
    incremental=list(zip(*[np.array_split(x,4) for x in training]))
    old_test=bank(source['test'])
    new_test=bank(target['test'])
    plain=guarded_delta(base,training,validation,confirmation,[])
    legacy=guarded_delta(base,training,validation,confirmation,[old])
    loop=projected_draft(base,incremental,validation,confirmation,[old_geometry],[old])
    analytic=projected_draft(base,[training],validation,confirmation,[old_geometry],[old])
    np.testing.assert_allclose(loop.values,analytic.values,atol=1e-8,rtol=1e-7)
    results={}
    for name,value,ok in [('frozen',base,False),('plain',base+plain.delta,plain.accepted),
                          ('norm_guard',base+legacy.delta,legacy.accepted),
                          ('response_draft',loop.values,loop.accepted),
                          ('response_once',analytic.values,analytic.accepted)]:
        row={'accepted':bool(ok)}
        for domain,((x,_),linear,y) in [('old',old_test),('new',new_test)]:
            row[domain]=db(nmse(y,linear+x@value))
        results[name]=row
    (old_x,_),old_linear,old_y=old_test
    frozen_error=nmse(old_y,old_linear+old_x@base)
    old_damage=nmse(old_y,old_linear+old_x@loop.values)/max(1e-15,frozen_error)-1
    deployable=bool(loop.accepted and old_damage<=OLD_LIMIT)
    if deployable:
        apply_conductance(field,loop.values)
        torch.save(field.state_dict(),directory/f'field-accepted-draft-{target_name}.pt')
    report=dict(source='DPA_200MHz',target=target_name,seed=selected['seed'],results=results,
                release=dict(accepted=deployable,independent_old_error_change=old_damage),
                rounds=loop.passes, constraints=dict(old_error=OLD_LIMIT,old_response=OLD_LIMIT,
                                                     new_improvement=NEW_GAIN))
    (directory/f'draft-{target_name}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',choices=('APA_200MHz','DPA_160MHz'),default='APA_200MHz')
    parser.add_argument('--data',type=Path,default=Path('practical_wave/data'))
    parser.add_argument('--output',type=Path,default=Path('practical_wave/results'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.capture,args.output,args.data)


if __name__=='__main__':
    main()
