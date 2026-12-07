"""Direct interventions in the spatial carrier and in the fitted RF field."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from field.wave_network import G_MIN,JUNCTIONS,initial,oscillator,run,tick

from .benchmark import WARMUP,db,forecast,nmse
from .data import load
from .model import WaveField


def physical():
    oscillator_levels={}
    for level in (.20,.60):
        state=complex(level)
        for _ in range(280):
            state=oscillator(state)
        oscillator_levels[str(level)]=abs(state)
    pulse=initial(source=False)
    pulse.wave[3,0]=.55
    path=run(pulse,4,learning=False,nonlinear=False,resonator_pump=False)
    arrivals=[n for n,s in enumerate(path) if abs(s.wave[7,0])>.1]
    incident=initial(source=False)
    incident.wave[JUNCTIONS[0],0]=.70
    incident.weights[:]=.48
    incident.flux_trace[:]=0.
    normal=tick(incident,learning=True,resonator_pump=False)
    linear=tick(incident,learning=True,nonlinear=False,resonator_pump=False)
    silenced=deepcopy(incident)
    silenced.wave.fill(0.)
    quiet=tick(silenced,learning=True,resonator_pump=False)
    # Same state and pump waves, varying only the physical coupling.
    removed=deepcopy(incident)
    removed.weights[0]=0.
    off=tick(removed,learning=False,resonator_pump=False)
    return dict(end_after_pulses=oscillator_levels,free_propagation_ticks=arrivals,
                daughter_live=float(abs(normal.wave[JUNCTIONS[0]+1,1])),
                daughter_no_product=float(abs(linear.wave[JUNCTIONS[0]+1,1])),
                daughter_zero_conductance=float(abs(off.wave[JUNCTIONS[0]+1,1])),
                gain_coactive=float(normal.weights[0]-incident.weights[0]),
                gain_idle=float(quiet.weights[0]-incident.weights[0]),gain_floor=G_MIN)


def applied(root,data,cap):
    folder=root/cap
    seed=min(json.loads((folder/'streaming.json').read_text())['ports'],key=lambda r:r['val_nmse_db'])['seed']
    model=WaveField()
    model.load_state_dict(torch.load(folder/f'calibrated-{seed}.pt',weights_only=True,map_location='cpu'))
    capture,_=load(cap,data)
    x,y=capture['test']
    response=forecast(model,x,'cpu')
    active=db(nmse(y[WARMUP:],response[WARMUP:]))
    no_delay=deepcopy(model)
    no_delay.delays.zero_()
    paired=deepcopy(model)
    with torch.no_grad():
        all_conductance=torch.view_as_complex(paired.coupling)
        strongest=np.unravel_index(int(all_conductance.abs().argmax()),all_conductance.shape)
        paired.coupling[strongest]=0.
    with torch.no_grad():
        sample=torch.from_numpy(x[:420][None]).to(torch.complex64)
        _,normal=model(sample,field_only=True)
        _,changed=paired(sample,field_only=True)
        difference=float((normal-changed).abs().square().mean())
    return dict(seed=seed,test_db=active,
                zero_delay_db=db(nmse(y[WARMUP:],forecast(no_delay,x,'cpu')[WARMUP:])),
                zero_all_conductances_db=db(nmse(y[WARMUP:],forecast(model,x,'cpu',mute=True)[WARMUP:])),
                zero_resonance_db=db(nmse(y[WARMUP:],forecast(model,x,'cpu',instantaneous=True)[WARMUP:])),
                single_conductance=tuple(int(v) for v in strongest),single_conductance_modal_difference=difference)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('practical_wave/data'))
    parser.add_argument('--output',type=Path,default=Path('practical_wave/results'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    report=dict(lattice=physical(),practical={
        cap:applied(args.output,args.data,cap) for cap in ('DPA_200MHz','APA_200MHz')})
    (args.output/'components.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
