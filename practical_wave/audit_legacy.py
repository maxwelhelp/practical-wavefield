"""Read-only audit of legacy checkpoints and physical triad interventions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from field.echo_live import OBSERVED
from field.wave_echo_cascade import build
from field.wave_echo_fast import backprop_gradient


def legacy_state(path):
    p=json.loads(path.read_text())
    model,_=build(np.asarray(p['frequency']),p['routes'])
    wave=np.asarray(p['state'])
    w=np.asarray(p['physical'])
    probes=np.random.default_rng(99502).normal(0,.24,(24,2,len(wave)))
    out=model.emit(probes,w,.2)
    energies=(wave**2).sum(axis=1)
    impacts=[]
    for edge in range(len(w)):
        clipped=w.copy()
        clipped[edge]=0.
        y=model.emit(probes,clipped,.2)
        impacts.append(float(np.mean((out[:,:,OBSERVED]-y[:,:,OBSERVED])**2)))
    history=p.get('history',[])
    roots=gains(history)
    return dict(path=str(path),round=p['round'],births=len(p['routes']),modes=len(wave),
                participation=(float(energies.sum()**2/(energies**2).sum()) if energies.sum()>1e-14 else None),
                total_intensity=float(energies.sum()),balance=p.get('balance'),
                minimum_signed_frequency=float(np.min(model.frequency)),
                measured_edges=len(impacts),edges_over_1e_minus_12=sum(e>1e-12 for e in impacts),
                causal_edge_mse=impacts,history=roots,
                has_horizon='horizon' in p,has_readout_memory='delta' in p,has_delay='delay' in p)


def gains(history):
    if not history:
        return {}
    wanted=(60,64,67,72,106,108)
    start=history[-1].get('round')
    if start is None:
        return dict(records=len(history), has_round_index=False)
    saved={row['round']:row for row in history}
    return {n:saved.get(n) for n in wanted}


def cuda_test(directory):
    from field.wave_cuda_general import CudaEngine
    rng=np.random.default_rng(97231)
    gpu=CudaEngine(directory)
    errors=[]
    try:
        for _ in range(12):
            base=rng.uniform(.36,.90,7)
            cpu,_=build(base,[(0,2,-1),(7,1,1)])
            field=gpu.field(cpu.frequency,cpu.order)
            x=rng.normal(0,.22,(27,2,9))
            w=rng.uniform(.35,.85,6)
            y=cpu.emit(x,w+.17,.2)
            reference=backprop_gradient(cpu,x,y,w,.2,tuple(range(7)))
            actual=field.gradient(x,y,w,.2,tuple(range(7)))
            result=field.emit(x,w,.2)
            forward=cpu.emit(x,w,.2)
            errors.append(dict(forward_max=float(np.max(abs(result-forward))),
                               gradient_relative=float(np.linalg.norm(reference-actual)/
                                                       max(1e-12,np.linalg.norm(reference)))))
        return dict(tests=len(errors), worst={k:max(r[k] for r in errors) for k in errors[0]})
    finally:
        gpu.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda',action='store_true')
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[1]
    origin=('wave_internal.py','wave_self_loop.py','wave_cuda_general.py','wave_cuda_general.cu',
            'live_development.html')
    versions={k:hashlib.sha256((repo/'field'/k).read_bytes()).hexdigest() for k in origin}
    relative=(Path('results/wave_internal_final/latest.json'),Path('results/wave_self_loop/latest.json'))
    samples=[legacy_state(path) for path in relative if path.exists()]
    destination=repo/'practical_wave/results'
    report=dict(source_sha256=versions, snapshots=samples)
    previous=destination/'legacy_audit.json'
    if previous.exists() and not args.cuda:
        report['cuda']=json.loads(previous.read_text()).get('cuda')
    if args.cuda:
        report['cuda']=cuda_test(destination/'audit_build')
    (destination/'legacy_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='snapshots'})
    for row in samples:
        print({k:v for k,v in row.items() if k!='causal_edge_mse'})


if __name__=='__main__':
    main()
