"""Watch budgeted sequential wave-field growth."""
import argparse
import json
from pathlib import Path
import time
import subprocess

from .active_wave import save
from .live_development import serve
from .wave_echo_cascade import one_attempt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world',choices=('chain','closed'),default='chain')
    parser.add_argument('--depth',type=int,default=40)
    parser.add_argument('--idle',type=int,default=5)
    parser.add_argument('--energy',type=float,default=1_000_000.)
    parser.add_argument('--seed',type=int,default=90570)
    parser.add_argument('--port',type=int,default=8768)
    parser.add_argument('--output',type=Path,default=Path('results/wave_long_run'))
    parser.add_argument('--keep-open',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    if min(args.depth,args.idle,args.energy)<=0:
        parser.error('depth, idle and energy must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    target=args.output/'latest.json'
    if target.exists():
        parser.error('Use a new --output directory for a new run')
    if args.device=='cuda' and args.depth>57:
        parser.error('CUDA supports at most 64 modes including the seven initial modes')
    engine=None
    if args.device=='cuda':
        from .wave_cuda_general import CudaEngine
        engine=CudaEngine(args.output/'build')
    print('device:', 'CUDA sm_61 FP32' if engine else 'CPU FP64',flush=True)
    state={'body':b'{}'}
    server=serve(('127.0.0.1',args.port),state)
    print(f'http://127.0.0.1:{server.server_port}/',flush=True)
    protocol=dict(world=args.world,depth=args.depth,idle=args.idle,seed=args.seed,
                  energy=args.energy, gain=.10, old_margin=.02, device=args.device)
    save(args.output/'protocol.json',protocol)
    history=[]
    def publish(trace,accepted,step):
        row=trace[-1]
        frame=row['frame']
        for view in frame.values():
            view['metrics']['tick']=step
        history.append(dict(stage=0,births=len(accepted),damage=row['retention_damage'],held={k:dict(mse=v,best=row['fixed_forecast'][k])
                                           for k,v in row['forecast'].items()}))
        view=dict(kind='cascade',**frame,step=len(accepted),total=args.depth,stage=0,history=history,
                  mse=row['forecast']['combined'],baseline_mse=row['fixed_forecast']['combined'],
                  live=True, retained_damage=row['retention_damage'], spent=row['spent'],
                  admitted=row['admitted'])
        state['body']=json.dumps(view).encode()
        save(target,dict(trace=trace,accepted=accepted,trial=step,spent=row['spent']))
        print(f"trial {step} | births {len(accepted)} | MSE {view['mse']:.5g} | fixed {view['baseline_mse']:.5g}"
              f" | old damage {row['retention_damage']:+.1%} | energy {row['spent']:.1f}",flush=True)
        for c in row['candidates']:
            gain=min(c['held_gain'][k] for k in ('phase','amplitude','combined'))
            print(f"  {c['address']}  shift gain {gain:+.1%}  old {c['retained_damage']:+.2%} "
                  f"(paired {c['paired_damage']:+.2%}; limit 2%)  {','.join(c['reasons']) or 'accepted'}")
        print('reasons:',row['rejection_counts'],'phase_seconds:',{k:round(v,3) for k,v in row['times'].items()},flush=True)
        if engine:
            probe=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],
                                 capture_output=True,text=True,check=False)
            print('GPU utilization (whole card, %):',probe.stdout.strip(),flush=True)

    try:
        result=one_attempt((args.seed,args.world,'paired'),depth=args.depth,idle=args.idle,
                           energy_limit=args.energy,publish=publish,engine=engine)
        save(args.output/'summary.json',result)
        selected=result['trace'][-1]['selected_reasons'] if result['trace'] else []
        print(f"Stopped: {result['reason']} | final rejection: {','.join(selected) or 'none'} "
              f"| births {result['births']}",flush=True)
        final=json.loads(state['body'])
        final.update(trial_complete=True,reason=result['reason'])
        state['body']=json.dumps(final).encode()
        if args.keep_open:
            while True:
                time.sleep(1.)
    except KeyboardInterrupt:
        pass
    finally:
        if engine is not None:
            engine.close()
        server.shutdown()
        server.server_close()


if __name__=='__main__':
    main()
