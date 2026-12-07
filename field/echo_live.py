"""Train a fixed-size wave field on its measured future, then audit transfer."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from .active_wave import save
from .live_development import serve
from .wave_echo import DT, STEPS, TRIADS, conservative, forward, operators
from .wave_echo_fast import FastField

OBSERVED = (0, 1, 2, 6)
REGIMES = ((0., 0.), (.20, 0.), (.20, .032))
SHIFTS = ('familiar', 'phase', 'amplitude', 'combined')
BATCH = 72
FIT_UPDATES = 26
EVALUATE_EVERY = 4
WATCH_SETTLE = .18
STEP = .040
VERSION = 1
TRIAD_PLAN = operators(TRIADS)
PRODUCT = np.triu_indices(14)


def wave_data(rng, count, condition):
    drive = rng.normal(0, .30, (count, 2, 7))
    drive[:, :, 3:6] *= .65
    if condition in ('amplitude', 'combined'):
        drive *= rng.uniform(1.10, 1.38, (count, 1, 7))
    if condition in ('phase', 'combined'):
        phase = drive[:, 0] + 1j*drive[:, 1]
        phase *= np.exp(1j*rng.uniform(.72, 2.25, phase.shape))
        # The hidden environment is the carrier here. The predictor will see
        # its complex state, but receives no tag identifying the perturbation.
        phase[:, 1] += (.18+.16j) * np.sign(phase[:, 0].real)
        drive = np.stack((phase.real, phase.imag), axis=1)
    return drive


def measurement(rng, start, true_weights, frequency, gamma, noise):
    state = start
    for _ in range(STEPS):
        state, _ = conservative(state, true_weights, frequency, TRIAD_PLAN, DT)
        state *= np.exp(-gamma*DT)
        if noise:
            state += noise*np.sqrt(DT)*rng.normal(size=state.shape)
    return state


def quadratic(state):
    values = state.reshape(len(state), -1)
    return np.column_stack((np.ones(len(values)), values, values[:, PRODUCT[0]]*values[:, PRODUCT[1]]))


def error(y, prediction):
    actual = y[:, :, OBSERVED]
    return float(np.mean((actual - prediction[:, :, OBSERVED])**2))


def make_cases(root, true_weights, frequency, stage, bank, size=116):
    gamma, noise = REGIMES[stage]
    cases = {}
    for index, condition in enumerate(SHIFTS):
        rng = np.random.default_rng(np.random.SeedSequence([root,stage,bank,index]))
        x = wave_data(rng, size, condition)
        y = measurement(rng, x, true_weights, frequency, gamma, noise)
        cases[condition] = (x, y)
    return cases


def frozen_metrics(weights, ridge, reference_weights, frequency, stage, cases):
    gamma, _ = REGIMES[stage]
    report={}
    for name, (x,y) in cases.items():
        predicted = forward(x,weights,frequency,TRIAD_PLAN,gamma)
        absolute = error(y,predicted)
        ridge_output = (quadratic(x) @ ridge).reshape(len(x), 2, 7)
        baselines = dict(free=error(y,forward(x,np.zeros(len(weights)),frequency,TRIAD_PLAN,gamma)),
                         starting=error(y,forward(x,reference_weights,frequency,TRIAD_PLAN,gamma)),
                         ridge=error(y,ridge_output),
                         persistence=error(y,x))
        best = min(baselines.values())
        report[name] = dict(mse=absolute, baselines=baselines, best=best,
                            skill=1-absolute/max(1e-12,best),
                            versus_free=1-absolute/max(1e-12,baselines['free']))
    return report


def acceptance(validation, held):
    stressed = SHIFTS[1:]
    return (min(validation[k]['skill'] for k in stressed) >= .10
            and min(held[k]['skill'] for k in stressed) >= .10
            and min(validation['familiar']['skill'],held['familiar']['skill']) >= 0.)


def mode_effects(model, weights, decay, closed):
    x,y=closed
    intact=error(y,model.emit(x,weights,decay))
    values=[]
    for i in range(x.shape[-1]):
        muted=weights.copy()
        muted[[i in triad for triad in TRIADS]]=0.
        ablated=error(y,model.emit(x,muted,decay))
        values.append(dict(mode=i,mse=ablated,gain=1-intact/max(1e-12,ablated)))
    return values


def mode_value(state):
    return state[0].copy() + 1j*state[1]


def frames(row, weights, frequency, probe, histories):
    gamma, _ = REGIMES[row['stage']]
    report = row['held']['combined']
    comparison_key = min(report['baselines'],key=report['baselines'].get)
    def geometry(gains, state, score):
        return dict(waves=np.column_stack((state.real,state.imag)).tolist(),
                    frequency=frequency.tolist(), depth=[0,0,0,1,2,3,4],
                    edges=[dict(i=i,j=j,k=k,gain=float(g)) for (i,j,k),g in zip(TRIADS,gains)],
                    births=[], metrics=dict(tick=row['tick'], forecast=score, verified=[],
                                            energy=float(np.sum(abs(state)**2))))
    return dict(kind='echo', width=7,
                field=geometry(weights,mode_value(forward(probe,weights,frequency,TRIAD_PLAN,gamma)[0]),report['skill']),
                control=geometry(np.zeros(len(weights)),mode_value(forward(probe,np.zeros(len(weights)),
                                 frequency,TRIAD_PLAN,gamma)[0]),0.),
                stage=row['stage'], backend=row['backend'], trial_complete=row['complete'],
                reference_name=comparison_key, stage_result=row['passed'],
                mse=report['mse'], baseline_mse=report['best'],
                weights=weights.tolist(), history=histories, ablations=row['ablations'])


def get_device(output, choice):
    if choice == 'cpu':
        return None
    try:
        from .wave_echo_p40 import PascalEcho
        return PascalEcho(output/'build')
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        if choice == 'cuda':
            raise
        print(f'CUDA unavailable: {exc}. Using CPU echo.',flush=True)
        return None


def train(seed, output, choice='auto', publish=None):
    output.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(seed)
    frequency = rng.uniform(.38,.9,7)
    truth = rng.uniform(.66,.88,4)
    weights = rng.uniform(.29,.44,4)
    initial = weights.copy()
    device = get_device(output,choice)
    compiled = FastField(frequency, TRIAD_PLAN)
    history = []
    outcome = []
    validation = [make_cases(seed,truth,frequency,s,21998) for s in range(3)]
    held = [make_cases(seed,truth,frequency,s,64067) for s in range(3)]
    save(output/'protocol.json',dict(version=VERSION,seed=seed,batch=BATCH,updates=FIT_UPDATES,
        steps=STEPS,regimes=REGIMES, observed=OBSERVED, conditions=SHIFTS,
        acceptance=dict(shifted_min_skill=.10,familiar_min_skill=0),
        input='all seven current complex amplitudes', output='four fixed root channels',
        reference='best of free dynamics, initial weights, frozen quadratic ridge and persistence'))
    for stage, (gamma, noise) in enumerate(REGIMES):
        first, second = np.zeros(4), np.zeros(4)
        width=quadratic(np.zeros((1,2,7))).shape[1]
        gram=3.*np.eye(width)
        cross=np.zeros((width,14))
        for update in range(1,FIT_UPDATES+1):
            packet_rng=np.random.default_rng(np.random.SeedSequence([seed,stage,11491,update]))
            x = wave_data(packet_rng,BATCH,'familiar')
            y = measurement(packet_rng,x,truth,frequency,gamma,noise)
            design = quadratic(x)
            gram += design.T@design
            cross += design.T@y.reshape(len(y),14)
            if device is not None:
                try:
                    grad, _ = device.gradient(x,y,weights,frequency,gamma,OBSERVED)
                except RuntimeError as exc:
                    if choice == 'cuda':
                        raise
                    print(f'CUDA unavailable: {exc}. Using CPU echo.',flush=True)
                    device = None
            if device is None:
                grad = compiled.gradient(x,y,weights,gamma,OBSERVED)
            first = .88*first+.12*grad
            second = .96*second+.04*grad**2
            weights = np.clip(weights-STEP*(first/(1-.88**update))/(np.sqrt(second/(1-.96**update))+1e-8),0.,1.2)
            if update % EVALUATE_EVERY and update not in (1,FIT_UPDATES):
                continue
            ridge=np.linalg.solve(gram,cross)
            valid = frozen_metrics(weights,ridge,initial,frequency,stage,validation[stage])
            test = frozen_metrics(weights,ridge,initial,frequency,stage,held[stage])
            finished = update == FIT_UPDATES
            row = dict(stage=stage, update=update, tick=(stage*FIT_UPDATES+update)*BATCH*STEPS,
                       valid=valid, held=test, complete=finished and stage==len(REGIMES)-1,
                       passed=acceptance(valid,test) if finished else None,weights=weights.tolist(),
                       backend='P40 FP32' if device is not None else 'CPU FP64')
            row['ablations']=mode_effects(compiled,weights,gamma,held[stage]['combined'])
            history.append(row)
            if finished:
                outcome.append(row)
            save(output/'latest.json',dict(protocol_version=VERSION,history=history,outcomes=outcome))
            if publish is not None:
                state=frames(row,weights,frequency,x[-1:],history)
                publish(state)
            print(f"stage={stage+1} update={update:2} held MSE={test['combined']['mse']:.6f} "
                  f"best baseline={test['combined']['best']:.6f} skill={test['combined']['skill']:+.3f}"
                  f"  {row['backend']}",flush=True)
            if publish is not None:
                time.sleep(WATCH_SETTLE)
    summary=dict(seed=seed,truth=truth.tolist(),start=initial.tolist(),
                 end=weights.tolist(),outcomes=outcome,
                 gate_passed=all(row['passed'] for row in outcome),births=0)
    save(output/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=49500)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--output',type=Path,default=Path('results/wave_echo_live'))
    parser.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    parser.add_argument('--no-view',action='store_true')
    parser.add_argument('--keep-open',action='store_true')
    args=parser.parse_args()
    state={'body':b'{}'}
    server=None
    def publish(data):
        state['body']=json.dumps(data).encode()
    if not args.no_view:
        server=serve(('127.0.0.1',args.port),state)
        print(f'http://127.0.0.1:{server.server_port}/',flush=True)
    try:
        report=train(args.seed,args.output,args.device,publish if server else None)
        print('Fixed-capacity transfer gate:',report['gate_passed'],'| births:',report['births'],flush=True)
        if server and args.keep_open:
            print('Experiment finished. Viewer stays open until Ctrl+C.',flush=True)
            while True:
                time.sleep(1.)
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()


if __name__=='__main__':
    main()
