"""Continuous online learning and guarded expansion of a single driven field."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .active_wave import save
from .echo_live import OBSERVED
from .live_development import serve
from .wave_cuda_general import CudaEngine
from .wave_echo_cascade import build, child_addresses, errors, optimize, predict, visible
from .wave_echo_growth import DECAY, GAIN, OLD_LIMIT, PHASES, eligible, gains

WIDTH=57
UPDATE_BATCH=10
PROBE_COUNT=72
NOISE=.009
BASELINE_FLOOR=NOISE**2
TARGET=.10
VERSION=1


def enlarge(x,width):
    return np.pad(x,((0,0),(0,0),(0,width-x.shape[-1])))


def measures(model,weights,data):
    return errors(model,weights,data)


def probes(rng, state, scale):
    source={}
    for name in PHASES:
        phase = rng.normal(0., .36 if name in ('phase','combined') else .06,(PROBE_COUNT,len(state)))
        gain = rng.uniform(.76,1.35,(PROBE_COUNT,len(state))) if name in ('amplitude','combined') else 1.
        noise = .105*(rng.normal(size=phase.shape)+1j*rng.normal(size=phase.shape))
        wave = (state+noise)*gain*np.exp(1j*phase*scale)
        source[name]=np.stack((wave.real,wave.imag),axis=1)
    return source


def observations(model,weights,source,horizon=1):
    out={}
    for p,x in source.items():
        y=x
        for _ in range(horizon):
            y=predict(model,weights,y)
        out[p]=(x,y[:,:,:7])
    return out


def learning_data(model,weights,source,rng):
    rows=[]
    for _ in range(UPDATE_BATCH):
        x=source[PHASES[int(rng.integers(len(PHASES)))]]
        x=x+rng.normal(0.,NOISE,x.shape)
        y=predict(model,weights,x)[:,:,:7]
        rows.append((x,y+rng.normal(0.,NOISE,y.shape)))
    return rows


def score(model,weights,data,observed=OBSERVED):
    return {p:float(np.mean((predict(model,weights,x)[:,:,observed]-y[:,:,observed])**2))
            for p,(x,y) in data.items()}


def protect(model,physical,forecast,archives):
    physical_damage=0.
    forecast_damage=0.
    for archive in archives:
        x=np.asarray(archive['x'])
        expected=np.asarray(archive['y'])
        floor=np.asarray(archive['floor'])
        for w,kind in ((physical,'physical'),(forecast,'forecast')):
            error=np.mean((predict(model,w,x)[:,:,OBSERVED]-expected)**2,axis=(0,1))
            damage=float(np.max(error/np.maximum(floor,BASELINE_FLOOR)-1))
            if kind=='physical':
                physical_damage=max(physical_damage,damage)
            else:
                forecast_damage=max(forecast_damage,damage)
    return max(physical_damage,forecast_damage)


def arc(model,physical,forecast,x):
    target=predict(model,physical,x)[:,:,OBSERVED]
    loss=np.mean((predict(model,forecast,x)[:,:,OBSERVED]-target)**2,axis=(0,1))
    return dict(x=x.tolist(),y=target.tolist(),floor=loss.tolist())


def stored(seed):
    rng=np.random.default_rng(seed)
    state=.29*(rng.normal(size=7)+1j*rng.normal(size=7))
    return dict(version=VERSION,seed=seed,round=0,routes=[],frequency=rng.uniform(.4,1.1,7).tolist(),
                physical=rng.uniform(.48,.72,4).tolist(),forecast=rng.uniform(.29,.45,4).tolist(),
                state=np.column_stack((state.real,state.imag)).tolist(),
                archives=[],history=[],excitation=.72,pump=0.,cost=0.)


class Loop:
    def __init__(self,engine,progress,capacity):
        self.engine=engine
        self.p=progress
        self.capacity=capacity
        self.f=np.asarray(progress['frequency'])
        self.routes=[tuple(v) for v in progress['routes']]
        self.actual=np.asarray(progress['physical'])
        self.forecast=np.asarray(progress['forecast'])
        state=np.asarray(progress['state'])
        self.wave=state[:,0]+1j*state[:,1]
        self.model,self.edges=build(self.f,self.routes,self.engine.field)
        self.observed=OBSERVED
        self.horizon=1

    def synchronize(self):
        self.p.update(routes=self.routes,physical=self.actual.tolist(),forecast=self.forecast.tolist(),
                      state=np.column_stack((self.wave.real,self.wave.imag)).tolist())

    def advance_state(self,rng):
        initial=np.stack((self.wave.real,self.wave.imag),axis=0)[None]
        true=self.model.emit(initial,self.actual,DECAY)[0]
        next_estimate=self.model.emit(initial,self.forecast,DECAY)[0]
        error=true-next_estimate
        # The accepted model's emitted wave is mixed back at its ports.
        feedback=.16*next_estimate+.11*error
        active=true+feedback
        before=float(np.sum(active**2))
        desired=.16*len(self.wave)
        if before>0:
            ratio=np.sqrt(desired/before)
            active*=np.clip(ratio,.76,1.32)
        self.p['pump']+=max(0.,float(np.sum(active**2))-before)
        x=active[0]+1j*active[1]
        # A registered bounded phase perturbation provides the next probe.
        self.wave=x*np.exp(1j*rng.normal(0.,.025,len(x)))

    def candidate(self,route,probe,train,blind,rng,horizon=1):
        model,edges=build(self.f,[*self.routes,route],self.engine.field)
        contact=float(rng.uniform(.12,.30))*self.p['excitation']
        real=np.r_[self.actual,contact]
        # The test contact is part of the same field copy. Learner sees the
        # outcomes but does not receive the value of the contact coefficient.
        spec={key:enlarge(x,len(model.frequency)) for key,x in probe.items()}
        independent={key:enlarge(x,len(model.frequency)) for key,x in blind.items()}
        train_extended={key:enlarge(x,len(model.frequency)) for key,x in train.items()}
        examples=learning_data(model,real,train_extended,rng)
        forecast=optimize(model,np.r_[self.forecast,.03],examples,lock=len(self.forecast))
        compact=[(x[:,:,:len(self.wave)],y) for x,y in examples]
        reference=optimize(self.model,self.forecast,compact)
        val=observations(model,real,spec,horizon)
        hold=observations(model,real,independent,horizon)
        clipped=lambda data:{k:(x[:,:,:len(self.wave)],y) for k,(x,y) in data.items()}
        closed=score(model,forecast,hold,self.observed)
        baseline=score(self.model,reference,clipped(hold),self.observed)
        validate=gains(score(self.model,reference,clipped(val),self.observed),score(model,forecast,val,self.observed))
        improvement=gains(baseline,closed)
        without=forecast.copy()
        without[-1]=0.
        ablated=gains(score(model,without,hold,self.observed),closed)
        previous=self.p['archives']
        damage=protect(model,real,forecast,previous)
        verdict=[]
        if not eligible(validate): verdict.append('проверка')
        if not eligible(improvement): verdict.append('перенос')
        if not eligible(ablated): verdict.append('абляция')
        if damage>OLD_LIMIT: verdict.append('память')
        return dict(route=route,model=model,edges=edges,physical=real,forecast=forecast,
                    validation=validate,gain=improvement,damage=damage,hold=closed,baseline=baseline,
                    verdict=verdict,merit=min(improvement[k] for k in PHASES[1:]))

    def step(self):
        self.p['round']+=1
        tick=self.p['round']
        rng=np.random.default_rng(np.random.SeedSequence([self.p['seed'],tick]))
        raw=self.wave.copy()
        probe,train,blind=[probes(rng,raw,self.p['excitation']) for _ in range(3)]
        current=observations(self.model,self.actual,blind)
        before=self.forecast.copy()
        self.forecast=optimize(self.model,before,learning_data(self.model,self.actual,train,rng))
        fixed=score(self.model,before,current)
        self_score=score(self.model,self.forecast,current)
        value=gains(fixed,self_score)
        relative=self_score['combined']/max(BASELINE_FLOOR,float(np.mean(abs(raw)**2)))
        candidates=[]
        accepted=None
        if relative < TARGET and len(self.wave)<self.capacity:
            options=child_addresses(self.routes)
            if self.routes:
                options=[(i,j,s) for i in range(3) for j in range(i+1,3) for s in (-1,1)]+options
            available=[route for route in options if route not in self.routes]
            rng.shuffle(available)
            for interface in available[:3]:
                candidates.append(self.candidate(interface,probe,train,blind,rng))
            good=[c for c in candidates if not c['verdict']]
            if good:
                accepted=max(good,key=lambda c:c['merit'])
        if accepted:
            # Save the pre-expansion wave response for future interference checks.
            self.p['archives'].append(arc(self.model,self.actual,self.forecast,probe['familiar'][:14]))
            self.routes.append(accepted['route'])
            self.model,self.edges=accepted['model'],accepted['edges']
            self.actual,self.forecast=accepted['physical'],accepted['forecast']
            self.wave=np.r_[self.wave,0j]
            self_score,fixed=accepted['hold'],accepted['baseline']
            self.p['excitation']=max(.60,.91*self.p['excitation'])
        else:
            self.p['excitation']=float(np.clip(self.p['excitation']*(1.07 if relative<TARGET else .94),.45,2.2))
        self.advance_state(rng)
        self.synchronize()
        self.p['cost']+=float(sum(np.sum(x*x) for source in (probe,train,blind) for x in source.values()))*(1+len(candidates))
        history=self.p['history']
        best=max(candidates,key=lambda c:c['merit'],default=None)
        damage=(accepted or best or {}).get('damage',0.)
        row=dict(stage=0,births=len(self.routes),damage=damage,held={p:dict(mse=v,best=fixed[p])
                 for p,v in self_score.items()})
        history.append(row)
        self.p['history']=history[-220:]
        m=len(self.wave)
        active=np.stack((self.wave.real,self.wave.imag),axis=0)[None]
        current_frame=visible(self.model,self.edges,self.actual,active,m-7,True)
        current_frame['metrics']['tick']=tick
        frame=dict(kind='cascade',field=current_frame,control=current_frame,live=True,self_loop=True,
                   step=m-7,total=self.capacity-7,round=tick,stage=0,
                   history=self.p['history'],mse=self_score['combined'],baseline_mse=fixed['combined'],
                   retained_damage=damage,spent=self.p['cost'],pump=self.p['pump'],
                   excitation=self.p['excitation'],admitted=accepted is not None,
                   decision='принята' if accepted else ', '.join((best or {}).get('verdict',[])) or 'обучение',
                   candidates=[dict(route=c['route'],gain=c['gain'],damage=c['damage'],deny=c['verdict'])
                               for c in candidates],notes=value)
        return frame


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8772)
    parser.add_argument('--seed',type=int,default=90570)
    parser.add_argument('--capacity',type=int,default=WIDTH)
    parser.add_argument('--rounds',type=int,default=0,help='0: run until Ctrl+C, including plateaus')
    parser.add_argument('--output',type=Path,default=Path('results/wave_self_loop'))
    args=parser.parse_args()
    if not 8<=args.capacity<=64 or args.rounds<0:
        parser.error('capacity must be 8–64 and rounds nonnegative')
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/'latest.json'
    progress=json.loads(path.read_text()) if path.exists() else stored(args.seed)
    if (progress['seed'],progress['version'])!=(args.seed,VERSION) or len(progress['physical'])+3>args.capacity:
        parser.error('checkpoint and command settings differ')
    engine=CudaEngine(args.output/'build')
    run=Loop(engine,progress,args.capacity)
    state={'body':b'{}'}
    server=serve(('127.0.0.1',args.port),state)
    print(f'http://127.0.0.1:{server.server_port}/ | CUDA sm_61 | Ctrl+C saves the last completed round',flush=True)
    print('Continuous phase feedback and candidate tests. No stop on a plateau.',flush=True)
    try:
        for _ in range(args.rounds) if args.rounds else iter(int,1):
            start=time.perf_counter()
            gpu=engine.profile.copy()
            frame=run.step()
            save(path,run.p)
            state['body']=json.dumps(frame).encode()
            transfer,kernel=engine.profile-gpu
            print(f"round {frame['round']} | births {frame['step']} | MSE {frame['mse']:.5g} "
                  f"| ref {frame['baseline_mse']:.5g} | probe {frame['excitation']:.2f} | {frame['decision']} "
                  f"| CUDA {kernel:.3f}s transfer {transfer:.3f}s total {time.perf_counter()-start:.3f}s",flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        engine.close()


if __name__=='__main__':
    main()
