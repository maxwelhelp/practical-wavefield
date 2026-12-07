"""A self-observing wave field with finite internal energy and guarded expansion."""
import argparse
from itertools import count, islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import save
from .echo_live import OBSERVED
from .live_development import serve
from .wave_cuda_general import CudaEngine
from .wave_echo_cascade import build, child_addresses, optimize, predict, visible
from .wave_echo_growth import DECAY, OLD_LIMIT, PHASES, gains
from .wave_self_loop import Loop, arc, learning_data, observations, probes, protect, score, stored

VERSION=1
MIN_INTENSITY=.025
TARGET_INTENSITY=.115
MIN_ENERGY=.012
EXPAND_LIMIT=.05
TARGET_ENERGY=.08
PUMP_ENERGY=.03
MASTER_LIMIT=.022
MASTER_ROUNDS=3
MIN_EFFECT=3e-6
EXPANSION_COST=.08
BIRTH_COST=.15
TEST_COST=.0018


def intensity(wave):
    return float(np.sum(abs(wave)**2))


def account(p, old, proposal, floor=0., freq=None):
    """Settle internal motion with a nonnegative reservoir and irreversible losses."""
    freq=np.ones(len(proposal)) if freq is None else np.asarray(freq)[:len(proposal)]
    have=float(np.sum(np.abs(proposal)**2*freq))
    available=max(0.,p['reserve'])
    usable=min(have, old+available)
    if have>usable and have>0.:
        proposal=proposal*np.sqrt(usable/have)
    if usable>=old:
        p['reserve']-=usable-old
    else:
        p['heat']+=old-usable
    increase=max(0.,min(floor-usable,p['reserve']))
    if increase>0 and usable>1e-20:
        proposal=proposal*np.sqrt((usable+increase)/usable)
        p['reserve']-=increase
    p['reserve']=max(0.,p['reserve'])
    return proposal


def spend(p, amount, destination):
    if not p['reserve']>=amount:
        return False
    p['reserve']-=amount
    p[destination]+=amount
    return True


class InternalLoop(Loop):
    def __init__(self,engine,progress,capacity):
        super().__init__(engine,progress,capacity)
        self.reference_f=np.asarray(progress['reference_frequency'])
        self.delay=[]
        self.delta=[]
        self.observed=tuple(range(7))
        self.horizon=1

    def freqs(self):
        return np.asarray(self.model.frequency)[:len(self.wave)]

    def free_energy(self,wave):
        f=self.freqs()
        return float(np.sum(np.abs(wave)**2*f[:len(wave)]))

    def delta_read(self,x):
        L=len(self.observed)
        if not self.delta:
            return np.zeros((len(x),2,L))
        f=x[:,:,self.observed].reshape(len(x),-1)
        m=f.shape[1]
        C=[]; D=[]
        for c,d in self.delta:
            cc=np.zeros((c.shape[0],m)); n=min(m,c.shape[1]); cc[:,:n]=c[:,:n]; C.append(cc)
            L0=d.shape[2]
            dd=np.zeros((d.shape[0],2,L)); k=min(L,L0); dd[:,:,:k]=d[:,:,:k]; D.append(dd)
        C=np.vstack(C); D=np.concatenate(D,axis=0)
        sim=f@C.T/(np.linalg.norm(f,axis=1)[:,None]*np.linalg.norm(C,axis=1)[None,:]+1e-9)
        idx=sim.argmax(axis=1)
        return D[idx].reshape(len(x),2,L)

    def cscore(self,model,weights,data):
        out={}
        for p,(x,y) in data.items():
            pred=predict(model,weights,x)[:,:,self.observed]+self.delta_read(x)
            out[p]=float(np.mean((pred-y[:,:,self.observed])**2))
        return out

    def settle(self):
        live=np.stack((self.wave.real,self.wave.imag),axis=0)[None]
        real=self.model.emit(live,self.actual,DECAY)[0]
        model=self.model.emit(live,self.forecast,DECAY)[0]
        amplitude=real[0]+1j*real[1]
        return_wave=(model[0]+1j*model[1])-self.wave
        delayed=self.delay[0] if self.delay else self.wave
        if len(delayed)<len(self.wave):
            delayed=np.r_[delayed,np.zeros(len(self.wave)-len(delayed),complex)]
        self.delay=(self.delay+[self.wave.copy()])[-4:]
        mixed=amplitude+.16*return_wave+.08*delayed
        power=np.abs(mixed)**2
        theta2=max(float(np.median(power)),1e-6)
        mixed=mixed+.2*(power-theta2)*(1-power)*mixed
        # The field's own relative phases perturb the next observation.
        phases=np.angle(mixed)
        mixed*=np.exp(.021j*np.sin(2*phases-np.roll(phases,1)))
        self.wave=account(self.p,self.free_energy(self.wave),mixed,PUMP_ENERGY,self.freqs())

    def compress(self,proposal,bank):
        admitted=score(self.model,self.forecast,bank)
        new=score(self.model,proposal,bank)
        if any(new[k]>admitted[k]+2e-7 for k in PHASES):
            proposal=self.forecast.copy()
            new=admitted
        options=np.flatnonzero(np.abs(proposal)>1e-9)
        options=options[options<len(proposal)-1]
        if len(options):
            i=int(options[np.argmin(abs(proposal[options]))])
            scratch=proposal.copy()
            scratch[i]=0.
            reduced=score(self.model,scratch,bank)
            if all(reduced[k]<=new[k]+2e-7 for k in PHASES):
                if protect(self.model,self.actual,scratch,self.p['archives'])<=OLD_LIMIT:
                    proposal=scratch
        return proposal

    def expand(self):
        p=self.p
        if p['reserve']<EXPANSION_COST:
            return False
        scale=p['scale']*1.0015
        expanded,edges=build(self.reference_f/scale,self.routes,self.engine.field)
        if protect(expanded,self.actual,self.forecast,p['archives'])>EXPAND_LIMIT:
            return False
        if not spend(p,EXPANSION_COST,'expansion_work'):
            return False
        self.f=self.reference_f/scale
        self.model,self.edges=expanded,edges
        p['frequency']=self.f.tolist()
        p['scale']=scale
        return True

    def step(self):
        p=self.p
        p['round']+=1
        tick=p['round']
        rng=np.random.default_rng(np.random.SeedSequence([p['seed'],tick,793]))
        # Each bank is a set of virtual probes of the live state, not an external data stream.
        validation,train,blind=[probes(rng,self.wave,p['excitation']) for _ in range(3)]
        validate=observations(self.model,self.actual,validation,self.horizon)
        held=observations(self.model,self.actual,blind,self.horizon)
        previous=self.forecast.copy()
        reference=self.cscore(self.model,previous,held)
        if spend(p,TEST_COST,'probe_heat'):
            fitted=optimize(self.model,previous,learning_data(self.model,self.actual,train,rng))
            self.forecast=self.compress(fitted,validate)
            if score(self.model,self.forecast,held)['combined']>score(self.model,previous,held)['combined']:
                self.forecast=previous.copy()
        actual=self.cscore(self.model,self.forecast,held)
        if actual['combined']<1e-5 and self.horizon<1:
            self.horizon+=1
        signal=self.free_energy(self.wave)/len(self.wave)
        level=actual['combined']/max(signal,1e-8)
        generalizes=signal>=0.9*MIN_ENERGY and level<=MASTER_LIMIT
        p['mastered']=p['mastered']+1 if generalizes else 0
        unlocked=(p['round']%2==0 and len(self.wave)<self.capacity
                  and p['reserve']>=EXPANSION_COST+TEST_COST+BIRTH_COST)
        expanded=False
        candidates=[]
        selected=None
        rejected=[]
        control_model,control_edges,control_weights=self.model,self.edges,self.actual
        previous_state=self.wave.copy()
        if unlocked:
            # Frontier probe: of several shifted regimes take the one the current forecast fails most.
            worst=None; worst_err=-1.
            for _ in range(3):
                delta=np.pi*(.5+.5*rng.random())
                shifted=self.wave*np.exp(1j*delta)
                a1,a2,a3=[probes(rng,shifted,p['excitation']) for _ in range(3)]
                obs=observations(self.model,self.actual,a3)
                err=score(self.model,self.forecast,obs)['combined']
                if err>worst_err:
                    worst=(a1,a2,a3); worst_err=err
            nval,ntrain,nblind=worst
            expanded=False
            if len(self.wave)<self.capacity:
                options=child_addresses(self.routes)
                options=[q for q in options if q not in self.routes]
                rng.shuffle(options)
                for route in options[:2]:
                    if not spend(p,TEST_COST,'probe_heat'):
                        break
                    proposal=self.candidate(route,nval,ntrain,nblind,rng,self.horizon)
                    effect=max(1e-9,0.1*proposal['baseline']['combined'])
                    if any(proposal['baseline'][k]-proposal['hold'][k]<effect for k in PHASES[1:]):
                        proposal['verdict'].append('эффект ниже порога')
                    candidates.append(proposal)
                permitted=[c for c in candidates if 'память' not in c['verdict'] and c['merit']>0]
                if permitted and p['reserve']>=BIRTH_COST:
                    selected=max(permitted,key=lambda c:c['merit'])
        if selected:
            expanded=self.expand()
            p['archives'].append(arc(self.model,self.actual,self.forecast,validation['familiar'][:14]))
            spend(p,BIRTH_COST,'expansion_work')
            self.routes.append(selected['route'])
            self.model,self.edges=selected['model'],selected['edges']
            self.actual,self.forecast=selected['physical'],selected['forecast']
            self.wave=np.r_[self.wave,0.1+0j]
            self.p['reserve']=max(0.,self.p['reserve']-.01*float(self.freqs()[-1]))
            if expanded:
                self.model,self.edges=build(self.f,self.routes,self.engine.field)
            reference,actual=selected['baseline'],selected['hold']
            p['mastered']=0
            p['excitation']=max(.6,p['excitation']*.91)
        elif unlocked:
            p['excitation']=min(1.8,p['excitation']*1.025)
        best=max(candidates,key=lambda c:c['merit'],default=None)
        if best:
            rejected=best['verdict']
        for phase,(x,y) in held.items():
            f=x[:,:,self.observed].reshape(len(x),-1)
            delta=y[:,:,self.observed]-predict(self.model,self.forecast,x)[:,:,self.observed]
            self.delta.append((f,delta.reshape(len(x),2,len(self.observed))))
        self.delta=self.delta[-200:]
        self.settle()
        coh=np.array([np.real(self.wave[i]*self.wave[j]*np.conj(self.wave[k]))
                      for i,j,k in self.edges])
        self.actual=np.clip(self.actual+0.01*(coh-0.1*self.actual),0.,1.2)
        self.synchronize()
        recycle=min(p['heat'],.5*p['reserve'])
        p['heat']-=recycle
        p['reserve']+=recycle
        p['balance']=p['initial_total']-(self.free_energy(self.wave)+p['reserve']+p['heat']
                                        +p['probe_heat']+p['expansion_work'])
        p['history'].append(dict(stage=0,births=len(self.wave)-7,damage=(selected or best or {}).get('damage',0.),
                                 held={k:dict(mse=v,best=reference[k]) for k,v in actual.items()}))
        p['history']=p['history'][-220:]
        def field(model,edges,weights,w):
            x=np.stack((w.real,w.imag),axis=0)[None]
            drawn=visible(model,edges,weights,x,len(w)-7,True)
            drawn['metrics']['tick']=tick
            drawn['waves']=np.column_stack((w.real,w.imag)).tolist()
            return drawn
        if p['reserve']<TEST_COST:
            decision='запас исчерпан'
        elif selected:
            decision='мода принята'
        elif len(self.wave)>=self.capacity:
            decision='достигнут предел памяти'
        elif not unlocked:
            decision='обучение / проверка устойчивости'
        elif rejected:
            decision=', '.join(rejected)
        elif expanded:
            decision='внутреннее расширение'
        else:
            decision='расширение отклонено'
        e=np.abs(self.wave)**2; tot=float(e.sum())+1e-12
        pr=tot*tot/(float(np.sum(e*e))+1e-12)
        pn=e/tot
        ent=-float(np.sum(pn*np.log(pn+1e-12)))
        return dict(kind='cascade',live=True,self_loop=True,internal=True,
                    complexity=dict(pr=pr,entropy=ent),
                    field=field(self.model,self.edges,self.actual,self.wave),
                    control=field(control_model,control_edges,control_weights,previous_state),
                    step=len(self.routes),total=self.capacity-7,round=tick,stage=0,history=p['history'],
                    mse=actual['combined'],baseline_mse=reference['combined'],
                    retained_damage=(selected or best or {}).get('damage',0.),
                    spent=p['probe_heat']+p['expansion_work'],reserve=p['reserve'],heat=p['heat'],
                    scale=p['scale'],mastered=p['mastered'],effective=int(np.count_nonzero(self.forecast)),
                    signal=self.free_energy(self.wave),expanded=expanded,admitted=selected is not None,decision=decision)


def initialise(seed,reserve):
    p=stored(seed)
    del p['pump'],p['cost']
    p.update(internal_version=VERSION,reserve=reserve,reference_frequency=p['frequency'],
             initial_total=reserve+float(np.sum(np.sum(np.asarray(p['state'])**2,axis=1)
                                                  *np.asarray(p['frequency']))),heat=0.,
             mastered=0,scale=1.,probe_heat=0.,expansion_work=0.,balance=0.)
    return p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8773)
    parser.add_argument('--seed',type=int,default=90570)
    parser.add_argument('--capacity',type=int,default=56)
    parser.add_argument('--reserve',type=float,default=150.)
    parser.add_argument('--rounds',type=int,default=0)
    parser.add_argument('--output',type=Path,default=Path('results/wave_internal'))
    args=parser.parse_args()
    if not 8<=args.capacity<=64 or args.rounds<0 or not np.isfinite(args.reserve) or args.reserve<0:
        parser.error('invalid capacity, reserve or rounds')
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/'latest.json'
    p=json.loads(path.read_text()) if path.exists() else initialise(args.seed,args.reserve)
    if (p.get('internal_version'),p['seed'])!=(VERSION,args.seed) or len(p['state'])>args.capacity:
        parser.error('checkpoint belongs to a different experiment')
    engine=CudaEngine(args.output/'build')
    loop=InternalLoop(engine,p,args.capacity)
    state={'body':b'{}'}
    server=serve(('127.0.0.1',args.port),state)
    print(f'http://127.0.0.1:{server.server_port}/ | P40 CUDA | initial internal reserve {p["reserve"]:.3f}',flush=True)
    try:
        for _ in (islice(count(),args.rounds) if args.rounds else count()):
            begin=perf_counter()
            frame=loop.step()
            save(path,p)
            state['body']=json.dumps(frame).encode()
            print(f"round {p['round']} | births {frame['step']} | MSE {frame['mse']:.3g} "
                  f"| compact {frame['effective']} | scale {p['scale']:.4f} "
                  f"| field {frame['signal']:.3f} | reserve {p['reserve']:.3f} "
                  f"| balance {p['balance']:+.1e} | pr {frame['complexity']['pr']:.1f} "
                  f"| {frame['decision']} | {perf_counter()-begin:.2f}s",flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        engine.close()


if __name__=='__main__':
    main()
