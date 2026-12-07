"""Energy-accounted endogenous wave growth with prediction and transfer controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import save

ROOTS = 8
WIDTH_LIMIT = 96
WINDOW = 160
WINDOWS = 100
DEGREE = 6
GAMMA = .055
NOISE = .022
TARGET = .10
THROTTLE = .13
MAX_COUPLING = 1.8
INITIAL_KAPPA = .66
RESERVOIR = 3450.
PUMP = .29
GAP = .009
ADMIT = .0018
SEEDS = range(49200,49212)
MODES = ('thermostat','transfer','fixed_kappa','linear','frozen','fixed_n','scaled_power',
         'scaled_raw','scaled_fixed_n','extended_reservoir','high_noise')
STRICT = ('transfer','fixed_kappa','scaled_power','extended_reservoir')
SCALED = ('scaled_power','scaled_raw','scaled_fixed_n')


@dataclass
class Edge:
    i:int
    j:int
    k:int
    gain:float
    delay:float
    seed_gain:float


@dataclass
class Field:
    z:np.ndarray
    freq:np.ndarray
    damping:np.ndarray
    depth:np.ndarray
    active:np.ndarray
    edges:list[Edge]
    remaining:float = RESERVOIR
    external:float = 0.
    heat:float = 0.
    numeric:float = 0.
    plastic:np.ndarray = field(default_factory=lambda:np.empty(0,complex))
    initial:float = 0.
    kappa:float = INITIAL_KAPPA
    credit:float = 0.
    created:list = field(default_factory=list)
    aged:np.ndarray = field(default_factory=lambda:np.zeros(WIDTH_LIMIT,int))
    utility:np.ndarray = field(default_factory=lambda:np.ones(WIDTH_LIMIT))
    slept:int = 0


def initialize(rng):
    z=(.35+rng.random(ROOTS)*.09)*np.exp(2j*np.pi*rng.random(ROOTS))
    phi=rng.uniform(.12,1.15,ROOTS)
    triads=[]
    for k in range(ROOTS):
        i,j=sorted(rng.choice([n for n in range(ROOTS) if n!=k],2,replace=False))
        g=float(rng.uniform(.16,.34))
        triads.append(Edge(int(i),int(j),k,g,float(rng.uniform(.18,1.25)),g))
    return Field(z,phi,np.full(ROOTS,GAMMA),np.zeros(ROOTS,int),np.ones(ROOTS,bool),triads,
                 plastic=np.zeros(len(triads),complex),initial=float(np.sum(abs(z)**2)))


def coloring(field):
    groups=[]
    for idx,e in enumerate(field.edges):
        if not all(field.active[j] for j in (e.i,e.j,e.k)):
            continue
        used={e.i,e.j,e.k}
        for group,occupancy in groups:
            if not occupancy&used:
                group.append(idx)
                occupancy.update(used)
                break
        else:
            groups.append(([idx],used))
    return [np.asarray([[field.edges[i].i,field.edges[i].j,field.edges[i].k] for i in group]).T
            for group,_ in groups],[[group[i] for i in range(len(group))] for group,_ in groups]


def rotation(z,i,j,k,amplitude,phase):
    # The complex two-lane maps are unitary. Three local maps realize a
    # reciprocal triad with the appropriate sum-frequency phase.
    for left,pump,part in ((i,j,.25),(j,i,.50),(i,j,.25)):
        carrier=z[pump]*phase
        magnitudes=abs(carrier)
        angle=part*amplitude*magnitudes
        direction=carrier/np.maximum(magnitudes,1e-15)
        c=np.cos(angle)
        s=np.sin(angle)*direction
        pre,post=z[left].copy(),z[k].copy()
        z[left],z[k]=c*pre-s.conj()*post,s*pre+c*post


def prepared(field):
    cells,groups=coloring(field)
    weights=[np.array([field.edges[e].gain for e in g])*field.kappa for g in groups]
    phases=[np.exp(-1j*np.array([field.edges[e].delay for e in g])) for g in groups]
    return cells,weights,phases


def dynamics(field, plan, rng=None, *, nonlinear=True, scaled=False, variation=0., pump=True, noise=NOISE):
    z = field.z.copy()
    keep=field.active
    energy0=float(np.sum(abs(z)**2))
    z*=np.exp(1j*(field.freq+variation)-field.damping)*keep
    linear=z.copy()
    if nonlinear:
        for (i,j,k),weight,phase in zip(*plan):
            rotation(z,i,j,k,weight,phase)
    energy1=float(np.sum(abs(z)**2))
    work=0.
    if pump:
        length=int(keep.sum())
        demand=PUMP*(length/ROOTS if scaled else 1.)
        if scaled:
            work=demand
            field.external+=work
        else:
            work=min(demand,field.remaining)
            field.remaining-=work
        if work>0:
            shares=np.maximum(.12,field.utility[:len(z)])*keep
            shares/=shares.sum()
            vacancy=abs(z)<1e-14
            phase=z/np.maximum(abs(z),1e-14)
            phase[vacancy]=np.exp(2j*np.pi*rng.random(vacancy.sum()))
            fluct=np.minimum(shares*work,noise**2)*keep
            steady=shares*work-fluct
            z=phase*np.sqrt(abs(z)**2+steady)+1j*phase*rng.choice((-1.,1.),size=len(z))*np.sqrt(fluct)
    energy2=float(np.sum(abs(z)**2))
    if pump:
        field.heat += energy0-float(np.sum(abs(linear)**2))
        field.numeric=max(field.numeric,abs(energy2-energy1-work),
                          abs(energy1-float(np.sum(abs(linear)**2))))
    return z


def local_pairs(field):
    n=len(field.z)
    graph=[set() for _ in range(n)]
    for e in field.edges:
        if field.active[e.k]:
            for x,y in ((e.i,e.j),(e.i,e.k),(e.j,e.k)):
                if field.active[x] and field.active[y]:
                    graph[x].add(y)
                    graph[y].add(x)
    triples={(e.i,e.j,e.k) for e in field.edges}
    selected=[]
    for k,edges in enumerate(graph):
        if not field.active[k]:
            continue
        # Neighborhood memory stays bounded. Two-hop parent candidates let a
        # newly expressed port propose its own descendants without a stage list.
        first=sorted(edges,key=lambda a:(-field.utility[a],a))[:DEGREE]
        for a in range(len(first)):
            for b in range(a+1,len(first)):
                i,j=sorted((first[a],first[b]))
                if (i,j,k) not in triples:
                    selected.append((i,j,k))
        # A root can see local products of itself with a direct neighbor;
        # reciprocal tests afterwards measure effects on its neighborhood.
        for j in first:
            if not any(x[0]==min(k,j) and x[1]==max(k,j) and x[2]==k for x in triples):
                selected.append((min(k,j),max(k,j),k))
    return selected


def fit_held(x,y):
    a,b=np.asarray(x),np.asarray(y)
    base=np.sum(abs(a[:64])**2,axis=0)+1e-9
    return np.sum(a[:64].conj()*b[:64],axis=0)/base


def candidate_report(field,old,true,pred,active):
    candidates=local_pairs(field)
    if not candidates:
        return None
    i,j,k=np.array(candidates).T
    products=old[:,i]*old[:,j]
    residual=(true-pred)[:,k]
    gains=fit_held(products,residual)
    estimate=products*gains
    scale=np.maximum(1e-7,np.mean(abs(true[:64,k])**2,0))
    advantage=abs(residual)**2-abs(residual-estimate)**2
    familiar=advantage[64:96].mean(0)/scale
    stress=advantage[96:].mean(0)/scale
    # Compare independent windows after the localized phase perturbation.
    both=np.minimum(advantage[96:128].mean(0),advantage[128:].mean(0))/scale
    score=np.minimum(stress,both)+.1*np.maximum(familiar,0)
    idx=int(np.argmax(score)) if active else int(np.argmax(np.mean(abs(estimate[64:96])**2,0)))
    return (int(i[idx]),int(j[idx]),int(k[idx]),float(stress[idx]),float(familiar[idx]),float(both[idx]))


def fork_error(field,born,phase_shift):
    if not field.active[born] or len(field.z)<=born:
        return 0.
    live=prepared(field)
    masked=[tuple(np.array(a,copy=True) for a in region) for region in live]
    for i,cells in enumerate(masked[0]):
        muted=np.any(cells==born,axis=0)
        masked[1][i][muted]=0.
    first=field.z.copy()
    first[born] *= np.exp(1j*phase_shift)
    last=field.z
    second=first.copy()
    for _ in range(7):
        field.z=first
        first=dynamics(field,live,pump=False)
        field.z=second
        second=dynamics(field,masked,pump=False)
    field.z=last
    return float(np.linalg.norm((first-second)[:ROOTS])/
                 max(1e-8,np.linalg.norm(first[:ROOTS])))


def add(field,event,stage,rng,learning=True):
    i,j,receiver,gain,familiar,certified=event
    if len(field.z)>=WIDTH_LIMIT or field.remaining<.01:
        return False
    k=len(field.z)
    frequency=(field.freq[i]+field.freq[j]+float(rng.normal(0,.014)))%(2*np.pi)
    depth=1+max(field.depth[i],field.depth[j])
    start=.0008
    field.remaining-=start
    field.z=np.r_[field.z,np.sqrt(start)*np.exp(2j*np.pi*rng.random())]
    field.freq=np.r_[field.freq,frequency]
    field.damping=np.r_[field.damping,GAMMA*(.70 if depth>=2 else 1.)]
    field.depth=np.r_[field.depth,depth]
    field.active=np.r_[field.active,True]
    g=.24 if learning else .17
    field.edges.append(Edge(i,j,k,g,float(rng.uniform(.18,1.25)),g))
    # A small reciprocal contact links the new location back to the
    # neighborhood whose own residual proposed the birth.
    if receiver not in (i,j):
        field.edges.append(Edge(min(k,i),max(k,i),receiver,.13,.42,.13))
    field.plastic=np.r_[field.plastic,np.zeros(len(field.edges)-len(field.plastic),complex)]
    field.created.append(dict(port=k,parents=[i,j],target=receiver,depth=int(depth),tick=stage*WINDOW,
                              validation_gain=gain,familiar_gain=familiar,independent_gain=certified))
    return True


def spectral_proxy(field):
    modes=np.flatnonzero(field.active)
    if len(modes)<3:
        return 0.
    position={int(a):i for i,a in enumerate(modes)}
    weights=np.zeros((len(modes),len(modes)))
    for e in field.edges:
        if all(x in position for x in (e.i,e.j,e.k)):
            for a,b in ((e.i,e.k),(e.j,e.k)):
                i,j=position[a],position[b]
                weights[i,j]+=e.gain
                weights[j,i]+=e.gain
    spectrum=np.linalg.eigvalsh(np.diag(weights.sum(1))-weights)
    low,high=[np.sum(np.exp(-t*spectrum)) for t in (1.,4.)]
    return float(max(0.,-2*np.log(high/low)/np.log(4.)))


def information(window):
    # Held log-score gain for a Gaussian linear predictor on the same eight
    # observed channels throughout. This is only a model-based proxy.
    base=window[:,:ROOTS]
    values=np.column_stack((base.real,base.imag))
    if np.mean(values**2)<1e-8:
        return 0.
    d=4
    x,y=values[:-d],values[d:]
    pivot=len(x)//2
    x=np.column_stack((np.ones(len(x)),x))
    mean=y[:pivot].mean(0)
    w=np.linalg.solve(x[:pivot].T@x[:pivot]+.045*np.eye(x.shape[1]),x[:pivot].T@y[:pivot])
    mse=np.mean((x[pivot:]@w-y[pivot:])**2,axis=0)
    ref=np.mean((y[pivot:]-mean)**2,axis=0)
    return float(.5*np.mean(np.log2(np.maximum(ref,1e-9)/np.maximum(mse,1e-9))))


def attempt(seed,mode):
    start=perf_counter()
    rng=np.random.default_rng(seed)
    f=initialize(rng)
    total_reservoir=RESERVOIR*(2 if mode=='extended_reservoir' else 1)
    f.remaining=total_reservoir
    trace=[]
    wet_last=0
    score_ops=0
    initial_error=None
    previously=set()
    certified_ever=set()
    for epoch in range(WINDOWS):
        cells=prepared(f)
        n=len(f.z)
        if f.edges:
            left,right,receive=np.array([[e.i,e.j,e.k] for e in f.edges]).T
        else:
            left=right=receive=np.zeros(0,int)
        prev=np.empty((WINDOW,n),complex)
        actual=np.empty_like(prev)
        prediction=np.empty_like(prev)
        kick=np.zeros(n)
        kick[(epoch*3)%n]=.08 if epoch%3 else -.09
        for tick in range(WINDOW):
            z_before=f.z
            expected=z_before*np.exp(1j*f.freq-f.damping)
            errors=expected.copy()
            np.add.at(errors,receive,f.plastic*(z_before[left]*z_before[right]))
            z_after=dynamics(f,cells,rng,nonlinear=mode!='linear',scaled=mode in SCALED,
                             variation=kick*(tick>=96),noise=.22 if mode=='high_noise' else NOISE)
            prev[tick],actual[tick],prediction[tick]=z_before,z_after,errors
            f.z=z_after
        # Error is a balanced difference port. Multiplication by two below
        # expresses the error as a normalized sum in the original signal units.
        residue=(actual-prediction)/np.sqrt(2)
        energy=max(1e-9,np.mean(abs(actual)**2))
        familiar=2*np.mean(abs(residue[64:96])**2)/energy
        stress=2*np.mean(abs(residue[96:])**2)/energy
        if initial_error is None:
            initial_error=float(familiar)
        if mode not in ('fixed_kappa','frozen'):
            f.kappa=float(np.clip(f.kappa+THROTTLE*(TARGET-stress),.04,MAX_COUPLING))
        if mode not in ('linear','frozen'):
            for idx,e in enumerate(f.edges):
                if not all(f.active[j] for j in (e.i,e.j,e.k)):
                    continue
                product=prev[:64,e.i]*prev[:64,e.j]
                local=((actual-prediction)[:64,e.k]@product.conj())/(np.sum(abs(product)**2)+.05)
                f.plastic[idx]=.96*f.plastic[idx]+.12*local
                # Clamp the physical strength. The update uses the same
                # coactivation that changes the local prediction error.
                e.gain=float(np.clip(e.gain+.023*np.real(local)-.006*(e.gain-e.seed_gain),.03,.67))
        for k in range(ROOTS,n):
            if f.active[k]:
                f.utility[k]=np.clip(.94*f.utility[k]+.06*np.mean(abs(actual[:,k])**2)/max(energy,1e-9),.12,2.)
                if np.mean(abs(actual[:,k])**2) < NOISE**2*.38:
                    f.aged[k]+=1
                else:
                    f.aged[k]=0
                if f.aged[k]>=6 and not any(e.k>k and f.active[e.k] and k in (e.i,e.j) for e in f.edges):
                    f.active[k]=False
                    # A dying mode dissipates its remaining stored energy.
                    f.heat+=float(abs(f.z[k])**2)
                    f.z[k]=0.
                    f.slept+=1
        if mode not in ('fixed_n','scaled_fixed_n') and epoch>=5:
            f.credit+=.36*max(0.,(TARGET-stress)/TARGET)
            gating=mode in STRICT
            if f.credit>=1 and (not gating or stress-familiar>GAP):
                proposal=candidate_report(f,prev,actual,prediction,gating)
                score_ops+=len(local_pairs(f))*WINDOW
                if proposal is not None:
                    _,_,_,fresh,old,cert=proposal
                    parents=proposal[:2]
                    if not gating or (cert>ADMIT and fresh>ADMIT and old>-.001 and parents not in previously):
                        if add(f,proposal,epoch,rng,learning=mode!='frozen'):
                            previously.add(parents)
                            f.credit-=1.
                            wet_last=epoch
                f.credit=min(1.8,f.credit)
        if epoch%10==9 or epoch==WINDOWS-1:
            energized=float(np.sum(abs(f.z)**2))
            causal=set()
            if energized>.01 and mode!='linear':
                for port in f.created:
                    index=port['port']
                    if f.active[index] and min(fork_error(f,index,.38),fork_error(f,index,-.38))>.008:
                        causal.add(index)
            verified={p['port'] for p in f.created if p['port'] in causal and p['independent_gain']>ADMIT
                      and p['validation_gain']>ADMIT and p['familiar_gain']>-.001}
            retained=len(verified&certified_ever)
            certified_ever.update(verified)
            snapshot=dict(tick=(epoch+1)*WINDOW,modes=int(f.active.sum()),allocated=len(f.z),
                          kappa=f.kappa,error_familiar=float(familiar),error_shifted=float(stress),
                          energy=energized,remaining=f.remaining,external=f.external,
                          depth=int(np.max(f.depth[f.active])),linear_bits=information(actual),
                          graph_dimension=spectral_proxy(f),causal=len(causal),verified=len(verified),
                          retained=retained)
            trace.append(snapshot)
    alive=[m for m in f.created if f.active[m['port']]]
    effects=[min(fork_error(f,row['port'],.38),fork_error(f,row['port'],-.38)) if mode!='linear' else 0. for row in alive]
    total_budget=f.initial+total_reservoir+f.external
    conservation=abs(total_budget-f.remaining-np.sum(abs(f.z)**2)-f.heat)
    for record,effect in zip(alive,effects):
        record['frozen_action_effect']=effect
    return dict(seed=seed,mode=mode,trace=trace,births=f.created,dead=f.slept,
                functional=int(np.sum(np.array(effects)>.008)),last_birth=int(wet_last*WINDOW),
                quality=trace[-1],peak_verified=max(r['verified'] for r in trace),
                peak_depth=max(r['depth'] for r in trace),runtime_seconds=perf_counter()-start,
                initial_noise_error=initial_error,
                worst_step_energy_residual=f.numeric,
                overall_energy_residual=float(conservation),candidate_evaluations=score_ops,
                snapshot=dict(real=f.z.real.tolist(),imag=f.z.imag.tolist(),frequency=f.freq.tolist(),
                              active=f.active.tolist(),edges=[e.__dict__ for e in f.edges]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    root=Path('results/wave_endogenous_growth')/('pilot' if args.pilot else 'blind')
    root.mkdir(exist_ok=True,parents=True)
    seeds=range(49100,49102) if args.pilot else SEEDS
    modes=('thermostat','transfer','fixed_kappa','linear','scaled_power') if args.pilot else MODES
    protocol=dict(seeds=list(seeds),modes=list(modes),noise_kick=NOISE,target=TARGET,windows=WINDOWS,window=WINDOW,
                  cap=WIDTH_LIMIT,reservoir=RESERVOIR,code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    p=root/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:
        raise ValueError('Existing closed-field run under a different protocol')
    save(p,protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(s,m,pool.submit(attempt,s,m)) for s in seeds for m in modes if not (root/f'{s}-{m}.json').exists()]
        for s,m,result in jobs:
            row=result.result()
            save(root/f'{s}-{m}.json',row)
            print(s,m,row['quality']['modes'],row['quality']['depth'],row['functional'],row['last_birth'],flush=True)
    stats={}
    for m in modes:
        rows=[json.loads((root/f'{s}-{m}.json').read_text()) for s in seeds]
        stats[m]=dict(n=len(rows),mean={k:float(np.mean([r['quality'][k] for r in rows])) for k in rows[0]['quality']},
                      functions=float(np.mean([r['functional'] for r in rows])),
                      mean_births=float(np.mean([len(r['births']) for r in rows])),
                      mean_peak_depth=float(np.mean([r['peak_depth'] for r in rows])),
                      mean_peak_verified=float(np.mean([r['peak_verified'] for r in rows])),
                      runtime=float(np.mean([r['runtime_seconds'] for r in rows])),
                      last_birth_median=float(np.median([r['last_birth'] for r in rows])),
                      positive_function_starts=sum(r['functional']>0 for r in rows),
                      max_energy_error=max(r['overall_energy_residual'] for r in rows))
    save(root/'summary.json',stats)


if __name__=='__main__':
    main()
