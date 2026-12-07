"""Sequential causal admission through five reusable measured ports."""
import argparse
import json
from collections import Counter
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .active_wave import save
from .echo_live import OBSERVED, wave_data
from .wave_echo import TRIADS, operators
from .wave_echo_fast import FastField
from .wave_echo_growth import ADDRESS, BATCH, DECAY, GAIN, OLD_LIMIT, PHASES, eligible, gains

DEPTH=5
SEEDS=range(90320,90332)
UPDATES=38
NOISE=.013
PILOT=.55
MAX_GAIN=1.25


def build(freq, routes, factory=FastField):
    frequency=list(freq)
    triples=list(TRIADS)
    for i,j,sign in routes:
        triples.append((i,j,len(frequency)))
        frequency.append(frequency[i]+sign*frequency[j])
    orders=[(g,c,s*routes[g-4][2] if g>=4 and c[1][0]==1 else s)
            for g,c,s in operators(tuple(triples))]
    return factory(np.asarray(frequency),orders),triples


def child_addresses(accepted):
    if not accepted:
        return ADDRESS
    last=6+len(accepted)
    return [(last,root,sign) for root in range(3) for sign in (-1,1)]


def bank(seed,key,n,accepted,truth,emitter,true_weights,condition,
         act=True):
    rng=np.random.default_rng(np.random.SeedSequence([seed,key]))
    input_waves=wave_data(rng,n,condition)
    hidden=np.zeros((n,2,len(truth)))
    model_hidden=np.zeros((n,2,len(accepted)))
    if accepted:
        parent=len(accepted)-1
        route=accepted[parent]
        roots=input_waves[:,0]+1j*input_waves[:,1]
        # This is an actuator command at the learned port. Its phase uses
        # only measured roots, and its energy is the same in the mute control.
        _,i,sign=route
        pilot=PILOT*np.exp(1j*sign*np.angle(roots[:,i]))
        if act:
            model_hidden[:,0,parent],model_hidden[:,1,parent]=pilot.real,pilot.imag
            if accepted[:len(truth)]==truth[:len(accepted)] and parent<len(truth):
                hidden[:,0,parent],hidden[:,1,parent]=pilot.real,pilot.imag
    planted=np.concatenate((input_waves,hidden),axis=-1)
    y=emitter.emit(planted,true_weights,DECAY)[:,:,:7]
    y=y+NOISE*rng.normal(size=y.shape)
    x=np.concatenate((input_waves,model_hidden),axis=2)
    return x,y


def predict(model,w,x):
    if x.shape[-1]<len(model.frequency):
        x=np.pad(x,((0,0),(0,0),(0,len(model.frequency)-x.shape[-1])))
    return model.emit(x,w,DECAY)


def optimize(model,x0,records,lock=0):
    w=x0.copy()
    m,v=np.zeros_like(w),np.zeros_like(w)
    for tick,(x,y) in enumerate(records,1):
        a=np.pad(x,((0,0),(0,0),(0,len(model.frequency)-x.shape[-1])))
        b=np.pad(y,((0,0),(0,0),(0,len(model.frequency)-y.shape[-1])))
        g=model.gradient(a,b,w,DECAY,OBSERVED)
        g[:lock]=0
        m=.9*m+.1*g
        v=.97*v+.03*g*g
        w=np.clip(w-.035*(m/(1-.9**tick))/(np.sqrt(v/(1-.97**tick))+1e-8),0.,MAX_GAIN)
    return w


def errors(model,w,records):
    return {p:float(np.mean((predict(model,w,x)[:,:,OBSERVED]-y[:,:,OBSERVED])**2))
            for p,(x,y) in records.items()}


def parent_connections(edges,component):
    return [component in edge for edge in edges]


def visible(model, edges, weights, probe, depth, candidate):
    z=predict(model,weights,probe)[0]
    return dict(waves=z.T.tolist(),frequency=model.frequency.tolist(),depth=([0]*7+list(range(1,depth+1))),
                edges=[dict(i=i,j=j,k=k,gain=float(w)) for (i,j,k),w in zip(edges,weights)],
                births=[dict(port=port) for port in range(7,7+depth)] if candidate else [],
                metrics=dict(verified=list(range(7,7+depth)),tick=depth))

def rank(benefit):
    return min(benefit[k] for k in PHASES[1:]) if benefit['familiar']>=-OLD_LIMIT else -np.inf


def one_attempt(item, *, depth=DEPTH, idle=1, energy_limit=float("inf"), publish=None, engine=None):
    seed,mode,check,*capture=item
    rng=np.random.default_rng(seed)
    f=rng.uniform(.47,.78,7)
    core=rng.uniform(.53,.78,4)
    truth=[]
    if mode=='chain':
        for level in range(depth):
            options=child_addresses(truth)
            truth.append(options[rng.integers(len(options))])
    make=FastField if engine is None else engine.field
    emitter,correct=build(f,truth,make)
    true_w=np.r_[core,rng.uniform(.74,.98,len(truth))]
    model,edges=build(f,[],make)
    initial=rng.uniform(.40,.57,4)
    warm=[bank(seed,400+i,BATCH,[],[],model,core,'familiar') for i in range(UPDATES)]
    retained=optimize(model,initial,warm)
    accepted=[]
    archive=[]
    trace=[]
    complete=0
    stall=0
    spent=0.
    reason='world_exhausted' if mode=='chain' else 'capacity'
    for trial in range(depth*idle):
        level=len(accepted)
        offset=700+trial*100
        if level==depth:
            break
        # Leave room for one complete probe round before starting its trials.
        if np.isfinite(energy_limit) and spent+20_000.>energy_limit:
            reason='energy_budget'
            break
        begin=perf_counter()
        gpu_before=engine.profile.copy() if engine is not None else np.zeros(2)
        def sample(*args, **kwargs):
            if mode!='closed':
                return bank(*args,**kwargs)
            x,_=bank(*args,**kwargs)
            # Irrational phase advance with bounded state-dependent shear.
            # Initial probes provide perturbations; subsequent forcing is internal.
            z=x[:,:,:7].copy()
            for _ in range(5):
                q,p=z[:,0].copy(),z[:,1].copy()
                z[:,0]=.46*np.sin(3.7*q+np.roll(p,1,axis=-1))
                z[:,1]=.46*np.sin(3.9*p+np.roll(q,-1,axis=-1))
            x[:,:,:7]=z
            back=predict(model,retained,x)[:,:,:7]
            weights=kwargs.pop('act',True)
            drive=z+.17*back if weights else z
            actual=emitter.emit(drive,true_w,DECAY)
            noise=np.random.default_rng(np.random.SeedSequence([args[0],args[1],927]))
            return x,actual+NOISE*noise.normal(size=actual.shape)
        train=[sample(seed,offset+i,BATCH,accepted,truth,emitter,true_w,'familiar') for i in range(UPDATES)]
        validation={p:sample(seed,offset+50+i,160,accepted,truth,emitter,true_w,p) for i,p in enumerate(PHASES)}
        hold={p:sample(seed,offset+60+i,240,accepted,truth,emitter,true_w,p) for i,p in enumerate(PHASES)}
        sampled=perf_counter()
        baseline=optimize(model,retained,train)
        val_fixed,held_fixed=errors(model,baseline,validation),errors(model,baseline,hold)
        candidates=[]
        for choice in child_addresses(accepted):
            attempt,attempt_edges=build(f,[*accepted,choice],make)
            weights=optimize(attempt,np.r_[retained,.14],train,lock=len(retained))
            val=gains(val_fixed,errors(attempt,weights,validation))
            candidates.append((choice,attempt,attempt_edges,weights,val))
        choice,attempt,attempt_edges,w,val=max(candidates,key=lambda row:rank(row[-1]))
        trained=perf_counter()
        audited=[]
        for address,trial_model,_,trial_weights,trial_validation in candidates:
            closed=errors(trial_model,trial_weights,hold)
            historical=0.
            paired_historical=0.
            if archive:
                muted=trial_weights.copy()
                muted[-1]=0.
                for observations,prior in archive:
                    trial_error=errors(trial_model,trial_weights,observations)
                    shadow=errors(trial_model,muted,observations)
                    historical=max(historical,max(trial_error[k]/max(prior[k],1e-12)-1 for k in PHASES))
                    paired_historical=max(paired_historical,max(trial_error[k]/max(shadow[k],1e-12)-1 for k in PHASES))
            held_score=gains(held_fixed,closed)
            reasons=[]
            if not eligible(trial_validation):
                reasons.append('validation')
            if not eligible(held_score):
                reasons.append('held')
            if historical>OLD_LIMIT:
                reasons.append('retention')
            audited.append(dict(address=address,validation=trial_validation,held_gain=held_score,
                                retained_damage=historical,paired_damage=paired_historical,
                                reasons=reasons,loss=closed))
        selected=next(row for row in audited if row['address']==choice)
        improved,benefit,old_damage=selected['loss'],selected['held_gain'],selected['retained_damage']
        admitted=eligible(val) and eligible(benefit) and old_damage<=OLD_LIMIT
        pilot_gain=None
        if accepted:
            missing_index=6+len(accepted)
            gtruth=true_w.copy()
            gtruth[parent_connections(correct,missing_index)]=0.
            mute={p:sample(seed,offset+60+i,240,accepted,truth,emitter,gtruth,p,act=False)
                  for i,p in enumerate(PHASES)}
            recovered={p:sample(seed,offset+60+i,240,accepted,truth,emitter,true_w,p)
                       for i,p in enumerate(PHASES)}
            if check=='paired':
                no_candidate=w.copy()
                no_candidate[-1]=0.
                muted_weights=w.copy()
                muted_weights[parent_connections(attempt_edges,missing_index)]=0.
                muted_reference=muted_weights.copy()
                muted_reference[-1]=0.
                mute_gain=gains(errors(attempt,muted_reference,mute),errors(attempt,muted_weights,mute))
                pilot_cut={p:sample(seed,offset+60+i,240,accepted,truth,emitter,true_w,p,act=False)
                           for i,p in enumerate(PHASES)}
                pilot_gain=gains(errors(attempt,no_candidate,pilot_cut),errors(attempt,w,pilot_cut))
                restore_gain=gains(errors(attempt,no_candidate,recovered),errors(attempt,w,recovered))
                dependency=(not eligible(mute_gain)) and (not eligible(pilot_gain)) and eligible(restore_gain)
            else:
                mute_before=baseline.copy()
                mute_before[parent_connections(edges,missing_index)]=0.
                mute_after=w.copy()
                mute_after[parent_connections(attempt_edges,missing_index)]=0.
                mute_gain=gains(errors(model,mute_before,mute),errors(attempt,mute_after,mute))
                restore_gain=gains(errors(model,baseline,recovered),errors(attempt,w,recovered))
                dependency=(not eligible(mute_gain)) and eligible(restore_gain)
        else:
            mute_gain,restore_gain,dependency=None,None,True
        correct_address=mode=='chain' and choice==truth[level]
        probes=UPDATES*BATCH+4*160+4*240
        # The reduced model has no joule calibration. This is the aggregate
        # squared magnitude of commanded drives, including a matched dummy load.
        snapshots=[*train,*validation.values(),*hold.values()]
        input_effort=sum(float(np.sum(abs(x[:,:,:7])**2)) for x,_ in snapshots)
        pilot_effort=PILOT**2*probes if accepted else 0.
        if accepted:
            pairs=3 if check=='paired' else 2
            probes+=pairs*4*240
            input_effort+=pairs*sum(float(np.sum(abs(x[:,:,:7])**2)) for x,_ in hold.values())
            pilot_effort+=pairs*4*240*PILOT**2
        trace.append(dict(level=level+1, proposal=choice, matched=bool(correct_address),
                          admitted=bool(admitted), predecessor_test=bool(dependency), held_gain=benefit,
                          forecast=improved,fixed_forecast=held_fixed,validation=val,
                          retention_damage=old_damage,ablation=mute_gain,pilot_mute=pilot_gain,restore=restore_gain,
                          commanded_drive_effort=input_effort+pilot_effort,pilot_effort=pilot_effort,
                          physical_probe_rows=probes,candidate_training_runs=len(candidates)+1))
        if not dependency:
            selected['reasons'].append('predecessor')
        for row in audited:
            if not row['reasons'] and row is not selected:
                row['reasons'].append('not_selected')
        gpu_delta=engine.profile-gpu_before if engine is not None else np.zeros(2)
        trace[-1].update(candidates=audited, selected_reasons=selected['reasons'],
            rejection_counts=dict(Counter(tag for row in audited for tag in row['reasons'])),
            times=dict(probes=sampled-begin,fit=trained-sampled,verification=perf_counter()-trained,
                       transfer=float(gpu_delta[0]),gpu_kernel=float(gpu_delta[1])))
        spent+=input_effort+pilot_effort
        trace[-1]["spent"]=spent
        if spent>energy_limit:
            trace[-1]["admitted"]=False
            admitted=False
            reason="energy_budget"
        if capture or publish:
            probe=hold['combined'][0][:1]
            trace[-1]['frame']=dict(field=visible(attempt,attempt_edges,w,probe,level+1,True),
                                    control=visible(model,edges,baseline,probe,level,False))
        if not admitted or not dependency:
            trace[-1]['admitted']=False
            stall+=1
            if publish:
                publish(trace,accepted,trial+1)
            if reason=='energy_budget':
                break
            if stall>=idle:
                reason='no_admissions'
                break
            continue
        stall=0
        if correct_address:
            complete+=1
        accepted.append(choice)
        archive.append((hold,improved))
        model,edges,retained=attempt,attempt_edges,w
        if publish:
            trace[-1]['retained_weights']=retained.tolist()
            publish(trace,accepted,trial+1)
    for event in trace:
        event.setdefault('spent',0.)
    return dict(seed=seed,world=mode,truth=truth, trace=trace, depth=complete,
                reaches_five=complete>=5, final_edges=len(retained), reason=reason, spent=spent,
                births=sum(1 for event in trace if event['admitted']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/wave_echo_live/cascade_audit'))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--paired',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cohort=range(90560,90572) if args.paired else SEEDS
    check='paired' if args.paired else 'legacy'
    jobs=[(s,mode,check) for mode in ('chain','null') for s in cohort]
    save(args.output/'protocol.json',dict(jobs=jobs,depth=DEPTH,success_at_least_seeds=10,
          gain_min=GAIN,retention_margin=OLD_LIMIT,pilot=PILOT,noise=NOISE,
          energy='squared drive-amplitude budget, not joules',
          previous_port_selection='only latest admitted port is actuated',
          checks=check, pilot_energy='mute branches charge same energy to dummy load'))
    rows=[]
    files=[args.output/f'{s}-{m}.json' for s,m,_ in jobs]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(one_attempt,[job for job,path in zip(jobs,files) if not path.exists()]):
            save(args.output/f'{r["seed"]}-{r["world"]}.json',r)
            print(r['seed'],r['world'],r['depth'],r['births'],len(r['trace']),flush=True)
    rows=[json.loads(path.read_text()) for path in files]
    save(args.output/'summary.json',dict(rows=rows,full=sum(r['reaches_five'] for r in rows),
               depths=[r['depth'] for r in rows if r['world']=='chain'],
               null_births=sum(r['births'] for r in rows if r['world']=='null'),
               meets_target=sum(r['reaches_five'] for r in rows)>=10))


if __name__=='__main__':
    main()
