"""New live carriers autonomously open hidden observation regions by resonance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_compositional import DEPTH, Medium
from .wave_stream_growth import BLOCK, PORTS, Stream, discover, drive

WIDTH = 12
PERIOD = 512
ROUNDS = 80
THRESHOLD = .17
ARMS = ('field','symbolic_same_actuators','dead_feedback','phase_null','mute_first',
        'replay_first','low_pump')


@dataclass
class Site:
    index: int
    distance: int
    signature: tuple[int,...]
    bands: tuple[int,...]
    charge: float=0.
    opened_at: int|None=None


def make_world(seed,tree):
    rng = np.random.default_rng(seed)
    raw = list(rng.permutation(WIDTH)[:DEPTH])
    model = Medium(WIDTH)
    if tree:
        topology = [(int(raw[0]),int(raw[1])),(int(raw[2]),int(raw[3])),(WIDTH,WIDTH+1),
                    (WIDTH+2,int(raw[4])), (WIDTH+3,int(raw[5]))]
    else:
        topology = [(int(raw[0]),int(raw[1]))]+[(WIDTH+i,int(raw[i+2])) for i in range(DEPTH-2)]
    base = rng.choice(np.arange(19,72),size=WIDTH,replace=False)
    origin = [(i,) for i in range(WIDTH)]
    emit = []
    # Sensor addresses and transport distances are randomized separately
    # from the latent algebra. No order is exposed to the learner.
    addresses = rng.permutation(PORTS)
    for j,(a,b) in enumerate(topology):
        support = tuple(sorted((*origin[a],*origin[b])))
        parent_bands = tuple(int(np.sum(base[list(origin[i])])%PERIOD) for i in (a,b) if i>=WIDTH)
        origin.append(support)
        model.register((a,b),int(addresses[j]),support)
        emit.append(Site(int(addresses[j]),int(rng.integers(6,70)),support,parent_bands,
                         opened_at=None if parent_bands else 0))
    return model,base,emit


def packet(stream,base,round_index,arm,rng,recorded=None):
    coherent,_ = stream.medium.forward(np.full((1,WIDTH),.86),physical=stream.physical)
    envelopes = abs(coherent[0,WIDTH:])
    bands = [int(np.sum(base[list(port.leaves)])%PERIOD) for port in stream.medium.ports]
    waves = []
    t = np.arange(PERIOD)+round_index*PERIOD
    budget = 0.
    capture = None
    for j,(band,power) in enumerate(zip(bands,envelopes)):
        signal = power*np.exp(2j*np.pi*band*t/PERIOD)
        budget += float(np.mean(abs(signal)**2))
        if j==0:
            capture = dict(frequency=band,amplitude=float(power),round=round_index)
        wrong = signal*np.exp(2j*np.pi*rng.random(PERIOD))
        if arm=='phase_null':
            signal = wrong
        if arm=='dead_feedback' or (arm in ('mute_first','replay_first') and j==0):
            signal = np.zeros_like(signal)
        waves.append((band,signal))
    if arm=='replay_first' and recorded is not None:
        band = recorded['frequency']
        signal = recorded['amplitude']*np.exp(2j*np.pi*band*t/PERIOD)
        waves.append((band,signal))
    delivered = sum(float(np.mean(abs(wave)**2)) for _,wave in waves)
    return waves,budget,delivered,capture


def propagate(candidates,site,round_index):
    if site.opened_at is not None:
        return False
    t = np.arange(PERIOD)+round_index*PERIOD
    attenuate = .986**site.distance
    # All admitted carriers use the same delayed noisy-free wave bus. Peaks
    # arise by projecting the actual incoming sum onto the local resonances.
    arriving = np.zeros(PERIOD,complex)
    for _,signal in candidates:
        arriving[site.distance:] += attenuate*signal[:-site.distance]
    # The receiver listens after the leading edge has reached its location.
    # Samples from the end of a packet cannot appear at its beginning.
    arrival = slice(site.distance,None)
    activation = min(abs(np.mean(arriving[arrival]*np.exp(-2j*np.pi*band*t[arrival]/PERIOD)))
                     for band in site.bands)
    site.charge = .44*site.charge+.56*float(activation)
    if site.charge >= THRESHOLD:
        site.opened_at = round_index*BLOCK
        return True
    return False


def witness(model, sites, raw, *, reveal=False):
    y = np.zeros((len(raw),PORTS))
    signal,_ = model.forward(raw)
    for j,site in enumerate(sites):
        if reveal or site.opened_at is not None:
            y[:,site.index] = 1.8*signal[:,WIDTH+j]
    return y


def audit(model,sites,stream,held):
    ideal=witness(model,sites,held,reveal=True)
    live,_=stream.medium.forward(held,physical=stream.physical)
    response=stream.predict(live,0)
    error=((ideal-response)**2).mean(0)/np.maximum(np.mean(ideal**2,axis=0),1e-12)
    signatures={p.leaves for p in stream.medium.ports}
    retained=sum(bool(s.signature in signatures and error[s.index]<.20) for s in sites)
    deepest=next(s.index for s in sites if len(s.signature)==DEPTH)
    return dict(per_sensor={str(s.index):float(error[s.index]) for s in sites},
                deepest=float(error[deepest]),retained=retained,
                nongraph=len(signatures-{s.signature for s in sites}))


def trial(seed,tree,arm,root_pilot=()):
    rng=np.random.default_rng(seed+4300)
    phase_rng=np.random.default_rng(seed+4529)
    plant,base,sites=make_world(seed,tree)
    stream=Stream(Medium(WIDTH,pump=.11 if arm=='low_pump' else 2.6),True,arm!='symbolic_same_actuators')
    events=[]
    pilots=0.
    delivered=0.
    captures=[]
    history={entry['round']:entry for entry in root_pilot}
    held=drive(rng,512)
    for block in range(ROUNDS):
        if block:
            waves,budget,actual,capture=packet(stream,base,block,arm,phase_rng,history.get(block))
            pilots += budget
            delivered += actual
            if capture is not None and arm=='field':
                captures.append(capture)
            for site in sites:
                if propagate(waves,site,block):
                    events.append(dict(sensor=site.index,tick=site.opened_at,distance=site.distance))
        train = drive(rng,BLOCK)
        target = witness(plant,sites,train)+.006*rng.normal(size=(BLOCK,PORTS))
        discover(stream,train,target,np.array([1.,0.]),(block+1)*BLOCK)
    final=audit(plant,sites,stream,held)
    return dict(seed=seed,tree=tree,arm=arm,ticks=ROUNDS*BLOCK,depth=final['retained'],
                deepest=final['deepest'],nongraph=final['nongraph'],events=events,births=stream.log,
                sites=[dict(sensor=s.index,opened_at=s.opened_at,signature=list(s.signature),
                            latent_resonances=list(s.bands),path_length=s.distance) for s in sites],
                gates_total=len(sites),gates_open=sum(s.opened_at is not None for s in sites),
                nominal_pilot_energy=pilots,delivered_pilot_energy=delivered,root_pilot=captures,meter=stream.meters,
                ports=[p.__dict__ for p in stream.medium.ports])


def paired(seed,arms):
    tree=bool(seed%2)
    first=trial(seed,tree,'field')
    rows={'field':first}
    for name in arms:
        if name!='field':
            rows[name]=trial(seed,tree,name,first['root_pilot'])
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--output',type=Path,default=Path('results/wave_resonant_expansion'))
    args=parser.parse_args()
    root=args.output/('pilot_replay' if args.pilot else 'blind')
    root.mkdir(exist_ok=True,parents=True)
    seeds=range(46900,46904) if args.pilot else range(47000,47020)
    arms=ARMS[:5] if args.pilot else ARMS
    protocol=dict(seeds=list(seeds),arms=list(arms),rounds=ROUNDS,period=PERIOD,
                  threshold=THRESHOLD,code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=root/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:
        raise ValueError('Existing results belong to a different protocol')
    save(path,protocol)
    cases=[(seed,bool(seed%2),arm) for seed in seeds for arm in arms]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(s,pool.submit(paired,s,arms)) for s in seeds
              if any(not (root/f'{s}-{a}.json').exists() for a in arms)]
        for s,job in jobs:
            for a,out in job.result().items():
                save(root/f'{s}-{a}.json',out)
                print(s,a,out['depth'],round(out['deepest'],3),out['gates_open'],flush=True)
    final=[json.loads((root/f'{s}-{a}.json').read_text()) for s,b,a in cases]
    summary={}
    for name in arms:
        outcomes=[r for r in final if r['arm']==name]
        summary[name]=dict(n=len(outcomes),max_ports=max(len(r['ports']) for r in outcomes),
                           final_sum=sum(r['depth'] for r in outcomes),
                           complete=sum(r['depth']==PORTS for r in outcomes),
                           deepest=float(np.mean([r['deepest'] for r in outcomes])),
                           mean_gates=float(np.mean([r['gates_open'] for r in outcomes])),
                           outside=sum(r['nongraph'] for r in outcomes),
                           mean_cost=float(np.mean([r['meter']['candidate_checks'] for r in outcomes])))
    save(root/'summary.json',summary)


if __name__=='__main__':
    main()
