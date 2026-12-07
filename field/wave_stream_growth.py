"""An online port registry with a fixed reserve, feedback, and changing phase regimes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np

from .active_wave import save
from .wave_compositional import (DEPTH, Medium, candidate_pairs, candidate_waves, fit_one)

WIDTH = 12
PORTS = DEPTH-1
RESERVE = 7
REFRESH = 12
PHASES = 8
BLOCK = 224
FIT = 128
ADMIT = .10
RETURN = .17
ARMS = ('physical_addressed', 'physical_shared', 'symbolic_addressed', 'without_return',
        'limited_growth', 'without_birth', 'scarce_reserve')


@dataclass
class Readout:
    port: int
    gain: np.ndarray


@dataclass
class Stream:
    medium: Medium
    addressed: bool
    physical: bool
    map: list = field(default_factory=lambda: [[None]*PORTS for _ in range(2)])
    catalog: list = field(default_factory=list)
    carriers: list = field(default_factory=list)
    log: list = field(default_factory=list)
    meters: dict = field(default_factory=lambda: dict(candidate_checks=0,candidate_packets=0,score_products=0,
                                     packets=0,physical_interactions=0,pump=0.,returned=0.,source_work=0.,
                                     body_residual=0.,saturated=0))

    def channel(self, cue, write=True):
        cue = cue/np.linalg.norm(cue)
        if not self.addressed:
            return 0
        if not self.carriers:
            if write:
                self.carriers.append(cue)
            return 0
        similarities = [float(key@cue) for key in self.carriers]
        index = int(np.argmax(similarities))
        if similarities[index]<.64 and len(self.carriers)<len(self.map) and write:
            self.carriers.append(cue)
            return len(self.carriers)-1
        if write:
            updated = .97*self.carriers[index]+.03*cue
            self.carriers[index] = updated/np.linalg.norm(updated)
        return index

    def predict(self, live, index):
        output = np.zeros((len(live),PORTS))
        for j,item in enumerate(self.map[index]):
            if item is not None:
                output[:,j] = live[:,item.port]*item.gain[0]+item.gain[1]
        return output

    def associate(self, approximations, index):
        for sensor,item in enumerate(approximations):
            if item is not None:
                previous = self.map[index][sensor]
                if previous is not None and item.port==previous.port:
                    item = Readout(item.port,.36*item.gain+.64*previous.gain)
                self.map[index][sensor] = item


def anatomy(seed):
    rng = np.random.default_rng(seed)
    selected = rng.permutation(WIDTH)
    common = list(selected[:4])
    sets = [common+list(selected[4:6]),common+list(selected[6:8])]
    mills = []
    roles = []
    for plan in sets:
        env = Medium(WIDTH)
        members = [tuple(sorted(plan[:i])) for i in range(2,DEPTH+1)]
        pair = (int(plan[0]),int(plan[1]))
        for i,term in enumerate(members):
            env.register(pair,i,term)
            if i+2 < len(plan):
                pair = (WIDTH+i,int(plan[i+2]))
        mills.append(env)
        roles.append(members)
    order = rng.permutation(PORTS)
    signs = rng.choice([-1.,1.],size=PORTS)
    return mills,roles,order,signs


def observe(world, raw, condition):
    mills,_,order,signs = world
    active, _ = mills[condition].forward(raw)
    signed = 1.6*active[:,WIDTH:][:,order]*signs
    # The same sensor address asks the field for incompatible signed outputs
    # in the two regimes. Earlier product ports themselves can be shared.
    return signed if condition==0 else -signed


def correlations(x, y):
    origin = x[:FIT].mean(0)
    x = x-origin
    center = y[:FIT].mean(0)
    target = y-center
    variance = np.mean(target[:FIT]**2,axis=0)
    fit_power = np.maximum(np.mean(x[:FIT]**2,axis=0),1e-12)
    scale = np.sqrt(fit_power)
    x /= scale
    gain = x[:FIT].T@target[:FIT]/FIT
    cert_size = len(y)-FIT
    check = x[FIT:]
    ratio = (2*gain*(check.T@target[FIT:])/cert_size-(gain**2)*np.mean(check**2,axis=0)[:,None])
    scores = ratio/np.maximum(variance,.008)
    slopes = gain/scale[:,None]
    return scores,slopes,center[None,:]-origin[:,None]*slopes


def discover(stream, raw, targets, cue, tick, *, depth=DEPTH, birth=True, echo=None):
    m = stream.medium
    context = stream.channel(cue)
    actual, ledger = m.forward(raw,physical=stream.physical)
    predicted = stream.predict(actual,context)
    before = float(np.mean((targets-predicted)**2))
    counts = stream.meters
    counts['packets'] += len(raw)
    counts['physical_interactions'] += ledger['sample_links']
    counts['pump'] += ledger['pump_sum']
    counts['saturated'] += ledger['exhausted']
    counts['body_residual'] = max(counts['body_residual'],ledger.get('residual',0.))
    if echo is not None:
        counts['returned'] += float(np.sum(echo**2))
        counts['source_work'] += float(np.sum(raw**2)-np.sum(echo**2))

    current, slopes, intercepts = correlations(actual,targets)
    columns = np.arange(PORTS)
    receiver = current.argmax(0)
    known = current[receiver,columns]
    memory = [Readout(int(port),np.array([slopes[port,j],intercepts[port,j]])) if known[j]>=ADMIT else None
              for j,port in enumerate(receiver)]
    stream.associate(memory,context)
    if not birth or len(m.ports)>=m.reserve or np.all(known>.60):
        return predicted,actual,before
    if not stream.catalog:
        stream.catalog = candidate_pairs(m,depth)
    if not stream.catalog:
        return predicted,actual,before
    tries = stream.catalog
    responses = candidate_waves(actual,tries,stream.physical)
    effects, slopes, bias = correlations(responses,targets)
    counts['candidate_checks'] += len(tries)
    counts['candidate_packets'] += responses.size
    counts['score_products'] += len(raw)*len(tries)*PORTS
    gain = effects-np.maximum(known,0)[None,:]
    index,sensor = np.unravel_index(np.argmax(gain),gain.shape)
    if gain[index,sensor] > ADMIT and effects[index,sensor] > ADMIT:
        signature,parents = tries[index]
        if m.register(parents,int(sensor),signature):
            # Commit at the end of this block. Neither the certified target
            # nor the new carrier substitutes a forecast that was sent before.
            port = WIDTH+len(m.ports)-1
            stream.map[context][sensor] = Readout(port,np.array([slopes[index,sensor],bias[index,sensor]]))
            stream.log.append(dict(tick=tick,slot=port,parents=list(parents),signature=list(signature),
                                   address=context,score=float(effects[index,sensor]),gain=float(gain[index,sensor])))
            stream.catalog = candidate_pairs(m,depth)
    return predicted,actual,before


def cue_for(rng, family, sample=1.):
    carrier = np.array([.45,.89])*(1 if family==0 else -1)
    return carrier+sample*.12*rng.normal(size=2)


def drive(rng,count):
    return rng.choice([-1.,1.],size=(count,WIDTH))*rng.uniform(.75,.93,(count,WIDTH))


def assay(stream,world,held):
    _,roles,order,_ = world
    degree = int(np.flatnonzero(order==PORTS-1)[0])
    conditions=[]
    for family,source,cue in held:
        desired = observe(world,source,family)
        amplitudes,_ = stream.medium.forward(source,physical=stream.physical)
        bank = stream.channel(cue,write=False)
        observed = stream.predict(amplitudes,bank)
        error = ((observed-desired)**2).mean(0)/np.maximum(np.mean(desired**2,axis=0),1e-10)
        correct_ports = [tuple(sorted(p.leaves)) for p in stream.medium.ports if p.leaves in roles[family]]
        conditions.append(dict(family=family,bank=bank,nmse_deep=float(error[degree]),
                            nmse_all=float(error.mean()),deep_working=bool(error[degree]<.20),
                            retained_features=len(correct_ports)))
    return conditions


def trial(seed,arm):
    rng = np.random.default_rng(seed)
    world = anatomy(seed+9)
    echo = np.zeros((BLOCK,WIDTH))
    stream = Stream(Medium(WIDTH,reserve=4 if arm=='scarce_reserve' else RESERVE),
                    arm!='physical_shared',arm!='symbolic_addressed')
    refs = [(family,drive(rng,384),cue_for(rng,family,.35)) for family in (0,1)]
    period = REFRESH*BLOCK
    scores=[]
    packet = None
    for block in range(PHASES*REFRESH):
        mode = (block//REFRESH)%2
        source = drive(rng,BLOCK)
        # The previous live block's emitted modes return on a bounded passive
        # port to the next input packet. The boundary supplies the base drive.
        returned = echo if arm!='without_return' else np.zeros_like(echo)
        raw = np.sqrt(1-RETURN**2)*source+returned
        cue = cue_for(rng,mode)
        target = observe(world,raw,mode)+rng.normal(0,.012,(len(raw),PORTS))
        depth = 2 if arm=='limited_growth' else DEPTH
        _,packet,_ = discover(stream,raw,target,cue,(block+1)*BLOCK,depth=depth,
                              birth=arm!='without_birth',echo=returned)
        echo.fill(0.)
        if packet.shape[1]>WIDTH:
            for offset in range(packet.shape[1]-WIDTH):
                # Fixed generic local address rule, independent of output
                # identity, tasks, future desired products and graph labels.
                position = (3*offset+1)%WIDTH
                echo[:,position] = RETURN*packet[:,WIDTH+offset]
        if (block+1)%REFRESH==0:
            scores.append(dict(tick=(block+1)*BLOCK,field_cells=len(stream.medium.ports),
                               test=assay(stream,world,refs)))
    last=scores[-1]['test']
    references = [{**p.__dict__} for p in stream.medium.ports]
    address_data = [[None if p is None else dict(port=p.port,gain=p.gain.tolist()) for p in bank] for bank in stream.map]
    return dict(seed=seed,arm=arm,ticks=PHASES*period,trace=scores,births=stream.log,growth_meters=stream.meters,
                stable_both=all(r['deep_working'] for r in last),ports=references,readout=address_data,
                phase_templates=[p.tolist() for p in stream.carriers])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--output',type=Path,default=Path('results/wave_stream_growth'))
    args=parser.parse_args()
    out=args.output/('pilot' if args.pilot else 'blind')
    out.mkdir(exist_ok=True,parents=True)
    seeds=range(46100,46102) if args.pilot else range(46200,46212)
    arms=ARMS[:4] if args.pilot else ARMS
    protocol=dict(seeds=list(seeds),arms=list(arms),reserve=RESERVE,threshold=ADMIT,block=BLOCK,
                  phases=PHASES,refresh=REFRESH,code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=out/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:
        raise ValueError('Existing streaming test has a different protocol')
    save(path,protocol)
    cases=[(seed,arm) for seed in seeds for arm in arms]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks=[(s,a,pool.submit(trial,s,a)) for s,a in cases if not (out/f'{s}-{a}.json').exists()]
        for s,a,job in tasks:
            row=job.result()
            save(out/f'{s}-{a}.json',row)
            print(s,a,[round(p['nmse_deep'],3) for p in row['trace'][-1]['test']],len(row['births']),flush=True)
    rows=[json.loads((out/f'{s}-{a}.json').read_text()) for s,a in cases]
    results={}
    for arm in arms:
        rr=[r for r in rows if r['arm']==arm]
        stages=[r['trace'][-1]['test'] for r in rr]
        results[arm]=dict(starts=len(rr),both=sum(r['stable_both'] for r in rr),
            ticks=rr[0]['ticks'],mean_deep=[float(np.mean([s[i]['nmse_deep'] for s in stages])) for i in (0,1)],
            mean_formed=float(np.mean([len(r['births']) for r in rr])),
            mean_candidates=float(np.mean([r['growth_meters']['candidate_checks'] for r in rr])),
            mean_pump=float(np.mean([r['growth_meters']['pump'] for r in rr])),
            mean_returned=float(np.mean([r['growth_meters']['returned'] for r in rr])),
            saturated=sum(r['growth_meters']['saturated'] for r in rr),
            max_residual=max(r['growth_meters']['body_residual'] for r in rr))
    save(out/'summary.json',results)


if __name__=='__main__':
    main()
