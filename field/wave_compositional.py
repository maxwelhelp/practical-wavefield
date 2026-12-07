"""Compare growing physical ports with equally informed compositional controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations
import hashlib
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import save
from .wave_external import rotate_triplets

FIT, SELECT, CERTIFY, TEST = 512, 192, 192, 300
TOTAL = FIT+SELECT+CERTIFY+TEST
DEPTH = 6
RESERVE = 8
EPSILON = .22
AMPLIFIER = 1/(.56*EPSILON**2)
BUDGET = 2.6
ADMISSION = .055
ALPHAS = (.032, .065, .12)
REGISTRY = ('field', 'symbolic', 'field_pairs', 'lasso2', 'lasso_budget', 'lasso_full')


@dataclass
class Port:
    parents: tuple[int, int]
    leaves: tuple[int, ...]
    sensor: int


@dataclass
class Medium:
    width: int
    reserve: int = RESERVE
    pump: float = BUDGET
    ports: list[Port] = field(default_factory=list)

    def register(self, parents, sensor, leaves):
        # Insertion commits to a reserve site of the common medium. No
        # assignment of a later receiver or growth stage is made here.
        a, b = parents
        if (len(self.ports) == self.reserve or min(a,b) < 0 or
                max(a,b) >= self.width+len(self.ports)):
            return False
        if any(p.leaves == leaves for p in self.ports):
            return False
        self.ports.append(Port(parents, leaves, sensor))
        return True

    def forward(self, source, *, physical=True, muted=None):
        n = len(source)
        slots = np.zeros((n, self.width+len(self.ports)))
        slots[:, :self.width] = source
        initial = np.sum(source**2, axis=1)
        remaining = np.full(n, self.pump)
        dissipated = np.zeros(n)
        edge_count = 0
        for offset, port in enumerate(self.ports):
            index = self.width+offset
            if offset == muted:
                continue
            i, j = port.parents
            first, second = slots[:, i].copy(), slots[:, j].copy()
            if not physical:
                slots[:, index] = first*second
                continue
            packet = np.column_stack((EPSILON*first, EPSILON*second, np.zeros(n)))
            rotate_triplets(packet)
            slots[:, i] *= np.sqrt(1-EPSILON**2)
            slots[:, j] *= np.sqrt(1-EPSILON**2)
            child = packet[:, 2]
            request = np.maximum(0., (AMPLIFIER**2-1)*child**2)
            done = np.minimum(remaining, request)
            remaining -= done
            slots[:, index] = np.sign(child)*np.sqrt(child**2+done)
            dissipated += np.sum(packet[:, :2]**2, axis=1)
            edge_count += 1
        consumed = self.pump-remaining
        ledger = dict(pump_sum=float(consumed.sum()), input_sum=float(initial.sum()),
                      dropped=float(dissipated.sum()), exhausted=int(np.sum(remaining < 1e-12)),
                      sample_links=n*edge_count)
        if physical:
            ledger['residual'] = float(np.max(abs(initial+consumed-dissipated-np.sum(slots**2,axis=1))))
            ledger['pumps_per_packet'] = float(np.mean(consumed))
        return slots, ledger


def create(seed, width, shape, observation):
    rng = np.random.default_rng(seed)
    selected = rng.permutation(width)[:DEPTH].tolist()
    if shape == 'chain':
        parts = [tuple(sorted(selected[:d])) for d in range(2,DEPTH+1)]
    else:
        parts = [tuple(sorted(sub)) for sub in
                 (selected[:2], selected[2:4], selected[:4], selected[:5], selected[:6])]
    raw = rng.choice([-1.,1.], size=(TOTAL,width))*rng.uniform(.77,.96,(TOTAL,width))
    raw[-TEST:] *= rng.uniform(.88,1.08,(TEST,width))
    shape_y = np.column_stack([np.prod(raw[:,sub],axis=1) for sub in parts])
    scales = np.std(shape_y[:FIT],axis=0)
    shape_y /= np.maximum(scales,1e-8)
    shape_y *= rng.choice([-1.,1.],size=len(parts))
    targets = np.column_stack((shape_y,.15*rng.normal(size=(len(raw),2))))
    targets += .075*rng.normal(size=targets.shape)
    expected = [*parts,None,None]
    if observation == 'final':
        indices = [len(parts)-1,len(parts),len(parts)+1]
    else:
        indices = rng.permutation(targets.shape[1]).tolist()
    y = targets[:, indices]
    if observation == 'shuffled':
        y = y.copy()
        for begin,end in ((0,FIT),(FIT,FIT+SELECT),(FIT+SELECT,FIT+SELECT+CERTIFY)):
            y[begin:end] = y[rng.permutation(np.arange(begin,end))]
    return raw,y,[expected[i] for i in indices]


def candidate_pairs(medium, maximum):
    supports = [(i,) for i in range(medium.width)]+[p.leaves for p in medium.ports]
    installed = set(supports)
    choices = {}
    for a,b in combinations(range(len(supports)),2):
        left,right = supports[a],supports[b]
        support = tuple(sorted((*left,*right)))
        if len(support) > maximum or len(set(support)) != len(support) or support in installed:
            continue
        choices.setdefault(support,(a,b))
    return list(choices.items())


def candidate_waves(waves, pairs, physical):
    angles = np.asarray([p for _,p in pairs])
    x,y = waves[:,angles[:,0]], waves[:,angles[:,1]]
    if not physical:
        return x*y
    taps = np.stack((EPSILON*x,EPSILON*y,np.zeros_like(x)),axis=-1)
    taps = taps.reshape(-1,3)
    rotate_triplets(taps)
    return (AMPLIFIER*taps[:,2]).reshape(x.shape)


def grow(raw, targets, physical, max_degree=DEPTH, *, limit=RESERVE):
    started = perf_counter()
    medium = Medium(raw.shape[1], limit)
    scores, total_candidates, scalar_products = [], 0, 0
    train_end, select_end, cert_end = FIT,FIT+SELECT,FIT+SELECT+CERTIFY
    mean = targets[:FIT].mean(0)
    remaining = list(range(targets.shape[1]))
    logging = []
    for _ in range(limit):
        pairs = candidate_pairs(medium,max_degree)
        if not pairs or not remaining:
            break
        # Scoring sees only the three non-test segments.
        pack, _ = medium.forward(raw[:cert_end],physical=physical)
        options = candidate_waves(pack,pairs,physical)
        center = options[:FIT].mean(0)
        options -= center
        scale = np.maximum(np.sqrt(np.mean(options[:FIT]**2,axis=0)),1e-12)
        options /= scale
        y = targets[:cert_end,remaining]-mean[remaining]
        coefficient = options[:FIT].T@y[:FIT]/FIT
        vals = options[train_end:select_end]
        validation = y[train_end:select_end]
        expected = np.mean(validation**2,axis=0)
        cross = vals.T@validation/SELECT
        reduction = (2*coefficient*cross-np.mean(vals**2,0)[:,None]*coefficient**2)
        # Standardization by the training target variance keeps noise ports
        # eligible for the very same test as meaningful sensors.
        reduction /= np.maximum(.015,np.mean(y[:FIT]**2,axis=0))
        total_candidates += len(pairs)
        scalar_products += len(remaining)*len(pairs)*(FIT+SELECT)
        tested = 0
        selected = None
        for candidate, output in np.dstack(np.unravel_index(np.argsort(reduction.ravel())[::-1],reduction.shape))[0]:
            if reduction[candidate,output] < ADMISSION or tested == 8:
                break
            tested += 1
            delta = y[select_end:cert_end,output]
            contribution = options[select_end:cert_end,candidate]*coefficient[candidate,output]
            gain = np.mean(delta**2-(delta-contribution)**2)/max(.015,np.mean(y[:FIT,output]**2))
            if gain >= ADMISSION:
                selected = (candidate, output, float(gain))
                break
        if selected is None:
            break
        candidate, output, gain = selected
        leaves, parents = pairs[candidate]
        out = remaining.pop(output)
        medium.register(parents,out,leaves)
        scores.append(gain)
        logging.append(dict(new_slot=medium.width+len(medium.ports)-1,parents=list(parents),
                            support=list(leaves),sensor=out,score=gain))

    actual, ledger = medium.forward(raw,physical=physical)
    estimate = np.broadcast_to(mean,targets.shape).copy()
    weights = []
    for offset, port in enumerate(medium.ports):
        source = actual[:,medium.width+offset]
        coef = fit_one(source[:FIT],targets[:FIT,port.sensor])
        estimate[:,port.sensor] = source*coef[0]+coef[1]
        weights.append(coef.tolist())
    return dict(total_candidates=total_candidates,score_products=scalar_products,
                construct=medium,est=estimate,logs=logging,weights=weights,
                ledger=ledger,elapsed=perf_counter()-started)


def fit_one(x, y):
    variance = np.mean((x-x.mean())**2)
    c = np.mean((x-x.mean())*(y-y.mean()))/max(variance,1e-14)
    return np.array([c,y.mean()-c*x.mean()])


def full_library(width, degree):
    return [c for d in range(1,degree+1) for c in combinations(range(width),d)]


def unrank_combination(width, degree, rank):
    """Select a lexicographic combination without building the full library."""
    values, start = [], 0
    for left in range(degree,0,-1):
        for entry in range(start,width-left+1):
            suffix = comb(width-entry-1,left-1)
            if rank < suffix:
                values.append(entry)
                start = entry+1
                break
            rank -= suffix
    return tuple(values)


def lasso(raw, y, degree, limit, rng):
    started = perf_counter()
    total = sum(comb(raw.shape[1],d) for d in range(1,degree+1))
    if limit is None:
        candidates = full_library(raw.shape[1],degree)
    else:
        initial = full_library(raw.shape[1],2)
        counts = np.array([comb(raw.shape[1],d) for d in range(3,degree+1)])
        borders = np.r_[0,np.cumsum(counts)]
        num = min(max(0,limit-len(initial)),int(borders[-1]))
        chosen = rng.choice(int(borders[-1]),num,replace=False)
        buckets = np.searchsorted(borders[1:],chosen,side='right')
        candidates = initial+[unrank_combination(raw.shape[1],int(bucket)+3,int(i-borders[bucket]))
                              for i,bucket in zip(chosen,buckets)]
    matrix = np.column_stack([np.prod(raw[:,c],axis=1) for c in candidates])
    mu = matrix[:FIT].mean(0)
    sigma = np.maximum(matrix[:FIT].std(0),1e-12)
    matrix = (matrix-mu)/sigma
    train = np.ascontiguousarray(matrix[:FIT])
    mean = y[:FIT].mean(0)
    residuals = y[:FIT]-mean
    estimate = np.zeros_like(y)
    passes, kkt, multiply_count = 0, 0, 0
    for j in range(y.shape[1]):
        output = residuals[:,j]
        # Warm active sets, followed by an all-column KKT check.
        best = None
        for alpha in ALPHAS:
            residual = output.copy()
            w = np.zeros(train.shape[1])
            active = set()
            done = False
            for _ in range(12):
                corr = train.T@residual/FIT
                multiply_count += FIT*train.shape[1]
                violates = np.flatnonzero((np.abs(corr)>alpha+2e-5)&(w==0.))
                if not len(violates):
                    done = True
                    break
                active.update(violates[np.argsort(abs(corr[violates]))[-24:]].tolist())
                for _ in range(28):
                    largest = 0.
                    for index in sorted(active):
                        old = w[index]
                        update = (train[:,index]@residual)/FIT+old
                        w[index] = np.sign(update)*max(0.,abs(update)-alpha)
                        change = old-w[index]
                        residual += change*train[:,index]
                        largest = max(largest,abs(change))
                        multiply_count += 2*FIT
                    if largest < 1e-5:
                        break
            end = FIT+SELECT
            predict = matrix@w+mean[j]
            score = np.mean((y[FIT:end,j]-predict[FIT:end])**2)
            if best is None or score < best[0]:
                best = (score,predict,done)
            passes += 1
        estimate[:,j] = best[1]
        kkt += int(best[2])
    return dict(est=estimate,total_candidates=len(candidates),universe=total,score_products=multiply_count,
                elapsed=perf_counter()-started,kkt_outputs=kkt,solver_fits=passes)


def summarize_prediction(est, targets, expected):
    begin = FIT+SELECT+CERTIFY
    fit_var = np.maximum(.015,np.var(targets[:FIT],axis=0))
    error = np.mean((est[begin:]-targets[begin:])**2,axis=0)/fit_var
    tested = [float(v) for v,p in zip(error,expected) if p is not None]
    degree = DEPTH
    deep = [float(v) for v,p in zip(error,expected) if p is not None and len(p)==degree]
    return dict(nmse_deep=deep[0],nmse_roles=float(np.mean(tested)),
                per_degree=[[len(p),float(v)] for v,p in zip(error,expected) if p is not None])


def evaluate(case):
    seed,width,shape,observe,exhaustive = case
    raw,y,expected = create(seed,width,shape,observe)
    records = {}
    for name, physical, cap in (('field',True,DEPTH),('symbolic',False,DEPTH),('field_pairs',True,2)):
        model = grow(raw,y,physical,cap)
        result = summarize_prediction(model.pop('est'),y,expected)
        medium = model.pop('construct')
        roles = [list(p) if p is not None else None for p in expected]
        target_slots = [i for i,p in enumerate(medium.ports) if roles[p.sensor]==list(p.leaves)]
        correct = sum(len(medium.ports[i].leaves)==DEPTH for i in target_slots)
        false = len(medium.ports)-len(target_slots)
        influence = None
        if correct and physical:
            idx = next(i for i in target_slots if len(medium.ports[i].leaves)==DEPTH)
            lineage = medium.ports[idx].parents
            parent = next((i-medium.width for i in lineage if i>=medium.width),None)
            if parent is not None:
                begin = FIT+SELECT+CERTIFY
                full = medium.forward(raw[begin:],physical=True)[0][:,medium.width+idx]
                cut = medium.forward(raw[begin:],physical=True,muted=parent)[0][:,medium.width+idx]
                influence = float(np.mean(cut**2)/max(1e-20,np.mean(full**2)))
        records[name] = dict(**result,**model,correct_deep=correct,false_admission=false,
                             deepest=max((len(p.leaves)-1 for p in medium.ports),default=0),
                             parent_muted_output_fraction=influence)
    if observe=='intermediates':
        for label, degree, limit in (
            ('lasso2',2,None),('lasso_budget',DEPTH,records['field']['total_candidates']),
            ('lasso_full',DEPTH,None)):
            if label=='lasso_full' and not exhaustive:
                continue
            result = lasso(raw,y,degree,limit,np.random.default_rng(seed+7))
            records[label] = dict(**summarize_prediction(result.pop('est'),y,expected),**result)
    return dict(seed=seed,width=width,shape=shape,observed=observe,
                expected=[list(p) if p is not None else None for p in expected],models=records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=('pilot','holdout'),default='holdout')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--output',type=Path,default=Path('results/wave_compositional'))
    args=parser.parse_args()
    out=args.output/args.suite
    out.mkdir(exist_ok=True,parents=True)
    if args.suite=='pilot':
        cases=[(45000+i,12,'chain' if i%2==0 else 'tree','intermediates',i<2) for i in range(4)]
    else:
        cases=[(45100+i,12,'chain' if i%2==0 else 'tree','intermediates',True) for i in range(12)]
        cases += [(45200+i,24,'chain' if i%2==0 else 'tree','intermediates',False) for i in range(12)]
        cases += [(45300+i,18,'chain','final',False) for i in range(12)]
        cases += [(45400+i,18,'chain','shuffled',False) for i in range(12)]
    protocol=dict(cases=[list(c) for c in cases],fit=FIT,select=SELECT,certify=CERTIFY,test=TEST,
                  depth=DEPTH,pump=BUDGET,threshold=ADMISSION,code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=out/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:
        raise ValueError('Results belong to a different protocol')
    save(path,protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        todo=[(c[0],pool.submit(evaluate,c)) for c in cases if not (out/f'{c[0]}.json').exists()]
        for seed,future in todo:
            r=future.result()
            save(out/f'{seed}.json',r)
            print(seed,{m:(round(v['nmse_deep'],3),v['total_candidates']) for m,v in r['models'].items()},flush=True)
    rows=[json.loads((out/f'{c[0]}.json').read_text()) for c in cases]
    aggregate={}
    for width,observation in sorted({(r['width'],r['observed']) for r in rows}):
        group=[r['models'] for r in rows if r['width']==width and r['observed']==observation]
        aggregate[f'{width}_{observation}']={}
        for m in REGISTRY:
            arms=[r[m] for r in group if m in r]
            if not arms:
                continue
            result={k:float(np.mean([a[k] for a in arms])) for k in
                    ('nmse_deep','nmse_roles','total_candidates','score_products','elapsed')}
            result['starts']=len(arms)
            if 'correct_deep' in arms[0]:
                result.update(deep_recovered=sum(a['correct_deep'] for a in arms),
                              false=sum(a['false_admission'] for a in arms))
            aggregate[f'{width}_{observation}'][m]=result
    save(out/'summary.json',aggregate)


if __name__=='__main__':
    main()
