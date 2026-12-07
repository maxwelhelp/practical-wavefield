"""Let a newly created phase port compete with existing ports for further learning."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .active_wave import SIGNS, save
from .wave_autogrowth import incoming, load_checkpoint
from .wave_frontier import MODES, carrier, habitat, step
from .wave_wiring import BUDGET, CHOICES, PUMPS, WIDTH, hidden_graph, pulse, recover, verify


def predecessor_ports(snapshot, former, amplitude, erase=False):
    state, axes, route, _, _, _ = snapshot
    incoming_b = incoming(state, axes, route, amplitude)[0]
    _, b_weight = state.second.chosen()
    b_phase = b_weight/np.linalg.norm(b_weight)
    c_phase = carrier(snapshot, amplitude)
    contrast = SIGNS[:,0]*SIGNS[:,1]/4
    b_phase = abs(contrast@(incoming_b@b_phase))*.42
    env = habitat(former['seed']+5)
    own = former['branches']['active']
    d_weight = np.asarray(own['weight'])
    d_phase = d_weight/np.linalg.norm(d_weight)
    used = np.zeros_like(d_weight) if erase else d_weight
    d_out = step(env, SIGNS[:,0]*c_phase, own['action'], np.ones(4), used, np.zeros((4,MODES)))[0]
    d_phase = abs(contrast@(d_out@d_phase))
    return np.array([b_phase, c_phase, d_phase])


def audit(graph, weights, candidate_port, carriers):
    frame, edges, strength, truth = graph
    eligible = np.asarray(truth)[np.asarray(truth)//PUMPS == candidate_port]
    chosen = []
    for address in eligible:
        w = weights[address]
        if np.linalg.norm(w) == 0:
            continue
        axis = w/np.linalg.norm(w)
        passed = []
        for amplitude in carriers:
            incident, enabled = pulse(frame, edges, strength, address, amplitude, np.ones(4),w)
            _, weak = pulse(frame, edges, strength, address, amplitude, np.ones(4),np.zeros(WIDTH))
            cross = (SIGNS[:,0]*SIGNS[:,1])@incident/4
            aligned = abs(cross@axis)/max(np.linalg.norm(cross),1e-15)
            gain = np.sum((enabled@axis)**2)/max(np.sum((weak@axis)**2),1e-15)
            passed.append(aligned>.90 and gain>1.6)
        if all(passed):
            chosen.append(int(address))
    return sorted(eligible.tolist()), chosen


def trial(source):
    data = json.loads(source.read_text())
    snapshot = load_checkpoint(data['source'])
    seed = data['seed']+100000
    rng = np.random.default_rng(seed)
    partner = hidden_graph(seed+627)
    order = rng.permutation(3)
    d_port = int(np.flatnonzero(order == 2)[0])
    amplitude = rng.uniform(.90,1.10,(BUDGET,1))
    carrier_on = predecessor_ports(snapshot,data,.99)[order]
    carrier_off = predecessor_ports(snapshot,data,.99,True)[order]
    held = [predecessor_ports(snapshot,data,a)[order][d_port] for a in (.84,1.09)]
    sequence = np.concatenate([rng.permutation(CHOICES) for _ in range(BUDGET//CHOICES+1)])
    noise = rng.normal(0,.00055,(BUDGET,CHOICES,WIDTH))
    phases = np.array([rng.permutation([-1,-1,1,1]) for _ in range(BUDGET)])
    active = {}
    for mode, signal in (('live_d',carrier_on),('without_d',carrier_off),
                         ('replay_d',carrier_off+(carrier_on-carrier_off))):
        _, new, first,_ = recover(partner,'field',amplitude*signal,sequence,noise,phases,-1)
        possible, found = audit(partner,new,d_port,held)
        active[mode] = dict(available=possible, acquired=found, first=first,
                            false=verify(partner,new)['false'], weights=new.tolist())
    return dict(seed=data['seed'], parent_address=d_port, live=float(carrier_on[d_port]),
                disabled=float(carrier_off[d_port]), branches=active)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    root = Path('results/wave_frontier')
    paths = sorted((root/'blind').glob('32[12]*.json'))
    output = root/'descendants'
    output.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [(p,pool.submit(trial,p)) for p in paths if not (output/p.name).exists()]
        for p,job in tasks:
            row=job.result()
            save(output/p.name,row)
            print(row['seed'],{k:(len(v['available']),len(v['acquired'])) for k,v in row['branches'].items()},flush=True)
    rows=[json.loads((output/p.name).read_text()) for p in paths]
    totals={}
    for mode in ('live_d','without_d','replay_d'):
        arms=[r['branches'][mode] for r in rows]
        totals[mode]=dict(worlds_with_opportunity=sum(bool(a['available']) for a in arms),
                          worlds_success=sum(bool(a['acquired']) for a in arms),
                          opportunities=sum(len(a['available']) for a in arms),
                          links=sum(len(a['acquired']) for a in arms), false=sum(a['false'] for a in arms))
    save(output/'summary.json',dict(n=len(rows),arms=totals))


if __name__ == '__main__':
    main()
