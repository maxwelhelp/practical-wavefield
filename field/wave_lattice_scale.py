"""Scale connected local wiring discovery with a fixed neighborhood budget."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import SIGNS, save
from .blind_wave_scale import guard
from .vector_wave import second_gate
from .wave_wiring import ADMISSION, BUDGET, CHOICES, PARENTS, PUMP, PUMPS, WIDTH, hidden_graph, verify

SIZES = (2, 4, 8, 16, 32)
COUPLINGS = (0., .12, .28)
REPEATS = 6


def transport(latent, edges, strengths, rows):
    # Each cell can have different hidden wires, including shared local modes.
    for col in range(edges.shape[1]):
        a, b, c = edges[:, col].T
        for first, driver, k in ((a, b, .24), (b, a, .48), (a, b, .24)):
            angle = k*strengths[:, col, None]*latent[rows, :, driver]
            sin, cos = np.sin(angle), np.cos(angle)
            p, q = latent[rows, :, first], latent[rows, :, c]
            latent[rows, :, first], latent[rows, :, c] = cos*p-sin*q, sin*p+cos*q


def simulate(count, seed, coupling):
    start = perf_counter()
    rng = np.random.default_rng(seed)
    graphs = [hidden_graph(seed*100+i) for i in range(count)]
    frame = np.stack([g[0] for g in graphs])
    edges = np.stack([g[1] for g in graphs])
    strengths = np.stack([g[2] for g in graphs])
    indices = np.arange(count)
    old = np.zeros((count, 4, WIDTH))
    amplitude = rng.uniform(.076, .100, (BUDGET,count))
    estimates = np.zeros((count, CHOICES, WIDTH))
    weight = np.zeros_like(estimates)
    visits = np.zeros((count, CHOICES), int)
    transfer = np.ones(count)
    input_energy, downstream_energy, mixer_residual = 0., 0., 0.
    for t in range(BUDGET):
        utility = (.105/np.sqrt(visits+.25)
                   +.30*np.minimum(np.linalg.norm(estimates, axis=2),.04)
                   -.044*(np.linalg.norm(weight, axis=2)>0))
        choice = np.argmax(utility, axis=1)
        p, k = np.divmod(choice,PUMPS)
        port = frame[indices,:,p]
        pump = frame[indices,:,PARENTS+k]
        # Each neighboring module sends a delayed portion of its old wave.
        ambient = coupling*np.roll(old,1,axis=0) * transfer[:,None,None]
        transfer[:] = np.sqrt(1-coupling**2)
        incident = (amplitude[t,:,None,None]*SIGNS[None,:,0,None]*port[:,None,:]
                    +PUMP*SIGNS[None,:,1,None]*pump[:,None,:]+ambient)
        latent = incident@frame
        transport(latent, edges, strengths, indices)
        altered = latent@frame.transpose(0,2,1)
        local_energy = np.sum(incident**2,axis=(1,2))
        mixer_residual = max(mixer_residual,float(np.max(np.abs(np.sum(altered**2,axis=(1,2))-local_energy))))
        # Global energy figures include work done at the driven boundary.
        input_energy += float(np.sum(local_energy)-np.sum(ambient**2))
        delta = np.einsum('f,cfd->cd',SIGNS[:,0]*SIGNS[:,1],altered-incident)/4
        visits[indices,choice] += 1
        current = estimates[indices,choice]
        estimates[indices,choice] = current+(delta-current)/visits[indices,choice,None]
        selected = estimates[indices,choice]
        admit = (visits[indices,choice]>=3)&(np.linalg.norm(selected,axis=1)>ADMISSION)
        weight[indices[admit],choice[admit]] = 1.85*selected[admit]
        old = np.stack([[second_gate(w,wgt) for w in waves]
                        for waves,wgt in zip(altered,weight[indices,choice])])
        downstream_energy += float(np.sum(old**2))
    audits = [verify(graph, learned) for graph,learned in zip(graphs,weight)]
    return dict(seed=seed, cells=count, modes=count*WIDTH, coupling=coupling,
                false_positives=sum(a['false'] for a in audits),
                functional=sum(a['functional'] for a in audits), possible=6*count,
                taps=CHOICES, probes_per_cell=BUDGET, input_energy=input_energy,
                downstream_energy=downstream_energy, mixer_residual=mixer_residual,
                seconds=perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    guard(Path('results'))
    root = Path('results/wave_wiring/lattice_scale')
    root.mkdir(exist_ok=True,parents=True)
    cases = [(size, 39000+j, c) for size in SIZES for j in range(REPEATS) for c in COUPLINGS]
    def file(size, seed, coupling):
        return root/f'{size}-{seed}-{coupling:.2f}.json'
    save(root/'protocol.json',dict(cases=cases, probes=BUDGET, eligible=CHOICES, width=WIDTH, threshold=ADMISSION))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(file(*c),pool.submit(simulate,*c)) for c in cases if not file(*c).exists()]
        for p,task in jobs:
            row=task.result()
            save(p,row)
            print(row['modes'],row['coupling'],row['functional'],row['possible'],row['false_positives'],flush=True)
    rows=[json.loads(file(*c).read_text()) for c in cases]
    result={}
    for s in SIZES:
        for c in COUPLINGS:
            group=[r for r in rows if r['cells']==s and r['coupling']==c]
            result[f'{s*WIDTH}_{c:.2f}']=dict(starts=len(group),functional=sum(r['functional'] for r in group),
                possible=sum(r['possible'] for r in group),false_positives=sum(r['false_positives'] for r in group),
                mean_seconds=float(np.mean([r['seconds'] for r in group])),
                max_mixer_residual=max(r['mixer_residual'] for r in group))
    save(root/'summary.json',result)


if __name__ == '__main__':
    main()
