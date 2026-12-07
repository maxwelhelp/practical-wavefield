"""Extend the frozen thermostat protocol without spending the internal reservoir."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from . import wave_endogenous_growth as core
from .active_wave import save

WINDOWS=300
ENERGY=16000
SEEDS=range(49500,49506)
MODES=('extended_reservoir','scaled_power','scaled_fixed_n','fixed_kappa')


def case(seed,mode):
    # Local process limits only. Coupling, birth and certification thresholds
    # are exactly those of the 16,000-tick confirmation experiment.
    saved_windows,saved_energy=core.WINDOWS,core.RESERVOIR
    try:
        core.WINDOWS=WINDOWS
        core.RESERVOIR=ENERGY/(2 if mode=='extended_reservoir' else 1)
        return core.attempt(seed,mode)
    finally:
        core.WINDOWS,core.RESERVOIR=saved_windows,saved_energy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    root=Path('results/wave_endogenous_growth/long')
    root.mkdir(exist_ok=True,parents=True)
    protocol=dict(seeds=list(SEEDS),modes=list(MODES),windows=WINDOWS,reserve=ENERGY,
                  dynamics_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest())
    frozen=root/'protocol.json'
    if frozen.exists() and json.loads(frozen.read_text())!=protocol:
        raise ValueError('Earlier long trajectories used different dynamics')
    save(frozen,protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending=[(s,m,pool.submit(case,s,m)) for s in SEEDS for m in MODES if not (root/f'{s}-{m}.json').exists()]
        for s,m,job in pending:
            row=job.result()
            save(root/f'{s}-{m}.json',row)
            print(s,m,row['quality']['depth'],row['quality']['verified'],row['last_birth'],flush=True)
    aggregate={}
    for mode in MODES:
        members=[json.loads((root/f'{s}-{mode}.json').read_text()) for s in SEEDS]
        checkpoints={}
        for tick in (16000,32000,48000):
            active=[min(row['trace'],key=lambda moment:abs(moment['tick']-tick)) for row in members]
            checkpoints[str(tick)]={name:float(np.mean([x[name] for x in active])) for name in
                ('modes','depth','verified','retained','energy','linear_bits','kappa','remaining','external','error_shifted')}
        final_births=[sum(b['tick']>=40000 for b in row['births']) for row in members]
        aggregate[mode]=dict(n=len(members),checkpoints=checkpoints,last_births_after_40000=sum(final_births),
            max_depth=max(r['peak_depth'] for r in members),
            max_energy_error=max(r['overall_energy_residual'] for r in members),
            runtime=float(np.sum([r['runtime_seconds'] for r in members])))
    save(root/'summary.json',aggregate)


if __name__=='__main__':
    main()
