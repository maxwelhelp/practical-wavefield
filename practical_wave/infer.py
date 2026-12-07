"""Use a frozen field on input I/Q, maintaining state across chunks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import WaveField
from .streaming import FieldDynamics, FieldRunner


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='CSV with header and two I/Q columns')
    parser.add_argument('--output',type=Path,required=True,help='new output CSV path')
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--metadata',type=Path,required=True,help='summary.json from the training capture')
    parser.add_argument('--block',type=int,default=4096)
    args=parser.parse_args()
    if args.block<=0:
        parser.error('block must be positive')
    source=np.loadtxt(args.input,delimiter=',',skiprows=1,ndmin=2)
    if source.ndim!=2 or source.shape[1]!=2 or len(source)==0 or not np.isfinite(source).all():
        parser.error('expected nonempty finite I/Q samples in two CSV columns')
    scales=json.loads(args.metadata.read_text())['data']['scales']
    if len(scales)!=2 or not np.isfinite(scales).all() or min(scales)<=0:
        parser.error('invalid frozen training scales')
    checkpoint=torch.load(args.model,map_location='cpu',weights_only=True)
    parameters=checkpoint.get('field',checkpoint)
    dynamics=FieldDynamics(**checkpoint.get('dynamics',{}))
    field=WaveField(parameters['coupling'].shape[0])
    field.load_state_dict(parameters)
    run=FieldRunner(field,dynamics)
    with args.output.open('x') as out:
        out.write('I,Q\n')
        for start in range(0,len(source),args.block):
            piece=source[start:start+args.block]
            carrier=(piece[:,0]+1j*piece[:,1])/scales[0]
            predicted=run.run(carrier)*scales[1]
            np.savetxt(out,np.column_stack((predicted.real,predicted.imag)),delimiter=',',fmt='%.9g')
    print(f'{run.position} samples | {len(run.active)} mixing ports | {run.effective_parameters} active real parameters')


if __name__=='__main__':
    main()
