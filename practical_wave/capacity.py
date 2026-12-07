"""Single-start capacity check with approximately 800 real parameters."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .benchmark import db, fit, forecast, measure, nmse, timed, WARMUP
from .calibrate import design
from .data import CAPTURES,load
from .model import SmallGRU,WaveField,parameters
from .streaming import FieldRunner


class WideField(WaveField):
    def __init__(self):
        super().__init__(40)


class Width14GRU(SmallGRU):
    def __init__(self):
        super().__init__(14)


class TDNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Conv1d(2,12,7)
        self.second=nn.Conv1d(12,10,5)
        self.port=nn.Conv1d(10,2,1)

    def forward(self,z):
        paired=torch.view_as_real(z).transpose(1,2)
        hidden=torch.tanh(self.first(F.pad(paired,(6,0))))
        hidden=torch.tanh(self.second(F.pad(hidden,(4,0))))
        return .86*z+torch.view_as_complex(self.port(hidden).transpose(1,2).contiguous())


def evaluate(capture,base,steps,device,directory):
    data,_=load(capture,base)
    root=directory/capture
    folder=root/'capacity'
    folder.mkdir(exist_ok=True,parents=True)
    peak=np.quantile(abs(data['train'][0]),.9)
    results={}
    for model_type in (WideField,Width14GRU,TDNN):
        model,val,cost=fit(model_type,data,device,11,steps,folder)
        x,y=data['test']
        first,seconds=timed(lambda:forecast(model,x,device),repeat=3)
        result=dict(parameters=parameters(model),train_seconds=cost,val_db=db(val),
                    **measure(y,x,first,peak,seconds))
        if model_type is WideField:
            model=model.cpu()
            design_train=design(model,data['train'][0])[WARMUP:].astype(complex)
            val_x=design(model,data['val'][0])[WARMUP:]
            gram=design_train.conj().T@design_train
            cross=design_train.conj().T@data['train'][1][WARMUP:]
            diagonal=gram.diagonal().real.clip(.01)
            options=[]
            for penalty in (1e-8,1e-6,1e-4,1e-2):
                w=np.linalg.solve(gram+penalty*np.diag(diagonal),cross)
                options.append((nmse(data['val'][1][WARMUP:],val_x@w),w))
            new_val,w=min(options,key=lambda row:row[0])
            if db(new_val)<db(val):
                with torch.no_grad():
                    taps=len(model.direct)
                    model.direct.copy_(torch.from_numpy(np.stack((w[:taps].real,w[:taps].imag),axis=-1)))
                    weights=w[taps:].reshape(model.coupling.shape[:-1])
                    model.coupling.copy_(torch.from_numpy(np.stack((weights.real,weights.imag),axis=-1)))
                torch.save(model.state_dict(),folder/'WideField-calibrated.pt')
                runner=FieldRunner(model)
                def replay():
                    runner.reset()
                    return runner.run(x)
                result_calibrated,secs=timed(replay,repeat=4)
                result['recalibrated']=dict(val_db=db(new_val),**measure(y,x,result_calibrated,peak,secs))
        results[model_type.__name__]=result
        print(capture,model_type.__name__,result,flush=True)
        (folder/'summary.json').write_text(json.dumps(dict(steps=steps,seed=11,results=results),indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',choices=CAPTURES,required=True)
    parser.add_argument('--steps',type=int,default=320)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--data',type=Path,default=Path('practical_wave/data'))
    parser.add_argument('--output',type=Path,default=Path('practical_wave/results'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.capture,args.data,args.steps,torch.device(args.device),args.output)

if __name__=='__main__':
    main()
