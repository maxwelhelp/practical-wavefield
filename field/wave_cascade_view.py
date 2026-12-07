"""Replay saved measured projections from an independently verified cascade."""
import argparse
import json
from pathlib import Path
import time

from .active_wave import save
from .live_development import serve
from .wave_echo_cascade import one_attempt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8769)
    parser.add_argument('--output',type=Path,default=Path('results/wave_echo_live/cascade_paired/view-90570.json'))
    args=parser.parse_args()
    if not args.output.exists():
        measured=one_attempt((90570,'chain','paired',True))
        if not measured['reaches_five']:
            raise RuntimeError('Verified seed failed exact replay')
        save(args.output,measured)
    source=json.loads(args.output.read_text())
    runtime={'body':b'{}'}
    server=serve(('127.0.0.1',args.port),runtime)
    print(f'http://127.0.0.1:{server.server_port}/',flush=True)
    try:
        while True:
            history=[]
            for event in source['trace']:
                error=event['forecast']
                baseline=event['fixed_forecast']
                history.append(dict(stage=0,held={name:dict(mse=mse,best=baseline[name]) for name,mse in error.items()}))
                frame=dict(kind='cascade',**event['frame'],step=event['level'],total=source['depth'],stage=0,
                           history=history,mse=error['combined'],baseline_mse=baseline['combined'])
                runtime['body']=json.dumps(frame).encode()
                time.sleep(3.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__=='__main__':
    main()
