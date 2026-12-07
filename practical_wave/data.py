"""Pinned measured waveform captures and official chronological splits."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np

REVISION = 'f91cad7405499ed6c61325e7d2304682b1c03ba4'
CAPTURES = ('DPA_200MHz','APA_200MHz','DPA_160MHz')
SPLITS = ('train','val','test')
BASE = f'https://raw.githubusercontent.com/lab-emi/OpenDPD/{REVISION}/datasets'


def load(capture, root):
    if capture not in CAPTURES:
        raise ValueError(capture)
    folder = Path(root)/capture
    folder.mkdir(parents=True,exist_ok=True)
    hashes={}
    for name in ['spec.json',*(f'{split}_{direction}.csv' for split in SPLITS for direction in ('input','output'))]:
        path=folder/name
        if not path.exists():
            with urlopen(f'{BASE}/{capture}/{name}',timeout=25) as source:
                raw=source.read()
            pending=path.with_suffix('.part')
            pending.write_bytes(raw)
            pending.replace(path)
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    result={}
    for split in SPLITS:
        pair=[np.loadtxt(folder/f'{split}_{direction}.csv',delimiter=',',skiprows=1)
              for direction in ('input','output')]
        if any(x.ndim!=2 or x.shape[1]!=2 or not np.isfinite(x).all() for x in pair) or len(pair[0])!=len(pair[1]):
            raise ValueError(f'Unexpected shape in {capture}/{split}')
        result[split]=tuple(x[:,0]+1j*x[:,1] for x in pair)
    x,y=result['train']
    scale_x=np.sqrt(np.mean(abs(x)**2))
    scale_y=np.sqrt(np.mean(abs(y)**2))
    if min(scale_x,scale_y)<=0:
        raise ValueError('A training capture has zero power')
    return {k:(x/scale_x,y/scale_y) for k,(x,y) in result.items()},dict(
        revision=REVISION, sha256=hashes, scales=[float(scale_x),float(scale_y)],
        count={k:len(v[0]) for k,v in result.items()})
