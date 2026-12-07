"""Pascal backend with persistent device buffers and a runtime Hamiltonian plan."""
import ctypes
import hashlib
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .wave_echo import DT, STEPS
from .wave_echo_fast import FastField


def pointer(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype,flags='C_CONTIGUOUS')


class CudaEngine:
    def __init__(self,directory):
        source=Path(__file__).with_suffix('.cu')
        directory.mkdir(parents=True,exist_ok=True)
        identifier=hashlib.sha256(source.read_bytes()).hexdigest()[:12]
        path=directory/f'general_sm61_{identifier}.so'
        if not path.exists():
            command=shutil.which('nvcc') or '/usr/local/cuda-12.9/bin/nvcc'
            pending=path.with_suffix('.tmp.so')
            subprocess.run([command,'-O3','-shared','-arch=sm_61','-Xcompiler=-fPIC',
                            str(source),'-o',str(pending)],check=True)
            pending.replace(path)
        self.lib=ctypes.CDLL(str(path.resolve()))
        self.lib.wave_create.restype=ctypes.c_void_p
        self.lib.wave_destroy.argtypes=[ctypes.c_void_p]
        self.lib.wave_error.argtypes=[ctypes.c_int]
        self.lib.wave_error.restype=ctypes.c_char_p
        array=pointer(np.float32)
        self.lib.wave_run.argtypes=[ctypes.c_void_p,array,array,array,pointer(np.int32),
                                   *([ctypes.c_int]*5),ctypes.c_float,ctypes.c_float,
                                   ctypes.c_ulonglong,array,pointer(np.float64)]
        self.handle=self.lib.wave_create()
        self.profile=np.zeros(2)

    def close(self):
        if self.handle:
            self.lib.wave_destroy(self.handle)
            self.handle=None

    def field(self,frequency,order):
        return CudaField(frequency,order,self)

    def run(self,z,y,plan,params,n,m,decay,observed):
        result=np.empty((len(z),m) if observed else z.shape,np.float32)
        times=np.empty(2)
        err=self.lib.wave_run(self.handle,np.ascontiguousarray(z,dtype=np.float32),
                              np.ascontiguousarray(y,dtype=np.float32),params,plan,n,m,len(z),len(plan),
                              STEPS,DT/2,np.exp(-decay*DT),observed,result,times)
        if err:
            raise RuntimeError(self.lib.wave_error(err).decode())
        self.profile+=times
        return result


class CudaField(FastField):
    def __init__(self,frequency,order,engine):
        super().__init__(frequency,order)
        self.engine=engine
        self.plan=np.ascontiguousarray(self.plan,np.int32)
        self.basics=np.r_[self.cos,self.sin]

    def perform(self,x,y,w,decay,observed):
        param=np.ascontiguousarray(np.r_[w,self.basics],np.float32)
        return self.engine.run(x,y,self.plan,param,len(self.frequency),len(w),decay,observed)

    def emit(self,x,w,decay):
        return self.perform(x,x,w,decay,0)

    def gradient(self,x,y,w,decay,observed):
        if any(n<0 or n>=64 for n in observed):
            raise ValueError('observed indices must be 0..63')
        mask=sum(1<<n for n in set(observed))
        return self.perform(x,y,w,decay,mask).mean(axis=0,dtype=np.float64)
