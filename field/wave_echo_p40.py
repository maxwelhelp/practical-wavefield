"""Build, validate and time a fused FP32 echo on Pascal compute capability 6.1."""
import argparse
import ctypes
import hashlib
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np

from .active_wave import save
from .wave_echo import DT, STEPS, TRIADS, batch, chain_rule, forward, operators, relative

ARRAY = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
SOURCE = Path(__file__).with_suffix('.cu')


class PascalEcho:
    def __init__(self, output):
        output.mkdir(parents=True, exist_ok=True)
        source_id = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
        lib = output / f'echo_sm61_{source_id}.so'
        if not lib.exists():
            compiler = shutil.which('nvcc') or '/usr/local/cuda-12.9/bin/nvcc'
            temp = lib.with_suffix('.tmp.so')
            subprocess.run([compiler, '-O3', '-shared', '-arch=sm_61', '-Xcompiler=-fPIC',
                            str(SOURCE), '-o', str(temp)], check=True)
            temp.replace(lib)
        self.library = ctypes.CDLL(str(lib.resolve()))
        self.entry = self.library.wave_echo
        self.entry.argtypes = [ARRAY, ARRAY, ARRAY, ctypes.c_int, ctypes.c_int,
                               ctypes.c_float, ctypes.c_float, ctypes.c_int, ARRAY, ARRAY]
        self.entry.restype = ctypes.c_int
        self.library.wave_cuda_error.argtypes = [ctypes.c_int]
        self.library.wave_cuda_error.restype = ctypes.c_char_p

    def gradient(self, z, target, gains, frequencies, decay, outputs=(6,)):
        if z.shape[1:] != (2, 7) or target.shape != z.shape or len(z) == 0 or len(gains) != 4:
            raise ValueError('This compiled kernel supports the four-edge, seven-mode chain')
        start = np.ascontiguousarray(z, dtype=np.float32)
        goal = np.ascontiguousarray(target, dtype=np.float32)
        config = np.ascontiguousarray(np.r_[gains, np.cos(frequencies*DT/2),
                                           np.sin(frequencies*DT/2)], dtype=np.float32)
        gradient = np.empty((len(z), 4), np.float32)
        codes = np.empty_like(start)
        observed = sum(1 << k for k in set(outputs))
        if not 0 < observed < 128:
            raise ValueError("Observed modes must be indices from 0 to 6")
        error = self.entry(start, goal, config, len(z), STEPS, DT, np.exp(-decay*DT),
                           observed, gradient, codes)
        if error:
            raise RuntimeError(self.library.wave_cuda_error(error).decode())
        return gradient.mean(axis=0, dtype=np.float64), codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/wave_echo/p40'))
    parser.add_argument('--sizes', type=int, nargs='+', default=[16, 256, 2048])
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    device = PascalEcho(args.output / 'build')
    rng = np.random.default_rng(84123)
    topology = operators(TRIADS)
    rows = []
    for size in args.sizes:
        initial = batch(rng, size)
        frequency = rng.uniform(.3, .85, 7)
        gains = rng.uniform(.31,.52,4)
        for decay in (0., .20):
            target = forward(initial,gains+.24,frequency,topology,decay)
            def cpu():
                return chain_rule(initial,target,gains,frequency,topology,decay,[6])
            def gpu():
                return device.gradient(initial,target,gains,frequency,decay)
            expected, measured = cpu(), gpu()
            err = [relative(a,b) for a,b in zip(measured,expected)]
            if max(err)>5e-4:
                raise AssertionError((size,decay,err))
            def sample(callback):
                seconds = []
                for _ in range(args.repeats):
                    start=perf_counter()
                    callback()
                    seconds.append(perf_counter()-start)
                return float(np.median(seconds))
            row=dict(size=size, gamma=decay, weight_relative_error=err[0], code_relative_error=err[1],
                     cpu_seconds=sample(cpu), gpu_seconds=sample(gpu))
            rows.append(row)
            print(row, flush=True)
    save(args.output/'summary.json',dict(rows=rows, reference='FP64 CPU exact BPTT', precision='FP32', arch='sm_61'))


if __name__=='__main__':
    main()
