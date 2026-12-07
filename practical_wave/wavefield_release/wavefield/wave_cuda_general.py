"""Pascal backend with persistent device buffers and a runtime Hamiltonian plan."""

import ctypes
import hashlib
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .hamiltonian import DT, STEPS
from .wave_echo_fast import FastField


def pointer(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")


class CudaEngine:
    def __init__(self, directory, arch="sm_61"):
        source = Path(__file__).with_suffix(".cu")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        identifier = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
        path = directory / f"wave_echo_{arch}_{identifier}.so"
        if not path.exists():
            command = shutil.which("nvcc") or "/usr/local/cuda-12.9/bin/nvcc"
            pending = path.with_suffix(".tmp.so")
            subprocess.run(
                [
                    command,
                    "-O3",
                    "-shared",
                    f"-arch={arch}",
                    "-Xcompiler=-fPIC",
                    str(source),
                    "-o",
                    str(pending),
                ],
                check=True,
            )
            pending.replace(path)
        self.lib = ctypes.CDLL(str(path.resolve()))
        self.lib.wave_create.restype = ctypes.c_void_p
        self.lib.wave_destroy.argtypes = [ctypes.c_void_p]
        self.lib.wave_error.argtypes = [ctypes.c_int]
        self.lib.wave_error.restype = ctypes.c_char_p
        array = pointer(np.float32)
        self.lib.wave_run.argtypes = [
            ctypes.c_void_p,
            array,
            array,
            array,
            pointer(np.int32),
            *([ctypes.c_int] * 5),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_ulonglong,
            ctypes.c_int,
            array,
            pointer(np.float64),
        ]
        self.lib.wave_run.restype = ctypes.c_int
        self.handle = self.lib.wave_create()
        self.profile = np.zeros(2)

    def close(self):
        if self.handle:
            self.lib.wave_destroy(self.handle)
            self.handle = None

    def field(self, frequency, order, **options):
        return CudaField(frequency, order, self, **options)

    def run(
        self,
        z,
        y,
        plan,
        params,
        n,
        m,
        decay,
        observed,
        seeded=False,
        *,
        steps=STEPS,
        dt=DT,
    ):
        result = np.empty((len(z), m) if observed else z.shape, np.float32)
        times = np.empty(2)
        err = self.lib.wave_run(
            self.handle,
            np.ascontiguousarray(z, dtype=np.float32),
            np.ascontiguousarray(y, dtype=np.float32),
            params,
            plan,
            n,
            m,
            len(z),
            len(plan),
            steps,
            dt / 2,
            np.exp(-decay * dt),
            observed,
            int(seeded),
            result,
            times,
        )
        if err:
            raise RuntimeError(self.lib.wave_error(err).decode())
        self.profile += times
        return result


class CudaField(FastField):
    def __init__(self, frequency, order, engine, **options):
        super().__init__(frequency, order, **options)
        self.engine = engine
        self.plan = np.ascontiguousarray(self.plan, np.int32)
        self.basics = np.r_[self.cos, self.sin]

    def perform(self, x, y, w, decay, observed, seeded=False):
        param = np.ascontiguousarray(np.r_[w, self.basics], np.float32)
        return self.engine.run(
            x,
            y,
            self.plan,
            param,
            len(self.frequency),
            len(w),
            decay,
            observed,
            seeded,
            steps=self.steps,
            dt=self.dt,
        )

    def emit(self, x, w, decay):
        return self.perform(x, x, w, decay, 0)

    def gradient(self, x, y, w, decay, observed):
        if any(n < 0 or n >= 64 for n in observed):
            raise ValueError("observed indices must be 0..63")
        mask = sum(1 << n for n in set(observed))
        return self.perform(x, y, w, decay, mask).mean(axis=0, dtype=np.float64)

    def gradient_seed(self, x, output_derivative, w, decay, observed):
        if any(n < 0 or n >= len(self.frequency) for n in observed):
            raise ValueError("invalid observed port")
        if np.shape(output_derivative) != np.shape(x):
            raise ValueError("output derivative must match modal state")
        mask = sum(1 << n for n in set(observed))
        if not mask:
            return np.zeros_like(w, dtype=float)
        return self.perform(x, output_derivative, w, decay, mask, True).mean(
            axis=0, dtype=np.float64
        )
