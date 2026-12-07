"""Fused GPU deployment of the calibrated phase receiver."""

import ctypes
import hashlib
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile

import torch
from torch import nn

from .receiver import (
    AdaptiveReceiver,
    Correlation,
    FixedReceiver,
    SAMPLES,
    delay_phase,
    freqs,
    spectrum,
)


def compile_kernel(directory, arch):
    source = Path(__file__).with_suffix(".cu")
    name = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    target = directory / f"receiver_{arch}_{name}.so"
    if not target.exists():
        nvcc = shutil.which("nvcc") or "/usr/local/cuda-12.9/bin/nvcc"
        with NamedTemporaryFile(suffix=".so", dir=directory, delete=False) as temp:
            pending = Path(temp.name)
        try:
            subprocess.run(
                [
                    nvcc,
                    "-O3",
                    "-shared",
                    "-Xcompiler=-fPIC",
                    f"-arch={arch}",
                    str(source),
                    "-o",
                    str(pending),
                ],
                check=True,
            )
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    library = ctypes.CDLL(str(target.resolve()))
    ptr = ctypes.c_void_p
    library.phase_detect.argtypes = [
        ptr,
        ptr,
        ptr,
        ptr,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ptr,
        ptr,
    ]
    library.phase_detect.restype = ctypes.c_int
    return library


class CudaReceiver(nn.Module):
    """Retain GPU-resident calibration and use the calling PyTorch CUDA stream."""

    def __init__(self, source, *, build=".build", arch=None):
        super().__init__()
        self.mode = 0
        if isinstance(source, Correlation):
            self.mode = 2 if source.phat else 1
            angular = freqs(source.delays.device)
            template = delay_phase(-source.delays, angular)
            bands = torch.full_like(template.real, 1.0 / SAMPLES)
            source = FixedReceiver(
                bands, template * bands, torch.zeros_like(source.delays)
            )
        if not source.bands.is_cuda or source.reference is None:
            raise ValueError("provide a frozen coherent receiver on CUDA")
        device = source.bands.device
        major, minor = torch.cuda.get_device_capability(device)
        self.library = compile_kernel(build, arch or f"sm_{major}{minor}")
        self.register_buffer("bands", source.bands.contiguous())
        self.register_buffer("reference", source.reference.contiguous())
        self.register_buffer("offset", source.offset.contiguous())
        self.threshold = (
            source.threshold if isinstance(source, AdaptiveReceiver) else 1.0
        )
        self.strength = source.strength if isinstance(source, AdaptiveReceiver) else 0.0

    @torch.no_grad()
    def forward(self, wave):
        if (
            wave.device != self.bands.device
            or wave.dtype != torch.complex64
            or wave.ndim != 3
            or wave.shape[1:] != (2, SAMPLES)
            or not len(wave)
        ):
            raise ValueError(
                "expected complex64 (batch, 2, 64) on the calibration CUDA device"
            )
        with torch.cuda.device(wave.device):
            fourier = spectrum(wave).contiguous()
            result = torch.empty(
                (len(wave), len(self.offset)), device=wave.device, dtype=torch.float32
            )
            status = self.library.phase_detect(
                fourier.data_ptr(),
                self.bands.data_ptr(),
                self.reference.data_ptr(),
                self.offset.data_ptr(),
                len(wave),
                len(self.offset),
                self.threshold,
                self.strength,
                self.mode,
                result.data_ptr(),
                torch.cuda.current_stream(wave.device).cuda_stream,
            )
            if status:
                raise RuntimeError(f"CUDA detector launch failed with error {status}")
            return result
