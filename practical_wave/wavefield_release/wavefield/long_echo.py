"""Replay a real additive input through a conservative field and return the echo reconstruction."""

import ctypes
from time import perf_counter
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .hamiltonian import operators
from .wave_cuda_general import CudaEngine


class DrivenEcho:
    def __init__(self, engine, frequency, triads, dt, *, device="cuda:0"):
        self.dt = dt
        self.n = len(frequency)
        self.m = len(triads)
        self.lib = engine.lib
        self.device = torch.device(device)
        self.plan = torch.tensor(
            engine.field(frequency, operators(triads), dt=dt).plan,
            device=self.device,
            dtype=torch.int32,
        )
        self.frequency = np.asarray(frequency)
        i, ptr = ctypes.c_int, ctypes.c_void_p
        self.lib.wave_driven_echo.argtypes = [
            ptr,
            ptr,
            ptr,
            ptr,
            ptr,
            i,
            i,
            i,
            i,
            i,
            i,
            ctypes.c_double,
            i,
            ptr,
            ptr,
            ptr,
            i,
            ptr,
            ptr,
            ptr,
        ]
        self.lib.wave_driven_echo.restype = i
        self.lib.wave_driven_local_bytes.argtypes = [i]
        self.lib.wave_driven_local_bytes.restype = i

    def params(self, weights, dtype):
        phase = self.frequency * self.dt / 2
        return torch.tensor(
            np.r_[weights, np.cos(phase), np.sin(phase)],
            device=self.device,
            dtype=dtype,
        )

    def emit(self, initial, drive, params):
        return self.run(initial, drive, initial, params, forward_only=True)

    def run(self, initial, drive, target, params, *, stride=0, forward_only=False):
        if initial.shape != target.shape or initial.shape != (len(drive), 2, self.n):
            raise ValueError(
                "expected quadratures (batch, 2, modes) and a matching drive"
            )
        if (
            drive.ndim not in (2, 3)
            or params.shape != (self.m + 2 * self.n,)
            or initial.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("invalid drive, parameter shape, or precision")
        if stride < 0:
            raise ValueError("anchor stride must be nonnegative")
        if forward_only:
            stride = 0
        for tensor in (initial, drive, target, params):
            if (
                not tensor.is_contiguous()
                or tensor.device != self.device
                or tensor.dtype != initial.dtype
            ):
                raise ValueError(
                    "use contiguous inputs on the field CUDA device at a common precision"
                )
        final = torch.empty_like(initial)
        reconstructed = torch.empty_like(initial) if not forward_only else None
        gradient = (
            initial.new_empty((len(initial), self.m)) if not forward_only else None
        )
        worst = initial.new_empty((len(initial),)) if not forward_only else None
        anchors = (
            initial.new_empty(
                (len(initial), (drive.shape[1] - 1) // stride + 1, 2, self.n)
            )
            if stride
            else None
        )
        with torch.cuda.device(self.device):
            status = self.lib.wave_driven_echo(
                initial.data_ptr(),
                drive.data_ptr(),
                target.data_ptr(),
                params.data_ptr(),
                self.plan.data_ptr(),
                self.n,
                self.m,
                len(self.plan),
                drive.shape[1],
                len(initial),
                drive.shape[-1] if drive.ndim == 3 else 1,
                self.dt / 2,
                int(initial.dtype == torch.float64),
                final.data_ptr(),
                reconstructed.data_ptr() if reconstructed is not None else None,
                gradient.data_ptr() if gradient is not None else None,
                stride,
                anchors.data_ptr() if anchors is not None else None,
                worst.data_ptr() if worst is not None else None,
                torch.cuda.current_stream(self.device).cuda_stream,
            )
        if status:
            raise RuntimeError(self.lib.wave_error(status).decode())
        return final if forward_only else (final, reconstructed, gradient, worst)


class DiagonalSSM(nn.Module):
    """Checkpointed complex one-pole filters with a causal FFT implementation."""

    def __init__(self, modes):
        super().__init__()
        self.phase = nn.Parameter(torch.linspace(0.05, 0.45, modes))
        self.log_radius = nn.Parameter(torch.full((modes,), -4.0))
        self.drive = nn.Parameter(torch.ones(modes))

    def segment(self, x, state):
        size = x.shape[-1]
        n = 1 << (2 * size - 1).bit_length()
        phase = torch.complex(-self.log_radius.exp(), self.phase)
        tick = torch.arange(size, device=x.device)
        filter_ = (phase[:, None] * tick).exp()
        spectrum = torch.fft.fft(x, n=n)
        response = torch.fft.ifft(spectrum[:, None] * torch.fft.fft(filter_, n=n))[
            ..., :size
        ]
        result = (
            response * self.drive[:, None]
            + state[..., None] * filter_ * phase.exp()[:, None]
        )
        return result[..., -1].contiguous()

    def forward(self, x):
        state = torch.zeros(
            (len(x), len(self.phase)), device=x.device, dtype=torch.complex64
        )
        for part in x.split(512, dim=1):
            state = checkpoint(self.segment, part, state, use_reentrant=False)
        return state


def measured(device, operation):
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    result = operation()
    torch.cuda.synchronize(device)
    return result, dict(
        seconds=perf_counter() - start,
        extra_torch_peak_bytes=torch.cuda.max_memory_allocated(device) - before,
    )


def gru_step(net, drive, *, cudnn):
    net.zero_grad(set_to_none=True)
    state = drive.new_zeros((1, len(drive), net.hidden_size))

    def segment(x, h):
        with torch.backends.cudnn.flags(enabled=cudnn):
            return net(x[..., None], h)[1]

    for part in drive.split(512, dim=1):
        state = checkpoint(segment, part, state, use_reentrant=False)
    state.square().mean().backward()


def benchmark_gru(args):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(7317)
    net = nn.GRU(1, 14, batch_first=True).to(device)
    warmup = torch.zeros(args.batch, 512, device=device)
    gru_step(net, warmup, cudnn=False)
    del warmup
    torch.cuda.synchronize(device)
    rows = {}
    for steps in args.lengths:
        inputs = torch.randn(args.batch, steps, device=device) * 0.0007
        net.zero_grad(set_to_none=True)
        _, result = measured(device, lambda: gru_step(net, inputs, cudnn=False))
        rows[steps] = dict(**result, input_bytes=inputs.numel() * inputs.element_size())
        print(steps, rows[steps], flush=True)
    return dict(
        device=torch.cuda.get_device_name(device),
        precision="float32",
        batch=args.batch,
        checkpoint_interval=512,
        cudnn=False,
        warmed_up=True,
        rows=rows,
    )


def benchmark(args):
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    frequencies = np.array((0.45, 0.54, 0.62, 0.99, 1.16, 1.53, 1.70))
    triads = ((0, 1, 3), (1, 2, 4), (1, 3, 5), (1, 4, 6))
    weights = np.array((0.38, 0.28, 0.34, 0.32))
    engine = CudaEngine(".build", arch=args.arch)
    try:
        model = DrivenEcho(engine, frequencies, triads, 0.09, device=device)
        gru = nn.GRU(1, 14, batch_first=True).to(device)
        ssm = DiagonalSSM(14).to(device)
        rng = torch.Generator(device=device).manual_seed(7317)
        rows = {}
        for steps in args.lengths:
            initial = (
                torch.randn(args.batch, 2, model.n, device=device, generator=rng) * 0.14
            )
            drive = (
                torch.randn(args.batch, steps, device=device, generator=rng) * 0.0007
            )
            target = 0.11 * torch.randn(initial.shape, device=device, generator=rng)
            entry = {}
            gradients = {}
            for case, dtype, stride in (
                ("fp32", torch.float32, 0),
                ("fp64", torch.float64, 0),
                ("fp32_anchor512", torch.float32, 512),
                ("fp64_anchor512", torch.float64, 512),
            ):
                x, u, y = (t.to(dtype) for t in (initial, drive, target))
                params = model.params(weights, dtype)

                def operation():
                    return model.run(x, u, y, params, stride=stride)

                (final, recon, gradient, worst), timing = measured(device, operation)
                err = (recon - x).flatten(1).norm(dim=1) / x.flatten(1).norm(dim=1)
                gradients[case] = gradient
                finite_difference = None
                if steps <= 1000:
                    diff = 1e-7 if dtype == torch.float64 else 1e-3
                    plus, minus = params.clone(), params.clone()
                    plus[0] += diff
                    minus[0] -= diff
                    a = (model.emit(x, u, plus) - y).square().flatten(1).sum(dim=1)
                    b = (model.emit(x, u, minus) - y).square().flatten(1).sum(dim=1)
                    finite_difference = float(
                        ((a - b) / (2 * diff) - gradient[:, 0]).abs().max()
                    )
                entry[case] = dict(
                    **timing,
                    input_bytes=u.numel() * u.element_size(),
                    local_bytes_per_thread=engine.lib.wave_driven_local_bytes(
                        int(dtype == torch.float64)
                    ),
                    reconstruction_max=float(err.max()),
                    reconstruction_median=float(err.median()),
                    worst_interval_relative=float(worst.max())
                    if stride
                    else float(err.max()),
                    gradient_norm=float(gradient.norm()),
                    anchor_bytes=(
                        len(x)
                        * ((steps - 1) // stride + 1)
                        * 2
                        * model.n
                        * x.element_size()
                    )
                    if stride
                    else 0,
                    finite=bool(
                        torch.isfinite(final).all() and torch.isfinite(gradient).all()
                    ),
                    finite_difference_max=finite_difference,
                )
            gold = gradients["fp64_anchor512"]
            for name, observed in gradients.items():
                entry[name]["gradient_error_against_fp64_anchor"] = float(
                    (observed - gold).norm() / gold.norm().clamp_min(1e-20)
                )
            for name, net in (("gru", gru), ("checkpointed_diagonal_ssm", ssm)):

                def train():
                    if name == "gru":
                        gru_step(net, drive, cudnn=True)
                    else:
                        net.zero_grad(set_to_none=True)
                        net(drive).abs().square().mean().backward()

                try:
                    _, result = measured(device, train)
                except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                    if not any(
                        s in str(error).lower()
                        for s in ("allocation_failed", "out of memory")
                    ):
                        raise
                    result = dict(oom=True, error=str(error))
                    torch.cuda.empty_cache()
                entry[name] = dict(
                    **result, input_bytes=drive.numel() * drive.element_size()
                )
            rows[steps] = entry
            print(steps, entry, flush=True)
        return dict(
            device=torch.cuda.get_device_name(device), batch=args.batch, runs=rows
        )
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arch", default="sm_61")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lengths", type=int, nargs="+", default=(1000, 10000, 100000))
    parser.add_argument("--output", type=Path, default=Path("results/long_echo.json"))
    parser.add_argument("--gru-only", action="store_true")
    args = parser.parse_args()
    if min(args.batch, *args.lengths) < 1:
        parser.error("length and batch must be positive")
    results = benchmark_gru(args) if args.gru_only else benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
