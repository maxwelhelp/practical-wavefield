"""Compact DCLS-style SNN reference for the shared SHD/SSC protocol."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import cuda, float32
import torch
from torch import nn
from torch.nn import functional as F

from .delay_spikes import CHANNELS, fit, prepared, score


class DelayedConvolution(nn.Module):
    """One normalized Gaussian lobe per synapse, over a causal 12-tick support."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(outputs, inputs))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        self.position = nn.Parameter(torch.rand_like(self.weight) * 2 - 1)
        self.register_buffer("lags", torch.arange(12, -1, -1, dtype=torch.float32))

    def forward(self, signal, sigma):
        delay = self.position.sigmoid() * 12
        kernel = (-0.5 * ((self.lags - delay[..., None]) / sigma) ** 2).softmax(dim=-1)
        response = F.conv1d(F.pad(signal, (12, 0)), self.weight[..., None] * kernel)
        return response


def lif(signal):
    """Discrete leaky integrate-and-fire with soft reset and surrogate gradient."""
    membrane = torch.zeros_like(signal[..., 0])
    spikes = []
    for current in signal.unbind(-1):
        membrane = membrane * 0.55 + current
        over = membrane - 0.65
        spike = (over >= 0).to(membrane.dtype)
        smooth = (over * 2).sigmoid()
        spikes.append(spike + (smooth - smooth.detach()))
        membrane = membrane - 0.65 * spike
    return torch.stack(spikes, dim=-1)


@cuda.jit
def lif_forward(signal, spikes, slopes):
    cell = cuda.grid(1)
    if cell >= signal.shape[1]:
        return
    membrane = float32(0.0)
    for tick in range(signal.shape[0]):
        membrane = float32(0.55) * membrane + signal[tick, cell]
        over = membrane - float32(0.65)
        spike = over >= 0
        smooth = float32(1.0) / (float32(1.0) + math.exp(float32(-2.0) * over))
        spikes[tick, cell] = float32(spike)
        slopes[tick, cell] = float32(2.0) * smooth * (float32(1.0) - smooth)
        if spike:
            membrane -= float32(0.65)


@cuda.jit
def lif_backward(grad_spikes, slopes, grad_input):
    cell = cuda.grid(1)
    if cell >= slopes.shape[1]:
        return
    carry = float32(0.0)
    for tick in range(slopes.shape[0] - 1, -1, -1):
        carry = float32(0.55) * carry + grad_spikes[tick, cell] * slopes[tick, cell]
        grad_input[tick, cell] = carry


def launch(kernel, *tensors):
    reference = tensors[0]
    with torch.cuda.device(reference.device):
        stream = cuda.external_stream(
            torch.cuda.current_stream(reference.device).cuda_stream
        )
        arrays = [cuda.as_cuda_array(t.detach(), sync=False) for t in tensors]
        kernel[(reference.shape[1] + 127) // 128, 128, stream](*arrays)


class CudaLIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, signal):
        time_first = signal.movedim(-1, 0).contiguous().flatten(1)
        spikes, slopes = torch.empty_like(time_first), torch.empty_like(time_first)
        launch(lif_forward, time_first, spikes, slopes)
        ctx.save_for_backward(slopes)
        return spikes.reshape(signal.shape[-1], *signal.shape[:-1]).movedim(0, -1)

    @staticmethod
    def backward(ctx, gradient):
        (slopes,) = ctx.saved_tensors
        time_first = gradient.movedim(-1, 0).contiguous().flatten(1)
        result = torch.empty_like(time_first)
        launch(lif_backward, time_first, slopes, result)
        return result.reshape(gradient.shape[-1], *gradient.shape[:-1]).movedim(0, -1)


class CompactSNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        width = {20: 42, 35: 57}[classes]
        self.front = DelayedConvolution(CHANNELS, width)
        self.hidden = DelayedConvolution(width, width)
        self.front_norm = nn.BatchNorm1d(width)
        self.hidden_norm = nn.BatchNorm1d(width)
        self.output = nn.Linear(width, classes)
        self.sigma = 1.25

    def forward(self, signal):
        spiking = (
            CudaLIF.apply if signal.is_cuda and signal.dtype == torch.float32 else lif
        )
        x = spiking(self.front_norm(self.front(signal.transpose(1, 2), self.sigma)))
        y = spiking(
            self.hidden_norm(self.hidden(F.dropout(x, 0.25, self.training), self.sigma))
        )
        return self.output(y.mean(-1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("shd", "ssc"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--archives", type=Path, default=Path(".data"))
    parser.add_argument("--output", type=Path, default=Path("results/delay"))
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17,))
    parser.add_argument("--train-limit", type=int, default=0)
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    # This also works on drivers whose cuDNN implementation cannot allocate workspaces.
    torch.backends.cudnn.enabled = False
    train, valid, test = prepared(args.archives, args.dataset, args.train_limit)
    rows = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        model = CompactSNN(20 if args.dataset == "shd" else 35).to(args.device)
        start = perf_counter()
        validation = fit(model, train, valid, args, seed)
        correct = score(model, test, args.device, args.batch)
        rows.append(
            dict(
                seed=seed,
                accuracy=float(np.mean(correct)),
                test_correct=correct,
                validation=validation,
                allocated_parameters=sum(p.numel() for p in model.parameters()),
                seconds=perf_counter() - start,
            )
        )
        print(args.dataset, seed, rows[-1]["accuracy"], validation, flush=True)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / (args.dataset + "_snn.json")).write_text(
            json.dumps(
                dict(
                    dataset=args.dataset,
                    batch=args.batch,
                    epochs=args.epochs,
                    rows=rows,
                )
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
