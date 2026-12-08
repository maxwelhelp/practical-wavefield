"""Small, matched-parameter sequential image pilot with CUDA echo gradients."""

import argparse
from hashlib import md5
import json
import pickle
from pathlib import Path
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .long_echo import DiagonalSSM, DrivenEcho
from .wave_cuda_general import CudaEngine


class DrivenGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, field, initial, drive, weight, rotation):
        params = torch.cat((weight.double(), rotation))
        final = field.emit(initial, drive, params)
        ctx.field = field
        ctx.save_for_backward(initial, drive, params, final)
        return final.float()

    @staticmethod
    def backward(ctx, seed):
        initial, drive, params, final = ctx.saved_tensors
        target = final - 0.5 * seed.double()
        _, _, gradients, _ = ctx.field.run(initial, drive, target, params, stride=256)
        return None, None, None, gradients.sum(0).float(), None


class WaveDigits(nn.Module):
    def __init__(self, field):
        super().__init__()
        self.field = field
        self.weights = nn.Parameter(torch.tensor((0.12, 0.11, 0.13, 0.09)))
        self.register_buffer(
            "rotation", field.params(np.zeros(field.m), torch.float64)[field.m :]
        )
        initial = torch.tensor(
            (
                (0.10, 0.22, 0.12, 0.05, -0.11, 0.06, 0.07),
                (0.03, -0.09, 0.17, 0.04, 0.09, -0.03, 0.18),
            ),
            dtype=torch.float64,
        )
        self.register_buffer("initial", initial)
        self.head = nn.Linear(2 * field.n, 10)

    def forward(self, wave):
        x = self.initial.expand(len(wave), -1, -1).contiguous()
        drive = (0.03 * wave).double().contiguous()
        if torch.is_grad_enabled():
            state = DrivenGradient.apply(
                self.field, x, drive, self.weights, self.rotation
            )
        else:
            state = self.field.emit(
                x, drive, torch.cat((self.weights.double(), self.rotation))
            ).float()
        return self.head(state.flatten(1))


class PixelGRU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.core = nn.GRU(channels, 4, batch_first=True)
        self.head = nn.Linear(4, 10)

    def forward(self, wave):
        with torch.backends.cudnn.flags(enabled=False):
            _, state = self.core(wave)
        return self.head(state[-1])


class PixelSSM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.convert = (
            nn.Linear(channels, 1, bias=False) if channels > 1 else nn.Identity()
        )
        self.core = DiagonalSSM(6)
        self.head = nn.Linear(12, 10)

    def forward(self, wave):
        state = self.core(self.convert(wave).squeeze(-1))
        return self.head(torch.view_as_real(state).flatten(1))


def mnist(path, test):
    prefix = "t10k" if test else "train"
    raw = (path / f"{prefix}-images-idx3-ubyte").read_bytes()
    magic, n, width, height = struct.unpack(">4I", raw[:16])
    if (magic, width, height) != (2051, 28, 28):
        raise ValueError("unexpected MNIST image header")
    pixels = np.frombuffer(raw, "u1", offset=16).reshape(n, 784, 1).copy()
    labels = np.frombuffer(
        (path / f"{prefix}-labels-idx1-ubyte").read_bytes(), "u1", offset=8
    ).copy()
    return torch.from_numpy(pixels), torch.from_numpy(labels).long()


CIFAR_HASHES = {
    "data_batch_1": "c99cafc152244af753f735de768cd75f",
    "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
    "data_batch_3": "54ebc095f3ab1f0389bbae665268c751",
    "data_batch_4": "634d18415352ddfa80567beed471001a",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb",
    "test_batch": "40351d587109b95175f43aff81a1287e",
}


def cifar(path, test):
    files = ("test_batch",) if test else tuple(f"data_batch_{j}" for j in range(1, 6))
    rows = []
    for name in files:
        source = (path / name).read_bytes()
        if md5(source, usedforsecurity=False).hexdigest() != CIFAR_HASHES[name]:
            raise ValueError(f"unexpected CIFAR-10 batch: {name}")
        row = pickle.loads(source, encoding="bytes")  # noqa: S301
        data = row[b"data"].reshape(-1, 3, 1024).transpose(0, 2, 1).copy()
        rows.append((torch.from_numpy(data), torch.tensor(row[b"labels"])))
    return tuple(torch.cat(x) for x in zip(*rows))


def run(args):
    torch.cuda.set_device(args.device)
    loader = mnist if args.dataset == "smnist" else cifar
    train = loader(args.data, False)
    test = loader(args.data, True)
    rng = torch.Generator().manual_seed(8006)
    order = torch.randperm(len(train[0]), generator=rng)[: args.train + args.valid]
    held = torch.randperm(len(test[0]), generator=rng)[: args.test]
    center, scale = (0.13, 0.27) if args.dataset == "smnist" else (0.47, 0.25)
    channels = train[0].shape[-1]

    def data(rows, ids):
        return (
            rows[0][ids].to(device=args.device, dtype=torch.float32) / 255 - center
        ) / scale, rows[1][ids].to(args.device)

    def evaluate(net, rows, ids):
        correct = []
        with torch.no_grad():
            for ix in ids.split(args.batch):
                x, y = data(rows, ix)
                correct.extend((net(x).argmax(1) == y).cpu().tolist())
        return float(np.mean(correct))

    engine = CudaEngine(".build", arch=args.arch)
    model = DrivenEcho(
        engine,
        np.array((0.45, 0.54, 0.62, 0.99, 1.16, 1.53, 1.70)),
        ((0, 1, 3), (1, 2, 4), (1, 3, 5), (1, 4, 6)),
        0.09,
        device=args.device,
    )
    rows = []
    try:
        for name, factory in (
            ("echo", lambda: WaveDigits(model)),
            ("gru", lambda: PixelGRU(channels)),
            ("diagonal_ssm", lambda: PixelSSM(channels)),
        ):
            torch.manual_seed(17)
            batches = torch.Generator().manual_seed(8019)
            net = factory().to(args.device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.008)
            best = None
            history = []
            for epoch in range(args.epochs):
                ids = order[: args.train][torch.randperm(args.train, generator=batches)]
                for ix in ids.split(args.batch):
                    x, y = data(train, ix)
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(net(x), y)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        net.parameters(), 2, error_if_nonfinite=True
                    )
                    optimizer.step()
                accuracy = evaluate(net, train, order[args.train :])
                history.append(accuracy)
                if best is None or accuracy > best[0]:
                    best = (
                        accuracy,
                        {k: v.detach().clone() for k, v in net.state_dict().items()},
                    )
                print(args.dataset, name, epoch + 1, accuracy, flush=True)
            net.load_state_dict(best[1])
            rows.append(
                dict(
                    model=name,
                    parameters=sum(p.numel() for p in net.parameters()),
                    validation=history,
                    accuracy=evaluate(net, test, held),
                )
            )
    finally:
        engine.close()
    return dict(
        device=torch.cuda.get_device_name(args.device),
        dataset=args.dataset,
        train=args.train,
        validation=args.valid,
        test=args.test,
        epochs=args.epochs,
        rows=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("smnist", "scifar"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results/sequential"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--arch", default="sm_61")
    p.add_argument("--train", type=int, default=1024)
    p.add_argument("--valid", type=int, default=256)
    p.add_argument("--test", type=int, default=512)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / (args.dataset + ".json")).write_text(
        json.dumps(run(args), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
