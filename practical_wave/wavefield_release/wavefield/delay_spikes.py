"""Causal fractional waveguides with fixed energy sensors on spiking audio."""

import argparse
import gzip
from hashlib import md5
import json
from pathlib import Path
import shutil
from time import perf_counter

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = 28
STEPS = 128
BIN = 0.01
PATHS = 3
HASHES = {
    "shd_train": "d47c9825dee33347913e8ce0f2be08b0",
    "shd_test": "3062a80ec0c5719404d5b02e166543b1",
    "ssc_train": "cc61f72a5a5b6d564a3cfdbc75dadcc5",
    "ssc_valid": "555645b13e15fe270fbfe39cb763f805",
    "ssc_test": "e3cf5aa4524459b8e5141b9b34a9e759",
}


def delay_wave(wave, delays):
    """Fractional causal delay by interpolation. Before the first frame the guide is empty."""
    if wave.ndim != 3 or delays.ndim != 2 or wave.shape[-1] != delays.shape[0]:
        raise ValueError("expected (batch,time,channels) and per-channel delays")
    time = torch.arange(wave.shape[1], device=wave.device)[:, None, None]
    shifted = time - delays.clamp_min(0)
    lo = shifted.floor()
    frac = shifted - lo
    signal = wave.transpose(1, 2).unsqueeze(2).expand(-1, -1, delays.shape[1], -1)

    def sample(index):
        ix = index.permute(1, 2, 0)
        actual = signal.gather(
            -1,
            ix.long().clamp(0, wave.shape[1] - 1)[None].expand(len(wave), -1, -1, -1),
        )
        return actual.permute(0, 3, 1, 2) * (index >= 0)

    return (1 - frac) * sample(lo) + frac * sample(lo + 1)


class WaveguideClassifier(nn.Module):
    def __init__(self, classes, *, learn):
        super().__init__()
        start = torch.tensor((0.25, 2.5, 6.5)).expand(CHANNELS, -1).clone()
        self.delay = nn.Parameter(torch.logit(start / 12), requires_grad=learn)
        self.mixer = nn.Linear(CHANNELS * PATHS, classes * 4)
        self.classes = classes

    def forward(self, wave):
        guided = delay_wave(wave, 12 * self.delay.sigmoid()).flatten(2)
        # Two output modes per class. Adjacent quadratures represent coherent amplitudes.
        polar = self.mixer(guided).unflatten(-1, (self.classes, 2, 2))
        radius = polar.square().sum(-1).clamp_min(1e-8).sqrt()
        power = (radius - 0.08).clamp_min(0).tanh().square()
        return 18.0 * power.sum(-1).mean(dim=1)


def checksum(path):
    digest = md5(usedforsecurity=False)
    with path.open("rb") as source:
        while data := source.read(1 << 20):
            digest.update(data)
    return digest.hexdigest()


def records(root, name, select):
    folder = root / name.split("_")[0]
    archive = folder / (name + ".h5.gz")
    disk = folder / (name + ".h5")
    if not disk.exists():
        if checksum(archive) != HASHES[name]:
            raise ValueError(f"incorrect archive checksum: {archive}")
        pending = disk.with_suffix(".incomplete")
        with gzip.open(archive, "rb") as src, pending.open("wb") as target:
            shutil.copyfileobj(src, target, length=1 << 21)
        pending.replace(disk)
    with h5py.File(disk, "r") as h5:
        labels = h5["labels"][()]
        indices = np.arange(len(labels))
        if select and select < len(indices):
            indices = np.sort(
                np.random.default_rng(881).choice(indices, select, replace=False)
            )
        data = np.empty((len(indices), STEPS, CHANNELS), dtype=np.uint8)
        times = h5["spikes/times"]
        units = h5["spikes/units"]
        samples = (
            zip(times, units)
            if len(indices) == len(labels)
            else ((times[i], units[i]) for i in indices)
        )
        for pos, (t, u) in enumerate(samples):
            frame = np.minimum((np.asarray(t) / BIN).astype(int), STEPS - 1)
            channel = np.asarray(u, dtype=int) * CHANNELS // 700
            counts = np.bincount(frame * CHANNELS + channel, minlength=STEPS * CHANNELS)
            data[pos] = counts.reshape(STEPS, CHANNELS).clip(0, 255)
    return torch.from_numpy(data), torch.as_tensor(labels[indices], dtype=torch.long)


def prepared(root, name, select):
    split = records(root, name + "_train", select)
    if name == "ssc":
        return (
            split,
            records(root, name + "_valid", 2048 if select else 0),
            records(root, name + "_test", 0),
        )
    gen = torch.Generator().manual_seed(5231)
    index = torch.randperm(len(split[0]), generator=gen)
    cut = len(index) // 6
    a, b = index[cut:], index[:cut]
    return (
        tuple(x[a] for x in split),
        tuple(x[b] for x in split),
        records(root, name + "_test", 0),
    )


def score(net, split, device, batch):
    predictions = []
    with torch.no_grad():
        for x in split[0].split(batch):
            logits = net(torch.log1p(x.to(device=device, dtype=torch.float32)) * 0.4)
            predictions.append(logits.argmax(-1).cpu())
    return (torch.cat(predictions) == split[1]).tolist()


def paired_delay(rows):
    """Resample seeds and shared test recordings for the learned-delay contrast."""
    correct = {(row["seed"], row["learn"]): row["test_correct"] for row in rows}
    seeds = sorted({seed for seed, _ in correct})
    differences = np.asarray(
        [
            np.asarray(correct[seed, True], dtype=np.int8)
            - np.asarray(correct[seed, False], dtype=np.int8)
            for seed in seeds
        ]
    )
    rng = np.random.default_rng(9742)
    draws = []
    for _ in range(2500):
        runs = rng.integers(len(seeds), size=len(seeds))
        clips = rng.integers(differences.shape[1], size=differences.shape[1])
        draws.append(differences[np.ix_(runs, clips)].mean())
    return dict(
        delta=float(differences.mean()),
        interval_95=np.quantile(draws, (0.025, 0.975)).tolist(),
        seeds=len(seeds),
    )


def fit(model, train, valid, args, seed):
    adam = torch.optim.AdamW(model.parameters(), lr=0.006)
    gen = torch.Generator().manual_seed(seed + 63)
    best = None
    trace = []
    for _ in range(args.epochs):
        for ix in torch.randperm(len(train[0]), generator=gen).split(args.batch):
            adam.zero_grad(set_to_none=True)
            inputs = (
                torch.log1p(train[0][ix].to(device=args.device, dtype=torch.float32))
                * 0.4
            )
            loss = F.cross_entropy(model(inputs), train[1][ix].to(args.device))
            loss.backward()
            adam.step()
        observed = score(model, valid, args.device, args.batch)
        quality = float(np.mean(observed))
        trace.append(quality)
        if best is None or quality > best[0]:
            best = (
                quality,
                {k: v.detach().clone() for k, v in model.state_dict().items()},
            )
    model.load_state_dict(best[1])
    return trace


def run(args):
    torch.cuda.set_device(args.device)
    train, valid, test = prepared(args.archives, args.dataset, args.train_limit)
    classes = 20 if args.dataset == "shd" else 35
    rows = []
    for seed in args.seeds:
        for learn in (False, True):
            torch.manual_seed(seed)
            model = WaveguideClassifier(classes, learn=learn).to(args.device)
            initial = model.delay.detach().clone()
            start = perf_counter()
            trace = fit(model, train, valid, args, seed)
            correct = score(model, test, args.device, args.batch)
            rows.append(
                dict(
                    seed=seed,
                    learn=learn,
                    accuracy=float(np.mean(correct)),
                    test_correct=correct,
                    validation=trace,
                    delay_change_max_bins=float(
                        (12 * (model.delay.sigmoid() - initial.sigmoid()))
                        .abs()
                        .max()
                        .detach()
                    ),
                    allocated_parameters=sum(p.numel() for p in model.parameters()),
                    trainable_parameters=sum(
                        p.numel() for p in model.parameters() if p.requires_grad
                    ),
                    seconds=perf_counter() - start,
                )
            )
            print(args.dataset, seed, learn, rows[-1]["accuracy"], trace, flush=True)
    return dict(
        dataset=args.dataset,
        frames=STEPS,
        bin_seconds=BIN,
        channels=CHANNELS,
        data_sizes=dict(train=len(train[0]), valid=len(valid[0]), test=len(test[0])),
        epochs=args.epochs,
        batch=args.batch,
        rows=rows,
        paired=paired_delay(rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("shd", "ssc"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--archives", type=Path, default=Path(".data"))
    parser.add_argument("--output", type=Path, default=Path("results/delay"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17,))
    parser.add_argument("--train-limit", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    result = run(args)
    (args.output / (args.dataset + ".json")).write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
