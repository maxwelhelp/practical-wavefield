"""Parameter-matched coherent-network ladder on shared spoken-digit inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .coherent import CoherentField, LAYOUTS, saturate
from .recordings import log_filterbank, recordings
from .spatial import receive
from .spoken import evaluate, fit


class RealMLP(nn.Module):
    def __init__(self, inputs, ticks, budget):
        super().__init__()
        width = max(1, round((budget - 10) / (inputs * ticks + 11)))
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(inputs * ticks, width),
            nn.GELU(),
            nn.Linear(width, 10),
        )

    def forward(self, x):
        return self.model(x)


class ComplexMLP(nn.Module):
    def __init__(self, inputs, budget):
        super().__init__()
        width = max(1, (budget - 20) // (2 * inputs + 23))
        self.first = nn.Linear(inputs, width, dtype=torch.complex64)
        self.final = nn.Linear(width, 10, dtype=torch.complex64)
        self.threshold = nn.Parameter(torch.full((width,), -4.7))

    def forward(self, x):
        values = saturate(self.first(x.to(torch.complex64)), self.threshold)
        return 12.0 * self.final(values).abs().square().mean(dim=1)


class GRU(nn.Module):
    def __init__(self, inputs, budget):
        super().__init__()
        width = max(
            w
            for w in range(1, budget)
            if 3 * w * (w + inputs + 2) + 10 * (w + 1) <= budget
        )
        self.core = nn.GRU(inputs, width, batch_first=True)
        self.final = nn.Linear(width, 10)

    def forward(self, x):
        wave, _ = self.core(x)
        return self.final(wave.mean(dim=1))


class Transformer(nn.Module):
    def __init__(self, inputs, ticks, budget):
        super().__init__()
        # Choose the nearest even width for two attention heads.
        width = min(
            range(2, 100, 2),
            key=lambda size: abs(
                8 * size**2 + (inputs + ticks + 22) * size + 10 - budget
            ),
        )
        self.input = nn.Linear(inputs, width)
        self.position = nn.Parameter(torch.randn(ticks, width) * 0.05)
        self.encoder = nn.TransformerEncoderLayer(
            width, 2, 2 * width, dropout=0, batch_first=True
        )
        self.output = nn.Linear(width, 10)

    def forward(self, x):
        x = self.encoder(self.input(x) + self.position)
        return self.output(x.mean(dim=1))


def transduce(wave, source):
    if source == "resonator":
        windows = receive(wave)
        # Uniform causal integration, including the zero-input tail.
        return np.stack([piece.mean(axis=0) for piece in np.array_split(windows, 12)])
    return log_filterbank(wave[:6080]).reshape(20, 12).T


def load_coherent(path, *, fused=False):
    """Restore a wave classifier and its calibrated frontend from a saved run."""
    packet = torch.load(path, map_location="cpu", weights_only=True)
    field = CoherentField(packet["inputs"], packet["budget"], delay=packet["delay"])
    field.load_state_dict(packet["model"])
    field.eval()
    if fused:
        field = field.freeze_blocks()

    def classify(clip):
        signal = torch.from_numpy(transduce(clip, packet["source"])).float()
        features = ((signal - packet["center"]) / packet["scale"]).clamp(-3, 3)
        with torch.no_grad():
            energies = field(features[None])[0].numpy()
        return int(energies.argmax()), energies

    return classify


def experiment(args):
    data = recordings(args.archive)
    keys = sorted(data)
    labels = torch.tensor([key[1] for key in keys])
    matrix = torch.tensor(
        np.stack([transduce(data[key], args.source) for key in keys]),
        dtype=torch.float32,
    )
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for speaker in args.speakers or sorted({key[0] for key in keys}):
        train = [
            i
            for i, (person, _, clip) in enumerate(keys)
            if person != speaker and clip >= 5
        ]
        valid = [
            i
            for i, (person, _, clip) in enumerate(keys)
            if person != speaker and clip < 5
        ]
        test = [i for i, key in enumerate(keys) if key[0] == speaker]
        if not test:
            raise ValueError(f"unknown speaker {speaker}")
        center = matrix[train].mean((0, 1))
        scale = matrix[train].std((0, 1)).clamp(min=0.02)
        x = ((matrix - center) / scale).clamp(-3, 3)
        noise = np.random.default_rng(28499)
        cases = []
        for i in test:
            signal = data[keys[i]]
            perturbation = noise.normal(
                0, np.sqrt(np.mean(signal**2) * 0.1), len(signal)
            )
            cases.append(transduce(signal + perturbation, args.source))
        y = ((torch.from_numpy(np.stack(cases)).float() - center) / scale).clamp(-3, 3)
        ticks, inputs = x.shape[1:]
        for budget in args.budgets:
            for seed in args.seeds:
                factories = {
                    "mlp": lambda: RealMLP(inputs, ticks, budget),
                    "complex": lambda: ComplexMLP(inputs, budget),
                    "gru": lambda: GRU(inputs, budget),
                    "transformer": lambda: Transformer(inputs, ticks, budget),
                    "coherent": lambda: CoherentField(inputs, budget),
                    "coherent_delay": lambda: CoherentField(inputs, budget, delay=True),
                }
                for name in args.models:
                    torch.manual_seed(seed)
                    net = factories[name]()
                    info = fit(
                        net,
                        (x[train], labels[train]),
                        (x[valid], labels[valid]),
                        epochs=args.epochs,
                        size=args.batch,
                        rate=0.008,
                        seed=seed,
                        options={},
                    )
                    info["params"] = sum(
                        p.numel() * (2 if p.is_complex() else 1)
                        for p in net.parameters()
                    )
                    net.eval()
                    for variant, values in (("clean", x[test]), ("noise10", y)):
                        _, correct = evaluate(net, values, labels[test])
                        info[variant] = dict(
                            accuracy=float(correct.mean()),
                            correct=correct.astype(int).tolist(),
                        )
                    if isinstance(net, CoherentField):
                        with torch.no_grad():
                            clip = x[test[:16]]
                            info["global_phase_error"] = float(
                                (net(clip) - net(clip, reference_phase=1.7)).abs().max()
                            )
                        if args.checkpoints:
                            torch.save(
                                dict(
                                    model=net.state_dict(),
                                    inputs=inputs,
                                    budget=budget,
                                    delay=net.delay,
                                    center=center,
                                    scale=scale,
                                    source=args.source,
                                ),
                                output_dir
                                / f"{name}_{args.source}_{speaker}_{budget}_{seed}.pt",
                            )
                    rows.append(
                        dict(
                            speaker=speaker,
                            model=name,
                            budget=budget,
                            seed=seed,
                            **info,
                        )
                    )
                    print(
                        speaker,
                        budget,
                        name,
                        info["params"],
                        info["clean"]["accuracy"],
                        info["noise10"]["accuracy"],
                        flush=True,
                    )
    path = output_dir / (args.source + ".json")
    path.write_text(
        json.dumps(
            dict(
                source=args.source, epochs=args.epochs, batch=args.batch, results=rows
            ),
            indent=2,
        )
        + "\n"
    )


def time_inference(checkpoint, archive, speaker):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = CoherentField(state["inputs"], state["budget"], delay=state["delay"]).eval()
    model.load_state_dict(state["model"])
    fused = model.freeze_blocks()
    dataset = recordings(archive)
    keys = sorted(key for key in dataset if key[0] == speaker)[:64]
    inputs = torch.from_numpy(
        np.stack([transduce(dataset[k], state["source"]) for k in keys])
    ).float()
    inputs = ((inputs - state["center"]) / state["scale"]).clamp(-3, 3)
    timings = {}
    with torch.no_grad():
        a, b = model(inputs), fused(inputs)
        torch.testing.assert_close(a, b, rtol=4e-6, atol=2e-6)
        for batch in (1, 32):
            subset = inputs[:batch]
            durations = {"couplers": [], "fused": []}
            for _ in range(32):
                for name, variant in (("couplers", model), ("fused", fused)):
                    start = perf_counter()
                    variant(subset)
                    durations[name].append((perf_counter() - start) * 1e3 / batch)
            timings[batch] = {
                key: float(np.median(values)) for key, values in durations.items()
            }
        error = float((a - b).abs().max())
    bytes_added = sum(
        t.numel() * t.element_size()
        for name, t in fused.named_buffers()
        if name.startswith("transfer_")
    )
    return dict(
        speaker=speaker,
        checkpoint=checkpoint.name,
        clips=len(inputs),
        max_energy_error=error,
        additional_bytes=bytes_added,
        ms_per_clip=timings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".data/fsdd.tar.gz"))
    parser.add_argument("--source", choices=("resonator", "logbank"), required=True)
    parser.add_argument("--output", type=Path, default=Path("results/ladder"))
    parser.add_argument("--speakers", nargs="+")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("mlp", "complex", "gru", "transformer", "coherent", "coherent_delay"),
        default=("mlp", "complex", "gru", "transformer", "coherent", "coherent_delay"),
    )
    parser.add_argument(
        "--budgets", type=int, nargs="+", choices=LAYOUTS, default=(500, 2000, 16000)
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 61))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--checkpoints", action="store_true")
    parser.add_argument("--timing", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("epochs and batch must be positive")
    torch.set_num_threads(1)
    if args.timing:
        if args.speakers is None or len(args.speakers) != 1:
            parser.error("--timing requires exactly one --speakers entry")
        args.output.mkdir(exist_ok=True, parents=True)
        result = time_inference(args.timing, args.archive, args.speakers[0])
        (args.output / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    experiment(args)


if __name__ == "__main__":
    main()
