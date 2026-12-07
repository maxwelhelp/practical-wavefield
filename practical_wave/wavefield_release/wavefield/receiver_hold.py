"""Optional bistable detector stack for a repeated phase receiver stream."""

import argparse
import json
from pathlib import Path

import torch

from .lattice import oscillator
from .phase_benchmark import DELAY_GRID, generator, trials
from .receiver import load_receiver


def detector_step(state, drive, mode, release_strength):
    if mode == "direct":
        return drive
    relaxed = 0.85 * state if mode.startswith("leaky") else oscillator(state)
    if mode.endswith("_release"):
        # Cross-inhibition comes from the other illuminated ports.
        other = drive.sum(dim=-1, keepdim=True) - drive
        relaxed = relaxed * (1.0 - release_strength * other.clamp(max=1.0))
    return (relaxed + drive * (1.0 - relaxed.square()).clamp_min(0.0)).clamp(max=1.0)


def trajectory(drive, mode, release_strength):
    state = torch.zeros_like(drive[:, 0])
    results = []
    for light in drive.unbind(dim=1):
        state = detector_step(state, light, mode, release_strength)
        results.append(state.argmax(1))
    return torch.stack(results, dim=1)


def scenario(net, device, *, seed, dropout, switches, noise, episodes=144):
    source = generator(device, seed)
    grid = torch.tensor(DELAY_GRID["two_sensors"], device=device)
    periods = 3
    period = 12
    length = periods * period
    drives, expected, missing, changes = [], [], [], []
    with torch.no_grad():
        for part in range(0, episodes, 16):
            size = min(16, episodes - part)
            init = torch.randint(len(grid), (size, 1), device=device, generator=source)
            shift = torch.randint(
                1, len(grid), (size, 2), device=device, generator=source
            )
            tokens = (
                torch.cat((init, shift), dim=1).cumsum(1) % len(grid)
                if switches
                else init.expand(-1, periods)
            )
            truth = tokens.repeat_interleave(period, dim=1)
            wave, _, _ = trials(
                source,
                device,
                grid,
                size * length,
                "two_sensors",
                noise,
                "ordinary",
                labels=truth.reshape(-1),
            )
            mark = torch.rand(size, length, device=device, generator=source) < dropout
            mark[:, :3] = False
            small = 0.10 * torch.randn(
                wave.shape, dtype=wave.dtype, device=device, generator=source
            )
            wave = torch.where(mark.reshape(-1, 1, 1), small, wave)
            scores = net(wave)
            # A shared peak and the runner-up implement instantaneous contrast.
            top = scores.topk(2, dim=-1)
            strongest = scores == top.values[:, :1]
            competitor = torch.where(strongest, top.values[:, 1:], top.values[:, :1])
            excitation = ((scores - competitor - 0.32) * 0.28).clamp(0, 0.7)
            excitation *= (wave.abs().square().mean(dim=(-1, -2)) > 0.03)[:, None]
            drives.append(excitation.reshape(size, length, -1))
            expected.append(truth)
            missing.append(mark)
            first = torch.zeros(size, length, dtype=torch.bool, device=device)
            if switches:
                for start in range(period, length, period):
                    first[:, start : start + 2] = ~mark[:, start : start + 2]
            changes.append(first)
    return tuple(torch.cat(x) for x in (drives, expected, missing, changes))


def score(data, mode, strength):
    drive, truth, dropout, changes = data
    correct = trajectory(drive, mode, strength) == truth
    return dict(
        accuracy=float(correct.float().mean()),
        dropout_accuracy=float(correct[dropout].float().mean())
        if dropout.any()
        else None,
        visible_switch_accuracy=float(correct[changes].float().mean())
        if changes.any()
        else None,
    )


def run(args):
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("select a CUDA device")
    torch.cuda.set_device(device)
    net = load_receiver(args.checkpoints / "two_sensors_17.pt", device)
    val = scenario(
        net, device, seed=38041, dropout=0.28, switches=True, noise=0, episodes=96
    )
    strengths = (0.2, 0.4, 0.6, 0.8, 1.0)
    selected = {
        mode: max(strengths, key=lambda value: score(val, mode, value)["accuracy"])
        for mode in ("leaky_release", "bistable_release")
    }
    cases = {}
    for name, dropout, switch, noise in (
        ("stationary_dropouts", 0.32, False, 0),
        ("abrupt_visible_switch", 0.0, True, 0),
        ("switch_and_dropouts", 0.32, True, 0),
        ("noisy_switch_and_dropouts", 0.32, True, -5),
    ):
        data = scenario(
            net, device, seed=81429, dropout=dropout, switches=switch, noise=noise
        )
        cases[name] = {
            mode: score(data, mode, selected.get(mode, 0.0))
            for mode in (
                "direct",
                "leaky",
                "leaky_release",
                "bistable",
                "bistable_release",
            )
        }
    return dict(
        device=torch.cuda.get_device_name(device), release=selected, cases=cases
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoints", type=Path, default=Path("results/receiver"))
    args = parser.parse_args()
    (args.checkpoints / "hold.json").write_text(json.dumps(run(args), indent=2) + "\n")


if __name__ == "__main__":
    main()
