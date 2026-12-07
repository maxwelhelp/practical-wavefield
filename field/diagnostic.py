"""Pilot diagnostics on a recorded section of the actual trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np

from .dynamics import step
from .run import load


def inspect(folder):
    segment = sorted(folder.glob("segment-*"))[-1]
    trainer = load(segment / "state.pkl")
    with np.load(segment / "trace.npz") as trace:
        x = trace["x"][-256:].copy()
        actions = trace["action"][-256:]
    states = np.empty((len(x), 8, 64))
    for action in np.unique(actions):
        indices = np.flatnonzero(actions == action)
        states[indices, 0] = step(x[indices], int(action), trainer.weights, trainer.config)
    for index in range(1, 8):
        states[:, index] = step(states[:, index - 1], 0, trainer.weights, trainer.config)
    states = states.reshape(-1, 64)
    ranks = []
    for start in range(0, len(states) - 511, 256):
        window = states[start:start + 512]
        eigen = np.linalg.eigvalsh(np.cov(window, rowvar=False)).clip(0)
        ranks.append(float(eigen.sum()**2 / (eigen @ eigen)) if eigen @ eigen > 1e-30 else None)
    tapered = (states - states.mean(0)) * np.hanning(len(states))[:, None]
    spectrum = np.fft.rfft(tapered, axis=0)
    energy = np.sum(abs(spectrum)**2, axis=1)
    energy[0] = 0
    peak = int(energy.argmax())
    active = energy[peak] > 1e-20
    amplitude = abs(spectrum[peak])
    coherent = amplitude > 0.1 * amplitude.max()
    phases = np.angle(spectrum[peak, coherent])
    return dict(seed=trainer.config.seed, radius=trainer.config.radius,
                saturation=float(np.mean(abs(states) > 0.95)),
                x_rms=float(np.sqrt(np.mean(states**2))), sliding_rank=ranks,
                peak_cycles_per_tick=peak / len(states) if active else None,
                peak_power_fraction=float(energy[peak] / energy.sum()) if active else None,
                peak_phase_resultant=float(abs(np.exp(1j * phases).mean())) if active else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [inspect(folder) for folder in sorted(args.root.glob("r*-s*"))
            if len(list(folder.glob("segment-*"))) == 5]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
