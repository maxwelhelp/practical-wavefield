"""Finite-energy cancellation by the learned prediction wave, on frozen copies."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from . import wave_memory as memory
from . import wave_network as lattice
from .active_wave import save
from .wave_growth import Growth, harmonic


def coupler(signal, prediction):
    return (signal - prediction) / np.sqrt(2), (signal + prediction) / np.sqrt(2)


MODES = {
    "zero": (0, 0, 0, True),
    "aligned": (1, 0, 0, True),
    "half_amplitude": (0.5, 0, 0, True),
    "overdriven": (1.5, 0, 0, True),
    "quadrature": (1, np.pi / 2, 0, True),
    "opposite": (1, np.pi, 0, True),
    "late_13": (1, 0, 13, True),
    "sensor_only": (1, 0, 0, False),
}
TICKS = 2400
BURN = 300


def trial(job):
    checkpoint, mode = job
    scale, phase, delay, feedback = MODES[mode]
    branch = Growth(checkpoint)
    transport = deque([0j]*delay)
    source_energy = prediction_energy = residual_energy = companion_energy = fourth_band = error = 0.0
    for tick in range(TICKS):
        gain, rotation = branch.drive.advance()
        branch.state = memory.step(branch.state, source_gain=gain, rotate=rotation)
        branch.previous, _, product = memory.feature_sets(branch.state.body, branch.previous)
        wave = branch.state.body.wave[lattice.SITES[2], 2]
        branch.parent.emit(product)
        matured = branch.parent.compare(wave, adapt=False)
        if matured is None:
            matured = 0j
        transport.append(matured)
        shifted = transport.popleft() * scale * np.exp(1j * phase)
        residual, companion = coupler(wave, shifted)
        through, emitted = harmonic(residual if feedback else wave)
        branch.state.body.wave[lattice.SITES[2], 2] = through
        if tick >= BURN:
            source_energy += abs(wave)**2
            prediction_energy += abs(shifted)**2
            residual_energy += abs(residual)**2
            companion_energy += abs(companion)**2
            fourth_band += abs(emitted)**2
            error += abs(abs(residual)**2 + abs(companion)**2 - abs(wave)**2 - abs(shifted)**2)
    return dict(checkpoint=checkpoint.name, mode=mode, feedback=feedback, observed_ticks=TICKS-BURN,
                input_energy=float(source_energy), drive_energy=float(prediction_energy),
                residual_energy=float(residual_energy), companion_energy=float(companion_energy),
                harmonic_energy=float(fourth_band), energy_residual=float(error),
                residual_to_uncancelled=float(residual_energy / (source_energy / 2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/wave_growth/five_hours"))
    parser.add_argument("--output", type=Path, default=Path("results/field_campaign/interference"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    archived = sorted(args.source.glob("tick-*.npz"))
    checkpoints = [archived[0], archived[11], args.source / "last.npz"]
    protocol = dict(checkpoints=[p.name for p in checkpoints], modes=MODES, ticks=TICKS, burn=BURN,
                    parent_horizon=memory.HORIZON)
    protocol = json.loads(json.dumps(protocol))
    protocol_path = root / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Existing snapshots were produced with a different protocol")
    save(protocol_path, protocol)
    variants = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        for source in checkpoints:
            for mode in MODES:
                path = root / f"{source.stem}-{mode}.json"
                if not path.exists():
                    pending.append((path, pool.submit(trial, (source, mode))))
                variants.append(path)
        for path, future in pending:
            save(path, future.result())
    save(root / "metrics.json", {"runs": [json.loads(p.read_text()) for p in variants]})


if __name__ == "__main__":
    main()
