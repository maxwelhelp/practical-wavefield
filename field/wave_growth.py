"""Add a prediction-dependent second channel and run with resumable wall-clock checkpoints."""
import argparse
from datetime import datetime, timedelta
from collections import deque
from dataclasses import dataclass, fields
import json
import os
from pathlib import Path
import signal
from time import monotonic, time

import numpy as np

from . import wave_memory as memory
from . import wave_network as lattice
from .wave_memory_experiment import InternalDrive, read_checkpoint, save


SECOND_TRAVEL = 4
SECOND_HORIZON = memory.HORIZON + SECOND_TRAVEL
WINDOW = 1000
HOLDOUT = 250
NAMES = ("first", "first_persistence", "second", "second_raw", "second_without_parent")


@dataclass
class Head:
    weights: np.ndarray
    pending: deque

    @classmethod
    def create(cls, width):
        return cls(np.zeros(width, dtype=complex), deque())

    def advance(self, features, target, adapt):
        prediction = self.weights @ features
        self.pending.append((features, prediction))
        if len(self.pending) <= SECOND_HORIZON:
            return None
        old, stored = self.pending.popleft()
        if adapt:
            self.weights += 0.018 * (target - stored) * old.conj() / (0.08 + np.vdot(old, old).real)
        return stored


def harmonic(a):
    """Generate a travelling higher band by local reciprocal second-harmonic conversion."""
    def derivative(x):
        parent, child = x
        g = 0.42
        return -1j * g * np.array([2 * parent.conjugate() * child, parent**2])

    values = np.array([a, 0j])
    dt = 0.25
    for _ in range(4):
        first = derivative(values)
        second = derivative(values + dt * first / 2)
        third = derivative(values + dt * second / 2)
        fourth = derivative(values + dt * third)
        values += dt * (first + 2 * second + 2 * third + fourth) / 6
    return values


class Growth:
    def __init__(self, checkpoint):
        with np.load(checkpoint) as data:
            if "cycle" in data.files:
                self.restore(data)
                return
        state, drive, previous, models, persistence, _, elapsed = read_checkpoint(checkpoint)
        self.state, self.drive, self.previous = state, drive, previous
        self.parent = models[0]
        self.persistence = persistence
        self.second = Head.create(17)
        self.raw = Head.create(17)
        self.without_parent = deque()
        self.wave = deque([0j] * SECOND_TRAVEL)
        self.cycle = 0
        self.elapsed = elapsed
        self.active = False
        self.enabled_at = None
        self.window = []
        self.history = []
        self.harmonic_residual = 0.0

    def restore(self, data):
        values = {
            item.name: (data[f"body_{item.name}"].item() if data[f"body_{item.name}"].ndim == 0
                        else data[f"body_{item.name}"])
            for item in fields(lattice.WaveState)
        }
        self.state = memory.Medium(lattice.WaveState(**values), *(data[key].item() for key in
                                   ("auxiliary", "context", "memory", "auxiliary_work")))
        self.drive = InternalDrive(data["rotors"])
        self.previous = data["previous"]
        self.persistence = deque(data["persistence"])
        self.wave = deque(data["higher_wave"])
        self.without_parent = deque(data["without_parent"])
        self.elapsed = int(data["elapsed"])
        self.cycle = int(data["cycle"])
        self.active = bool(data["active"])
        enabled = int(data["enabled_at"])
        self.enabled_at = enabled if enabled >= 0 else None
        self.window = data["partial_window"].tolist()
        self.history = json.loads(data["recent_windows"].item())
        self.harmonic_residual = float(data["harmonic_residual"])
        self.parent, self.second, self.raw = (
            kind(data[f"{name}_weights"], deque(zip(data[f"{name}_features"], data[f"{name}_emissions"])))
            for name, kind in (("parent", memory.Forecast), ("second", Head), ("raw", Head))
        )

    def advance(self):
        self.cycle += 1
        self.elapsed += 1
        gain, rotation = self.drive.advance()
        self.state = memory.step(self.state, source_gain=gain, rotate=rotation)
        self.previous, _, products = memory.feature_sets(self.state.body, self.previous)
        aperture = self.state.body.wave[lattice.SITES[2], 2]
        remaining, emitted = harmonic(aperture)
        self.harmonic_residual += float(abs(remaining)**2 + 2 * abs(emitted)**2 - abs(aperture)**2)
        self.state.body.wave[lattice.SITES[2], 2] = remaining
        target_two = self.wave.popleft()
        self.wave.append(emitted)
        self.parent.emit(products)
        prospective = self.parent.delay[-1][1]
        testing = (self.cycle - 1) % WINDOW >= WINDOW - HOLDOUT
        target_one = aperture
        first = self.parent.compare(target_one, adapt=not testing)
        self.persistence.append(target_one)
        prediction_persistence = self.persistence.popleft()
        physical_features = products.copy()
        raw_derived = 8 * products[2]
        scaled_parent = 8 * prospective
        second_features = np.r_[physical_features, scaled_parent, scaled_parent**2]
        control_features = np.r_[physical_features, raw_derived, raw_derived**2]
        second = self.second.advance(second_features, target_two, self.active and not testing)
        raw = self.raw.advance(control_features, target_two, self.active and not testing)
        self.without_parent.append(self.second.weights[:15] @ physical_features)
        blank = self.without_parent.popleft() if len(self.without_parent) > SECOND_HORIZON else None
        if testing and second is not None and first is not None:
            self.window.append([target_one, target_two, first, prediction_persistence, second, raw, blank])
        if self.cycle % WINDOW:
            return None
        values = np.array(self.window)
        variance = np.mean(abs(values[:, :2] - values[:, :2].mean(axis=0))**2, axis=0)
        baseline = values[:, [0, 0, 1, 1, 1]]
        mse = np.mean(abs(values[:, 2:] - baseline)**2, axis=0)
        nmse = mse / np.maximum(variance[[0, 0, 1, 1, 1]], 1e-20)
        if (not self.active and variance[0] > 1e-6 and nmse[0] < 0.12
                and mse[0] < 0.75 * mse[1]):
            self.active = True
            self.enabled_at = self.elapsed
        result = dict(tick=self.elapsed, cycle=self.cycle, level_two_admitted=self.active,
                      enabled_at=self.enabled_at, nmse=dict(zip(NAMES, nmse.tolist())),
                      variance=variance.tolist(), weights=self.state.body.weights.tolist())
        self.history.append(result)
        self.window.clear()
        return result

    def snapshot(self, path):
        arrays = {f"body_{field.name}": getattr(self.state.body, field.name)
                  for field in fields(lattice.WaveState)}
        arrays.update({key: getattr(self.state, key) for key in
                       ("auxiliary", "context", "memory", "auxiliary_work")})
        arrays.update(rotors=self.drive.phase, previous=self.previous, persistence=np.array(self.persistence),
                      higher_wave=np.array(self.wave), without_parent=np.array(self.without_parent),
                      elapsed=self.elapsed, cycle=self.cycle, active=self.active,
                      enabled_at=self.enabled_at if self.enabled_at is not None else -1,
                      partial_window=np.asarray(self.window), harmonic_residual=self.harmonic_residual,
                      recent_windows=json.dumps(self.history[-3:], allow_nan=False))
        for name, head, queue in (("parent", self.parent, self.parent.delay),
                                  ("second", self.second, self.second.pending),
                                  ("raw", self.raw, self.raw.pending)):
            arrays[f"{name}_weights"] = head.weights
            arrays[f"{name}_features"] = np.array([item[0] for item in queue])
            arrays[f"{name}_emissions"] = np.array([item[1] for item in queue])
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)


def criterion(windows):
    if len(windows) < 3:
        return False
    tail = windows[-3:]
    return all(w["level_two_admitted"] and w["variance"][1] > 1e-8
               and w["nmse"]["first"] < 0.12
               and w["nmse"]["second"] < 0.5
               and w["nmse"]["second"] < 0.85 * w["nmse"]["second_raw"]
               and w["nmse"]["second"] < 0.85 * w["nmse"]["second_without_parent"]
               for w in tail)


def run(checkpoint, root, seconds=None, ticks=None, interval=10):
    root.mkdir(parents=True, exist_ok=True)
    system = Growth(checkpoint)
    start_cycle = system.cycle
    start_tick = system.elapsed
    launch = monotonic()
    started_at = time()
    next_save = launch
    next_archive = launch + 300
    stopped = False

    def stop(_signal, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def persist(status):
        file = root / "last.npz"
        system.snapshot(file)
        duration = monotonic() - launch
        latest = system.history[-1] if system.history else None
        passed = criterion(system.history)
        finish = started_at + seconds if seconds is not None else None
        save(root / "status.json", dict(status=status, pid=os.getpid(),
             started_unix=started_at, updated_unix=time(), requested_seconds=seconds,
             forecast_finish_unix=finish, elapsed_seconds=duration, start_tick=start_tick,
             tick=system.elapsed, session_ticks=system.cycle - start_cycle, enabled_at=system.enabled_at,
             latest_window=latest, recent_cumulative_criterion=passed, checkpoint=file.name))
        label = {"running": "Идёт", "completed": "Завершён", "interrupted": "Прерван"}[status]
        elapsed_text = str(timedelta(seconds=int(duration)))
        lines = ["# Пятичасовой прогон полевой сети" if seconds == 18000 else "# Прогон полевой сети",
                 "", f"**{label}** · прошло {elapsed_text} · такт {system.elapsed:,}",
                 f"Обновлено {datetime.now().astimezone().isoformat(timespec='seconds')}.",
                 "Последний полный снимок находится в [last.npz](last.npz)."]
        if finish is not None:
            lines.append(f"Плановое завершение {datetime.fromtimestamp(finish).astimezone().isoformat(timespec='seconds')}.")
        if latest is not None:
            errors = latest["nmse"]
            lines.extend(["", "| Последнее контрольное окно | NMSE |", "|---|---:|",
                          f"| Первый навык | {errors['first']:.5g} |",
                          f"| Второй навык с сигналом первого | {errors['second']:.5g} |",
                          f"| Второй навык по сырым признакам | {errors['second_raw']:.5g} |",
                          f"| Второй навык после удаления первого сигнала | {errors['second_without_parent']:.5g} |",
                          "", f"Критерий накопления в последних трёх окнах {'достигнут' if passed else 'пока не достигнут'}."])
        temporary = root / "STATUS.tmp"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(root / "STATUS.md")

    while not stopped:
        now = monotonic()
        if ((seconds is not None and now - launch >= seconds)
                or (ticks is not None and system.cycle - start_cycle >= ticks)):
            break
        if now >= next_save:
            persist("running")
            next_save = now + interval
        if now >= next_archive:
            system.snapshot(root / f"tick-{system.elapsed:010d}.npz")
            next_archive = now + 300
        row = system.advance()
        if row is not None:
            with (root / "windows.jsonl").open("a") as journal:
                journal.write(json.dumps(row, allow_nan=False) + "\n")
    persist("interrupted" if stopped else "completed")
    save(root / "summary.json", dict(ticks=system.cycle - start_cycle, final_tick=system.elapsed, criterion_passed=criterion(system.history),
                                    harmonic_integration_residual=system.harmonic_residual,
                                    windows=len(system.history)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--seconds", type=float)
    budget.add_argument("--ticks", type=int)
    parser.add_argument("--save-interval", type=float, default=10)
    args = parser.parse_args()
    if args.output.exists() and (args.output / "status.json").exists():
        parser.error("Output already contains a run")
    if (args.seconds is not None and args.seconds <= 0 or args.ticks is not None and args.ticks <= 0
            or args.save_interval <= 0):
        parser.error("The run budget and save interval must be positive")
    run(args.checkpoint, args.output, args.seconds, args.ticks, args.save_interval)


if __name__ == "__main__":
    main()
