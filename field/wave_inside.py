"""Inside-the-field experiment: no external world, no side network.
Adds top-down modulation of the lower level by the newest (top) mode,
fixes the horizon, and tracks co-activation chunks. Imports the original loop."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import field.wave_internal as wi
from field.active_wave import save
from field.live_development import serve
from field.wave_cuda_general import CudaEngine
from field.wave_hierarchical import HierarchicalLoop
from field.wave_internal import DECAY, PUMP_ENERGY, account, initialise


class InsideLoop(HierarchicalLoop):
    def __init__(self, engine, progress, capacity):
        super().__init__(engine, progress, capacity)
        self.top = 0.0
        self.curriculum = 0

    def settle(self):
        live = np.stack((self.wave.real, self.wave.imag), axis=0)[None]
        real = self.model.emit(live, self.actual, DECAY)[0]
        model = self.model.emit(live, self.forecast, DECAY)[0]
        amplitude = real[0] + 1j * real[1]
        return_wave = (model[0] + 1j * model[1]) - self.wave
        delayed = self.delay[0] if self.delay else self.wave
        if len(delayed) < len(self.wave):
            delayed = np.r_[delayed, np.zeros(len(self.wave) - len(delayed), complex)]
        self.delay = (self.delay + [self.wave.copy()])[-4:]
        # top-down: the newest mode modulates the delay weight and the threshold
        mixed = amplitude + .16 * return_wave + .08 * delayed
        def pr(w):
            e = np.abs(w) ** 2
            return float(e.sum() ** 2 / (np.sum(e * e) + 1e-30))
        self.d_emit = pr(amplitude)
        power = np.abs(mixed) ** 2
        theta2 = max(float(np.median(power)), 1e-6)
        mixed = mixed + .2 * (power - theta2) * (1 - power) * mixed
        self.d_mix = pr(mixed)
        phases = np.angle(mixed)
        mixed *= np.exp(.021j * np.sin(2 * phases - np.roll(phases, 1)))
        self.wave = mixed
        self.d_end = pr(self.wave)

    def step(self):
        freeze = os.environ.get('FREEZE', '')
        keep_a, keep_f = self.actual.copy(), self.forecast.copy()
        if 'births' in freeze:
            self.capacity = len(self.wave)
        if len(self.wave) > 1:
            self.top = float(abs(self.wave[-1])) / (float(np.mean(np.abs(self.wave))) + 1e-9)
        r = self.p['round'] + 1
        self.horizon = 2 if r < 10 else (4 if r < 20 else 8)
        frame = super().step()
        if 'plastic' in freeze:
            self.actual = keep_a
        if 'learn' in freeze:
            self.forecast = keep_f
        frame['top'] = round(self.top, 3)
        return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=8828)
    ap.add_argument('--seed', type=int, default=90570)
    ap.add_argument('--capacity', type=int, default=56)
    ap.add_argument('--reserve', type=float, default=150.)
    ap.add_argument('--rounds', type=int, default=0)
    ap.add_argument('--output', type=Path, default=Path('results/wave_inside'))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'latest.json'
    p = json.loads(path.read_text()) if path.exists() else initialise(args.seed, args.reserve)
    engine = CudaEngine(args.output / 'build')
    loop = InsideLoop(engine, p, args.capacity)
    state = {'body': b'{}'}
    server = serve(('127.0.0.1', args.port), state)
    print(f'http://127.0.0.1:{server.server_port}/ | inside-field', flush=True)
    try:
        for _ in range(args.rounds) if args.rounds else iter(int, 1):
            frame = loop.step()
            save(path, p)
            state['body'] = json.dumps(frame).encode()
            print(f"round {frame['round']} | births {frame['step']} | MSE {frame['mse']:.3g} "
                  f"| tau {frame['horizon']} | chunks {frame['chunks']} | top {frame['top']} "
                  f"| pr {frame['complexity']['pr']:.1f} | emit {loop.d_emit:.1f} "
                  f"mix {loop.d_mix:.1f} end {loop.d_end:.1f} | reserve {p['reserve']:.1f}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        engine.close()


if __name__ == '__main__':
    main()
