"""Hierarchical override experiment. Imports the original wave_internal and
overrides only: target = all modes, growing horizon tau, co-activation chunk
dictionary, MDL bookkeeping. No new network, no side module."""
import argparse
import json
from pathlib import Path

import numpy as np

import field.wave_internal as wi
import field.wave_self_loop as ws
from field.active_wave import save
from field.live_development import serve
from field.wave_cuda_general import CudaEngine
from field.wave_internal import InternalLoop, initialise


def observations(model, weights, source, horizon=1):
    out = {}
    for p, x in source.items():
        y = x
        for _ in range(horizon):
            y = wi.predict(model, weights, y)
        out[p] = (x, y[:, :, :])
    return out


def score(model, weights, data, observed=None):
    out = {}
    for p, (x, y) in data.items():
        obs = tuple(range(y.shape[-1])) if observed is None else observed
        out[p] = float(np.mean((wi.predict(model, weights, x)[:, :, obs] - y[:, :, obs]) ** 2))
    return out


wi.observations = observations
wi.score = score
ws.observations = observations
ws.score = score


class HierarchicalLoop(InternalLoop):
    def __init__(self, engine, progress, capacity):
        super().__init__(engine, progress, capacity)
        self.observed = tuple(range(len(self.wave)))
        self.horizon = 1
        self.chunks = {}
        self.trivial = {}
        self.chunk_modes = set()

    def cscore(self, model, weights, data):
        out = {}
        for p, (x, y) in data.items():
            pred = wi.predict(model, weights, x)[:, :, self.observed] + self.delta_read(x)
            out[p] = float(np.mean((pred - y[:, :, self.observed]) ** 2))
            xp = np.pad(x, ((0, 0), (0, 0), (0, max(0, y.shape[-1] - x.shape[-1]))))
            self.trivial[p] = float(np.mean((y[:, :, self.observed] - xp[:, :, self.observed]) ** 2))
        return out

    def candidate(self, route, probe, train, blind, rng, horizon=1):
        if self.chunks:
            i, j = max(self.chunks, key=self.chunks.get)
            route = (int(i), int(j), 1)
        return super().candidate(route, probe, train, blind, rng, horizon)

    def step(self):
        self.observed = tuple(range(len(self.wave)))
        frame = super().step()
        if frame['mse'] < 1e-4 and self.horizon < 4:
            self.horizon += 1
        a = self.wave
        n = len(a)
        for i in range(n):
            for j in range(i + 1, n):
                c = float(abs(a[i] * a[j]))
                self.chunks[(i, j)] = 0.9 * self.chunks.get((i, j), 0.) + 0.1 * c
        frame['chunks'] = sum(1 for v in self.chunks.values() if v > 2e-3)
        mode_set = set()
        for (i, j) in self.chunks:
            mode_set.add(i); mode_set.add(j)
        frame['chunk_modes'] = len(mode_set)
        e = np.abs(a) ** 2
        frame['energy_top5'] = [round(float(v), 5) for v in sorted(e)[-5:][::-1]]
        frame['skill'] = 1.0 - frame['mse'] / max(self.trivial.get('combined', 1.0), 1e-12)
        frame['horizon'] = self.horizon
        return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=8824)
    ap.add_argument('--seed', type=int, default=90570)
    ap.add_argument('--capacity', type=int, default=56)
    ap.add_argument('--reserve', type=float, default=150.)
    ap.add_argument('--rounds', type=int, default=0)
    ap.add_argument('--output', type=Path, default=Path('results/wave_hierarchical'))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'latest.json'
    p = json.loads(path.read_text()) if path.exists() else initialise(args.seed, args.reserve)
    engine = CudaEngine(args.output / 'build')
    loop = HierarchicalLoop(engine, p, args.capacity)
    state = {'body': b'{}'}
    server = serve(('127.0.0.1', args.port), state)
    print(f'http://127.0.0.1:{server.server_port}/ | hierarchical override', flush=True)
    try:
        for _ in range(args.rounds) if args.rounds else iter(int, 1):
            frame = loop.step()
            save(path, p)
            state['body'] = json.dumps(frame).encode()
            print(f"round {frame['round']} | births {frame['step']} | MSE {frame['mse']:.3g} "
                  f"| tau {frame['horizon']} | chunks {frame['chunks']} | pr "
                  f"{frame['complexity']['pr']:.1f} | reserve {p['reserve']:.1f}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        engine.close()


if __name__ == '__main__':
    main()
