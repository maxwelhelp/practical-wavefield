"""Continuous generalization-gated wave field and local live viewer."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

import numpy as np

from . import wave_endogenous_growth as wave
from .active_wave import save
from .live_causal import advance, effects, power_plan

WIDTH = 96
CHECKPOINT = 20
TRAIN = slice(0, 56)
OLD = slice(56, 88)
SHIFT_A = slice(88, 124)
SHIFT_B = slice(124, 160)
MIN_GAIN = .0018
OLD_MARGIN = .001
MIN_GAP = .0004
HISTORY_LIMIT = 240
VERSION = 1


def numbers(values):
    return np.asarray(values).tolist()


def complex_pairs(values):
    return np.column_stack((values.real, values.imag)).tolist()


def from_pairs(data):
    values = np.asarray(data, dtype=float).reshape(-1, 2)
    return values[:, 0] + 1j * values[:, 1]


def snapshot(field, metrics):
    return dict(waves=complex_pairs(field.z), frequency=numbers(field.freq),
                depth=numbers(field.depth), edges=[asdict(e) for e in field.edges],
                births=field.created, metrics=metrics)


class Run:
    def __init__(self, seed, feedback, stored=None):
        self.rng = np.random.default_rng(seed)
        self.feedback = feedback
        self.field = wave.initialize(self.rng)
        self.field.remaining = 1.  # Finite stock covers seeding only. The pump is measured separately.
        self.field.aged = np.zeros(WIDTH, dtype=int)
        self.field.utility = np.ones(WIDTH)
        self.history = []
        self.tick = 0
        self.verified = set()
        if stored is not None:
            self.restore(stored)

    def restore(self, stored):
        self.tick = stored['tick']
        self.history = stored['history']
        self.verified = set(stored['verified'])
        self.rng.bit_generator.state = stored['random']
        f = self.field
        data = stored['field']
        f.z = from_pairs(data['waves'])
        f.freq = np.asarray(data['frequency'])
        f.depth = np.asarray(data['depth'])
        f.damping = np.asarray(data['damping'])
        f.active = np.ones(len(f.z), bool)
        f.edges = [wave.Edge(**edge) for edge in data['edges']]
        f.plastic = from_pairs(data['plastic'])
        f.created = data['births']
        f.utility = np.asarray(data['utility'])
        for name in ('initial', 'remaining', 'external', 'heat', 'numeric', 'kappa', 'credit'):
            setattr(f, name, data[name])

    def checkpoint(self):
        f = self.field
        data = snapshot(f, {})
        data.update(damping=numbers(f.damping), plastic=complex_pairs(f.plastic),
                    utility=numbers(f.utility), **{k: getattr(f, k) for k in
                    ('initial', 'remaining', 'external', 'heat', 'numeric', 'kappa', 'credit')})
        return dict(tick=self.tick, random=self.rng.bit_generator.state,
                    history=self.history, verified=sorted(self.verified), field=data)

    def observe(self):
        f = self.field
        plan = power_plan(f)
        indices = np.asarray([[e.i, e.j, e.k] for e in f.edges]).T
        left, right, receiver = indices
        carried = np.exp(1j * f.freq - f.damping)
        previous = np.empty((wave.WINDOW, len(f.z)), complex)
        actual = np.empty_like(previous)
        error = np.empty_like(previous)
        a, b = self.rng.choice(len(f.z), 2, replace=False)
        phase_shift = np.zeros((2, len(f.z)))
        phase_shift[0, a] = self.rng.uniform(.06, .11)
        phase_shift[1, b] = -self.rng.uniform(.11, .16)
        for i in range(wave.WINDOW):
            z = f.z
            forecast = z * carried
            np.add.at(forecast, receiver, f.plastic * z[left] * z[right])
            perturbation = (0. if i < SHIFT_A.start else
                            phase_shift[0] if i < SHIFT_B.start else phase_shift[1])
            f.z = advance(f, plan, self.rng, perturbation)
            previous[i], actual[i], error[i] = z, f.z, f.z - forecast
        return previous, actual, error, indices

    def propose(self, previous, actual, error, gap):
        f = self.field
        if gap < MIN_GAP or len(f.z) >= WIDTH:
            return
        triples = wave.local_pairs(f)
        if not triples:
            return
        tried = {(row['parents'][0], row['parents'][1], row['target']) for row in f.created}
        triples = [triple for triple in triples if triple not in tried]
        if not triples:
            return
        left, right, target = np.asarray(triples).T
        signal = previous[:, left] * previous[:, right]
        residual = error[:, target]
        denom = np.maximum(1e-8, (abs(actual[TRAIN, target]) ** 2).mean(axis=0))
        weight = np.sum(signal[TRAIN].conj() * residual[TRAIN], axis=0)
        weight /= np.sum(abs(signal[TRAIN]) ** 2, axis=0) + .05
        correction = signal * weight
        advance = (abs(residual) ** 2 - abs(residual - correction) ** 2) / denom
        old = advance[OLD].mean(axis=0)
        first = advance[SHIFT_A].mean(axis=0)
        second = advance[SHIFT_B].mean(axis=0)
        score = np.where(old >= -OLD_MARGIN, np.minimum(first, second), -np.inf)
        best = np.argmax(score)
        if score[best] <= MIN_GAIN:
            return
        i, j, k = triples[best]
        event = (i, j, k, float(first[best]), float(old[best]), float(second[best]))
        if wave.add(f, event, self.tick // wave.WINDOW, self.rng):
            f.created[-1]['actual_frequency'] = float(f.freq[-1])
            # Plant the compressed correction as part of the reciprocal loop's
            # feedback port. Future cycles train and test it like every other edge.
            if k not in (i, j):
                # The new mode lives at the pair's frequency. Fit its return
                # coupling on subsequent observed transitions.
                f.edges[-1].gain = min(.24, .10 + 5 * float(score[best]))

    def step(self):
        f = self.field
        previous, actual, error, indices = self.observe()
        self.tick += wave.WINDOW
        level = max(1e-8, float(np.mean(abs(actual) ** 2)))
        old = float(np.mean(abs(error[OLD]) ** 2) / level)
        shifted = [float(np.mean(abs(error[s]) ** 2) / level) for s in (SHIFT_A, SHIFT_B)]
        gap = min(shifted) - old
        if self.feedback:
            # More reproducible transfer error gives more opportunity to test a
            # new local interaction. A single noisy block supplies no credit.
            f.kappa = float(np.clip(f.kappa + wave.THROTTLE * (.10 - max(shifted)), .06, 1.35))
            f.credit = float(np.clip(.96 * f.credit + 38. * max(0., gap - MIN_GAP), 0., 1.5))
        left, right, receiver = indices
        products = previous[TRAIN, left] * previous[TRAIN, right]
        update = np.sum(products.conj() * error[TRAIN, receiver], axis=0)
        update /= np.sum(abs(products) ** 2, axis=0) + .05
        f.plastic = .965 * f.plastic + .12 * update
        for edge, delta in zip(f.edges, update):
            edge.gain = float(np.clip(edge.gain + .019 * delta.real - .008 * (edge.gain - edge.seed_gain), .03, .67))
        if self.feedback and f.credit >= .35:
            size = len(f.z)
            self.propose(previous, actual, error, gap)
            if size != len(f.z):
                f.credit -= .35
        if self.tick % (3 * wave.WINDOW) == 0:
            ports = [p['port'] for p in f.created]
            self.verified = {port for port, impact in zip(ports, effects(f, ports)) if impact > .008}
        depth = max((int(f.depth[i]) for i in self.verified), default=0)
        energy = float(np.sum(abs(f.z) ** 2))
        conservation = abs(f.initial + 1. + f.external - (energy + f.remaining + f.heat))
        metrics = dict(tick=self.tick, verified=sorted(self.verified), functions=len(self.verified),
                       depth=depth, forecast=wave.information(actual), gap=gap, readiness=f.credit,
                       remaining=f.remaining, energy=energy, input=f.external, heat=f.heat,
                       energy_error=conservation, kappa=f.kappa)
        self.history.append(metrics)
        if len(self.history) > HISTORY_LIMIT:
            self.history.pop(0)
        return snapshot(f, metrics)


def atomic_state(output, seed, main, control):
    save(output, dict(version=VERSION, seed=seed, field=main.checkpoint(),
                      control=control.checkpoint()))


def serve(address, state):
    page = Path(__file__).with_name('live_development.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/':
                body, kind = page, 'text/html; charset=utf-8'
            elif path == '/state.json':
                body = state['body']
                kind = 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(address, Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=49500)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--output', type=Path, default=Path('results/wave_live'))
    parser.add_argument('--blocks', type=int, default=0, help='0 runs until Ctrl+C')
    parser.add_argument('--interval', type=float, default=.10, help='seconds between published frames')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / 'latest.json'
    prior = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    if prior and (prior['version'], prior['seed']) != (VERSION, args.seed):
        parser.error('Checkpoint belongs to a different seed or version. Set a new --output.')
    live = Run(args.seed, True, prior.get('field'))
    reference = Run(args.seed, False, prior.get('control'))
    state = {'body': b'{}'}
    server = serve(('127.0.0.1', args.port), state)
    print(f'http://127.0.0.1:{server.server_port}/  |  Ctrl+C = save and stop', flush=True)
    print(f'{checkpoint}  |  first tick {live.tick}  |  capacity {WIDTH}', flush=True)
    complete = deepcopy((live.checkpoint(), reference.checkpoint()))
    blocks = 0
    try:
        while not args.blocks or blocks < args.blocks:
            run, fixed = live.step(), reference.step()
            complete = deepcopy((live.checkpoint(), reference.checkpoint()))
            state['body'] = json.dumps(dict(field=run, control=fixed,
                                            history=live.history, control_history=reference.history,
                                            width=WIDTH)).encode()
            blocks += 1
            if blocks % CHECKPOINT == 0:
                atomic_state(checkpoint, args.seed, live, reference)
                m = run['metrics']
                print(f"{m['tick']:>9}  modes {len(run['waves']):>2}  confirmed {m['functions']:>2}  "
                      f"depth {m['depth']:>2}  forecast {m['forecast']:.3f}", flush=True)
            time.sleep(max(0., args.interval))
    except KeyboardInterrupt:
        pass
    finally:
        save(checkpoint, dict(version=VERSION, seed=args.seed,
                              field=complete[0], control=complete[1]))
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    main()
