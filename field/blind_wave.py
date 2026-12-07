"""Blind interventional prediction in randomly oriented reciprocal wave media."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .active_wave import save

PORTS = 8
ACTIONS = 6
HISTORY = 6
HORIZONS = (1, 3, 6)
PULSE = .27
TRAIN = 1024
VALID = 384
TEST = 512
ALPHAS = (.001, .006, .025)
RIDGES = (.025, .3, 3.)
WAVE_RATES = (.018, .065, .18)
MODELS = ('action_mean', 'ridge', 'lasso', 'esn', 'field_fixed', 'field_plastic',
          'field_no_mix', 'field_global', 'field_local_block', 'field_sparse',
          'field_sparse_frozen', 'field_local_memory', 'field_admitted', 'lasso_admitted', 'esn_admitted')
VERSION = 5


@dataclass(frozen=True)
class World:
    ports: np.ndarray
    neighbors: np.ndarray
    attenuation: np.ndarray
    directions: np.ndarray
    groups: np.ndarray
    strength: np.ndarray
    delay: int
    noise: float
    kind: str


def make_world(seed, width, kind):
    if width < PORTS or width % 8:
        raise ValueError('World width must be at least eight and a multiple of eight')
    rng = np.random.default_rng(seed)
    # Each observed port sees a different random local combination. Increasing
    # width adds hidden sites without reducing energy injected at a port.
    vector = rng.normal(size=(width//PORTS, PORTS))
    vector /= np.linalg.norm(vector, axis=0)
    observation = np.zeros((width, PORTS))
    for i, column in enumerate(rng.permutation(width).reshape(PORTS, -1)):
        observation[column, i] = vector[:, i]
    n = (width//3)*3
    triplets = rng.permutation(width)[:n].reshape(-1, 3)
    intensity = rng.uniform(.25, 1.25, len(triplets))
    if kind == 'linear':
        intensity.fill(0)
    if kind == 'shift':
        intensity *= 1.33
    return World(observation, rng.permutation(width), rng.uniform(.59, .82, width),
                 rng.choice([-1, 1], size=width), triplets, intensity,
                 2 if kind == 'shift' else int(rng.integers(1, 3)),
                 .002 if kind != 'shift' else .0035, kind)


def mixed(u, triplets, strength):
    a, b, c = triplets.T
    for first, pump, step in ((a, b, .24), (b, a, .48), (a, b, .24)):
        angle = step * strength * u[:, pump]
        s, q = np.sin(angle), np.cos(angle)
        x, z = u[:, first].copy(), u[:, c].copy()
        u[:, first], u[:, c] = q*x-s*z, s*x+q*z


def tick(world, s, delayed, force):
    u = world.attenuation*s + .17*world.directions*delayed[:, world.neighbors] + force
    mixed(u, world.groups, world.strength)
    return u


def records(world, seed, n):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, .7, (n, len(world.attenuation)))
    history = []
    states = [x]
    for _ in range(HISTORY):
        history.append(x @ world.ports + world.noise*rng.normal(size=(n, PORTS)))
        drive = .28*rng.normal(size=x.shape)
        x = tick(world, x, states[max(0, len(states)-1-world.delay)], drive)
        states.append(x)
    # The last exposed history and internal start state refer to the same tick.
    hist = np.stack(history, axis=1)
    states.pop()
    x = states[-1]
    actions = np.resize(rng.permutation(ACTIONS), n)
    rng.shuffle(actions)
    injection = PULSE*world.ports.T[actions]
    plus, minus = x+injection, x-injection
    p_mem, m_mem = states[:-1]+[plus], states[:-1]+[minus]
    truth = []
    for t in range(1, HORIZONS[-1]+1):
        forcing = .12*rng.normal(size=x.shape)
        plus = tick(world, plus, p_mem[-1-world.delay], forcing)
        minus = tick(world, minus, m_mem[-1-world.delay], forcing)
        p_mem.append(plus)
        m_mem.append(minus)
        if t in HORIZONS:
            truth.append((plus-minus) @ world.ports / (2*PULSE))
    truth = np.concatenate(truth, axis=1)
    observed = truth + world.noise*rng.normal(size=truth.shape)/(np.sqrt(2)*PULSE)
    return hist, actions, observed, truth


def wave_state(histories, width, seed, moving=True, local_mix=True):
    """An independent, causally driven lattice for each observed history."""
    rng = np.random.default_rng(seed)
    bands = width//PORTS
    state = np.zeros((len(histories), bands, PORTS))
    power = np.full_like(state, .12)
    angle = rng.uniform(.1, .75, (bands, PORTS//2))
    cos, sin = np.cos(angle), np.sin(angle)
    injections = np.linspace(.64, .17, bands)
    trios = np.arange((width//3)*3).reshape(-1, 3)
    for observed in histories.transpose(1, 0, 2):
        u = .48*state
        u[:, 1:] += .34*state[:, :-1]
        u[:, :-1] += .08*state[:, 1:]
        u += observed[:, None, :]*injections[None, :, None]
        p, q = u[:, :, ::2].copy(), u[:, :, 1::2].copy()
        u[:, :, ::2], u[:, :, 1::2] = cos*p-sin*q, sin*p+cos*q
        if local_mix:
            mixed(u.reshape(len(histories), width), trios, np.full(len(trios), .35))
        if moving:
            power += .14*(u*u-power)
            u *= .89+.10/(1+power)
        else:
            u *= .975
        state = u
    return state.reshape(len(histories), width)


def reservoir(histories, width, seed):
    rng = np.random.default_rng(seed)
    drive = rng.normal(0, .70/np.sqrt(PORTS), (PORTS, width))
    fan = min(width, 8)
    src = np.stack([rng.choice(width, fan, replace=False) for _ in range(width)])
    w = rng.normal(0, .60/np.sqrt(fan), (width, fan))
    state = np.zeros((len(histories), width))
    for row in histories.transpose(1, 0, 2):
        state = .27*state+.73*np.tanh(row@drive + np.sum(state[:, src]*w, axis=2))
    return state


def lag_features(x, width):
    # Same width as the compared representation, with immediate history first.
    flat = x[:, ::-1].reshape(len(x), -1)
    return flat[:, :min(width, flat.shape[1])]


def lasso_features(x, width):
    flat = lag_features(x, width)
    i, j = np.triu_indices(PORTS)
    return np.column_stack((flat, x[:, -1, i]*x[:, -1, j]))


def resonant_features(histories, width, seed, moving):
    """Port couplings and local sum/difference frequency products at the readout."""
    latest = histories[:, -1]
    coast = wave_state(histories, width, seed, moving=moving)
    i, j = np.triu_indices(PORTS)
    # The input ports supply the immediate phase components. The difference
    # of crossed and in-phase squared signals measures their interaction.
    products = ((latest[:, i]+latest[:, j])**2-(latest[:, i]-latest[:, j])**2)/4
    available = min(width, HISTORY*PORTS)
    return np.column_stack((latest, coast[:, :available-PORTS], products))


def normalized(features, train):
    center = features[:train].mean(axis=0)
    scale = np.maximum(features[:train].std(axis=0), 1e-6)
    return (features-center)/scale


def soft(value, threshold):
    return np.sign(value)*np.maximum(abs(value)-threshold, 0)


def optimal(features, action, labels, train, valid, sparse):
    family = ALPHAS if sparse else RIDGES
    scores = []
    for alpha in family:
        pred = np.zeros_like(labels)
        params = []
        for k in range(ACTIONS):
            tr = np.flatnonzero(action[:train] == k)
            te = np.flatnonzero(action == k)
            x = features[tr] - features[tr].mean(axis=0)
            y = labels[tr] - labels[tr].mean(axis=0)
            v = features[te] - features[tr].mean(axis=0)
            rows = len(x)
            g, xy = x.T @ x, x.T @ y
            if sparse:
                g, xy = g/rows, xy/rows
                lipschitz = max(np.linalg.eigvalsh(g)[-1], 1e-8)
                w = np.zeros_like(xy)
                carry = w.copy()
                t = 1.
                for _ in range(90):
                    old = w
                    w = soft(carry-(g@carry-xy)/lipschitz, alpha/lipschitz)
                    next_t = (1+np.sqrt(1+4*t*t))/2
                    carry = w+((t-1)/next_t)*(w-old)
                    t = next_t
            else:
                w = np.linalg.solve(g+alpha*np.eye(g.shape[0]), xy)
            pred[te] = v@w + labels[tr].mean(axis=0)
            params.append(w)
        error = np.mean((pred[train:train+valid]-labels[train:train+valid])**2)
        scores.append((error, float(alpha), pred, np.array(params)))
    return min(scores, key=lambda value: value[0])


def wave_online(features, action, labels, train, valid, block=False):
    """Update the couplers of the selected actuation port in one pass."""
    width = features.shape[1]
    site = PORTS if block else 1
    grouped = features.reshape(len(features), width//site, site)
    arms = []
    for rate in WAVE_RATES:
        weights = np.zeros((ACTIONS, width, labels.shape[1]))
        intercept = np.zeros((ACTIONS, labels.shape[1]))
        visits = np.zeros(ACTIONS, dtype=int)
        gram = np.repeat(np.eye(site)[None, None], ACTIONS, axis=0)
        gram = np.repeat(gram, width//site, axis=1)
        prediction = np.zeros_like(labels)
        for k in range(train):
            chosen, feat = action[k], features[k]
            visits[chosen] += 1
            error = labels[k]-feat@weights[chosen]-intercept[chosen]
            intercept[chosen] += min(.14, 1/visits[chosen])*error
            if block:
                wave = grouped[k]
                covariance = gram[chosen]
                direction = np.einsum('lij,lj->li', covariance, wave)
                denom = 1+np.sum(wave*direction, axis=1)
                covariance -= np.einsum('li,lj,l->lij', direction, direction, 1/denom)
                drive = direction.ravel()
                step = min(.9, rate*8)/(1+np.sum(denom-1)/len(denom))
            else:
                drive = feat
                step = rate/(.7+feat@feat)
            weights[chosen] += step*np.outer(drive, error)
        for k in range(ACTIONS):
            where = action == k
            prediction[where] = features[where]@weights[k]+intercept[k]
        error = np.mean((prediction[train:train+valid]-labels[train:train+valid])**2)
        arms.append((error, rate, prediction, weights))
    return min(arms, key=lambda result: result[0])


def sparse_couplers(features, action, labels, train, valid):
    """One-pass proximal updates with accumulated gradient scales per coupling."""
    shape = (ACTIONS, features.shape[1], labels.shape[1])
    arms = []
    for step, cost in ((.003, .025), (.008, .025), (.016, .025), (.008, .065),
                       (.016, .065), (.024, .110)):
        charge = np.zeros(shape)
        power = np.zeros(shape)
        weights = np.zeros(shape)
        seen = np.zeros(ACTIONS, dtype=int)
        mean = np.zeros((ACTIONS, labels.shape[1]))
        feature_mean = np.zeros((ACTIONS, features.shape[1]))
        for n in range(train):
            port = action[n]
            seen[port] += 1
            feat = features[n]-feature_mean[port]
            impulse = labels[n]-mean[port]
            feature_mean[port] += feat/seen[port]
            mean[port] += impulse/seen[port]
            if seen[port] <= 12:
                continue
            error = feat@weights[port]-impulse
            gradient = np.outer(feat, error)
            updated = power[port]+gradient**2
            change = (np.sqrt(updated)-np.sqrt(power[port]))/step
            charge[port] += gradient-change*weights[port]
            power[port] = updated
            weights[port] = -soft(charge[port], cost)/((.65+np.sqrt(updated))/step+1.8)
        prediction = np.zeros_like(labels)
        for port in range(ACTIONS):
            where = action == port
            prediction[where] = (features[where]-feature_mean[port])@weights[port]+mean[port]
        error = np.mean((prediction[train:train+valid]-labels[train:train+valid])**2)
        arms.append((error, [step, cost], prediction, weights))
    return min(arms, key=lambda result: result[0])


def local_memory(features, action, labels, train, valid):
    """Store coactivity once per probe in a bounded terminal junction."""
    d = features.shape[1]
    cross = np.zeros((ACTIONS, d, labels.shape[1]))
    positions = np.zeros((ACTIONS, d))
    response = np.zeros((ACTIONS, labels.shape[1]))
    size = np.zeros(ACTIONS)
    power = np.zeros((ACTIONS, d, d))
    for k in range(train):
        port, x, y = action[k], features[k], labels[k]
        size[port] += 1
        dx, dy = x-positions[port], y-response[port]
        positions[port] += dx/size[port]
        response[port] += dy/size[port]
        power[port] += np.outer(dx, x-positions[port])
        cross[port] += np.outer(dx, y-response[port])
    covariance = power/size[:, None, None]
    target = cross/size[:, None, None]
    lipschitz = np.linalg.eigvalsh(covariance)[:, -1, None, None]
    arms = []
    for penalty in ALPHAS:
        w, extrapolated = np.zeros_like(target), np.zeros_like(target)
        t = 1.
        for _ in range(90):
            old = w
            w = soft(extrapolated-((covariance@extrapolated)-target)/lipschitz, penalty/lipschitz)
            next_t = (1+np.sqrt(1+4*t*t))/2
            extrapolated = w+((t-1)/next_t)*(w-old)
            t = next_t
        pred = np.empty_like(labels)
        for port in range(ACTIONS):
            keep = action == port
            pred[keep] = (features[keep]-positions[port])@w[port]+response[port]
        error = np.mean((pred[train:train+valid]-labels[train:train+valid])**2)
        arms.append((error, penalty, pred, w))
    return min(arms, key=lambda item: item[0])


def metrics(estimate, truth, reference, cut, action):
    err = (estimate[cut:]-truth[cut:]).reshape(-1, len(HORIZONS), PORTS)
    centered = (truth[cut:]-reference[cut:]).reshape(err.shape)
    ref_mse = np.mean(centered**2, axis=(0, 2))
    mse = np.mean(err**2, axis=(0, 2))
    # Scores are evaluated in the physical units used by the actuator.
    return dict(mse=mse.tolist(), skill_vs_action_mean=(1-mse/np.maximum(ref_mse, 1e-12)).tolist(),
                mse_all=float(mse.mean()), reference_mse=ref_mse.tolist(),
                energy_skill=float(1-(np.mean(err**2)/max(np.mean(centered**2), 1e-12))),
                probes_per_action=np.bincount(action[:TRAIN], minlength=ACTIONS).tolist())


def admit_prediction(candidates, reference, observed, actions, train, cut):
    """Hold a learned term at zero until it explains independent local probes."""
    final = reference.copy()
    admissions = []
    middle = train+(cut-train)//2

    def centered(matrix, selected):
        result = matrix.copy()
        for k in range(ACTIONS):
            mask = selected == k
            result[mask] -= result[mask].mean(axis=0)
        return result

    for horizon in range(len(HORIZONS)):
        band = slice(horizon*PORTS, (horizon+1)*PORTS)
        residual = observed[train:cut, band]-reference[train:cut, band]
        divide = middle-train
        fit = centered(residual[:divide], actions[train:middle])
        certify = centered(residual[divide:], actions[middle:cut])
        chosen, amount, loss = None, 0., np.mean(fit**2)
        for name, pred in candidates.items():
            feature = pred[train:cut, band]-reference[train:cut, band]
            shape = centered(feature[:divide], actions[train:middle])
            gain = np.clip(np.mean(fit*shape)/max(np.mean(shape**2), 1e-15), 0., 1.)
            error = np.mean((fit-gain*shape)**2)
            if gain > 0 and error < loss:
                chosen, amount, loss = name, float(gain), error
        if chosen is not None:
            diff = candidates[chosen][:, band]-reference[:, band]
            shape = centered(diff[middle:cut], actions[middle:cut])
            evidence = np.mean(certify*shape, axis=1)
            noise = evidence.std(ddof=1)/np.sqrt(len(evidence))
            if evidence.mean() > 2.8*noise and np.mean((certify-amount*shape)**2) < np.mean(certify**2):
                final[:, band] += amount*diff
            else:
                chosen, amount = None, 0.
        admissions.append(dict(method=chosen, gain=amount))
    return final, admissions


def experiment(case):
    seed, world_width, model_width, kind = case
    rng_seed = seed+220000
    world = make_world(seed, world_width, kind)
    parts = [records(world, rng_seed+i, n) for i, n in enumerate((TRAIN, VALID, TEST))]
    h, u, y, truth = (np.concatenate([p[i] for p in parts], axis=0) for i in range(4))
    cut = TRAIN+VALID
    means = np.stack([y[:TRAIN][u[:TRAIN] == k].mean(axis=0) for k in range(ACTIONS)])
    if kind == 'shuffled':
        shuffle = np.random.default_rng(seed+1)
        y = y.copy()
        for k in range(ACTIONS):
            for a, b in ((0, TRAIN), (TRAIN, cut)):
                where = a+np.flatnonzero(u[a:b] == k)
                y[where] = y[shuffle.permutation(where)]
    reference = means[u]
    src = {
        'ridge': lambda: lag_features(h, model_width),
        'lasso': lambda: lasso_features(h, model_width),
        'esn': lambda: reservoir(h, model_width, seed+29000),
        'field_fixed': lambda: wave_state(h, model_width, seed+30000, moving=False),
        'field_plastic': lambda: wave_state(h, model_width, seed+30000),
        'field_no_mix': lambda: wave_state(h, model_width, seed+30000, local_mix=False),
        'field_sparse': lambda: resonant_features(h, model_width, seed+30000, True),
        'field_sparse_frozen': lambda: resonant_features(h, model_width, seed+30000, False),
        'field_local_memory': lambda: lasso_features(h, model_width),
    }
    rows = {'action_mean': metrics(reference, truth, reference, cut, u)}
    trained = {}
    eligible = {}
    for model, construct in src.items():
        started = perf_counter()
        x = normalized(construct(), TRAIN)
        if model == 'field_local_memory':
            _, parameter, prediction, weights = local_memory(x, u, y, TRAIN, VALID//2)
            trained[model] = weights
        elif model in ('field_sparse', 'field_sparse_frozen'):
            _, parameter, prediction, weights = sparse_couplers(x, u, y, TRAIN, VALID//2)
            trained[model] = weights
        elif model.startswith('field'):
            _, parameter, prediction, weights = wave_online(x, u, y, TRAIN, VALID//2)
        else:
            _, parameter, prediction, weights = optimal(x, u, y, TRAIN, VALID//2, model == 'lasso')
        rows[model] = metrics(prediction, truth, reference, cut, u)
        rows[model].update(feature_width=x.shape[1], coefficient_count=int(weights.size+means.size),
                           seconds=perf_counter()-started, chosen_parameter=parameter,
                           nonzero=int(np.count_nonzero(weights)))
        if model in ('field_fixed', 'field_plastic', 'field_sparse', 'field_local_memory', 'lasso', 'esn'):
            eligible[model] = prediction
        if model == 'field_plastic':
            for label, fit in (('field_global', lambda: optimal(x, u, y, TRAIN, VALID, False)),
                               ('field_local_block', lambda: wave_online(x, u, y, TRAIN, VALID, True))):
                start = perf_counter()
                _, parameter, prediction, weights = fit()
                rows[label] = metrics(prediction, truth, reference, cut, u)
                rows[label].update(feature_width=x.shape[1], coefficient_count=int(weights.size+means.size),
                                   seconds=perf_counter()-start, chosen_parameter=parameter)
                trained[label] = weights
    for label, options in (
        ('field_admitted', ('field_fixed', 'field_sparse', 'field_local_memory')),
        ('lasso_admitted', ('lasso',)),
        ('esn_admitted', ('esn',)),
    ):
        start = perf_counter()
        pred, admissions = admit_prediction({key:eligible[key] for key in options}, reference, y, u, TRAIN, cut)
        rows[label] = metrics(pred, truth, reference, cut, u)
        rows[label].update(admission=admissions, seconds=perf_counter()-start+sum(rows[key]['seconds'] for key in options),
                           coefficient_count=sum(rows[key]['coefficient_count'] for key in options))
    row = dict(seed=seed, width=world_width, model_width=model_width, kind=kind,
                injected_energy=float(TRAIN*2*PULSE**2), models=rows,
                truth_structure=hashlib.sha256(world.groups.tobytes()+world.neighbors.tobytes()
                                              +world.strength.tobytes()).hexdigest())
    return row, trained


def intervals(rows, name, baseline):
    ratios = np.array([r['models'][name]['mse_all']/max(r['models'][baseline]['mse_all'], 1e-14) for r in rows])
    rng = np.random.default_rng(1100)
    resampled = ratios[rng.integers(len(ratios), size=(3000, len(ratios)))]
    return dict(mean_ratio=float(np.mean(ratios)), ci=np.quantile(resampled.mean(1), [.025, .975]).tolist(),
                wins=int(np.sum(ratios < 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('pilot', 'blind', 'scale'), default='blind')
    parser.add_argument('--output', type=Path, default=Path('results/blind_wave'))
    parser.add_argument('--workers', type=int, default=6)
    options = parser.parse_args()
    root = options.output/options.suite
    root.mkdir(parents=True, exist_ok=True)
    if options.suite == 'pilot':
        cases = [(23000+i, 32, 32, 'quadratic') for i in range(4)]
    elif options.suite == 'blind':
        cases = [(seed+i, width, width, kind) for seed, width, kind, count in
                 ((36000, 32, 'quadratic', 20), (36100, 64, 'quadratic', 20), (36200, 64, 'shift', 16),
                  (36300, 64, 'linear', 12), (36400, 64, 'shuffled', 12)) for i in range(count)]
    else:
        cases = [(29000+index*100+i, width, width, 'quadratic')
                 for index, width in enumerate((32, 64, 128, 256, 512)) for i in range(8)]
    model_path = Path(__file__)
    protocol = dict(version=VERSION, model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                    cases=[list(c) for c in cases], horizons=list(HORIZONS), history=HISTORY, pulse=PULSE,
                    train=TRAIN, validation=VALID, test=TEST, models=list(MODELS), margin=0.05)
    path = root/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Existing results have a different protocol')
    save(path, protocol)
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        partial = [(c, pool.submit(experiment, c)) for c in cases if not (root/f'{c[0]}.json').exists()]
        for case, future in partial:
            row, weights = future.result()
            snapshot = root/f'{case[0]}-weights.npz'
            with snapshot.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream, **weights)
            snapshot.with_suffix('.tmp').replace(snapshot)
            save(root/f'{case[0]}.json', row)
            print(*case, {m: round(row['models'][m]['energy_skill'], 3) for m in MODELS}, flush=True)
    records_all = [json.loads((root/f'{c[0]}.json').read_text()) for c in cases]
    summary = {}
    for width, kind in sorted({(c[1], c[3]) for c in cases}):
        rows = [r for r in records_all if r['width'] == width and r['kind'] == kind]
        summary[f'{width}_{kind}'] = dict(
            n=len(rows), mean_skill={m: float(np.mean([r['models'][m]['energy_skill'] for r in rows])) for m in MODELS},
            vs_lasso={m: intervals(rows, m, 'lasso_admitted') for m in MODELS if m.startswith('field')},
            vs_esn={m: intervals(rows, m, 'esn_admitted') for m in MODELS if m.startswith('field')},
            admitted_worlds={m: sum(any(ad['gain'] > 0 for ad in r['models'][m]['admission']) for r in rows)
                             for m in ('field_admitted', 'lasso_admitted', 'esn_admitted')},
            seconds={m: float(np.mean([r['models'][m].get('seconds',0) for r in rows])) for m in MODELS})
    save(root/'summary.json', summary)


if __name__ == '__main__':
    main()
