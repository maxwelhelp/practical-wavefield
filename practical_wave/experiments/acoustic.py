"""Few-shot command assignment and reassignment on held-out FSDD speakers."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
from urllib.request import urlretrieve
import wave

import numpy as np

from ..core.association import MemoryConfig, run_episode

REVISION = '2b2c7c40d93a401feccf428247dcd2317431fdd6'
ARCHIVE_SHA256 = '2e4d92d86ec6856f4aef3c99f3f615dc1e2c755feaf1e3994d6435908c8e4f31'
SOURCE = f'https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/tar.gz/{REVISION}'
NOISE_DB = (None, 10, 0)


def recordings(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix('.part')
        urlretrieve(SOURCE, pending)
        pending.replace(path)
    if sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError('unexpected FSDD archive checksum')
    data = {}
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            name = Path(member.name)
            if name.parent.name != 'recordings' or name.suffix != '.wav':
                continue
            digit, speaker, index = name.stem.split('_')
            with archive.extractfile(member) as stream:
                with wave.open(BytesIO(stream.read())) as pcm:
                    if (pcm.getnchannels(), pcm.getsampwidth(), pcm.getframerate()) != (1, 2, 8000):
                        raise ValueError(f'unexpected PCM format for {name}')
                    samples = np.frombuffer(pcm.readframes(pcm.getnframes()), '<i2')
            data[speaker, int(digit), int(index)] = samples.astype(np.float64) / 32768.
    return data


def features(samples):
    """Fixed time-normalized log filter-bank on a single observed recording."""
    frame = 200
    fft = 256
    samples = np.pad(samples, (0, max(0, frame-len(samples))))
    windows = np.lib.stride_tricks.sliding_window_view(samples, frame)[::80]
    spectrum = abs(np.fft.rfft(windows*np.hanning(frame), n=fft))**2
    frequencies = np.fft.rfftfreq(fft, 1/8000.)
    edges = 700.*(np.exp(np.linspace(np.log1p(60/700), np.log1p(3900/700), 22))-1.)
    left = (frequencies[:,None]-edges[:-2]) / np.diff(edges)[:-1]
    right = (edges[2:]-frequencies[:,None]) / np.diff(edges)[1:]
    filters = np.maximum(0., np.minimum(left,right))
    log = np.log(np.maximum(1e-8, spectrum @ filters))
    grid = np.linspace(0, len(log)-1, 12)
    tiled = np.stack([np.interp(grid, np.arange(len(log)), col) for col in log.T])
    return (tiled - tiled.mean()).ravel()


def encoder(rows):
    samples, labels = rows
    mean = samples.mean(axis=0)
    scale = samples.std(axis=0).clip(.15)
    x = (samples-mean)/scale
    targets = np.eye(10)[labels]
    w = np.linalg.solve(x.T @ x + 12.*np.eye(x.shape[1]), x.T @ (targets-.1))

    def encode(raw):
        logits = ((raw-mean)/scale) @ w
        score = np.exp(5.*(logits-logits.max(axis=-1, keepdims=True)))
        return score / np.linalg.norm(score, axis=-1, keepdims=True)

    return encode


def episode(support, queries, query_labels, shots, seed):
    rng = np.random.default_rng(seed)
    replacement = rng.choice(10, 3, replace=False)
    old = rng.permutation(20)
    new = old[:10].copy()
    new[replacement] = old[10:13]
    mapping = np.eye(20)
    actions, keys, values, labels, categories = [],[],[],[],[]
    for writing, current, kinds in [(True, old, range(10)), (False, old, range(10)),
                                    (True, new, replacement), (False, new, range(10))]:
        if writing:
            for digit in rng.permutation(list(kinds)):
                examples = rng.choice(len(support[digit]), shots, replace=False)
                actions.extend([1]*shots)
                keys.extend(support[digit][examples])
                values.extend([mapping[current[digit]]]*shots)
                labels.extend([-1]*shots)
                categories.extend([-1]*shots)
        else:
            for i in rng.permutation(len(queries)):
                digit = query_labels[i]
                actions.append(2)
                keys.append(queries[i])
                values.append(np.zeros(len(mapping)))
                labels.append(current[digit])
                phase = 0 if current is old else (1 if digit in replacement else 2)
                categories.append(phase)
    return [np.asarray(rows) for rows in (actions, keys, values, labels, categories)]


def digital_lookup(keys, values, actions):
    output = np.full(len(actions), -1)
    table = np.full(keys.shape[1], -1)
    for i, action in enumerate(actions):
        index = keys[i].argmax()
        if action == 1:
            table[index] = values[i].argmax()
        else:
            output[i] = table[index]
    return output


def evaluate(path, repeats):
    raw = recordings(path)
    speakers = sorted({speaker for speaker,_,_ in raw})
    clean = {key: features(samples) for key,samples in raw.items()}
    noise = {None: clean}
    rng = np.random.default_rng(41)
    for db in NOISE_DB[1:]:
        noise[db] = {}
        for key in sorted(raw):
            if key[2] < 5:
                z = raw[key]
                rms = np.sqrt(np.mean(z*z))
                noise[db][key] = features(z + rng.normal(0., rms * 10**(-db/20), len(z)))
    result = {}
    value_labels = np.repeat(np.arange(10),5)
    kinds = ('first','rewritten','untouched')
    for shots in (1,4):
        for db in NOISE_DB:
            folds = {}
            total = {method: np.zeros(3, int) for method in ('additive','delta','lookup')}
            counts = np.zeros(3, int)
            for index,speaker in enumerate(speakers):
                ids = [key for key in clean if key[0] != speaker and key[2] >= 5]
                encode = encoder((np.stack([clean[k] for k in ids]),np.array([k[1] for k in ids])))
                support = np.stack([encode(np.stack([clean[speaker,d,j] for j in range(5,50)]))
                                    for d in range(10)])
                queries = encode(np.stack([noise[db][speaker,d,j] for d in range(10) for j in range(5)]))
                fold = {method: np.zeros(3, int) for method in total}
                fold_counts = np.zeros(3, int)
                for i in range(repeats):
                    actions, keys, values, labels, categories = episode(
                        support, queries, value_labels, shots, 8100+100*index+i)
                    decisions = {'lookup': digital_lookup(keys,values,actions)}
                    for rule in ('additive','delta'):
                        waves, _, _ = run_episode(keys, values, actions, config=MemoryConfig(rule=rule))
                        decisions[rule] = waves.real.argmax(axis=1)
                    for j in range(3):
                        mask = categories == j
                        fold_counts[j] += mask.sum()
                        for method, predictions in decisions.items():
                            fold[method][j] += np.count_nonzero(predictions[mask] == labels[mask])
                for method in total:
                    total[method] += fold[method]
                counts += fold_counts
                folds[speaker] = {method: dict(zip(kinds,(hits/fold_counts).tolist()))
                                  for method,hits in fold.items()}
            result[f'{shots}_shot_{db if db is not None else "clean"}'] = dict(
                accuracy={method: dict(zip(kinds,(hits/counts).tolist())) for method,hits in total.items()},
                query_counts=counts.tolist(), held_out_speakers=folds)
    return dict(revision=REVISION, archive_sha256=ARCHIVE_SHA256, recordings=len(raw),
                speakers=speakers, episode_repeats=repeats, cases=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('practical_wave/data/acoustic/fsdd-1.0.9.tar.gz'))
    parser.add_argument('--output', type=Path, default=Path('practical_wave/results/memory/acoustic.json'))
    parser.add_argument('--episodes', type=int, default=12)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('episodes must be positive')
    report = evaluate(args.data,args.episodes)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(args.output)


if __name__ == '__main__':
    main()
