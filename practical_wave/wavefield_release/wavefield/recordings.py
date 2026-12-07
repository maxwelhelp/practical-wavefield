"""Pinned download and raw PCM reader for the spoken-digit corpus."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile
from urllib.request import urlretrieve
import wave

import numpy as np

REVISION = "2b2c7c40d93a401feccf428247dcd2317431fdd6"
ARCHIVE_SHA256 = "2e4d92d86ec6856f4aef3c99f3f615dc1e2c755feaf1e3994d6435908c8e4f31"
SOURCE = f"https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/tar.gz/{REVISION}"


def recordings(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".part")
        urlretrieve(SOURCE, pending)
        pending.replace(path)
    if sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("unexpected FSDD archive checksum")
    data = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = Path(member.name)
            if name.parent.name != "recordings" or name.suffix != ".wav":
                continue
            digit, speaker, index = name.stem.split("_")
            with archive.extractfile(member) as stream:
                with wave.open(BytesIO(stream.read())) as pcm:
                    if (pcm.getnchannels(), pcm.getsampwidth(), pcm.getframerate()) != (
                        1,
                        2,
                        8000,
                    ):
                        raise ValueError(f"unexpected PCM format for {name}")
                    samples = np.frombuffer(pcm.readframes(pcm.getnframes()), "<i2")
            data[speaker, int(digit), int(index)] = samples.astype(np.float64) / 32768.0
    return data


def log_filterbank(samples):
    """Fixed time-normalized log filter-bank on a single observed recording."""
    frame = 200
    fft = 256
    samples = np.pad(samples, (0, max(0, frame - len(samples))))
    windows = np.lib.stride_tricks.sliding_window_view(samples, frame)[::80]
    spectrum = abs(np.fft.rfft(windows * np.hanning(frame), n=fft)) ** 2
    frequencies = np.fft.rfftfreq(fft, 1 / 8000.0)
    edges = 700.0 * (
        np.exp(np.linspace(np.log1p(60 / 700), np.log1p(3900 / 700), 22)) - 1.0
    )
    left = (frequencies[:, None] - edges[:-2]) / np.diff(edges)[:-1]
    right = (edges[2:] - frequencies[:, None]) / np.diff(edges)[1:]
    filters = np.maximum(0.0, np.minimum(left, right))
    log = np.log(np.maximum(1e-8, spectrum @ filters))
    grid = np.linspace(0, len(log) - 1, 12)
    tiled = np.stack([np.interp(grid, np.arange(len(log)), col) for col in log.T])
    return (tiled - tiled.mean()).ravel()
