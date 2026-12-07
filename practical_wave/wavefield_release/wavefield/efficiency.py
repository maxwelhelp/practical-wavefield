"""Warm, paired timings for structured and dense matched probes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import profiles
from .matched import MatchedProbe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/efficiency.json"))
    args = p.parse_args()
    rng = np.random.default_rng(271828)
    rows = {}
    for width in (16, 64):
        p = profiles(width)
        probes = (MatchedProbe(p, structured=False), MatchedProbe(p))
        for batch in (1, 16, 256):
            x = rng.normal(size=(batch, p.shape[1])) + 1j * rng.normal(
                size=(batch, p.shape[1])
            )
            np.testing.assert_allclose(
                probes[0].powers(x), probes[1].powers(x), atol=2e-15
            )
            times = ([], [])
            for _ in range(120):
                for i in rng.permutation(2):
                    start = perf_counter()
                    probes[i].powers(x)
                    times[i].append(perf_counter() - start)
            rows[f"{width}_{batch}"] = dict(
                dense_us=float(1e6 * np.median(times[0])),
                structured_us=float(1e6 * np.median(times[1])),
                dense=probes[0].cost(batch),
                structured=probes[1].cost(batch),
            )
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
