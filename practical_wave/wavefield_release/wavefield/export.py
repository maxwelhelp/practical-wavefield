"""Pick deployable presets on independent validation episodes and export them."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .audit import case_settings
from .content import ContentConfig
from .data import PROFILES, episode
from .echo_probe import plan
from .pump import PumpConfig
from .system import PumpGate, FieldSession, load_system


def setup(params, echo):
    calibrated = case_settings(4, 11, echo, params)
    rows = {}
    config = ContentConfig(
        protect=True, retention=0.9999, confidence_score=0.0, conditioned_write=True
    )
    for front in ("matched", "route"):
        for gate in ("margin", "pump"):
            for normalized in (False, True):
                tuned = calibrated[(front, normalized, gate)]
                pump = (
                    None
                    if gate == "margin"
                    else PumpGate(PumpConfig(tuned[0], 0.4, 96), tuned[1], tuned[2])
                )
                kwargs = dict(
                    memory=config,
                    echo_model=echo if front == "route" else None,
                    echo_weights=params["11_route_echo"] if front == "route" else None,
                    pump=pump,
                    margin_gate=tuned if gate == "margin" else None,
                    normalize_ports=normalized,
                )
                out = []
                for i in range(9):
                    condition = ("nominal", "phase", "quiet")[i % 3]
                    ep = episode(170801 + 991 * i, 4, condition=condition)
                    session = FieldSession(PROFILES, 16, 16, **kwargs)
                    response, _ = session.run(*ep[:4])
                    q = ep[3] == 2
                    correct = (response[0][q] @ ep[-1].conj().T).real.argmax(
                        axis=1
                    ) == ep[4][q]
                    kinds = ep[5][q]
                    written = response[1] >= 0
                    out.append(
                        0.5 * (correct[kinds == 2].mean() + correct[kinds == 3].mean())
                        - 0.25
                        * np.count_nonzero(response[1][written] != ep[-2][written])
                        / max(1, written.sum())
                    )
                tag = f"{front}_{gate}" + ("_normalized" if normalized else "")
                rows[tag] = dict(score=float(np.mean(out)), kwargs=kwargs)
    return rows


def save(path, kwargs):
    memory = kwargs["memory"]
    metadata = dict(
        key_width=16,
        ports=16,
        memory=asdict(memory),
        margin=kwargs["margin_gate"],
        pump=None if kwargs["pump"] is None else asdict(kwargs["pump"]),
        normalize_ports=kwargs["normalize_ports"],
    )
    arrays = dict(profiles=PROFILES, metadata=np.array(json.dumps(metadata)))
    if kwargs["echo_weights"] is not None:
        arrays["echo_weights"] = kwargs["echo_weights"]
    np.savez_compressed(path, **arrays)


def deployed(path):
    test = []
    for i in range(12):
        condition = ("nominal", "phase", "quiet")[i % 3]
        ep = episode(270037 + 717 * i, 4, condition=condition)
        model = load_system(path)
        start = perf_counter()
        result, cost = model.run(*ep[:4], finalize=True)
        whole_time = perf_counter() - start
        q = ep[3] == 2
        true = ep[4][q]
        answer = (result[0][q] @ ep[-1].conj().T).real.argmax(axis=1)
        updated = ep[5][q] == 2
        untouched = ep[5][q] == 3
        stream = load_system(path)
        blocks = []
        for k in range(0, len(ep[3]), 17):
            ending = min(len(ep[3]), k + 17)
            part, _ = stream.run(
                *(a[k:ending] for a in ep[:4]), finalize=ending == len(ep[3])
            )
            blocks.append(part)
        np.testing.assert_allclose(
            result[0], np.concatenate([p[0] for p in blocks]), atol=2e-12
        )
        np.testing.assert_array_equal(result[1], np.concatenate([p[1] for p in blocks]))
        np.testing.assert_array_equal(result[2], np.concatenate([p[2] for p in blocks]))
        wrong = (result[1] >= 0) & (result[1] != ep[-2])
        test.append(
            dict(
                condition=condition,
                seconds=whole_time,
                events=len(ep[3]),
                updates=float((answer[updated] == true[updated]).mean()),
                kept=float((answer[untouched] == true[untouched]).mean()),
                wrong_writes=int(wrong.sum()),
                state_bytes=model.state.bytes,
                cost=cost,
            )
        )
    return test


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    with np.load(args.results / "probes.npz", allow_pickle=False) as source:
        params = {key: source[key] for key in source.files}
    variants = setup(params, plan())
    chosen = dict(
        field_fast=max(
            (n for n in variants if n.startswith("matched_margin")),
            key=lambda n: variants[n]["score"],
        ),
        field_echo=max(
            (n for n in variants if n.startswith("route")),
            key=lambda n: variants[n]["score"],
        ),
    )
    for file, variant in chosen.items():
        save(args.results / f"{file}.npz", variants[variant]["kwargs"])
        print(file, variant, flush=True)
    result = dict(
        chosen=chosen,
        selection_scores={k: x["score"] for k, x in variants.items()},
        test={key: deployed(args.results / f"{key}.npz") for key in chosen},
    )
    (args.results / "release.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
