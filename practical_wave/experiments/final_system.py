"""Select a full streaming system on validation; audit it on fresh episodes."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from field.wave_cuda_general import CudaEngine
from ..core.content import COSTS, ContentConfig
from ..core.echo_probe import plan
from ..core.pump import PumpConfig
from ..core.system import FieldSession, PumpGate, load_system
from .content_routing import CATEGORIES, KEY_WIDTH, PROFILES, episode
from .overwrite import codes, phase_vectors


def conditions(pairs, root, runs, condition):
    for i in range(runs):
        seed = root + 593 * i + 71 * pairs
        actions, ids, labels, kinds, waves, truth = episode(
            seed, pairs, "overlap" if condition == "shifted" else condition
        )
        if condition == "shifted":
            rng = np.random.default_rng(seed + 57)
            nonempty = np.linalg.norm(waves, axis=1) > 0
            w = waves[nonempty]
            w *= np.exp(
                1j * rng.uniform(-0.28, 0.28, len(w))[:, None] * (np.arange(8) - 3.5)
            )
            w += 0.20 * (
                rng.standard_normal(w.shape) + 1j * rng.standard_normal(w.shape)
            )
            waves[nonempty] = w * np.sqrt(8) / np.linalg.norm(w, axis=1, keepdims=True)
        ka, ba = codes((11, 31, 59)[i % 3], KEY_WIDTH)
        key = phase_vectors(ka)[ids]
        book = phase_vectors(ba)
        value = np.zeros((len(ids), book.shape[1]), complex)
        value[actions == 1] = book[labels[actions == 1]]
        yield waves, key, value, actions, labels, kinds, truth, book


def descriptors(gate, margin_gate):
    basic = ContentConfig(protect=True)
    protected = replace(basic, conditioned_write=True)
    return {
        "matched_baseline": (basic, False, None, None),
        "matched_conditioned": (protected, False, None, None),
        "matched_margin": (protected, False, None, margin_gate),
        "echo_conditioned": (protected, True, None, None),
        "echo_margin": (protected, True, None, margin_gate),
        "echo_margin_wide": (protected, True, None, (0.46, 0.18)),
        "echo_pump": (protected, True, gate, None),
        "matched_pump": (protected, False, gate, None),
    }


def simulate(descriptions, root, runs, echo_model, weights, *, verify_chunks=False):
    output = {}
    for pairs in (16, 32):
        for condition in ("overlap", "quiet", "unannounced", "shifted"):
            rows = {}
            for i, ep in enumerate(conditions(pairs, root, runs, condition)):
                waves, keys, values, actions, labels, kinds, truth, book = ep
                queries = actions == 2
                names = list(descriptions)
                np.random.default_rng(root + i).shuffle(names)
                for name in names:
                    memory, use_echo, pump, margin_gate = descriptions[name]
                    kwargs = dict(
                        memory=memory,
                        echo_model=echo_model if use_echo else None,
                        echo_weights=weights if use_echo else None,
                        pump=pump,
                        margin_gate=margin_gate,
                    )
                    system = FieldSession(PROFILES, KEY_WIDTH, book.shape[1], **kwargs)
                    begin = perf_counter()
                    result, cost = system.run(
                        waves, keys, values, actions, finalize=True
                    )
                    runtime = perf_counter() - begin
                    forecast, written, route, _, _, counts = result
                    if verify_chunks and i == 0:
                        streamed = FieldSession(
                            PROFILES, KEY_WIDTH, book.shape[1], **kwargs
                        )
                        blocks = []
                        for start in range(0, len(actions), 17):
                            end = min(start + 17, len(actions))
                            piece, _ = streamed.run(
                                waves[start:end],
                                keys[start:end],
                                values[start:end],
                                actions[start:end],
                                finalize=end == len(actions),
                            )
                            blocks.append(piece)
                        np.testing.assert_allclose(
                            np.concatenate([p[0] for p in blocks]), forecast, atol=2e-12
                        )
                        np.testing.assert_array_equal(
                            np.concatenate([p[1] for p in blocks]), written
                        )
                        np.testing.assert_array_equal(
                            np.concatenate([p[2] for p in blocks]), route
                        )
                        np.testing.assert_array_equal(
                            sum(p[-1] for p in blocks), counts
                        )
                    row = rows.setdefault(
                        name,
                        dict(
                            writes=0,
                            bad=0,
                            seconds=0.0,
                            hits=np.zeros(4, int),
                            totals=np.zeros(4, int),
                            route_good=0,
                            events=0,
                            open=0,
                            state_bytes=system.state.bytes,
                            counters=np.zeros(len(COSTS), int),
                            cost={},
                        ),
                    )
                    decoded = (forecast[queries] @ book.conj().T).real.argmax(axis=1)
                    matched = decoded == labels[queries]
                    row["hits"] += np.bincount(kinds[queries][matched], minlength=4)
                    row["totals"] += np.bincount(kinds[queries], minlength=4)
                    used = written >= 0
                    row["writes"] += int(used.sum())
                    row["bad"] += int((written[used] != truth[used]).sum())
                    row["route_good"] += int(
                        (route[queries, 0] == truth[queries]).sum()
                    )
                    row["events"] += len(actions)
                    row["open"] += int((route[queries] >= 0).sum())
                    row["seconds"] += runtime
                    row["counters"] += counts
                    for key, value in cost.items():
                        row["cost"][key] = row["cost"].get(key, 0) + value
            output[f"{4 * pairs}_{condition}"] = {
                name: summary(row) for name, row in rows.items()
            }
    return output


def summary(row):
    return dict(
        accuracy=dict(zip(CATEGORIES, (row["hits"] / row["totals"]).tolist())),
        counts=dict(zip(CATEGORIES, row["totals"].tolist())),
        events=row["events"],
        wrong_writes=row["bad"],
        committed_writes=row["writes"],
        seconds=row["seconds"],
        routing_accuracy=row["route_good"] / int(row["totals"].sum()),
        mean_active_banks=row["open"] / int(row["totals"].sum()),
        memory_bytes=row["state_bytes"],
        execution_cost=row["cost"],
        memory_costs=dict(zip(COSTS, row["counters"].tolist())),
    )


def choose_system(validation):
    return max(
        next(iter(validation.values())),
        key=lambda name: np.mean(
            [
                0.65 * rows[name]["accuracy"]["untouched"]
                + 0.35 * rows[name]["accuracy"]["updated"]
                - 0.25
                * rows[name]["wrong_writes"]
                / max(1, rows[name]["committed_writes"])
                for rows in validation.values()
            ]
        ),
    )


def checkpoint(path, descriptor, weights):
    memory, echo, pump, margin = descriptor
    metadata = dict(
        key_width=KEY_WIDTH,
        ports=32,
        memory=asdict(memory),
        pump=None if pump is None else asdict(pump),
        margin=margin,
        probe="hamiltonian_echo" if echo else "matched_wave",
    )
    arrays = dict(metadata=np.array(json.dumps(metadata)), profiles=PROFILES)
    if echo:
        arrays["echo_weights"] = weights
    np.savez_compressed(path, **arrays)
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation", type=int, default=8)
    p.add_argument("--episodes", type=int, default=18)
    p.add_argument("--output", type=Path, default=Path("practical_wave/results/final"))
    p.add_argument(
        "--build", type=Path, default=Path("practical_wave/results/audit_build")
    )
    args = p.parse_args()
    if min(args.validation, args.episodes) < 1:
        p.error("episode counts must be positive")
    root = args.output
    pump_rows = json.loads((root / "pump.json").read_text())["4"]["comparisons"]
    settings = pump_rows["local"]["config"]
    gate = PumpGate(
        PumpConfig(**settings["pump"]), settings["relative"], settings["absolute"]
    )
    measured = pump_rows["margin"]["config"]
    margin = measured["floor"], measured["parameter"]
    with np.load(root / "echo.npz", allow_pickle=False) as data:
        weights = data["11_cuda_echo"]
    engine = CudaEngine(args.build)
    try:
        gpu = plan(engine.field)
        settings = descriptors(gate, margin)
        validation = simulate(settings, 8101, args.validation, gpu, weights)
        selected = choose_system(validation)
        print("validation picked", selected, flush=True)
        test = simulate(
            settings, 115301, args.episodes, gpu, weights, verify_chunks=True
        )
        metadata = checkpoint(root / "system.npz", settings[selected], weights)
        fast = checkpoint(
            root / "system_fast.npz", settings["matched_conditioned"], weights
        )
        system = load_system(root / "system.npz", echo_engine=engine)
        ep = next(conditions(16, 121382, 1, "overlap"))
        actual, _ = system.run(*ep[:4], finalize=True)
        assert np.isfinite(actual[0]).all()
    finally:
        engine.close()
    kernel = Path(__file__).resolve().parents[2] / "field" / "wave_cuda_general.cu"
    result = dict(
        selected_on_validation=selected,
        system=metadata,
        cheaper_system=fast,
        echo_seed=11,
        echo_cuda_source_sha256=sha256(kernel.read_bytes()).hexdigest(),
        validation_count=args.validation,
        test_count=args.episodes,
        validation=validation,
        test=test,
        all_variants_verified_across_chunks=True,
    )
    (root / "system.json").write_text(json.dumps(result, indent=2) + "\n")
    print(root / "system.json")


if __name__ == "__main__":
    main()
