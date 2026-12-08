"""Evaluate phase binding of reusable keys and contexts with bounded state."""

import argparse
import json
from pathlib import Path

import torch

CONTEXTS = 4
KEYS = 128
VALUES = 256
CONTROL_BYTES = 16
METHODS = ("table", "add", "add_no_context", "subtract", "subtract_known")


def phase_codes(shape, rng, device):
    angle = 2 * torch.pi * torch.rand(shape, generator=rng, device=device)
    return torch.polar(torch.ones_like(angle), angle)


def replace(state, address, new, old=0):
    return state + address * (new - old)


def select(read, dictionary):
    scores = (read @ dictionary.conj().T).real
    peak, value = scores.max(-1)
    return value, peak / (
        dictionary.shape[-1] ** 0.5 * read.norm(dim=-1).clamp_min(1e-9)
    )


def simulate(seed, count, budget, method, threshold, size, device):
    rng = torch.Generator(device=device).manual_seed(seed)
    ledger_bytes = 2 * KEYS * CONTEXTS if method in ("table", "subtract_known") else 0
    width = (budget - CONTROL_BYTES - ledger_bytes) // 8
    addresses = torch.rand(size, KEYS, generator=rng, device=device).argsort(-1)[
        :, : count // CONTEXTS
    ]
    addresses = torch.cat([addresses + c * KEYS for c in range(CONTEXTS)], dim=1)
    order = torch.rand(size, count, generator=rng, device=device).argsort(-1)
    addresses = addresses.gather(1, order)
    writes = torch.rand(size, count, generator=rng, device=device).argsort(-1)[
        :, : count // 2
    ]
    literals = torch.rand(size, VALUES, generator=rng, device=device).argsort(-1)
    before, changes = literals[:, :count], literals[:, count : count + count // 2]
    after = before.scatter(1, writes, changes)
    touched = torch.zeros_like(before, dtype=torch.bool).scatter_(1, writes, True)
    if method == "table":
        ledger = torch.full(
            (size, CONTEXTS * KEYS), -1, device=device, dtype=torch.int16
        )
        ledger.scatter_(1, addresses, before.short())
        ledger.scatter_(1, addresses.gather(1, writes), changes.short())
        correct = ledger.gather(1, addresses) == after
        perfect = [1.0] * size
        return dict(
            bytes=ledger_bytes + CONTROL_BYTES,
            latest=perfect,
            untouched=perfect,
            clean=float(correct.float().mean()),
            collisions=0,
        )
    keys = phase_codes((KEYS, width), rng, device)
    contexts = phase_codes((CONTEXTS, width), rng, device)
    dictionary = phase_codes((VALUES, width), rng, device)
    query = keys[addresses % KEYS]
    if method != "add_no_context":
        query = query * contexts[addresses // KEYS]
    state = dictionary.new_zeros((size, width))
    ledger = None
    erasures, old_correct, false_erase = 0, 0, 0
    if method == "subtract_known":
        ledger = torch.full(
            (size, CONTEXTS * KEYS), -1, device=device, dtype=torch.int16
        )
    write_keys = torch.cat((addresses, addresses.gather(1, writes)), dim=1)
    write_query = torch.cat(
        (query, query.gather(1, writes[..., None].expand(-1, -1, width))), dim=1
    )
    values = torch.cat((before, changes), dim=1)
    for tick, (address, effective, value) in enumerate(
        zip(write_keys.unbind(1), write_query.unbind(1), values.unbind(1))
    ):
        new = dictionary[value]
        old_wave = 0
        if ledger is not None:
            stored = ledger.gather(1, address[:, None]).squeeze(1).long()
            old_wave = dictionary[stored.clamp_min(0)] * (stored >= 0)[:, None]
            ledger.scatter_(1, address[:, None], value[:, None].short())
        elif method == "subtract":
            guessed, score = select(effective.conj() * state, dictionary)
            erase = score > threshold
            old_wave = dictionary[guessed] * erase[:, None]
            if tick < count:
                false_erase += int(erase.sum())
            else:
                truth = before.gather(1, writes[:, tick - count, None]).squeeze(1)
                erasures += int(erase.sum())
                old_correct += int((erase & (guessed == truth)).sum())
        state = replace(state, effective, new, old_wave)
    guess, _ = select(query.conj() * state[:, None], dictionary)
    correct = guess == after
    return dict(
        bytes=width * 8 + ledger_bytes + CONTROL_BYTES,
        latest=correct[touched].reshape(size, -1).float().mean(1).tolist(),
        untouched=correct[~touched].reshape(size, -1).float().mean(1).tolist(),
        clean=float(correct.float().mean()),
        collisions=(count - count // CONTEXTS if method == "add_no_context" else 0),
        false_erase=false_erase / (count * size),
        erase_rate=erasures / (count * size / 2),
        correct_erase=old_correct / (count * size / 2),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--budget", type=int, default=3984)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--loads", nargs="+", type=int, default=(32, 64, 128))
    p.add_argument(
        "--output", type=Path, default=Path("results/rebinding/context_phase.json")
    )
    args = p.parse_args()
    if any(n % CONTEXTS or not 0 < n <= 2 * VALUES // 3 for n in args.loads):
        p.error(
            "load must be divisible by four and leave space for distinct new values"
        )
    if args.samples < 1 or args.budget < CONTROL_BYTES + 2 * KEYS * CONTEXTS + 8:
        p.error(
            "use positive sample count and a budget that fits the ledger and one mode"
        )
    report = dict(
        device=args.device,
        budget=args.budget,
        samples=args.samples,
        rows=[],
        protocols=[
            "four observable contexts",
            "half of addresses rewritten",
            "known subtraction charges the previous-value ledger",
        ],
    )
    for count in args.loads:
        results = []
        for threshold in (0.14, 0.19, 0.25, 0.32):
            r = simulate(
                10111, count, args.budget, "subtract", threshold, 128, args.device
            )
            results.append((r["clean"], threshold))
        _, threshold = max(results)
        for seed in (17, 61, 91, 127, 173):
            for method in METHODS:
                result = simulate(
                    seed,
                    count,
                    args.budget,
                    method,
                    threshold,
                    args.samples,
                    args.device,
                )
                report["rows"].append(
                    dict(
                        result,
                        seed=seed,
                        pairs=count,
                        method=method,
                        threshold=threshold,
                    )
                )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report) + "\n")
        print(count, threshold, flush=True)


if __name__ == "__main__":
    main()
