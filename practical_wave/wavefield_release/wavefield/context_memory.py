"""GPU ablations of context binding, protected writes and occupancy decay."""

import argparse
import json
from pathlib import Path

import torch

from .sequence_memory import normalize

VARIANTS = (
    "real_sign",
    "global_phase",
    "phase",
    "phase_sparse",
    "protected",
    "load_decay",
    "phase_real_read",
    "phase_sparse_real",
    "phase_dense6",
)
CONTEXTS = 4
VALUE = 8
KEY_BASE = 8


def width_for(budget, variant):
    if variant == "phase_dense6":
        return 6, 6 * 8 * VALUE
    item = 4 if variant == "real_sign" else 8
    extra = 4 if variant == "load_decay" else 0
    width = 1
    while (
        item
        * ((width + 1) * VALUE + ((width + 1) ** 2 if variant == "protected" else 0))
        + extra
        <= budget
    ):
        width += 1
    size = item * (width * VALUE + (width**2 if variant == "protected" else 0)) + extra
    return width, size


def prepare(device, seed, number, pairs):
    rng = torch.Generator(device=device).manual_seed(seed)
    indices = torch.arange(pairs, device=device).repeat(CONTEXTS)
    tags = torch.arange(CONTEXTS, device=device).repeat_interleave(pairs)
    total = len(indices)
    order = torch.rand(number, total, device=device, generator=rng).argsort(dim=-1)
    context, key = tags[order], indices[order]
    value = torch.rand(number, 256, device=device, generator=rng).argsort(dim=-1)[
        :, :total
    ]
    noise = torch.randn(number, total, device=device, generator=rng)
    return key, context, value, noise, rng


def codes(key, context, noise, width, variant, rng, noise_sd):
    device = key.device
    is_real = variant == "real_sign"
    dtype = torch.float32 if is_real else torch.complex64
    symbols = torch.randn(
        int(key.max()) + 1, KEY_BASE, device=device, dtype=dtype, generator=rng
    )
    picks = torch.randint(KEY_BASE, (width, 4), device=device, generator=rng)
    taps = torch.randn(width, 4, device=device, dtype=dtype, generator=rng)
    raw = (symbols[:, picks] * taps).sum(-1)
    support = None
    if variant.startswith("phase_sparse"):
        support = raw.abs().topk(min(6, width), dim=-1).indices
        survivors = torch.zeros_like(raw)
        survivors.scatter_(-1, support, raw.gather(-1, support))
        raw = survivors
    harmonic = torch.randint(CONTEXTS, (width,), device=device, generator=rng)
    if variant == "global_phase":
        harmonic = torch.ones_like(harmonic)
    if is_real:
        signbook = (
            torch.randint(2, (CONTEXTS, width), device=device, generator=rng) * 2 - 1
        )
        error = (noise * noise_sd).abs() > torch.pi / 4
        input_sign = 1 - 2 * error[..., None] * (harmonic % 2)
        write_c = signbook[context]
        read_c = write_c * input_sign
    else:
        steering = 2 * torch.pi / CONTEXTS * context[..., None] * harmonic
        write_c = torch.exp(1j * steering)
        read_c = torch.exp(1j * (steering + noise[..., None] * noise_sd * harmonic))
    code = normalize(raw)[key]
    active = support[key] if support is not None else None
    return code * write_c, code * read_c, active


@torch.no_grad()
def simulate(device, seed, count, pairs, budget, variant, noise_sd, *, overwrite=False):
    key_id, context, labels, noise, rng = prepare(device, seed, count, pairs)
    replacement = None
    if overwrite:
        total = labels.shape[1]
        latest = torch.rand(count, total, device=device, generator=rng).argsort(dim=1)
        replacement = latest[:, : total // 4]
        new_value = (
            labels.gather(1, replacement)
            + torch.randint(1, 256, replacement.shape, device=device, generator=rng)
        ) % 256
    width, state_bytes = width_for(budget, variant)
    shape = (count, width, VALUE)
    values = normalize(torch.randn(256, VALUE, device=device, generator=rng))
    key, query, support = codes(key_id, context, noise, width, variant, rng, noise_sd)
    state = key.new_zeros(shape)
    targets = values[labels]
    if variant == "protected":
        covariance = (
            torch.eye(width, device=device, dtype=key.dtype)[None].repeat(count, 1, 1)
            / 0.3
        )
    writing_key, writing_support = key, support
    if replacement is not None:
        writing_key = torch.cat(
            (key, torch.gather(key, 1, replacement[..., None].expand(-1, -1, width))),
            dim=1,
        )
        targets = torch.cat((targets, values[new_value]), dim=1)
        if support is not None:
            writing_support = torch.cat(
                (
                    support,
                    torch.gather(
                        support,
                        1,
                        replacement[..., None].expand(-1, -1, support.shape[-1]),
                    ),
                ),
                dim=1,
            )
    for t, (z, val) in enumerate(zip(writing_key.unbind(1), targets.unbind(1))):
        if variant == "load_decay" and t >= width:
            state *= 0.985
        if support is not None:
            ix = writing_support[:, t]
            selected = ix[..., None].expand(-1, -1, VALUE)
            compact = z.gather(1, ix)
            estimate = compact.conj()[:, None] @ state.gather(1, selected)
            if variant.endswith("_real"):
                estimate = estimate.real
            correction = val[:, None] - estimate
            state.scatter_add_(1, selected, 0.85 * compact[:, :, None] * correction)
            continue
        estimate = z.conj()[:, None, :] @ state
        if variant == "phase_real_read":
            estimate = estimate.real
        target = val[:, None, :] - estimate
        direction = z[:, :, None]
        if variant == "protected":
            direction = covariance @ direction
            lev = (z.conj()[:, None, :] @ direction).real.clamp_min(1e-8)
            updated = covariance - direction @ direction.conj().transpose(-1, -2) / (
                1 + lev
            )
            covariance = torch.where(0.3 * lev > 0.10, updated, covariance)
            direction = direction / lev
        state += 0.85 * direction * target
    if support is None:
        recalled = query.conj() @ state
    else:
        active = query.gather(2, support)
        selected = state[torch.arange(count, device=device)[:, None, None], support]
        recalled = (active.conj()[..., None] * selected).sum(dim=2)
    prediction = (recalled.real @ values.T).argmax(-1)
    if replacement is not None:
        labels = labels.scatter(1, replacement, new_value)
    correct = prediction == labels
    scores = correct.float()
    stored = {
        "accuracy": float(scores.mean()),
        "older": float(scores[:, : labels.shape[1] // 2].mean()),
        "newer": float(scores[:, labels.shape[1] // 2 :].mean()),
        "per_sequence": scores.mean(dim=-1).cpu().tolist(),
        "state_bytes": state_bytes,
        "width": width,
        "nonzero_key_modes": int(support.shape[-1]) if support is not None else width,
    }
    if replacement is not None:
        changed = torch.zeros_like(correct).scatter_(1, replacement, True)
        stored["rewritten_accuracy"] = float(scores[changed].mean())
        stored["untouched_accuracy"] = float(scores[~changed].mean())
    return stored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("results/mqar"))
    parser.add_argument("--episodes", type=int, default=96)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("select a CUDA device")
    torch.cuda.set_device(device)
    args.output.mkdir(parents=True, exist_ok=True)
    measurements = []
    for budget in (1024, 2048, 4096):
        for pairs in (8, 16, 32, 64):
            for variant in VARIANTS:
                for seed in (17, 61, 91):
                    for noise in (0.0, 0.12):
                        row = simulate(
                            device,
                            seed,
                            args.episodes,
                            pairs,
                            budget,
                            variant,
                            noise,
                            overwrite=args.overwrite,
                        )
                        measurements.append(
                            dict(
                                seed=seed,
                                budget=budget,
                                pairs=pairs * CONTEXTS,
                                variant=variant,
                                noise=noise,
                                **row,
                            )
                        )
            print(budget, pairs * CONTEXTS, flush=True)
    (args.output / ("overwrite.json" if args.overwrite else "context.json")).write_text(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(device),
                episodes_per_seed=args.episodes,
                rows=measurements,
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
