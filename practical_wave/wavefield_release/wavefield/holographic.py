"""Vector-state associative memory with complex phase binding."""

import torch
from torch import nn
from torch.nn import functional as F

from .sequence_memory import VALUE


def bind(keys, value, permutations):
    """Different copies permute the key only. All copies store the same value."""
    return keys[..., permutations] * value.unsqueeze(-2)


def unbind(state, query, permutations):
    return (state * query[..., permutations].conj()).mean(dim=-2)


def cleanup(value, threshold=0.35):
    """Radial soft threshold before the fixed dictionary comparison."""
    amp = value.abs()
    floor = threshold * amp.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return value * ((amp - floor).clamp_min(0) / amp.clamp_min(1e-8))


class HolographicMemory(nn.Module):
    """The MQAR token interface with a fixed-size vector instead of an outer product."""

    def __init__(self, vocabulary, state_bytes, method, *, key_input=64):
        super().__init__()
        self.copies = 4 if "four" in method else 1
        self.denoise = method.endswith("clean")
        self.vocabulary = vocabulary
        self.width = (state_bytes - 16) // (8 * self.copies)
        if self.width < 1:
            raise ValueError("state budget leaves no room for a hologram")
        self.embedding = nn.Embedding(vocabulary, VALUE)
        self.key_embedding = nn.Embedding(vocabulary, key_input)
        self.event = nn.Linear(2 * VALUE, 1)
        nn.init.normal_(self.event.weight, std=0.07)
        nn.init.constant_(self.event.bias, 1.15)
        self.read_scale = nn.Parameter(torch.tensor(3.0))
        self.log_loss = nn.Parameter(torch.tensor(-5.0))
        rng = torch.Generator().manual_seed(torch.initial_seed() + 933)
        self.register_buffer(
            "key_map",
            torch.randn(key_input, self.width, generator=rng) / key_input**0.5,
        )
        self.register_buffer(
            "value_map", torch.randn(VALUE, self.width, generator=rng) / VALUE**0.5
        )
        self.register_buffer(
            "permutations",
            torch.stack(
                [torch.arange(self.width)]
                + [
                    torch.randperm(self.width, generator=rng)
                    for _ in range(self.copies - 1)
                ]
            ),
        )

    @property
    def state_bytes(self):
        return self.width * self.copies * 8 + 16

    def value_codes(self):
        phases = 2.4 * (self.embedding.weight @ self.value_map)
        return torch.polar(torch.ones_like(phases), phases)

    def phases(self, tokens):
        phase = 2.4 * (self.key_embedding(tokens) @ self.key_map)
        return torch.polar(torch.ones_like(phase), phase)

    def forward(
        self,
        tokens,
        state=None,
        previous=None,
        *,
        position=0,
        score_mask=None,
        mqar_packed=False,
    ):
        if previous is None:
            previous = tokens.new_zeros((len(tokens), 1))
        former = torch.cat((previous, tokens[:, :-1]), dim=1)
        index = torch.arange(tokens.shape[1], device=tokens.device) + position
        slots = torch.arange(
            (1 - position) % 2, tokens.shape[1], 2, device=tokens.device
        )
        take = former[:, slots]
        give = tokens[:, slots]
        event = (
            (take > 0) & (take < self.vocabulary // 2) & (give >= self.vocabulary // 2)
        )
        features = F.normalize(self.embedding.weight, dim=-1)
        strength = self.event(
            torch.cat((features[take], features[give]), dim=-1)
        ).sigmoid()
        dictionary = self.value_codes()
        deposits = bind(self.phases(take), dictionary[give], self.permutations)
        deposits = deposits * (strength * event[..., None]).unsqueeze(-1)
        # The expression evaluates the same exponentially weighted recurrence
        # for any query tick and leaves the ending state ready for the next block.
        log_decay = -0.08 * self.log_loss.sigmoid()
        deposited_at = index[slots] - position
        inverse = (-log_decay * (deposited_at + 1)).exp()[None, :, None, None]
        prefix = F.pad((deposits * inverse).cumsum(dim=1), (0, 0, 0, 0, 1, 0))
        if state is not None:
            prefix = prefix + state[:, None]
        reads = index[None].expand(len(tokens), -1)
        queries = tokens
        if score_mask is not None:
            reads = reads[score_mask].reshape(len(tokens), -1)
            queries = queries[score_mask].reshape(len(tokens), -1)
        batch = torch.arange(len(tokens), device=tokens.device)[:, None]
        lookup = torch.searchsorted(index[slots], reads.contiguous(), right=True)
        retrieved = (
            prefix[batch, lookup]
            * (log_decay * (reads - position + 1)).exp()[..., None, None]
        )
        recalled = unbind(retrieved, self.phases(queries), self.permutations)
        if self.denoise:
            recalled = cleanup(recalled)
        # All detectors have the same code norm.
        scores = (
            (recalled @ dictionary.conj().T).real / self.width
        ) * self.read_scale.exp().clamp(max=45)
        if score_mask is not None:
            scores = scores.flatten(0, 1)
        end = prefix[:, -1] * (log_decay * tokens.shape[1]).exp()
        return scores, end, tokens[:, -1:]
