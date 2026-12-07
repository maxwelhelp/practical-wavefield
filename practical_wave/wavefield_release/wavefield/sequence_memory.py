"""Explicit matrix-state recurrence with a block-parallel equivalent on CUDA."""

import torch
from torch import nn
from torch.nn import functional as F

VALUE = 16
CHUNK = 128
METHODS = ("delta", "gated", "ssd", "phase")


def normalize(x):
    scale = x.abs().square().sum(-1, keepdim=True).clamp_min(1e-8).sqrt()
    return x / scale


def recurrence(q, k, v, beta, decay, state=None, *, additive=False, chunk=CHUNK):
    """q,k,v are (batch,time,width); beta and decay are (batch,time,1)."""
    if state is None:
        state = k.new_zeros((len(k), k.shape[-1], v.shape[-1]))
    outputs = []
    for start in range(0, q.shape[1], chunk):
        sl = slice(start, start + chunk)
        query, key, value = q[:, sl], k[:, sl], v[:, sl]
        gate = beta[:, sl]
        drift = decay[:, sl].cumprod(dim=1)
        value = (value / drift).to(key.dtype)
        if additive:
            error = gate * value
        else:
            overlap = key.conj() @ key.transpose(-1, -2)
            lower = (gate * overlap).tril(-1)
            error = torch.linalg.solve_triangular(
                lower,
                gate * (value - key.conj() @ state),
                upper=False,
                unitriangular=True,
            )
        read = (query.conj() @ key.transpose(-1, -2)).tril() @ error
        outputs.append(drift * (query.conj() @ state + read))
        state = drift[:, -1:, :] * (state + key.transpose(-1, -2) @ error)
    return torch.cat(outputs, dim=1), state


def packed_mqar(q, k, v, beta, decay, read_mask, slots, *, additive):
    """Same recurrence with the observable even-slot zero writes removed."""
    indices = read_mask.nonzero()[:, 1].reshape(len(q), -1)
    query = q.gather(1, indices[..., None].expand(-1, -1, q.shape[-1]))
    key = k[:, slots]
    weights = beta[:, slots]
    drift = decay.cumprod(dim=1)
    rhs = weights * (v[:, slots] / drift[:, slots]).to(key.dtype)
    if not additive:
        overlap = key.conj() @ key.transpose(-1, -2)
        rhs = torch.linalg.solve_triangular(
            (weights * overlap).tril(-1), rhs, upper=False, unitriangular=True
        )
    allowed = indices[..., None] >= slots
    read = ((query.conj() @ key.transpose(-1, -2)) * allowed) @ rhs
    read = read * drift.gather(1, indices[..., None])
    state = drift[:, -1:] * (key.transpose(-1, -2) @ rhs)
    return read.flatten(0, 1), state


class SequenceMemory(nn.Module):
    """Shared token wrapper. All variants see the same local two-token geometry."""

    def __init__(self, vocabulary, state_bytes, method, *, key_input=64):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"unknown recurrence: {method}")
        self.method = method
        self.vocabulary = vocabulary
        self.width = (state_bytes - 16) // (4 * VALUE)
        self.width -= self.width % 2
        if self.width < 2:
            raise ValueError("insufficient state")
        self.embedding = nn.Embedding(vocabulary, VALUE)
        self.key_embedding = (
            nn.Embedding(vocabulary, key_input) if key_input != VALUE else None
        )
        self.key = nn.Linear(key_input, self.width, bias=False)
        self.event = nn.Linear(2 * VALUE, 2)
        nn.init.normal_(self.event.weight, std=0.07)
        with torch.no_grad():
            self.event.bias.copy_(torch.tensor((1.15, 3.5)))
        self.read_scale = nn.Parameter(torch.tensor(3.0))

    @property
    def state_bytes(self):
        # One int64 previous token and one int64 stream position.
        return self.width * VALUE * 4 + 16

    def forward(
        self,
        tokens,
        state=None,
        previous=None,
        *,
        position=0,
        score_mask=None,
        kernel=recurrence,
        mqar_packed=False,
        carrier=None,
    ):
        if previous is None:
            previous = tokens.new_zeros((len(tokens), 1))
        former = torch.cat((previous, tokens[:, :-1]), dim=1)
        x = F.normalize(self.embedding(tokens), dim=-1)
        prev = F.normalize(self.embedding(former), dim=-1)
        gate, decay = self.event(torch.cat((prev, x), dim=-1)).sigmoid().split(1, -1)
        index = torch.arange(tokens.shape[1], device=tokens.device) + position
        # Observable parity and token ranges. The prefix length and target mask are unavailable.
        eligible = (
            (index % 2 == 1)
            & (former > 0)
            & (former < self.vocabulary // 2)
            & (tokens >= self.vocabulary // 2)
        )
        beta = gate * eligible.unsqueeze(-1)
        decay = (
            1 - 0.04 * (1 - decay)
            if self.method in ("gated", "ssd")
            else torch.ones_like(decay)
        )
        if self.key_embedding is None:
            query_input, key_input = x, prev
        else:
            query_input = self.key_embedding(tokens)
            key_input = self.key_embedding(former)
        query, key = self.key(query_input), self.key(key_input)
        if self.method == "phase":
            query = torch.view_as_complex(query.reshape(*query.shape[:-1], -1, 2))
            key = torch.view_as_complex(key.reshape(*key.shape[:-1], -1, 2))
        if carrier is not None:
            if (
                self.method != "phase"
                or carrier.shape != query.shape
                or not carrier.is_complex()
            ):
                raise ValueError(
                    "carrier requires one complex phasor per phase-mode and token"
                )
            unit = carrier / carrier.abs().clamp_min(1e-8)
            query, key = query * unit, key * unit
        query, key = normalize(query), normalize(key)
        if mqar_packed:
            if state is not None or score_mask is None:
                raise ValueError(
                    "packed MQAR requires a fresh state and an equal-count read mask"
                )
            slots = torch.arange(
                (1 - position) % 2, tokens.shape[1], 2, device=tokens.device
            )
            observed, state = packed_mqar(
                query,
                key,
                x,
                beta,
                decay,
                score_mask,
                slots,
                additive=self.method == "ssd",
            )
        else:
            observed, state = kernel(
                query, key, x, beta, decay, state, additive=self.method == "ssd"
            )
            if score_mask is not None:
                observed = observed[score_mask]
        # Shared fixed interface with the learned vocabulary table.
        logits = self.read_scale.exp().clamp(max=45) * (
            observed.real @ F.normalize(self.embedding.weight, dim=-1).T
        )
        return logits, state, tokens[:, -1:]
