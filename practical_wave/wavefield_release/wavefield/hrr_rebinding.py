"""Single-vector phase memory with diagonal affine writes and causal reads."""

import torch
from torch import nn
from torch.nn import functional as F

from .holographic import HolographicMemory


def affine_prefix(log_keep, deposits, state, block=24):
    """Apply a real contraction and a complex injection per write."""
    absolute = []
    for keep, drive in zip(log_keep.split(block, 1), deposits.split(block, 1)):
        cumulative = keep.cumsum(dim=1)
        values = (
            state[:, None] + (drive * (-cumulative).exp()).cumsum(1)
        ) * cumulative.exp()
        absolute.append(values)
        state = values[:, -1]
    return torch.cat(absolute, dim=1)


class RebindingMemory(HolographicMemory):
    def __init__(self, vocabulary, budget, method, *, key_input=64):
        if method not in ("add", "delta", "decay", "diag", "sparse", "write_gate"):
            raise ValueError(f"unknown HRR update: {method}")
        super().__init__(vocabulary, budget, "one", key_input=key_input)
        self.method = method
        if method == "write_gate":
            self.forget = nn.Linear(2 * self.embedding.embedding_dim, 1)
            nn.init.constant_(self.forget.bias, -5.0)
        elif method != "add":
            nn.init.constant_(self.event.bias, -3.9)
        if method in ("diag", "decay"):
            self.radius = nn.Parameter(torch.full((self.width,), -7.0))
            if method == "diag":
                self.frequency = nn.Parameter(torch.zeros(self.width))
            else:
                self.register_buffer("frequency", torch.zeros(self.width))

    def key_codes(self, tokens):
        angle = 2.4 * (self.key_embedding(tokens) @ self.key_map)
        amplitude = torch.ones_like(angle)
        if self.method == "sparse":
            # Phase carries identity. A fixed half-density support makes correction selective.
            rank = (self.width + 1) // 2
            support = self.key_map[:, :rank].sum(dim=1).sign()
            address = (self.key_embedding(tokens) * support) @ self.key_map
            cutoff = address.topk(rank, dim=-1).values[..., -1:]
            amplitude = (address >= cutoff).to(angle.dtype)
        return torch.polar(amplitude, angle)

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
        batch, length = tokens.shape
        if previous is None:
            previous = tokens.new_zeros((batch, 1))
        former = torch.cat((previous, tokens[:, :-1]), dim=1)
        ticks = torch.arange(length, device=tokens.device)
        slots = ticks[(ticks + position) % 2 == 1]
        key, value = former[:, slots], tokens[:, slots]
        write = (
            (key > 0) & (key < self.vocabulary // 2) & (value >= self.vocabulary // 2)
        )
        if mqar_packed:
            slots = slots[None].expand(batch, -1)[write].reshape(batch, -1)
            key, value = former.gather(1, slots), tokens.gather(1, slots)
            write = torch.ones_like(key, dtype=torch.bool)
        else:
            slots = slots[None].expand(batch, -1).contiguous()
        embeddings = F.normalize(self.embedding.weight, dim=-1)
        evidence = torch.cat((embeddings[key], embeddings[value]), -1)
        beta = self.event(evidence).sigmoid() * write.unsqueeze(-1)
        if self.method not in ("add", "write_gate"):
            beta = 0.5 * beta
        dictionary = self.value_codes()
        k = self.key_codes(key)
        deposits = beta * k * dictionary[value]
        if state is None:
            state = deposits.new_zeros((batch, self.width))
        if self.method == "add":
            attenuation = (-0.08 * self.log_loss.sigmoid()).expand(self.width)
        elif self.method in ("diag", "decay"):
            attenuation = torch.complex(
                -0.01 * self.radius.sigmoid(), 0.008 * self.frequency.tanh()
            )
        else:
            attenuation = torch.zeros_like(self.key_map[0])
        if slots.shape[1]:
            intervals = torch.diff(slots, prepend=slots.new_full((batch, 1), -1))
            # Remove phase advance in a rotating frame, leaving a real contraction.
            clock = torch.arange(length + 1, device=tokens.device)
            phase = (
                (clock[:, None] * attenuation.imag).to(deposits.dtype)
                if attenuation.is_complex()
                else None
            )
            if phase is not None:
                rotation = (1j * phase).exp()
                deposits = deposits * rotation[slots + 1].conj()
            passive = intervals[..., None] * attenuation.real
            if self.method == "add":
                keep = passive
            elif self.method == "write_gate":
                keep = (
                    passive
                    + (
                        -0.5 * self.forget(evidence).sigmoid() * write[..., None]
                    ).log1p()
                )
            else:
                keep = passive + (-beta * k.abs().square()).log1p()
            history = affine_prefix(keep, deposits, state)
            if phase is not None:
                history = history * rotation[slots + 1]
        else:
            history = state[:, None, :][:, :0]
        history = torch.cat((state[:, None], history), 1)
        query_times = ticks[None].expand(batch, -1)
        queries = tokens
        if score_mask is not None:
            query_times = query_times[score_mask].reshape(batch, -1).contiguous()
            queries = queries[score_mask].reshape(batch, -1)
        indices = torch.searchsorted(
            slots.contiguous(), query_times.contiguous(), right=True
        )
        batch_index = torch.arange(batch, device=tokens.device)[:, None]
        write_times = torch.cat((slots.new_full((batch, 1), -1), slots), 1)
        ago = query_times - write_times.gather(1, indices)
        recalled = (
            history[batch_index, indices]
            * (ago[..., None] * attenuation).exp()
            * self.key_codes(queries).conj()
        )
        scores = (recalled @ dictionary.conj().T).real / self.width
        scores = scores * self.read_scale.exp().clamp(max=45)
        end = (
            history[:, -1]
            * ((length - 1 - write_times[:, -1, None]) * attenuation).exp()
        )
        return (
            scores.flatten(0, 1) if score_mask is not None else scores,
            end,
            tokens[:, -1:],
        )
