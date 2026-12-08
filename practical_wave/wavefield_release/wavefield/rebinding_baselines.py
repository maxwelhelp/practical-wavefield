"""Recurrent updates for matrix-state rebindings in the shared token interface."""

import torch
from torch import nn
from torch.nn import functional as F

from .sequence_memory import VALUE, SequenceMemory, normalize


def asymmetric_reads(query, key, erase, value, decay, selected, slots, *, block=48):
    """Chunked Gated Delta Rule-2: S <- (I - k e^T) D S + k v^T."""
    batch = torch.arange(len(query), device=query.device)[:, None]
    drain = key.new_zeros((len(key), key.shape[-1], value.shape[-1]))
    prefix = decay.log().cumsum(1)
    time = selected.nonzero()[:, 1].reshape(len(key), -1)
    # A short prefix is enough for each local triangular solve. Across chunks
    # the state is already expressed in the time frame of the preceding block.
    readouts = []
    for start in range(0, query.shape[1], block):
        end = min(query.shape[1], start + block)
        kept = slots[(slots >= start) & (slots < end)]
        origin = prefix[:, start - 1 : start] if start else 0
        log_drift = prefix[:, start:end] - origin
        d = log_drift[:, kept - start].exp()
        inputs = key[:, kept] / d
        probes = erase[:, kept] * d
        overlap = probes @ inputs.transpose(-1, -2)
        residual = torch.linalg.solve_triangular(
            overlap.tril(-1),
            value[:, kept] - probes @ drain,
            upper=False,
            unitriangular=True,
        )
        here = time.clamp(start, end - 1) - start
        q = query[batch, here + start] * log_drift[batch, here].exp()
        prior = q @ drain
        from_block = (q @ inputs.transpose(-1, -2)) * (time[..., None] >= kept)
        on_block = (time >= start) & (time < end)
        readouts.append((prior + from_block @ residual) * on_block[..., None])
        drain = log_drift[:, -1:].exp().transpose(1, 2) * (
            drain + inputs.transpose(-1, -2) @ residual
        )
    return torch.stack(readouts).sum(0)


class Gated2Memory(SequenceMemory):
    """Gated Delta Rule-2 in the same embedding and write-slot interface as GDN."""

    def __init__(self, vocabulary, budget, method, *, key_input=64):
        super().__init__(vocabulary, budget, "gated", key_input=key_input)
        self.event = nn.Linear(2 * VALUE, 2 * self.width + VALUE)
        nn.init.normal_(self.event.weight, std=0.07)
        with torch.no_grad():
            self.event.bias[: self.width].fill_(1.15)
            self.event.bias[self.width : 2 * self.width].fill_(3.5)
            self.event.bias[2 * self.width :].fill_(1.15)

    def forward(self, tokens, *, score_mask, mqar_packed=False):
        prev = F.pad(tokens[:, :-1], (1, 0))
        features = F.normalize(self.embedding.weight, dim=-1)
        x, former = features[tokens], features[prev]
        erase, decay, write = (
            self.event(torch.cat((former, x), -1))
            .sigmoid()
            .split((self.width, self.width, VALUE), dim=-1)
        )
        allowed = (
            (prev > 0)
            & (prev < self.vocabulary // 2)
            & (tokens >= self.vocabulary // 2)
        )
        mask = allowed.unsqueeze(-1)
        key = normalize(self.key(self.key_embedding(prev)))
        query = normalize(self.key(self.key_embedding(tokens)))
        y = asymmetric_reads(
            query,
            key,
            key * erase * mask,
            x * write * mask,
            1 - 0.04 * (1 - decay),
            score_mask,
            torch.arange(1, tokens.shape[1], 2, device=tokens.device),
        )
        return (
            self.read_scale.exp().clamp(max=45) * (y.flatten(0, 1) @ features.T),
            None,
            None,
        )


def isotropic_gain(decay, variance, noise, allowed, width):
    """Isotropic KDN eqs. 52, 54, 56, using parallel scalar Möbius composition."""
    a = decay.square()
    precision = allowed / (width * noise)
    matrix = torch.cat((a, variance, a * precision, 1 + variance * precision), -1)
    matrix = matrix.unflatten(-1, (2, 2))
    stride = 1
    while stride < decay.shape[1]:
        product = matrix[:, stride:] @ matrix[:, :-stride]
        product = product / product.sum((-1, -2), keepdim=True)
        matrix = torch.cat((matrix[:, :stride], product), 1)
        stride *= 2
    totals = matrix.sum(-1)
    posterior = totals[..., :1] / totals[..., 1:]
    predicted = a * F.pad(posterior[:, :-1], (0, 0, 1, 0), value=1) + variance
    return allowed * predicted / (noise + predicted)


class IsotropicKDN(SequenceMemory):
    """Scalar-decay isotropic KDN in the shared token wrapper."""

    def __init__(self, vocabulary, budget, method, *, key_input=64):
        super().__init__(vocabulary, budget - 4, "gated", key_input=key_input)
        self.event = nn.Linear(2 * VALUE, 3)
        nn.init.normal_(self.event.weight, std=0.07)
        with torch.no_grad():
            self.event.bias.copy_(torch.tensor((3.5, -5.0, -1.8)))

    @property
    def state_bytes(self):
        return super().state_bytes + 4

    def forward(self, tokens, *, score_mask, mqar_packed=False):
        from .sequence_memory import packed_mqar

        prev = F.pad(tokens[:, :-1], (1, 0))
        features = F.normalize(self.embedding.weight, dim=-1)
        x, former = features[tokens], features[prev]
        d, process, observation = self.event(torch.cat((former, x), -1)).split(1, -1)
        decay = 1 - 0.04 * (1 - d.sigmoid())
        slots = torch.arange(1, tokens.shape[1], 2, device=tokens.device)
        permitted = (
            (prev > 0)
            & (prev < self.vocabulary // 2)
            & (tokens >= self.vocabulary // 2)
        )
        permitted = permitted & (
            torch.arange(tokens.shape[1], device=tokens.device) % 2 == 1
        )
        gate = isotropic_gain(
            decay,
            F.softplus(process),
            1e-4 + F.softplus(observation),
            permitted[..., None].to(x.dtype),
            self.width,
        )
        key = normalize(self.key(self.key_embedding(prev)))
        query = normalize(self.key(self.key_embedding(tokens)))
        y, _ = packed_mqar(
            query, key, x, gate, decay, score_mask, slots, additive=False
        )
        return self.read_scale.exp().clamp(max=45) * (y @ features.T), None, None


class RidgeMemory(SequenceMemory):
    """Exact ridge-regression Mesa-style read on a post-write query segment."""

    def __init__(self, vocabulary, budget, method, *, key_input=64):
        rows = max(
            i
            for i in range(1, budget // (4 * VALUE))
            if 16 + 4 * (i * i + i * VALUE) <= budget
        )
        super().__init__(
            vocabulary, 16 + VALUE * 4 * (rows + rows % 2), "gated", key_input=key_input
        )
        self.width = rows
        self.key = nn.Linear(key_input, rows, bias=False)
        self.event = nn.Linear(2 * VALUE, 2)
        nn.init.normal_(self.event.weight, std=0.07)
        with torch.no_grad():
            self.event.bias.copy_(torch.tensor((3.5, 1.15)))
        self.ridge = nn.Parameter(torch.tensor(-3.0))

    @property
    def state_bytes(self):
        return 16 + 4 * self.width * (self.width + VALUE)

    def forward(self, tokens, *, score_mask, mqar_packed=False):
        prev = F.pad(tokens[:, :-1], (1, 0))
        features = F.normalize(self.embedding.weight, dim=-1)
        x, former = features[tokens], features[prev]
        decay, write = self.event(torch.cat((former, x), -1)).sigmoid().split(1, -1)
        clock = torch.arange(tokens.shape[1], device=tokens.device)
        allowed = (
            (prev > 0)
            & (prev < self.vocabulary // 2)
            & (tokens >= self.vocabulary // 2)
        )
        allowed = allowed & (clock % 2 == 1)
        # All scored queries in this protocol come after the final observed write.
        last_write = torch.where(allowed, clock, 0).amax(1, keepdim=True)
        prefix = (1 - 0.04 * (1 - decay.squeeze(-1))).log().cumsum(1)
        remaining = (prefix.gather(1, last_write) - prefix).clamp_max(0)
        weight = write * remaining.exp().unsqueeze(-1) * allowed[..., None]
        key = normalize(self.key(self.key_embedding(prev)))
        weighted = (key * weight).transpose(1, 2)
        gram = weighted @ key
        prior = torch.eye(self.width, device=tokens.device) * (
            1e-4 + F.softplus(self.ridge)
        )
        matrix = torch.linalg.solve(gram + prior, weighted @ x)
        query = normalize(self.key(self.key_embedding(tokens[score_mask])))
        y = (query.view(len(key), -1, self.width) @ matrix).flatten(0, 1)
        return self.read_scale.exp().clamp(max=45) * (y @ features.T), None, None
