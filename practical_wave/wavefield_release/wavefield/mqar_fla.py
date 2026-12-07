"""Optional official FLA kernel cross-check and stock Mamba2 fallback on CUDA."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .mqar_benchmark import run
from .mqar_data import VOCAB, mqar
from .sequence_memory import VALUE, SequenceMemory


def official_delta(method):
    from fla.ops.delta_rule import fused_recurrent_delta_rule
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

    def kernel(q, k, v, beta, decay, state, **options):
        args = dict(
            q=q.unsqueeze(2).contiguous(),
            k=k.unsqueeze(2).contiguous(),
            v=v.unsqueeze(2).contiguous(),
            beta=beta.contiguous(),
            scale=1.0,
            output_final_state=True,
            initial_state=None if state is None else state.unsqueeze(1).contiguous(),
        )
        if method == "delta":
            y, state = fused_recurrent_delta_rule(**args)
        else:
            y, state = fused_recurrent_gated_delta_rule(
                g=decay.log().contiguous(), **args
            )
        return y.squeeze(2), state.squeeze(1)

    return kernel


def verify(path, device):
    rows = {}
    for name in ("delta", "gated"):
        sample = Path(path) / f"{name}_2048_17.pt"
        checkpoint = torch.load(sample, map_location="cpu", weights_only=True)
        native = SequenceMemory(
            VOCAB, checkpoint["budget"], name, key_input=checkpoint.get("key_input", 16)
        ).to(device)
        native.load_state_dict(checkpoint["weights"])
        tokens, _ = mqar(48, 32, 27017)
        kernel = official_delta(name)
        with torch.no_grad():
            x, state, _ = native(tokens.to(device))
            y, observed, _ = native(tokens.to(device), kernel=kernel)
        torch.testing.assert_close(y, x, rtol=2e-5, atol=3e-5)
        torch.testing.assert_close(observed, state, rtol=2e-5, atol=3e-5)
        rows[name] = dict(
            examples=len(tokens),
            max_logit_error=float((x - y).abs().max()),
            max_state_error=float((state - observed).abs().max()),
        )
    return rows


class NativeMamba2(nn.Module):
    """Official Mamba2 torch_forward, with native PyTorch SiLU on Pascal."""

    def __init__(self, vocabulary, budget, method, *, key_input):
        super().__init__()
        from fla.layers.mamba2 import Mamba2

        self.embedding = nn.Embedding(vocabulary, VALUE)
        slots = max(1, (budget - 4 * VALUE * 4 - 8) // (4 * (VALUE + 2 * 4)))
        self.core = Mamba2(
            hidden_size=VALUE,
            state_size=slots,
            head_dim=8,
            expand=1,
            conv_kernel=4,
            chunk_size=32,
            rmsnorm=False,
        )
        self.core.act = F.silu
        self.read_scale = nn.Parameter(torch.tensor(3.0))
        self.state_bytes = (
            4 * (VALUE * slots + self.core.conv_dim * self.core.conv_kernel_size) + 8
        )

    def forward(self, tokens, *, score_mask=None, mqar_packed=False):
        x = self.embedding(tokens)
        values, _, _ = self.core.torch_forward(x)
        if score_mask is not None:
            values = values[score_mask]
        values = F.normalize(values, dim=-1)
        return (
            self.read_scale.exp().clamp(max=45)
            * values
            @ F.normalize(self.embedding.weight, dim=-1).T,
            None,
            None,
        )

    @torch.no_grad()
    def verify_cache(self, device):
        _, conv, ssm = self.core.torch_forward(
            torch.zeros(1, 32, VALUE, device=device), use_cache=True
        )
        actual = (
            conv.numel() * conv.element_size() + ssm.numel() * ssm.element_size() + 8
        )
        if actual != self.state_bytes:
            raise ValueError(
                f"Mamba2 cache is {actual} bytes, budget counted {self.state_bytes}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("results/mqar"))
    parser.add_argument("--mamba", action="store_true")
    parser.add_argument("--steps", type=int, default=480)
    args = parser.parse_args()
    if args.mamba:

        def factory(*inputs, **options):
            model = NativeMamba2(*inputs, **options).to(args.device)
            model.verify_cache(args.device)
            return model

        settings = SimpleNamespace(
            device=args.device,
            output=args.output / "fla_mamba2",
            batch=32,
            steps=args.steps,
            key_input=16,
            train=4096,
            valid=128,
            test=512,
            methods=("fla_mamba2",),
            budgets=(1024, 2048, 4096),
            seeds=(17, 61, 91),
            checkpoints=True,
        )
        run(settings, factory)
        return
    rows = verify(args.output, args.device)
    (args.output / "fla_parity.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
