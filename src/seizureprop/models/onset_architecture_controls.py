"""Isolated temporal-position and local/context fusion research controls."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .end_to_end_onset import EndToEndOnset
from .onset_dynamics_ssl import add_decoders


def rotary(x: Tensor, offset_seconds: float = 0.0) -> Tensor:
    """Rotate adjacent feature pairs using elapsed seconds, not channel IDs."""
    width = x.shape[-1]
    times = torch.arange(x.shape[-2], device=x.device).float() * .5 + offset_seconds
    rates = torch.exp(torch.arange(0, width, 2, device=x.device).float()
                      * (-math.log(10000.) / width))
    angles = times[:, None] * rates
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    pairs = x.reshape(*x.shape[:-1], width // 2, 2)
    a, b = pairs.unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class RotaryTimeLayer(nn.Module):
    """Reuse all reference weights, replacing only temporal position handling.

    Explicit forward avoids the fused TransformerEncoderLayer inference path,
    which would bypass an overridden attention implementation. Channel attention
    remains the original permutation-equivariant operation.
    """

    def __init__(self, reference: nn.TransformerEncoderLayer) -> None:
        super().__init__()
        for name, module in reference.named_children():
            setattr(self, name, module)
        self.activation = reference.activation
        self.rotate = True

    def forward(self, x: Tensor, src_mask: Tensor | None = None) -> Tensor:
        z = self.norm1(x)
        batch, length, width = z.shape
        heads = self.self_attn.num_heads
        q, k, v = F.linear(z, self.self_attn.in_proj_weight,
                           self.self_attn.in_proj_bias).chunk(3, -1)
        q, k, v = [t.reshape(batch, length, heads, width // heads).transpose(1, 2)
                   for t in (q, k, v)]
        if self.rotate:
            q, k = rotary(q), rotary(k)
        # A causal mask is mandatory even when no explicit mask was supplied.
        value = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                    dropout_p=self.self_attn.dropout if self.training else 0.)
        value = value.transpose(1, 2).reshape(batch, length, width)
        value = self.self_attn.out_proj(value)
        x = x + self.dropout1(value)
        z = self.norm2(x)
        return x + self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(z)))))


class ArchitectureOnset(EndToEndOnset):
    """Reference, temporal RoPE, or scalar local/context gate; never combined."""

    def __init__(self, architecture: str) -> None:
        if architecture not in {'reference', 'time_rope', 'local_context_gate'}:
            raise ValueError(architecture)
        super().__init__(128, 4, True)
        # Match reference decoder initialization before adding any new capacity.
        add_decoders(self)
        self.architecture = architecture
        if architecture == 'time_rope':
            for block in self.blocks:
                block.time = RotaryTimeLayer(block.time)
        if architecture == 'local_context_gate':
            with torch.random.fork_rng():
                self.context_gate = nn.Linear(2 * self.width, 1)
            nn.init.zeros_(self.context_gate.weight)
            nn.init.zeros_(self.context_gate.bias)
        for name in ['identity', 'identity_gate', 'onset', 'continuity', 'replacement', 'group']:
            getattr(self, name).requires_grad_(False)
        self.last_gate_statistics: dict[str, float] = {}

    def contextualize(self, tokens: Tensor, identity: Tensor | None = None) -> Tensor:
        if identity is not None:
            raise ValueError('This external-only isolation study has no patient calibration input')
        if self.architecture == 'time_rope':
            h = torch.cat((self.cls.expand(1, tokens.shape[1], -1), tokens), 0)
            for block in self.blocks:
                h = checkpoint(block, h, use_reentrant=False) if self.training else block(h)
            return self.norm(h)
        context = super().contextualize(tokens)
        if self.architecture == 'reference':
            return context
        # Preserve a direct local signal path; no channel/time context or position
        # is added to this branch. Both branches share the reference final norm.
        local = self.norm(torch.cat((self.cls.expand(1, tokens.shape[1], -1), tokens), 0))
        gate = torch.sigmoid(self.context_gate(torch.cat((local, context), -1)))
        with torch.no_grad():
            g = gate[1:].detach().float()
            self.last_gate_statistics = dict(gate_mean=float(g.mean()),
                gate_std=float(g.std(unbiased=False)), gate_below_05=float((g < .05).float().mean()),
                gate_above_95=float((g > .95).float().mean()))
        return local + gate * (context - local)
