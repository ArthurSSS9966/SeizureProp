"""Frozen-feature onset decoders for an isolated temporal-relation comparison."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .seizure_adapter import OnsetHead


def pooled_features(sequence: Tensor) -> Tensor:
    """Reproduce the earlier 896-dimensional fixed/affine MLP interface."""
    if sequence.ndim != 3 or sequence.shape[-1] != 256:
        raise ValueError("Expected channels x time x 256 frozen features")
    raw, calibrated = sequence.detach().chunk(2, dim=-1)
    parts = [torch.cat((x[:, 0], x[:, -1], x.mean(1)), -1)
             for x in (raw, calibrated)]
    return torch.cat((*parts, raw.new_zeros((len(raw), 128))), -1)


class PooledHead(OnsetHead):
    """Exact historical MLP, accepting the full sequence for a shared API."""

    def forward(self, sequence: Tensor) -> Tensor:
        return super().forward(pooled_features(sequence))


class TemporalRelationHead(nn.Module):
    """Causal temporal changes and permutation-equivariant channel relations.

    All trainable parameters belong to the supervised decoder. Frozen features
    are detached on entry. Channel attention is within the same time window;
    two left-padded dilated convolutions never read a later query window.
    """

    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.project = nn.Linear(3 * 256, width)
        self.convolutions = nn.ModuleList([
            nn.Conv1d(width, width, 3, dilation=d) for d in (1, 2)])
        self.time_norms = nn.ModuleList([nn.LayerNorm(width) for _ in (1, 2)])
        self.channel_norm = nn.LayerNorm(width)
        self.channel_attention = nn.MultiheadAttention(
            width, 4, dropout=.1, batch_first=True)
        self.dropout = nn.Dropout(.1)
        self.output = nn.Sequential(nn.Linear(3 * width, 96), nn.GELU(),
                                    nn.Dropout(.1), nn.Linear(96, 1))

    def encode_sequence(self, sequence: Tensor) -> Tensor:
        if sequence.ndim != 3 or sequence.shape[-1] != 256:
            raise ValueError("Expected channels x time x 256 frozen features")
        x = sequence.detach()
        change = torch.cat((torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]), 1)
        relative = x - x.mean(0, keepdim=True)
        h = F.gelu(self.project(torch.cat((x, change, relative), -1)))
        for conv, norm, dilation in zip(self.convolutions, self.time_norms, (1, 2)):
            z = norm(h).transpose(1, 2)
            z = conv(F.pad(z, (2 * dilation, 0))).transpose(1, 2)
            h = h + self.dropout(F.gelu(z))
        z = self.channel_norm(h).transpose(0, 1)
        z = self.channel_attention(z, z, z, need_weights=False)[0]
        return h + self.dropout(z.transpose(0, 1))

    def forward(self, sequence: Tensor) -> Tensor:
        h = self.encode_sequence(sequence)
        return self.output(torch.cat((h[:, 0], h[:, -1], h.mean(1)), -1)).squeeze(-1)


def make_head(kind: str) -> nn.Module:
    if kind == 'mlp':
        return PooledHead()
    if kind == 'temporal':
        return TemporalRelationHead()
    raise ValueError(f"Unknown head {kind}")
