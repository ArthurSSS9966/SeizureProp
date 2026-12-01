"""Separate calibration-identity and temporal-backbone onset ablations.

These are signal-only adaptations, not pretrained SPINT or Mamba seizure models.
Calibration contains no clinical targets. Its projection learns through the
downstream seizure-specific onset objective; it is not an anatomical label.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from seizureprop.models.expanded_temporal_map import ExpandedTemporalMap


class CalibrationIdentity(nn.Module):
    """Pool a variable number of frozen baseline-window representations."""

    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.window = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
        self.readout = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width))
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, baseline: Tensor) -> Tensor:
        if baseline.ndim != 3 or baseline.shape[1] == 0:
            raise ValueError("Expected [channels, calibration windows, width]")
        return self.gate.tanh() * self.readout(self.window(baseline).mean(dim=1))


class CausalTransformer(nn.Module):
    """Two independent temporal attention blocks with fixed sinusoidal time."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(2)
        ])

    def forward(self, hidden: Tensor) -> Tensor:
        length, width = hidden.shape[1:]
        positions = torch.arange(length, device=hidden.device).float()[:, None]
        rates = torch.exp(torch.arange(0, width, 2, device=hidden.device).float()
                          * (-math.log(10000.) / width))
        encoding = torch.zeros(length, width, device=hidden.device)
        encoding[:, 0::2] = torch.sin(positions * rates)
        encoding[:, 1::2] = torch.cos(positions * rates)
        hidden = hidden + encoding.to(hidden.dtype)
        mask = torch.ones(length, length, device=hidden.device, dtype=torch.bool).triu(1)
        for block in self.blocks:
            hidden = block(hidden, src_mask=mask)
        return hidden


class CausalMamba2(nn.Module):
    """Official Transformers Mamba-2 initialization and PyTorch implementation.

    No language weights or vocabulary are used. The reference implementation
    supports this Windows installation without optional fused CUDA extensions.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        from transformers import Mamba2Config, Mamba2Model

        config = Mamba2Config(
            vocab_size=1, hidden_size=width, num_hidden_layers=2, expand=2,
            num_heads=8, head_dim=2 * width // 8, state_size=16, n_groups=1,
            conv_kernel=4, chunk_size=16, use_cache=False,
            rescale_prenorm_residual=True,
        )
        self.model = Mamba2Model(config)
        # inputs_embeds bypasses the unused language lookup; remove its parameters.
        self.model.embeddings = nn.Identity()

    def forward(self, hidden: Tensor) -> Tensor:
        return self.model(inputs_embeds=hidden, use_cache=False).last_hidden_state


class EventRepresentationMap(ExpandedTemporalMap):
    """Retain the waveform encoder, channel context and prefix readout.

    Change either baseline identity or temporal backbone, never both. Baseline
    embeddings must come from a separately frozen calibration encoder, even when
    the event-waveform encoder is subsequently fine-tuned.
    """

    def __init__(self, identity: bool = False, temporal: str = "cnn") -> None:
        if temporal not in {"cnn", "transformer", "mamba2"}:
            raise ValueError("Unknown temporal backbone")
        if identity and temporal != "cnn":
            raise ValueError("These isolated ablations must not change both factors")
        super().__init__(64, 64)
        self.temporal_kind = temporal
        self.identity = CalibrationIdentity(64) if identity else None
        if temporal == "transformer":
            self.temporal = CausalTransformer(64)
        elif temporal == "mamba2":
            self.temporal = CausalMamba2(64)

    def head(self, embeddings: Tensor, baseline: Tensor | None = None) -> Tensor:
        self._validate_embeddings(embeddings)
        if self.identity is not None:
            if baseline is None or baseline.shape[0] != embeddings.shape[0] or baseline.shape[-1] != 64:
                raise ValueError("Aligned calibration embeddings are required")
            embeddings = embeddings + self.identity(baseline).unsqueeze(1)
        elif baseline is not None:
            raise ValueError("Identity-free models must not receive calibration")
        hidden = self.channel_context(embeddings)
        if self.temporal_kind == "cnn":
            hidden = hidden.transpose(1, 2)
            for convolution in self.temporal:
                hidden = hidden + F.gelu(convolution(F.pad(hidden, (2 * convolution.dilation[0], 0))))
            hidden = hidden.transpose(1, 2)
        else:
            hidden = self.temporal(hidden)
        hidden = self.temporal_norm(hidden)
        summaries = []
        for stop in range(1, hidden.shape[1] + 1):
            prefix = hidden[:, :stop]
            weights = self.pool_attention(prefix).softmax(dim=1)
            summaries.append(torch.cat((prefix[:, :min(3, stop)].mean(dim=1),
                                       prefix[:, -1], prefix.mean(dim=1),
                                       (weights * prefix).sum(dim=1)), dim=-1))
        return self.output(torch.stack(summaries, dim=1)).squeeze(-1)

    def forward(self, windows: Tensor, chunk_size: int | None = 512,
                baseline: Tensor | None = None) -> Tensor:
        return self.head(self.encode(windows, chunk_size), baseline)

    def configuration(self) -> dict:
        config = super().configuration()
        config.update(temporal_context=self.temporal_kind,
                      channel_identity_or_anatomy_input=self.identity is not None,
                      identity_source="frozen waveform encoder, unlabeled pre-event calibration" if self.identity else None,
                      identity_is_anatomical_label=False,
                      equivalent_to_direct_onset_at_each_prefix=self.identity is None and self.temporal_kind == "cnn",
                      parameters=sum(p.numel() for p in self.parameters()),
                      implementation="Controlled study adaptation, not official pretrained SPINT")
        return config
