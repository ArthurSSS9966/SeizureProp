"""Independent ictal-only onset classification among seizure channels.

This small CNN/attention model is a task-specific baseline, not an implementation
of a published foundation model. Channel order and channel identifiers are not
inputs. Every inference call receives only the seizure history available then.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class OnsetExpert(nn.Module):
    """Distinguish onset from later participants using the supplied ictal history.

    Shared temporal convolutions summarize each channel; channel attention then
    compares those summaries. Relative time starts at zero in the supplied
    segment. Optional waveform patches supply morphology alongside features.

    Args:
        use_waveform: Encode each aligned raw waveform patch with a small CNN.
        width: Hidden size, at least four.
        input_dim: Number of baseline-normalized signal features per patch.
    """

    def __init__(self, use_waveform: bool = False, width: int = 32,
                 input_dim: int = 17) -> None:
        super().__init__()
        if width < 4 or input_dim < 1:
            raise ValueError("Positive input size and width >= 4 required")
        self.use_waveform = use_waveform
        self.width = width
        self.input_dim = input_dim
        self.feature_encoder = nn.Sequential(
            nn.Linear(input_dim, width), nn.GELU(), nn.LayerNorm(width))
        self.wave_encoder = nn.Sequential(
            nn.Conv1d(1, width // 2, 9, stride=4, padding=4), nn.GELU(),
            nn.Conv1d(width // 2, width, 7, stride=4, padding=3), nn.GELU(),
            nn.AdaptiveAvgPool1d(1)) if use_waveform else None
        self.temporal = nn.ModuleList([
            nn.Conv1d(width, width, 3, dilation=d) for d in (1, 2, 4)])
        self.temporal_norm = nn.LayerNorm(width)
        self.pool_attention = nn.Linear(width, 1)
        self.summary = nn.Sequential(nn.Linear(4 * width, width), nn.GELU(),
                                     nn.LayerNorm(width))
        heads = 4 if width % 4 == 0 else (2 if width % 2 == 0 else 1)
        self.channel_attention = nn.MultiheadAttention(
            width, heads, dropout=0.0, batch_first=True)
        self.channel_norm = nn.LayerNorm(width)
        self.output = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(),
                                    nn.Linear(width, 1))

    def _relative_position(self, frames: int, reference: Tensor) -> Tensor:
        """Encode elapsed patch index without file time or clinical metadata."""
        t = torch.arange(frames, dtype=reference.dtype,
                         device=reference.device).unsqueeze(1)
        frequency = torch.exp(
            -math.log(10000.0) * torch.arange(
                0, self.width, 2, dtype=reference.dtype,
                device=reference.device) / self.width)
        position = reference.new_zeros(frames, self.width)
        position[:, 0::2] = torch.sin(t * frequency)
        position[:, 1::2] = torch.cos(t * frequency[:self.width // 2])
        return position

    def forward(self, features: Tensor, wave: Tensor | None = None) -> Tensor:
        """Return one onset logit per candidate channel.

        Args:
            features: [channels, observed ictal patches, input_dim].
            wave: Optional aligned [channels, observed patches, 256] waveform.

        A caller evaluating a rolling prefix must slice both inputs before this
        call. No padding or access to unobserved future patches is performed.
        """
        if (features.ndim != 3 or min(features.shape[:2]) < 1
                or features.shape[-1] != self.input_dim):
            raise ValueError("Expected nonempty channels by frames by features")
        h = self.feature_encoder(features)
        if self.wave_encoder is not None:
            if wave is None or wave.shape != (*features.shape[:2], 256):
                raise ValueError("Aligned 256-sample waveform patches required")
            encoded = self.wave_encoder(wave.reshape(-1, 1, 256)).squeeze(-1)
            h = h + encoded.reshape(*features.shape[:2], self.width)
        h = h + self._relative_position(h.shape[1], h).unsqueeze(0)
        temporal = h.transpose(1, 2)
        for convolution in self.temporal:
            left = 2 * convolution.dilation[0]
            temporal = temporal + F.gelu(convolution(F.pad(temporal, (left, 0))))
        h = self.temporal_norm(temporal.transpose(1, 2))
        attention = self.pool_attention(h).softmax(dim=1)
        # Fixed-size summaries retain early evidence when a full seizure is long.
        pooled = torch.cat([h[:, :min(3, h.shape[1])].mean(1), h[:, -1],
                            h.mean(1), (attention * h).sum(1)], dim=-1)
        summary = self.summary(pooled)
        context, _ = self.channel_attention(
            summary.unsqueeze(0), summary.unsqueeze(0), summary.unsqueeze(0),
            need_weights=False)
        context = self.channel_norm(summary + context.squeeze(0))
        return self.output(torch.cat([summary, context], dim=-1)).squeeze(-1)
