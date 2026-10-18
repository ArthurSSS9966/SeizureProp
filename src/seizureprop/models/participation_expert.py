"""Causal, channel-equivariant seizure-participation experts."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _WaveformPatchEncoder(nn.Module):
    """Encode each channel's waveform patch without mixing temporal frames."""

    def __init__(self, width: int, chunk_size: int) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        branch_width = max(4, width // 4)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, branch_width, kernel, stride=8,
                          padding=kernel // 2),
                nn.GELU(),
                nn.Conv1d(branch_width, branch_width, 3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
            )
            for kernel in (7, 15, 31)
        ])
        self.project = nn.Linear(3 * branch_width, width)

    def forward(self, wave: Tensor) -> Tensor:
        channels, frames, samples = wave.shape
        patches = wave.reshape(channels * frames, 1, samples)
        encoded = []
        # Bound convolution workspace without changing independent patch inputs.
        for chunk in patches.split(self.chunk_size):
            scales = torch.cat([branch(chunk).squeeze(-1)
                                for branch in self.branches], dim=-1)
            encoded.append(self.project(scales))
        return torch.cat(encoded, dim=0).reshape(channels, frames, -1)


class ParticipationExpert(nn.Module):
    """Predict seizure participation per channel and completed temporal frame.

    Features have shape ``[channels, frames, 17]``. The optional waveform input
    has shape ``[channels, frames, 256]`` and represents one completed patch per
    frame. Channel context is a symmetric mean, so channel order is immaterial.
    Left-padded dilated convolutions give a 31-frame receptive field without
    observing future frames. No baseline, anatomy or patient identity is input.

    Args:
        use_waveform: Also encode raw waveform patches with a multiscale CNN.
        width: Hidden embedding dimension, at least four.
        wave_chunk_size: Maximum waveform patches per convolution call.
    """

    def __init__(self, use_waveform: bool = False, width: int = 32,
                 wave_chunk_size: int = 2048) -> None:
        super().__init__()
        if not isinstance(width, int) or width < 4:
            raise ValueError("Width must be an integer of at least four")
        if (not isinstance(wave_chunk_size, int) or isinstance(wave_chunk_size, bool)
                or wave_chunk_size < 1):
            raise ValueError("wave_chunk_size must be a positive integer")
        self.use_waveform = use_waveform
        self.feature_encoder = nn.Sequential(nn.Linear(17, width), nn.GELU())
        self.waveform_encoder = (_WaveformPatchEncoder(width, wave_chunk_size)
                                 if use_waveform else None)
        self.input_mix = (nn.Linear(2 * width, width)
                          if use_waveform else nn.Identity())
        self.channel_mix = nn.Sequential(nn.Linear(2 * width, width), nn.GELU())
        self.temporal = nn.ModuleList([
            nn.Conv1d(width, width, 3, dilation=dilation)
            for dilation in (1, 2, 4, 8)
        ])
        self.normalization = nn.ModuleList([nn.LayerNorm(width) for _ in self.temporal])
        self.output = nn.Linear(width, 1)

    def forward(self, features: Tensor, wave: Tensor | None = None) -> Tensor:
        """Return channel-time logits with no channel or temporal pooling."""
        if (features.ndim != 3 or features.shape[-1] != 17
                or min(features.shape[:2]) < 1):
            raise ValueError("Expected nonempty [channels, frames, 17] features")
        if not features.is_floating_point() or not torch.isfinite(features).all():
            raise ValueError("Features must contain finite floating-point values")
        h = self.feature_encoder(features)
        if self.waveform_encoder is not None:
            if wave is None or wave.shape != (*features.shape[:2], 256):
                raise ValueError("Aligned [channels, frames, 256] waveforms required")
            if (not wave.is_floating_point() or not torch.isfinite(wave).all()
                    or wave.device != features.device or wave.dtype != features.dtype):
                raise ValueError("Waveforms must be finite and match feature device/dtype")
            h = self.input_mix(torch.cat([h, self.waveform_encoder(wave)], dim=-1))
        elif wave is not None:
            raise ValueError("Waveforms provided to a feature-only ParticipationExpert")
        context = h.mean(dim=0, keepdim=True).expand_as(h)
        h = self.channel_mix(torch.cat([h, context], dim=-1))
        for layer, normalization in zip(self.temporal, self.normalization):
            causal = layer(F.pad(h.transpose(1, 2), (2 * layer.dilation[0], 0)))
            h = normalization(h + F.gelu(causal.transpose(1, 2)))
        return self.output(h).squeeze(-1)
