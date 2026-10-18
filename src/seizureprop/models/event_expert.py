"""Causal event detection from a variable number of sEEG channels."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _PatchWaveEncoder(nn.Module):
    """Encode each one-second waveform independently at three time scales."""

    def __init__(self, width: int, chunk_size: int) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        branch_width = max(4, width // 4)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, branch_width, kernel, stride=4, padding=kernel // 2),
                nn.GELU(),
                nn.Conv1d(branch_width, branch_width, 5, stride=4, padding=2),
                nn.GELU(),
            )
            for kernel in (3, 9, 25)
        ])
        self.project = nn.Sequential(
            nn.Linear(6 * branch_width, width), nn.LayerNorm(width), nn.GELU()
        )

    def forward(self, waveform: Tensor) -> Tensor:
        shape = waveform.shape[:2]
        patches = waveform.reshape(-1, 1, 256)
        encoded = []
        # Bound convolution workspace for recordings with many channels/frames.
        # Chunks never mix patches; they do not alter the receptive field.
        for chunk in patches.split(self.chunk_size):
            scales = []
            for branch in self.branches:
                h = branch(chunk)
                scales.extend((h.mean(dim=-1), h.amax(dim=-1)))
            encoded.append(self.project(torch.cat(scales, dim=-1)))
        return torch.cat(encoded, dim=0).reshape(*shape, -1)


class _CausalResidual(nn.Module):
    def __init__(self, width: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = 2 * dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)
        self.norm = nn.LayerNorm(width)

    def forward(self, sequence: Tensor) -> Tensor:
        h = self.conv(F.pad(sequence, (self.left_padding, 0)))
        # Normalize features within each frame; never normalize across time.
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        return sequence + F.gelu(h)


class EventExpert(nn.Module):
    """Independent ictal event expert with a 15-frame causal receptive field.

    Args:
        use_waveform: Add learned features from normalized 256-sample patches.
        width: Hidden feature width, at least four.
        wave_chunk_size: Maximum waveform patches per convolution call.

    Inputs are features ``[channels, frames, 17]`` and, when enabled,
    waveform ``[channels, frames, 256]``. Output is ``[frames]`` logits.
    A frame prediction is available at that one-second patch's endpoint.
    Learned attention and maximum pooling aggregate focal channel evidence
    without relying on channel order or a fixed electrode count. Dilated
    residual convolutions then integrate only current and preceding frames.
    This uses general multiscale/dilated CNN ideas; it is not a reproduction
    of an external detector or a pretrained foundation model.
    """

    def __init__(self, use_waveform: bool = False, width: int = 32,
                 wave_chunk_size: int = 2048) -> None:
        super().__init__()
        if not isinstance(width, int) or width < 4:
            raise ValueError("width must be an integer of at least four")
        if (not isinstance(wave_chunk_size, int) or isinstance(wave_chunk_size, bool)
                or wave_chunk_size < 1):
            raise ValueError("wave_chunk_size must be a positive integer")
        self.use_waveform = use_waveform
        self.feature_encoder = nn.Sequential(
            nn.Linear(17, width), nn.LayerNorm(width), nn.GELU()
        )
        self.wave_encoder = _PatchWaveEncoder(width, wave_chunk_size) if use_waveform else None
        self.fusion = nn.Sequential(
            nn.Linear(width * (2 if use_waveform else 1), width), nn.GELU()
        )
        self.attention = nn.Linear(width, 1)
        self.aggregate = nn.Sequential(
            nn.Linear(2 * width, width), nn.LayerNorm(width), nn.GELU()
        )
        self.temporal = nn.Sequential(*[
            _CausalResidual(width, dilation) for dilation in (1, 2, 4)
        ])
        self.output = nn.Linear(width, 1)

    def forward(self, features: Tensor, waveform: Tensor | None = None) -> Tensor:
        """Return one event logit per frame without accessing future patches."""
        if (features.ndim != 3 or min(features.shape[:2]) < 1
                or features.shape[-1] != 17):
            raise ValueError("features must have nonempty shape [channels, frames, 17]")
        if not features.is_floating_point() or not torch.isfinite(features).all():
            raise ValueError("features must contain finite floating-point values")
        h = self.feature_encoder(features)
        if self.wave_encoder is not None:
            if waveform is None or waveform.shape != (*features.shape[:2], 256):
                raise ValueError("Aligned waveform shape [channels, frames, 256] required")
            if (not waveform.is_floating_point() or not torch.isfinite(waveform).all()
                    or waveform.device != features.device
                    or waveform.dtype != features.dtype):
                raise ValueError("waveform must be finite and match feature device/dtype")
            h = torch.cat((h, self.wave_encoder(waveform)), dim=-1)
        elif waveform is not None:
            raise ValueError("waveform provided to a feature-only EventExpert")
        h = self.fusion(h)
        weights = self.attention(h).softmax(dim=0)
        pooled = torch.cat(((weights * h).sum(dim=0), h.amax(dim=0)), dim=-1)
        sequence = self.aggregate(pooled).transpose(0, 1).unsqueeze(0)
        sequence = self.temporal(sequence).squeeze(0).transpose(0, 1)
        return self.output(sequence).squeeze(-1)
