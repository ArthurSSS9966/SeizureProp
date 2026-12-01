"""Waveform models for the full-channel probability-map comparison.

The map models share the same independent one-second waveform encoder. The
single-channel arm evaluates each channel-window independently; the multichannel
arm additionally attends to other channels in the same window. Neither arm
uses onset labels, tissue labels, fixed contact identities or channel order.

The direct onset comparator is trained separately. It adds temporal processing
and produces one onset logit per supplied channel, rather than interpreting an
ictal probability as an onset probability. These are study models, not an
implementation of LiNDDA or a pretrained foundation model.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _group_count(channels: int) -> int:
    """Choose a group size that also works with small test architectures."""
    return next(groups for groups in (8, 4, 2, 1) if channels % groups == 0)


class _MultiscaleResidual(nn.Module):
    """Combine short and dilated waveform filters in one residual block."""

    def __init__(self, input_channels: int, output_channels: int,
                 stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        short_channels = output_channels // 2
        long_channels = output_channels - short_channels
        self.short = nn.Conv1d(input_channels, short_channels, 3,
                               stride=stride, padding=1, bias=False)
        self.long = nn.Conv1d(input_channels, long_channels, 7,
                              stride=stride, dilation=dilation,
                              padding=3 * dilation, bias=False)
        self.norm = nn.GroupNorm(_group_count(output_channels), output_channels)
        self.refine = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(output_channels), output_channels),
        )
        self.skip = (nn.Identity() if input_channels == output_channels and stride == 1
                     else nn.Conv1d(input_channels, output_channels, 1,
                                    stride=stride, bias=False))

    def forward(self, waveform: Tensor) -> Tensor:
        branches = torch.cat((self.short(waveform), self.long(waveform)), dim=1)
        return F.gelu(self.skip(waveform) + self.refine(self.norm(branches)))


class WaveformWindowEncoder(nn.Module):
    """Encode independent 256-Hz, one-second waveform windows.

    Group normalization is local to each window. A window's representation
    therefore does not depend on the channels, patients or other windows that
    happen to share its minibatch.
    """

    samples = 256

    def __init__(self, width: int = 64) -> None:
        super().__init__()
        if not isinstance(width, int) or isinstance(width, bool) or width < 8:
            raise ValueError("width must be an integer >= 8")
        self.width = width
        stem_channels = max(8, width // 2)
        self.stem = nn.Sequential(
            nn.Conv1d(1, stem_channels, 15, stride=2, padding=7, bias=False),
            nn.GroupNorm(_group_count(stem_channels), stem_channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            _MultiscaleResidual(stem_channels, width, stride=2),
            _MultiscaleResidual(width, 2 * width, stride=2, dilation=2),
            _MultiscaleResidual(2 * width, 2 * width, stride=2, dilation=4),
            _MultiscaleResidual(2 * width, 2 * width, dilation=2),
        )
        # GroupNorm can suppress amplitude evidence. Explicit input-scale
        # summaries preserve baseline-relative gain alongside morphology.
        self.projection = nn.Sequential(
            nn.Linear(4 * width + 3, width), nn.GELU(), nn.LayerNorm(width),
        )

    @staticmethod
    def amplitude_features(windows: Tensor) -> Tensor:
        """Return log RMS, mean absolute derivative and peak-to-peak range.

        These summaries use the supplied baseline-normalized waveform before
        any neural normalization. They retain ictal amplitude changes without
        patient identifiers or label-derived information. Low-precision inputs
        are accumulated in float32 to avoid overflow or underflow under AMP.
        """
        values = (windows.float() if windows.dtype in (torch.float16, torch.bfloat16)
                  else windows)
        log_rms = .5 * values.square().mean(dim=-1).clamp_min(1e-12).log()
        log_line_length = values.diff(dim=-1).abs().mean(dim=-1).clamp_min(1e-6).log()
        log_range = (values.amax(dim=-1) - values.amin(dim=-1)).clamp_min(1e-6).log()
        return torch.stack((log_rms, log_line_length, log_range), dim=-1)

    def forward(self, windows: Tensor) -> Tensor:
        """Return [N, width] embeddings for independent [N, 256] windows."""
        if windows.ndim != 2 or windows.shape[0] < 1 or windows.shape[1] != self.samples:
            raise ValueError("Expected nonempty [windows, 256] waveform input")
        if not windows.is_floating_point():
            raise ValueError("Waveform input must use a floating-point dtype")
        hidden = self.blocks(self.stem(windows.unsqueeze(1)))
        summary = torch.cat((hidden.mean(dim=-1), hidden.amax(dim=-1),
                             self.amplitude_features(windows)), dim=-1)
        return self.projection(summary)


class _ChannelContext(nn.Module):
    """Permutation-equivariant context at each time; arbitrary channel count."""

    def __init__(self, width: int, layers: int) -> None:
        super().__init__()
        if not isinstance(layers, int) or isinstance(layers, bool) or layers < 1:
            raise ValueError("attention_layers must be an integer >= 1")
        heads = next(heads for heads in (4, 2, 1) if width % heads == 0)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm_attention": nn.LayerNorm(width),
                "attention": nn.MultiheadAttention(
                    width, heads, dropout=0.0, batch_first=True),
                "norm_feedforward": nn.LayerNorm(width),
                "feedforward": nn.Sequential(
                    nn.Linear(width, 2 * width), nn.GELU(),
                    nn.Linear(2 * width, width)),
            }) for _ in range(layers)
        ])

    def forward(self, embeddings: Tensor) -> Tensor:
        # Each window is a separate batch: attention never sees another time.
        hidden = embeddings.transpose(0, 1)
        for layer in self.layers:
            normalized = layer["norm_attention"](hidden)
            context, _ = layer["attention"](
                normalized, normalized, normalized, need_weights=False)
            hidden = hidden + context
            hidden = hidden + layer["feedforward"](layer["norm_feedforward"](hidden))
        return hidden.transpose(0, 1)


class _WaveformModel(nn.Module):
    """Expose independent window encoding for bounded-memory drivers."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width
        self.window_encoder = WaveformWindowEncoder(width)

    def encode(self, windows: Tensor, chunk_size: int | None = 512) -> Tensor:
        """Encode [C, W, 256] into [C, W, width] without mixing windows.

        Chunking bounds each encoder invocation. During training autograd keeps
        each chunk's activations until backward, so the caller must still size
        training batches appropriately. Chunking preserves gradients and order.
        """
        if (windows.ndim != 3 or min(windows.shape[:2]) < 1
                or windows.shape[-1] != self.window_encoder.samples):
            raise ValueError("Expected nonempty [channels, windows, 256] waveform input")
        if chunk_size is not None and (
                not isinstance(chunk_size, int) or isinstance(chunk_size, bool)
                or chunk_size < 1):
            raise ValueError("chunk_size must be a positive integer or None")
        flattened = windows.reshape(-1, windows.shape[-1])
        chunk_size = len(flattened) if chunk_size is None else chunk_size
        encoded = torch.cat([
            self.window_encoder(chunk) for chunk in flattened.split(chunk_size)
        ], dim=0)
        return encoded.reshape(*windows.shape[:2], self.width)

    def _validate_embeddings(self, embeddings: Tensor) -> None:
        if (embeddings.ndim != 3 or min(embeddings.shape[:2]) < 1
                or embeddings.shape[-1] != self.width):
            raise ValueError(f"Expected nonempty [channels, windows, {self.width}] embeddings")


class IctalMapModel(_WaveformModel):
    """Return one independent binary ictal logit per channel and window.

    With ``multichannel=False``, no output depends on another channel or time
    window. With ``multichannel=True``, outputs can use other channels in the
    same window. Channel attention learns signal relationships without assuming
    that neighboring input rows are anatomically adjacent. A sigmoid applied by
    the caller converts logits to the C-by-W probability map.
    """

    def __init__(self, multichannel: bool = False, width: int = 64,
                 attention_layers: int = 2) -> None:
        super().__init__(width)
        self.multichannel = multichannel
        self.attention_layers = attention_layers
        self.channel_context = (_ChannelContext(width, attention_layers)
                                if multichannel else nn.Identity())
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def head(self, embeddings: Tensor) -> Tensor:
        """Return [C, W] logits from [C, W, width] window embeddings."""
        self._validate_embeddings(embeddings)
        return self.output(self.channel_context(embeddings)).squeeze(-1)

    def forward(self, windows: Tensor, chunk_size: int | None = 512) -> Tensor:
        """Map [channels, windows, 256] waveforms to [channels, windows] logits."""
        return self.head(self.encode(windows, chunk_size=chunk_size))

    def configuration(self) -> dict[str, Any]:
        """Return serializable architecture and input interpretation metadata."""
        return {
            "architecture": type(self).__name__, "width": self.width,
            "multichannel": self.multichannel,
            "attention_layers": self.attention_layers if self.multichannel else 0,
            "waveform_samples": self.window_encoder.samples,
            "sampling_rate_hz": 256,
            "output": "channel-by-window binary ictal logits",
            "cross_window_context": False,
            "channel_identity_or_anatomy_input": False,
            "input_scale_features": ["log_RMS", "log_mean_absolute_derivative",
                                     "log_peak_to_peak"],
        }


class DirectOnsetModel(_WaveformModel):
    """Classify onset on all channels using the observed ictal waveform sequence.

    This comparator owns its encoder and weights. It adds channel attention,
    chronological temporal convolutions and learned temporal pooling. No
    thresholded ictal map, clinical candidate selection or tissue mask is an
    input. Rolling inference must supply only the observed ictal prefix.
    """

    def __init__(self, width: int = 64, attention_layers: int = 2) -> None:
        super().__init__(width)
        self.attention_layers = attention_layers
        self.channel_context = _ChannelContext(width, attention_layers)
        self.temporal = nn.ModuleList([
            nn.Conv1d(width, width, 3, dilation=dilation)
            for dilation in (1, 2, 4)
        ])
        self.temporal_norm = nn.LayerNorm(width)
        self.pool_attention = nn.Linear(width, 1)
        self.output = nn.Sequential(
            nn.Linear(4 * width, width), nn.GELU(), nn.LayerNorm(width),
            nn.Linear(width, 1),
        )

    def head(self, embeddings: Tensor) -> Tensor:
        """Return [C] onset logits from the supplied [C, W, width] sequence."""
        self._validate_embeddings(embeddings)
        hidden = self.channel_context(embeddings).transpose(1, 2)
        for convolution in self.temporal:
            # Left padding respects chronological order and the supplied prefix.
            hidden = hidden + F.gelu(convolution(F.pad(
                hidden, (2 * convolution.dilation[0], 0))))
        hidden = self.temporal_norm(hidden.transpose(1, 2))
        weights = self.pool_attention(hidden).softmax(dim=1)
        summary = torch.cat((
            hidden[:, :min(3, hidden.shape[1])].mean(dim=1),
            hidden[:, -1], hidden.mean(dim=1),
            (weights * hidden).sum(dim=1),
        ), dim=-1)
        return self.output(summary).squeeze(-1)

    def forward(self, windows: Tensor, chunk_size: int | None = 512) -> Tensor:
        """Map [channels, observed ictal windows, 256] to [channels] logits."""
        return self.head(self.encode(windows, chunk_size=chunk_size))

    def configuration(self) -> dict[str, Any]:
        """Return serializable metadata without implying a published baseline."""
        return {
            "architecture": type(self).__name__, "width": self.width,
            "attention_layers": self.attention_layers,
            "waveform_samples": self.window_encoder.samples,
            "sampling_rate_hz": 256,
            "output": "one binary onset logit per supplied channel",
            "temporal_context": "causal convolutions and observed-prefix pooling",
            "channel_identity_or_anatomy_input": False,
            "input_scale_features": ["log_RMS", "log_mean_absolute_derivative",
                                     "log_peak_to_peak"],
            "implementation": "study comparator; not official LiNDDA",
        }


def build_ictal_map_model(name: str, width: int = 64,
                          attention_layers: int = 2) -> IctalMapModel | DirectOnsetModel:
    """Build one separately trained arm of the probability-map study."""
    if name == "single_channel":
        return IctalMapModel(False, width=width, attention_layers=attention_layers)
    if name == "multichannel":
        return IctalMapModel(True, width=width, attention_layers=attention_layers)
    if name == "direct_onset":
        return DirectOnsetModel(width=width, attention_layers=attention_layers)
    raise ValueError(f"Unknown ictal-map model: {name!r}")
