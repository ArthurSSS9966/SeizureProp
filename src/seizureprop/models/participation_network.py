"""Participation models with optional causal network context."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from seizureprop.models.participation_expert import ParticipationExpert


class NetworkParticipationExpert(ParticipationExpert):
    """Add masked network descriptors or same-time channel attention.

    The signal backbone is initialized before any new parameters, preserving
    the original backbone initialization under a shared random seed. With mean
    context and no network input, inference delegates to the original model.

    Network input has shape ``[channels, frames, 19]``: eighteen node descriptors
    followed by a binary availability indicator. Descriptors must be computed
    using signal available at the current frame. Unavailable descriptors are
    ignored before projection, including nonfinite placeholder values. No
    baseline, future samples, clinical labels or channel identities are input.

    Args:
        use_waveform: Retain the original optional waveform patch encoder.
        width: Shared embedding dimension, at least four.
        wave_chunk_size: Maximum waveform patches per convolution call.
        context: Symmetric channel mean or attention over channels at each time.
    """

    def __init__(self, use_waveform: bool = False, width: int = 32,
                 wave_chunk_size: int = 2048, context: str = "mean") -> None:
        if context not in ("mean", "attention"):
            raise ValueError("Context must be 'mean' or 'attention'")
        super().__init__(use_waveform, width, wave_chunk_size)
        self.context = context
        # Add parameters only after the complete original backbone is created.
        self.network_adapter = nn.Linear(18, width, bias=False)
        heads = 4 if width % 4 == 0 else 2 if width % 2 == 0 else 1
        self.channel_attention = (nn.MultiheadAttention(width, heads, dropout=0.0,
                                                       batch_first=True)
                                  if context == "attention" else None)

    def _signal_embedding(self, features: Tensor, wave: Tensor | None) -> Tensor:
        """Apply the original frame encoders without mixing temporal frames."""
        if (features.ndim != 3 or features.shape[-1] != 17
                or min(features.shape[:2]) < 1):
            raise ValueError("Expected nonempty [channels, frames, 17] features")
        if not features.is_floating_point() or not torch.isfinite(features).all():
            raise ValueError("Features must contain finite floating-point values")
        hidden = self.feature_encoder(features)
        if self.waveform_encoder is not None:
            if wave is None or wave.shape != (*features.shape[:2], 256):
                raise ValueError("Aligned [channels, frames, 256] waveforms required")
            if (not wave.is_floating_point() or not torch.isfinite(wave).all()
                    or wave.device != features.device or wave.dtype != features.dtype):
                raise ValueError("Waveforms must be finite and match feature device/dtype")
            hidden = self.input_mix(torch.cat([hidden, self.waveform_encoder(wave)], dim=-1))
        elif wave is not None:
            raise ValueError("Waveforms provided to a feature-only participation model")
        return hidden

    def _network_embedding(self, network: Tensor, features: Tensor) -> Tensor:
        """Project only explicitly available descriptors, with no bias fallback."""
        if network.shape != (*features.shape[:2], 19):
            raise ValueError("Expected aligned [channels, frames, 19] network input")
        if (not network.is_floating_point() or network.device != features.device
                or network.dtype != features.dtype):
            raise ValueError("Network input must match feature device and floating dtype")
        availability = network[..., -1:]
        if (not torch.isfinite(availability).all()
                or ((availability != 0) & (availability != 1)).any()):
            raise ValueError("Network availability must be finite binary values")
        available = availability.bool()
        descriptors = network[..., :18]
        if not torch.isfinite(descriptors[available.squeeze(-1)]).all():
            raise ValueError("Available network descriptors must be finite")
        masked = torch.where(available, descriptors, torch.zeros_like(descriptors))
        return self.network_adapter(masked) * availability

    def forward(self, features: Tensor, wave: Tensor | None = None,
                network: Tensor | None = None) -> Tensor:
        """Return channel-time logits without attending across time."""
        if self.context == "mean" and network is None:
            return super().forward(features, wave)
        hidden = self._signal_embedding(features, wave)
        if network is not None:
            hidden = hidden + self._network_embedding(network, features)
        if self.channel_attention is None:
            context = hidden.mean(dim=0, keepdim=True).expand_as(hidden)
        else:
            # Time is the batch axis; each attention sequence contains channels.
            by_time = hidden.transpose(0, 1)
            context, _ = self.channel_attention(by_time, by_time, by_time,
                                                need_weights=False)
            context = context.transpose(0, 1)
        hidden = self.channel_mix(torch.cat([hidden, context], dim=-1))
        for layer, normalization in zip(self.temporal, self.normalization):
            causal = layer(F.pad(hidden.transpose(1, 2), (2 * layer.dilation[0], 0)))
            hidden = normalization(hidden + F.gelu(causal.transpose(1, 2)))
        return self.output(hidden).squeeze(-1)
