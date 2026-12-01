"""Independent channel experts with signal-derived baseline identity tokens.

This compact SPINT-inspired adaptation is not an implementation of SPINT.
An explicitly supplied nonictal calibration segment defines one residual signal
context vector per channel. Baseline-relative features have already removed
some amplitude information: this vector does not guarantee anatomical position
or tissue identity. No tissue labels, coordinates, fixed channel identifiers or
other task's predictions are model inputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from .channel_identity import ChannelIdentityScorer


@dataclass(frozen=True)
class ChannelTokenConfig:
    """Architecture settings shared in form, never as fitted parameters."""

    features: int = 17
    width: int = 32
    use_identity: bool = True


class _ChannelTokenExpert(nn.Module):
    """Encode ictal features with separate, explicitly provided calibration."""

    use_waveform = False

    def __init__(self, width: int = 32, use_identity: bool = True) -> None:
        super().__init__()
        self.config = ChannelTokenConfig(width=width, use_identity=use_identity)
        # Both arms instantiate exactly the same parameter shapes and consume
        # the same initialization draws; the null arm only disables identity.
        self.encoder = ChannelIdentityScorer(17, width, identity=use_identity)

    def _encode(self, features: Tensor, calibration: Tensor) -> Tensor:
        """Return channel-by-width-by-time representations without concatenation.

        The caller supplies nonictal calibration from a reserved earlier
        interval. It is never appended to the ictal temporal sequence. Its
        presence does not change the time index of any ictal prediction.
        """
        if (features.ndim != 3 or min(features.shape[:2]) < 1
                or features.shape[-1] != self.config.features):
            raise ValueError("Expected nonempty [channels, ictal frames, 17] features")
        if (calibration.ndim != 3 or calibration.shape[0] != features.shape[0]
                or calibration.shape[1] < 2
                or calibration.shape[2] != self.config.features):
            raise ValueError("Expected aligned [channels, baseline frames >= 2, 17] calibration")
        if (not features.is_floating_point() or not calibration.is_floating_point()
                or features.dtype != calibration.dtype
                or features.device != calibration.device):
            raise ValueError("Features and calibration must share floating-point dtype and device")
        if not torch.isfinite(features).all() or not torch.isfinite(calibration).all():
            raise ValueError("Features and calibration must contain finite values")
        return self.encoder.encode(features.transpose(1, 2), calibration.transpose(1, 2))

    def configuration(self) -> dict:
        """Return serializable architecture and interpretation metadata."""
        return {
            **asdict(self.config),
            "architecture": type(self).__name__,
            "implementation": "SPINT-inspired adaptation; not official SPINT",
            "identity_input": "Explicit earlier nonictal baseline-relative signal features",
            "identity_interpretation": "Residual signal context; no anatomical-position guarantee",
            "use_waveform": self.use_waveform,
        }


class TokenParticipationExpert(_ChannelTokenExpert):
    """Produce one independent binary logit per channel and ictal frame.

    Each logit sees only the completed feature frames through that time, plus
    the separate earlier nonictal calibration. Channel population attention is
    permutation equivariant. The caller retains the existing sparse clinical
    participation objective; this module adds no anatomical or auxiliary loss.
    """

    def forward(self, features: Tensor, calibration: Tensor) -> Tensor:
        """Map [C, T, 17] ictal data and [C, B, 17] baseline to [C, T]."""
        return self.encoder.localization_head(self._encode(features, calibration)).squeeze(1)


class TokenOnsetExpert(_ChannelTokenExpert):
    """Classify onset versus later participants from the supplied ictal segment.

    Early, final, mean and attention-weighted temporal summaries retain both
    early evidence and the observed seizure history. Rolling evaluation must
    slice the observed ictal prefix before calling this model. Calibration is
    only a channel identity input, not a preictal sequence for the onset head.
    This model owns its own encoder and is fitted independently of participation.
    """

    def __init__(self, width: int = 32, use_identity: bool = True) -> None:
        super().__init__(width=width, use_identity=use_identity)
        self.pool_attention = nn.Linear(width, 1)
        self.output = nn.Sequential(
            nn.Linear(4 * width, width), nn.GELU(), nn.LayerNorm(width),
            nn.Linear(width, 1),
        )

    def forward(self, features: Tensor, calibration: Tensor) -> Tensor:
        """Map [C, T, 17] observed ictal data and [C, B, 17] baseline to [C]."""
        h = self._encode(features, calibration).transpose(1, 2)
        attention = self.pool_attention(h).softmax(dim=1)
        summary = torch.cat([
            h[:, :min(3, h.shape[1])].mean(dim=1), h[:, -1],
            h.mean(dim=1), (attention * h).sum(dim=1),
        ], dim=-1)
        return self.output(summary).squeeze(-1)
