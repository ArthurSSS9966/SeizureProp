"""Label-free masked waveform adaptation of the existing window encoder.

The reconstruction decoder is used only for pretraining and is discarded before
downstream fitting. No contact identity, anatomy or seizure labels are inputs.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def block_mask(batch: int, generator: torch.Generator, samples: int = 256,
               block_samples: int = 16, fraction: float = .5) -> Tensor:
    """Draw exact-count hidden blocks on CPU with a dedicated random stream."""
    if batch < 1 or samples < 2 or block_samples < 1 or samples % block_samples:
        raise ValueError("Require nonempty windows with evenly divisible blocks")
    blocks = samples // block_samples
    hidden = int(round(blocks * fraction))
    if not 0 < fraction < 1 or not 0 < hidden < blocks:
        raise ValueError("Each window must have hidden and visible blocks")
    order = torch.rand((batch, blocks), generator=generator).argsort(dim=1)
    mask = torch.zeros((batch, blocks), dtype=torch.bool)
    mask.scatter_(1, order[:, :hidden], True)
    return mask.repeat_interleave(block_samples, dim=1)


def masked_waveform_loss(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Average hidden-sample errors equally across windows.

    Target RMS scales the loss only, never the encoder input. This prevents
    high-amplitude windows dominating reconstruction while keeping the inherited
    baseline normalization unchanged. Targets and loss scales carry no gradients.
    """
    if prediction.shape != target.shape or mask.shape != target.shape or target.ndim != 2:
        raise ValueError("Expected aligned [windows, samples] tensors")
    if mask.dtype != torch.bool or not mask.any(dim=1).all() or mask.all(dim=1).any():
        raise ValueError("Every window requires hidden and visible samples")
    target = target.detach().float()
    scale = target.square().mean(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
    error = F.smooth_l1_loss(prediction.float() / scale, target / scale, reduction="none")
    return ((error * mask).sum(dim=1) / mask.sum(dim=1)).mean()


class MaskedWaveformPretrainer(nn.Module):
    """Attach a temporary reconstruction decoder to a supplied window encoder."""

    def __init__(self, encoder: nn.Module, width: int = 64, samples: int = 256) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                     nn.Linear(2 * width, samples))

    def forward(self, waveform: Tensor, mask: Tensor) -> Tensor:
        if waveform.shape != mask.shape or mask.dtype != torch.bool:
            raise ValueError("A boolean sample mask must match the waveform")
        # All encoder branches, including amplitude summaries, see masked data.
        return self.decoder(self.encoder(waveform.masked_fill(mask, 0)))
