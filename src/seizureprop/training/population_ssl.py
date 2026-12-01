"""Signal-only population-consistency self-supervision and a matched control.

Adapted from Population Transformer, arXiv:2406.03044, not a reproduction:
use the study's frozen CNN embeddings, no coordinates, and pooled ensemble
readouts instead of a CLS token. Only the supplied channel-context module is
transferred downstream. Clinical labels are neither arguments nor targets.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def population_views(embeddings: Tensor, swapped: Tensor) -> tuple[Tensor, Tensor]:
    """Construct disjoint-time ensembles and same-channel time replacements.

    Args:
        embeddings: [batch, 3, channels, width], anchor, comparison, distant donor.
        swapped: [batch, channels] boolean mask identifying replacement channels.
    """
    if (embeddings.ndim != 4 or embeddings.shape[1] != 3
            or embeddings.shape[2] < 4 or embeddings.shape[2] % 2):
        raise ValueError("Expected three views and an even channel count >= 4")
    if swapped.shape != embeddings.shape[:1] + embeddings.shape[2:3] or swapped.dtype != torch.bool:
        raise ValueError("Replacement mask must align with the channel axis")
    half = embeddings.shape[2] // 2
    pair = torch.cat((embeddings[:, 0, :half], embeddings[:, 1, half:]), dim=1)
    corrupted = torch.where(swapped.unsqueeze(-1), embeddings[:, 2], embeddings[:, 0])
    return pair, corrupted


class PopulationPretrainer(nn.Module):
    """Train the same context backbone with discriminative or reconstructive loss."""

    def __init__(self, context: nn.Module, objective: str, width: int = 64) -> None:
        super().__init__()
        if objective not in {"consistency", "reconstruction"}:
            raise ValueError(objective)
        self.context = context
        self.objective = objective
        self.width = width
        # Instantiate both sets to keep initialization independent of objective.
        # Only the selected heads are optimized; none is transferred downstream.
        self.time_head = nn.Sequential(nn.Linear(width * 4, width), nn.GELU(), nn.Linear(width, 1))
        self.channel_head = nn.Linear(width, 1)
        self.decoder = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.time_head.requires_grad_(objective == "consistency")
        self.channel_head.requires_grad_(objective == "consistency")
        self.decoder.requires_grad_(objective == "reconstruction")

    def contextualize(self, x: Tensor, groups: bool) -> Tensor:
        if groups:
            # Fixed ensemble membership, identical for adjacent and remote pairs.
            # No absolute time, channel index, anatomical location or gap is input.
            marker = torch.arange(self.width, device=x.device).float().sin().to(x.dtype) * .1
            signs = torch.ones(x.shape[1], device=x.device, dtype=x.dtype)
            signs[x.shape[1] // 2:] = -1
            x = x + signs[None, :, None] * marker[None, None, :]
        return self.context(x.transpose(0, 1)).transpose(0, 1)

    def forward(self, embeddings: Tensor, adjacent: Tensor, swapped: Tensor,
                masks: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        pair, corrupted = population_views(embeddings.detach(), swapped)
        if adjacent.shape != embeddings.shape[:1] or not ((adjacent == 0) | (adjacent == 1)).all():
            raise ValueError("Expected a binary continuity label per example")
        if self.objective == "consistency":
            paired = self.contextualize(pair, True)
            a, b = paired.chunk(2, dim=1)
            a, b = a.mean(dim=1), b.mean(dim=1)
            time = self.time_head(torch.cat((a, b, (a-b).abs(), a*b), dim=-1)).squeeze(-1)
            channel = self.channel_head(self.contextualize(corrupted, False)).squeeze(-1)
            time_loss = F.binary_cross_entropy_with_logits(time.float(), adjacent.float())
            channel_loss = F.binary_cross_entropy_with_logits(channel.float(), swapped.float())
            return time_loss + channel_loss, dict(time_loss=time_loss.detach(), channel_loss=channel_loss.detach(),
                time_score=time.detach().float().sigmoid(), channel_score=channel.detach().float().sigmoid())
        if masks is None:
            raise ValueError("Reconstruction requires explicit masks")
        losses = []
        for x, mask, group in zip((pair, corrupted), masks, (True, False)):
            if mask.shape != x.shape or mask.dtype != torch.bool or not mask.any() or mask.all():
                raise ValueError("Invalid embedding mask")
            prediction = self.decoder(self.contextualize(x.masked_fill(mask, 0), group))
            # Targets are observed, possibly time-replaced embeddings. This is
            # masked reconstruction, not denoising with hidden clinical labels.
            scale = x.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
            error = F.smooth_l1_loss(prediction.float()/scale, x.float()/scale, reduction="none")
            losses.append(error[mask].mean())
        return sum(losses), dict(pair_reconstruction=losses[0].detach(), channel_reconstruction=losses[1].detach())


def embedding_masks(batch: int, channels: int, width: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """Mask exactly half of each token's coordinates; local deterministic RNG."""
    masks = []
    for _ in range(2):
        order = torch.rand(batch, channels, width, generator=generator).argsort(dim=-1)
        mask = torch.zeros(batch, channels, width, dtype=torch.bool)
        mask.scatter_(-1, order[..., :width // 2], True)
        masks.append(mask)
    return tuple(masks)
