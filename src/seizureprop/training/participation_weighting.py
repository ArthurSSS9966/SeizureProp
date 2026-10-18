"""Bounded training weights for sparsely annotated ictal participation."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from seizureprop.training.participation_expert import sparse_ictal_loss


def _known(target: Tensor) -> Tensor:
    known = torch.isfinite(target) & (target >= 0)
    if ((target[known] != 0) & (target[known] != 1)).any():
        raise ValueError("Observed participation targets must be binary")
    return known


def _weights(value: Tensor | None, logits: Tensor, name: str) -> Tensor:
    if value is None:
        return logits.new_ones((logits.shape[0], 2))
    if (value.shape != (logits.shape[0], 2) or not value.is_floating_point()
            or value.device != logits.device or value.dtype != logits.dtype
            or value.requires_grad or not torch.isfinite(value).all()):
        raise ValueError(f"{name} must be detached finite [channels, 2] weights matching logits")
    if name == "hardness":
        if ((value < 1) | (value > 2)).any():
            raise ValueError("Hardness weights must lie between one and two")
    elif ((value < 0) | (value > 1)).any():
        raise ValueError("Confidence must lie between zero and one")
    return value


def weighted_sparse_ictal_loss(
    logits: Tensor,
    onset: Tensor,
    at_ten: Tensor | None = None,
    hardness: Tensor | None = None,
    confidence: Tensor | None = None,
) -> Tensor:
    """Reweight observed snapshots without inventing dense negative labels.

    Hardness redistributes loss within each observed binary class. Confidence
    reduces the numerator, retaining the hardness-only denominator, so uniform
    timing uncertainty does not cancel. Neither weight changes the hard target.
    The original positive-only full-event max-MIL term is unchanged, and all
    available snapshot/bag terms retain equal outer weights.

    Args:
        logits: Nonempty ictal-only logits, ``[channels, frames]``.
        onset: Binary or missing per-channel onset labels.
        at_ten: Optional binary or missing labels at frame ten.
        hardness: Detached ``[channels, 2]`` weights in [1, 2], for frames 0/10.
        confidence: Detached ``[channels, 2]`` weights in [0, 1].

    Returns:
        Scalar loss; all-one weights exactly recover ``sparse_ictal_loss``.
    """
    if (logits.ndim != 2 or min(logits.shape) < 1
            or onset.shape != logits.shape[:1]):
        raise ValueError("Expected nonempty channel-time logits and channel labels")
    if at_ten is not None and at_ten.shape != onset.shape:
        raise ValueError("Ten-second target shape mismatch")
    hard = _weights(hardness, logits, "hardness")
    conf = _weights(confidence, logits, "confidence")
    if bool((hard == 1).all() & (conf == 1).all()):
        return sparse_ictal_loss(logits, onset, at_ten)
    targets = [(0, onset)]
    if at_ten is not None:
        if _known(at_ten).any() and logits.shape[1] < 11:
            raise ValueError("Observed ten-second labels require eleven frames")
        if logits.shape[1] >= 11:
            targets.append((10, at_ten))
    positive = torch.zeros_like(onset, dtype=torch.bool)
    terms: list[Tensor] = []
    for column, (frame, target) in enumerate(targets):
        known = _known(target)
        positive |= known & (target == 1)
        if not known.any():
            continue
        labels = target[known].to(logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits[known, frame], labels,
                                                reduction="none")
        weights = hard[known, column]
        reliability = conf[known, column]
        classes = []
        for label in (0, 1):
            mask = labels == label
            if mask.any():
                classes.append((bce[mask] * weights[mask] * reliability[mask]).sum()
                               / weights[mask].sum())
        terms.append(torch.stack(classes).mean())
    if positive.any():
        maximum = logits[positive].amax(dim=1)
        terms.append(F.binary_cross_entropy_with_logits(maximum, torch.ones_like(maximum)))
    if not terms:
        raise ValueError("No observed participation labels")
    return torch.stack(terms).mean()
