"""Sparse, clinically timed supervision for ictal participation models."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def _known_binary(target: Tensor) -> Tensor:
    """Validate observed targets; NaN, infinities and negatives are missing."""
    known = torch.isfinite(target) & (target >= 0)
    if ((target[known] != 0) & (target[known] != 1)).any():
        raise ValueError("Observed participation labels must be binary")
    return known


def _snapshot_loss(logits: Tensor, target: Tensor, known: Tensor) -> Tensor | None:
    """Balance observed classes after excluding unknown labels from BCE."""
    if not known.any():
        return None
    y = target[known].to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits[known], y, reduction="none")
    return torch.stack([bce[y == label].mean() for label in (0, 1)
                        if (y == label).any()]).mean()


def sparse_ictal_loss(logits: Tensor, onset: Tensor,
                     at_ten: Tensor | None = None) -> Tensor:
    """Use onset/ten-second snapshots and positive-only whole-event bags.

    ``logits`` starts at clinical onset and contains complete one-second frames.
    The onset snapshot covers ``[0, 1)`` seconds and supervises frame zero; the
    ten-second snapshot covers ``[10, 11)`` and supervises frame ten. Each
    snapshot balances its observed positive and negative
    classes. A channel positive at either annotation must have at least one
    ictal positive frame (max-pool multiple-instance learning). The available
    snapshot and bag terms receive equal weight.

    Missing labels (negative values, NaN, infinities) are excluded before BCE.
    Snapshot negatives never become whole-event negatives: activity at every
    other time remains unknown. This loss does not supply propagation paths or
    invented dense channel-time ground truth.

    Args:
        logits: Ictal-only logits of shape ``[channels, frames]``.
        onset: Binary channel participation at onset, or missing labels.
        at_ten: Binary participation at ten seconds, or missing labels.

    Returns:
        Scalar mean of the available, independently normalized loss terms.
    """
    if (logits.ndim != 2 or min(logits.shape) < 1
            or onset.shape != logits.shape[:1]):
        raise ValueError("Expected nonempty channel-time logits and channel labels")
    if at_ten is not None and at_ten.shape != onset.shape:
        raise ValueError("Ten-second target shape mismatch")
    onset_known = _known_binary(onset)
    terms: list[Tensor] = []
    onset_term = _snapshot_loss(logits[:, 0], onset, onset_known)
    if onset_term is not None:
        terms.append(onset_term)
    positive = onset_known & (onset == 1)
    if at_ten is not None:
        ten_known = _known_binary(at_ten)
        if ten_known.any() and logits.shape[1] < 11:
            raise ValueError("Observed ten-second labels require at least eleven frames")
        if logits.shape[1] >= 11:
            ten_term = _snapshot_loss(logits[:, 10], at_ten, ten_known)
            if ten_term is not None:
                terms.append(ten_term)
        positive = positive | (ten_known & (at_ten == 1))
    if positive.any():
        positive_bag = logits[positive].amax(dim=1)
        terms.append(F.binary_cross_entropy_with_logits(
            positive_bag, torch.ones_like(positive_bag)))
    if not terms:
        raise ValueError("No observed participation labels")
    return torch.stack(terms).mean()
