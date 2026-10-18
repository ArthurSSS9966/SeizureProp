"""Controlled participation loss variants with sparse clinical supervision."""
from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from seizureprop.training.participation_expert import sparse_ictal_loss


def _observed(target: Tensor) -> Tensor:
    """Mask missing values before applying any classification expression."""
    known = torch.isfinite(target) & (target >= 0)
    if ((target[known] != 0) & (target[known] != 1)).any():
        raise ValueError("Observed participation labels must be binary")
    return known


def _snapshot(logits: Tensor, target: Tensor, known: Tensor,
              gamma: float) -> Tensor | None:
    if not known.any():
        return None
    labels = target[known].to(dtype=logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits[known], labels, reduction="none")
    if gamma:
        # For binary labels, exp(-BCE) is the probability assigned to the truth.
        loss = loss * (1 - torch.exp(-loss)).pow(gamma)
    return torch.stack([loss[labels == label].mean() for label in (0, 1)
                        if (labels == label).any()]).mean()


def participation_network_loss(logits: Tensor, onset: Tensor,
                               at_ten: Tensor | None = None,
                               kind: str = "baseline", gamma: float = 2.0) -> Tensor:
    """Compare the original objective, snapshot-only BCE and sparse focal loss.

    Only frame zero and frame ten have observed binary labels. The original
    positive-only max-pool bag term is retained for baseline and focal losses;
    snapshot-only removes it. Available loss terms retain equal weight, so
    removing a bag also changes the normalization from three terms to two.
    Focal weighting affects snapshot terms only, preserving class-wise means
    and the unmodified bag BCE. It does not label any unobserved frame negative.

    Args:
        logits: Ictal channel-time logits, shape ``[channels, frames]``.
        onset: Binary onset-frame participation labels, or missing values.
        at_ten: Binary ten-second participation labels, or missing values.
        kind: ``baseline``, ``snapshot_only`` or ``focal``.
        gamma: Nonnegative focal exponent; zero exactly recovers baseline.

    Returns:
        Scalar mean over the available supervised terms.
    """
    if kind not in ("baseline", "snapshot_only", "focal"):
        raise ValueError("Unknown participation loss kind")
    if not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("Focal gamma must be finite and nonnegative")
    if kind == "baseline" or (kind == "focal" and gamma == 0):
        return sparse_ictal_loss(logits, onset, at_ten)
    if (logits.ndim != 2 or min(logits.shape) < 1
            or onset.shape != logits.shape[:1]):
        raise ValueError("Expected nonempty channel-time logits and channel labels")
    if at_ten is not None and at_ten.shape != onset.shape:
        raise ValueError("Ten-second target shape mismatch")
    onset_known = _observed(onset)
    exponent = float(gamma) if kind == "focal" else 0.0
    terms: list[Tensor] = []
    first = _snapshot(logits[:, 0], onset, onset_known, exponent)
    if first is not None:
        terms.append(first)
    positive = onset_known & (onset == 1)
    if at_ten is not None:
        ten_known = _observed(at_ten)
        if ten_known.any() and logits.shape[1] < 11:
            raise ValueError("Observed ten-second labels require at least eleven frames")
        if logits.shape[1] >= 11:
            ten = _snapshot(logits[:, 10], at_ten, ten_known, exponent)
            if ten is not None:
                terms.append(ten)
        positive = positive | (ten_known & (at_ten == 1))
    if kind != "snapshot_only" and positive.any():
        maximum = logits[positive].amax(dim=1)
        terms.append(F.binary_cross_entropy_with_logits(maximum, torch.ones_like(maximum)))
    if not terms:
        raise ValueError("No observed participation labels")
    return torch.stack(terms).mean()
