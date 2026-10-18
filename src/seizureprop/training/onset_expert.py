"""Single-task onset supervision restricted to observed seizure participants."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def candidate_onset_loss(logits: Tensor, onset: Tensor,
                         at_ten: Tensor | None = None) -> Tensor:
    """Balance onset positives against confirmed later-participant negatives.

    Onset-positive channels are positive even if a later snapshot is missing or
    negative. A negative requires both onset=0 and participation-at-ten-seconds=1.
    Remaining channels are unsupervised; a negative ten-second snapshot cannot
    establish nonparticipation throughout the complete seizure. Missing labels
    may be NaN, infinity or negative. They are sliced out before BCE so their
    gradients are exactly zero. If only onset positives are known, train on those
    positives without fabricating negatives or propagation times.
    """
    if logits.ndim != 1 or logits.shape != onset.shape:
        raise ValueError("Expected aligned one-dimensional onset logits/targets")
    if at_ten is not None and at_ten.shape != onset.shape:
        raise ValueError("Participation target shape mismatch")
    for name, target in (("onset", onset), ("participation", at_ten)):
        if target is None:
            continue
        observed = torch.isfinite(target) & (target >= 0)
        if ((target[observed] != 0) & (target[observed] != 1)).any():
            raise ValueError(f"Observed {name} targets must be binary")
    positive = torch.isfinite(onset) & (onset == 1)
    negative = torch.zeros_like(positive)
    if at_ten is not None:
        negative = (torch.isfinite(onset) & (onset == 0)
                    & torch.isfinite(at_ten) & (at_ten == 1))
    terms = []
    if positive.any():
        selected = logits[positive]
        terms.append(F.binary_cross_entropy_with_logits(
            selected, torch.ones_like(selected)))
    if negative.any():
        selected = logits[negative]
        terms.append(F.binary_cross_entropy_with_logits(
            selected, torch.zeros_like(selected)))
    if not terms:
        raise ValueError("No observed candidate onset supervision")
    return torch.stack(terms).mean()
