"""Identical temporal maps for a target-only ictal/onset ablation.

The architecture has exactly the parameters of DirectOnsetModel. Its output
at each window is that model evaluated on the observed prefix ending there.
Both objectives use this same C-by-W interface and identical readouts.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from seizureprop.models.ictal_map import DirectOnsetModel


class MatchedTemporalMap(DirectOnsetModel):
    """CNN, channel attention, causal time convolutions and prefix pooling."""

    def head(self, embeddings: Tensor) -> Tensor:
        """Return C-by-W logits without using future windows in earlier outputs."""
        self._validate_embeddings(embeddings)
        hidden = self.channel_context(embeddings).transpose(1, 2)
        for convolution in self.temporal:
            hidden = hidden + F.gelu(convolution(F.pad(
                hidden, (2 * convolution.dilation[0], 0))))
        hidden = self.temporal_norm(hidden.transpose(1, 2))
        # Compute all four prefix summaries explicitly. Prefix lengths are
        # small (<=59 windows); this avoids unstable exp/cumsum under AMP and
        # is numerically equivalent to the existing direct-onset head.
        summaries = []
        for stop in range(1, hidden.shape[1] + 1):
            prefix = hidden[:, :stop]
            weights = self.pool_attention(prefix).softmax(dim=1)
            summaries.append(torch.cat((
                prefix[:, :min(3, stop)].mean(dim=1), prefix[:, -1],
                prefix.mean(dim=1), (weights * prefix).sum(dim=1),
            ), dim=-1))
        return self.output(torch.stack(summaries, dim=1)).squeeze(-1)

    def configuration(self) -> dict:
        """Describe the shared architecture without embedding a task label."""
        config = super().configuration()
        config.update(output="one binary logit per channel and observed prefix",
                      target_not_part_of_architecture=True,
                      equivalent_to_direct_onset_at_each_prefix=True)
        return config


def objective_target(onset: Tensor, windows: int, ictal: bool,
                     objective: str) -> Tensor:
    """Construct the only varying training input: the binary target matrix.

    Ictal targets repeat the event-time label on every channel, as in the
    legacy USC experiment. Onset targets identify clinical onset membership
    during ictal clips. Both tasks use zeros for identical nonictal clips.
    These onset maps describe membership, not dense local recruitment labels.
    """
    if objective not in {"ictal", "onset"}:
        raise ValueError("objective must be ictal or onset")
    if onset.ndim != 1 or windows < 1 or not ((onset == 0) | (onset == 1)).all():
        raise ValueError("Expected a binary all-channel onset vector and windows >= 1")
    value = (torch.ones_like(onset) if objective == "ictal" else onset)
    return (value * int(ictal)).unsqueeze(1).expand(-1, windows)
