"""Scale temporal/channel context while retaining a transferable window encoder."""
from __future__ import annotations

from torch import nn

from seizureprop.models.ictal_map import _ChannelContext
from seizureprop.models.matched_temporal_map import MatchedTemporalMap


class ExpandedTemporalMap(MatchedTemporalMap):
    """Increase context capacity without changing the pretrained waveform input.

    The original width is preserved for cached window embeddings. With matching
    context width this has exactly the original parameter names and operations.
    A larger context width projects embeddings before channel attention; the
    temporal convolutions, pooling and output MLP use that larger dimension.
    """

    def __init__(self, width: int = 64, context_width: int = 128,
                 attention_layers: int = 2) -> None:
        if not isinstance(context_width, int) or isinstance(context_width, bool) or context_width < 8:
            raise ValueError("context_width must be an integer >= 8")
        super().__init__(width, attention_layers)
        self.context_width = context_width
        if context_width != width:
            self.channel_context = nn.Sequential(
                nn.Linear(width, context_width), nn.LayerNorm(context_width),
                _ChannelContext(context_width, attention_layers),
            )
            self.temporal = nn.ModuleList([
                nn.Conv1d(context_width, context_width, 3, dilation=d)
                for d in (1, 2, 4)
            ])
            self.temporal_norm = nn.LayerNorm(context_width)
            self.pool_attention = nn.Linear(context_width, 1)
            self.output = nn.Sequential(
                nn.Linear(4 * context_width, context_width), nn.GELU(),
                nn.LayerNorm(context_width), nn.Linear(context_width, 1),
            )

    def configuration(self) -> dict:
        config = super().configuration()
        config.update(context_width=self.context_width,
                      encoder_width=self.width,
                      equivalent_to_direct_onset_at_each_prefix=self.context_width == self.width)
        return config
