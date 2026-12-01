"""Preserve baseline equivalence and temporal/channel contracts when widening."""
import pytest
import torch

from seizureprop.models.expanded_temporal_map import ExpandedTemporalMap
from seizureprop.models.matched_temporal_map import MatchedTemporalMap


def test_default_size_preserves_original_initialization_and_outputs():
    torch.manual_seed(17)
    original = MatchedTemporalMap(8)
    torch.manual_seed(17)
    expanded = ExpandedTemporalMap(8, 8)
    assert original.state_dict().keys() == expanded.state_dict().keys()
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, expanded.state_dict()[key], atol=0, rtol=0)
    x = torch.randn(4, 5, 8)
    torch.testing.assert_close(original.head(x), expanded.head(x), atol=0, rtol=0)


def test_expansion_preserves_causality_and_channel_permutation():
    model = ExpandedTemporalMap(8, 16)
    values = torch.randn(4, 6, 8)
    original = model.head(values)
    changed = values.clone()
    changed[:, 3:] *= -9
    torch.testing.assert_close(original[:, :3], model.head(changed)[:, :3])
    order = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(original[order], model.head(values[order]), atol=2e-6, rtol=2e-5)
    assert sum(p.numel() for p in model.parameters()) > sum(p.numel() for p in ExpandedTemporalMap(8,8).parameters())


def test_expanded_context_backpropagates_into_waveform_encoder():
    model = ExpandedTemporalMap(8, 16)
    output = model(torch.randn(3, 4, 256), chunk_size=5)
    assert output.shape == (3, 4)
    output.square().mean().backward()
    assert model.window_encoder.stem[0].weight.grad.abs().sum() > 0
    assert model.channel_context[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize('width', [0, 7, True, 8.5])
def test_invalid_context_width_rejected(width):
    with pytest.raises(ValueError):
        ExpandedTemporalMap(8, width)
