"""Behavioral controls for the target-only architecture comparison."""
import torch
from seizureprop.models.ictal_map import DirectOnsetModel
from seizureprop.models.matched_temporal_map import MatchedTemporalMap, objective_target


def test_each_output_equals_original_direct_head_on_prefix():
    torch.manual_seed(4)
    direct, mapped = DirectOnsetModel(8), MatchedTemporalMap(8)
    mapped.load_state_dict(direct.state_dict(), strict=True)
    values = torch.randn(4, 7, 8)
    result = mapped.head(values)
    for stop in range(1, 8):
        torch.testing.assert_close(result[:, stop - 1], direct.head(values[:, :stop]),
                                   atol=2e-6, rtol=2e-5)
    assert sum(p.numel() for p in direct.parameters()) == sum(p.numel() for p in mapped.parameters())


def test_future_windows_do_not_change_earlier_outputs():
    model = MatchedTemporalMap(8)
    values = torch.randn(4, 7, 8)
    altered = values.clone()
    altered[:, 4:] = 20 * torch.randn_like(altered[:, 4:])
    torch.testing.assert_close(model.head(values)[:, :4], model.head(altered)[:, :4])


def test_channel_order_is_equivariant_and_other_channels_matter():
    torch.manual_seed(3)
    model = MatchedTemporalMap(8)
    values = torch.randn(5, 7, 8)
    order = torch.tensor([3, 1, 4, 0, 2])
    output = model.head(values)
    torch.testing.assert_close(model.head(values[order]), output[order], atol=2e-6, rtol=2e-5)
    changed = values.clone()
    changed[1:] *= -4
    assert not torch.allclose(output[0], model.head(changed)[0])


def test_only_targets_change_and_both_receive_negative_examples():
    onset = torch.tensor([0., 1., 0., 1.])
    assert objective_target(onset, 3, True, "ictal").eq(1).all()
    torch.testing.assert_close(objective_target(onset, 3, True, "onset"),
                               onset[:, None].expand(-1, 3))
    for task in ("ictal", "onset"):
        assert objective_target(onset, 3, False, task).eq(0).all()


def test_gradients_reach_encoder_time_attention_and_output():
    torch.manual_seed(1)
    model = MatchedTemporalMap(8)
    logits = model(torch.randn(3, 3, 256))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, objective_target(torch.tensor([1., 0., 0.]), 3, True, "onset"))
    loss.backward()
    for name in ("window_encoder.stem.0.weight", "temporal.0.weight",
                 "channel_context.layers.0.attention.in_proj_weight", "output.3.weight"):
        grad = dict(model.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
