"""Causality, channel-order independence and initialization tests."""
import unittest
import torch

from seizureprop.models.event_representation import EventRepresentationMap
from seizureprop.models.expanded_temporal_map import ExpandedTemporalMap


def check_causal_equivariant_and_trainable(identity, temporal):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = EventRepresentationMap(identity, temporal).eval()
    if identity:
        model.identity.gate.data.fill_(.4)
    x = torch.randn(4, 19, 64)
    baseline = torch.randn(4, 50, 64) if identity else None
    output = model.head(x, baseline)
    changed = x.clone()
    changed[:, 9:] += 10 * torch.randn_like(changed[:, 9:])
    torch.testing.assert_close(output[:, :9], model.head(changed, baseline)[:, :9], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(output[:, :9], model.head(x[:, :9], baseline), atol=2e-5, rtol=2e-5)
    order = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(output[order], model.head(x[order], baseline[order] if identity else None), atol=2e-5, rtol=2e-5)
    output.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if identity:
        assert model.identity.window[1].weight.grad.abs().sum() > 0


def test_reference_parity_and_identity_neutral_start():
    torch.manual_seed(17)
    reference = ExpandedTemporalMap(64, 64).eval()
    x = torch.randn(5, 19, 64)
    for identity in [False, True]:
        torch.manual_seed(17)
        model = EventRepresentationMap(identity).eval()
        assert all(torch.equal(model.state_dict()[k], v) for k, v in reference.state_dict().items())
        torch.testing.assert_close(reference.head(x), model.head(x, torch.randn(5, 50, 64) if identity else None), atol=0, rtol=0)


def test_identity_requires_calibration_and_is_order_agnostic():
    model = EventRepresentationMap(True).eval()
    with unittest.TestCase().assertRaises(ValueError):
        model.head(torch.randn(4, 3, 64))
    model.identity.gate.data.fill_(.5)
    baseline = torch.randn(4, 50, 64)
    torch.testing.assert_close(model.identity(baseline), model.identity(baseline[:, torch.randperm(50)]))


class EventRepresentationTests(unittest.TestCase):
    def test_backbones(self):
        for identity, temporal in [(False, "cnn"), (True, "cnn"), (False, "transformer"), (False, "mamba2")]:
            with self.subTest(identity=identity, temporal=temporal):
                check_causal_equivariant_and_trainable(identity, temporal)

    def test_reference(self):
        test_reference_parity_and_identity_neutral_start()

    def test_calibration(self):
        test_identity_requires_calibration_and_is_order_agnostic()


if __name__ == "__main__":
    unittest.main()
