"""Causal and supervision invariants for participation-network ablations."""
from __future__ import annotations

import unittest

import torch

from seizureprop.models.participation_expert import ParticipationExpert
from seizureprop.models.participation_network import NetworkParticipationExpert
from seizureprop.training.participation_expert import sparse_ictal_loss
from seizureprop.training.participation_network import participation_network_loss


class ParticipationNetworkModelTests(unittest.TestCase):
    def test_backbone_initialization_and_baseline_predictions_are_preserved(self) -> None:
        features, wave = torch.randn(3, 7, 17), torch.randn(3, 7, 256)
        for waveform in (False, True):
            with self.subTest(waveform=waveform), torch.no_grad():
                torch.manual_seed(17)
                original = ParticipationExpert(waveform, width=8).eval()
                torch.manual_seed(17)
                extended = NetworkParticipationExpert(waveform, width=8).eval()
                for name, value in original.state_dict().items():
                    torch.testing.assert_close(value, extended.state_dict()[name], rtol=0, atol=0)
                model_wave = wave if waveform else None
                torch.testing.assert_close(original(features, model_wave),
                                           extended(features, model_wave), rtol=0, atol=0)

    def test_unavailable_network_is_ignored_before_projection(self) -> None:
        torch.manual_seed(19)
        model = NetworkParticipationExpert(width=8)
        features = torch.randn(3, 7, 17, requires_grad=True)
        network = torch.full((3, 7, 19), float("nan"))
        network[..., -1] = 0
        network.requires_grad_()
        reference = model(features)
        prediction = model(features, network=network)
        torch.testing.assert_close(reference, prediction, rtol=0, atol=0)
        prediction.sum().backward()
        self.assertTrue(bool(torch.isfinite(features.grad).all()))
        torch.testing.assert_close(model.network_adapter.weight.grad,
                                   torch.zeros_like(model.network_adapter.weight))
        torch.testing.assert_close(network.grad, torch.zeros_like(network))

    def test_network_warmup_does_not_change_earlier_predictions(self) -> None:
        torch.manual_seed(23)
        model = NetworkParticipationExpert(width=8).eval()
        features = torch.randn(4, 12, 17)
        network = torch.randn(4, 12, 19)
        network[..., -1] = 1
        network[:, :4, -1] = 0
        with torch.no_grad():
            original, augmented = model(features), model(features, network=network)
        torch.testing.assert_close(original[:, :4], augmented[:, :4], rtol=0, atol=0)
        self.assertGreater(float((original[:, 4:] - augmented[:, 4:]).abs().max()), 1e-5)

    def test_causal_prefix_and_channel_equivariance_with_attention_and_waveforms(self) -> None:
        torch.manual_seed(29)
        features, wave = torch.randn(4, 12, 17), torch.randn(4, 12, 256)
        network = torch.randn(4, 12, 19)
        network[..., -1] = 1
        permutation = torch.tensor([2, 0, 3, 1])
        for context in ("mean", "attention"):
            with self.subTest(context=context), torch.no_grad():
                model = NetworkParticipationExpert(True, width=8, context=context).eval()
                output = model(features, wave, network)
                changed_features = features.clone()
                changed_wave, changed_network = wave.clone(), network.clone()
                changed_features[:, 6:] += 100
                changed_wave[:, 6:] *= 10
                changed_network[:, 6:, :18] -= 100
                torch.testing.assert_close(output[:, :6],
                                           model(changed_features, changed_wave,
                                                 changed_network)[:, :6],
                                           atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(output[:, :6],
                                           model(features[:, :6], wave[:, :6], network[:, :6]),
                                           atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(output[permutation],
                                           model(features[permutation], wave[permutation],
                                                 network[permutation]),
                                           atol=1e-6, rtol=1e-5)

    def test_available_invalid_network_inputs_are_rejected(self) -> None:
        model = NetworkParticipationExpert(width=8)
        features = torch.zeros(2, 6, 17)
        valid = torch.zeros(2, 6, 19)
        valid[..., -1] = 1
        bad_stat = valid.clone()
        bad_stat[0, 0, 0] = float("nan")
        bad_mask = valid.clone()
        bad_mask[0, 0, -1] = 0.5
        for network in (torch.zeros(2, 6, 18), valid.double(), bad_stat, bad_mask):
            with self.subTest(shape=network.shape), self.assertRaises(ValueError):
                model(features, network=network)


class ParticipationNetworkLossTests(unittest.TestCase):
    def test_baseline_and_zero_focal_match_original_value_and_gradient(self) -> None:
        torch.manual_seed(31)
        values = torch.randn(5, 12)
        onset = torch.tensor([1., 0., float("nan"), -1., float("inf")])
        ten = torch.tensor([1., 1., float("nan"), -1., float("-inf")])
        reference = values.clone().requires_grad_()
        reference_loss = sparse_ictal_loss(reference, onset, ten)
        reference_loss.backward()
        for kind, gamma in [("baseline", 2.0), ("focal", 0.0)]:
            with self.subTest(kind=kind):
                actual = values.clone().requires_grad_()
                loss = participation_network_loss(actual, onset, ten, kind, gamma)
                loss.backward()
                torch.testing.assert_close(loss, reference_loss, rtol=0, atol=0)
                torch.testing.assert_close(actual.grad, reference.grad, rtol=0, atol=0)

    def test_snapshot_only_does_not_supervise_unobserved_frames_or_channels(self) -> None:
        logits = torch.randn(5, 15, requires_grad=True)
        onset = torch.tensor([1., 0., float("nan"), -1., float("inf")])
        ten = torch.tensor([1., 1., float("nan"), -1., float("-inf")])
        loss = participation_network_loss(logits, onset, ten, "snapshot_only")
        loss.backward()
        expected_positions = torch.zeros_like(logits, dtype=torch.bool)
        expected_positions[:2, [0, 10]] = True
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        self.assertEqual(int(torch.count_nonzero(logits.grad[~expected_positions])), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[expected_positions])), 4)

    def test_focal_keeps_positive_bags_and_never_densifies_negatives(self) -> None:
        logits = torch.zeros(3, 20, requires_grad=True)
        with torch.no_grad():
            logits[0, 15] = 1
        onset = torch.tensor([1., 0., float("nan")])
        ten = torch.tensor([1., 0., float("inf")])
        participation_network_loss(logits, onset, ten, "focal").backward()
        self.assertLess(float(logits.grad[0, 15]), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[1, 1:10])), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[1, 11:])), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[2])), 0)
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))

    def test_focal_downweights_easy_examples_within_observed_class(self) -> None:
        values = torch.tensor([[-8.], [8.]])
        baseline, focal = values.clone().requires_grad_(), values.clone().requires_grad_()
        labels = torch.zeros(2)
        participation_network_loss(baseline, labels, kind="baseline").backward()
        participation_network_loss(focal, labels, kind="focal").backward()
        self.assertLess(float(focal.grad[0].abs()), float(baseline.grad[0].abs()) * 0.001)
        self.assertGreater(float(focal.grad[1].abs()), float(baseline.grad[1].abs()) * 0.9)

    def test_missing_and_invalid_labels_do_not_create_supervision(self) -> None:
        for kind in ("baseline", "snapshot_only", "focal"):
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    participation_network_loss(torch.zeros(1, 12),
                                               torch.tensor([float("nan")]), kind=kind)
                with self.assertRaises(ValueError):
                    participation_network_loss(torch.zeros(1, 12), torch.tensor([0.5]), kind=kind)
                with self.assertRaises(ValueError):
                    participation_network_loss(torch.zeros(1, 10), torch.tensor([1.]),
                                               torch.tensor([1.]), kind=kind)


if __name__ == "__main__":
    unittest.main()
