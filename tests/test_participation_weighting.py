"""Loss invariants for confidence and signal-stratum participation weighting."""
import unittest

import torch

from seizureprop.training.participation_expert import sparse_ictal_loss
from seizureprop.training.participation_weighting import weighted_sparse_ictal_loss


class ParticipationWeightingTests(unittest.TestCase):
    def test_all_one_weights_preserve_original_value_and_gradient(self) -> None:
        values = torch.randn(4, 15)
        y = torch.tensor([1., 0., float("nan"), -1.])
        ten = torch.tensor([0., 1., float("inf"), -1.])
        original, weighted = values.clone().requires_grad_(), values.clone().requires_grad_()
        a = sparse_ictal_loss(original, y, ten)
        b = weighted_sparse_ictal_loss(weighted, y, ten, torch.ones(4, 2), torch.ones(4, 2))
        a.backward()
        b.backward()
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(original.grad, weighted.grad, rtol=0, atol=0)

    def test_hardness_is_normalized_within_class(self) -> None:
        logits = torch.tensor([[0.], [2.], [-1.]])
        target = torch.tensor([0., 0., 1.])
        hard = torch.tensor([[2., 1.], [1., 1.], [1., 1.]])
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], target,
                                                                  reduction="none")
        snapshot = ((2 * bce[0] + bce[1]) / 3 + bce[2]) / 2
        expected = (snapshot + bce[2]) / 2
        torch.testing.assert_close(weighted_sparse_ictal_loss(logits, target, hardness=hard), expected)

    def test_uniform_uncertainty_does_not_cancel_or_change_positive_bag(self) -> None:
        logits = torch.tensor([[0., 2.], [1., 0.]])
        y = torch.tensor([1., 0.])
        snapshot = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], y)
        bag = torch.nn.functional.softplus(-logits[0].max())
        expected = (0.25 * snapshot + bag) / 2
        actual = weighted_sparse_ictal_loss(logits, y, confidence=torch.full((2, 2), 0.25))
        torch.testing.assert_close(actual, expected)

    def test_unknown_channels_and_unobserved_negative_times_receive_no_gradient(self) -> None:
        logits = torch.randn(3, 16, requires_grad=True)
        y = torch.tensor([1., 0., float("nan")])
        ten = torch.tensor([1., 0., -1.])
        hard = torch.tensor([[1., 2.], [2., 1.], [2., 2.]])
        weighted_sparse_ictal_loss(logits, y, ten, hard, torch.full((3, 2), .5)).backward()
        self.assertEqual(int(torch.count_nonzero(logits.grad[2])), 0)
        mask = torch.ones(16, dtype=torch.bool)
        mask[[0, 10]] = False
        self.assertEqual(int(torch.count_nonzero(logits.grad[1, mask])), 0)
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))

    def test_invalid_weights_and_targets_are_rejected(self) -> None:
        logits = torch.zeros(2, 11)
        y = torch.tensor([1., 0.])
        for weights in (torch.ones(2, 1), torch.full((2, 2), 3.),
                        torch.full((2, 2), float("nan")), torch.ones(2, 2, requires_grad=True)):
            with self.assertRaises(ValueError):
                weighted_sparse_ictal_loss(logits, y, hardness=weights)
        with self.assertRaises(ValueError):
            weighted_sparse_ictal_loss(logits, y, confidence=torch.full((2, 2), 1.1))
        with self.assertRaises(ValueError):
            weighted_sparse_ictal_loss(logits, torch.tensor([.5, 0.]))
        with self.assertRaises(ValueError):
            weighted_sparse_ictal_loss(torch.zeros(2, 10), y, y)

    def test_missing_onset_uses_ten_second_weight_column(self) -> None:
        logits = torch.zeros(2, 12)
        missing = torch.full((2,), float("nan"))
        negative = torch.zeros(2)
        confidence = torch.tensor([[1., .25], [1., .25]])
        actual = weighted_sparse_ictal_loss(logits, missing, negative, confidence=confidence)
        torch.testing.assert_close(actual, torch.tensor(.25 * 0.6931471805599453))

    def test_zero_confidence_negative_only_is_finite_with_zero_gradient(self) -> None:
        logits = torch.randn(2, 12, requires_grad=True)
        loss = weighted_sparse_ictal_loss(logits, torch.zeros(2),
            confidence=torch.zeros(2, 2))
        loss.backward()
        self.assertEqual(float(loss), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad)), 0)

    def test_entirely_missing_labels_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            weighted_sparse_ictal_loss(torch.zeros(2, 12), torch.full((2,), float("nan")),
                confidence=torch.full((2, 2), .5))


if __name__ == "__main__":
    unittest.main()
