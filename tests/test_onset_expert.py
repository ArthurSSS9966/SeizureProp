"""Synthetic invariants for ictal-only candidate onset discrimination."""
from __future__ import annotations

import unittest

import torch

from seizureprop.models.onset_expert import OnsetExpert
from seizureprop.training.onset_expert import candidate_onset_loss


class OnsetExpertTests(unittest.TestCase):
    def test_channel_permutation_equivariance(self) -> None:
        torch.manual_seed(5)
        model = OnsetExpert().eval()
        features = torch.randn(5, 13, 17)
        permutation = torch.tensor([3, 0, 4, 1, 2])
        with torch.no_grad():
            torch.testing.assert_close(model(features)[permutation],
                                       model(features[permutation]),
                                       atol=1e-6, rtol=1e-5)

    def test_prefix_only_and_one_frame(self) -> None:
        torch.manual_seed(6)
        model = OnsetExpert(use_waveform=True).eval()
        features, wave = torch.randn(4, 12, 17), torch.randn(4, 12, 256)
        with torch.no_grad():
            expected = model(features[:, :4], wave[:, :4])
            features[:, 4:] += 100
            wave[:, 4:] -= 100
            torch.testing.assert_close(expected, model(features[:, :4], wave[:, :4]))
            self.assertEqual(model(features[:, :1], wave[:, :1]).shape, (4,))
        # The model API accepts no metadata, future buffer, or clinical labels.
        self.assertEqual(model(features[:, :4], wave[:, :4]).shape, (4,))

    def test_unobserved_candidates_have_zero_gradient(self) -> None:
        logits = torch.zeros(7, requires_grad=True)
        onset = torch.tensor([1., 0., 0., float("nan"), -1., 0., 1.])
        at_ten = torch.tensor([1., 1., 0., 1., 1., float("inf"), -1.])
        loss = candidate_onset_loss(logits, onset, at_ten)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(logits.grad[0], 0)
        self.assertGreater(logits.grad[1], 0)
        self.assertLess(logits.grad[6], 0)
        torch.testing.assert_close(logits.grad[2:6], torch.zeros(4))

    def test_positive_only_fallback_does_not_invent_negatives(self) -> None:
        logits = torch.zeros(3, requires_grad=True)
        loss = candidate_onset_loss(logits, torch.tensor([1., 0., -1.]))
        loss.backward()
        self.assertLess(logits.grad[0], 0)
        torch.testing.assert_close(logits.grad[1:], torch.zeros(2))

    def test_reject_empty_or_nonbinary_supervision(self) -> None:
        with self.assertRaises(ValueError):
            candidate_onset_loss(torch.zeros(2), torch.zeros(2), torch.zeros(2))
        with self.assertRaises(ValueError):
            candidate_onset_loss(torch.zeros(1), torch.tensor([.5]))
        with self.assertRaises(ValueError):
            candidate_onset_loss(torch.zeros(1), torch.ones(1), torch.tensor([.5]))

    def test_waveform_alignment_required_only_when_enabled(self) -> None:
        features = torch.randn(2, 3, 17)
        with self.assertRaises(ValueError):
            OnsetExpert(use_waveform=True)(features)
        self.assertEqual(OnsetExpert()(features).shape, (2,))


if __name__ == "__main__":
    unittest.main()
