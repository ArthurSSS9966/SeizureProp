"""Scientific invariants for independently trained participation experts."""
from __future__ import annotations

import unittest

import torch

from seizureprop.models.participation_expert import ParticipationExpert
from seizureprop.training.participation_expert import sparse_ictal_loss


class ParticipationExpertTests(unittest.TestCase):
    def test_feature_and_waveform_causality_and_channel_equivariance(self) -> None:
        torch.manual_seed(17)
        features = torch.randn(4, 16, 17)
        wave = torch.randn(4, 16, 256)
        permutation = torch.tensor([2, 0, 3, 1])
        for use_waveform in (False, True):
            with self.subTest(use_waveform=use_waveform), torch.no_grad():
                model = ParticipationExpert(use_waveform, width=8).eval()
                model_wave = wave if use_waveform else None
                output = model(features, model_wave)
                self.assertEqual(output.shape, (4, 16))
                changed_features, changed_wave = features.clone(), wave.clone()
                changed_features[:, 8:] += 100
                changed_wave[:, 8:] += 100
                torch.testing.assert_close(
                    output[:, :8], model(changed_features,
                                        changed_wave if use_waveform else None)[:, :8])
                torch.testing.assert_close(output[:, :8],
                                           model(features[:, :8],
                                                 wave[:, :8] if use_waveform else None))
                torch.testing.assert_close(
                    output[permutation], model(features[permutation],
                                               wave[permutation] if use_waveform else None),
                    atol=1e-6, rtol=1e-5)

    def test_invalid_input_shape_is_rejected(self) -> None:
        for features in (torch.zeros(0, 10, 17), torch.zeros(2, 0, 17),
                         torch.zeros(2, 10, 16),
                         torch.ones(2, 10, 17, dtype=torch.long),
                         torch.full((2, 10, 17), float("nan"))):
            with self.assertRaises(ValueError):
                ParticipationExpert()(features)
        with self.assertRaises(ValueError):
            ParticipationExpert(True)(torch.zeros(2, 10, 17))
        with self.assertRaises(ValueError):
            ParticipationExpert(True)(torch.zeros(2, 10, 17), torch.zeros(2, 10, 512))
        for wave in (torch.full((2, 10, 256), float("inf")),
                     torch.zeros(2, 10, 256, dtype=torch.float64)):
            with self.assertRaises(ValueError):
                ParticipationExpert(True)(torch.zeros(2, 10, 17), wave)
        with self.assertRaises(ValueError):
            ParticipationExpert()(torch.zeros(2, 10, 17), torch.zeros(2, 10, 256))
        for chunk_size in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                ParticipationExpert(True, wave_chunk_size=chunk_size)

    def test_waveform_chunking_preserves_predictions(self) -> None:
        torch.manual_seed(19)
        chunked = ParticipationExpert(True, width=8, wave_chunk_size=7).eval()
        single_chunk = ParticipationExpert(True, width=8, wave_chunk_size=2048).eval()
        single_chunk.load_state_dict(chunked.state_dict())
        features, wave = torch.randn(3, 12, 17), torch.randn(3, 12, 256)
        with torch.no_grad():
            torch.testing.assert_close(chunked(features, wave), single_chunk(features, wave),
                                       atol=1e-6, rtol=1e-5)

    def test_snapshot_negatives_are_not_dense_ictal_negatives(self) -> None:
        logits = torch.zeros(3, 20, requires_grad=True)
        # Choose unique positive-bag maxima away from both clinical snapshots.
        with torch.no_grad():
            logits[0, 15] = 1
            logits[1, 16] = 1
        loss = sparse_ictal_loss(logits, torch.tensor([1., 0., 0.]),
                                 torch.tensor([1., 1., 0.]))
        loss.backward()
        self.assertLess(float(logits.grad[0, 0]), 0)
        self.assertGreater(float(logits.grad[1, 0]), 0)
        self.assertLess(float(logits.grad[1, 10]), 0)
        self.assertGreater(float(logits.grad[2, 10]), 0)
        self.assertGreater(float(logits.grad[2, 0]), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[2, 1:10])), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[2, 11:])), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[1, 1:10])), 0)
        self.assertLess(float(logits.grad[1, 16]), 0)

    def test_missing_targets_have_finite_zero_gradients(self) -> None:
        logits = torch.randn(5, 12, requires_grad=True)
        onset = torch.tensor([1., 0., float("nan"), -1., float("inf")])
        ten = torch.tensor([1., 1., float("nan"), -1., float("-inf")])
        loss = sparse_ictal_loss(logits, onset, ten)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        torch.testing.assert_close(logits.grad[2:], torch.zeros_like(logits.grad[2:]))

    def test_snapshot_terms_balance_classes_and_available_terms(self) -> None:
        logits = torch.zeros(3, 12, requires_grad=True)
        # With no known positives, only the onset snapshot supplies supervision.
        loss = sparse_ictal_loss(logits, torch.tensor([0., 0., float("nan")]))
        loss.backward()
        self.assertAlmostEqual(float(loss), float(torch.log(torch.tensor(2.))), places=6)
        self.assertEqual(int(torch.count_nonzero(logits.grad[:, 1:])), 0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[2])), 0)

    def test_missing_or_invalid_supervision_is_rejected(self) -> None:
        for target in (torch.tensor([float("nan")]), torch.tensor([.5])):
            with self.assertRaises(ValueError):
                sparse_ictal_loss(torch.zeros(1, 12), target)
        with self.assertRaises(ValueError):
            sparse_ictal_loss(torch.zeros(1, 10), torch.tensor([1.]), torch.tensor([1.]))
        with self.assertRaises(ValueError):
            sparse_ictal_loss(torch.zeros(1, 12), torch.tensor([1.]), torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
