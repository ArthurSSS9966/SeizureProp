"""Behavioral contracts for label-free waveform pretraining."""
import unittest

import torch
from torch import nn

from seizureprop.training.waveform_ssl import (
    MaskedWaveformPretrainer, block_mask, masked_waveform_loss,
)


class WaveformSSLTests(unittest.TestCase):
    def test_exact_mask_and_reproducibility(self):
        a = block_mask(5, torch.Generator().manual_seed(3))
        b = block_mask(5, torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue((a.sum(1) == 128).all())
        self.assertTrue((a.reshape(5, 16, 16).sum(2) % 16 == 0).all())

    def test_hidden_targets_cannot_change_encoder_input(self):
        torch.manual_seed(4)
        model = MaskedWaveformPretrainer(nn.Linear(256, 8), width=8)
        x = torch.randn(3, 256)
        mask = block_mask(3, torch.Generator().manual_seed(5))
        changed = x.clone()
        changed[mask] += 500
        torch.testing.assert_close(model(x, mask), model(changed, mask))

    def test_only_hidden_predictions_have_gradient(self):
        target = torch.randn(3, 256, requires_grad=True)
        prediction = torch.zeros_like(target, requires_grad=True)
        mask = block_mask(3, torch.Generator().manual_seed(7))
        masked_waveform_loss(prediction, target, mask).backward()
        self.assertIsNone(target.grad)
        self.assertTrue((prediction.grad[~mask] == 0).all())
        self.assertGreater(float(prediction.grad[mask].abs().sum()), 0)

    def test_loss_scale_and_silent_window_are_finite(self):
        mask = block_mask(2, torch.Generator().manual_seed(9))
        y = torch.randn(2, 256)
        p = torch.randn(2, 256)
        torch.testing.assert_close(masked_waveform_loss(p, y, mask),
                                   masked_waveform_loss(100 * p, 100 * y, mask))
        self.assertTrue(torch.isfinite(masked_waveform_loss(p * 0, y * 0, mask)))

    def test_rejects_degenerate_masks(self):
        x = torch.zeros(2, 256)
        with self.assertRaises(ValueError):
            masked_waveform_loss(x, x, torch.zeros_like(x, dtype=torch.bool))
        with self.assertRaises(ValueError):
            block_mask(2, torch.Generator(), fraction=1)


if __name__ == '__main__':
    unittest.main()
