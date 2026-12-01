"""Behavioral checks for waveform probability maps and direct onset logits."""
from __future__ import annotations

import unittest

import torch

from seizureprop.models.ictal_map import (
    DirectOnsetModel, IctalMapModel, WaveformWindowEncoder, build_ictal_map_model,
)


class TestIctalMapModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def setUp(self) -> None:
        torch.manual_seed(412)

    def test_single_channel_is_independent_of_other_channels_and_windows(self) -> None:
        model = IctalMapModel(False, width=16).eval()
        windows = torch.randn(3, 4, 256)
        modified = windows.clone()
        modified[1:] = torch.randn_like(modified[1:]) * 5
        modified[0, 1:] = torch.randn_like(modified[0, 1:]) * 3
        with torch.no_grad():
            original = model(windows)
            changed = model(modified)
            alone = model(windows[:1, :1])
        torch.testing.assert_close(original[0, 0], changed[0, 0], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(original[:1, :1], alone, atol=1e-6, rtol=1e-5)

    def test_all_models_are_channel_permutation_equivariant(self) -> None:
        windows = torch.randn(5, 3, 256)
        permutation = torch.tensor([3, 0, 4, 1, 2])
        for model in (IctalMapModel(False, width=16),
                      IctalMapModel(True, width=16), DirectOnsetModel(width=16)):
            model.eval()
            with torch.no_grad():
                expected = model(windows)[permutation]
                actual = model(windows[permutation])
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_multichannel_uses_other_channels_at_same_time_only(self) -> None:
        model = IctalMapModel(True, width=16).eval()
        embeddings = torch.randn(3, 4, 16, requires_grad=True)
        outputs = model.head(embeddings)
        gradient, = torch.autograd.grad(outputs[0, 1], embeddings)
        self.assertGreater(gradient[1:, 1].abs().sum().item(), 1e-6)
        torch.testing.assert_close(gradient[:, [0, 2, 3]],
                                   torch.zeros_like(gradient[:, [0, 2, 3]]))

    def test_variable_channel_counts_and_observed_prefixes(self) -> None:
        map_model = IctalMapModel(True, width=16).eval()
        onset_model = DirectOnsetModel(width=16).eval()
        with torch.no_grad():
            for channels, frames in ((1, 1), (2, 7), (9, 2)):
                windows = torch.randn(channels, frames, 256)
                self.assertEqual(map_model(windows).shape, (channels, frames))
                self.assertEqual(onset_model(windows).shape, (channels,))

    def test_chunking_matches_unchunked_forward_and_preserves_gradients(self) -> None:
        for model in (IctalMapModel(False, width=16),
                      IctalMapModel(True, width=16), DirectOnsetModel(width=16)):
            windows = torch.randn(3, 4, 256, requires_grad=True)
            expected = model(windows, chunk_size=None)
            actual = model(windows, chunk_size=5)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            actual.square().mean().backward()
            self.assertTrue(torch.isfinite(windows.grad).all())
            self.assertGreater(windows.grad.abs().sum().item(), 0)
            encoder_gradient = model.window_encoder.stem[0].weight.grad
            self.assertIsNotNone(encoder_gradient)
            self.assertGreater(encoder_gradient.abs().sum().item(), 0)
            self.assertTrue(all(parameter.grad is not None
                                for parameter in model.parameters()))

    def test_direct_onset_preserves_temporal_order(self) -> None:
        model = DirectOnsetModel(width=16).eval()
        embeddings = torch.randn(3, 8, 16)
        with torch.no_grad():
            chronological = model.head(embeddings)
            reversed_time = model.head(embeddings.flip(1))
        self.assertGreater((chronological - reversed_time).abs().max().item(), 1e-5)

    def test_chunked_encoding_and_heads_support_autocast(self) -> None:
        windows = torch.randn(2, 3, 256)
        for model in (IctalMapModel(False, width=16),
                      IctalMapModel(True, width=16), DirectOnsetModel(width=16)):
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                embeddings = model.encode(windows, chunk_size=4)
                logits = model.head(embeddings)
                loss = logits.float().square().mean()
            self.assertEqual(embeddings.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(logits).all())
            loss.backward()
            self.assertTrue(torch.isfinite(model.window_encoder.stem[0].weight.grad).all())

    def test_amplitude_evidence_survives_neural_normalization(self) -> None:
        encoder = WaveformWindowEncoder(width=16).eval()
        windows = torch.randn(3, 256)
        gain = 4.
        original = encoder.amplitude_features(windows)
        scaled = encoder.amplitude_features(gain * windows)
        torch.testing.assert_close(scaled - original,
                                   torch.full_like(original, torch.log(torch.tensor(gain))))
        self.assertTrue(torch.isfinite(encoder.amplitude_features(torch.zeros_like(windows))).all())
        captured = []
        hook = encoder.projection.register_forward_pre_hook(
            lambda _module, args: captured.append(args[0].detach()))
        with torch.no_grad():
            before = encoder(windows)
            after = encoder(gain * windows)
        hook.remove()
        torch.testing.assert_close(captured[0][:, -3:], original)
        torch.testing.assert_close(captured[1][:, -3:], scaled)
        self.assertGreater((after - before).abs().max().item(), 1e-4)

    def test_map_models_share_encoder_shapes_and_default_scale(self) -> None:
        single = IctalMapModel(False)
        multi = IctalMapModel(True)
        onset = DirectOnsetModel()
        encoder_shapes = {name: parameter.shape
                          for name, parameter in single.window_encoder.named_parameters()}
        for model in (single, multi, onset):
            self.assertEqual(encoder_shapes, {
                name: parameter.shape
                for name, parameter in model.window_encoder.named_parameters()})
            parameters = sum(parameter.numel() for parameter in model.parameters())
            self.assertGreaterEqual(parameters, 300_000)
            self.assertLess(parameters, 1_000_000)

    def test_invalid_inputs_and_factory(self) -> None:
        model = IctalMapModel(False, width=16)
        for bad in (torch.empty(0, 2, 256), torch.empty(2, 0, 256),
                    torch.empty(2, 3, 128), torch.empty(3, 256),
                    torch.ones(2, 3, 256, dtype=torch.int64)):
            with self.assertRaises(ValueError):
                model(bad)
        with self.assertRaises(ValueError):
            model(torch.randn(2, 3, 256), chunk_size=0)
        with self.assertRaises(ValueError):
            model.head(torch.randn(2, 3, 15))
        for name, kind in (("single_channel", IctalMapModel),
                           ("multichannel", IctalMapModel),
                           ("direct_onset", DirectOnsetModel)):
            self.assertIsInstance(build_ictal_map_model(name, width=16), kind)
        with self.assertRaises(ValueError):
            build_ictal_map_model("unknown")


if __name__ == "__main__":
    unittest.main()
