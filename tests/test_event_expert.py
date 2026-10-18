"""Synthetic scientific invariants for the independent event expert."""
import unittest

import torch

from seizureprop.models.event_expert import EventExpert


class EventExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_causal_prefix_and_future_independence(self) -> None:
        for use_waveform in (False, True):
            with self.subTest(use_waveform=use_waveform):
                torch.manual_seed(31)
                model = EventExpert(use_waveform, width=12).eval()
                x = torch.randn(4, 40, 17)
                wave = torch.randn(4, 40, 256) if use_waveform else None
                changed_x = x.clone()
                changed_x[:, 19:] += 20
                changed_wave = wave.clone() if wave is not None else None
                if changed_wave is not None:
                    changed_wave[:, 19:] -= 20
                with torch.no_grad():
                    logits = model(x, wave)
                    prefix = model(x[:, :19], wave[:, :19] if wave is not None else None)
                    changed = model(changed_x, changed_wave)
                torch.testing.assert_close(logits[:19], prefix, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(logits[:19], changed[:19], atol=1e-6, rtol=1e-5)

    def test_channel_permutation_invariance(self) -> None:
        for use_waveform in (False, True):
            with self.subTest(use_waveform=use_waveform):
                torch.manual_seed(8)
                model = EventExpert(use_waveform, width=12).eval()
                x = torch.randn(5, 8, 17)
                wave = torch.randn(5, 8, 256) if use_waveform else None
                permutation = torch.tensor([3, 0, 4, 1, 2])
                with torch.no_grad():
                    reference = model(x, wave)
                    actual = model(x[permutation], wave[permutation] if wave is not None else None)
                torch.testing.assert_close(reference, actual, atol=1e-6, rtol=1e-5)

    def test_fifteen_frame_receptive_field(self) -> None:
        for use_waveform in (False, True):
            with self.subTest(use_waveform=use_waveform):
                model = EventExpert(use_waveform, width=8).eval()
                x = torch.randn(3, 45, 17)
                wave = torch.randn(3, 45, 256) if use_waveform else None
                with torch.no_grad():
                    complete = model(x, wave)
                    cropped = model(x[:, 10:], wave[:, 10:] if wave is not None else None)
                # Current frame plus14preceding frames; no file-start cue remains.
                torch.testing.assert_close(complete[24:], cropped[14:], atol=1e-6, rtol=1e-5)

    def test_finite_logits_gradients_and_single_frame(self) -> None:
        for use_waveform in (False, True):
            with self.subTest(use_waveform=use_waveform):
                model = EventExpert(use_waveform, width=8)
                x = torch.randn(2, 3, 17, requires_grad=True)
                wave = torch.randn(2, 3, 256, requires_grad=True) if use_waveform else None
                logits = model(x, wave)
                self.assertEqual(tuple(logits.shape), (3,))
                self.assertTrue(torch.isfinite(logits).all())
                logits.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                if wave is not None:
                    self.assertTrue(torch.isfinite(wave.grad).all())
                    self.assertGreater(wave.grad.abs().sum().item(), 0)
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                with torch.no_grad():
                    one = model(x[:, :1], wave[:, :1] if wave is not None else None)
                self.assertEqual(tuple(one.shape), (1,))

    def test_wave_patch_chunking_preserves_predictions(self) -> None:
        model = EventExpert(True, width=8, wave_chunk_size=64).eval()
        large_chunk = EventExpert(True, width=8, wave_chunk_size=2048).eval()
        large_chunk.load_state_dict(model.state_dict())
        x, wave = torch.randn(9, 32, 17), torch.randn(9, 32, 256)
        with torch.no_grad():
            first = model(x, wave)
            second = model(x, wave)
            unchunked = large_chunk(x, wave)
            prefix = model(x[:, :20], wave[:, :20])
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        torch.testing.assert_close(first, unchunked, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(first[:20], prefix, atol=1e-6, rtol=1e-5)

    def test_invalid_inputs_rejected(self) -> None:
        for chunk_size in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                EventExpert(wave_chunk_size=chunk_size)
        model = EventExpert()
        for x in (torch.randn(0, 2, 17), torch.randn(2, 0, 17),
                  torch.randn(2, 3, 16), torch.randn(2, 17),
                  torch.full((2, 3, 17), float("nan")), torch.ones(2, 3, 17, dtype=torch.long)):
            with self.subTest(shape=tuple(x.shape)):
                with self.assertRaises(ValueError):
                    model(x)
        wave_model = EventExpert(True)
        x = torch.randn(2, 3, 17)
        for wave in (None, torch.randn(2, 3, 255),
                     torch.full((2, 3, 256), float("inf")), torch.randn(2, 3, 256).double()):
            with self.assertRaises(ValueError):
                wave_model(x, wave)
        with self.assertRaises(ValueError):
            model(x, torch.randn(2, 3, 256))


if __name__ == "__main__":
    unittest.main()
