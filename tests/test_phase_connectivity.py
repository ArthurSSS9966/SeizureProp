"""Scientific reference and causality checks for rolling phase connectivity."""
from __future__ import annotations

import unittest

import numpy as np
from scipy.signal import coherence, csd, welch
import torch

from seizureprop.features.phase_connectivity import BANDS_HZ, causal_phase_features


class PhaseConnectivityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(1729)
        self.names = ["A1-A2", "B1-B2", "C1-C2"]

    def test_matches_scipy_welch_and_not_single_fft(self) -> None:
        signal = self.rng.standard_normal((3, 5 * 256))
        result = causal_phase_features(torch.tensor(signal), bipolar_names=self.names)
        expected_imaginary, expected_ordinary = [], []
        for channel in range(3):
            imaginary_edges, ordinary_edges = [], []
            for neighbor in range(3):
                if channel == neighbor:
                    continue
                kwargs = dict(fs=256, window="hann", nperseg=256, noverlap=128, detrend="constant")
                _, cross = csd(signal[channel], signal[neighbor], **kwargs)
                _, first = welch(signal[channel], **kwargs)
                _, second = welch(signal[neighbor], **kwargs)
                _, standard_coherence = coherence(signal[channel], signal[neighbor], **kwargs)
                imaginary_edges.append(np.abs(cross.imag) / np.sqrt(first * second))
                ordinary_edges.append(standard_coherence)
            edges_i, edges_o = np.asarray(imaginary_edges), np.asarray(ordinary_edges)
            row_i, row_o = [], []
            for low, high in BANDS_HZ:
                for source, target in [(edges_i, row_i), (edges_o, row_o)]:
                    band = source[:, low:high + 1].mean(axis=1)
                    target.extend([band.mean(), np.quantile(band, .9), band.std()])
            expected_imaginary.append(row_i)
            expected_ordinary.append(row_o)
        np.testing.assert_allclose(result["imaginary"][:, 4].numpy(), expected_imaginary, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(result["ordinary"][:, 4].numpy(), expected_ordinary, atol=1e-12, rtol=1e-12)
        self.assertLess(float(result["ordinary"][:, 4, 0].mean()), .5)
        self.assertEqual(result["qc"]["welch_segments_per_window"], 9)

    def test_prefix_invariance_and_partial_warmup_masks(self) -> None:
        voltage = torch.tensor(self.rng.standard_normal((3, 8 * 256 + 37)))
        full = causal_phase_features(voltage, bipolar_names=self.names, batch_size=2)
        prefix = causal_phase_features(voltage[:, :6 * 256], bipolar_names=self.names, batch_size=1)
        changed = voltage.clone()
        changed[:, 6 * 256:] += 1000 * torch.randn_like(changed[:, 6 * 256:])
        altered = causal_phase_features(changed, bipolar_names=self.names)
        for key in ["imaginary", "ordinary", "available"]:
            torch.testing.assert_close(full[key][:, :6], prefix[key], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(full[key][:, :6], altered[key][:, :6], atol=1e-12, rtol=1e-12)
            self.assertEqual(int(torch.count_nonzero(full[key][:, :4])), 0)
            self.assertEqual(int(torch.count_nonzero(full[key][:, -1:])), 0)
        self.assertEqual(full["available"].shape, (3, 9, 1))
        self.assertEqual(full["qc"]["partial_node_frames"], 3)

    def test_shared_contact_exclusion_and_channel_permutation(self) -> None:
        voltage = torch.tensor(self.rng.standard_normal((3, 6 * 256)))
        names = ["A1-A2", "A2-A3", "B1-B2"]
        result = causal_phase_features(voltage, bipolar_names=names)
        changed = voltage.clone()
        changed[1] = 100 * torch.randn_like(changed[1])
        stable = causal_phase_features(changed, bipolar_names=names)
        torch.testing.assert_close(result["imaginary"][0], stable["imaginary"][0], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(result["ordinary"][0], stable["ordinary"][0], atol=1e-12, rtol=1e-12)
        permutation = [2, 0, 1]
        shuffled = causal_phase_features(voltage[permutation], bipolar_names=[names[i] for i in permutation])
        for key in ["imaginary", "ordinary", "available"]:
            torch.testing.assert_close(result[key][permutation], shuffled[key], atol=1e-12, rtol=1e-12)
        self.assertEqual(result["qc"]["eligible_directed_edges"], 4)

    def test_zero_power_and_absent_neighbors_are_unavailable(self) -> None:
        zero = causal_phase_features(torch.zeros(3, 6 * 256), bipolar_names=self.names)
        for key in ["imaginary", "ordinary", "available"]:
            self.assertEqual(int(torch.count_nonzero(zero[key])), 0)
        self.assertEqual(zero["qc"]["unsupported_node_windows"], 6)
        voltage = torch.randn(2, 6 * 256)
        shared = causal_phase_features(voltage, bipolar_names=["A1-A2", "A2-A3"])
        self.assertEqual(int(shared["available"].sum()), 0)
        self.assertTrue(bool(torch.isfinite(shared["imaginary"]).all()))

    def test_zero_phase_mixing_and_quadrature_have_distinct_imaginary_coherence(self) -> None:
        time = torch.arange(5 * 256, dtype=torch.float64) / 256
        sine, cosine = torch.sin(2 * torch.pi * 10 * time), torch.cos(2 * torch.pi * 10 * time)
        same = causal_phase_features(torch.stack((sine, sine)), bipolar_names=self.names[:2])
        phase = causal_phase_features(torch.stack((sine, cosine)), bipolar_names=self.names[:2])
        # Alpha band contains the Hann-broadened 10 Hz component.
        self.assertLess(float(same["imaginary"][0, 4, 6]), 1e-10)
        self.assertGreater(float(phase["imaginary"][0, 4, 6]), .5)
        self.assertGreater(float(same["ordinary"][0, 4, 6]), .99)

    def test_gain_invariance_batching_and_invalid_inputs(self) -> None:
        voltage = torch.tensor(self.rng.standard_normal((3, 6 * 256)))
        result = causal_phase_features(voltage, bipolar_names=self.names, batch_size=1)
        gain = torch.tensor([.01, -10., 1000.], dtype=torch.float64)[:, None]
        scaled = causal_phase_features(voltage * gain, bipolar_names=self.names, batch_size=8)
        for key in ["imaginary", "ordinary", "available"]:
            torch.testing.assert_close(result[key], scaled[key], atol=1e-11, rtol=1e-11)
        for bad in [torch.ones(3, 20, dtype=torch.long), torch.full((3, 20), float("nan"))]:
            with self.assertRaises(ValueError):
                causal_phase_features(bad, bipolar_names=self.names)
        for kwargs in [dict(fs=512), dict(batch_size=0), dict(frame_count=10),
                       dict(bipolar_names=["bad", "B1-B2", "C1-C2"])]:
            with self.assertRaises(ValueError):
                causal_phase_features(voltage, **(dict(bipolar_names=self.names) | kwargs))


if __name__ == "__main__":
    unittest.main()
