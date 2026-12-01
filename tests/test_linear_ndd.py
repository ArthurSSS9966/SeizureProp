"""Scientific invariants for the baseline-adapted LiNDDA comparator."""

from __future__ import annotations

import unittest

import numpy as np

from seizureprop.evaluation.linear_ndd import LinearNDD


class LinearNDDTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(412)
        self.baseline = self.rng.normal(size=(3, 400))

    def test_recursive_rmse_matches_independent_scalar_reference(self) -> None:
        model = LinearNDD(fs=40).fit(self.baseline)
        signal = self.rng.normal(size=(3, 120))
        result = model.score(signal)
        normalized = model.scaler.transform(signal.T).astype(np.float32)
        reference = []
        for window_start in range(0, 81, 20):
            losses = []
            for start in range(0, len(normalized) - 4, 2):
                if start < window_start or start + 5 >= window_start + 40:
                    continue
                history = normalized[start:start + 3].copy()
                errors = []
                for step in range(2):
                    pred = model.forecaster.predict(history.reshape(1, -1))[0]
                    errors.append((pred - normalized[start + 3 + step]) ** 2)
                    history = np.concatenate([history[1:], pred[None]])
                losses.append(np.mean(errors, axis=0))
            reference.append(np.sqrt(np.mean(losses, axis=0)))
        np.testing.assert_allclose(result.rmse, np.array(reference).T, rtol=1e-6)
        np.testing.assert_array_equal(result.window_start_seconds, np.arange(5) / 2)
        np.testing.assert_array_equal(result.window_end_seconds, 1 + np.arange(5) / 2)

    def test_prefix_scores_cannot_see_future(self) -> None:
        model = LinearNDD(fs=40).fit(self.baseline)
        signal = self.rng.normal(size=(3, 160))
        prefix = model.score(signal[:, :80])
        signal[:, 80:] += 100
        full = model.score(signal)
        observed = full.window_end_seconds <= 2
        np.testing.assert_array_equal(prefix.rmse, full.rmse[:, observed])
        np.testing.assert_array_equal(prefix.zscore, full.zscore[:, observed])

    def test_cross_channel_dynamics_sensitive_to_relationship_change(self) -> None:
        baseline = self.rng.normal(size=(2, 2000))
        baseline[1, 1:] = baseline[0, :-1] + self.rng.normal(scale=0.02, size=1999)
        model = LinearNDD(fs=100, sequence_length=1, forecast_length=1).fit(baseline)
        changed = baseline.copy()
        changed[1] = self.rng.permutation(changed[1])
        same = model.score(baseline).rmse[1].mean()
        different = model.score(changed).rmse[1].mean()
        self.assertGreater(different, same * 10)

    def test_channel_permutation_equivariance(self) -> None:
        order = np.array([2, 0, 1])
        signal = self.rng.normal(size=(3, 120))
        original = LinearNDD(fs=40).fit(self.baseline).score(signal)
        permuted = LinearNDD(fs=40).fit(self.baseline[order]).score(signal[order])
        np.testing.assert_allclose(original.rmse[order], permuted.rmse, rtol=1e-5)
        np.testing.assert_allclose(original.zscore[order], permuted.zscore, atol=2e-5)

    def test_no_label_input_and_baseline_statistics_are_frozen(self) -> None:
        model = LinearNDD(fs=40).fit(self.baseline)
        means, stds = model.baseline_mean.copy(), model.baseline_std.copy()
        model.score(self.rng.normal(size=(3, 100)) * 1000)
        np.testing.assert_array_equal(means, model.baseline_mean)
        np.testing.assert_array_equal(stds, model.baseline_std)
        flat = LinearNDD(fs=40).fit(np.zeros((2, 200))).score(np.zeros((2, 80)))
        self.assertTrue(np.isfinite(flat.zscore).all())

    def test_invalid_inputs_fail_explicitly(self) -> None:
        with self.assertRaises(RuntimeError):
            LinearNDD(fs=40).score(self.baseline)
        with self.assertRaises(ValueError):
            LinearNDD(fs=40).fit(self.baseline[:, :40])
        with self.assertRaises(ValueError):
            LinearNDD(fs=40).fit(self.baseline).score(np.ones((2, 80)))
        with self.assertRaises(ValueError):
            LinearNDD(fs=40).fit(self.baseline).score(np.full((3, 80), np.nan))


if __name__ == "__main__":
    unittest.main()
