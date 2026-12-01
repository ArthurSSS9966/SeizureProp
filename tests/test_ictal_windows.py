"""Boundary, calibration, and patient-isolation checks for event-time maps."""
from __future__ import annotations

import unittest

import numpy as np

from seizureprop.data.ictal_windows import (
    event_time_windows,
    patient_disjoint_folds,
    robust_baseline_normalize,
)


class IctalWindowTests(unittest.TestCase):
    def test_all_patients_are_tested_once_without_role_overlap(self) -> None:
        patients = [f"P{i:02d}" for i in range(22)]
        folds = patient_disjoint_folds(patients)
        self.assertEqual(folds, patient_disjoint_folds(list(reversed(patients))))
        self.assertEqual(sorted(p for f in folds for p in f["test"]), patients)
        for fold in folds:
            train, validation, test = map(set, fold.values())
            self.assertFalse(train & validation or train & test or validation & test)
            self.assertEqual(train | validation | test, set(patients))
            self.assertEqual(len(validation), 3)

    def test_boundary_straddles_and_filter_warmup_are_unknown(self) -> None:
        starts, y = event_time_windows(1200, 100, 4.25, 8.25)
        expected = {0: -1, 150: -1, 200: 0, 300: 0, 350: -1,
                    400: -1, 450: 1, 700: 1, 750: -1, 800: -1,
                    850: 0, 1100: 0}
        actual = dict(zip(starts.tolist(), y.tolist()))
        for start, label in expected.items():
            self.assertEqual(actual[start], label)
        self.assertLessEqual(int(starts[-1]) + 100, 1200)

    def test_exact_boundaries_follow_half_open_event_interval(self) -> None:
        starts, y = event_time_windows(1000, 100, 4, 8, warmup_seconds=0)
        actual = dict(zip(starts.tolist(), y.tolist()))
        self.assertEqual(actual[300], 0)
        self.assertEqual(actual[350], -1)
        self.assertEqual(actual[400], 1)
        self.assertEqual(actual[700], 1)
        self.assertEqual(actual[750], -1)
        self.assertEqual(actual[800], 0)

    def test_calibration_never_uses_future_signal(self) -> None:
        rng = np.random.default_rng(17)
        signal = rng.normal(size=(1000, 3)).astype(np.float32)
        normalized, center, scale = robust_baseline_normalize(signal, 20, 120)
        changed = signal.copy()
        changed[120:] *= 100
        _, other_center, other_scale = robust_baseline_normalize(changed, 20, 120)
        np.testing.assert_array_equal(center, other_center)
        np.testing.assert_array_equal(scale, other_scale)
        self.assertEqual(normalized.dtype, np.float32)
        self.assertTrue(np.isfinite(normalized).all())
        self.assertTrue((scale >= 1).all())

    def test_bad_intervals_are_rejected(self) -> None:
        for onset, offset in ((-1, 5), (4, 4), (4, 11), (float("nan"), 5)):
            with self.assertRaises(ValueError):
                event_time_windows(1000, 100, onset, offset)
        with self.assertRaises(ValueError):
            patient_disjoint_folds(["P1", "P1"])
        with self.assertRaises(ValueError):
            robust_baseline_normalize(np.ones((10, 2)), 3, 2)


if __name__ == "__main__":
    unittest.main()
