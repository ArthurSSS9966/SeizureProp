"""Scientific contracts for probability-map localization readouts."""
from __future__ import annotations

import unittest

import numpy as np

from seizureprop.evaluation.probability_map import (
    tie_aware_acc_at_n,
    accumulated_score,
    sustained_crossing_score,
)


class ProbabilityMapContracts(unittest.TestCase):
    def test_early_weak_and_late_strong_activity_rank_differently(self) -> None:
        probability = np.array([[.6, .6, .6, .6, .6], [.1, .1, .99, .99, .99]])
        crossing, confirmation = sustained_crossing_score(probability, .5, 2)
        np.testing.assert_array_equal(confirmation, [2, 4])
        self.assertGreater(crossing[0], crossing[1])
        self.assertGreater(accumulated_score(probability)[1], accumulated_score(probability)[0])

    def test_confirmation_requires_completed_run_and_resets_at_interruptions(self) -> None:
        probability = np.array([[.8, .8, .2, .9, .9, .9]])
        _, confirmation = sustained_crossing_score(probability, .8, 3)
        np.testing.assert_array_equal(confirmation, [6])
        for end in range(1, 6):
            score, earlier = sustained_crossing_score(probability[:, :end], .8, 3)
            self.assertEqual(score[0], 0)
            self.assertTrue(np.isnan(earlier[0]))

    def test_no_crossing_has_zero_score_and_unknown_confirmation(self) -> None:
        score, confirmation = sustained_crossing_score([[.2, .3], [.9, .9]], .5, 3)
        np.testing.assert_array_equal(score, [0, 0])
        self.assertTrue(np.isnan(confirmation).all())

    def test_threshold_equality_and_last_frame_are_inclusive(self) -> None:
        score, confirmation = sustained_crossing_score([[.4, .5, .5]], .5, 2)
        np.testing.assert_array_equal(confirmation, [3])
        np.testing.assert_allclose(score, [.25])

    def test_accumulation_mean_matches_sum_ranking(self) -> None:
        probability = np.array([[.2, .4], [.8, .2], [0, 0]])
        np.testing.assert_allclose(accumulated_score(probability), [.3, .5, 0])
        np.testing.assert_array_equal(
            np.argsort(accumulated_score(probability)), np.argsort(probability.sum(axis=1)))

    def test_tied_boundary_has_expected_hit_fraction_and_is_permutation_invariant(self) -> None:
        target, scores = np.array([1, 0, 1, 0]), np.array([.9, .5, .5, .1])
        self.assertAlmostEqual(tie_aware_acc_at_n(target, scores), .75)
        for order in ([3, 2, 1, 0], [2, 0, 3, 1]):
            self.assertAlmostEqual(tie_aware_acc_at_n(target[order], scores[order]), .75)
        self.assertAlmostEqual(tie_aware_acc_at_n(target, np.zeros(4)), .5)

    def test_acc_at_n_respects_custom_n_and_full_pool(self) -> None:
        self.assertEqual(tie_aware_acc_at_n([1, 0, 1], [3, 2, 1], n=1), 1.)
        self.assertAlmostEqual(tie_aware_acc_at_n([1, 0, 1], [3, 2, 1], n=3), 2 / 3)

    def test_invalid_probability_maps_are_rejected(self) -> None:
        invalid = ([], [.2, .3], np.empty((0, 2)), np.empty((2, 0)),
                   [[float("nan")]], [[float("inf")]], [[-.01]], [[1.01]],
                   [[1j]], [[".5"]])
        for probability in invalid:
            with self.subTest(probability=probability):
                with self.assertRaises(ValueError):
                    accumulated_score(probability)
                with self.assertRaises(ValueError):
                    sustained_crossing_score(probability, .5, 1)

    def test_invalid_crossing_configuration_is_rejected(self) -> None:
        for threshold in (-.1, 1.1, float("nan"), float("inf"), True, ".5"):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                sustained_crossing_score([[.5]], threshold, 1)
        for duration in (0, -1, 1.5, True, "2"):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                sustained_crossing_score([[.5]], .5, duration)

    def test_invalid_localization_targets_scores_or_n_are_rejected(self) -> None:
        invalid = (([0, 0], [.3, .4], None), ([1, 2], [.3, .4], None),
                   ([1, 0], [.3], None), ([[1, 0]], [[.3, .4]], None),
                   ([1, 0], [.3, float("nan")], None),
                   ([1, 0], [.3, .4], 0), ([1, 0], [.3, .4], 3),
                   ([1, 0], [.3, .4], 1.5), ([1, 0], [.3, .4], True))
        for target, scores, n in invalid:
            with self.subTest(target=target, scores=scores, n=n):
                with self.assertRaises(ValueError):
                    tie_aware_acc_at_n(target, scores, n)


if __name__ == "__main__":
    unittest.main()
