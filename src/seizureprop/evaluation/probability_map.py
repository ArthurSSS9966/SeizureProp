"""Time-matched localization readouts from channel-by-time probabilities.

These readouts rank observed channels. They do not establish causal propagation
paths or turn sparsely supervised probabilities into dense recruitment labels.
"""
from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _real_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Reject nonnumeric, complex and nonfinite inputs before scoring."""
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numeric values")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _probability_map(probabilities: ArrayLike) -> NDArray[np.float64]:
    array = _real_array(probabilities, "Probabilities")
    if array.ndim != 2 or min(array.shape) < 1:
        raise ValueError("Expected nonempty [channels, completed frames] probabilities")
    if ((array < 0) | (array > 1)).any():
        raise ValueError("Probabilities must lie in [0, 1]")
    return array


def accumulated_score(probabilities: ArrayLike) -> NDArray[np.float64]:
    """Return each channel's mean probability over the observed ictal frames.

    All channels must have the same observed duration. The mean and accumulated
    sum induce the same within-event ranking; the mean also remains in [0, 1]
    when event durations differ. This measures probability burden, not origin.
    """
    return _probability_map(probabilities).mean(axis=1)


def sustained_crossing_score(
    probabilities: ArrayLike, threshold: float, duration_frames: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Rank channels by their first confirmed sustained threshold crossing.

    A crossing requires ``duration_frames`` consecutive probabilities greater
    than or equal to ``threshold``. Confirmation is the one-based index of the
    final frame in the first qualifying run, never its retrospectively inferred
    start. With one-second completed frames, this index is confirmation seconds.
    Other frame lengths require the caller to convert the returned indices.

    For T observed frames, the score is ``(T + 1 - confirmation) / (T + 1)``.
    Channels without a qualifying run receive score zero and confirmation NaN.
    A requested duration longer than T is valid and produces no confirmations.
    Threshold and duration must be fixed before scoring held-out patients.
    """
    array = _probability_map(probabilities)
    if (isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, Real)
            or not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Threshold must be a finite real number in [0, 1]")
    if (isinstance(duration_frames, (bool, np.bool_))
            or not isinstance(duration_frames, Integral) or duration_frames < 1):
        raise ValueError("Duration must be a positive integer number of frames")
    channels, frames = array.shape
    confirmation = np.full(channels, np.nan, dtype=np.float64)
    run_length = np.zeros(channels, dtype=np.int64)
    for frame in range(frames):
        run_length = np.where(array[:, frame] >= threshold, run_length + 1, 0)
        first_hit = (run_length >= duration_frames) & np.isnan(confirmation)
        confirmation[first_hit] = frame + 1
    score = np.zeros(channels, dtype=np.float64)
    confirmed = np.isfinite(confirmation)
    score[confirmed] = (frames + 1 - confirmation[confirmed]) / (frames + 1)
    return score, confirmation


def tie_aware_acc_at_n(
    target: ArrayLike, scores: ArrayLike, n: int | None = None,
) -> float:
    """Return expected Hits@N / N, averaging random order at a tied boundary.

    ``target`` is a nonempty one-dimensional binary onset-membership vector.
    Scores are aligned finite real ranking values. By default, N is the number
    of labeled onset channels, making this the usual clinical Acc@N. This count
    is an evaluation convention and is unavailable to a deployment algorithm.
    An explicit N must lie in [1, channel count]. Zero-positive targets raise
    ValueError rather than creating an undefined localization endpoint.

    Exact score ties spanning the Nth position contribute their expected number
    of positive labels under uniform random ordering. Channel storage order
    therefore cannot change this metric.
    """
    y = _real_array(target, "Target")
    s = _real_array(scores, "Scores")
    if y.ndim != 1 or not len(y) or s.shape != y.shape:
        raise ValueError("Expected aligned nonempty one-dimensional targets and scores")
    if ((y != 0) & (y != 1)).any():
        raise ValueError("Observed onset targets must be binary")
    positives = int(y.sum())
    if not positives:
        raise ValueError("Acc@N requires at least one onset-positive target")
    if n is None:
        n = positives
    if (isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral)
            or not 1 <= n <= len(y)):
        raise ValueError("N must be an integer between one and the channel count")
    n = int(n)
    boundary = np.partition(s, len(s) - n)[len(s) - n]
    above, tied = s > boundary, s == boundary
    remaining = n - int(above.sum())
    expected_hits = y[above].sum() + remaining * y[tied].sum() / tied.sum()
    return float(expected_hits / n)
