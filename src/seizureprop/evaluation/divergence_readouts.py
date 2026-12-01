"""All-channel rankings from the published DynaSD postprocessing sequence.

Specification: https://github.com/wojemann/DynaSD, pinned commit
48b2b959605a37fb03a4d99ae6fcc1459c04cc37, dynasd/base.py.
Centered nearest-edge smoothing and forward-looking activity counts are
retrospective. Callers MUST truncate the input at the observation cutoff
before calling; inferred onset timestamps are not detection latency.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import uniform_filter1d


def duration_windows(seconds: float, window: float = 1., hop: float = .5) -> int:
    """Match official seconds-to-completely-contained-windows conversion."""
    if not np.isfinite(seconds) or seconds < window:
        raise ValueError("Duration must be at least one complete score window")
    return int(np.floor((seconds - window) / hop)) + 1


def smooth_divergence(values: np.ndarray, filter_seconds: float = 10.,
                      window: float = 1., hop: float = .5) -> np.ndarray:
    """Smooth a C-by-W matrix with the official nearest-edge convention."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite channel-by-window matrix")
    return uniform_filter1d(x, duration_windows(filter_seconds, window, hop),
                            axis=1, mode="nearest", origin=0)


def divergence_readout(values: np.ndarray, threshold: float, filter_seconds: float,
                       activity_seconds: float, required_seconds: float,
                       window: float = 1., hop: float = .5) -> dict[str, np.ndarray]:
    """Rank first sustained detections; also expose threshold-free onset margin.

    Activity means k of n forward score windows, NOT n consecutive seconds.
    ``onset_margin`` is the largest threshold at which an onset detection
    could be positive during the first second (strict >). It supplies a
    continuous ranking without treating binary predictions as probabilities.
    Non-detected channels tie at zero in ``first_detection_score``.
    """
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    n = duration_windows(activity_seconds, window, hop)
    k = duration_windows(required_seconds, window, hop)
    if k > n:
        raise ValueError("Required duration cannot exceed the activity duration")
    smoothed = smooth_divergence(values, filter_seconds, window, hop)
    channels, frames = smoothed.shape
    if frames < n:
        # Upstream historically falls back to no persistence. Refuse instead
        # of silently changing the scientific setting on short observations.
        raise ValueError("Observation is shorter than the requested activity span")
    spans = sliding_window_view(smoothed, n, axis=1)
    margins = np.partition(spans, n - k, axis=-1)[..., n - k]
    hits = margins > threshold
    found = hits.any(axis=1)
    first = np.argmax(hits, axis=1)
    times = np.where(found, first * hop, np.nan)
    score = np.where(found, (frames - first) / (frames + 1.), 0.)
    onset_frames = min(margins.shape[1], int(np.ceil(1. / hop)))
    onset_margin = margins[:, :onset_frames].max(axis=1)
    return dict(first_detection_score=score, first_detection_seconds=times,
                onset_margin=onset_margin, onset_binary=onset_margin > threshold)
