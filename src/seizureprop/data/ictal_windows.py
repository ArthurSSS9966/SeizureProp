"""Patient-disjoint event-time windows for probability-map benchmarks.

These targets describe whether a window falls inside an annotated seizure
interval. They are not dense clinical labels of local channel involvement.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def patient_disjoint_folds(
    patients: Sequence[str],
    n_splits: int = 5,
    validation_patients: int = 3,
    seed: int = 20261019,
) -> list[dict[str, list[str]]]:
    """Assign every patient to one outer test fold without using outcomes.

    Inner validation membership is sampled from the remaining patients using a
    fold-specific seed. All events and channels inherit their patient's role.
    """
    unique = sorted(set(patients))
    if (len(unique) != len(patients) or n_splits < 2
            or len(unique) < n_splits or validation_patients < 1):
        raise ValueError("Expected unique patients and nonempty partitions")
    shuffled = np.random.default_rng(seed).permutation(unique)
    folds: list[dict[str, list[str]]] = []
    for fold, held in enumerate(np.array_split(shuffled, n_splits)):
        test = sorted(held.tolist())
        remaining = sorted(set(unique) - set(test))
        if validation_patients >= len(remaining):
            raise ValueError("Validation must leave at least one training patient")
        validation = sorted(np.random.default_rng(seed + fold + 1).choice(
            remaining, size=validation_patients, replace=False).tolist())
        training = sorted(set(remaining) - set(validation))
        folds.append({"train": training, "validation": validation,
                      "test": test})
    return folds


def event_time_windows(
    n_samples: int,
    fs: int,
    onset_seconds: float,
    offset_seconds: float,
    window_seconds: float = 1.0,
    hop_seconds: float = 0.5,
    warmup_seconds: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return starts and event-state labels, masking ambiguous windows as -1.

    A positive window lies wholly within ``[onset, offset)``; a negative lies
    wholly outside that interval. Windows straddling either boundary and those
    overlapping filter warmup are unknown. A window ending exactly at onset is
    negative, while one starting exactly at offset is also negative. Sample
    times are kept on the original recording clock, without FIR delay removal.
    """
    if (not isinstance(n_samples, int) or n_samples < 1 or fs < 1
            or not np.isfinite([onset_seconds, offset_seconds, window_seconds,
                                hop_seconds, warmup_seconds]).all()
            or not 0 <= onset_seconds < offset_seconds <= n_samples / fs
            or min(window_seconds, hop_seconds) <= 0 or warmup_seconds < 0):
        raise ValueError("Invalid signal duration, event interval, or window")
    width, hop = round(window_seconds * fs), round(hop_seconds * fs)
    if (width < 1 or hop < 1
            or not np.isclose(width, window_seconds * fs)
            or not np.isclose(hop, hop_seconds * fs)):
        raise ValueError("Window and hop must span an integer number of samples")
    starts = np.arange(0, max(0, n_samples - width + 1), hop, dtype=np.int64)
    begin = starts / fs
    end = (starts + width) / fs
    targets = np.full(len(starts), -1, dtype=np.int8)
    targets[(begin >= onset_seconds) & (end <= offset_seconds)] = 1
    targets[(end <= onset_seconds) | (begin >= offset_seconds)] = 0
    targets[begin < warmup_seconds] = -1
    return starts, targets


def robust_baseline_normalize(
    signal: np.ndarray,
    baseline_start: int,
    baseline_stop: int,
    minimum_scale_uv: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrate each channel using its own earlier unlabelled baseline only.

    Args:
        signal: Time-by-channel voltage in microvolts.
        baseline_start: Inclusive baseline sample on the recording clock.
        baseline_stop: Exclusive baseline sample on the recording clock.
        minimum_scale_uv: Floor for robust standard deviation, in microvolts.

    Returns:
        Float32 normalized time-by-channel data, baseline medians, and IQR-based
        robust standard deviations. Values are not clipped or whitened.
    """
    if (signal.ndim != 2 or min(signal.shape) < 1
            or not 0 <= baseline_start < baseline_stop <= signal.shape[0]
            or not np.isfinite(minimum_scale_uv) or minimum_scale_uv <= 0
            or not np.isfinite(signal).all()):
        raise ValueError("Expected finite voltages and a valid baseline")
    reference = signal[baseline_start:baseline_stop]
    center = np.median(reference, axis=0)
    lower, upper = np.percentile(reference, [25, 75], axis=0)
    scale = np.maximum((upper - lower) / 1.3489795003921634, minimum_scale_uv)
    normalized = ((signal - center) / scale).astype(np.float32)
    return normalized, center, scale
