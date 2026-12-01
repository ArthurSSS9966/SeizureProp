"""Baseline-adapted linear dynamic-divergence comparator.

This is an independent implementation of the closed-form LiNDDA branch in
``wojemann/DynaSD`` (MIT), inspected at commit
``48b2b959605a37fb03a4d99ae6fcc1459c04cc37``. Scientific reference:
Ojemann et al., doi:10.64898/2026.02.15.26346325. Source specification:
https://github.com/wojemann/DynaSD/blob/48b2b959605a37fb03a4d99ae6fcc1459c04cc37/dynasd/LiNDDA.py

LiNDDA fits baseline multichannel dynamics without onset labels. It is not a
supervised onset classifier and is not the nonlinear LSTM NDD variant. The
official window score is RMSE despite some upstream names saying MSE. We retain
both raw RMSE and its baseline z-score, rather than treating either as a
calibrated ictal probability. No source-specific filtering or centered smoothing
is included: callers provide the documented common preprocessed signals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import RobustScaler


@dataclass(frozen=True)
class LinearNDDResult:
    """Scores shaped channels by windows, available at window end times."""

    window_start_seconds: NDArray[np.float64]
    window_end_seconds: NDArray[np.float64]
    rmse: NDArray[np.float64]
    zscore: NDArray[np.float64]


class LinearNDD:
    """Fit a multivariate linear forecaster to a supplied baseline segment.

    Args:
        fs: Sampling rate of the already preprocessed signal.
        sequence_length: Number of preceding *samples*, not seconds.
        forecast_length: Number of recursively forecast samples per sequence.
        window_seconds: Duration over which forecasting errors are aggregated.
        stride_seconds: Step between score windows.
        standard_deviation_floor: Avoid undefined z-scores for flat baselines.

    Each input array has shape ``(channels, samples)``. One-step training uses
    all available baseline sample transitions. Inference initializes from the
    actual preceding samples, recursively forecasts ``forecast_length`` steps,
    then restarts from observed data. Sequence stride equals forecast length.
    As in the pinned upstream implementation, a sequence must start within a
    window and its target must end strictly before the window end. Scores are
    labeled with both start and end: a score cannot be available at its start.
    """

    def __init__(
        self,
        fs: float = 256,
        sequence_length: int = 3,
        forecast_length: int = 2,
        window_seconds: float = 1.0,
        stride_seconds: float = 0.5,
        standard_deviation_floor: float = 1e-8,
    ) -> None:
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("fs must be finite and positive")
        if sequence_length < 1 or int(sequence_length) != sequence_length:
            raise ValueError("sequence_length must be a positive integer")
        if forecast_length < 1 or int(forecast_length) != forecast_length:
            raise ValueError("forecast_length must be a positive integer")
        for name, value in (
            ("window_seconds", window_seconds),
            ("stride_seconds", stride_seconds),
            ("standard_deviation_floor", standard_deviation_floor),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.fs = float(fs)
        self.sequence_length = int(sequence_length)
        self.forecast_length = int(forecast_length)
        self.window_samples = int(round(window_seconds * fs))
        self.stride_samples = int(round(stride_seconds * fs))
        if self.window_samples <= self.sequence_length + self.forecast_length:
            raise ValueError("Window must contain a complete forecast sequence")
        if self.stride_samples < 1:
            raise ValueError("stride_seconds must span at least one sample")
        self.standard_deviation_floor = float(standard_deviation_floor)
        self.scaler: RobustScaler | None = None
        self.forecaster: LinearRegression | None = None
        self.baseline_mean: NDArray[np.float64] | None = None
        self.baseline_std: NDArray[np.float64] | None = None
        self.n_channels: int | None = None

    @staticmethod
    def _check_signal(signal: NDArray[np.floating]) -> NDArray[np.float64]:
        array = np.asarray(signal, dtype=np.float64)
        if array.ndim != 2 or min(array.shape) < 1:
            raise ValueError("Signal must have shape (channels, samples)")
        if not np.isfinite(array).all():
            raise ValueError("Signal must contain only finite values")
        return array

    def fit(self, baseline: NDArray[np.floating]) -> LinearNDD:
        """Learn dynamics, scaling and score statistics from baseline only."""
        array = self._check_signal(baseline)
        if array.shape[1] < self.window_samples + self.stride_samples:
            raise ValueError("Baseline must contain at least two score windows")
        self.n_channels = array.shape[0]
        self.scaler = RobustScaler().fit(array.T)
        # Upstream constructs float32 torch sequences before sklearn fitting.
        scaled = self.scaler.transform(array.T).astype(np.float32)
        count = len(scaled) - self.sequence_length
        design = np.concatenate(
            [scaled[lag:lag + count] for lag in range(self.sequence_length)],
            axis=1,
        )
        targets = scaled[self.sequence_length:]
        self.forecaster = LinearRegression().fit(design, targets)
        baseline_rmse, _ = self._window_rmse(array)
        self.baseline_mean = baseline_rmse.mean(axis=1)
        self.baseline_std = np.maximum(
            baseline_rmse.std(axis=1), self.standard_deviation_floor
        )
        return self

    def _window_rmse(
        self, signal: NDArray[np.floating]
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        if self.scaler is None or self.forecaster is None:
            raise RuntimeError("Fit a baseline before scoring")
        array = self._check_signal(signal)
        if array.shape[0] != self.n_channels:
            raise ValueError("Channel count/order must match the fitted baseline")
        if array.shape[1] < self.window_samples:
            raise ValueError("Signal is shorter than one score window")
        scaled = self.scaler.transform(array.T).astype(np.float32)
        sequence_starts = np.arange(
            0,
            len(scaled) - self.sequence_length - self.forecast_length + 1,
            self.forecast_length,
            dtype=np.int64,
        )
        history = np.stack(
            [scaled[sequence_starts + lag] for lag in range(self.sequence_length)],
            axis=1,
        )
        squared_errors = np.zeros((len(sequence_starts), array.shape[0]), np.float32)
        for step in range(self.forecast_length):
            prediction = self.forecaster.predict(history.reshape(len(history), -1))
            observed = scaled[sequence_starts + self.sequence_length + step]
            squared_errors += (prediction - observed) ** 2
            history = np.concatenate((history[:, 1:], prediction[:, None]), axis=1)
        squared_errors /= self.forecast_length
        window_starts = np.arange(
            0,
            len(scaled) - self.window_samples + 1,
            self.stride_samples,
            dtype=np.int64,
        )
        sequence_ends = sequence_starts + self.sequence_length + self.forecast_length
        values = np.empty((array.shape[0], len(window_starts)), np.float64)
        for index, start in enumerate(window_starts):
            valid = (sequence_starts >= start) & (
                sequence_ends < start + self.window_samples
            )
            if not valid.any():
                raise ValueError("Window geometry contains no complete forecast sequence")
            values[:, index] = np.sqrt(squared_errors[valid].mean(axis=0))
        return values, window_starts

    def score(self, signal: NDArray[np.floating]) -> LinearNDDResult:
        """Score without fitting, smoothing or reading future score windows."""
        if self.baseline_mean is None or self.baseline_std is None:
            raise RuntimeError("Fit a baseline before scoring")
        rmse, starts = self._window_rmse(signal)
        zscore = (rmse - self.baseline_mean[:, None]) / self.baseline_std[:, None]
        return LinearNDDResult(
            window_start_seconds=starts / self.fs,
            window_end_seconds=(starts + self.window_samples) / self.fs,
            rmse=rmse,
            zscore=zscore,
        )
