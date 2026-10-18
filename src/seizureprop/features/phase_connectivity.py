"""Causal Welch connectivity summaries for continuously sampled bipolar signals.

The caller supplies ictal voltage without padding or clipping. No clinical labels,
anatomy, fitted scaler, or recording identity enters this estimator. A five-second
window contains nine overlapping one-second Welch segments; a single FFT would
give a degenerate magnitude-squared coherence estimate.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

BANDS_HZ = ((1, 3), (4, 7), (8, 12), (13, 30), (31, 80), (81, 120))
FEATURE_NAMES = tuple(
    f"{statistic}_{low}_{high}_hz"
    for low, high in BANDS_HZ
    for statistic in ("mean", "q90", "std")
)


def _eligible_neighbors(names: Sequence[str], device: torch.device) -> Tensor:
    contacts = []
    for name in names:
        if not isinstance(name, str) or name.count("-") != 1:
            raise ValueError("Each bipolar name must contain two contacts separated by one hyphen")
        first, second = name.split("-")
        if not first or not second or first == second:
            raise ValueError("Bipolar contacts must be nonempty and distinct")
        contacts.append({first, second})
    if len(set(names)) != len(names):
        raise ValueError("Bipolar channel names must be unique")
    return torch.tensor(
        [[not bool(first & second) for second in contacts] for first in contacts],
        dtype=torch.bool, device=device,
    )


def _summarize_band(values: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Summarize eligible neighbors; unsupported nodes remain explicitly missing."""
    count = valid.sum(dim=-1)
    safe_count = count.clamp_min(1)
    clean = torch.where(valid, values, 0)
    mean = clean.sum(dim=-1) / safe_count
    variance = torch.where(valid, (values - mean[..., None]).square(), 0).sum(dim=-1) / safe_count
    q90 = torch.nanquantile(values.masked_fill(~valid, float("nan")), .9, dim=-1)
    features = torch.stack((mean, torch.nan_to_num(q90, nan=0), variance.sqrt()), dim=-1)
    supported = count > 0
    return torch.where(supported[..., None], features, 0), supported


@torch.no_grad()
def causal_phase_features(
    voltage: Tensor,
    fs: int = 256,
    bipolar_names: Sequence[str] | None = None,
    frame_count: int | None = None,
    batch_size: int = 8,
) -> dict[str, Tensor | dict[str, Any]]:
    """Compute rolling imaginary coherence and ordinary coherence summaries.

    Args:
        voltage: Finite, unclipped ictal voltage shaped ``[channels, samples]``.
            CPU and CUDA float32/float64 inputs are supported. Earlier filtering
            may preserve its causal state, but no preictal samples belong here.
        fs: Sampling rate, fixed at 256 Hz for this estimator's frequency bands.
        bipolar_names: Ordered bipolar pairs, such as ``LA01-LA02``. Edges
            sharing either contact and self edges are excluded before summaries.
        frame_count: Optional expected ``ceil(samples / fs)`` for cache alignment.
        batch_size: Maximum number of five-second windows processed together.

    Returns:
        A dictionary with ``imaginary`` and ``ordinary`` tensors shaped
        ``[channels, frames, 18]``, an ``available`` tensor shaped
        ``[channels, frames, 1]``, and JSON-compatible ``qc`` metadata. The
        feature order is band-major, then neighbor mean, 90th percentile, and
        population standard deviation. Ordinary coherence is magnitude-squared
        coherence, not the magnitude of complex coherency.

        Frame ``t`` is emitted after second ``t + 1``. Its window is
        ``[t - 4, t + 1)`` seconds. The first four frames and any final partial
        second have zero summaries and availability zero. A node with no
        supported neighbors in any one of the six bands is also unavailable;
        its whole feature vector is zero rather than fabricated connectivity.
    """
    if (not isinstance(voltage, Tensor) or voltage.ndim != 2
            or min(voltage.shape) < 1 or voltage.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(voltage).all())):
        raise ValueError("Expected finite floating-point voltage shaped [channels, samples]")
    if isinstance(fs, bool) or not isinstance(fs, int) or fs != 256:
        raise ValueError("This estimator requires a 256 Hz sampling rate")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    channels, sample_count = voltage.shape
    expected_frames = math.ceil(sample_count / fs)
    if frame_count is None:
        frame_count = expected_frames
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count != expected_frames:
        raise ValueError("frame_count must equal ceil(actual samples / fs)")
    if bipolar_names is None or len(bipolar_names) != channels:
        raise ValueError("Ordered bipolar channel names are required")
    eligible = _eligible_neighbors(bipolar_names, voltage.device)
    imaginary = voltage.new_zeros((channels, frame_count, len(FEATURE_NAMES)))
    ordinary = torch.zeros_like(imaginary)
    available = voltage.new_zeros((channels, frame_count, 1))
    full_frames = sample_count // fs
    qc: dict[str, Any] = {
        "sampling_rate_hz": fs, "channels": channels, "samples": sample_count,
        "frames": frame_count, "window_seconds": 5, "stride_seconds": 1,
        "welch_segment_seconds": 1, "welch_overlap_fraction": .5,
        "welch_segments_per_window": 9, "detrend": "per-segment constant",
        "window": "periodic Hann", "feature_names": list(FEATURE_NAMES),
        "bands_hz": [list(band) for band in BANDS_HZ],
        "eligible_directed_edges": int(eligible.sum().item()),
        "excluded_self_or_shared_directed_edges": int((~eligible).sum().item()),
        "warmup_node_frames": channels * min(full_frames, 4),
        "partial_node_frames": channels * int(sample_count % fs != 0),
        "computed_window_count": max(0, full_frames - 4),
        "unsupported_node_windows": 0, "unsupported_node_windows_by_band": [0] * 6,
        "available_node_frames": 0,
    }
    if full_frames < 5:
        return {"imaginary": imaginary, "ordinary": ordinary, "available": available, "qc": qc}
    hann = torch.hann_window(fs, periodic=True, dtype=voltage.dtype, device=voltage.device)
    for first_endpoint in range(5, full_frames + 1, batch_size):
        endpoints = list(range(first_endpoint, min(first_endpoint + batch_size, full_frames + 1)))
        windows = torch.stack([voltage[:, (end - 5) * fs:end * fs] for end in endpoints])
        segments = windows.unfold(-1, fs, fs // 2)
        segments = (segments - segments.mean(dim=-1, keepdim=True)) * hann
        spectra = torch.fft.rfft(segments, dim=-1).permute(0, 3, 1, 2)
        cross_spectra = spectra.conj() @ spectra.transpose(-1, -2) / spectra.shape[-1]
        if not bool(torch.isfinite(cross_spectra).all()):
            raise ValueError("Cross spectra overflowed; input voltage must have finite representable power")
        power = cross_spectra.diagonal(dim1=-2, dim2=-1).real.clamp_min(0)
        root_power = power.sqrt()
        denominator = root_power[..., :, None] * root_power[..., None, :]
        supported_frequency = denominator > 0
        normalized = cross_spectra / denominator.clamp_min(torch.finfo(voltage.dtype).tiny)
        imaginary_frequency = normalized.imag.abs().clamp(0, 1)
        ordinary_frequency = normalized.abs().square().clamp(0, 1)
        imaginary_parts, ordinary_parts, supported_parts = [], [], []
        for band_index, (low, high) in enumerate(BANDS_HZ):
            frequency_support = supported_frequency[:, low:high + 1]
            frequency_count = frequency_support.sum(dim=1)
            graph_support = (frequency_count > 0) & eligible[None]
            divisor = frequency_count.clamp_min(1)
            imag_band = torch.where(frequency_support, imaginary_frequency[:, low:high + 1], 0).sum(dim=1) / divisor
            ordinary_band = torch.where(frequency_support, ordinary_frequency[:, low:high + 1], 0).sum(dim=1) / divisor
            imag_summary, supported_nodes = _summarize_band(imag_band, graph_support)
            ordinary_summary, _ = _summarize_band(ordinary_band, graph_support)
            imaginary_parts.append(imag_summary)
            ordinary_parts.append(ordinary_summary)
            supported_parts.append(supported_nodes)
            qc["unsupported_node_windows_by_band"][band_index] += int((~supported_nodes).sum().item())
        node_support = torch.stack(supported_parts, dim=-1).all(dim=-1)
        imag_summary = torch.where(node_support[..., None], torch.cat(imaginary_parts, dim=-1), 0)
        ordinary_summary = torch.where(node_support[..., None], torch.cat(ordinary_parts, dim=-1), 0)
        frame_indices = torch.tensor(endpoints, dtype=torch.long, device=voltage.device) - 1
        imaginary[:, frame_indices] = imag_summary.transpose(0, 1)
        ordinary[:, frame_indices] = ordinary_summary.transpose(0, 1)
        available[:, frame_indices, 0] = node_support.transpose(0, 1).to(voltage.dtype)
        qc["unsupported_node_windows"] += int((~node_support).sum().item())
    qc["available_node_frames"] = int(available.sum().item())
    return {"imaginary": imaginary, "ordinary": ordinary, "available": available, "qc": qc}
