"""Causal masked state and signed-change objectives; no clinical labels."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

STATE_DIM = 122


def add_decoders(model: nn.Module) -> nn.Module:
    """Attach identical auxiliary capacity to every experimental arm."""
    model.spectral_state = nn.Linear(model.width, STATE_DIM)
    model.spectral_delta = nn.Linear(model.width, STATE_DIM)
    return model


def signal_state(x: Tensor) -> Tensor:
    """Fixed-unit targets without per-patient or per-window fitted scales."""
    with torch.no_grad():
        voltage = x.float() / 50.
        window = torch.hann_window(256, device=x.device)
        power = torch.fft.rfft(voltage * window, dim=-1).abs().square() / 256.
        spectrum = torch.log1p(power[..., 1:121])
        rms = torch.log1p(voltage.square().mean(-1, keepdim=True))
        line = torch.log1p(voltage.diff(dim=-1).abs().mean(-1, keepdim=True))
        return torch.cat((spectrum, rms, line), dim=-1).detach()


def masked_waveform(x: Tensor, seed: int) -> tuple[Tensor, Tensor]:
    """Mask raw indices consistently across overlapping one-second windows.

    Input windows have256 samples and128-sample hop. Repeated raw samples
    share exactly the same mask, preventing overlap from revealing hidden data.
    Noise is generated in raw coordinates for the same reason.
    """
    channels, windows, width = x.shape
    assert width == 256 and windows >= 3
    length = (windows - 1) * 128 + 256
    generator = torch.Generator(device=x.device).manual_seed(seed)
    raw = torch.cat((x[:, 0], x[:, 1:, 128:].reshape(channels, -1)), -1)
    assert raw.shape[-1] == length
    keep = torch.ones_like(raw, dtype=torch.bool)
    for second in range(length // 256):
        start = torch.randint(0, 193, (channels, 1), generator=generator, device=x.device)
        index = torch.arange(256, device=x.device)[None]
        keep[:, second * 256:(second + 1) * 256] = ~((index >= start) & (index < start + 64))
    # Fixed absolute noise avoids using later-window amplitude to scale a prefix.
    noise = .05 * torch.randn(raw.shape, generator=generator, device=x.device)
    corrupted = (raw + noise) * keep
    return corrupted.unfold(1, 256, 128), keep.unfold(1, 256, 128)


def reconstruct(model: nn.Module, x: Tensor, seed: int, clean: bool = False) -> dict[str, Tensor]:
    observed = x if clean else masked_waveform(x, seed)[0]
    h = model.contextualize(model.encode(observed))[1:].float()
    state = signal_state(x)
    prediction = model.spectral_state(h).float()
    delta = state[:, 2:] - state[:, :-2]
    delta_prediction = model.spectral_delta(h[:, 2:] - h[:, :-2]).float()
    state_loss = F.smooth_l1_loss(prediction, state)
    delta_loss = F.smooth_l1_loss(delta_prediction, delta)
    return dict(state=state, prediction=prediction, delta=delta,
                delta_prediction=delta_prediction, state_loss=state_loss,
                delta_loss=delta_loss, h=h)


def reconstruction_metrics(values: dict[str, Tensor]) -> dict[str, float | None]:
    """Signal-derived checks, never a clinical onset metric."""
    with torch.no_grad():
        state, prediction = values['state'], values['prediction']
        delta, estimate = values['delta'], values['delta_prediction']
        a, b = delta.flatten(), estimate.flatten()
        centered_a, centered_b = a - a.mean(), b - b.mean()
        denominator = (centered_a.square().sum() * centered_b.square().sum()).sqrt()
        significant = delta.abs() > .05
        channel_a = delta - delta.mean(dim=0, keepdim=True)
        channel_b = estimate - estimate.mean(dim=0, keepdim=True)
        channel_denominator = (channel_a.square().sum() * channel_b.square().sum()).sqrt()
        result = dict(
            state_mse=float((prediction - state).square().mean()),
            delta_mse=float((estimate - delta).square().mean()),
            zero_delta_mse=float(delta.square().mean()),
            state_implied_delta_mse=float(((prediction[:, 2:] - prediction[:, :-2]) - delta).square().mean()),
            delta_correlation=float((centered_a * centered_b).sum() / denominator) if denominator > 0 else None,
            channel_mean_delta_mse=float(channel_a.square().mean()),
            within_time_channel_correlation=float((channel_a * channel_b).sum() / channel_denominator) if channel_denominator > 0 else None,
            delta_sign_accuracy=float((estimate.sign()[significant] == delta.sign()[significant]).float().mean()) if significant.any() else None,
        )
        for name, mask in [('decrease', delta < -.05), ('increase', delta > .05)]:
            result[f'{name}_count'] = int(mask.sum())
            result[f'{name}_mse'] = float((estimate[mask] - delta[mask]).square().mean()) if mask.any() else None
        return result
