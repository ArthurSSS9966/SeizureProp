"""Joint signal/ensemble/time representations with optional unlabeled calibration.

No contact lookup table or anatomical inputs. This is a signal-only research
architecture, not an implementation of the original PopT or SPINT checkpoints.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def fixed_voltage_transform(voltage_uv: Tensor) -> Tensor:
    """Fixed physical-unit compression, with no fitted patient statistics."""
    return torch.asinh(voltage_uv.float() / 50.0)


class SignalTokenizer(nn.Module):
    """Learn waveform shape and optionally a parallel log-power spectrum."""

    def __init__(self, width: int, spectral: bool) -> None:
        super().__init__()
        self.spectral = spectral
        self.cnn = nn.Sequential(
            nn.Conv1d(1, width // 2, 17, stride=4, padding=8),
            nn.GroupNorm(4, width // 2), nn.GELU(),
            nn.Conv1d(width // 2, width, 9, stride=4, padding=4),
            nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
        )
        self.spectrum = nn.Sequential(nn.Linear(129, width), nn.GELU()) if spectral else None
        self.output = nn.Sequential(
            nn.Linear(width * (3 if spectral else 2) + 3, width), nn.LayerNorm(width))
        self.register_buffer('hann', torch.hann_window(256), persistent=False)

    def forward(self, voltage: Tensor) -> Tensor:
        x = fixed_voltage_transform(voltage)
        h = self.cnn(x[:, None])
        statistics = torch.stack((x.mean(-1), x.square().mean(-1), x.diff().abs().mean(-1)), -1)
        features = [h.mean(-1), h.amax(-1), statistics]
        if self.spectrum is not None:
            # Fixed uV scaling preserves amplitude without calibration statistics.
            spectrum = torch.fft.rfft(voltage.float() * self.hann / 50, dim=-1)
            features.append(self.spectrum(torch.log1p(spectrum.abs().square() / 256)))
        return self.output(torch.cat(features, -1))


class EnsembleBlock(nn.Module):
    """Alternate channel attention and causal within-channel time attention."""

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.channel = nn.TransformerEncoderLayer(width, 4, 4 * width,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.time = nn.TransformerEncoderLayer(width, 4, 4 * width,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True)

    def forward(self, h: Tensor) -> Tensor:
        h = self.channel(h.transpose(0, 1)).transpose(0, 1)
        mask = torch.ones(h.shape[1], h.shape[1], device=h.device, dtype=torch.bool).triu(1)
        return self.time(h, src_mask=mask)


class EndToEndOnset(nn.Module):
    """Map [channels, windows, 256] voltages to per-channel prefix onset logits."""

    def __init__(self, width: int = 64, layers: int = 2, spectral: bool = False,
                 dropout: float = .1) -> None:
        super().__init__()
        self.width = width
        self.tokenizer = SignalTokenizer(width, spectral)
        self.identity = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                      nn.GELU(), nn.Linear(width, width))
        self.identity_gate = nn.Parameter(torch.zeros(()))
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.blocks = nn.ModuleList([EnsembleBlock(width, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.onset = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 1))
        self.continuity = nn.Linear(width, 1)
        self.replacement = nn.Linear(width, 1)
        self.group = nn.Parameter(torch.zeros(2, width))

    def encode(self, windows: Tensor) -> Tensor:
        if windows.ndim != 3 or windows.shape[-1] != 256:
            raise ValueError('Expected [channels, windows, 256]')
        flat = windows.reshape(-1, 256)
        pieces = []
        for part in flat.split(128):
            pieces.append(checkpoint(self.tokenizer, part, use_reentrant=False)
                          if self.training else self.tokenizer(part))
        return torch.cat(pieces).reshape(*windows.shape[:2], self.width)

    def contextualize(self, tokens: Tensor, identity: Tensor | None = None) -> Tensor:
        h = tokens if identity is None else tokens + identity[:, None]
        length = h.shape[1]
        times = torch.arange(length, device=h.device).float()[:, None]
        rates = torch.exp(torch.arange(0, self.width, 2, device=h.device).float()
                          * (-math.log(10000.) / self.width))
        position = torch.zeros(length, self.width, device=h.device)
        position[:, 0::2] = torch.sin(times * rates)
        position[:, 1::2] = torch.cos(times * rates)
        h = torch.cat((self.cls.expand(1, length, -1), h), 0) + position.to(h.dtype)
        for block in self.blocks:
            h = checkpoint(block, h, use_reentrant=False) if self.training else block(h)
        return self.norm(h)

    def forward(self, windows: Tensor, baseline: Tensor | None = None) -> Tensor:
        identity = None
        if baseline is not None:
            if baseline.shape[0] != windows.shape[0]:
                raise ValueError('Baseline contacts must align with event contacts')
            identity = self.identity_gate.tanh() * self.identity(self.encode(baseline).mean(1))
        h = self.contextualize(self.encode(windows), identity)[1:]
        count = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype)[None, :, None]
        pooled = torch.cat((h[:, :1].expand_as(h), h, h.cumsum(1) / count), -1)
        return self.onset(pooled).squeeze(-1)

    def ssl_loss(self, anchor: Tensor, other: Tensor, donor: Tensor,
                 adjacent: float, replaced: Tensor) -> tuple[Tensor, dict]:
        """Both pretext tasks propagate gradients through tokenizer and all blocks."""
        a, b, d = self.encode(anchor), self.encode(other), self.encode(donor)
        half = a.shape[0] // 2
        pair = torch.cat((a[:half] + self.group[0], b[half:] + self.group[1]), 0)
        context = self.contextualize(pair)
        logit = self.continuity(context[0].mean(0)).squeeze()
        time_loss = F.binary_cross_entropy_with_logits(logit, logit.new_tensor(adjacent))
        corrupt = torch.where(replaced[:, None, None], d, a)
        channel_logits = self.replacement(self.contextualize(corrupt)[1:].mean(1)).squeeze(-1)
        # Balance replaced/unchanged classes rather than exploiting their prevalence.
        loss = F.binary_cross_entropy_with_logits(channel_logits, replaced.float(), reduction='none')
        replace_loss = .5 * (loss[replaced].mean() + loss[~replaced].mean())
        return time_loss + replace_loss, {'continuity_loss': float(time_loss.detach()),
                                         'replacement_loss': float(replace_loss.detach())}
