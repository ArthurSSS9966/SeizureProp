"""Baseline-only nonlinear calibration with an explicit onset gradient boundary.

This experimental frontend does not infer anatomical correspondences. Contact
order must be checked by the caller against its saved named montage.
"""
from __future__ import annotations

import copy

import torch
from torch import Tensor, nn


def freeze(module: nn.Module) -> nn.Module:
    """Freeze parameters and evaluation buffers; wrappers also enforce eval mode."""
    module.requires_grad_(False)
    return module.eval()


@torch.no_grad()
def baseline_context(tokens: Tensor) -> Tensor:
    """Return per-contact and patient context using support baseline only.

    Args:
        tokens: Clean frozen-encoder features [contacts, support seconds, width].
    """
    if tokens.ndim != 3 or tokens.shape[1] < 2 or not torch.isfinite(tokens).all():
        raise ValueError("Expected finite [contacts, >=2 baseline windows, width]")
    local = torch.cat((tokens.mean(1), tokens.std(1, unbiased=False)), -1)
    return torch.cat((local, local.mean(0, keepdim=True).expand_as(local)), -1)


class NonlinearBaselineAdapter(nn.Module):
    """Non-orthogonal residual feature mixing, conditioned on baseline context.

    Shared weights learn from baseline only. Each new patient's code has `width`
    free parameters. This restricts per-patient estimation burden, not the rank
    or orthogonality of the shared nonlinear transform.
    """

    def __init__(self, width: int, residual_limit: float = .25) -> None:
        super().__init__()
        self.width = width
        self.residual_limit = residual_limit
        self.context = nn.Sequential(nn.Linear(4 * width, width), nn.GELU())
        self.input = nn.Linear(3 * width, 2 * width)
        self.hidden = nn.Linear(2 * width, 2 * width)
        self.output = nn.Linear(2 * width, width)
        nn.init.normal_(self.output.weight, std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(self, tokens: Tensor, context: Tensor, patient_code: Tensor) -> Tensor:
        if (tokens.ndim != 3 or tokens.shape[-1] != self.width
                or context.shape != (tokens.shape[0], 4 * self.width)
                or patient_code.shape != (self.width,)):
            raise ValueError("Adapter feature/context/patient-code shapes disagree")
        ctx = self.context(context)[:, None].expand_as(tokens)
        code = patient_code[None, None].expand_as(tokens)
        h = torch.nn.functional.gelu(self.input(torch.cat((tokens, ctx, code), -1)))
        h = h + torch.nn.functional.gelu(self.hidden(h))
        return tokens + self.residual_limit * self.output(h).tanh()


class PatientCalibration(nn.Module):
    """Immutable deployment state, including explicit QC identity fallback."""

    def __init__(self, adapter: NonlinearBaselineAdapter, context: Tensor,
                 patient_code: Tensor, usable: Tensor, names: list[str]) -> None:
        super().__init__()
        if len(names) != len(set(names)) or len(names) != context.shape[0]:
            raise ValueError("Calibration needs unique ordered physical channel names")
        if usable.shape != (len(names),):
            raise ValueError("QC mask must preserve every named output channel")
        self.adapter = freeze(copy.deepcopy(adapter))
        self.register_buffer("context", context.detach().clone())
        self.register_buffer("patient_code", patient_code.detach().clone())
        self.register_buffer("usable", usable.detach().bool().clone())
        self.names = tuple(names)
        self.train(False)

    def train(self, mode: bool = True) -> PatientCalibration:
        super().train(False)
        return self

    def forward(self, tokens: Tensor, names: list[str]) -> Tensor:
        if tuple(names) != self.names:
            raise ValueError("Event montage differs from calibrated channel order")
        adapted = self.adapter(tokens, self.context, self.patient_code)
        return torch.where(self.usable[:, None, None], adapted, tokens)


class CalibratedOnset(nn.Module):
    """Only decoder parameters can receive an onset-training update.

    The encoder accepts arbitrary caller-defined raw input and returns tokens.
    Calibration is immutable. Freeze mode is enforced even after `.train()`.
    """

    def __init__(self, encoder: nn.Module, calibration: PatientCalibration,
                 decoder: nn.Module) -> None:
        super().__init__()
        self.encoder = freeze(encoder)
        self.calibration = freeze(calibration)
        self.decoder = decoder

    def train(self, mode: bool = True) -> CalibratedOnset:
        super().train(mode)
        self.encoder.eval()
        self.calibration.eval()
        return self

    def forward(self, inputs: Tensor, names: list[str]) -> Tensor:
        with torch.no_grad():
            tokens = self.calibration(self.encoder(inputs), names)
        return self.decoder(tokens.detach())


class BaselinePredictor(nn.Module):
    """Stable clean-feature reference: predict the next nonoverlapping window."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Linear(2 * width, width))

    def forward(self, tokens: Tensor) -> Tensor:
        return self.net(tokens)
