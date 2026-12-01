"""Label-free support adaptation; no onset optimizer owns these parameters."""
from __future__ import annotations

import copy

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def freeze(module: nn.Module) -> nn.Module:
    module.requires_grad_(False)
    return module.eval()


def split_support(x: Tensor) -> tuple[Tensor, Tensor]:
    """Contiguous support split with a two-window gap; no overlapping windows."""
    if x.ndim != 3 or x.shape[1] < 10 or not torch.isfinite(x).all():
        raise ValueError("Support needs >=10 finite nonoverlapping seconds")
    cut = int(x.shape[1] * .7)
    return x[:, :cut], x[:, cut + 2:]


@torch.no_grad()
def support_context(background: Tensor, seizure: Tensor | None) -> Tensor:
    """Per-contact moments, with patient pooled moments and seizure availability.

    Only fitting blocks enter context, never the query event or support holdout.
    Physical channel correspondence is retained; no patient/contact lookup.
    """
    bg = torch.cat((background.mean(1), background.std(1, unbiased=False)), -1)
    sz = torch.zeros_like(bg) if seizure is None else torch.cat(
        (seizure.mean(1), seizure.std(1, unbiased=False)), -1)
    local = torch.cat((bg, sz), -1)
    return torch.cat((local, local.mean(0, keepdim=True).expand_as(local),
                      local.new_full((len(local), 1), float(seizure is not None))), -1)


class SeizureAdapter(nn.Module):
    """Nonlinear bounded residual mapping with a small free patient code."""

    def __init__(self, width: int = 128, limit: float = 1.) -> None:
        super().__init__()
        self.width, self.limit = width, limit
        self.context = nn.Sequential(nn.Linear(8 * width + 1, width), nn.GELU())
        self.mapping = nn.Sequential(nn.Linear(3 * width, 2 * width), nn.GELU(),
                                     nn.Linear(2 * width, 2 * width), nn.GELU(),
                                     nn.Linear(2 * width, width))
        nn.init.normal_(self.mapping[-1].weight, std=1e-3)
        nn.init.zeros_(self.mapping[-1].bias)

    def forward(self, x: Tensor, context: Tensor, code: Tensor) -> Tensor:
        if (x.ndim != 3 or x.shape[-1] != self.width or
                context.shape != (len(x), 8 * self.width + 1) or
                code.shape != (self.width,)):
            raise ValueError("Token/context/code dimensions disagree")
        ctx = self.context(context)[:, None].expand_as(x)
        phi = code[None, None].expand_as(x)
        return x + self.limit * self.mapping(torch.cat((x, ctx, phi), -1)).tanh()


def adaptation_loss(adapter: SeizureAdapter, code: Tensor, clean: Tensor,
                    context: Tensor, mask: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
    """Recover masked feature coordinates to detached clean targets.

    Clean identity and temporal-change penalties preserve signal information.
    The corrupted input never contains the masked clean coordinates. No labels
    or decoder are accepted. The context is estimated on the support fit block.
    """
    if mask.dtype != torch.bool or mask.shape != clean.shape or not mask.any():
        raise ValueError("A nonempty explicit mask is required")
    target = clean.detach()
    corrupt = target.masked_fill(mask, 0.)
    restored = adapter(corrupt, context.detach(), code)
    intact = adapter(target, context.detach(), code)
    reconstruction = (restored[mask] - target[mask]).square().mean()
    preservation = F.mse_loss(intact, target)
    change = F.mse_loss(intact.diff(dim=1), target.diff(dim=1))
    regularization = code.square().mean()
    total = reconstruction + preservation + .5 * change + .01 * regularization
    return total, dict(reconstruction=reconstruction, preservation=preservation,
                       temporal_change=change, code_penalty=regularization)


class PatientState(nn.Module):
    """Frozen calibrated state; onset gradients cannot cross this boundary."""

    def __init__(self, adapter: SeizureAdapter, context: Tensor, code: Tensor,
                 usable: Tensor, names: list[str]) -> None:
        super().__init__()
        if len(set(names)) != len(names) or len(names) != len(context):
            raise ValueError("Unique named physical contacts are required")
        self.adapter = freeze(copy.deepcopy(adapter))
        self.register_buffer("context", context.detach().clone())
        self.register_buffer("code", code.detach().clone())
        self.register_buffer("usable", usable.detach().bool().clone())
        self.names = tuple(names)
        self.train(False)

    def train(self, mode: bool = True) -> PatientState:
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, x: Tensor, names: list[str]) -> Tensor:
        if tuple(names) != self.names:
            raise ValueError("Support/query physical channel ordering differs")
        out = self.adapter(x.detach(), self.context, self.code)
        return torch.where(self.usable[:, None, None], out, x.detach())


class OnsetHead(nn.Module):
    """Capacity-matched decoder for frozen original/adapted/context features."""

    def __init__(self, width: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7 * width, width), nn.GELU(),
                                 nn.Dropout(.1), nn.Linear(width, 1))

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features.detach()).squeeze(-1)
