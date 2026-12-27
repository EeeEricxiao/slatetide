"""Optional first-order CPU autograd layer. Importing slatetide needs only NumPy."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from .policy import solve


class _Expose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, budget, floor):
        if scores.device.type != "cpu" or scores.dtype not in (torch.float32, torch.float64):
            raise TypeError("use CPU float32 or float64 scores")
        if torch.is_tensor(budget) or torch.is_tensor(floor):
            raise TypeError("pass fixed scalar budget and floor, not tensors")
        p = solve(scores.detach().resolve_neg().numpy(), budget, floor=floor)
        ctx.policy = p
        return torch.tensor(p.marginals, dtype=scores.dtype, device="cpu")

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        vjp = ctx.policy.pullback(grad.detach().resolve_neg().numpy())
        return torch.tensor(vjp, dtype=grad.dtype, device="cpu"), None, None


def exposure(scores: torch.Tensor, budget: float, *, floor: float = 0.05) -> torch.Tensor:
    """Return differentiable item marginals for a batch of three-slot policies.

    The shape and dtype match `scores`. Only scores receive gradients.
    The implementation uses a first-order, frozen-active-set derivative.
    """
    return _Expose.apply(scores, budget, floor)
