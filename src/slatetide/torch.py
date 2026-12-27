"""Optional first-order CPU autograd layer. Importing slatetide needs only NumPy."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch
from torch.autograd.function import once_differentiable

from .policy import Policy, solve


class _Context(Protocol):
    policy: Policy


class _Expose(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _Context, scores: torch.Tensor, budget: float, floor: float
    ) -> torch.Tensor:
        if scores.device.type != "cpu" or scores.dtype not in (torch.float32, torch.float64):
            raise TypeError("use CPU float32 or float64 scores")
        if torch.is_tensor(budget) or torch.is_tensor(floor):
            raise TypeError("pass fixed scalar budget and floor, not tensors")
        p = solve(scores.detach().resolve_neg().numpy(), budget, floor=floor)
        ctx.policy = p
        return torch.tensor(p.marginals, dtype=scores.dtype, device="cpu")

    @staticmethod
    @once_differentiable
    def backward(ctx: _Context, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        vjp = ctx.policy.pullback(grad.detach().resolve_neg().numpy())
        return torch.tensor(vjp, dtype=grad.dtype, device="cpu"), None, None


# torch.autograd.Function.apply is variadic. Bind the signature defined above.
_apply: Callable[[torch.Tensor, float, float], torch.Tensor] = _Expose.apply


def exposure(scores: torch.Tensor, budget: float, *, floor: float = 0.05) -> torch.Tensor:
    """Return differentiable item marginals for a batch of three-slot policies.

    The shape and dtype match `scores`. Only scores receive gradients.
    The implementation uses a first-order, frozen-active-set derivative.
    """
    return _apply(scores, budget, floor)
