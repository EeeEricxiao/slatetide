"""Offline evaluation for slot logs and complete pages.

These functions compute estimators. They cannot establish exchangeability,
support, page identity, or absence of cross-slot effects from the input data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .policy import Float, Int, _indices, _real


def _values(a: ArrayLike, name: str, shape: tuple[int, ...]) -> Float:
    v = _real(a, name)
    if v.shape != shape or not np.isfinite(v).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return v


def _mean(v: Float) -> float:
    """Avoid overflowing the reduction when every contribution is finite."""
    scale = float(np.max(np.abs(v)))
    if not np.isfinite(scale):
        raise ArithmeticError("non-finite replay contributions")
    if scale > np.finfo(np.float64).max / len(v):
        return float((v / scale).mean()) * scale
    return float(v.mean())


def _catalog(
    marginals: ArrayLike, predictions: ArrayLike, context: ArrayLike
) -> tuple[Float, Float, Int]:
    m = _real(marginals, "marginals")
    if m.ndim != 3 or m.shape[1] != 3 or m.shape[2] < 3 or not m.shape[0]:
        raise ValueError("expected marginals with shape (contexts, 3, items)")
    if (
        not np.isfinite(m).all()
        or (m < 0.0).any()
        or np.max(m.sum(axis=1)) > 1.0 + 1e-7
        or not np.allclose(m.sum(axis=-1), 1.0, rtol=0.0, atol=1e-7)
    ):
        raise ValueError("invalid marginals for sampling without replacement")
    h = _values(predictions, "predictions", m.shape)
    x = _indices(context, "context", len(m))
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("context must be a nonempty vector")
    return m, h, x


@dataclass(frozen=True, slots=True, eq=False)
class Replay:
    """Aligned per-event contributions. The joint estimator uses a mean per slot."""

    direct: Float
    logged_prediction: Float
    reward: Float
    ratio: Float

    @property
    def dr(self) -> Float:
        """Augmented inverse probability or doubly robust contributions."""
        return self.direct + self.ratio * (self.reward - self.logged_prediction)

    @property
    def ips(self) -> Float:
        """Inverse propensity contributions."""
        return self.ratio * self.reward

    def summary(self) -> dict[str, float | None]:
        """Report means, with undefined self-normalization when all weights are zero."""
        v = self.ratio
        peak = float(v.max())
        # Both normalized estimators are invariant to a common scale. Directly
        # squaring the ratios can underflow even with full empirical support.
        scaled = v / peak if peak else v
        mass = float(scaled.sum())
        with np.errstate(over="raise", invalid="raise"):
            ips = _mean(self.ips)
            dr = _mean(self.dr)
            snips = float((scaled / mass) @ self.reward) if mass else None
        return {
            "logged": _mean(self.reward),
            "dm": _mean(self.direct),
            "ips": ips,
            "snips": snips,
            "dr": dr,
            "weight_mean": _mean(v),
            "peak": peak,
            "ess_fraction": mass**2 / (len(v) * float(scaled @ scaled)) if mass else 0.0,
        }


def slot_replay(
    marginals: ArrayLike,
    predictions: ArrayLike,
    *,
    context: ArrayLike,
    slot: ArrayLike,
    item: ArrayLike,
    reward: ArrayLike,
    propensity: ArrayLike,
) -> Replay:
    """Reweight the displayed item at its observed slot.

    Supply (contexts, 3, items) marginals and held-out predictions. Event
    columns are nonempty vectors of equal length with zero-based indices.
    The propensity is the logging probability for the displayed item at the
    given slot and context, either scalar or per row. Other items keep their
    conditional logging law. For joint replacement see :func:`joint_replay`.
    """
    m, h, x = _catalog(marginals, predictions, context)
    j = _indices(slot, "slot", 3)
    a = _indices(item, "item", m.shape[2])
    if j.shape != x.shape or a.shape != x.shape:
        raise ValueError("one slot and item per context index required")
    y = _values(reward, "reward", x.shape)
    p = _real(propensity, "propensity")
    if p.shape not in ((), x.shape) or not np.all((p > 0.0) & (p <= 1.0)):
        raise ValueError("logged slot probabilities must be in (0, 1]")
    with np.errstate(over="raise"):
        ratio = m[x, j, a] / p
    return Replay((m * h).sum(axis=-1)[x, j], h[x, j, a], y, ratio)


def joint_replay(
    marginals: ArrayLike,
    predictions: ArrayLike,
    *,
    context: ArrayLike,
    actions: ArrayLike,
    reward: ArrayLike,
    ratio: ArrayLike,
) -> Replay:
    """Reweight entire ordered triples. Rewards can depend on all three items.

    Supply joint target/logging density ratios aligned with the pages. For
    uniform sampling without replacement, use Policy.ratio. Do not multiply
    independent slot propensities. A slot-additive model serves as a control
    variate and is integrated using the target's own item marginals.
    """
    m, h, x = _catalog(marginals, predictions, context)
    a = _indices(actions, "actions", m.shape[2])
    if a.shape != (len(x), 3) or np.any(np.diff(np.sort(a, axis=1), axis=1) == 0):
        raise ValueError("each page must contain three distinct actions")
    y = _values(reward, "reward", a.shape)
    v = _values(ratio, "ratio", x.shape)
    if np.any(v < 0.0):
        raise ValueError("negative joint ratio")
    observed = h[x[:, None], np.arange(3), a].mean(axis=1)
    direct = (m * h).sum(axis=-1).mean(axis=1)
    return Replay(direct[x], observed, y.mean(axis=1), v)
