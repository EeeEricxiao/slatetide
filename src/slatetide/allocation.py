"""One expected linear exposure requirement, shared across contexts."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .policy import Float, Int, Policy, _bound, _real, solve

_CREDIT_EPS = 2e-12


@dataclass(frozen=True, slots=True, eq=False)
class Allocation:
    """An executable mixture of at most two feasible page policies.

    Each draw first chooses a policy, then samples all three items from it.
    The endpoints may have adjusted scores. `score` uses the original scores,
    averaged over slots and contexts. `gap` is the estimated difference to
    a Lagrangian upper bound, in those same units. `price` multiplies one
    unit of credit. It is None on the maximum-credit face solved directly.
    `effective_minimum` exposes roundoff-level adjustments to the target.
    """

    low: Policy
    high: Policy
    high_fraction: float
    credit: float
    maximum: float
    effective_minimum: float
    score: float
    price: float | None
    gap: float
    iterations: int

    @property
    def marginals(self) -> Float:
        """Placement probabilities, in the shape of the original scores."""
        t = self.high_fraction
        return (1 - t) * self.low.marginals + t * self.high.marginals

    def ratio(self, actions: ArrayLike, *, context: ArrayLike | None = None) -> Float:
        """Full mixture density ratio with respect to uniform distinct pages."""
        t = self.high_fraction
        if t == 0:
            return self.low.ratio(actions, context=context)
        if t == 1:
            return self.high.ratio(actions, context=context)
        return (1 - t) * self.low.ratio(actions, context=context) + t * self.high.ratio(
            actions, context=context
        )

    def joint_divergence(self) -> Float:
        """Per-context chi-square divergence. May run a pair of rank sweeps."""
        t = self.high_fraction
        if t == 0:
            return self.low.divergence
        if t == 1:
            return self.high.divergence
        d = (1 - t) * self.low.divergence + t * self.high.divergence
        return np.asarray(
            np.maximum(d - t * (1 - t) * self.low.squared_distance(self.high), 0.0)
        )

    def sample(
        self,
        count: int = 1,
        *,
        rng: int | np.random.Generator | None = None,
    ) -> Int:
        """Choose the component once per draw, independently for each context."""
        t = self.high_fraction
        if t == 0:
            return self.low.sample(count, rng=rng)
        if t == 1:
            return self.high.sample(count, rng=rng)
        k = operator.index(count)
        if k < 0:
            raise ValueError("count must be nonnegative")
        u = np.random.default_rng(rng).random((*self.low.shape, k, 4))
        return np.where(u[..., :1] < t, self.high.icdf(u[..., 1:]), self.low.icdf(u[..., 1:]))


@dataclass(frozen=True, slots=True)
class _Point:
    policy: Policy
    credit: float
    value: float


def _weights(shape: tuple[int, ...], supplied: ArrayLike | None) -> Float:
    if supplied is None:
        return np.full(shape, 1.0 / math.prod(shape))
    a = _real(supplied, "context_weights")
    if a.shape != shape or not np.isfinite(a).all() or np.any(a < 0.0) or not a.max() > 0:
        raise ValueError(
            "context_weights must match the batch, be nonnegative and have positive mass"
        )
    w = a / a.max()
    return np.asarray(w / w.sum(), dtype=np.float64)


def allocate(
    scores: ArrayLike,
    budget: float,
    *,
    credit: ArrayLike,
    minimum: float,
    floor: float = 0.05,
    context_weights: ArrayLike | None = None,
    tolerance: float = 1e-8,
    max_iter: int = 64,
) -> Allocation:
    """Maximize expected score subject to a minimum expected exposure credit.

    Each context retains its own chi-square budget and uniform floor. The
    requirement is on the weighted mean of all placements, averaged across
    the three slots. For example, use a length-n Boolean group mask as
    `credit` and `minimum=0.3` to reserve 30% of expected placements.

    Credit in [0,1] broadcasts to the score shape. Context weights have the
    batch shape and are normalized, defaulting to uniform over contexts.
    `tolerance` bounds the numerical primal-dual gap in multiples of the
    largest within-slot score range. Credit comparisons use absolute
    tolerance 2e-12. See study/allocation.md for assumptions and limits.
    """
    goal = _bound(minimum, "minimum")
    tol = _bound(tolerance, "tolerance")
    limit = operator.index(max_iter)
    if not 0 <= goal <= 1:
        raise ValueError("minimum must be in [0, 1]")
    if not math.isfinite(tol) or tol <= 0 or limit < 1:
        raise ValueError("tolerance must be finite and positive and max_iter at least one")
    free = solve(scores, budget, floor=floor)
    x = free.scores
    w = _weights(free.shape, context_weights)
    raw = np.asarray(credit)
    c = np.broadcast_to(
        raw.astype(float) if raw.dtype.kind == "b" else _real(raw, "credit"), x.shape
    )
    if not np.all((c >= 0) & (c <= 1)):
        raise ValueError("credit must lie in [0, 1]")

    # Removing a constant per slot also keeps the dual gap informative
    # when the original scores share a large common offset.
    cost = x - x.max(axis=-1, keepdims=True)
    scale = float(-cost.min()) or 1.0
    cost /= scale
    direction = c - c.max(axis=-1, keepdims=True)

    def average(marginals: Float, values: Float) -> float:
        per_context = (marginals * values).sum(axis=-1).mean(axis=-1)
        return float(np.sum(w * per_context))

    def point(policy: Policy) -> _Point:
        return _Point(
            policy, min(1.0, average(policy.marginals, c)), average(policy.marginals, cost)
        )

    lo = point(free)
    hi = point(solve(c, free.budget, floor=free.floor))
    maximum = hi.credit
    if maximum < goal - _CREDIT_EPS:
        raise ValueError(f"minimum {goal:g} exceeds maximum attainable credit {maximum:.12g}")

    # Keep the score conversion independent of the dual normalization.
    # A huge, constant slot offset can otherwise overflow a mean.
    magnitude = float(np.max(np.abs(x))) or 1.0

    def finish(
        left: _Point, right: _Point, t: float, price: float | None, gap: float, steps: int
    ) -> Allocation:
        m = (1 - t) * left.policy.marginals + t * right.policy.marginals
        value = average(m, x / magnitude) * magnitude
        received = min(1.0, average(m, c))
        amount = None if price is None else price * scale
        error = max(0.0, gap) * scale
        if not all(map(math.isfinite, (value, amount or 0.0, error))):
            raise ArithmeticError("output out of range, rescale the scores")
        if received < goal - _CREDIT_EPS:
            raise ArithmeticError("could not resolve the exposure minimum")
        return Allocation(
            left.policy,
            right.policy,
            t,
            received,
            maximum,
            maximum if price is None else min(goal, received),
            value,
            amount,
            error,
            steps,
        )

    if lo.credit >= goal - _CREDIT_EPS:
        return finish(lo, lo, 0.0, 0.0, 0.0, 0)
    # At maximum credit, every positively weighted context must reach
    # its own maximum. A single common price might have to be infinite.
    if goal >= maximum - 32 * np.finfo(float).eps:
        capped = hi.policy
        pinned = (
            (capped.mode == "interior")
            | (capped.active == 1)
            | (capped.divergence >= free.budget * (1 - 32 * np.finfo(float).eps))
        )
        fixed = (capped.mode == "uniform") | (w == 0)
        if np.all(pinned):
            return finish(hi, hi, 0.0, None, 0.0, 0)
        # Credit-neutral contexts keep their original optimizer. For ties
        # with budget slack, find the utility optimizer on the top plateau.
        pending = ~(pinned | fixed)
        adjusted = np.where(fixed[..., None, None], x, c)
        slope = 1.0
        for step in range(1, limit + 1):
            adjusted = np.where(pending[..., None, None], cost / slope + direction, adjusted)
            endpoint = point(solve(adjusted, free.budget, floor=free.floor))
            delta = (
                ((endpoint.policy.marginals - capped.marginals) * c).sum(axis=-1).mean(axis=-1)
            )
            pending &= np.abs(delta) > _CREDIT_EPS / 4
            if not np.any(pending):
                return finish(endpoint, endpoint, 0.0, None, 0.0, step)
            slope *= 2
            if not math.isfinite(slope) or slope * np.finfo(float).eps > tol:
                break
        raise ArithmeticError("could not resolve the maximum-credit face")

    dual, price = lo.value, 0.0
    for iteration in range(limit + 1):
        width = hi.credit - lo.credit
        if width <= 0.0:
            raise ArithmeticError("could not separate the exposure endpoints")
        mix = min(1.0, max(0.0, (goal - lo.credit) / width))
        primal = (1 - mix) * lo.value + mix * hi.value
        gap = dual + price * max(0.0, goal - hi.credit) - primal
        if gap < -1e-10:
            raise ArithmeticError("negative duality gap, rescale the problem")
        if gap <= tol:
            return finish(lo, hi, mix, price, gap, iteration)
        if iteration == limit:
            break
        # At the intersection of the endpoints' dual lines, ask the
        # ordinary per-context optimizer for a new supporting policy.
        slope = (lo.value - hi.value) / width
        if not 0 < slope < math.inf:
            raise ArithmeticError("unresolved exposure price")
        normal = max(1.0, slope)
        adjusted = cost / normal + (slope / normal) * direction
        probe = point(solve(adjusted, free.budget, floor=free.floor))
        # A returned optimizer also solves the problem at its own credit.
        # Do not divide by a vanishing width at a tied maximum.
        if goal - _CREDIT_EPS <= probe.credit <= goal:
            return finish(probe, probe, 0.0, slope, 0.0, iteration + 1)
        upper = probe.value + slope * (probe.credit - goal)
        if upper < dual:
            dual, price = upper, slope
        if probe.credit < goal:
            lo = probe
        else:
            hi = probe
    raise ArithmeticError("could not certify the exposure goal within max_iter")
