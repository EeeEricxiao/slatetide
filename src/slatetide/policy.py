"""Second-moment constrained policies over ordered triples, with no replacement."""

from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core

Float = NDArray[np.float64]
Int = NDArray[np.int32]
_EXPOSE, _PULLBACK, _SAMPLE, _RATIO = range(4)
_MODES = np.array(["uniform", "interior", "maxima"])


def _real(array: ArrayLike, name: str) -> Float:
    a = np.asarray(array)
    if a.dtype.kind not in "fiu":
        raise TypeError(f"{name} must be a real numeric array")
    return np.asarray(a, dtype=np.float64)


def _indices(array: ArrayLike, name: str, bound: int) -> Int:
    a = np.asarray(array)
    if a.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers")
    if np.any(a < 0) or np.any(a >= bound):
        raise ValueError(f"{name} must be in [0, {bound})")
    return a.astype(np.int32, copy=False)


def _bound(value: float, name: str) -> float:
    a = np.asarray(value)
    if a.ndim or a.dtype.kind not in "fiu":
        raise TypeError(f"{name} must be a real scalar")
    return float(a)


@dataclass(frozen=True, slots=True, eq=False)
class Policy:
    """A batch of immutable, executable distributions.

    Use :func:`solve` to create a policy. Array fields have leading batch
    dimensions. `marginals[..., j, i]` is the probability of placing item i
    in slot j. `active` counts slates receiving probability above the floor
    (all slates in uniform mode). `peak` and `divergence` refer to joint
    density ratios, relative to the uniform law over distinct triples.
    """

    scores: Float
    budget: float
    floor: float
    marginals: Float
    _stats: Float

    @property
    def shape(self) -> tuple[int, ...]:
        """Batch dimensions, excluding the slot and item axes."""
        return self.scores.shape[:-2]

    @property
    def items(self) -> int:
        return int(self.scores.shape[-1])

    @property
    def slates(self) -> int:
        n = self.items
        return n * (n - 1) * (n - 2)

    @property
    def mode(self) -> NDArray[np.str_] | np.str_:
        """Uniform, interior or concentrated on the maxima plus the floor."""
        return _MODES[self._stats[..., 0].astype(np.int32)]

    @property
    def passes(self) -> Int:
        return self._stats[..., 1].astype(np.int32)

    @property
    def active(self) -> NDArray[np.int64]:
        return self._stats[..., 2].astype(np.int64)

    @property
    def divergence(self) -> Float:
        """Pearson chi-square divergence achieved by the joint policy."""
        return self._stats[..., 3]

    @property
    def peak(self) -> Float:
        """Largest joint density ratio over all valid slates."""
        return self._stats[..., 4]

    @property
    def ess_fraction(self) -> Float | np.float64:
        """Reciprocal population second moment under uniform logging."""
        return 1.0 / (1.0 + self.divergence)

    @property
    def objective(self) -> Float | np.float64:
        """Expected *sum* of the supplied scores under this policy."""
        value: Float | np.float64 = np.sum(self.scores * self.marginals, axis=(-2, -1))
        return value

    def _run(self, op: int, query: bytes) -> bytes:
        return _core.run(op, self.items, self.budget, self.floor, self.scores.tobytes(), query)

    def _extra(self, a: Int | Float, name: str) -> tuple[int, ...]:
        if (
            a.ndim <= len(self.shape)
            or a.shape[: len(self.shape)] != self.shape
            or a.shape[-1] != 3
        ):
            raise ValueError(f"{name} must have shape {self.shape} + (..., 3)")
        return a.shape[len(self.shape) : -1]

    def icdf(self, uniforms: ArrayLike) -> Int:
        """Conditional inverse CDF. Supply three uniforms in [0,1) per draw.

        Input shape is `policy.shape + (*draw_axes, 3)`. Slots zero and two
        visit items in index order. Slot one visits descending scores with
        smaller indices first on ties. Output uses zero-based item indices.
        """
        u = _real(uniforms, "uniforms")
        self._extra(u, "uniforms")
        raw = self._run(_SAMPLE, u.tobytes())
        return np.frombuffer(raw, dtype=np.int32).reshape(u.shape)

    def sample(
        self,
        count: int = 1,
        *,
        rng: int | np.random.Generator | None = None,
    ) -> Int:
        """Draw `count` independent ordered triples from each policy."""
        k = operator.index(count)
        if k < 0:
            raise ValueError("count must be nonnegative")
        return self.icdf(np.random.default_rng(rng).random((*self.shape, k, 3)))

    def ratio(self, actions: ArrayLike, *, context: ArrayLike | None = None) -> Float:
        """Joint probability divided by 1/M. Repeated items have zero probability.

        By default, actions have shape `policy.shape + (*draw_axes, 3)`.
        For a ragged log, pass a `context` array of flat policy indices with
        the same shape as `actions[..., 0]`. Each row is assigned to the
        corresponding policy in row-major order. Both inputs are zero-based.
        """
        a = _indices(actions, "actions", self.items)
        batch = self.scores.size // (3 * self.items)
        if batch > np.iinfo(np.int32).max:
            raise ValueError("too many policies for int32 indices")
        order = None
        if context is None:
            self._extra(a, "actions")
            ix = np.repeat(np.arange(batch, dtype=np.int32), a.size // (3 * batch))
        else:
            ix = _indices(context, "context", batch)
            if a.shape != (*ix.shape, 3):
                raise ValueError("context must have the leading shape of actions")
            ix = ix.reshape(-1)
            if np.any(ix[1:] < ix[:-1]):
                order = np.argsort(ix, kind="stable")
        query = np.column_stack((ix, a.reshape(-1, 3)))
        if order is not None:
            query = query[order]
        raw = self._run(_RATIO, query.tobytes())
        ratio = np.frombuffer(raw, dtype=np.float64)
        if order is not None:
            restored = np.empty_like(ratio)
            restored[order] = ratio
            ratio = restored
        return ratio.reshape(a.shape[:-1])

    def squared_distance(self, other: Policy) -> Float:
        """E_uniform[(ratio_self - ratio_other)**2] on ordered triples.

        The two policies must have the same batch shape and item order.
        A pair of rank sweeps integrates the squared difference directly.
        Counting policy construction separately, integration needs
        O(n**2 log n) time and O(n) scratch space per pair.
        """
        if self.scores.shape != other.scores.shape:
            raise ValueError("policy shapes must agree")
        data = _core.dist2(
            self.items,
            self.budget,
            self.floor,
            self.scores.tobytes(),
            other.budget,
            other.floor,
            other.scores.tobytes(),
        )
        return np.frombuffer(data, dtype=np.float64).reshape(self.shape)

    def interference(self, other: Policy | None = None) -> Float:
        """Per-position RMS residual ratio after conditioning on the focal item.

        The default comparator is uniform. Under uniform distinct logging,
        multiply by the within-item RMS change in conditional mean click
        probability to bound the slot-versus-joint contrast gap. For a
        population bound, pool **squared** norms before the square root.
        """
        if other is None:
            joint = self.divergence
            diff = self.marginals - 1.0 / self.items
        else:
            joint = self.squared_distance(other)
            diff = self.marginals - other.marginals
        residual = joint[..., None] - self.items * np.sum(diff**2, axis=-1)
        if np.any(residual < -1e-10 * np.maximum(1.0, joint[..., None])):
            raise ArithmeticError("marginal contrast exceeds joint contrast")
        return np.asarray(np.sqrt(np.maximum(residual, 0.0)))

    def pullback(self, cotangent: ArrayLike) -> Float:
        """Differentiate an inner product with the item marginals.

        Returns J.T @ cotangent with respect to the scores at fixed budget
        and floor. Uses the positive support at a threshold, with a zero
        convention for uniform and saturated policies. See the method note
        for boundaries where the true map is not differentiable.
        """
        h = _real(cotangent, "cotangent")
        if h.shape != self.scores.shape:
            raise ValueError("cotangent and scores must have identical shapes")
        raw = self._run(_PULLBACK, h.tobytes())
        return np.frombuffer(raw, dtype=np.float64).reshape(h.shape)


def solve(scores: ArrayLike, budget: float, *, floor: float = 0.05) -> Policy:
    """Maximize additive slate scores under a joint chi-square budget.

    `scores` is a real array with shape `(..., 3, n)` and n >= 3. Higher
    scores are better. Each slate contains three different items.
    With M possible slates, the constraints are

    * `M * sum(q**2) - 1 <= budget` and
    * `q[s] >= floor / M` for every valid slate.

    The exploration floor and budget are scalars shared across a batch.
    The input is copied to contiguous binary64 storage. The native pass
    releases the GIL. The result has no dependency on the caller's arrays.
    """
    x = _real(scores, "scores")
    if x.ndim < 2 or x.shape[-2] != 3 or not x.size:
        raise ValueError("scores must have nonempty shape (..., 3, n)")
    b, f = _bound(budget, "budget"), _bound(floor, "floor")
    data = x.tobytes()
    n = x.shape[-1]
    raw = _core.run(_EXPOSE, n, b, f, data, b"")
    packed = np.frombuffer(raw, dtype=np.float64).reshape(*x.shape[:-2], 3 * n + 5)
    snapshot = np.frombuffer(data, dtype=np.float64).reshape(x.shape)
    marginals = packed[..., : 3 * n].reshape(x.shape)
    return Policy(snapshot, b, f, marginals, packed[..., -5:])
