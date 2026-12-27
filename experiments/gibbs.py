"""Exact Gibbs control over ordered, distinct triples at a matched second moment.

All operations are linear in the number of items per temperature evaluation.
Outside masses combine disjoint sets, avoiding subtractive inclusion-exclusion.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from slatetide import Policy


def _before(x):
    out = np.empty_like(x)
    out[:, 0] = -np.inf
    out[:, 1:] = np.logaddexp.accumulate(x[:, :-1], axis=1)
    return out


def _side(y, z):
    """Log masses of singletons and ordered pairs strictly to the left."""
    u = _before(y)
    v = _before(z)
    pairs = _before(np.logaddexp(u + z, v + y))
    return u, v, pairs


def _outside(y, z):
    """Ordered pair partition omitting the focal index."""
    u, v, left = _side(y, z)
    a, b, right = (t[:, ::-1] for t in _side(y[:, ::-1], z[:, ::-1]))
    across = np.logaddexp(u + b, v + a)
    return np.logaddexp(np.logaddexp(left, right), across)


def _partition(x):
    return np.logaddexp.reduce(x[:, 0] + _outside(x[:, 1], x[:, 2]), axis=1)


def _best(z):
    order = np.argsort(-z, axis=-1, kind="stable")[:, :, :3]
    high = np.full(len(z), -np.inf)
    for ranks in itertools.product(range(3), repeat=3):
        a = order[:, np.arange(3), ranks]
        valid = (a[:, 0] != a[:, 1]) & (a[:, 0] != a[:, 2]) & (a[:, 1] != a[:, 2])
        value = np.take_along_axis(z, a[..., None], axis=2).sum(axis=(1, 2))
        high = np.maximum(high, np.where(valid, value, -np.inf))
    return high


def _log_moment(z, log_size):
    return log_size + _partition(z * 2) - 2 * _partition(z)


def _adjust(x, target, log_size):
    lo = np.zeros(len(x))
    hi = np.ones(len(x))

    def evaluate(temp):
        return _log_moment(x * temp[:, None, None], log_size)

    for _ in range(40):
        below = evaluate(hi) < target
        if not np.any(below):
            break
        hi[below] *= 2
    else:
        raise ArithmeticError("could not bracket Gibbs temperature")
    for _ in range(52):
        mid = (lo + hi) * 0.5
        below = evaluate(mid) < target
        lo[below] = mid[below]
        hi[~below] = mid[~below]
    return x * ((lo + hi) * 0.5)[:, None, None]


@dataclass(frozen=True)
class Gibbs:
    reference: Policy
    marginals: np.ndarray
    divergence: np.ndarray
    peak: np.ndarray
    logits: np.ndarray
    log_norm: np.ndarray
    interior: np.ndarray

    def ratio(self, actions, *, context):
        a = np.asarray(actions)
        ix = np.asarray(context)
        if ix.ndim != 1 or a.shape != (len(ix), 3):
            raise ValueError("expected a flat event log")
        z = self.logits[ix[:, None], np.arange(3), a].sum(axis=1)
        free = self.reference.slates * np.exp(z - self.log_norm[ix])
        ratio = self.reference.floor + (1.0 - self.reference.floor) * free
        plateau = ~self.interior[ix]
        if plateau.any():
            ratio[plateau] = self.reference.ratio(a[plateau], context=ix[plateau])
        distinct = (np.diff(np.sort(a, axis=1), axis=1) != 0).all(axis=1)
        return np.where(distinct, ratio, 0.0)


def match(reference: Policy) -> Gibbs:
    """Match the quadratic policy's floor and per-context chi-square allowance.

    Uniform and saturated cases are shared by the two policy families. In all
    other cases solve log M + log Z(2t) - 2 log Z(t) = log(1 + B / (1-e)^2).
    """
    if len(reference.shape) != 1:
        raise ValueError("expected a single batch axis")
    active = reference.mode == "interior"
    n = reference.items
    e = reference.floor
    log_size = np.log(reference.slates)
    marginal = reference.marginals.copy()
    div = reference.divergence.copy()
    peak = reference.peak.copy()
    logits = np.zeros_like(reference.scores)
    normalizer = np.full(len(active), log_size)
    if np.any(active):
        x = reference.scores[active]
        x = x - x.max(axis=2, keepdims=True)
        x /= -x.min(axis=(1, 2), keepdims=True)
        target = np.log1p(reference.budget / (1 - e) ** 2)
        z = _adjust(x, target, log_size)
        norm = _partition(z)
        logits[active] = z
        normalizer[active] = norm
        for j in range(3):
            pair = _outside(z[:, (j + 1) % 3], z[:, (j + 2) % 3])
            m = np.exp(z[:, j] + pair - norm[:, None])
            marginal[active, j] = e / n + (1 - e) * m
        div[active] = (1 - e) ** 2 * np.expm1(_log_moment(z, log_size))
        peak[active] = e + (1 - e) * np.exp(log_size + _best(z) - norm)
    np.testing.assert_allclose(div, reference.divergence, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(marginal.sum(axis=-1), 1.0, rtol=1e-10)
    return Gibbs(reference, marginal, div, peak, logits, normalizer, active)
