"""Slow independent oracle using dense triples and a scalar bisection."""

import itertools
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=24)
def triples(n):
    return np.array(list(itertools.permutations(range(n), 3)))


def project(weights, slates, n):
    return np.stack([np.bincount(col, weights=weights, minlength=n) for col in slates.T])


def exhaustive(scores, budget, floor):
    s = triples(scores.shape[1])
    g = scores[np.arange(3), s].sum(axis=1)
    m = g.size
    q = np.full(m, 1 / m)
    if budget == 0.0 or floor == 1.0 or g.max() == g.min():
        return q
    top = g == g.max()
    if budget >= (1 - floor) ** 2 * (m / top.sum() - 1):
        return floor / m + (1 - floor) * top / top.sum()
    # Monotone scalar search in unnormalized score units.
    upper = g.max()
    lower = g.min() - (np.ptp(g) / np.sqrt(budget) + 1)
    for _ in range(100):
        t = (lower + upper) * 0.5
        v = np.maximum(g - t, 0)
        if not v.sum():
            upper = t
            continue
        q = floor / m + (1 - floor) * v / v.sum()
        if ((m * q - 1) ** 2).mean() > budget:
            upper = t
        else:
            lower = t
    return q
