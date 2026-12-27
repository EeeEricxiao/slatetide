import itertools

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from oracle import exhaustive, triples

from slatetide import solve


@pytest.mark.parametrize("budget,floor", [(0, 0), (1, 0), (4, 0.1), (900, 0), (900, 0.3)])
def test_every_nonzero_conditional_interval(budget, floor):
    n = 7
    x = np.random.default_rng(71).integers(-2, 5, size=(3, n))
    p = solve(x, budget, floor=floor)
    joint = np.zeros((n, n, n))
    joint[tuple(triples(n).T)] = exhaustive(x, budget, floor)
    order = [np.arange(n), np.argsort(-x[1], kind="stable"), np.arange(n)]
    u, targets = [], []
    for action in triples(n):
        if joint[tuple(action)] == 0:
            continue
        variates = []
        for j, item in enumerate(action):
            tail = joint[tuple(action[:j])]
            probs = tail.reshape(n, -1).sum(axis=-1) / tail.sum()
            rank = np.flatnonzero(order[j] == item)[0]
            variates.append(probs[order[j][:rank]].sum() + probs[item] * 0.5)
        targets.append(action)
        u.append(variates)
    assert_array_equal(p.icdf(u), targets)
    extremes = list(itertools.product([0.0, np.nextafter(1.0, 0.0)], repeat=3))
    assert np.all(p.ratio(p.icdf(extremes)) > 0)


def test_empirical_draws_track_joint_distribution():
    p = solve(np.random.default_rng(42).normal(size=(2, 3, 5)), 3)
    a = p.sample(80_000, rng=912)
    assert_array_equal(a, p.sample(80_000, rng=np.random.default_rng(912)))
    assert np.all(np.diff(np.sort(a, axis=-1)) > 0)
    s = triples(p.items)
    q = p.ratio(np.stack([s, s])) / p.slates
    for row, slate in enumerate(a):
        counts = np.zeros((5, 5, 5))
        np.add.at(counts, tuple(slate.T), 1)
        y = counts[tuple(s.T)] / len(slate)
        # Fixed Monte Carlo smoke test. The interval test above is deterministic.
        assert_allclose(y, q[row], atol=0.005)
