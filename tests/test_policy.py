import itertools
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from oracle import exhaustive, project, triples

from slatetide import solve


@pytest.mark.parametrize("n", [3, 4, 6, 10, 15])
@pytest.mark.parametrize(
    "budget,floor",
    [(0.0, 0.0), (0.2, 0.0), (1.1, 0.05), (9, 0.45), (4, 1.0), (99, 0.999), (1e10, 0)],
)
def test_exhaustive_probabilities(n, budget, floor):
    rng = np.random.default_rng(240 + n)
    cases = [
        np.zeros((3, n)),
        rng.integers(-2, 4, (3, n)),
        rng.normal(size=(3, n)),
        np.tile(rng.integers(-1, 4, n), (3, 1)),
        np.eye(3, n),
    ]
    for x in cases:
        p = solve(x, budget, floor=floor)
        s = triples(n)
        q = exhaustive(x, budget, floor)
        w = p.ratio(s)
        assert w.min() >= floor
        assert_allclose(w, q * len(q), rtol=2e-10, atol=2e-10)
        assert_allclose(w.mean(), 1.0, atol=2e-13)
        assert_allclose(w.var(), p.divergence, rtol=1e-10, atol=1e-12)
        assert_allclose(p.peak, w.max(), atol=1e-11)
        assert_allclose(p.marginals, project(q, s, n), atol=3e-12)
        assert_allclose(p.objective, q @ x[np.arange(3), s].sum(axis=1), atol=1e-12)
        assert_allclose(p.marginals.sum(axis=-1), 1.0, atol=1e-12)
        assert np.max(p.marginals.sum(axis=0)) <= 1 + 1e-12
        assert p.divergence <= budget * (1 + 2e-12)
        assert p.ess_fraction + 5e-15 >= 1.0 / (1.0 + budget)
        assert p.slates == len(s)


def test_scale_shift_and_permutation():
    rng = np.random.default_rng(1007)
    x = rng.standard_normal((3, 17))
    p = solve(x, 5.0)
    for scale in (1e-200, 1e-50, 0.02, 1e200):
        q = solve(scale * (x + np.array([5, -10, 30])[:, None]), 5.0)
        assert_allclose(q.marginals, p.marginals, atol=1e-13)
    for row in itertools.permutations(range(3)):
        cols = rng.permutation(17)
        permuted = solve(x[list(row)][:, cols], 5.0)
        assert_allclose(permuted.marginals, p.marginals[list(row)][:, cols], atol=1e-14)


def test_plateau_uses_minimum_second_moment():
    x = np.array([[2, 2, 1, 0], [3, 3, 0, 0], [-2, 0, 1, 1]])
    f = 0.1
    saturation = (1 - f) ** 2 * 5
    for b in (saturation, 1e40):
        p = solve(x, b, floor=f)
        assert p.active == 4
        assert p.mode == "maxima"
        assert_allclose(p.divergence, saturation)
        assert_allclose(p.peak, f + (1 - f) * 6)
        assert_array_equal(p.pullback(x), np.zeros_like(x))


def test_batch_snapshot_and_ragged_log():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, 3, 11, 3)).transpose(0, 1, 3, 2)
    p = solve(x, 2.0)
    assert p.shape == (2, 3)
    assert p.marginals.shape == x.shape
    assert not p.scores.flags.writeable
    assert not p.marginals.flags.writeable
    x.fill(1)
    assert not np.all(x == p.scores)
    a = p.sample(4, rng=19)
    aligned = p.ratio(a)
    rows = np.repeat(np.arange(6), 4)
    order = rng.choice(a.size // 3, size=(5, 8))
    replay = p.ratio(a.reshape(-1, 3)[order], context=rows[order])
    assert_allclose(replay, aligned.ravel()[order])
    for j in range(6):
        r, c = divmod(j, 3)
        single = solve(p.scores[r, c], 2.0)
        assert_allclose(p.marginals[r, c], single.marginals)
        assert_allclose(aligned[r, c], single.ratio(a[r, c]))
    assert p.ratio(a[..., :0, :]).shape == (2, 3, 0)
    assert p.ratio([1, 1, 2], context=4) == 0
    assert p.ratio(a[0, 0, 0], context=0) == aligned[0, 0, 0]
    assert_array_equal(p.sample(0), np.empty((2, 3, 0, 3), dtype=np.int32))


@pytest.mark.parametrize("noise", [1e-4, 1e-10, 1e-13, 1e-15])
def test_conflicting_slot_winners_at_tiny_gaps(noise):
    # All three positions can compete for the same two items. Deficits may
    # be tiny differences of large costs. Compare binary64 inputs exactly.
    rng = np.random.default_rng(9051)
    n = 4
    s = triples(n)
    for _ in range(45):
        x = rng.integers(-1, 1, size=(3, n)) + rng.normal(size=(3, n)) * noise
        g = [sum(map(Fraction, x[np.arange(3), a])) for a in s]
        gap = np.array([float(max(g) - v) for v in g])
        b = rng.uniform(0.1, 23.0)
        p = solve(x, b, floor=0.1)
        w = p.ratio(s)
        cap = 0.81 * (len(g) / np.sum(gap == 0) - 1)
        assert_allclose(w.var(), min(cap, b), rtol=5e-10)
        assert_allclose(w.mean(), 1.0, atol=1e-12)
        assert_allclose(project(w / len(w), s, n), p.marginals, atol=1e-11)
        assert np.all(np.diff(w[np.argsort(gap)]) <= 1e-11)


def test_parallel_independent_calls():
    x = np.random.default_rng(112).normal(size=(6, 3, 30))
    p = solve(x, 3)
    with ThreadPoolExecutor(4) as pool:
        values = pool.map(lambda seed: p.sample(10, rng=seed), [10, 12, 10, 12] * 4)
    for j, a in enumerate(values):
        assert_array_equal(a, p.sample(10, rng=(10, 12)[j % 2]))
