import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from oracle import triples

from slatetide import _core, solve


@pytest.mark.parametrize("n", [3, 4, 5, 7, 9, 10, 16, 31, 32])
@pytest.mark.parametrize(
    "ba,fa,bb,fb",
    [
        (0, 0.2, 3, 0.1),
        (0.2, 0.9, 1, 0.2),
        (40, 0.2, 30, 0),
        (3, 0.05, 3, 0.05),
        (1e6, 0.3, 1e5, 0),
        (1e5, 0, 1.6, 0.05),
    ],
)
def test_distance_and_conditional_residual_by_enumeration(n, ba, fa, bb, fb):
    rng = np.random.default_rng(3700 + n)
    x = rng.normal(size=(4, 3, n))
    y = rng.normal(size=x.shape)
    x[1:] = np.rint(x[1:])
    y[1] = np.rint(y[1])
    y[2] = -x[2]
    y[3] = x[3] + 1e-7 * y[3]
    a, b = solve(x, ba, floor=fa), solve(y, bb, floor=fb)
    s = np.broadcast_to(triples(n), (len(x), a.slates, 3))
    wa = a.ratio(s)
    wb = b.ratio(s)
    diff = wa - wb
    d = (diff * diff).mean(axis=1)
    assert_allclose(a.squared_distance(b), d, rtol=2e-12, atol=1e-13)
    assert_allclose(b.squared_distance(a), d, rtol=2e-12, atol=1e-13)
    assert_array_equal(a.squared_distance(a), 0)
    for pa, pb, w in [(a, b, diff), (a, None, wa - 1)]:
        target = pa.marginals - (pb.marginals if pb else 1 / n)
        slots = n * target[np.arange(len(x))[:, None, None], np.arange(3), s]
        exact = np.mean((w[:, :, None] - slots) ** 2, axis=1)
        assert_allclose(pa.interference(pb) ** 2, exact, atol=1e-11, rtol=1e-12)


def test_small_distance_keeps_precision():
    x, z = np.random.default_rng(456).normal(size=(2, 3, 25))
    a, b = solve(x, 3), solve(x + z * 1e-9, 3)
    s = triples(25)
    gap = np.mean((a.ratio(s) - b.ratio(s)) ** 2)
    assert 1e-20 < gap < 1e-15
    assert_allclose(a.squared_distance(b), gap, rtol=1e-6, atol=0)


def test_input_contract():
    a = solve(np.eye(3), 3)
    with pytest.raises(ValueError):
        a.squared_distance(solve(np.eye(3, 4), 3))
    with pytest.raises(ValueError):
        _core.dist2(3, 3, 0, b"", 0, 1, b"")
    with pytest.raises(ValueError):
        _core.dist2(3, 3, 0, np.eye(3).tobytes(), 1, 1, np.zeros((3, 4)).tobytes())
