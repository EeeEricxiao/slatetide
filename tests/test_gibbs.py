import numpy as np
import pytest
from numpy.testing import assert_allclose
from oracle import project, triples

from experiments.gibbs import _outside, _partition, match
from slatetide import solve


@pytest.mark.parametrize("n", [3, 4, 8, 22])
def test_log_normalizer_and_outside(n):
    rng = np.random.default_rng(2245)
    x = rng.normal(size=(2, 3, n))
    x[1] *= 2000
    s = triples(n)
    g = x[:, np.arange(3), s].sum(axis=-1)
    assert_allclose(_partition(x), np.logaddexp.reduce(g, axis=1), atol=1e-10)
    o = _outside(x[:, 1], x[:, 2])
    for i in range(n):
        ref = np.logaddexp.reduce(g[:, s[:, 0] == i], axis=1)
        assert_allclose(o[:, i] + x[:, 0, i], ref, atol=1e-10)


@pytest.mark.parametrize("n", [3, 5, 12])
@pytest.mark.parametrize("b,floor", [(3, 0.05), (0, 0), (31, 0), (8, 1), (20_000, 0.3)])
def test_gibbs_marginals_and_quadratic_optimum(n, b, floor):
    rng = np.random.default_rng(85)
    x = rng.normal(size=(4, 3, n))
    x[1] = 0.0
    x[2] = np.arange(n)
    x[3] = np.eye(3, n)
    p = solve(x, b, floor=floor)
    g = match(p)
    s = triples(n)
    for i in range(len(x)):
        w = g.ratio(s, context=np.full(len(s), i))
        assert_allclose(w.mean(), 1.0, atol=1e-12)
        assert_allclose(w.max(), g.peak[i], atol=1e-12)
        assert_allclose(w.var(), p.divergence[i], atol=2e-11)
        assert_allclose(project(w / len(s), s, n), g.marginals[i], atol=2e-11)
        assert (g.marginals[i] * x[i]).sum() <= p.objective[i] + 1e-10
        if g.interior[i]:
            assert_allclose(
                np.exp(g.logits[i][np.arange(3), s].sum(axis=-1) - g.log_norm[i]),
                (w - floor) / (len(s) * (1 - floor)),
                atol=1e-12,
            )
