"""Small deterministic regressions from the synthetic stress generator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from oracle import project, triples

from slatetide import solve


@pytest.mark.parametrize("e", [2.0**-30, 2.0**-36, 2.0**-45])
def test_tail_forbidden_by_second_slot_cannot_erase_variance(e):
    # The two leaders differ by e and have the same first two choices.
    # A large cost on item 2 must be excluded *before* summing squares.
    x = np.array([[5, -1, -1, -1], [5, -1, 1, -1], [5, 1 - e, 0, 1]])
    p = solve(x, 19.25, floor=0)
    assert p.active == 2
    d = np.sqrt(2 * (1 + p.budget) / p.slates - 1)
    expected = np.array([(1 + d) / 2, (1 - d) / 2])
    actions = np.array([[0, 2, 3], [0, 2, 1]])
    assert_allclose(p.ratio(actions) / p.slates, expected, rtol=1e-13)
    assert_allclose(p.marginals, project(expected, actions, 4), atol=1e-14)
    # Two active masses and two independent constraints leave no tangent.
    assert_array_equal(p.pullback(np.arange(12).reshape(3, 4)), np.zeros_like(x))


@pytest.mark.parametrize("e", [2.0**-30, 2.0**-36, 2.0**-45])
def test_sub_ulp_runner_restores_tangent(e):
    # Three best scores are 6+e, 6+e, 6. Their variance forces a fourth
    # active slate at budget 1, even when its exact mass is smaller than one
    # ulp at the threshold. Compare the reverse pass to its limiting projector.
    x = np.array([[5, e, -1], [5, 0, 1], [5, -1, 1]])
    p = solve(x, 1, floor=0)
    s = triples(3)
    g = x[np.arange(3), s].sum(axis=1)
    active = g >= 5
    assert p.active == active.sum() == 4
    w = p.ratio(s)
    assert_allclose(w.mean(), 1, atol=1e-14)
    assert_allclose(w.var(), 1, atol=1e-14)
    assert (w[active] > 0).all()
    h = np.random.default_rng(210).normal(size=x.shape)
    a = s[active]
    g = g[active]
    H = h[np.arange(3), a].sum(axis=1)
    basis, _ = np.linalg.qr(np.column_stack([np.ones(4), g]))
    centered = g - g.mean()
    scale = np.sqrt(2 / len(s) - 1 / len(a)) / np.linalg.norm(centered)
    expected = project((H - basis @ (basis.T @ H)) * scale, a, 3)
    assert_allclose(p.pullback(h), expected, atol=2e-14, rtol=1e-12)


def test_reentering_zero_mass_tie():
    x = np.array([[9, 9, 0, 0], [7, 7, 0, 1], [9, 8, 1, -1]])
    s = triples(4)
    g = x[np.arange(3), s].sum(axis=1)
    excess = np.maximum(g - 16, 0)
    target = 0.05 + 0.95 * 24 * excess / excess.sum()
    for budget in [3.4294999999999995, 3.4295, 3.4295000000000004]:
        p = solve(x, budget)
        assert_allclose(p.ratio(s), target, atol=2e-14, rtol=2e-14)
        assert_allclose(p.marginals, project(target / 24, s, 4), atol=1e-14)


def test_nearby_order_statistics_on_shared_item_scores():
    # A synthetic example with nearly identical rows. The six best assignments
    # are almost tied but the next one is outside this narrow cluster.
    x = np.array(
        [
            [0.9246607084298593, 0.31286065082275105, 0.3114712234268934, 0.6608502127601019],
            [0.9246607084298311, 0.31286065082273534, 0.3114712234269091, 0.6608502127600845],
            [0.9246607084298436, 0.31286065082274767, 0.3114712234269219, 0.6608502127600954],
        ]
    )
    p = solve(x, 3.0000000000000056e-06, floor=0.999)
    s = triples(4)
    w = p.ratio(s)
    assert_allclose(p.marginals, project(w / 24, s, 4), rtol=1e-13)
    assert_allclose(w.var(), p.budget, rtol=1e-12)
    assert_allclose(w.mean(), 1.0, atol=1e-14)


def test_numerical_cut_can_increase_without_a_new_active_slate():
    # On MSVC the final two thresholds straddle a handful of ulps.
    x = np.random.default_rng(717).normal(size=(3, 128))
    p = solve(x, 3.0)
    assert_allclose(p.marginals.sum(-1), 1.0, rtol=1e-12)
    assert_allclose(p.divergence, 3.0, atol=1e-12)
    assert_allclose(p.pullback(x), 0.0, atol=1e-12)
