"""Independent support-function and simplex checks of the exposure requirement."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from oracle import exhaustive, project, triples

from slatetide import allocate, solve

POSTERS = np.array(
    [[84, 75, 71, 62, 53, 45], [68, 48, 87, 60, 79, 61], [67, 80, 51, 74, 63, 89]]
)
GROUP = np.asarray([False, False, False, True, True, False])


def placement_value(x, slates):
    return x[np.arange(3), slates].mean(axis=1)


def hull_oracle(scores, credit, floor, goal):
    """At a very large budget the feasible region is a clipped simplex.

    Enumerate every vertex of that simplex and every segment crossing the
    linear constraint. One of the retained endpoints is optimal.
    """
    s = triples(scores.shape[1])

    def points(x):
        a = placement_value(x, s)
        return (1 - floor) * a + floor * a.mean()

    c = points(credit)
    v = points(scores)
    possible = list(v[c >= goal - 1e-14])
    for i in np.flatnonzero(c < goal):
        j = c > goal
        a = (goal - c[i]) / (c[j] - c[i])
        possible.extend((1 - a) * v[i] + a * v[j])
    return max(possible)


@pytest.mark.parametrize("seed", range(16))
def test_tied_simplex_vs_all_pairs_of_vertices(seed):
    rng = np.random.default_rng(seed)
    n = 4 + seed % 3
    floor = (0, 0.05, 0.4)[seed % 3]
    x = rng.integers(-2, 3, size=(3, n))
    c = rng.integers(0, 3, size=x.shape) / 2
    v = placement_value(c, triples(n))
    maximum = (1 - floor) * v.max() + floor * v.mean()
    for goal in (0.0, 0.75 * maximum, maximum):
        best = hull_oracle(x, c, floor, goal)
        q = allocate(x, 1e4, credit=c, minimum=goal, floor=floor, tolerance=1e-11)
        assert_allclose(q.maximum, maximum, atol=1e-12)
        assert q.credit >= goal - 2e-12
        assert abs(q.score - best) <= q.gap + 1e-11


@pytest.mark.parametrize("budget,floor", [(0.25, 0.2), (1, 0), (3, 0.05), (9, 0.3)])
@pytest.mark.parametrize("n", [3, 5, 8])
def test_prescribed_dual_witness_on_curved_faces(n, budget, floor):
    rng = np.random.default_rng(719 + n)
    x = rng.normal(size=(4, 3, n))
    c = rng.random(size=x.shape)
    w = np.array([1.0, 0, 2, 5]) / 8
    lam = 1.73
    s = triples(n)

    def optimize(price):
        return np.array(
            [project(exhaustive(row, budget, floor), s, n) for row in x + price * c]
        )

    def mean(m, values):
        return w @ (m * values).sum(axis=2).mean(axis=1)

    # For any price, a Lagrangian maximizer solves the constrained task
    # with minimum chosen to equal its own achieved credit.
    reference = optimize(lam)
    target = mean(reference, c)
    exact = mean(reference, x)
    q = allocate(
        x, budget, credit=c, minimum=target, floor=floor, context_weights=w, tolerance=1e-10
    )
    assert abs(q.credit - target) < 2e-12
    assert q.price is not None
    assert abs(q.score - exact) < q.gap + 1e-11
    assert q.gap <= np.max(np.ptp(x, axis=-1)) * 1e-10
    witness = mean(optimize(q.price), x + q.price * c) - q.price * q.effective_minimum
    assert abs(witness - q.score - q.gap) < 1e-11
    assert_allclose(mean(q.marginals, x), q.score, rtol=1e-13, atol=1e-13)
    assert_allclose(mean(q.marginals, c), q.credit, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("budget", [3, 1e4])
def test_mixture_law_ratios_divergence_and_draws(budget):
    x = np.stack([POSTERS, POSTERS[::-1]])
    q = allocate(x, budget, credit=GROUP, minimum=0.3)
    assert 0 < q.high_fraction < 1
    s = triples(6)
    ratio = q.ratio(np.broadcast_to(s, (2, *s.shape)))
    assert np.min(ratio) >= 0.05
    assert_allclose(ratio.mean(axis=1), 1.0, rtol=0, atol=1e-13)
    for i in range(2):
        assert_allclose(project(ratio[i] / len(s), s, 6), q.marginals[i], atol=1e-13)
    d = q.joint_divergence()
    assert_allclose(d, ((ratio - 1) ** 2).mean(axis=1), rtol=1e-13)
    assert np.all(d < budget + 1e-12)
    ix = np.array([1, 0, 1, 1, 0])
    assert_allclose(q.ratio(s[:5], context=ix), ratio[ix, np.arange(5)])
    assert q.sample(0).shape == (2, 0, 3)
    assert_array_equal(q.sample(80, rng=42), q.sample(80, rng=np.random.default_rng(42)))
    draws = q.sample(60000, rng=1028)
    assert (np.diff(np.sort(draws, axis=-1), axis=-1) > 0).all()
    for i in range(2):
        counts = np.bincount(draws[i] @ np.array([36, 6, 1]), minlength=216)
        observed = counts[s @ np.array([36, 6, 1])] / draws.shape[1]
        assert_allclose(observed, ratio[i] / len(s), atol=0.007)
    with pytest.raises(ValueError):
        q.sample(-1)


def test_maximum_credit_with_ties_pinned_and_constant_contexts():
    # Two credited items have a strict moment-limited maximum. A single
    # credited item can saturate and leaves a nontrivial optimal face.
    x = np.broadcast_to(POSTERS, (3, 3, 6))
    c = np.zeros(x.shape)
    c[0, :, 3:5] = 1
    c[1, :, 3] = 1
    c[2] = 0.25
    cap = solve(c, 3)
    assert list(cap.mode) == ["interior", "maxima", "uniform"]
    goal = (cap.marginals * c).sum(axis=-1).mean()
    q = allocate(x, 3, credit=c, minimum=float(goal))
    assert q.price is None
    assert abs(q.credit - goal) < 1e-12
    assert_allclose(q.marginals[0], cap.marginals[0], atol=1e-12)
    assert_allclose(q.marginals[2], solve(POSTERS, 3).marginals, atol=1e-12)
    # The middle policy must also optimize its secondary utility on the
    # face. Compare with a dense solve restricted to pages containing Echo.
    s = triples(6)
    keep = np.any(s == 3, axis=1)
    raw = placement_value(POSTERS, s)
    v = raw[keep]
    beta = (1 + 3 / 0.95**2) * keep.mean() - 1
    upper = v.max()
    lower = v.min() - 100
    for _ in range(90):
        cut = (lower + upper) / 2
        a = np.maximum(v - cut, 0)
        a /= a.sum()
        if len(v) * (a @ a) - 1 > beta:
            upper = cut
        else:
            lower = cut
    expected = raw.mean() * 0.05 + 0.95 * v @ a
    assert abs((q.marginals[1] * POSTERS).sum() / 3 - expected) < 1e-11
    assert_allclose(q.joint_divergence(), q.low.divergence)
    assert_array_equal(q.sample(5, rng=9), q.low.sample(5, rng=9))
    assert_allclose(q.ratio(q.sample(2, rng=4)), q.low.ratio(q.sample(2, rng=4)))


def test_all_equal_utilities_can_mix_without_a_price():
    q = allocate(POSTERS * 0 + 11, 3, credit=GROUP, minimum=0.51)
    assert_allclose(q.score, 11.0)
    assert_allclose(q.credit, 0.51)
    assert q.gap == q.price == 0
    assert 0 < q.high_fraction < 1


def test_per_context_budgets_and_global_credit_across_multiple_batch_axes():
    x = np.broadcast_to(POSTERS, (2, 2, 3, 6)).astype(float).copy()
    x[0] *= 2
    w = np.array([[1e308, 1e308], [1e308, 0]])
    q = allocate(x, 3, credit=GROUP, minimum=0.32, context_weights=w)
    per = (q.marginals * GROUP).sum(axis=-1).mean(axis=-1)
    assert per[0, 0] < 0.32 < per[1, 0]
    assert_allclose((per[0].sum() + per[1, 0]) / 3, 0.32)
    assert_allclose(q.credit, 0.32)
    assert q.sample(5, rng=11).shape == (2, 2, 5, 3)
    assert (q.joint_divergence() <= 3 + 1e-12).all()
    other = allocate(x * 8 + 1e6, 3, credit=GROUP, minimum=0.32, context_weights=w / 1e308)
    assert_allclose(q.marginals, other.marginals, atol=1e-12)
    assert_allclose(q.score * 8 + 1e6, other.score, rtol=1e-14)
    assert_allclose(q.price * 8, other.price, rtol=1e-13)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(minimum=-0.1),
        dict(minimum=np.nan),
        dict(minimum=1.01),
        dict(minimum=0.7),
        dict(credit=[True] * 5),
        dict(credit=np.inf),
        dict(credit=-1),
        dict(credit=2.0),
        dict(credit=0),
        dict(context_weights=-1),
        dict(context_weights=0),
        dict(context_weights=[1]),
        dict(context_weights=np.inf),
        dict(tolerance=0),
        dict(tolerance=np.nan),
        dict(max_iter=0),
    ],
)
def test_reject_unattainable_requests_and_invalid_options(kwargs):
    params = {"credit": GROUP, "minimum": 0.3, **kwargs}
    with pytest.raises(ValueError):
        allocate(POSTERS, 3, **params)


def test_uniform_modes_and_out_of_iterations():
    for budget, floor in [(0, 0), (3, 1)]:
        q = allocate(POSTERS, budget, floor=floor, credit=GROUP, minimum=0.3)
        assert q.credit == pytest.approx(1 / 3)
        assert q.price == 0
        with pytest.raises(ValueError, match="attainable"):
            allocate(POSTERS, budget, floor=floor, credit=GROUP, minimum=0.4)
    with pytest.raises(ArithmeticError, match="max_iter"):
        allocate(POSTERS, 3, credit=GROUP, minimum=0.3, max_iter=1)
