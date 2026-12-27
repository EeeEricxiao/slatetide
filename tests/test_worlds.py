import numpy as np
import pytest
from numpy.testing import assert_allclose

from experiments import oracle
from experiments.simulation import (
    REGIMES,
    SCENARIOS,
    Population,
    World,
    conditional,
    experiment,
)
from slatetide import solve


def test_opposite_rankings_at_identical_logged_slot_means():
    pop = Population.create()
    base = World.create(pop, "additive")
    alt = World.create(pop, "aligned")
    assert_allclose(
        conditional(pop.rewards("aligned"), pop.actions),
        conditional(pop.rewards("additive"), pop.actions),
        atol=1e-13,
    )
    assert_allclose(base.targets[0], alt.targets[0], atol=1e-13)
    assert base.targets[1] > 0 > alt.targets[1]
    assert_allclose(base.targets[1], -alt.targets[1], atol=1e-13)
    assert_allclose(alt.diagnostic["absolute_gap"], alt.diagnostic["bound"], atol=1e-13)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_exact_and_monte_carlo_variance(scenario):
    world = World.create(Population.create(), scenario)
    for regime in REGIMES:
        for row in experiment(world, regime, trials=400, clusters=60, width=8):
            assert abs(row["target"] - row["average"]) < row["exact_sd"] * 0.25
            assert 0.8 < row["empirical_sd"] / row["exact_sd"] < 1.2
            assert 0.8 < row["mean_cluster_se"] / row["exact_sd"] < 1.2


def test_small_standalone_oracle():
    k = 9
    scores = np.random.default_rng(8921).random((3, k))
    a = oracle.triples(k)
    g = scores[np.arange(3)[:, None], a].sum(axis=0)
    w = oracle.positive_part(g)
    p = solve(scores, budget=oracle.BUDGET, floor=oracle.BASE)
    assert_allclose(w, p.ratio(a.T), atol=1e-12)
    assert_allclose(oracle.project(w, a, k), p.marginals, atol=1e-12)
    w2 = oracle.exponential(g)
    assert_allclose(w2.var(), oracle.BUDGET)
    assert w @ g >= w2 @ g
