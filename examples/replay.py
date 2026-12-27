"""Compare two estimands on complete, nonuniformly logged synthetic pages."""

from itertools import permutations

import numpy as np

from slatetide import allocate, solve
from slatetide.ope import joint_replay, slot_replay


def evaluate(logger, target, reward, forecast, actions, contexts):
    pos = np.arange(3)
    # The actual logger has a nonuniform joint distribution. Both ratios
    # below are relative to the same uniform reference, so it cancels.
    joint_weight = target.ratio(actions, context=contexts) / logger.ratio(
        actions, context=contexts
    )
    pages = joint_replay(
        target.marginals,
        forecast,
        context=contexts,
        actions=actions,
        reward=reward,
        ratio=joint_weight,
    )
    slot_prob = logger.marginals[contexts[:, None], pos, actions]
    rows = slot_replay(
        target.marginals,
        forecast,
        context=contexts.repeat(3),
        slot=np.tile(pos, len(actions)),
        item=actions.ravel(),
        reward=reward.ravel(),
        propensity=slot_prob.ravel(),
    )
    return rows, pages


def main():
    rng = np.random.default_rng(101)
    n = 8
    forecast = rng.uniform(0.06, 0.24, size=(2, 3, n))
    logger = solve(rng.normal(size=forecast.shape), budget=1.0, floor=0.35)
    group = np.arange(n) < 3
    target = allocate(forecast, budget=3, credit=group, minimum=0.50)
    # Every page occurs once per context in this exact integration.
    slates = np.array(list(permutations(range(n), 3)))
    actions = np.tile(slates, (2, 1))
    ix = np.repeat(np.arange(2), len(slates))
    base = forecast[ix[:, None], np.arange(3), actions]
    count = group[actions].sum(axis=1, keepdims=True)
    discount = np.where(group[actions] & (count >= 2), 0.35, 1.0)
    source = logger.ratio(actions, context=ix) / len(actions)
    destination = target.ratio(actions, context=ix) / len(actions)
    for scenario, mean in [("additive", base), ("competition", base * discount)]:
        rows, pages = evaluate(logger, target, mean, forecast, actions, ix)
        slot = source @ rows.dr.reshape(-1, 3).mean(axis=1)
        joint = source @ pages.dr
        truth = destination @ mean.mean(axis=1)
        print(f"{scenario:12}   slot {slot:.6f}   whole page {joint:.6f}   truth {truth:.6f}")
        np.testing.assert_allclose(joint, truth, atol=1e-12, rtol=0)
        if scenario == "additive":
            np.testing.assert_allclose(slot, truth, atol=1e-12, rtol=0)
        elif abs(slot - truth) < 1e-4:
            raise ArithmeticError("expected a neighbor effect")

    # A finite sample from the second world, with Bernoulli click noise.
    # These rows are related within pages. A row-level standard error
    # would ignore that grouping.
    n_pages = 50_000
    a = logger.sample(n_pages // 2, rng=rng).reshape(-1, 3)
    ix = np.repeat(np.arange(2), n_pages // 2)
    p = forecast[ix[:, None], np.arange(3), a]
    p[group[a] & (group[a].sum(axis=1, keepdims=True) >= 2)] *= 0.35
    clicks = (rng.random(a.shape) < p).astype(float)
    rows, pages = evaluate(logger, target, clicks, forecast, a, ix)
    print(
        f"{n_pages} draws    slot {rows.summary()['dr']:.6f}   whole page {pages.summary()['dr']:.6f}"
    )


if __name__ == "__main__":
    main()
