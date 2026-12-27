"""Random allocation replay, with an explicit check of every joint ratio."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from slatetide import allocate, solve

LIMITS = {
    "credit_shortfall": 2e-12,
    "reported_credit": 1e-11,
    "reported_score": 1e-11,
    "relative_chi2": 1e-10,
    "relative_budget_excess": 1e-10,
    "floor_shortfall": 1e-14,
    "normalization": 1e-11,
    "dual_replay": 1e-9,
}


@lru_cache(maxsize=10)
def actions(n):
    return np.array(list(itertools.permutations(range(n), 3)))


def sample(rng, k):
    n = int(rng.integers(3, 13))
    budget = float(rng.choice([1e-3, 0.25, 1, 3, 9, 1000]))
    floor = float(rng.choice([0.0, 0.05, 0.5]))
    x = rng.normal(size=(3, 3, n))
    if k % 2 == 0:
        x = np.round(x)
    c = rng.random(size=x.shape) if k % 3 == 0 else np.arange(n) < n // 2
    if k % 5 == 0 and c.ndim > 1:
        c = np.round(c)
    c = np.broadcast_to(c, x.shape).astype(float)
    p = solve(x, budget, floor=floor)
    ceiling = solve(c, budget, floor=floor)
    fraction = 1 if k % 7 == 0 else rng.random()
    hi = (ceiling.marginals * c).sum(axis=-1).mean()
    lo = (p.marginals * c).sum(axis=-1).mean()
    target = min(hi * fraction + lo * (1 - fraction), 1.0)
    return x, budget, floor, c, target


def verify(x, budget, floor, c, target):
    a = allocate(x, budget, credit=c, minimum=target, floor=floor)
    n = x.shape[-1]
    s = actions(n)
    w = a.ratio(np.broadcast_to(s, (len(x), *s.shape)))
    d = ((w - 1) ** 2).mean(axis=1)

    def expected(values):
        page = values[:, np.arange(3), s].mean(axis=-1)
        return float((w * page).mean())

    g = expected(c)
    errors = {
        "credit_shortfall": max(0.0, target - g),
        "reported_credit": abs(a.credit - g),
        "reported_score": abs(a.score - expected(x)),
        "relative_chi2": np.max(abs(d - a.joint_divergence()) / (1 + d)),
        "relative_budget_excess": max(0.0, d.max() - budget) / (1 + budget),
        "floor_shortfall": max(0.0, floor - w.min()),
        "normalization": max(abs(w.mean(axis=1) - 1)),
    }
    if a.price is None:
        group = "maximum"
    else:
        group = "unconstrained" if a.price == 0 else "priced"
        dual = solve(x + a.price * c, budget, floor=floor)
        upper = dual.objective.mean() / 3 - a.price * a.effective_minimum
        errors["dual_replay"] = abs(upper - a.score - a.gap)
    if a.gap > 1e-8 * np.ptp(x, axis=2).max() + 1e-12:
        raise ArithmeticError("gap exceeds tolerance")
    return group, errors, a.iterations, w.size


def run(cases, seed):
    if cases < 1:
        raise ValueError("positive number of cases required")
    rng = np.random.default_rng(seed)
    maximum = dict.fromkeys(LIMITS, 0.0)
    kinds = Counter()
    iterations = Counter()
    pages = 0
    for k in range(cases):
        group, errors, steps, count = verify(*sample(rng, k))
        kinds[group] += 1
        iterations[steps] += 1
        pages += count
        for name, value in errors.items():
            if not value <= LIMITS[name]:
                raise ArithmeticError(f"case {k}, {name} error {value} exceeds tolerance")
            maximum[name] = max(maximum[name], float(value))
    return dict(
        cases=cases,
        seed=seed,
        solutions=kinds,
        additional_solves=iterations,
        ratios_checked=pages,
        limits=LIMITS,
        max_errors=maximum,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=int, default=300)
    p.add_argument("--seed", type=int, default=431)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = json.dumps(run(args.cases, args.seed), sort_keys=True, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8", newline="\n")
