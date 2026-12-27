"""Stress rounding at coincident optima and almost-empty support boundaries."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from slatetide import solve

SIZES = (3, 4, 5, 6, 8, 11)
CORNERS = np.array(list(itertools.product([0.0, np.nextafter(1.0, 0.0)], repeat=3)))
LIMITS = dict(
    normalization=1e-10,
    second_moment_relative=1e-9,
    marginal=1e-10,
    distance_relative=1e-8,
    excess_budget_relative=1e-9,
)


def generate(rng, n, index):
    jitter = 10.0 ** -rng.uniform(0, 24)
    x = rng.integers(-1, 2, (3, n)).astype(float)
    match index % 5:
        case 0:
            x[:] = x[:1]
        case 1:
            x[:, :2] += 8
        case 2:
            x[:, 0] = 5
        case 3:
            x = np.tile(rng.uniform(size=(1, n)), (3, 1))
    x += rng.normal(size=x.shape) * jitter
    if index % 11 == 0:
        x = np.rint(x)
    f = float(rng.choice([0.0, 0.05, 0.95, 0.999]))
    m = n * (n - 1) * (n - 2)
    levels = [0.25, 3, 1e-8, rng.uniform(0, m - 0.01), m / rng.integers(1, m) - 1]
    b = float(rng.choice(levels)) * (1 - f) ** 2
    return x, b, f, rng.normal(size=x.shape)


def check(x, b, f, other, s, h):
    p = solve(x, b, floor=f)
    w = p.ratio(s)
    if np.min(w) < f:
        raise ValueError("floor violation")
    if not np.isfinite(p.pullback(h)).all():
        raise ValueError("non-finite gradient")
    if (p.ratio(p.icdf(CORNERS)) <= 0).any():
        raise ValueError("zero-probability draw")
    ex = np.array(
        [np.bincount(index, weights=w / p.slates, minlength=p.items) for index in s.T]
    )
    q = solve(other, b)
    exact = ((w - q.ratio(s)) ** 2).mean()
    errors = {
        "normalization": abs(w.mean() - 1),
        "excess_budget_relative": max(0.0, w.var() - b) / max(1.0, b),
        "second_moment_relative": abs(w.var() - p.divergence) / (1.0 + w.var()),
        "marginal": np.max(abs(ex - p.marginals)),
        "distance_relative": abs(p.squared_distance(q) - exact) / max(1.0, exact),
    }
    for key, v in errors.items():
        if not v <= LIMITS[key]:
            raise ArithmeticError(f"{key} error {v} exceeds {LIMITS[key]}")
    return str(p.mode), errors


def run(cases, seed):
    if cases < 1:
        raise ValueError("positive number of cases required")
    rng = np.random.default_rng(seed)
    tangent = np.random.default_rng(1234)
    modes = Counter()
    worst = dict.fromkeys(LIMITS, 0.0)
    for n in SIZES:
        triples = np.array(list(itertools.permutations(range(n), 3)))
        for i in range(cases):
            x, b, f, other = generate(rng, n, i)
            try:
                mode, errors = check(x, b, f, other, triples, tangent.normal(size=x.shape))
            except (ValueError, ArithmeticError) as e:
                raise RuntimeError(f"size={n} index={i} budget={b} floor={f}") from e
            modes[mode] += 1
            for key, v in errors.items():
                worst[key] = max(worst[key], float(v))
        print(f"{n} items × {cases:,} cases passed", flush=True)
    return dict(
        sizes=SIZES,
        seed=seed,
        cases_per_size=cases,
        cases=sum(modes.values()),
        modes=modes,
        corner_samples=len(CORNERS) * sum(modes.values()),
        limits=LIMITS,
        max_errors=worst,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=int, default=500, help="cases per size")
    p.add_argument("--seed", type=int, default=32889)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    text = json.dumps(run(args.cases, args.seed), indent=2, allow_nan=False, sort_keys=True)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8", newline="\n")
