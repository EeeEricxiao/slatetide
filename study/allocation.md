# A minimum share of placements

A catalog carries six posters. Two are new. The unconstrained policy gives them 27.58% of placements at budget 3. Suppose we want them to receive at least 30% in expectation. How much expected score do we give up, and what page distribution actually achieves the target?

This is an optional Python extension to the optimizer. The [field comparison](README.md) uses the original problem without this requirement.

```python
import numpy as np
from slatetide import allocate

scores = np.array(
    [[84, 75, 71, 62, 53, 45], [68, 48, 87, 60, 79, 61], [67, 80, 51, 74, 63, 89]]
)
new = np.array([False, False, False, True, True, False])
q = allocate(scores, budget=3, credit=new, minimum=0.30)
print(q.credit, q.score, q.gap)
actions = q.sample(8, rng=73)
probabilities = q.ratio(actions) / q.low.slates
```

Run [the full example](../examples/allocate.py) with `python examples/allocate.py`.

| Minimum | Expected share | Mean score per placement | Price | Estimated score gap |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 27.58% | 78.4152 | 0.000 | 0 |
| 30% | 30.00% | 78.3732 | 3.430 | 3.0e−8 |
| 40% | 40.00% | 77.3990 | 16.253 | 2.8e−7 |
| 50% | 50.00% | 75.0320 | 31.263 | 1.1e−7 |
| 60% | 60.00% | 70.4536 | 71.396 | 3.6e−7 |

The cap is 62.75% here. A 30% minimum costs about 0.0421 score units per placement compared with unconstrained optimization. The **gap** is a different quantity. It measures remaining numerical suboptimality at the requested minimum. The price estimates the marginal cost per unit of credit. Around 30%, one additional percentage point costs about 0.034 score units to first order.

## Across requests

`credit` broadcasts to the shape of `scores` and may contain any finite values in [0,1]. A Boolean item mask counts placements in that group. A `(3, n)` array can count only first-position exposure or give different credit to different positions. The denominator always counts all three positions. To require a 30% share of first slots alone, mask out the other slots and set `minimum=0.10`.

An optional nonnegative `context_weights` array has exactly the batch shape. It is normalized over **all** batch axes and defaults to equal weights. The code below gives more weight to the cheaper-to-adjust segment. The more expensive segment can fall below the target.

```python
both = np.stack([2 * scores, scores])
result = allocate(both, 3, credit=new, minimum=0.32, context_weights=[1, 2])
shares = (result.marginals * new).sum(axis=-1).mean(axis=-1)
assert shares[0] < 0.32 < shares[1]
assert abs(np.average(shares, weights=[1, 2]) - 0.32) < 2e-12
assert (result.joint_divergence() < 3 + 1e-10).all()
```

This controls one linear **expectation** for the supplied traffic mixture. Realized counts can differ, especially if traffic changes or the horizon is short. An item can appear at most once per page. If the minimum is infeasible the function raises `ValueError` with the attainable ceiling. No inventory, temporal pacing, individual user guarantee or long-run response is modeled.

## Two feasible policies suffice

Let $V(q)$ be the expected original score per placement, $G(q)$ its expected credit and $g$ the minimum. Both expectations include the specified context weights. Each context has its own original floor and chi-square constraint. Write $\mathcal Q$ for the product of these convex sets. We seek

$$
\max_{q\in\mathcal Q,\ G(q)\ge g} V(q).
$$

For any price $\lambda\ge 0$ the supporting line gives an upper bound

$$
U(\lambda)=\max_{q\in\mathcal Q}\left[V(q)+\lambda G(q)\right]-\lambda g.
$$

This is exactly a batch of [ordinary solves](method.md) with scores $S+\lambda C$. Nonnegative context weights do not change each maximizing policy. At the same time, policies $l,h$ with $G(l)<g\le G(h)$ give a feasible mixture

$$
r=(1-t)l+t h,\qquad t=\frac{g-G(l)}{G(h)-G(l)}.
$$

The floor is preserved by linearity and each second moment by convexity. Therefore the unknown optimum lies between $V(r)$ and the smallest upper bound seen. Start with a score maximizer and a credit maximizer. If the unconstrained score maximizer is feasible, stop. Otherwise query the intersection of the two endpoint lines

$$
\lambda=\frac{V(l)-V(h)}{G(h)-G(l)}.
$$

The new maximizing policy lies on or above the chord in the credit–value plane. Replace the endpoint on its side of the requirement and repeat. If the support function has a corner, a single adjusted score optimum can jump across the requested credit. Mixing retains a valid solution. The method returns once the estimated gap is below `tolerance` times the largest original within-slot score range. An iteration limit raises an error if no such bound was obtained.

### At the maximum

At the credit ceiling, every context with positive weight must individually maximize credit. A finite common supporting price may not exist. When the optimizer is unique, credit fixes that context's distribution. When all pages have the same credit, keep the original score optimizer. When maximal credit has a plateau with unused budget, increase a local price until a score-plus-credit optimizer attains the maximum. It must then maximize score among the credit maximizers, because all of them have the same credit term.

This direct case returns `price=None`, with zero theoretical gap on the face. Floating-point comparisons are approximate. The implementation checks the achieved credit with absolute tolerance `2e-12`. It exposes `effective_minimum` for endpoint rounding and stops with an error if it cannot separate the faces. In ordinary iterations a price optimizer just below the target within this tolerance is optimal at its own credit. The diagnostic gap is computed for that effective problem. Near the ceiling, even a tiny change in credit can have a large effect on value. These are numerical checks, without interval-arithmetic guarantees.

### Logging a mixture

The [implementation](../src/slatetide/allocation.py) uses one independent component choice for each page. Draw the **whole page** from that component. Log the marginal mixture probability returned by `ratio / M` when the component is latent. Choosing components separately per slot breaks the distinctness and distribution guarantees. For comparison with the original bound, `joint_divergence()` uses

$$
\chi^2(r\Vert u)=(1-t)\chi^2(l\Vert u)+t\chi^2(h\Vert u)-t(1-t)D(l,h).
$$

The last term is the squared ratio distance obtained by the [pair sweeps](method.md#integrating-a-contrast). This optional diagnostic can cost more than a single solve.

## Verification and a recovered failure

An early implementation let a tiny rounded width between endpoints generate an enormous price or a zero denominator at exact maximum credit. In one four-item case it returned the lower-scoring credit maximizer. The separate boundary logic above handles mixtures of unique, constant and tied context optima.

* [Tests](../tests/test_allocation.py) enumerate the vertices and every crossing edge of the shifted simplex when the budget permits it. At tighter budgets they prescribe a dual price, compute an independent dense optimum and use its own credit as the target. They also check mixed boundary types, samples, ratios and joint moments.
* [Stress evidence](credit.json) covers 30,000 three-context problems. It integrates 38,428,524 ratios, including cases with graded credits, zero floor, score ties and requests at the ceiling. The largest observed credit shortfall was below `6e-16`. This is a consistency check of computed ratios and reported diagnostics. Run `python -m tools.credit --cases 30000` to repeat it.
