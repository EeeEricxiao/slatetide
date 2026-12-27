# SlateTide

**Turn a 3 × n score matrix into a randomized recommendation page.** Choose three different items under a joint exploration budget, differentiate their exposure probabilities, and replay a policy against logged feedback.

[Try the lab](https://eeeericxiao.github.io/slatetide/) · [中文说明](README.zh-CN.md) · [Python examples](examples) · [C and C++](native) · [Field study](study) · [Release files](https://github.com/EeeEricxiao/slatetide/releases/latest)

[![Verify](https://github.com/EeeEricxiao/slatetide/actions/workflows/ci.yml/badge.svg)](https://github.com/EeeEricxiao/slatetide/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/code-MIT-3157da)](LICENSE)

[![Six editable posters feeding three display positions, with policy controls and an exact draw](study/figures/lab-en.png)](https://eeeericxiao.github.io/slatetide/)

Try raising the budget from 0 to 3. The average score per placement goes from **67.61 to 78.42**. All 120 legal pages remain possible under the 5% uniform floor. Only 43 receive extra mass. The displayed page has probability **6.61%**, while multiplying its three placement probabilities would give **8.68%**.

The [lab](https://eeeericxiao.github.io/slatetide/#lab) runs the C kernel in WebAssembly, including the fitted study scorers in local JavaScript. Edit the poster scores, explore the three real catalogs, export probabilities as CSV or simulate interference. Save [the standalone HTML](https://github.com/EeeEricxiao/slatetide/releases/latest/download/slatetide.html) to work offline. It needs no server, model service or API key.

## Quick start

Use standard CPython 3.11–3.14 with NumPy. Download and install the matching `.whl` from [Releases](https://github.com/EeeEricxiao/slatetide/releases/latest) using `python -m pip install path/to/file.whl`. Alternatively, build from source with a C11 compiler and Python development headers.

```sh
git clone https://github.com/EeeEricxiao/slatetide.git
cd slatetide
python -m pip install .
slatetide solve examples/posters.csv --budget 3 --draws 2 --seed 73
```

```python
import numpy as np
from slatetide import allocate, solve

scores = np.array(
    [[84, 75, 71, 62, 53, 45], [68, 48, 87, 60, 79, 61], [67, 80, 51, 74, 63, 89]]
)
p = solve(scores, budget=3, floor=0.05)
print(p.objective / 3)  # 78.415240535...
print(p.marginals[:, 0])  # placement probabilities for Orbit
print(p.ratio([0, 2, 5]) / p.slates)  # joint probability
pages = p.sample(100, rng=73)
assert (np.diff(np.sort(pages, axis=1), axis=1) > 0).all()

# At least 30% of placements for Echo and Fold, in expectation.
q = allocate(scores, 3, credit=[0, 0, 0, 1, 1, 0], minimum=0.30)
print(q.credit, q.score, q.gap)  # 0.30, 78.3732..., about 3e-8
```

The public API accepts batches with shape `(..., 3, n)`. `allocate` also accepts context weights and graded credits. It mixes complete page policies and reports a numerical optimality gap. [See why one price can skip a target](study/allocation.md).

For learning, install `python -m pip install ".[learn]"` in a source checkout. [This small network](examples/torch_layer.py) trains directly through placement probabilities. The adapter supports first-order CPU gradients in float32 or float64.

```python
import torch
from slatetide.torch import exposure

x = torch.tensor(scores, dtype=torch.float64, requires_grad=True)
m = exposure(x, budget=3)
loss = (m.sum(dim=0) - 0.5).square().mean()
loss.backward()
assert torch.isfinite(x.grad).all()
```

## Inside the solver

For $M=n(n-1)(n-2)$ legal pages, the policy maximizes expected additive score subject to a floor of $f/M$ per page and $M\sum_a q_a^2-1\le B$. For uniform sampling without replacement this limits the second moment of a **whole-page** importance weight to $1+B$. At $B=3$ the reciprocal moment is at least 25%. The peak weight and observed effective sample size can still vary considerably.

| Operation | How it works |
| --- | --- |
| Optimize | A clipped affine weight above the floor. Sorted prefix moments with two exclusions give $O(n^2)$ work per active-set scan and $O(n)$ storage. |
| Differentiate | Remove the constant and radial components of a slate cotangent. A second set of sweeps computes the score gradient without building the Jacobian. |
| Sample | Conditional inverse CDF over distinct items. A prepared C plan needs $O(n)$ per draw and constant time per ratio query. |
| Compare | Two rank sweeps and a segment tree integrate a squared joint ratio difference in $O(n^2\log n)$ time. This quantifies sensitivity to neighbor effects. |

At **2,048 items**, the policy spans **8,577,355,776** distinct pages. The C workspace for a single plan is **400 KiB**, excluding inputs and outputs. On one Core Ultra 9 275HX at budget 3, the solver took a median **9.606 ms** at 256 items. The median paired speedup over dense C enumeration was **9.77×** with no training job and **10.20×** with concurrent GPU training. At 16 items, enumeration was faster in both runs.

[Timings and methodology](study/benchmark) · [Derivation](study/method.md) · [Numerical edge cases](study/numerics.md) · [C API](native/README.md)

## Did personalization help?

We froze a study design, trained 39 candidate settings across three campaigns of the [Open Bandit Dataset](study/DATA.md), and reserved the final two days for evaluation. On **740,601 held-out displays**, the neural ensemble's own predictions favored personalization. Replay did not establish an advantage over a smoothed model that ignores context.

![Forecast and paired replay estimates at all five budgets](study/figures/replay-en.svg)

At budget 3, the primary slot-level estimate was **−0.762 clicks per 10,000 displays**, with a 30-minute block interval of **[−2.225, +0.699]**. The neural policy exceeded uniform by 6.478 in the same units. That secondary comparison alone would miss the competitive pooled baseline.

The log contains position propensities and no explicit page ID. Replacing one position and replacing the whole page can have different effects. The [interference experiment](https://eeeericxiao.github.io/slatetide/#limits) constructs two worlds with identical focal click means and **opposite** whole-page effects. Reconstructed triples are a sensitivity exercise. No deployment gain is inferred.

* [Study and limitations](study/README.md) · [Design](study/design.md) · [Model lock](study/lock.md) · [Campaign tables](study/estimates)
* [Run locally](study/reproduce.md) · [Independent NumPy enumeration](experiments/oracle.py) · [WebAssembly comparisons](study/wasm.json)

## Verify without downloading logs

```sh
python -m pip install pytest
python -m pytest -q
python -m experiments.report --check
python -m tools.figures --check
python -m tools.site
```

From a Git checkout with the package installed this rechecks the tests, aggregate evidence, bilingual charts and bundled lab. Optional PyTorch tests skip when unavailable. To refit or replay original events see [reproduction](study/reproduce.md).

**Scope.** Exactly three ordered positions, one shared eligible catalog and additive placement scores. The C API supports up to 32,768 items. Large dense batches still need quadratic scans. Active-set changes and ties require derivative conventions. The optimizer prescribes one decision at a time.

**Licensing.** [MIT](LICENSE) for the implementation. Fitted models and empirical evidence derive from the Open Bandit Dataset by ZOZO, Inc., Saito et al. (2021), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Source, changes and citation](study/DATA.md). No raw impressions are redistributed.
