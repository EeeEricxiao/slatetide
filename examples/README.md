# Recipes for three-slot policies

Run from the repository root with SlateTide installed. Relative file paths in the shell examples are local. The numerical examples use invented scores and synthetic rewards.

## From CSV to a decision

```sh
slatetide solve examples/posters.csv --budget 3 --floor 0.05 --draws 2 --seed 73
```

Each UTF-8 row needs a distinct item label and three finite scores, one per position. [posters.csv](posters.csv) uses six labels. The program accepts standard input via `-` and writes JSON. A constant `budget` or `floor` column sets that default for the whole file. Explicit options take priority.

1. In the [browser](https://eeeericxiao.github.io/slatetide/#lab), switch to a catalog, change the scorer or budget, and export its CSV.
2. To recompute placement and appearance probabilities, run `slatetide solve downloaded.csv --check`. A maximum absolute discrepancy above `1e-9` produces a nonzero exit status. The check uses exported scores. To independently check the browser's model inference see [tools.match](../tools/match.py).
3. To compare two scorers on the same items, run `slatetide solve first.csv --compare second.csv`. The second file is aligned by label. Both are optimized at the first file's settings. The output compares scores on the **first** scale, total variation by slot and an [interference diagnostic](../study/method.md#a-sensitivity-bound).

An input with labels `0` through `n-1` is restored to numeric order. Other labels keep file order. This ensures that a lab export sorted by exposure reproduces the original index convention. The CLI seed controls independent draws. The lab's opening page instead uses fixed quantiles.

## Batches and logs

```python
import numpy as np
from slatetide import solve

rng = np.random.default_rng(11)
scores = rng.normal(size=(2, 3, 12))
policy = solve(scores, budget=3, floor=0.05)
assert policy.marginals.shape == scores.shape
np.testing.assert_allclose(policy.marginals.sum(-1), 1)
assert (policy.marginals.sum(-2) <= 1 + 1e-12).all()

pages = policy.sample(8, rng=rng)  # (2, 8, 3)
prob = policy.ratio(pages) / policy.slates
assert prob.shape == (2, 8)
assert (prob > 0).all()

# Ragged events need not be grouped by context.
context = np.array([1, 0, 1])
logged = np.array([[1, 3, 7], [3, 8, 1], [11, 0, 4]])
w = policy.ratio(logged, context=context)
assert w.shape == (3,)
```

* `solve` accepts `(..., 3, n)`. Slots, items and contexts use zero-based indexing. The last two axes index position then item. Leading axes form a batch. The implementation snapshots the input as immutable binary64 data and releases the GIL during the native pass.
* `marginals[..., j, i]` is the chance of assigning item `i` to slot `j`. Sum over positions to get the item's chance of appearing **anywhere**. `objective` sums expected scores over all three positions. Divide by three for a per-placement score.
* `ratio` is **M times probability**, where `M=n(n-1)(n-2)`. It is a likelihood ratio only relative to uniform distinct sampling. Repeated items get zero probability. A context index selects a flattened row-major batch entry. For nonuniform logging use the **actual** probability in the denominator.
* `icdf` takes the batch shape followed by optional draw axes and three values in `[0,1)`. First and third slots visit item order. The second visits descending scores, breaking ties by index. For independent draws pass independent quantiles, or use `sample`. Reusing an integer seed repeats a stream. Pass a generator for successive draws.
* `pullback(H)` differentiates the scalar inner product between `H` and the marginals at fixed settings. Use the same shape as the scores. The [method note](../study/method.md#the-reverse-pass) explains boundary conventions.

## End-to-end scripts

| Run | What to inspect |
| --- | --- |
| `python examples/allocate.py` | Impose a [minimum expected share](../study/allocation.md) and inspect the price, score and numerical optimality gap. The executable distribution mixes entire legal pages. |
| `python examples/replay.py` | Enumerate two synthetic contexts under a nonuniform logger and then sample 50,000 pages. **With competition**, exact slot DR is 0.153485, full-page DR is 0.143776 and the whole-page truth is 0.143776. |
| `python examples/torch_layer.py` | Train a toy network directly through the exposure layer. The ceiling comes from optimizing known synthetic utilities. The numbers are training diagnostics. Requires PyTorch. |
| [C and C++](../native/README.md) | Prepare a C plan once, reuse it across budgets and link an external CMake client. |

When using [the replay module](../src/slatetide/ope.py), supply a frozen or independently fitted prediction array of shape `(contexts, 3, n)`. `slot_replay` needs one row per display and its slot probability. `joint_replay` needs one true page per row, with three distinct item indices, three rewards and **one joint** density ratio. No estimator can reconstruct a missing page ID or validate a logging mechanism from marginals alone. [The field protocol](../study/design.md) treats reconstructed pages as a sensitivity check.
