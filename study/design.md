# Locked evaluation design

This is a repository timestamp for the analysis plan, not an external preregistration. It predates fitting on the Random logs. It follows inspection of the schema, a small header sample from `men`, published aggregate CTRs, counts, contexts, timestamp gaps and action repetition across the three files. A data-shape probe skipped the outcome field. There has been no candidate scoring on the final two days.

## Question

Given the **same per-context bound on the second moment of a whole-slate importance ratio**, does a learned contextual scorer improve on a context-free click model? The primary contrast is the neural click scorer against the pooled item-and-slot scorer, both using the quadratic policy, with a Pearson chi-square budget of **3** and a uniform floor of **0.05**. The outcome is a click on the logged position, expressed as clicks per 10,000 displayed items. Positive differences favor the first policy. A result can be negative.

The bound is on an assumed joint law. It does not equalize observed weight maxima, marginal second moments or sampling variances. We will report the actual diagnostics.

## Time split and access

Use all three [Random campaign files](DATA.md), with no sampled subset, no Bernoulli TS rows and no click-based filtering. Times are UTC. Intervals include the start and exclude the end.

| Partition | Start in November 2019 | End in November 2019 |
| --- | --- | --- |
| Train | 24 at 00:00 | 27 at 23:50 |
| Validation | 28 at 00:00 | 28 at 23:50 |
| Test | 29 at 00:00 | December 1 at 00:00 |

Leave ten minutes unused before each boundary. This reduces the immediate overlap in displayed actions. There are no user identifiers with which to enforce new-user generalization. Returning visitors and longer-lived temporal dependence can cross the split.

Use only the four anonymized categorical fields for personalization. Fit maps on training rows with a separate unknown level. Item index and position are available to the scorer. Exclude time, click histories and affinity features from prediction. Grouping diagnostics may compare the complete feature strings, including affinities, for equality. No raw event, hash string, user-level feature vector or upstream file will be shipped.

## Training and comparisons

Train separately per campaign, freeze all settings and fitted artifacts before evaluating the final interval. No refit on validation. The development phase can use validation to settle architecture, shrinkage, epochs and optimization details. Record the candidates, selection rule, seeds and final scores on validation in a separate lock before looking at test outcomes. Preserve all of the following comparisons.

* Uniform exposure.
* A context-free, hierarchically smoothed item and slot CTR model.
* A regularized additive categorical scorer, allowing item preferences to change with individual features.
* A nonlinear factorized neural scorer trained on Bernoulli outcomes.
* An exposure-aware variant initialized from that neural scorer, fine-tuned using the policy Jacobian and a regularized offline reward objective.
* A Gibbs law over **distinct** triples using the same neural scores, matching the joint second moment and exploration floor. Solve the temperature separately for each context. The quadratic optimizer has a model-score advantage by construction. This implies no true CTR ordering.

All learned scorers use the quadratic policy except the named Gibbs control. Sweep budgets 0.25, 1, 3, 9 and 31. Keep 0.05 of the distribution uniform. If a score plateau makes a budget unattainable, use the minimum second moment among optimal policies and report the achieved divergence. These are one-step recommender policies, with no simulated change to future traffic.

## Primary estimator

For a displayed slot `j`, context `x`, recorded item `a`, click `y` and logged per-position probability `p`, let `m` be the candidate's slot marginal. Use the **same frozen neural click predictor** `h` as the control variate for every policy. Compute

```text
DR = sum_i m[j,i] h[j,i] + (m[j,a] / p) (y - h[j,a]).
```

The primary estimator is the paired difference of row means, averaged equally over campaigns. Report DR also for uniform. Its weighted residual and direct term need not cancel row by row. Show ordinary IPS, direct prediction, self-normalized IPS, ratio mean, effective sample fraction, largest weight and actual logged CTR. Compare the neural, exposure-aware, additive, Gibbs and pooled alternatives to uniform and to the neural scorer. Treat all contrasts outside the stated primary comparison as descriptive.

This is a **slot estimand**. Under valid conditional propensities, it keeps the logging distribution of the other positions given the selected focal item. It can represent simultaneous replacement of all slots if the reward for a slot has no dependence on its neighbors. The file supplies no page key and no joint propensity. We will not claim that a measured difference is a live deployment gain.

## Dependence and linkage diagnostics

1. Divide the 48 test hours into 96 nonoverlapping 30-minute UTC blocks. Draw 20,000 bootstrap replicates of 96 blocks with replacement, jointly across campaigns and policies. Recompute means from selected sums and counts, then average the paired campaign contrasts. Give the 2.5th and 97.5th percentiles. Repeat with 5- and 120-minute blocks. Report the naive independent-row precision as a diagnostic. Treat all ranges as sensitivity to time sampling on this short window. They omit training uncertainty, other weeks and dependence outside the blocks.
2. Group test events by complete feature equality and successive gaps of at most 50 ms. Retain only connected components with exactly three records, one per slot, and three distinct items. Repeat at 10, 100 and 500 ms. Report row **and click** retention, interval duration, consecutive ordered-triple repetitions and the independent uniform reference. A reconstructed triple may be incorrect. Grouping can itself select on outcomes.
3. On the retained rows compare slot DR against joint DR using the same scores for budgets of 3. The latter weights the three residuals by one joint likelihood ratio under a **hypothetical** uniform, ordered, without-replacement logging law. Match the population of the two estimates exactly. Show the paired change, time-block sensitivity and the joint weight diagnostics. No test of observed repetition establishes the hypothetical law or independence.
4. Compute a conditional interference sensitivity curve. Under the hypothetical law use the RMS of the joint ratio minus the slot ratio to bound the difference between the two population targets as within-slot conditional mean rewards change with neighbors. Give the bound for the primary contrast and its break-even RMS scale. State explicitly that this cannot repair unknown logging probabilities, censoring, linkage errors or model selection.
5. Independently simulate known policies and click laws with and without interference and temporally repeated slates. Compare against exact enumerated population values. Include a case in which the interference bound is attained to numerical precision.

## Reporting

Ship the plan, code, fitted parameters, aggregate evidence, a local replay route and both positive and adverse results. Separate numerical tolerances, model variation and time resampling. Any deviations should be documented before further outcome access. The dataset and source publication are linked in [DATA.md](DATA.md).
