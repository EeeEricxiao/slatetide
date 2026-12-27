# What does personalization buy at a fixed exploration budget?

**On these two held-out days, a contextual neural model did not establish an advantage over a smoothed item model.** At a per-context joint chi-square budget of 3 the estimated difference was **−0.762 clicks per 10,000 displays**. A paired time-block interval spans **−2.225 to +0.699**. This is the comparison fixed in advance. It is an offline estimate for one displayed position at a time.

[Protocol](design.md) · [Frozen weights](lock.md) · [Optimizer and estimands](method.md) · [Replay instructions](reproduce.md) · [Interactive results](https://eeeericxiao.github.io/slatetide/#study)

![The neural forecast is positive at all five budgets. Every paired replay interval includes zero.](figures/replay-en.svg)

## Data and chronology

We used the three Random campaigns of the [Open Bandit Dataset](DATA.md). Every row has a displayed item, position, click and slot propensity. We verified the item domains and uniform marginal propensities. We used no Thompson-sampling traffic. The 2,691,861 rows cover seven days in November 2019, with ten-minute guards before validation and test. A total of 4,914 rows fall in those guards.

| Campaign | Items | Train rows / clicks | Validation rows / clicks | Test rows / clicks | Test feature tuples |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 80 | 758,403 / 2,545 | 229,850 / 845 | 383,516 / 1,373 | 339 |
| men | 34 | 259,983 / 1,276 | 67,737 / 360 | 124,638 / 683 | 286 |
| women | 46 | 487,722 / 2,315 | 142,651 / 668 | 232,447 / 1,169 | 284 |

Tuples combine four anonymized features. Individual category levels were known at test time. Tuples need not represent unique visitors. No prediction uses the timestamp, identities, affinity columns or prior clicks. A temporal split cannot rule out returning users or changes in traffic.

1. [Design](design.md) at `18ef159` followed inspection of the schema, aggregate information and an action-only probe. [Development rules](development.md) at `6b37b78` followed training and validation summaries. These are local Git milestones, without independent preregistration.
2. [Selection](selection.json) at `82eeaef` records 39 candidate settings evaluated across campaigns and a shared choice per model family. The chosen neural model already trailed the pooled alternative on validation. The test comparison was unchanged.
3. [Test evidence](results) at `c285b7e` came from two identical passes using the originally frozen parameters. Following numerical repairs an additional training and test replay reproduced the settings and all reported estimates to nine decimal places. The exposure-aware tensors differ slightly on refit. Read the [numerical change log](numerics.md) for details.

## Which policies were compared?

A smoothed **pooled** click rate uses item and placement only. **Additive** and **neural** extend that offset with context-dependent log odds. The selected neural model averages three rank-eight gated decoders. The **collapsed** model averages its predictions over the training mixture of contexts before solving. **Aware** takes 24 additional gradient steps through the policy using a cross-fitted training reward objective. See the [full training recipe](development.md). No tuning uses the final two days.

Each scorer drives the same three-position optimizer with no repeats and 5% uniform exploration. **Gibbs** uses the neural scores and a log-partition calculation over ordered distinct triples to match the joint second moment in every context. **Uniform** provides an anchor. The budget is an upper bound. No tested fitted policy saturated on its best-score plateau in this experiment.

## Full test window

Results below use **equal campaign weights**. The direct term (DM) uses the same frozen neural regression for every policy. IPS reweights logged clicks. SNIPS normalizes those weights **within** each campaign. DR adds the weighted residual to the direct prediction. Each value is in clicks per 10,000 displayed items. ESS is the mean empirical slot weight effective sample fraction, and peak is the largest **observed slot** ratio across campaigns.

| Policy at B = 3 | DM | IPS | SNIPS | DR | ESS | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 46.30 | 46.96 | 46.96 | 46.85 | 100.0% | 1.00 |
| Pooled | 58.29 | 54.65 | 54.33 | 54.09 | 57.2% | 5.09 |
| Additive | 60.35 | 54.29 | 53.94 | 53.64 | 56.5% | 6.64 |
| Neural | 62.15 | 54.04 | 53.67 | 53.33 | 54.9% | 9.97 |
| Collapsed | 58.41 | 54.56 | 54.22 | 53.98 | 56.7% | 5.20 |
| Aware | 61.33 | 53.19 | 52.86 | 52.51 | 54.7% | 10.52 |
| Gibbs | 59.16 | 52.64 | 52.34 | 52.00 | 62.7% | 12.93 |

[All policies, campaign results, actual CTRs and weight diagnostics](estimates/policies.csv). Uniform IPS equals the observed rate because its weights are exactly one. Uniform DR differs slightly because predictions averaged over all possible items can differ from those on the displayed sample.

By design the neural policy maximizes the sum of the same predictions used in DM. The optimized forecast favors it by **3.856** over pooled. IPS, SNIPS and DR all put its point estimate slightly below pooled. Optimizing the fitted score can select its errors as well as its signal. These data cannot determine how much of the disagreement comes from that effect, temporal change or sampling variation.

| Paired slot DR difference | Mean | 30-minute block interval | all | men | women |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Neural − pooled** | **−0.762** | **[−2.225, +0.699]** | +1.387 | −1.161 | −2.512 |
| Neural − additive | −0.313 | [−1.154, +0.522] | +0.873 | −0.282 | −1.529 |
| Neural − collapsed | −0.649 | [−2.119, +0.818] | +1.086 | −0.429 | −2.604 |
| Neural − aware | +0.817 | [+0.074, +1.567] | +0.395 | +1.037 | +1.018 |
| Neural − Gibbs | +1.327 | [+0.774, +1.894] | +2.305 | +0.370 | +1.306 |
| Neural − uniform | +6.478 | [+4.290, +8.877] | +12.119 | +2.460 | +4.856 |
| Pooled − uniform | +7.240 | [+5.234, +9.338] | +10.732 | +3.621 | +7.368 |

Only the first row is primary. The others and the sweep over budgets are descriptive. No multiple-comparison adjustment is applied. The positive comparison against uniform would give a very different impression of the benefit of personalization.

### Concentration and dependence

![The largest joint ratio and the mean theoretical effective fraction for slot observations at matched joint budgets](figures/concentration-en.svg)

Under hypothetical uniform distinct logging both neural policies have a population **joint** effective sample fraction of 25% at budget 3. Across every possible page for the test contexts, the maximum joint ratio is **17.75** for the quadratic policy and **251.45** for Gibbs. Yet the mean theoretical slot ESS fraction is **55.1%** for quadratic and **63.1%** for Gibbs. Matching a moment of whole pages leaves other operational trade-offs open.

The [paired intervals](estimates/contrasts.csv) resample 96 contiguous, nonoverlapping half-hours as units. Each of 20,000 replicates uses the same time draws across campaigns and policies, recomputes each campaign's numerator and denominator, then averages its paired differences. The primary block standard error is 0.746 compared with 0.574 treating every row as independent. The 2.5th and 97.5th percentiles change with block length.

| Time unit | Blocks | Standard error | Primary interval |
| --- | ---: | ---: | ---: |
| 5 minutes | 576 | 0.756 | [−2.273, +0.704] |
| **30 minutes** | 96 | 0.746 | [−2.225, +0.699] |
| 120 minutes | 24 | 0.470 | [−1.615, +0.233] |

These ranges describe stability under reweighting this **48-hour** period. With only 24 long blocks a narrower interval can be misleading. No interval includes model-selection or training uncertainty, other weeks, errors in logging assumptions, or arbitrary dependence between blocks.

## Can we recover whole pages?

The files have no page key and supply only placement propensities. We used [a linkage diagnostic](../experiments/data.py), without consulting rewards during matching. Within runs of identical complete feature strings, including affinity columns, connect successive rows up to 50 ms apart. Require a component of exactly three rows, one per position and three distinct items. A chain can span up to twice the gap. Sort candidates within campaign by earliest event. The results are **candidate triples**, with no guarantee that they correspond to pages.

| Campaign | Triples | Rows kept | Clicks kept | Duration p50 / p95, ms | Same as previous | Independent uniform reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 124,230 | 97.18% | 90.53% | 0.89 / 12.74 | 34.53% | 0.000203% |
| men | 40,580 | 97.67% | 90.63% | 0.94 / 14.68 | 37.32% | 0.002785% |
| women | 76,042 | 98.14% | 90.68% | 0.90 / 12.57 | 36.01% | 0.001098% |

**Selection is substantial.** The 240,852 triples retain 722,556 of 740,601 displays (97.56%) but just 2,922 of 3,225 clicks (90.60%). Within `women`, the dropped rows have 252.26 clicks per 10,000 versus 46.47 among those kept. The repetition rate is inconsistent with the simple picture of independent uniform draws for successive candidates. It alone does not identify the cause, the conditional page law, or the validity of the logged marginal propensities.

For comparison only, suppose a logged page has probability $1/[n(n-1)(n-2)]$. Keep the observed candidates, slot predictions and scores identical for both estimators. Reweight the mean residual by one hypothetical joint ratio or use the three slot ratios separately. The estimates of **neural minus pooled** then change as follows.

| Adjacent gap | Matched slot DR | Hypothetical joint DR | Joint minus slot |
| --- | ---: | ---: | ---: |
| 10 ms | −0.138 | −1.575 | −1.437 |
| 50 ms | −0.380 | −2.007 | −1.627 |
| 100 ms | −0.340 | −1.877 | −1.537 |
| 500 ms | −0.245 | −2.068 | −1.824 |

At 50 ms the paired intervals are [−1.791, +1.014] for slot, [−5.104, +1.006] for joint and [−4.369, +1.102] for their difference. This shift cannot establish interference in the field. See [all windows](estimates/linkage.csv) and [all paired intervals](estimates/contrasts.csv).

### What if neighbors matter?

Under the same hypothetical law the [interference bound](method.md#a-sensitivity-bound) on the **full test context mix** has coefficient 1.075971 for the primary contrast. If RMS variation of the conditional mean click probability with neighbors is $\sigma$ clicks per 10,000, the population slot and joint contrasts differ by at most $1.075971\,\sigma$. A value of 0.7083 per 10,000 makes that bound as large as the absolute point estimate. The [sensitivity table](estimates/sensitivity.csv) reports this scale for each comparison. We cannot estimate the required RMS from the published placement probabilities alone. Even setting it to zero would leave the sampling uncertainty.

## A check with known answers

The [simulation](../experiments/simulation.py) enumerates all 504 distinct triples for each of six contexts. Both targets and variances can be computed exactly. It then samples 2,000 trials per world and dependence regime, each containing 768 clusters of 16 pages. The click levels are deliberately synthetic. The estimand is a contextual policy minus a fixed one, in clicks per 10,000 displayed items.

| Response law | Slot truth | Whole-page truth | Absolute gap | RMS bound |
| --- | ---: | ---: | ---: | ---: |
| No interaction | +16.50 | +16.50 | 0.00 | 0.00 |
| Competition within category | +12.70 | +30.68 | 17.99 | 803.46 |
| Aligned residual | +16.50 | −16.50 | 33.01 | 33.01 |

The last world holds **every conditional focal click mean** fixed relative to the first world. Its response to neighbors changes enough to reverse the sign of the whole-page effect and attain the bound. The competition example shows how loose the same bound can be.

Dependence is a separate issue. In the no-interaction world, repeat the same context and page within a cluster. With probability 0.2 share the click draws too. For nominal 95% slot intervals, treating pages as independent then covers the slot truth in **69.1%** of simulated trials. Using cluster-level standard errors gives **94.95%**. This simulation knows its clusters. It does not calibrate the field bootstrap. [Exact targets](simulation/worlds.json) · [Bias, RMSE, standard errors and coverage](simulation/performance.csv)

## Audit trail

* **No download.** The [aggregate panels](results) store five-minute sufficient statistics, cross-products for paired errors and diagnostics. All tables, bootstrap intervals and vector figures can be rebuilt from these files.
* **Independent enumeration.** A separate [NumPy implementation](../experiments/oracle.py) evaluated the primary policies and matched Gibbs control on 909 campaign-context combinations spanning 203,248,704 legal triples. The [recorded largest rate discrepancy](oracle.json) was below $5\times 10^{-10}$ per 10,000. Agreement checks arithmetic only.
* **Provenance.** Data and derived empirical artifacts are based on the Open Bandit Dataset from ZOZO, Inc., Saito et al. (2021), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processing includes temporal splits, aggregation, fitting, resampling and plotting. [Source and citation](DATA.md) · [Code license](../LICENSE).
