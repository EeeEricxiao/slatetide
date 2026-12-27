# Frozen scorers

The [design](design.md) and [development recipe](development.md) precede fitting. This lock follows **development-only** fitting. The held-out days have not been used to evaluate a candidate. The [selection record](selection.json) stores all 39 grid entries, campaign scores, training totals, chosen settings and the SHA-256 digests of the three parameter archives.

| Scorer | Selection | Validation DR minus uniform per 10,000 |
| --- | --- | ---: |
| Pooled | 8,000 item and 5,000 cell pseudo-exposures | +8.012 |
| Additive | Penalty 128, update 224 | +8.365 |
| Neural | Width 8, penalty 24, update 96 | +7.687 |
| Collapsed | Same neural parameters, training mixture | +8.087 |
| Exposure-aware | Penalty 8, update 24 | +7.294 |

These values are equal-campaign means at budget 3. Validation is used for model selection. Its estimates are not the final comparison. The neural model trails the pooled model on validation and remains the first member of the primary contrast. The exposure-aware fit underperforms its initialization. There will be no switch to the highest-scoring arm.

Two complete training runs on the same Windows host produced byte-identical archives and selection records. The environment used Python 3.12.14, NumPy 2.4.6, CPU operations in PyTorch 2.11.0+cu128, one BLAS and PyTorch thread and the MSVC C11 extension with strict floating point. A different math library can change floating-point values, tie ordering and training trajectories.

## Parameter format and attribution

The [weight files](weights) are NumPy archives with no pickle payload. Each contains counts of categorical levels, empirical training frequencies, a 3 by K matrix of pooled probabilities, the collapsed prediction and linear or gated model parameters. To use these with the published categories, rebuild the first-seen maps locally from the pinned files. No mapping back to upstream strings is included. Do not infer demographic attributes from the anonymous codes.

These are fitted derivatives of the Open Bandit Dataset from ZOZO, Inc., described by Saito, Aihara, Matsutani and Narita (2021). The changes include aggregation, estimation and optimization as described above. The archives and empirical results retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) attribution. See the [data note](DATA.md). The implementation is under [MIT](../LICENSE).
