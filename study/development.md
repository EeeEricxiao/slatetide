# Scorer development recipe

This supplements [the evaluation design](design.md). It follows inspection of the training and validation **counts**, including category frequencies, click rates and item correlations across these two partitions. No candidate has been fitted. The two final days remain reserved.

## Candidate family

Use separate fits per campaign and a shared hyperparameter selection across campaigns. Fit on binomial counts in each (feature tuple, slot, item) cell. Unexposed cells are absent from the likelihood. Denote the number of items by K. The bias correction for context-free predictions is also the offset for the contextual models.

* **Pooled.** Shrink item rates toward the training mean with 250, 2,000 or 8,000 pseudo-exposures. Multiply by the ratio of slot to overall click rates. Shrink each slot-item cell toward that product with 1,000 or 5,000 pseudo-exposures, or use the product directly.
* **Additive.** Use one indicator per training category, centered by the training frequency in that field. Use a zero centered vector for an unknown field. A scalar linear term adjusts the log odds across the catalog. A second linear map changes the relative preference per item, centered across items. Share these shifts across slots. Penalize item coefficients at 8, 32, or 128.
* **Neural.** Use the same offset and scalar adjustment. Replace the preference map with `tanh(XW) * (1 + tanh(XG))` followed by a linear item decoder, centered across items. Candidate (width, penalty) pairs are (8,2), (8,8), (8,24), (2,8) and (16,8). Average click probabilities from three fits with seeds 103, 211 and 509.
* **Collapsed.** Average the selected neural model's predicted probabilities over the **training** context distribution, then solve the policy from that fixed matrix. This additional control isolates using the profile at serving time from improving an item scorer by fitting it with context.
* **Exposure-aware.** Start from an independent copy of the entire chosen neural ensemble. Tune its exposure at budget 3 using the objective below, keeping the same inputs, rank, number of members and deployment code.

## Selection

Choose the pooled, additive and neural configurations in that order by the smallest mean validation negative log likelihood per impression, with equal campaign weights. Use the chosen pooled offset for both contextual fits. For the additive and neural models optimize total training negative log likelihood plus half the penalty times squared parameter norms. Fix the scalar term's penalty at 8. Train with full-batch Adam, initial learning rate 0.03 and cosine decay to 0 over 224 updates. Compare updates 32, 96 and 224. Select the neural ensemble as a unit. Use CPU binary64 throughout.

For exposure-aware tuning, build a training pseudo-outcome by splitting training at the start of day 3. For each half, fit the chosen pooled recipe on the opposite half. For cell (x,j,i) with n displays and y clicks, let N be the total slot displays for (x,j) in this half, and h the opposite-half prediction. Add `N h + K (y - n h)` to the pseudo-outcome. This is nuisance cross-fitting **within** the training objective. There is no claim of unbiased evaluation on training rows.

Optimize the predicted lift relative to uniform, divided by training clicks, less a penalty times the mean squared change in ensemble log odds. Average the penalty uniformly over candidate items and by training frequency over context-slot pairs. Run Adam with learning rate 0.012 for 24 steps at penalties 1 and 8. Compare steps 4, 12 and 24 by validation DR at budget 3 using the frozen neural predictor as control variate, maximizing mean lift over uniform across campaigns. Keep the best **nonzero** step even if none beats the initial model. Report the initial model separately.

Break numerical ties by candidate order as listed above, then earlier updates. No choice uses test feedback. This process spends the validation data and can overfit it, especially for direct reward tuning.
