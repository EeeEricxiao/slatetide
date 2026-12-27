# One distribution, three positions

**Question.** A model scores each possible placement. How should we randomize an ordered page of three distinct items, under a budget on how much mass can be moved away from uniform exploration? How would we sample from that policy, differentiate it, and assess what a log of individual placements can tell us?

[Optimizer](#the-optimizer) · [Sweeps](#quadratic-sweeps) · [Sampler](#drawing-legal-pages) · [Gradients](#the-reverse-pass) · [Policy distance](#integrating-a-contrast) · [Sensitivity](#what-slot-logs-identify) · [Gibbs](#a-control-at-matched-concentration)

## The optimizer

Fix a context with $n \ge 3$ eligible items and a $3 \times n$ score matrix $S$. Let $\mathcal A$ be the ordered triples of distinct items, $M=n(n-1)(n-2)$ and $u_a=1/M$. Write $T$ for the implicit linear map from placement scores to page scores, $(TS)_{ijk}=S_{0i}+S_{1j}+S_{2k}$. Its transpose turns a distribution into placement marginals $m=T^\top q$.

For $B \ge 0$ and $0 \le f \le 1$ solve

$$
\max_q \langle TS,q\rangle
\quad\text{subject to}\quad
\sum_a q_a=1,\quad q_a\ge f/M,\quad
M\sum_a q_a^2 - 1 \le B .
$$

* The last quantity is Pearson $\chi^2(q\Vert u)$. For a **uniform distinct** logger, $w_a=Mq_a$ has mean 1 and second moment at most $1+B$. The reciprocal moment is the asymptotic effective sample fraction under independent draws. It is neither an empirical uncertainty estimate nor an upper bound on the largest ratio.
* The floor reserves a fraction $f$ for uniform exploration. When $B=0$ or $f=1$, return $u$. Otherwise write $q=fu+(1-f)p$. The free distribution $p$ has budget $\beta=B/(1-f)^2$.
* Let $d_a$ be the deficit from the **best legal page**, divided by a common positive scale $c$. The plan uses a power of two chosen from the largest slot range. A maximizer can be found among the best three items in each slot. If an item ranks lower, at least one of the first three is unoccupied by the other two positions and weakly improves that slot. The three-slot search needs at most 27 candidates.

Suppose $L$ pages share the best score. A policy with all its free mass on them has minimum divergence $M/L-1$ in the free part, by Cauchy–Schwarz. If the budget permits, split the free mass uniformly among those pages. This includes a constant objective, for which we return $u$. In all other cases the budget binds. The optimum has the form

$$
p_a=\frac{(h-d_a)_+}{Z},\qquad
Z=\sum_b(h-d_b)_+ .
$$

**Why it works.** Choose $h$ to achieve $M\lVert p\rVert^2=1+\beta$. For any feasible free distribution $r$, we have $h-d_a \le Zp_a$ with equality wherever $p_a>0$. Thus

$$
\langle h-d,r\rangle
\le Z\langle p,r\rangle
\le Z\lVert p\rVert\lVert r\rVert
\le Z\lVert p\rVert^2
= \langle h-d,p\rangle.
$$

Since both distributions sum to one this proves optimality. Equality in both norm inequalities requires $r=p$. This proof applies even when several pages lie exactly at the threshold.

### Finding the cut without bisection

On a proposed set of $k$ pages, let $\mu$ and $v$ be the **population** mean and variance of their deficits. Temporarily allow negative masses on this set. Normalizing $h-d$ on the set gives

$$
M\lVert p\rVert^2 = \frac{M}{k}\left(1+\frac{v}{(h-\mu)^2}\right),\qquad
h = \mu + \sqrt{v}\bigg/\sqrt{\frac{(1+\beta)k}{M}-1}.
$$

Start with all pages. Compute the candidate cut and keep exactly the pages with $d_a<h$. Dropping any negative masses and renormalizing **reduces** the squared norm, since the retained sum increases and its sum of squares decreases. Dropping just zeros preserves the norm. On the smaller set the moment decreases with height for $h>\mu$, so the next cut can only move down. Previously removed pages stay inactive. A set containing only tied maxima cannot be reached before saturation, by the minimum-moment bound. Each change removes at least one page. This proves finite termination in exact arithmetic, without implying a constant iteration count.

The implementation checks the plateau first, records `passes`, and limits repeated scans to guard against unresolved cuts. Floating-point support near a tie requires additional checks. See the [repair log and stress tests](numerics.md). A solver error propagates to the caller.

## Quadratic sweeps

There is no array of length $M$ in the general solver. For each slot sort item indices by increasing slot cost, with ties in original order. The cost is the gap to the best score **in that slot**, on the common scale. The legal deficit is the sum of costs minus the best legal cost.

```text
for i in the outer slot:
    end = n
    for j in increasing cost of the next slot, skipping i:
        while end > 0 and deficit(i, j, third[end-1]) >= height:
            end -= 1
        aggregate third[0:end] excluding i and j
```

For fixed $i$, as the second item gets worse the third prefix can only shrink. Its boundary moves at most $n$ times. Each group is a constant-time lookup in prefix tables of counts and moments, with at most two forbidden ranks. Prefix moments use each of the first three ranks as a possible origin. This lets us choose the best available item as a local anchor, trim a forbidden tail and merge centered sums of squares. Deficits are always evaluated in the original slot order.

A sweep over the first slot gives global moments. With the cut fixed, rotate the outer slot through all three positions and accumulate counts and sums per placement. If $N_{ji}$ active pages include placement $(j,i)$ and their deficits sum to $D_{ji}$, then in the interior

$$
m_{ji}=\frac f n + (1-f)\frac{N_{ji}h-D_{ji}}{Z}.
$$

At a plateau the free part is just $N_{ji}/L$. Each marginal row sums to one. Each item column sums to at most one, because placements of the same item are mutually exclusive.

## Drawing legal pages

Use three independent uniform variates in $[0,1)$.

1. Draw $i$ from the first row of $m$ in item order.
2. Holding $i$ fixed, visit second items in descending score order. Each eligible $j$ receives a uniform contribution of $f(n-2)/M$ plus its free mass, using the same moving prefix as the optimizer. Compare the cumulative mass against the second variate times $m_{0i}$.
3. Visit third items in index order using the joint ratios $w_{ijk}$. Scale the last variate by the mass of $(i,j)$ times $M$. Repeated items have weight zero.

The conditional probabilities telescope to $q_{ijk}$. The last positive entry covers a possible rounding gap at the right endpoint. No rejection, independent placement draws or top-$k$ rounding is needed. In the [six-item example](../examples/posters.csv), the probability of `(Orbit, Arch, Dune)` is about 0.0661, while multiplying the three marginal probabilities gives about 0.0868.

## The reverse pass

On a fixed active set $A$, denote the restricted placement map by $T_A$. Center the active page scores to get $s=T_A S-\mathbf{1}\,\mathrm{mean}(T_A S)$. In the interior,

$$
p_A = \frac{\mathbf{1}}{k}
+ \sqrt{\frac{1+\beta}{M}-\frac{1}{k}}\;\frac{s}{\lVert s\rVert}.
$$

Differentiating this unit vector removes the radial component. Centering first removes the constant component. For a cotangent $H$ on the marginals the reverse pass is

$$
J^\top H = \frac{1-f}{cZ} T_A^\top
\left(I-\frac{\mathbf{1}\mathbf{1}^\top}{k}
-\frac{s s^\top}{s^\top s}\right) T_A H .
$$

Here $s=-c(d_A-\mu)$ and $cZ$ is in original score units. The scaling cancels the choice of internal normalization. The matrix in parentheses projects onto the tangent space of the normalization and moment constraints. On a fixed face the placement Jacobian is positive semidefinite. Adding a constant per slot, or rescaling all scores by the same positive factor, cannot change the policy.

To apply the expression, accumulate the sum of $T_A H$ for each placement with one extra prefix of the third-slot cotangents. Obtain its mean and covariance with deficit from the counts $N$, sums $D$ and $H$. Subtract the constant and centered-deficit terms per placement. Neither the matrix nor the vector indexed by active pages needs to be stored.

At an exact face change the API uses the strictly positive excess support. At uniform and saturated solutions it returns zero. Two free masses are fixed by their sum and second moment, so their derivative is also zero. A tie at saturation or a constant score with positive budget may be discontinuous. Arbitrarily close to a tie the derivative can be very large. The [PyTorch adapter](../src/slatetide/torch.py) implements first-order CPU gradients for scores alone. See [directional differences, QR comparisons and gradcheck](../tests/test_derivatives.py).

## Integrating a contrast

Two policies $P,Q$ may rank the same items differently and use different budgets and floors. For each context we need

$$
D(P,Q)=\frac{1}{M}\sum_a (w^P_a-w^Q_a)^2 .
$$

Subtracting two large second moments and a cross-product can lose the answer when the policies nearly coincide. The C code instead integrates the squared difference directly.

Fix the first item $i$. Visit second items $j$ from **worst to best under P**. The third-slot prefix eligible for P now grows. Insert each newly eligible item $k$ other than $i$ into a segment tree keyed by **Q's** third-slot rank. The cutoff in Q's order for this pair $(i,j)$ is found by binary search. Split both ranges around the rank of $j$ to forbid repeats.

| Region | Contribution |
| --- | --- |
| Both active | Query the Q prefix among inserted items |
| P alone | Query its complement among inserted items |
| Q alone | Swap policies and run the second case only |
| Neither | Multiply remaining count by squared floor difference |

Within either queried region the ratio difference $g(k)$ is an affine function of the two third-slot costs. Its change from a node anchor $k_0$ is independent of $(i,j)$. Store counts, means and centered sums of squares of $g(k)-g(k_0)$ for each kind of query. The node contributes its centered sum of squares plus its count times $(g(k_0)+\mathrm{mean\ change})^2$. The plateau slope is zero. If either policy is uniform the answer is simply the other policy's divergence.

### Costs for a single context

| C operation | Time | Extra numeric workspace |
| --- | --- | --- |
| Prepare, in-place insertion sort | $O(n^2)$ worst case | $n$ columns |
| Solve, including tie scan | $O(P n^2)$ with $P$ scans | Reuses plan |
| All marginals or one pullback | $O(n^2)$ | Reuses plan |
| One joint ratio | $O(1)$ | Constant |
| One draw given marginals | $O(n)$ | Constant |
| Integrate a contrast, given both plans | $O(n^2\log n)$ | $2n$ tree nodes |

The [C interface](../native) allows repeated queries on a plan. The Python interface snapshots immutable score and summary arrays. Its methods reconstruct native plans per batch as needed. Pass many events in one call. Timings and measured memory formulas are in the [benchmark](benchmark). All asymptotic statements above refer to exactly three distinct positions with a common catalog and an additive **scoring function**. The click mechanism may be different.

## What slot logs identify

Let $X$ denote the information available before the draw, $J$ the focal slot, $A$ the ordered page, and $Y_J$ its focal reward. Suppose that logging is conditionally randomized given the relevant information, probabilities are valid, rewards are observed consistently and there is overlap on the required support. These assumptions are application dependent. A log of item rows can have a different distribution of $X,J$ from a complete page log.

For a row with recorded slot probability $b_J(A_J\mid X)$, a frozen regression $g$ and target marginal $m$, the [slot estimator](../src/slatetide/ope.py) uses

$$
\sum_i m_{Ji}(X)g_{Ji}(X)
+ \frac{m_{J A_J}(X)}{b_J(A_J\mid X)}
  \left[Y_J-g_{J A_J}(X)\right].
$$

Conditioning on the observed focal item cancels the regression in expectation. This replaces the focal distribution and leaves the other items distributed as under the logger conditional on that focal item. If the conditional mean only depends on the focal item and pre-draw information, this also gives the target under a whole-page draw. With neighbor effects the two values can differ.

For a true page log with positive joint propensity $b(A\mid X)$ use $q(A\mid X)/b(A\mid X)$ on the **page mean** reward residual and integrate the mean of the three predictions under the target marginals. With the correct joint law this allows interactions in the click process even though the control variate is additive. For a nonuniform logger use `policy.ratio(a) / policy.slates / b_joint`. All estimators here measure a single decision, holding the context distribution fixed.

### A sensitivity bound

For this section alone suppose the logger is uniform over **distinct ordered triples** and that focal slots and contexts are sampled on the same basis for both targets. Let $\Delta=w^P-w^Q$ and $\delta=n(m^P_{J A_J}-m^Q_{J A_J})$. Then

$$
\mathbb E_u[\Delta\mid X,J,A_J]=\delta,\qquad
C^2=\mathbb E_u[(\Delta-\delta)^2]
=\mathbb E_{X,J}\left[D(P,Q)-n\sum_i (m^P_{Ji}-m^Q_{Ji})^2\right].
$$

Let $R$ be the full conditional **mean** reward given $(X,J,A)$ and let $\bar R$ condition only on $(X,J,A_J)$. The difference between the two population contrasts satisfies

$$
\left|V_{\rm page}(P-Q)-V_{\rm slot}(P-Q)\right|
=\left|\mathbb E_u[(\Delta-\delta)(R-\bar R)]\right|
\le C\sqrt{\mathbb E_u[(R-\bar R)^2]}.
$$

The last factor describes root-mean-square variation in conditional mean rewards due to the neighbors. It excludes click noise. The inequality is sharp for a response proportional to $\Delta-\delta$ around a focal baseline, with amplitude small enough to keep probabilities in range. [The simulation](simulation/worlds.json) constructs one such response.

`Policy.interference` returns the conditional coefficient per slot. To average, first square, apply the population weights, then take one square root. We weight campaigns equally and context-slot pairs by observed display frequency within each campaign. Dividing a measured contrast's absolute value by $C$ gives the RMS scale at which the **bound** first covers the point estimate. It neither measures actual interference nor accounts for statistical uncertainty. Unknown joint propensities, missing pages and incorrect linkage remain separate concerns.

## A control at matched concentration

The [Gibbs comparator](../experiments/gibbs.py) assigns free mass proportional to $\exp(t(TS)_a)$ on the same legal pages. If $Z_G(t)$ is its partition sum, the log second moment of its free-part ratio is

$$
\log M+\log Z_G(2t)-2\log Z_G(t).
$$

Its derivative is twice the difference between the expected scores at $2t$ and $t$, which is nonnegative for $t\ge 0$ by convexity of log partition. We bracket and bisect per context to reach $\log(1+\beta)$, reserving the same uniform fraction and using the same limiting solutions. This controls one joint moment. Marginal effective sample sizes, peaks and utility can still differ.

Each partition evaluation is linear in $n$. For a focal index $i$ count assignments of the other two positions strictly to the left, strictly to the right and across the split in both orders. Prefix and suffix scans accumulate singleton and distinct-pair log masses. All sums are of disjoint positive terms. Multiplying by the focal weight and summing over indices gives the partition function. Rotating the focal slot yields all marginals. The [dense oracle](oracle.json) checks both distributions on the real test contexts.

## Related methods

The optimizer uses standard geometry of divergence balls and thresholded weights. [Duchi, Glynn and Namkoong](https://arxiv.org/abs/1610.03425) discuss divergence-constrained reweighting in robust optimization. [Chi-squared preference optimization](https://arxiv.org/abs/2407.13399) provides another use of a chi-square penalty in policy learning. [Sparsemax](https://proceedings.mlr.press/v48/martins16.html) and [SparseMAP](https://proceedings.mlr.press/v80/niculae18a.html) treat sparse differentiable maps, including structured prediction. Here the **joint probability vector** has a fixed upper bound on its squared norm. That constraint produces the extra radial projection above.

[Off-policy evaluation for slate recommendation](https://proceedings.neurips.cc/paper/2017/file/5352696a9ca3397beb79f116f3a33991-Paper.pdf) and [control variates for slate evaluation](https://proceedings.neurips.cc/paper_files/paper/2021/hash/1e0b802d5c0e1e8434a771ba7ff2c301-Abstract.html) study the role of structural assumptions in reducing variance. The [field study](README.md) uses per-position feedback and examines what is lost when conditioning on that position alone. The claims here concern this implementation and these experiments. We make no priority claim for the underlying optimization or estimation identities.
