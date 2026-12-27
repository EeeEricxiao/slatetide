/* SPDX-License-Identifier: MIT */
#include "slatetide.h"

#include <float.h>
#ifdef __wasm__
#define isfinite(x) __builtin_isfinite(x)
#define sqrt(x) __builtin_sqrt(x)
#else
#include <math.h>
#endif

const char *st_error(int code) {
    switch (code) {
        case ST_OK: return "success";
        case ST_SHAPE: return "expected three slots and 3 to 32768 items";
        case ST_NUMBER: return "input must be finite and slot ranges representable";
        case ST_RANGE: return "invalid budget, exploration floor or uniform variate";
        default: return "could not resolve the active set at double precision";
    }
}

/* Sorting dominates neither memory nor time. Insertion sort is in-place,
 * deterministic on ties and bounded by the cost of a single dense pass. */
static void order(st_column *w, int n, int row) {
    for (int i = 0; i < n; ++i) {
        int j = i;
        while (j) {
            int prev = w[j - 1].sorted[row];
            if (w[prev].cost[row] < w[i].cost[row] ||
                (w[prev].cost[row] == w[i].cost[row] &&
                 w[prev].residual[row] <= w[i].residual[row])) break;
            w[j].sorted[row] = w[j - 1].sorted[row];
            --j;
        }
        w[j].sorted[row] = i;
    }
    for (int i = 0; i < n; ++i)
        w[w[i].sorted[row]].rank[row] = i;
}

/* A power-of-two scale preserves exact ties for integer feature scores.
 * IEEE binary64 is also the representation used by the Python and Wasm APIs. */
typedef union { double number; uint64_t bits; } binary64;

static double power_scale(double range) {
    if (range == 0.0) return 1.0;
    if (range < DBL_MIN) return DBL_MIN;
    binary64 value;
    value.number = range;
    value.bits &= UINT64_C(0x7ff0000000000000);
    return value.number;
}

/* Recover rounding error of a+b. Use strict arithmetic, without reassociation. */
static inline double tail(double a, double b, double sum) {
    double right = sum - a;
    return (a - (sum - right)) + (b - right);
}

static inline double correction(double a, double b, double c, double sum) {
    double ab = a + b;
    return tail(a, b, ab) + tail(ab, c, sum);
}

int st_prepare(st_plan *plan, int n, const double *score, st_column *w) {
    if (n < 3 || n > ST_MAX_ITEMS) return ST_SHAPE;
    double scale = 0.0;
    for (int row = 0; row < 3; ++row) {
        const double *s = score + row * n;
        double high = s[0], low = s[0];
        for (int i = 0; i < n; ++i) {
            if (!isfinite(s[i])) return ST_NUMBER;
            if (s[i] > high) high = s[i];
            if (s[i] < low) low = s[i];
        }
        if (!isfinite(high - low)) return ST_NUMBER;
        if (high - low > scale) scale = high - low;
        for (int i = 0; i < n; ++i) {
            w[i].cost[row] = high - s[i];
            w[i].residual[row] = tail(high, -s[i], w[i].cost[row]);
        }
    }
    scale = power_scale(scale);
    for (int row = 0; row < 3; ++row) {
        for (int i = 0; i < n; ++i) {
            w[i].cost[row] /= scale;
            w[i].residual[row] /= scale;
        }
        order(w, n, row);
    }
    /* At most two better items per slot can be unavailable. */
    double best = 7.0, residual = 0.0;
    for (int a = 0; a < 3; ++a) {
        int i = w[a].sorted[0];
        for (int b = 0; b < 3; ++b) {
            int j = w[b].sorted[1];
            if (j == i) continue;
            for (int c = 0; c < 3; ++c) {
                int k = w[c].sorted[2];
                if (k == i || k == j) continue;
                double x = w[i].cost[0], y = w[j].cost[1], z = w[k].cost[2];
                double cost = x + y + z;
                double extra = correction(x, y, z, cost) +
                               (w[i].residual[0] + w[j].residual[1] + w[k].residual[2]);
                if ((cost - best) + (extra - residual) < 0.0) {
                    best = cost;
                    residual = extra;
                }
            }
        }
    }
    plan->n = n;
    plan->cardinality = (double)n * (n - 1) * (n - 2);
    plan->scale = scale;
    plan->minimum = best;
    plan->correction = residual;
    plan->work = w;
    return ST_OK;
}

/* Rotate the outer slot to accumulate all three marginal distributions.
 * Preserve addition order even at a floating point threshold. */
static inline double gap(const st_plan *plan, int row, int i, int j, int k) {
    const st_column *w = plan->work;
    int u = row == 0 ? i : (row == 1 ? k : j);
    int v = row == 0 ? j : (row == 1 ? i : k);
    int t = row == 0 ? k : (row == 1 ? j : i);
    double a = w[u].cost[0], b = w[v].cost[1], c = w[t].cost[2];
    double sum = a + b + c;
    double d = sum - plan->minimum;
    /* When sum and minimum are within a factor of two, their binary64
     * subtraction is exact but may expose low bits lost in the operands.
     * Recover both rounding errors, in the same order as st_prepare. */
    if (plan->minimum > 0.0 && d < plan->minimum) {
        double extra = correction(a, b, c, sum) +
                       (w[u].residual[0] + w[v].residual[1] + w[t].residual[2]);
        d += extra - plan->correction;
    }
    return d;
}

static inline double distance(const st_column *w, int row, int i, int j) {
    return (w[i].cost[row] - w[j].cost[row]) + (w[i].residual[row] - w[j].residual[row]);
}

/* Prefix moments for the innermost slot. At most two elements are forbidden.
 * Anchor each sum at the first available rank, which is always 0, 1 or 2.
 * This avoids cancelling a large excluded score when the tail is nearly tied. */
static void prefix(st_plan *plan, int row, const double *h) {
    st_column *w = plan->work;
    double test = 0.0;
    for (int k = 0; k < plan->n; ++k) {
        int i = w[k].sorted[row];
        for (int r = 0; r < 3; ++r) {
            double d = k > r ? distance(w, row, i, w[r].sorted[row]) : 0.0;
            w[k].first[r] = d + (k ? w[k - 1].first[r] : 0.0);
            w[k].second[r] = d * d + (k ? w[k - 1].second[r] : 0.0);
        }
        if (h) test += h[row * plan->n + w[k].sorted[row]];
        w[k].test = test;
    }
}

typedef struct {
    double count, sum, m2, test;
} group;

/* The ordered (i,j) prefix gets all third ranks less than end, except i,j.
 * count, sum of deficits, centered sum of squares, and sum of test scores. */
static inline group collect(const st_plan *plan, int row, int i, int j, int end,
                            const double *h, int need_m2) {
    group result = {0};
    const st_column *w = plan->work;
    int n = plan->n, y = (row + 1) % 3, z = (row + 2) % 3;
    int a = w[i].rank[z], b = w[j].rank[z];
    /* Do not include a forbidden tail and then subtract it. Its squared
     * gap can dwarf the entire variance of a nearly tied legal prefix.
     * After at most two decrements the largest term is a retained one. */
    while (end && (a == end - 1 || b == end - 1)) --end;
    int count = end - (a < end) - (b < end);
    if (count == 0) return result;

    int r = 0;
    while (a == r || b == r) ++r;
    int origin = w[r].sorted[z];
    double low = gap(plan, row, i, j, origin);
    double sum = w[end - 1].first[r], sq = w[end - 1].second[r];
    if (a > r && a < end) {
        double v = distance(w, z, i, origin);
        sum -= v;
        sq -= v * v;
    }
    if (b > r && b < end) {
        double v = distance(w, z, j, origin);
        sum -= v;
        sq -= v * v;
    }
    if (count == 1 || sum < 0) sum = 0.0;
    result.count = count;
    result.sum = low * count + sum;
    if (need_m2 && count > 1) {
        double m2 = sq - sum * sum / count;
        if (m2 > 0) result.m2 = m2;
    }
    if (h) {
        double s = w[end - 1].test;
        if (a < end) s -= h[z * n + i];
        if (b < end) s -= h[z * n + j];
        result.test = count * (h[row * n + i] + h[y * n + j]) + s;
    }
    return result;
}

typedef struct {
    double count, mean, m2;
} moments;

/* Pool variances before division. Raw second moments around zero would lose
 * precision for scores concentrated near a shared deficit. */
static inline void merge(moments *m, group g) {
    double delta = g.sum / g.count - m->mean;
    double size = m->count + g.count;
    double weight = g.count / size;
    m->m2 += g.m2 + delta * delta * m->count * weight;
    m->mean += delta * weight;
    m->count = size;
}

static inline int shrink(const st_plan *plan, int row, int i, int j,
                         int end, double height) {
    while (end > 0) {
        int k = plan->work[end - 1].sorted[(row + 2) % 3];
        if (gap(plan, row, i, j, k) < height) break;
        --end;
    }
    return end;
}

/* For fixed i, j scans in increasing cost. The end of the eligible third
 * prefix can only move left. Each pointer therefore advances at most n times.
 * A distribution pass needs moments. A derivative pass needs per-item totals. */
static moments scan(st_plan *plan, int row, double height, const double *h, int distribution) {
    int n = plan->n, y = (row + 1) % 3;
    st_column *w = plan->work;
    moments m = {0};
    for (int i = 0; i < n; ++i) {
        group sums = {0};
        int end = n;
        double x = w[i].cost[row];
        int limit = x - plan->minimum <= height + 8.0 * DBL_EPSILON ? n : 0;
        for (int b = 0; b < limit; ++b) {
            int j = w[b].sorted[y];
            if (i == j) continue;
            end = shrink(plan, row, i, j, end, height);
            if (end == 0) break;
            group g = collect(plan, row, i, j, end, h, distribution);
            if (!g.count) continue;
            if (distribution) {
                merge(&m, g);
            } else {
                sums.count += g.count;
                sums.sum += g.sum;
                sums.test += g.test;
            }
        }
        if (!distribution) {
            w[i].count[row] = sums.count;
            w[i].deficit[row] = sums.sum;
            w[i].link[row] = sums.test;
        }
    }
    return m;
}

/* A face with k unequal scores needs a strictly larger free-part second
 * moment than M/k. If a rounded cut leaves only k at that exact budget,
 * restore the first excluded score level for the tangent calculation. Use
 * the least binary64 threshold containing that level. This exceptional
 * search is quadratic, with the same monotone endpoints as scan. */
static double include_next(const st_plan *plan, double cut) {
    int n = plan->n;
    const st_column *w = plan->work;
    binary64 next;
    next.number = 7.0;
    for (int i = 0; i < n; ++i) {
        int end = n;
        for (int r = 0; r < n; ++r) {
            int j = w[r].sorted[1];
            if (i == j) continue;
            end = shrink(plan, 0, i, j, end, cut);
            for (int t = end; t < n; ++t) {
                int k = w[t].sorted[2];
                if (k == i || k == j) continue;
                double d = gap(plan, 0, i, j, k);
                if (d < next.number) next.number = d;
                break;
            }
        }
    }
    next.bits += 1;
    return next.number;
}

int st_solve(st_plan *plan, double radius, double base, st_policy *p) {
    if (!isfinite(radius) || radius < 0.0 || !isfinite(base) || base < 0.0 || base > 1.0)
        return ST_RANGE;
    double size = plan->cardinality;
    *p = (st_policy){ST_UNIFORM, 0, base, radius, size, 0, 0, 0, 0};
    if (base == 1.0 || radius == 0.0) return ST_OK;
    double free_mass = 1.0 - base;
    double beta = radius / (free_mass * free_mass);
    if (beta > size - 1.0) beta = size - 1.0;
    prefix(plan, 2, NULL);
    /* Resolve ties before iterating. At exact saturation, roundoff in a cut
     * must not leave a zero-mass runner-up in the derivative's active set. */
    moments top = scan(plan, 0, DBL_MIN, NULL, 1);
    ++p->passes;
    if (top.count == 0.0) return ST_NUMERICS;
    if (top.count == size) return ST_OK;
    double saturation = (size - top.count) / top.count;
    if (beta >= saturation * (1.0 - 8.0 * DBL_EPSILON)) {
        p->mode = ST_MAXIMA;
        p->height = DBL_MIN;
        p->active = p->mass = top.count;
        return ST_OK;
    }
    double previous = 0.0;
    double cut = 7.0;  /* Every normalized deficit is between 0 and 6. */
    while (p->passes < 128) {
        ++p->passes;
        moments m = scan(plan, 0, cut, NULL, 1);
        if (m.count == 0 || m.count > size) return ST_NUMERICS;
        double variance = m.m2 / m.count;
        double slack = (beta * m.count - (size - m.count)) / size;

        if (previous && m.count > previous) return ST_NUMERICS;
        int resolved = m.count == previous;
        double next = cut;
        if (!resolved && slack > 0.0) next = m.mean + sqrt(variance) / sqrt(slack);
        if (previous > m.count && next > cut && next < include_next(plan, cut)) {
            /* A few ulps of movement can be harmless when merging thousands
             * of prefix groups. The analytic update selects the same face. */
            cut = next;
            resolved = 1;
        }
        if (previous > m.count && !resolved && next >= cut) {
            /* A shrinking face cannot increase the cut in exact arithmetic.
             * Near a tie, a positive tail may be smaller than an ulp of
             * the cut. Conversely one ulp may re-activate a zero-mass tail. */
            if (slack <= 0.0) {
                cut = include_next(plan, cut);
                m = scan(plan, 0, cut, NULL, 1);
                ++p->passes;
                if (!(m.count > 0.0 && m.count <= size)) return ST_NUMERICS;
                variance = m.m2 / m.count;
                slack = (beta * m.count - (size - m.count)) / size;
            }
            /* Require the relative error in the achieved 1+beta,
             * (variance/v^2-slack)/(1+slack), to be at roundoff. */
            double v = cut - m.mean;
            if (!(v > 0.0)) return ST_NUMERICS;
            double error = (variance / v) / v - slack;
            double limit = 32.0 * DBL_EPSILON * (1.0 + slack);
            if (!(error >= -limit && error <= limit)) return ST_NUMERICS;
            resolved = 1;
        }
        if (resolved) {
            p->mode = ST_INTERIOR;
            p->active = m.count;
            p->height = cut;
            p->mean = m.mean;
            p->variance = variance;
            p->mass = m.count * (cut - m.mean);
            if (variance <= 0.0 || p->mass <= 0.0 || !isfinite(p->mass)) return ST_NUMERICS;
            return ST_OK;
        }

        /* Solve the second moment on the remaining face. Removing negative
         * weights can only decrease that moment after renormalization.
         * The next threshold therefore prunes a subset of the current face. */
        if (slack <= 0.0) return ST_NUMERICS;
        previous = m.count;
        cut = next;
        if (!isfinite(cut) || cut <= 0.0) return ST_NUMERICS;
    }
    return ST_NUMERICS;
}

double st_divergence(const st_plan *plan, const st_policy *p) {
    double a = 1.0 - p->base, size = plan->cardinality;
    if (p->mode == ST_UNIFORM) return 0.0;
    double d = (size - p->active) / p->active;
    if (p->mode == ST_INTERIOR) {
        double v = p->height - p->mean;
        d += (size / p->active) * (p->variance / v) / v;
    }
    return a * a * d;
}

static inline double weight(const st_plan *plan, const st_policy *p, double deficit) {
    if (p->mode == ST_UNIFORM) return 1.0;
    if (deficit >= p->height) return p->base;
    double raw = p->mode == ST_MAXIMA ? 1.0 : p->height - deficit;
    return p->base + (1.0 - p->base) * (raw / p->mass) * plan->cardinality;
}

double st_peak(const st_plan *plan, const st_policy *p) {
    return weight(plan, p, 0.0);
}

double st_ratio(const st_plan *plan, const st_policy *p, int i, int j, int k) {
    int n = plan->n;
    if (i < 0 || j < 0 || k < 0 || i >= n || j >= n || k >= n || i == j || i == k || j == k)
        return 0.0;
    double deficit = gap(plan, 0, i, j, k);
    return weight(plan, p, deficit);
}

static int by_item(st_plan *plan, const st_policy *p, const double *h) {
    /* Finish on row zero to leave the third-slot prefix ready for sampling. */
    for (int r = 2; r >= 0; --r) {
        prefix(plan, (r + 2) % 3, h);
        scan(plan, r, p->height, h, 0);
        double count = 0;
        for (int i = 0; i < plan->n; ++i) count += plan->work[i].count[r];
        if (count != p->active) return ST_NUMERICS;
    }
    return ST_OK;
}

static inline double partial_mass(const st_policy *p, double count, double sum) {
    if (p->mode == ST_MAXIMA) return count;
    double v = count * p->height - sum;
    return v > 0.0 ? v : 0.0;
}

int st_exposure(st_plan *plan, const st_policy *p, double *out) {
    int n = plan->n;
    if (p->mode == ST_UNIFORM) {
        for (int i = 0; i < 3 * n; ++i) out[i] = 1.0 / n;
        return ST_OK;
    }
    int code = by_item(plan, p, NULL);
    if (code != ST_OK) return code;
    for (int r = 0; r < 3; ++r) {
        double check = 0.0;
        for (int i = 0; i < n; ++i) {
            const st_column *c = plan->work + i;
            double v = partial_mass(p, c->count[r], c->deficit[r]);
            double q = p->base / n + (1.0 - p->base) * (v / p->mass);
            check += q;
            out[r * n + i] = q;
        }
        if (!(check >= 1.0 - 1e-9 && check <= 1.0 + 1e-9)) return ST_NUMERICS;
    }
    return ST_OK;
}

int st_pullback(st_plan *plan, const st_policy *p, const double *h, double *out) {
    int n = plan->n;
    for (int i = 0; i < 3 * n; ++i)
        if (!isfinite(h[i])) return ST_NUMBER;
    /* With two positive excess masses their sum and squared norm already
     * fix both values. Avoid amplifying projection roundoff at tiny gaps. */
    if (p->mode != ST_INTERIOR || p->active == 2.0) {
        for (int i = 0; i < 3 * n; ++i) out[i] = 0.0;
        return ST_OK;
    }
    int code = by_item(plan, p, h);
    if (code != ST_OK) return code;

    /* Project the slate cotangent onto the active tangent space by removing
     * its mean and centered-deficit component. Both are sufficient statistics
     * of item totals, so the reverse pass needs no materialized triples. */
    double mean = 0.0, covariance = 0.0;
    for (int r = 0; r < 3; ++r) {
        for (int i = 0; i < n; ++i) {
            const st_column *c = plan->work + i;
            double u = h[r * n + i];
            mean += u * c->count[r];
            covariance += u * (c->deficit[r] - c->count[r] * p->mean);
        }
    }
    mean /= p->active;
    double slope = covariance / (p->active * p->variance);
    for (int r = 0; r < 3; ++r) {
        for (int i = 0; i < n; ++i) {
            const st_column *c = plan->work + i;
            double centered = c->deficit[r] - c->count[r] * p->mean;
            double projected = c->link[r] - mean * c->count[r] - slope * centered;
            double g = ((1.0 - p->base) * (projected / p->mass)) / plan->scale;
            if (!isfinite(g)) return ST_NUMERICS;
            out[r * n + i] = g;
        }
    }
    return ST_OK;
}

/* Walk a positive discrete measure. The last positive entry covers a rounding
 * gap at the upper endpoint, without making zero-mass choices reachable. */
static inline int take(double mass, int item, double *left, int *chosen) {
    if (mass > 0.0) {
        *chosen = item;
        if (*left < mass) return 1;
        *left -= mass;
    }
    return 0;
}

int st_sample(const st_plan *plan, const st_policy *p, const double *marginal,
              const double *u, int *out) {
    for (int i = 0; i < 3; ++i)
        if (!(u[i] >= 0.0 && u[i] < 1.0)) return ST_RANGE;
    int n = plan->n, i = -1, j = -1, k = -1;
    double left = u[0];
    for (int a = 0; a < n; ++a)
        if (take(marginal[a], a, &left, &i)) break;
    if (i < 0) return ST_NUMERICS;

    const st_column *w = plan->work;
    int end = n;
    left = u[1] * marginal[i];
    double joint = 0.0;
    for (int rank = 0; rank < n; ++rank) {
        int b = w[rank].sorted[1];
        if (i == b) continue;
        double prob = (double)(n - 2) / plan->cardinality;
        if (p->mode != ST_UNIFORM) {
            end = shrink(plan, 0, i, b, end, p->height);
            group g = collect(plan, 0, i, b, end, NULL, 0);
            double raw = partial_mass(p, g.count, g.sum);
            prob = p->base * prob + (1.0 - p->base) * (raw / p->mass);
        }
        if (prob > 0) joint = prob;
        if (take(prob, b, &left, &j)) break;
    }
    if (j < 0) return ST_NUMERICS;
    left = u[2] * joint * plan->cardinality;
    for (int c = 0; c < n; ++c)
        if (take(st_ratio(plan, p, i, j, c), c, &left, &k)) break;
    if (k < 0) return ST_NUMERICS;
    out[0] = i;
    out[1] = j;
    out[2] = k;
    return ST_OK;
}

/* Pairwise policy geometry.
 *
 * Fix the first item i. Visit second items j from worst to best under A,
 * activating third items k as their A hinge becomes positive. A segment
 * tree orders the activated k by B's third-slot cost. For each (i,j), the
 * B-active k form a prefix in this order. Querying two disjoint ranges
 * integrates the intersection and A-only region. The reverse sweep supplies
 * B-only. The floor-only remainder requires just its cardinality.
 *
 * On each region the ratio difference is affine in the two costs of k.
 * Store centered moments of that difference relative to a node anchor.
 * Computing the squared contrast directly avoids subtracting nearly equal
 * second moments for policies that almost coincide.
 */
typedef struct {
    const st_plan *a, *b;
    const st_policy *pa, *pb;
    st_node *tree;
} pair_view;

typedef struct {
    double count, sum, residual;
} integral;

static inline double variation(const st_plan *plan, const st_policy *p, int k, int ref) {
    if (p->mode == ST_MAXIMA) return 0.0;
    double d = distance(plan->work, 2, ref, k);
    return (1.0 - p->base) * (d / p->mass) * plan->cardinality;
}

static inline void update_node(st_node *node, int kind, double d) {
    double delta = d - node->mean[kind];
    node->mean[kind] += delta / node->count;
    node->m2[kind] += delta * (d - node->mean[kind]);
}

static void insert(const pair_view *v, int k, int both) {
    int leaf = v->b->n + v->b->work[k].rank[2];
    for (int t = leaf; t; t /= 2) {
        st_node *node = v->tree + t;
        if (!node->count) {
            node->anchor = k;
            node->count = 1;
            node->mean[0] = node->mean[1] = node->m2[0] = node->m2[1] = 0.0;
        } else {
            ++node->count;
            double diff = variation(v->a, v->pa, k, node->anchor);
            update_node(node, 0, diff);
            if (both) {
                diff -= variation(v->b, v->pb, k, node->anchor);
                update_node(node, 1, diff);
            }
        }
    }
}

static inline void integrate_node(const pair_view *v, int i, int j, int kind, int id,
                                  integral *value) {
    const st_node *node = v->tree + id;
    if (!node->count) return;
    double a = st_ratio(v->a, v->pa, i, j, node->anchor);
    double b = kind ? st_ratio(v->b, v->pb, i, j, node->anchor) : v->pb->base;
    double mean = (a - b) + node->mean[kind];
    double x = node->m2[kind] + node->count * mean * mean;
    double term = x - value->residual;
    double next = value->sum + term;
    value->residual = (next - value->sum) - term;
    value->sum = next;
    value->count += node->count;
}

static void interval(const pair_view *v, int i, int j, int kind, int left, int right,
                     integral *value) {
    int n = v->a->n;
    for (left += n, right += n; left < right; left /= 2, right /= 2) {
        if (left & 1) integrate_node(v, i, j, kind, left++, value);
        if (right & 1) integrate_node(v, i, j, kind, --right, value);
    }
}

static void exclude_second(const pair_view *v, int i, int j, int kind, int lo, int hi,
                           integral *value) {
    int skip = v->b->work[j].rank[2];
    if (lo <= skip && skip < hi) {
        interval(v, i, j, kind, lo, skip, value);
        interval(v, i, j, kind, skip + 1, hi, value);
    } else {
        interval(v, i, j, kind, lo, hi, value);
    }
}

static void sweep(const pair_view *v, int both, integral *value) {
    int n = v->a->n;
    const st_column *a = v->a->work, *b = v->b->work;
    for (int i = 0; i < n; ++i) {
        if (a[i].cost[0] - v->a->minimum > v->pa->height + 8.0 * DBL_EPSILON) continue;
        for (int t = 1; t < 2 * n; ++t) v->tree[t].count = 0;
        int end = 0;
        for (int r = n - 1; r >= 0; --r) {
            int j = a[r].sorted[1];
            if (j == i) continue;
            while (end < n) {
                int k = a[end].sorted[2];
                if (gap(v->a, 0, i, j, k) >= v->pa->height) break;
                if (k != i) insert(v, k, both);
                ++end;
            }
            if (!end) continue;
            int lo = 0, hi = n;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (gap(v->b, 0, i, j, b[mid].sorted[2]) < v->pb->height)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            if (both) exclude_second(v, i, j, 1, 0, lo, value);
            exclude_second(v, i, j, 0, lo, n, value);
        }
    }
}

int st_dist2(const st_plan *a, const st_policy *pa, const st_plan *b, const st_policy *pb,
             st_node *tree, double *out) {
    if (a->n != b->n) return ST_SHAPE;
    if (pa->mode == ST_UNIFORM || pb->mode == ST_UNIFORM) {
        *out = st_divergence(a, pa) + st_divergence(b, pb);
        return ST_OK;
    }
    pair_view ab = {a, b, pa, pb, tree}, ba = {b, a, pb, pa, tree};
    integral total = {0};
    sweep(&ab, 1, &total);
    sweep(&ba, 0, &total);
    double rest = a->cardinality - total.count;
    double gap_base = pa->base - pb->base;
    *out = (total.sum + gap_base * gap_base * rest) / a->cardinality;
    if (rest < 0.0 || !isfinite(*out) || *out < 0.0) return ST_NUMERICS;
    return ST_OK;
}
