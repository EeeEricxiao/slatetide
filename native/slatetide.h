/* SPDX-License-Identifier: MIT
 * Three-slot optimization under a Pearson chi-square budget.
 *
 * Buffers use contiguous slot-major order, offsets j*n+i. Supply n work
 * columns per plan. The plan borrows that storage until the last query.
 * Independent plans are reentrant. Queries on the same plan are serialized
 * because exposure and pullback reuse its prefix-sum scratch space.
 */
#ifndef SLATETIDE_H
#define SLATETIDE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ST_MAX_ITEMS 32768

enum st_status {
    ST_OK = 0,
    ST_SHAPE,
    ST_NUMBER,
    ST_RANGE,
    ST_NUMERICS
};

enum st_mode {
    ST_UNIFORM = 0,
    ST_INTERIOR = 1,
    ST_MAXIMA = 2
};

typedef struct {
    double cost[3], residual[3];
    int sorted[3], rank[3];
    double first[3], second[3], test;
    double count[3], deficit[3], link[3];
} st_column;

typedef struct {
    int n;
    double cardinality, scale, minimum, correction;
    st_column *work;
} st_plan;

typedef struct {
    enum st_mode mode;
    int passes;
    double base, radius, active, height, mass, mean, variance;
} st_policy;

/* Input scores are finite. Each slot range must fit in a double. */
int st_prepare(st_plan *plan, int n, const double *score, st_column *work);

/* base in [0,1] reserves base/M per slate. radius is chi-square, not its root. */
int st_solve(st_plan *plan, double radius, double base, st_policy *policy);

/* Write 3*n marginals or the product of their Jacobian transpose and cotangent.
 * All buffers must be disjoint. */
int st_exposure(st_plan *plan, const st_policy *policy, double *out);
int st_pullback(st_plan *plan, const st_policy *policy, const double *cotangent, double *out);

/* Density relative to uniform over distinct triples. Returns zero for
 * repeated or out-of-range indices. */
double st_ratio(const st_plan *plan, const st_policy *policy, int i, int j, int k);

/* Inverse CDF using the first row of st_exposure and three independent
 * uniforms in [0,1). Slot 1 visits descending scores, tie-broken by item
 * index. Slots 0 and 2 visit item-index order. Writes distinct indices. */
int st_sample(const st_plan *plan, const st_policy *policy, const double *exposure,
              const double *uniforms, int *out);

/* Scratch for pairwise integration. Allocate 2*n nodes for two plans of the
 * same shape. The result is E_uniform[(ratio_a - ratio_b)^2]. */
typedef struct {
    int anchor, count;
    double mean[2], m2[2];
} st_node;

int st_dist2(const st_plan *a, const st_policy *pa, const st_plan *b, const st_policy *pb,
             st_node *tree, double *out);

double st_peak(const st_plan *plan, const st_policy *policy);
double st_divergence(const st_plan *plan, const st_policy *policy);
const char *st_error(int code);

#ifdef __cplusplus
}
#endif
#endif
