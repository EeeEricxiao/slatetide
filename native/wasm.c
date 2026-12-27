/* SPDX-License-Identifier: MIT
 * Small, allocation-free browser bridge. Each Wasm instance owns two plans.
 * All slots and item indices are zero-based, buffers use slot-major order.
 */
#include "slatetide.h"

#define EXPORT(name) __attribute__((export_name(name)))
#define CAPACITY 1024

typedef struct {
    st_column work[CAPACITY];
    st_plan plan;
    st_policy policy;
    double score[3 * CAPACITY];
    double probability[3 * CAPACITY];
    double stats[8];
    int valid;
} bank;

static bank slots[2];
static st_node tree[2 * CAPACITY];
static double adjoint[3 * CAPACITY];
static double cotangent[3 * CAPACITY];

static int valid_id(int id) {
    return id == 0 || id == 1;
}

EXPORT("capacity")
int capacity(void) { return CAPACITY; }

EXPORT("input")
double *input(int id) { return valid_id(id) ? slots[id].score : NULL; }

EXPORT("marginals")
double *marginals(int id) { return valid_id(id) ? slots[id].probability : NULL; }

EXPORT("report")
double *report(int id) { return valid_id(id) ? slots[id].stats : NULL; }

EXPORT("cotangent")
double *cotangent_pointer(void) { return cotangent; }

EXPORT("gradient")
double *gradient_pointer(void) { return adjoint; }

EXPORT("solve")
int solve_policy(int id, int n, double budget, double base) {
    if (!valid_id(id)) return ST_SHAPE;
    bank *b = slots + id;
    b->valid = 0;
    if (n < 3 || n > CAPACITY) return ST_SHAPE;
    int code = st_prepare(&b->plan, n, b->score, b->work);
    if (code != ST_OK) return code;
    code = st_solve(&b->plan, budget, base, &b->policy);
    if (code != ST_OK) return code;
    code = st_exposure(&b->plan, &b->policy, b->probability);
    if (code != ST_OK) return code;
    b->stats[0] = b->policy.mode;
    b->stats[1] = b->policy.passes;
    b->stats[2] = b->policy.active;
    b->stats[3] = st_divergence(&b->plan, &b->policy);
    b->stats[4] = st_peak(&b->plan, &b->policy);
    b->stats[5] = b->plan.cardinality;
    b->stats[6] = 0.0;
    for (int k = 0; k < 3 * n; ++k) b->stats[6] += b->probability[k] * b->score[k];
    b->valid = 1;
    return ST_OK;
}

EXPORT("ratio")
double ratio(int id, int i, int j, int k) {
    if (!valid_id(id) || !slots[id].valid) return -1.0;
    const bank *b = slots + id;
    return st_ratio(&b->plan, &b->policy, i, j, k);
}

EXPORT("draw")
int draw(int id, double a, double b, double c) {
    if (!valid_id(id) || !slots[id].valid) return -1;
    const bank *s = slots + id;
    double u[3] = {a, b, c};
    int action[3];
    if (st_sample(&s->plan, &s->policy, s->probability, u, action) != ST_OK) return -1;
    return action[0] | (action[1] << 10) | (action[2] << 20);
}

EXPORT("dist2")
double squared_distance(void) {
    bank *a = slots, *b = slots + 1;
    if (!a->valid || !b->valid) return -1.0;
    double d;
    int code = st_dist2(&a->plan, &a->policy, &b->plan, &b->policy, tree, &d);
    return code == ST_OK ? d : -1.0;
}

EXPORT("pullback")
int pullback(int id) {
    if (!valid_id(id) || !slots[id].valid) return ST_SHAPE;
    bank *s = slots + id;
    return st_pullback(&s->plan, &s->policy, cotangent, adjoint);
}
