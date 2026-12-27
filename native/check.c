/* SPDX-License-Identifier: MIT
 * Small C-only interface and workspace audit for sanitizer builds.
 * The independent optimization and differentiation oracles live in tests/.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "slatetide.h"

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "Check failed at line %d: %s\n", __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static uint32_t state = 42;

static double uniform(void) {
    state = state * 1664525u + 1013904223u;
    return state * 0x1p-32;
}

static void exercise(int n, int mode) {
    size_t k = (size_t)n;
    st_column *left = malloc(k * sizeof(*left));
    st_column *right = malloc(k * sizeof(*right));
    st_node *tree = malloc(2 * k * sizeof(*tree));
    double *x = malloc(3 * k * sizeof(*x));
    double *h = malloc(3 * k * sizeof(*h));
    double *grad = malloc(3 * k * sizeof(*grad));
    double *m = malloc(3 * k * sizeof(*m));
    double *direct = malloc(3 * k * sizeof(*direct));
    CHECK(left && right && tree && x && h && grad && m && direct);
    for (int i = 0; i < 3 * n; ++i) {
        h[i] = uniform();
        double u = uniform();
        switch (mode) {
            case 0: x[i] = 1.0; break;
            case 1: x[i] = i % n == 0 ? 1.0 : floor(u * 4.0) * 0.125; break;
            case 2: x[i] = i % n < 2 ? 2.0 + 1e-13 * u : u; break;
            default: x[i] = u; break;
        }
    }
    st_plan a, b;
    st_policy p, q;
    CHECK(st_prepare(&a, n, x, left) == ST_OK);
    CHECK(st_prepare(&b, n, h, right) == ST_OK);
    CHECK(st_solve(&a, -1.0, 0.0, &p) == ST_RANGE);
    CHECK(st_solve(&a, 3.0, 1.1, &p) == ST_RANGE);
    const double budgets[] = {0, 0.25, 1.0, 3.0, 31.0, 1e9};
    for (size_t r = 0; r < sizeof(budgets) / sizeof(*budgets); ++r) {
        double bound = budgets[r];
        double base = r % 2 ? 0.0 : 0.1;
        CHECK(st_solve(&a, bound, base, &p) == ST_OK);
        CHECK(st_solve(&b, 0.5 * bound, 0.025, &q) == ST_OK);
        CHECK(st_exposure(&a, &p, m) == ST_OK);
        CHECK(st_pullback(&a, &p, h, grad) == ST_OK);
        CHECK(st_ratio(&a, &p, -1, 2, 0) == 0.0);
        CHECK(st_ratio(&a, &p, 0, 0, 1) == 0.0);
        CHECK(st_ratio(&a, &p, 0, 1, n) == 0.0);

        double mass = 0.0, divergence = 0.0, dist = 0.0;
        for (int t = 0; t < 3 * n; ++t) direct[t] = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                for (int z = 0; z < n; ++z) {
                    if (z == i || z == j) continue;
                    double w = st_ratio(&a, &p, i, j, z);
                    double delta = w - st_ratio(&b, &q, i, j, z);
                    CHECK(w >= base && w <= st_peak(&a, &p) + 1e-10);
                    double prob = w / a.cardinality;
                    direct[i] += prob;
                    direct[j + n] += prob;
                    direct[z + 2 * n] += prob;
                    mass += prob;
                    divergence += (w - 1.0) * (w - 1.0) / a.cardinality;
                    dist += delta * delta / a.cardinality;
                }
            }
        }
        CHECK(fabs(mass - 1.0) < 1e-10);
        CHECK(divergence <= bound + 1e-9);
        CHECK(fabs(divergence - st_divergence(&a, &p)) < 1e-10 * (1.0 + divergence));
        for (int i = 0; i < 3 * n; ++i) {
            CHECK(fabs(m[i] - direct[i]) < 1e-11);
            CHECK(isfinite(grad[i]));
        }
        double d;
        CHECK(st_dist2(&a, &p, &b, &q, tree, &d) == ST_OK);
        CHECK(fabs(d - dist) < 1e-10 * (1.0 + dist));
        CHECK(st_dist2(&b, &q, &a, &p, tree, &d) == ST_OK);
        CHECK(fabs(d - dist) < 1e-10 * (1.0 + dist));

        /* Reuse the exposure after pullback and two tree sweeps. */
        for (int t = 0; t < 40; ++t) {
            int action[3];
            double u[3];
            for (int j = 0; j < 3; ++j) {
                u[j] = t < 8 ? ((t & (1 << j)) ? 0.0 : nextafter(1.0, 0.0)) : uniform();
            }
            CHECK(st_sample(&a, &p, m, u, action) == ST_OK);
            CHECK(st_ratio(&a, &p, action[0], action[1], action[2]) > 0.0);
            u[t % 3] = 1.0;
            CHECK(st_sample(&a, &p, m, u, action) == ST_RANGE);
        }
    }
    free(direct);
    free(m);
    free(grad);
    free(h);
    free(x);
    free(tree);
    free(right);
    free(left);
}

int main(void) {
    for (int n = 3; n <= 32; ++n)
        for (int mode = 0; mode < 4; ++mode)
            exercise(n, mode);
    puts("720 policy pairs passed");
    return 0;
}
