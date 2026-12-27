/* SPDX-License-Identifier: MIT
 * Reproducible, single-threaded C benchmark on synthetic bounded utilities.
 * "dense" is an independent, array-compacting reference for these inputs.
 * No allocation, random score generation, output or validation is timed.
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif
#include "slatetide.h"

enum { FULL, ADJOINT, DRAW, DISTANCE, DENSE, TASKS };
static const char *const names[TASKS] = {"policy", "pullback", "draw", "distance", "dense"};
static const double floor_mass = 0.05;
static volatile double sink;

static void require(int ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "Benchmark failed: %s\n", why);
        exit(EXIT_FAILURE);
    }
}

static void success(int rc) {
    require(rc == ST_OK, st_error(rc));
}

static double now(void) {
#ifdef _WIN32
    LARGE_INTEGER t = {0}, hz = {0};
    require(QueryPerformanceFrequency(&hz) && QueryPerformanceCounter(&t), "timer");
    return (double)t.QuadPart / (double)hz.QuadPart;
#else
    struct timespec t;
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "timer");
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
#endif
}

typedef struct {
    int n;
    double budget;
    double *scores, *test, *m, *tmp, *values;
    st_column *columns;
    st_plan plan[2];
    st_policy p[2];
    st_node *nodes;
    uint32_t state;
} bench;

static double uniform(bench *b) {
    b->state = 1664525u * b->state + 1013904223u;
    return b->state * 0x1p-32;
}

/* Specialize the reference to bounded, nonconstant test inputs and interior
 * solutions. Reuse its input allocation to compact the surviving scores in
 * each pass. At convergence visit all triples again to accumulate marginals.
 * The reference can fail on ill-scaled or tied inputs. Do not use it to
 * replace the general solver. */
static void dense(bench *b) {
    int n = b->n;
    double *v = b->values, *s = b->scores, *out = b->tmp;
    double a = 1.0 - floor_mass;
    size_t m = 0;
    double sum = 0.0, sq = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            double pair = s[i] + s[n + j];
            for (int k = 0; k < n; ++k) {
                if (k == i || k == j) continue;
                double x = pair + s[2 * n + k];
                v[m++] = x;
                sum += x;
                sq += x * x;
            }
        }
    }
    double total = (double)m, beta = b->budget / (a * a);
    double cut, mass;
    for (;;) {
        double count = (double)m, mean = sum / count;
        double slack = (beta * count - (total - count)) / total;
        double variance = sq / count - mean * mean;
        require(variance > 0.0 && slack > 0.0, "non-interior reference");
        cut = mean - sqrt(variance / slack);
        mass = sum - cut * count;
        size_t live = 0;
        sum = sq = 0.0;
        for (size_t r = 0; r < m; ++r) {
            double x = v[r];
            if (x <= cut) continue;
            v[live++] = x;
            sum += x;
            sq += x * x;
        }
        if (live == m) break;
        require(live > 0, "empty reference");
        m = live;
    }
    for (int t = 0; t < 3 * n; ++t) out[t] = floor_mass / n;
    double coefficient = a / mass;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            double pair = s[i] + s[n + j];
            double shared = 0.0;
            for (int k = 0; k < n; ++k) {
                if (k == i || k == j) continue;
                double x = pair + s[2 * n + k] - cut;
                if (x > 0.0) {
                    double q = x * coefficient;
                    shared += q;
                    out[2 * n + k] += q;
                }
            }
            out[i] += shared;
            out[n + j] += shared;
        }
    }
}

static double invoke(bench *b, int task) {
    st_plan *z = b->plan;
    st_policy *p = b->p;
    switch (task) {
        case FULL:
            success(st_prepare(z, b->n, b->scores, b->columns));
            success(st_solve(z, b->budget, floor_mass, p));
            success(st_exposure(z, p, b->m));
            return b->m[0];
        case ADJOINT:
            success(st_pullback(z, p, b->test, b->tmp));
            return b->tmp[0];
        case DRAW: {
            double u[3];
            for (int i = 0; i < 3; ++i) u[i] = uniform(b);
            int sample[3];
            success(st_sample(z, p, b->m, u, sample));
            return sample[0] + sample[1] + sample[2];
        }
        case DISTANCE: {
            double d;
            success(st_dist2(z, p, z + 1, p + 1, b->nodes, &d));
            return d;
        }
        default:
            dense(b);
            return b->tmp[0];
    }
}

/* Adapt the call count to the timer. Each reported row comes from one
 * independent matrix, not the fastest measurement among many matrices. */
static void measure(bench *b, int task, int trial, double error) {
    size_t calls = 1;
    double elapsed;
    for (;;) {
        double sum = 0.0;
        double start = now();
        for (size_t j = 0; j < calls; ++j) sum += invoke(b, task);
        elapsed = now() - start;
        sink += sum;
        if (elapsed >= 0.012) break;
        calls *= elapsed < 0.0001 ? 32u : (size_t)(0.014 / elapsed) + 1u;
    }
    size_t work = (size_t)b->n * sizeof(st_column);
    if (task == DISTANCE) work = 2 * work + 2 * (size_t)b->n * sizeof(st_node);
    if (task == DENSE) work = (size_t)b->plan[0].cardinality * sizeof(double);
    printf("%d,%.2f,%d,%s,%.0f,%.0f,%d,%zu,%zu,%.9g,%.6g\n",
           b->n, b->budget, trial, names[task], b->plan[0].cardinality, b->p[0].active,
           b->p[0].passes, work, calls, elapsed * 1e6 / (double)calls, error);
    fflush(stdout);
}

static void run(int n, double budget, int repeats, int timing) {
    bench b = {0};
    b.n = n;
    b.budget = budget;
    size_t k = (size_t)n;
    b.columns = malloc(2 * k * sizeof(st_column));
    b.nodes = malloc(2 * k * sizeof(st_node));
    b.scores = malloc(12 * k * sizeof(double));
    int reference = n <= 256;
    if (reference) b.values = malloc(k * (k - 1) * (k - 2) * sizeof(double));
    require(b.columns && b.nodes && b.scores && (!reference || b.values), "allocation");
    b.test = b.scores + 3 * n;
    b.m = b.test + 3 * n;
    b.tmp = b.m + 3 * n;
    for (int trial = 0; trial < repeats; ++trial) {
        b.state = 173u + 65537u * (uint32_t)n + 104729u * (uint32_t)trial;
        for (int i = 0; i < 6 * n; ++i) b.scores[i] = 2.0 * uniform(&b) - 1.0;
        success(st_prepare(b.plan + 1, n, b.test, b.columns + n));
        success(st_solve(b.plan + 1, budget, floor_mass, b.p + 1));
        invoke(&b, FULL);
        double err = 0.0;
        if (reference) {
            dense(&b);
            for (int i = 0; i < 3 * n; ++i) {
                double gap = fabs(b.m[i] - b.tmp[i]);
                require(gap < 1e-9, "dense marginal mismatch");
                if (gap > err) err = gap;
            }
        }
        require(fabs(st_divergence(b.plan, b.p) - budget) < 1e-9, "budget");
        for (int i = 0; i < 3; ++i) {
            double sum = 0.0;
            for (int j = 0; j < n; ++j) sum += b.m[i * n + j];
            require(fabs(sum - 1.0) < 1e-9, "slot normalization");
        }
        double d = invoke(&b, DISTANCE);
        require(d > 0 && d <= 4.0 * budget + 1e-9, "contrast");
        invoke(&b, ADJOINT);
        invoke(&b, DRAW);
        if (!timing) continue;
        int count = reference ? TASKS : TASKS - 1;
        for (int j = 0; j < count; ++j) {
            int task = (trial + j) % count;
            measure(&b, task, trial, err);
        }
    }
    free(b.columns);
    free(b.nodes);
    free(b.scores);
    free(b.values);
}

int main(int argc, char **argv) {
    const int sizes[] = {16, 32, 64, 80, 128, 256, 512, 1024, 2048};
    int check = argc == 2 && !strcmp(argv[1], "--check");
    require(check || argc == 1, "use bench [--check]");
    if (!check) puts("items,budget,trial,task,slates,active,passes,workspace,calls,us,cell_error");
    for (size_t t = 0; t < sizeof(sizes) / sizeof(sizes[0]); ++t) {
        int n = sizes[t];
        if (check && n > 256) break;
        run(n, 3.0, check ? 2 : 9, !check);
        if (n == 80 || n == 256) {
            run(n, 0.25, check ? 1 : 9, !check);
            run(n, 31.0, check ? 1 : 9, !check);
        }
    }
    if (check) puts("Dense reference and plan checks passed");
    return 0;
}
