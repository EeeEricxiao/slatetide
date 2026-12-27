/* SPDX-License-Identifier: MIT */
#include <stdio.h>
#include <stdlib.h>
#include "slatetide.h"

static void check(int code) {
    if (code != ST_OK) {
        fprintf(stderr, "%s\n", st_error(code));
        exit(EXIT_FAILURE);
    }
}

int main(void) {
    enum { N = 6 };
    const double score[3 * N] = {
        84, 75, 71, 62, 53, 45,
        68, 48, 87, 60, 79, 61,
        67, 80, 51, 74, 63, 89
    };
    const double u[3] = {0.18, 0.28, 0.93};
    st_plan plan;
    st_policy p;
    st_column work[N];
    double m[3 * N];
    int selected[3];

    check(st_prepare(&plan, N, score, work));
    check(st_solve(&plan, 3.0, 0.05, &p));
    check(st_exposure(&plan, &p, m));
    check(st_sample(&plan, &p, m, u, selected));
    double ratio = st_ratio(&plan, &p, selected[0], selected[1], selected[2]);
    printf("Slate [%d, %d, %d], joint probability %.8f\n", selected[0],
           selected[1], selected[2], ratio / plan.cardinality);
    for (int j = 0; j < 3; ++j)
        printf("Slot %d: %.8f\n", j, m[j * N + selected[j]]);
    printf("Joint chi-square %.6f, peak %.6f\n",
           st_divergence(&plan, &p), st_peak(&plan, &p));
    return 0;
}
