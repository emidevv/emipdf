// SPDX-License-Identifier: AGPL-3.0-or-later
#include "micro.h"
#include "coverage.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x)                                                             \
    do {                                                                     \
        if (!(x)) {                                                          \
            fprintf(stderr, "trial %d failed at %d: %s\n", i, __LINE__, #x); \
            return 1;                                                        \
        }                                                                    \
    } while (0)

static double unit(void) { return .8 * (rand() / (RAND_MAX + 1.) - .5); }

int main(void)
{
    double worst = 0;
    for (int i = 0; i < 5000; ++i) {
        Arena arena = {0};
        Micro g = {0};
        Point v[12];
        int n = 3 + rand() % 10;
        double x = unit(), y = unit();
        Builder b = {0};
        for (int j = 0; j < n; ++j) {
            double u = unit(), t = unit();
            CHECK(vertex(&b, j ? LINE : MOVE, u, t));
            v[j] = (Point){1 + u - x, 1 + t - y};
        }
        double a[CELL_SIDE][CELL_SIDE];
        CHECK(cell_coverage(v, n, false, 0, 0, a));
        CHECK(micro_prepare(&g, &arena, view_path(&b), IDENTITY));
        double errors[] = {micro_corner(&g, x, y) - a[0][0], micro_cut(&g, 0, x) - a[0][0] - a[1][0],
                           micro_cut(&g, 1, y) - a[0][0] - a[0][1], g.area - a[0][0] - a[1][0] - a[0][1] - a[1][1]};
        for (int j = 0; j < 4; ++j) worst = fmax(worst, fabs(errors[j]));
        CHECK(worst < 1e-10);
        clear_path(&b);
        reset(&arena);
        CHECK(!mem_used());
    }
    printf("5000 micro-contours including crossings, max error %.3g\n", worst);
    return 0;
}
