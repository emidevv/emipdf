// SPDX-License-Identifier: AGPL-3.0-or-later
#include "paint.h"
#include "coverage.h"
#include <stdio.h>
#include <string.h>

static unsigned step(void)
{
    static unsigned state = 173;
    state = state * 1664525u + 1013904223u;
    return state;
}

int main(void)
{
    // One solver partitions by edge meetings and global integer cuts.
    // The painter integrates half-planes and only splits at local meetings.
    enum { W = CELL_SIDE, H = W * 3 };
    Byte pixels[W * H * 3];
    Frame im = {.w = W, .h = H, .data = pixels};
    Builder b = {0};
    for (int trial = 0; trial < 4000; ++trial) {
        int n = 3 + (int)(step() % (CELL_EDGES - 2)), top = trial % (H - W);
        Point p[CELL_EDGES];
        double area[W][W];
        b.n = 0;
        for (int i = 0; i < n; ++i) {
            double x = (step() % (W * 128)) / 128., y = top + (step() % (W * 128)) / 128.;
            if (trial % 11 == 0) y = top + i * .015625;
            if (trial % 17 == 0 && i) x = p[i - 1].x;
            p[i] = (Point){x, y};
            if (!vertex(&b, i ? LINE : MOVE, x, y)) return 1;
        }
        if (!cell_coverage(p, n, false, 0, top, area)) return 2;
        Draw d = {.kind = FILL, .path = view_path(&b), .ink = {.alpha = 1}};
        Placed op = {&d, IDENTITY, IDENTITY, {0, 0, W, H}};
        if (!paint(NULL, &im, &op, 1, true)) return 3;
        for (int i = 0; i < H; ++i)
            for (int j = 0; j < W; ++j) {
                int k = i - top;
                int expect = (unsigned)k >= W ? 255 : channel(1 - area[k][j]);
                int actual = pixels[(i * W + j) * 3];
                if (abs(actual - expect) > 1) {
                    fprintf(stderr, "trial %d at %d,%d got %d expected %d\n", trial, j, i, actual, expect);
                    return 4;
                }
            }
    }
    clear_path(&b);
    puts("4000 integrated contour comparisons passed");
    return mem_used() != 0;
}
