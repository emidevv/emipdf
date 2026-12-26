// SPDX-License-Identifier: AGPL-3.0-or-later
//
// The area that random outlines leave of each pixel, against thin slices.
// Half of the points lie on a grid, so that sides meet, overlap and cross in
// one point, and level sides lie within rows. Some of these are not quite level:
// rounding moved their ends by a few units in the last place.
#include "gradient.h"
#include "shade.h"
#include <stdio.h>
#include <string.h>

typedef struct {
    double x, y, slope, end;
    short id, sign;
    int at;
} Side;
typedef struct {
    Box box;
    int x0, y0, x1, y1;
    int outlines, n;
    bool even[128];
    Buffer sides, level;
} Region;
typedef struct {
    Side *live, *row;
    double *delta;
    float *cover;
    int *link, *group;
    int n, next, level, y;
} Sweep;
bool region_outline(Region *r, Path path, Matrix m, bool even);
bool region_close(Region *r, const Frame *im);
void region_drop(Region *r);
bool sweep_begin(const Region *r, Sweep *w, int y);
bool sweep_row(const Region *r, Sweep *w, int y);
void sweep_drop(Sweep *w);

enum { SIZE = 24, SLICES = 512, MOST = 512 };
static unsigned state = 1;
static unsigned step(void)
{
    state = state * 1664525u + 1013904223u;
    return state >> 8;
}
static double coordinate(int grid)
{
    double v = step() % ((SIZE + 8) * 4096) / 4096. - 4;
    return grid ? floor(v * grid) / grid : v;
}

typedef struct {
    double x;
    int id, sign;
} Hit;
static int by_x(const void *p, const void *q)
{
    const Hit *a = p, *b = q;
    return (a->x > b->x) - (a->x < b->x);
}

// One row, from the sides themselves.
static void slices(const Side *s, int n, const bool *even, int outlines, int y, double *cover)
{
    for (int i = 0; i < SIZE; ++i) cover[i] = 0;
    for (int k = 0; k < SLICES; ++k) {
        double h = y + (k + .5) / SLICES;
        Hit hit[MOST];
        int hits = 0, wind[8] = {0};
        for (int i = 0; i < n; ++i)
            if (s[i].y <= h && h < s[i].end)
                hit[hits++] = (Hit){s[i].x + (h - s[i].y) * s[i].slope, s[i].id, s[i].sign};
        qsort(hit, (size_t)hits, sizeof *hit, by_x);
        for (int i = 0; i + 1 < hits; ++i) {
            wind[hit[i].id] += hit[i].sign;
            int inside = 0;
            for (int j = 0; j < outlines; ++j) inside += even[j] ? wind[j] & 1 : wind[j] != 0;
            if (inside < outlines) continue;
            double a = fmax(0, hit[i].x), b = fmin(SIZE, hit[i + 1].x);
            for (int x = (int)a; x < SIZE && x < b; ++x) cover[x] += fmax(0, fmin(b, x + 1) - fmax(a, x)) / SLICES;
        }
    }
}

int main(int argc, char **argv)
{
    int trials = argc > 1 ? atoi(argv[1]) : 1000, wrong = 0;
    double worst = 0;
    for (int trial = 0; trial < trials; ++trial) {
        state = (unsigned)trial * 7919u + 1;
        static const int grids[] = {0, 0, 1, 2, 4, 0, 8, 64};
        int grid = grids[step() % 8], outlines = 1 + (int)(step() % 3), shapes = 1 + (int)(step() % 6);
        double noise = trial % 3 ? 0 : pow(2, -52 + (int)(step() % 12));
        Region r = {.box = {0, 0, SIZE, SIZE}};
        Builder b = {0};
        bool ok = true;
        for (int k = 0; k < outlines; ++k) {
            b.n = 0;
            for (int j = 0; j < shapes; ++j) {
                int points = 3 + (int)(step() % 6);
                double y = 0;
                for (int i = 0; ok && i < points; ++i) {
                    double x = coordinate(grid);
                    if (!i || step() % 4) y = coordinate(grid);
                    ok = vertex(&b, i ? LINE : MOVE, x, y + noise * (step() % 7));
                }
            }
            // The sides that slices() takes are those of the region before it is closed.
            ok = ok && region_outline(&r, view_path(&b), IDENTITY, step() % 2);
        }
        int n = (int)(r.sides.len / sizeof(Side));
        Side *s = mem_new((size_t)n + 1, sizeof *s);
        if (!ok || !s || n > MOST) return 2;
        if (n) memcpy(s, r.sides.data, (size_t)n * sizeof *s);
        if (!region_close(&r, &(Frame){.w = SIZE, .h = SIZE})) return 3;
        Sweep w = {0};
        double off = 0;
        for (int y = r.y0; y < r.y1; ++y) {
            double cover[SIZE];
            if (!((y - r.y0) % 8 || sweep_begin(&r, &w, y)) || !sweep_row(&r, &w, y)) return 4;
            slices(s, n, r.even, r.outlines, y, cover);
            for (int x = r.x0; x < r.x1; ++x) off = fmax(off, fabs(w.cover[x - r.x0] - cover[x]));
        }
        worst = fmax(worst, off);
        if (off > .01) {
            if (++wrong <= 10)
                printf("trial %d: off by %.3f, grid %d, %d outlines, %d sides\n", trial, off, grid, outlines, n);
        }
        sweep_drop(&w);
        region_drop(&r);
        mem_free(s);
        clear_path(&b);
    }
    printf("%d of %d regions are wrong, worst difference %.4f\n", wrong, trials, worst);
    return wrong != 0 || mem_used() != 0;
}
