// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"
#include <string.h>

// Resolve an ordered stack of opaque parallel rectangles into disjoint
// intervals. On rejection the frame is untouched and paint can scan paths.
bool rect_stack(Pool *pool, Frame *im, const Placed *ops, int count, bool clear, const Byte *initial);

// A row or column of premultiplied samples shared by parallel rectangles.
// Adjacent layers can have different opacities and arbitrary endpoint order.
typedef struct {
    double r, g, b, coverage;
} RectSample;
typedef struct {
    double lo, hi;
    const Ink *ink;
} RectRange;
bool rect_profile(RectSample *line, int offset, int end, const RectRange *ranges, int count);
// Marks that lie on each other hide each other exactly. But one that is painted again at its place
// makes the pixels darker that it covers in part, like any mark that is painted twice.
// Such ranges end a pass over the line. Note where each pass ends, and return how many there are, or 0.
// The sides of the ranges are whole if they lie between pixels.
int rect_passes(const RectRange *ranges, int count, bool whole, int *ends);
// What of the pixels at a side of the ranges they cover, and how much of these is open to them.
typedef struct {
    double covered, open;
} RectSide;
// The samples of several passes: first of the pixels between the sides, then of those at each side.
bool rect_overlay(RectSample *lines, int offset, int end, const RectRange *ranges, const int *ends, int passes,
                  const RectSide side[2], double lo, double hi);

// A geometrical chord bound for the fill scan converter only.
bool flatten_fill(Builder *out, Path path, Matrix m, double tolerance);
// The same for a window: a curve beside it is only as high as it has to be.
bool flatten_seen(Builder *out, Path path, Matrix m, double tolerance, Box seen);
void rect_resolve(List *l, Box viewport);

// ---- Counting on scan lines ----
// A comb of lines runs through a row of pixels, or a part of it. Each line has
// FINE cells in every pixel. An edge leaves its winding in the cells where it
// meets the lines, so that the sum of all cells before one is the winding
// there. One column of cells is one vector: an edge finds its cells side by
// side, and the sums on all lines take a single step from cell to cell.
enum { FINE = 32, TEETH = 16 };
typedef uint16_t Lines __attribute__((vector_size(2 * TEETH)));
typedef int32_t Broad __attribute__((vector_size(2 * TEETH)));  // a half of the lines
typedef struct {
    Lines *cells;           // one pixel more than the row has
    Broad (*wide)[2];        // as many of these, or NULL, see comb_empty()
    Lines shift;            // of the places on each line, in 1/256 cell
    double top, step, inv;  // line i is at top+(i+.5)*step
    double left, right;     // in cells; what lies beyond is met there
    int low, high;          // first and last column met
} Comb;

// Part i of n, a power of two, of a row. The places are shifted by a different
// part of a cell on each line, on neighbours by very different ones.
static inline void comb_set(Comb *c, double top, double height, int i, int n)
{
    c->step = height / (n * TEETH);
    c->inv = 1 / c->step;
    c->top = top + i * TEETH * c->step;
    for (int j = 0; j < TEETH; ++j) {
        int turned = 0;
        for (int bit = 1; bit < n * TEETH; bit *= 2) turned = turned * 2 + (((i * TEETH + j) & bit) != 0);
        c->shift[j] = (uint16_t)((2 * turned + 1) * 128 / (n * TEETH));
    }
}

// An edge from the height lo, where it is at x, to the height hi.
static inline void comb_edge(Comb *c, double x, double slope, double lo, double hi, int winding)
{
    const Lines line = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const double step = c->step, top = c->top;
    int a = lo <= top ? 0 : (int)ceil((lo - top) * c->inv - .5);
    int b = hi >= top + TEETH * step ? TEETH : (int)ceil((hi - top) * c->inv - .5);
    if (a >= b) return;
    double dx = slope * step, first = x + (top + (a + .5) * step - lo) * slope, last = first + (b - 1 - a) * dx;
    double least = first < last ? first : last, most = first < last ? last : first;
    if (most <= c->left) {
        first = least = most = c->left;
        dx = 0;
    }
    if (least >= c->right) {
        first = least = most = c->right;
        dx = 0;
    }
    if (fabs(dx) < 15 && least >= c->left && most <= c->right) {
        int at = (int)(first * 256), d = (int)(dx * 256), end = at + (b - 1 - a) * d;
        int from = (at < end ? at : end) >> 8, n = (((at < end ? end : at) + 255) >> 8) - from;
        Lines cell = (line * (uint16_t)d + (uint16_t)(at - from * 256 - a * d) + c->shift) >> 8;
        Lines *column = c->cells + from;
        if (from < c->low) c->low = from;
        if (from + n > c->high) c->high = from + n;
        if (n < 8) {
            Lines w = (Lines){0} + (uint16_t)winding;
            if (b - a < TEETH) w &= (Lines)(line >= (uint16_t)a) & (Lines)(line < (uint16_t)b);
            for (int i = 0; i <= n; ++i) column[i] += (Lines)(cell == (uint16_t)i) & w;
        } else {
            uint16_t place[TEETH];
            cell = cell * TEETH + line;
            memcpy(place, &cell, sizeof place);
            for (int i = a; i < b; ++i) ((uint16_t *)column)[place[i]] += (uint16_t)winding;
        }
        return;
    }
    for (int i = a; i < b; ++i, first += dx) {
        double at = first < c->left ? c->left : first > c->right ? c->right : first;
        int k = (int)(at + c->shift[i] * (1. / 256));
        if (k < c->low) c->low = k;
        if (k > c->high) c->high = k;
        c->cells[k][i] += (uint16_t)winding;
    }
}

// A cell counts up to 32,767 windings. Where more edges than a CROWD meet a row, empty the
// cells into wider ones after the CELL_MAX that they can hold. When all are there, put windings
// back which are of the same kind but not too high: even or odd, and 0, 1 or -1 as they were.
enum { CELL_MAX = INT16_MAX, CROWD = 2 * CELL_MAX };
void comb_empty(Comb *c);
void comb_refill(Comb *c);

// All lines begin with this winding.
static inline void comb_begin(Comb *c, int winding)
{
    if (!c->wide) {
        c->cells[0] += (uint16_t)winding;
        return;
    }
    for (int k = 0; k < 2; ++k) c->wide[0][k] += winding;
    c->low = 0;
    if (c->high < 0) c->high = 0;
}

// Add up how many cells of each pixel are inside the path, and clear them.
static inline void comb_sum(Comb *c, int *sum, int from, int to, bool even)
{
    if (from >= to) return;
    Lines winding = {0}, mask = winding + (uint16_t)(even ? 1 : 65535);
    Lines *cell = c->cells + (size_t)from * FINE;
    for (int x = from; x < to; ++x, cell += FINE) {
        Lines out = {0};
        for (int i = 0; i < FINE; ++i) {
            winding += cell[i];
            cell[i] = (Lines){0};
            out -= (Lines)((winding & mask) == 0);
        }
        uint64_t v[TEETH / 4];
        memcpy(v, &out, sizeof v);
        // At most four times FINE in a quarter of the sum.
        sum[x] += FINE * TEETH - (int)(((v[0] + v[1] + v[2] + v[3]) * UINT64_C(0x0001000100010001)) >> 48);
    }
    memset(cell, 0, FINE * sizeof *cell);
}

// The same for a path and a pen that hides it: how many cells are inside the
// pen, and how many inside the path alone.
static inline void comb_pair(Comb *path, Comb *pen, int *sum, int *pens, int from, int to, bool even)
{
    if (from >= to) return;
    Lines a = {0}, b = {0}, mask = a + (uint16_t)(even ? 1 : 65535);
    Lines *cell = path->cells + (size_t)from * FINE, *other = pen->cells + (size_t)from * FINE;
    for (int x = from; x < to; ++x, cell += FINE, other += FINE) {
        Lines in[2] = {{0}, {0}};
        for (int i = 0; i < FINE; ++i) {
            a += cell[i];
            b += other[i];
            cell[i] = other[i] = (Lines){0};
            in[0] -= (Lines)((a & mask) != 0) & (Lines)(b == 0);
            in[1] -= (Lines)(b != 0);
        }
        for (int k = 0; k < 2; ++k) {
            uint64_t v[TEETH / 4];
            memcpy(v, in + k, sizeof v);
            (k ? pens : sum)[x] += (int)(((v[0] + v[1] + v[2] + v[3]) * UINT64_C(0x0001000100010001)) >> 48);
        }
    }
    memset(cell, 0, FINE * sizeof *cell);
    memset(other, 0, FINE * sizeof *other);
}

// Which windings does each pixel have? Add 1 for another than 0 and 1, 2 for
// another than 0 and -1, and 4 for one that is outside. Clear the cells.
enum { UP = 1, DOWN = 2, OUTSIDE = 4 };
static inline void comb_kinds(Comb *c, int *kinds, int from, int to, bool even)
{
    if (from >= to) return;
    Lines winding = {0}, mask = winding + (uint16_t)(even ? 1 : 65535);
    Lines *cell = c->cells + (size_t)from * FINE;
    for (int x = from; x < to; ++x, cell += FINE) {
        Lines up = {0}, down = {0}, out = {0};
        for (int i = 0; i < FINE; ++i) {
            winding += cell[i];
            cell[i] = (Lines){0};
            up |= winding;
            down |= winding + 1;
            out |= (Lines)((winding & mask) == 0);
        }
        up = ((Lines)(up > 1) & UP) | ((Lines)(down > 1) & DOWN) | (out & OUTSIDE);
        uint64_t v[TEETH / 4];
        memcpy(v, &up, sizeof v);
        v[0] |= v[1] | v[2] | v[3];
        v[0] |= v[0] >> 32;
        kinds[x] |= (int)((v[0] | v[0] >> 16) & 7);
    }
    memset(cell, 0, FINE * sizeof *cell);
}

// Room for a row of w pixels, all cells zero.
static inline Lines *comb_cells(void **store, int w)
{
    *store = mem_zero((size_t)(w + 1) * FINE + 1, sizeof(Lines));
    return *store ? (Lines *)(((uintptr_t)*store + sizeof(Lines) - 1) & ~(uintptr_t)(sizeof(Lines) - 1)) : NULL;
}
static inline void *comb_wide(void **store, int w) { return comb_cells(store, 2 * w + 1); }
