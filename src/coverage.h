// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "draw.h"

// Exact scan intervals for a single small closed contour, including
// self-crossings and repeated edges. Output is fill coverage in unit
// cells starting at (x,y). Reject coordinates outside this grid.
enum { CELL_EDGES = 24, CELL_SIDE = 13 };
bool cell_coverage(const Point *vertices, int n, bool even, int x, int y, double area[CELL_SIDE][CELL_SIDE]);

// ---- Sums over the edges ----
// If an outline winds once around its inside and around nothing else, the area
// that it covers in each pixel is the sum of what its edges add to all pixels on
// their right, in whatever order they come. Marks in one ink that do not touch
// are summed up together, so that none hides a part of the others where they
// share a pixel. They wait in the cells until something else is painted.
typedef struct {
    float color[3], alpha;
} Wet;
typedef struct {
    Frame *im;
    const Box *window;  // see below
    float *cell, *point;
    size_t cells, points;
    int stride, y0, y1;
    Box open;  // where something waits, and the area of the marks in it
    double area;
    Wet ink;
} Cells;
// How far lines may reach out of the picture, in pixels: floats hold them, which are
// exact to 1/64 of a pixel there, and overflow somewhere.
enum { FAR = 1 << 17 };
// Work on the rows y0 to y1 of a picture, from an empty state or after cells_put().
bool cells_begin(Cells *c, Frame *im, int y0, int y1);
void cells_put(Cells *c);
void cells_free(Cells *c);
// If marks share a window with fractional sides, each is painted as if it was
// alone in the pixel with the part of it that is inside, and the caller applies
// the window to all of them. Set this between two calls of cells_put().

// An edge of a settled outline. The inside is on the right of one that goes down
// and on the left of one that goes up.
typedef struct {
    float x, y, to, end;
} Line;
// The box is that of what is seen of it, beyond: it reaches over a side of that.
// turns: how much of the ink is behind each edge, NULL for all of it.
void cells_lines(Cells *c, const Line *v, const float *turns, int n, Point origin, Box box, bool beyond,
                 const Color *color, double alpha);

// How much of each pixel a mark covers in some rows, for those who mix the colours themselves. A row has runs of
// whole blocks of pixels. Between them there is nothing, and of the full ones no shares are written down.
enum { BLOCK = 8 };
typedef struct {
    int from, to;
    bool full;
} Run;
typedef struct Cover {
    float *share;   // for each pixel, rows of stride: all 0 before and after
    Run *run;       // of all rows, one after the other
    int *end;       // the end of those of each row
    Run *part;      // blocks that edges come to in some row, and marks for them
    Byte *touched;
    int stride, w, h;
    size_t floats, runs;
    int rows;
} Cover;
// Room for a window of so many pixels, whole blocks in a row, without anything in it.
bool cover_begin(Cover *c, int w, int h);
void cover_lines(Cover *c, const Line *v, const float *turns, int n, Point origin, Box box, bool beyond, int x, int y);
void cover_box(Cover *c, Box box, int x, int y);
// Shares that somebody else has written, for all pixels.
void cover_rows(Cover *c);
// The same with 64 samples of each pixel, in rows of whole blocks.
void cover_samples(Cover *c, const uint64_t *bits);
void cover_end(Cover *c);
void cover_free(Cover *c);

// Filled glyphs that follow each other under one rectangular clip are a single
// mark, LETTERS, in the space of its program: an outline, a place and a hand for
// each, that is how it is written. An outline that is not settled has no stamp.
typedef struct Stamp Stamp;
typedef struct {
    Matrix m;
    Color color;
    double alpha;
} Hand;
typedef struct {
    const Stamp *stamp;
    const Hand *hand;
    Point at;
} Written;
typedef struct Letters {
    struct Letters *next;
    int n;
    Written v[8];
} Letters;
typedef struct {
    const Letters **chunks;
    int *begin;
    int s0, stripes;
} LetterBins;
const Stamp *stamp_new(Arena *arena, Stamp **all, Path path);
void stamps_drop(Stamp *all);
bool letters_box(const Placed *op, Box *box);
// The outline of one of them, where it lies, and the box around it there.
Path letter_outline(const Written *w, Matrix *m, Box *box);
bool letters_bin(Arena *arena, const Placed *op, Box clip, int stripe, Box *box, LetterBins *bins);
// Whether one of them comes within a pixel of this box.
bool letters_touch(const Placed *op, Box box);
bool cells_letter_bins(Cells *c, const Placed *op, Box clip, const LetterBins *bins, int stripe_idx);
// The same as ordinary fills, for painters that know nothing else. Without all of them, groups with
// very many letters keep these.
Draw *letter_fill(Arena *arena, const Draw *letters, const Written *w);
bool letters_apart(Arena *arena, Program *p, bool all);
// Only those of the forms, patterns and masks that its marks are drawn with.
bool letters_within(Arena *arena, const Program *p, bool all);
