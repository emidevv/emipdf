// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// Pack long runs of independent straight strokes or filled rectangles
// without per-object path allocation. A miss leaves the cursor unchanged.
typedef struct PointRun PointRun;
// Marks in a piece of text, found by a job of its own from offset from on.
typedef struct {
    Arena arena;
    Bytes text;
    size_t from;
    struct Find *first;
} PointsAhead;
bool points_ahead(void *ahead, int index, int slot);
bool points_sample(Bytes text);  // most of this text is marks
PointRun *points_scan(Arena *arena, Lexer *s, bool *stroke, Matrix ctm, Pen pen, bool continuing, PointsAhead *ahead);
bool points_fit(const PointRun *run, Matrix ctm, Pen pen);
// Consume independent round dots with varying line width, gray or RGB.
// Return the final pen and color, and 0, 1 or 3 for unchanged, gray or RGB.
PointRun *points_dots(Arena *arena, Lexer *s, double *width, Color *color, int *space);
// A layer has a canvas for each thread and looks for its marks on every scan line. Few
// marks are better painted as paths with what is around them. How many are there, 0 if
// more than most? A dot counts for sixteen. The next ones of the same pen and colour:
int points_count(const PointRun *run, int most);
// Boxes that lie edge to edge, as those of a raster, have to stay together: between
// paths a seam would show. Many of the first ones share a corner. And marks on top of
// each other, as the bars of some plots, cannot share a path.
bool points_joined(const PointRun *run, double width);
bool points_next(Arena *arena, PointRun **run, Path *path, Pen *pen, Color *color);
// Front-to-back continuous span subtraction counts opaque overlaps once.
bool points_layer(Pool *pool, Frame *im, const Placed *v, int n);
// Opaque round zero-length dashes on independent straight segments.
bool dotted_stroke(const Placed *op);
bool dotted_layer(Pool *pool, Frame *im, const Placed *ops, int count);
