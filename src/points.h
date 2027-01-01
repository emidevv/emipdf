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
// A layer has a canvas for each thread and looks for its marks on every scan line. Up to
// a million marks are better painted as paths with what is around them, but only a few
// thousand dots. How many are there, 0 if more than most? A dot counts for 256.
int points_count(const PointRun *run, int most);
// A screen of overlapping round dots, or more dots in the same layer.
bool points_touch(const PointRun *run, double width, bool layer);
// Boxes that lie edge to edge, as those of a raster, have to stay together: between
// paths a seam would show. Many of the first ones share a corner with another one. scale:
// how many pixels a unit is long.
bool points_joined(const PointRun *run, double scale);
// The next ones of the same pen and colour, as long as none of them lies on one of the last few or
// at the place of another one: all readers paint such marks one by one, which makes their edges darker.
// How many are they? 0 without memory.
// With a positive device scale, emit any stroke too long for a packet as a path of its own.
int points_next(Arena *arena, PointRun **run, Path *path, Pen *pen, Color *color, double unit);
// Has none of the marks of the first pack become a path?
bool points_whole(const PointRun *run);
// Front-to-back continuous span subtraction counts opaque overlaps once.
bool points_layer(Pool *pool, Frame *im, const Placed *v, int n);
// A joint painter counts each place once. But a mark that is painted again at its place has to
// make the pixels darker that it covers in part. How many of the first marks are none of these?
int marks_apart(const Placed *ops, int count);
// Opaque round zero-length dashes on independent straight segments.
bool dotted_stroke(const Placed *op);
bool dotted_layer(Pool *pool, Frame *im, const Placed *ops, int count);
