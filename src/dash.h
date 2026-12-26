// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// Integrate flat-ended periodic strokes by polygon boundary primitives.
// Smooth curves use a bounded polygonal approximation. Resolve shared
// phase and stroke opacity on convex pieces. If the partition exceeds
// its budget, combine independently integrated shares for that pixel.
// Set paper only when the whole frame starts white and can be overwritten.
bool dash_paint(Pool *pool, Frame *im, const Placed *ops, int count, bool paper);
// Is there ink on both sides of a corner at this phase, a part of a period?
bool ink_across(const Dash *d, double phase);
// The area where dashes far finer than a pixel show as an even share of the ink,
// and the joins in full ink. The first winds once for each pass of the line.
bool dash_outline(Builder *out, Builder *solid, Path input, Matrix m, Pen pen, double tol);

// A dashed line laid out once, so that the dashes of any part can be made alone.
typedef struct {
    Pen pen;
    Matrix m;
    Box box;              // of all its ink in the picture
    double tol, far;      // it has no ink farther than that from its centre
    const Vertex *v;      // no curves any more
    const double *along;  // the length from the start of the subpath
    int n;
} Dashes;
bool lay_dashes(Dashes *d, Arena *arena, Path input, Matrix m, Pen pen, double tol);
// The outline of what can be seen in the clip, stroke.c.
bool dashes_in(Builder *out, const Dashes *d, Box clip);

static inline bool fine_dash(const Placed *op)
{
    const Draw *d = op->draw;
    if (d->kind != STROKE || d->pen.cap || !d->pen.dash || d->pen.width < 0 || d->ink.mode != NORMAL || d->ink.mask ||
        d->ink.pattern || !(d->ink.alpha >= 0 && d->ink.alpha <= 1) || d->path.n < 2)
        return false;
    Matrix m = op->ctm;
    // The operator norm bounds the projected length for every direction.
    // At two cycles per pixel and above the phase average at crossings
    // is useful, and tiny gaps may disappear during scan conversion.
    // Keep larger, individually resolvable dashes on the path stroker.
    double norm = .5 * (hypot(m.a + m.d, m.b - m.c) + hypot(m.a - m.d, m.b + m.c));
    if (!(norm > 0)) return false;
    double period = d->pen.dash->period * norm;
    return period > 0 && period <= .5;
}

// Are the dashes so fine that only their share of the ink can be seen? With 16
// repeats in a pixel the share of a dash in it can differ from the mean by 1/40
// at most, if a line runs just along the pixels, and mostly by far less.
static inline bool dash_unseen(const Placed *op)
{
    Matrix m = op->ctm;
    double norm = .5 * (hypot(m.a + m.d, m.b - m.c) + hypot(m.a - m.d, m.b + m.c));
    return fine_dash(op) && op->draw->pen.dash->period * norm <= 1. / 16;
}
