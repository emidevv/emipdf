// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "draw.h"

enum { MOST_EDGES = 2500000 };  // of one mark. See sweep_fill() for longer ones
enum { MOST_PLACED = 1 << 20 };  // marks in a list
bool place(List *l, const Program *p, Matrix m, Box clip);
// Whether a mark is the group of a fill and its outline, cut by boxes at most, and nothing about them is
// special but their opacity: then it is painted like any plain mark. These are the two.
bool plain_pair(const Placed *op, Placed part[2]);
// Whether nothing of what was painted in the box before is left after this mark. To look
// for that takes points from the budget, as surrounds_within() does.
bool hides(const Placed *op, Box b, int *points);
// Marks that do not find room in one list: each time it is full, full() uses them up and the list begins anew.
bool place_parts(List *l, const Program *p, Matrix m, Box clip, bool (*full)(void *arg), void *arg);
bool place_whole(List *l, const Program *p, Matrix m, Box clip);  // the groups in it stay one mark each
// A non-NULL initial image is copied band by band before drawing.
bool paint_over(Pool *pool, Frame *im, const Placed *ops, int count, bool clear, const Byte *initial);
bool paint(Pool *pool, Frame *im, const Placed *ops, int count, bool clear);
// The same on this thread alone, for many small calls: *mine keeps what they work with.
typedef struct Easel Easel;
bool paint_alone(Easel **mine, Frame *im, const Placed *ops, int count);
void easel_drop(Easel *mine);
bool stroke_outline(Builder *out, Path input, Matrix m, Pen pen, double tol);
// The same without what lies beyond the clip or wholly under the rest.
bool stroke_in(Builder *out, Path input, Matrix m, Pen pen, double tol, Box clip);

// The outlines of fills and lines for painters that mix the colours themselves. They are made once, and then every
// thread asks how much is covered of the rows that it is at. The marks have to stay where they are.
struct Cover;
typedef struct Settled Settled;
Settled *settled_new(Pool *pool, const Placed *ops, int count, int width);
bool settled_cover(Settled *o, int index, int slot, int x, int y, int w, int h, struct Cover *cover);
void settled_drop(Settled *o);
