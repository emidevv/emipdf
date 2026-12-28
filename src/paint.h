// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "draw.h"

enum { MOST_EDGES = 2500000 };  // of one mark. See sweep_fill() for longer ones
bool place(List *l, const Program *p, Matrix m, Box clip);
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
