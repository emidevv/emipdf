// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "content.h"

// A placed draw has an absolute object transform, the transform of its
// enclosing program (for clips and patterns), and the enclosing form clip.
typedef struct {
    const Draw *draw;
    Matrix ctm, base;
    Box bounds;
} Placed;
// prefix ends immediately after a leading, flattened form.
typedef struct {
    Placed *v;
    int n, cap, prefix;
} List;

static inline bool plain(Ink a) { return a.mode == NORMAL && a.alpha == 1 && !a.mask && !a.pattern; }
static inline bool axial(Matrix m) { return (m.b == 0 && m.c == 0) || (m.a == 0 && m.d == 0); }
// An upright picture takes all pixels that it touches, as in every viewer, and so
// do a rectangular clip and the box of a form. Else a seam would show between the
// strips into which many programs cut their pictures and gradients, and a thin clip
// around a large mark would leave a faint line. A sliver of a pixel that is thinner
// than this comes from rounding in the file.
static inline Box touched(Box b)
{
    if (!nonempty(b)) return b;
    const double sliver = 5e-5, x = floor(b.x0 + sliver), y = floor(b.y0 + sliver);
    return (Box){x, y, fmax(x + 1, ceil(b.x1 - sliver)), fmax(y + 1, ceil(b.y1 - sliver))};
}
static inline Box clip_area(Matrix m, Box b) { return touched(mapped_box(m, b)); }
// Intersect the device bounds with a checked rectangular clip chain.
static inline bool rectangular_clip(const Placed *op, Box *bounds)
{
    *bounds = op->bounds;
    int budget = 128;
    for (const Clip *c = op->draw->clip; c; c = c->parent) {
        Matrix m = concat(op->base, c->ctm);
        Box b;
        if (--budget < 0 || !matrix_ok(m) || !axial(m) || !path_box(c->path, &b)) return false;
        *bounds = intersect(*bounds, clip_area(m, b));
    }
    return true;
}
// The samples are stretched with the picture, also where a clip hides its edge.
// Three things stay as they are: the bitmap of a letter, the end of a picture that
// fills the page, as the size of the page has been rounded to whole pixels too, and
// a vast picture, which has no neighbours.
static inline Matrix picture_place(Matrix m, Box page, const Draw *d)
{
    if (!matrix_ok(m) || !axial(m) || (d && (d->vast || d->letter))) return m;
    Box b = mapped_box(m, (Box){0, 0, 1, 1}), t = touched(b);
    if (b.x1 > page.x1 && b.x1 <= page.x1 + .5) t.x1 = b.x1;
    if (b.y1 > page.y1 && b.y1 <= page.y1 + .5) t.y1 = b.y1;
    double *x = m.a ? &m.a : &m.c, *y = m.d ? &m.d : &m.b;
    if (t.x0 != b.x0 || t.x1 != b.x1) {
        m.e = *x > 0 ? t.x0 : t.x1;
        *x = *x > 0 ? t.x1 - t.x0 : t.x0 - t.x1;
    }
    if (t.y0 != b.y0 || t.y1 != b.y1) {
        m.f = *y > 0 ? t.y0 : t.y1;
        *y = *y > 0 ? t.y1 - t.y0 : t.y0 - t.y1;
    }
    return m;
}
// Cut the bounds of a picture down to its rectangular clips. The number of the
// others, or -1 if there is something wrong with one. Two cells of a pattern
// share the pixels between them.
static inline int picture_clip(const Placed *op, Box *bounds)
{
    *bounds = op->draw->cell ? op->bounds : touched(op->bounds);
    int budget = 128, others = 0;
    for (const Clip *c = op->draw->clip; c; c = c->parent) {
        Matrix m = concat(op->base, c->ctm);
        Box b;
        if (--budget < 0 || !matrix_ok(m)) return -1;
        if (axial(m) && path_box(c->path, &b)) *bounds = intersect(*bounds, clip_area(m, b));
        else ++others;
    }
    return others;
}
static inline Byte channel(double c) { return (Byte)(c <= 0 ? 0 : c < 1 ? c * 255 + 0.5 : 255); }
