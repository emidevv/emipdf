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
// The marks of a plain form are painted with the state that the form is drawn with, but for what
// their own program has set. line says that the ink is that of a stroke.
enum { OWN_FILL = 1, OWN_STROKE = 2, OWN_MODE = 4, OWN_MASK = 8 };
static inline void inherit_ink(Ink *ink, double *stroke_alpha, bool line, const Ink *form, double form_stroke)
{
    if (ink->alpha == 1 && !(ink->own & (line ? OWN_STROKE : OWN_FILL))) ink->alpha = line ? form_stroke : form->alpha;
    if (*stroke_alpha == 1 && !(ink->own & OWN_STROKE)) *stroke_alpha = form_stroke;
    if (ink->mode == NORMAL && !(ink->own & OWN_MODE)) ink->mode = form->mode;
    if (!ink->mask && !(ink->own & OWN_MASK)) {
        ink->mask = form->mask;
        ink->mask_options = form->mask_options;
        ink->mask_ctm = form->mask_ctm;
    }
}
// A synthetic knockout group inherits the outer opacity on its marks.
// Only a fill paired with its own outline can use the two-mark shortcuts.
static inline bool own_opacities(const Program *p) { return p->knockout && !p->object.kind; }
static inline bool is_pair(const Program *p) { return own_opacities(p) && !p->text_group; }
// Whether a mark is too transparent for a picture of 8 bits. What nobody sees when it is drawn once must
// not become visible in some places when it is drawn a thousand times.
static inline bool faint(const Draw *d, double alpha)
{ return alpha * 255 < .5 && (d->kind != FORM || d->child->group); }
static inline bool axial(Matrix m) { return (m.b == 0 && m.c == 0) || (m.a == 0 && m.d == 0); }
// Nobody can tell these places apart, in pixels.
static inline bool same_place(double a, double b) { return fabs(a - b) < 1. / 4096; }
static inline bool covers_window(Box b, Box window)
{
    // Translating the MediaBox and cancelling that translation in the
    // content can round a page edge inwards. Allow roundoff in device
    // space only, independent of how large the PDF coordinates are.
    const double eps = 1e-9;
    return b.x0 <= window.x0 + eps && b.y0 <= window.y0 + eps && b.x1 >= window.x1 - eps && b.y1 >= window.y1 - eps;
}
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

// Whether a mark fills the outline of a clip: the same one, as in `W f`, or written once more
static inline bool same_outline(const Draw *d, const Clip *c)
{
    return d->kind == FILL && c->even == d->even && !memcmp(&c->ctm, &d->ctm, sizeof(Matrix)) &&
           same_path(c->path, d->path);
}
