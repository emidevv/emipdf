// SPDX-License-Identifier: AGPL-3.0-or-later
#include "renderer.h"
#include "lex.h"
#include "paint.h"
#include "mark.h"
#include "backdrop.h"
#include "dash.h"
#include "clip.h"
#include "codec.h"
#include "mesh.h"
#include "nest.h"
#include "sweep.h"
#include "tile.h"
#include "repeat.h"
#include "blend.h"
#include "layer.h"
#include "transparency.h"
#include "album.h"
#include "image.h"
#include "fallback.h"
#include "points.h"
#include "batch.h"
#include "text.h"
#include "gradient.h"
#include <limits.h>
#include <string.h>

// The contours of the path that was the last clip, each with its box. They are
// sorted by y0, and none up to this one ends beyond reach.
typedef struct {
    Box box;
    double reach;
    int first, end;
} Contour;
typedef struct {
    const Vertex *path;
    Contour *v;
    int n, cap;
    size_t left;  // vertices that may still be copied for this page
} Contours;

// A program and a copy of it without blend modes, or with nothing but the shapes of its marks.
typedef struct Bared {
    struct Bared *next;
    const Program *from;
    Program *to;
    bool shape;
} Bared;
enum { BARED = 64 };

struct Renderer {
    File *file;
    Pool *pool;
    FontCache *fonts;
    FormCache *forms;
    Backdrop *backdrop;
    Bytes source;
    Anew copy;  // of a file that could not be used as it is
    int count;
    bool rewritten;
    Contours contours;
    size_t cells, copied;  // pattern cells and pixels of copies drawn for this page
    int together;          // marks at most that the geometric clipper gets at once
    int64_t spare;         // work that it may still do for this page beyond a share for each mark
    int layers;            // for clips, one in the other
    bool nested;           // these marks lie in a long chain of clips
    unsigned read;         // marks of this page so far
    Arena *marks;          // where they are
    Arena kept;            // marks that were made while painting, and last as long as those of the page
    Bared *bared[BARED];
    int bares;  // marks in them
};
enum { FEW = 64, RUN = 1 << 16, CLIPS = 16, MOST_COMPOSED = 1 << 16 };

static void drop_file(Renderer *r)
{
    backdrop_drop(r->backdrop);
    forms_drop(r->forms);
    font_drop(r->fonts);
    codec_forget(r->file);
    file_close(r->file);
    r->backdrop = NULL;
    r->forms = NULL;
    r->fonts = NULL;
    r->file = NULL;
}

// Collect the objects of a damaged file in a new one and use that.
static bool start_over(Renderer *r)
{
    int count;
    if (r->rewritten) return false;
    r->rewritten = true;
    if (!rewrite_file(r->source, r->pool, &r->copy)) return false;
    File *file = file_open_anew(&r->copy, r->pool, &count);
    if (!file || (r->file && count != r->count)) {
        file_close(file);
        return false;
    }
    drop_file(r);
    r->file = file;
    r->count = count;
    return true;
}

Renderer *renderer_open(Bytes bytes, int *count)
{
    Renderer *r = mem_zero(1, sizeof *r);
    if (!r) return NULL;
    r->pool = pool_create();
    r->source = bytes;
    r->file = file_open(bytes, r->pool, &r->count);
    if (!r->file && !start_over(r)) {
        renderer_close(r);
        return NULL;
    }
    *count = r->count;
    return r;
}

void renderer_close(Renderer *r)
{
    if (!r) return;
    drop_file(r);
    anew_drop(&r->copy);
    mem_free(r->contours.v);
    pool_drop(r->pool);
    mem_free(r);
}

static bool triangle_mesh(File *file, const Draw *d)
{
    if (d->kind != SHADING) return false;
    double type = get(file, d->resource, "ShadingType").num;
    return type == 4 || type == 5;
}

// Draw a translucent tile over a copy of the actual backdrop in a window.
// The tile integrator applies the outline, leaving the constant opacity.
static bool pattern_window(Renderer *r, Frame *im, Placed op)
{
    const Draw *d = op.draw;
    Box clip;
    if (!rectangular_clip(&op, &clip)) return tile_fill(r->pool, im, &op);
    Box box = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < d->path.n; ++i) {
        Point q = d->path.v[i].p;
        Point v = map(op.ctm, q.x, q.y);
        if (!isfinite(v.x) || !isfinite(v.y)) return false;
        box.x0 = fmin(box.x0, v.x);
        box.y0 = fmin(box.y0, v.y);
        box.x1 = fmax(box.x1, v.x);
        box.y1 = fmax(box.y1, v.y);
    }
    box = intersect(intersect(box, clip), (Box){0, 0, im->w, im->h});
    if (!nonempty(box)) return true;
    int x0 = (int)floor(box.x0), y0 = (int)floor(box.y0);
    int w = (int)ceil(box.x1) - x0, h = (int)ceil(box.y1) - y0;
    size_t area = (size_t)w * h;
    if (area > (1u << 25)) return false;
    Matrix shift = {1, 0, 0, 1, -x0, -y0};
    Draw mark = *d;
    mark.clip = NULL;
    mark.ink.alpha = 1;
    Placed local = {&mark, concat(shift, op.ctm), concat(shift, op.base), mapped_box(shift, box)};
    Frame pix = {.w = w, .h = h, .data = mem_new(area, 3)};
    if (!pix.data) return false;
    for (int y = 0; y < h; ++y)
        memcpy(pix.data + 3 * (size_t)y * w, im->data + 3 * ((size_t)(y + y0) * im->w + x0), 3 * (size_t)w);
    bool ok = tile_fill(r->pool, &pix, &local);
    int a = channel(d->ink.alpha);
    for (int y = 0; ok && y < h; ++y) {
        Byte *q = im->data + 3 * ((size_t)(y + y0) * im->w + x0);
        const Byte *p = pix.data + 3 * (size_t)y * w;
        for (int i = 0; i < 3 * w; ++i) q[i] = (Byte)((p[i] * a + q[i] * (255 - a) + 127) / 255);
    }
    mem_free(pix.data);
    return ok;
}

// Waking the other threads costs more than a few small marks. A map has
// thousands of them between its hatches.
static bool little(const Placed *v, int n)
{
    double area = 0;
    for (int i = 0; i < n; ++i) {
        Box b;
        if (n > 16 || v[i].draw->kind == LETTERS || !mark_bounds(v[i], &b)) return false;
        area += (b.x1 - b.x0 + 2) * (b.y1 - b.y0 + 2);
        if (!(area < 1 << 14)) return false;
    }
    return true;
}

// Keep geometry in its own coordinate system. The pattern always starts
// from the enclosing default space, independently of path construction.
static bool direct_pattern_fill(Renderer *, Frame *, const Placed *);
static bool page_layer(Renderer *r, Frame *im, Placed op);

static bool pattern_fill(Renderer *r, Frame *im, Placed op)
{
    const Draw *d = op.draw;
    if (d->kind != FILL || d->ink.mode != NORMAL || d->ink.mask) return false;
    if (!d->ink.alpha) return true;
    if (d->ink.pattern->shading.kind) return shade_pattern(r->file, im, &op);
    if (d->ink.alpha == 1) {
        if (direct_pattern_fill(r, im, &op)) return true;
        pool_quiet(r->pool, little(&op, 1));
        bool ok = tile_fill(r->pool, im, &op);
        pool_quiet(r->pool, false);
        return ok;
    }
    return pattern_window(r, im, op);
}

// Glyphs of one text with the same pattern are one shape. The outlines of some
// fonts turn the other way and must not cut holes into those before.
static bool turns_left(Path path, Matrix m)
{
    double area = 0;
    for (int i = 0, first = 0; i < path.n; ++i) {
        if (path.v[i].verb == MOVE) first = i;
        Point a = path.v[i].p, b = path.v[i + 1 < path.n && path.v[i + 1].verb != MOVE ? i + 1 : first].p;
        area += a.x * b.y - a.y * b.x;
    }
    return area * determinant(m) < 0;
}

static int pattern_glyphs(Renderer *r, Frame *im, const Placed *ops, int count)
{
    enum { TOGETHER = 256 };
    Draw d = *ops->draw;
    Builder path = {0};
    bool left = turns_left(d.path, ops->ctm), ok = true;
    int n = 0;
    for (; ok && n < count && n < TOGETHER; ++n) {
        const Draw *q = ops[n].draw;
        if (!q->pattern_glyph || q->ink.pattern != d.ink.pattern || q->ink.alpha != d.ink.alpha || q->clip != d.clip ||
            memcmp(&ops[n].base, &ops->base, sizeof ops->base) ||
            memcmp(&ops[n].bounds, &ops->bounds, sizeof ops->bounds) || turns_left(q->path, ops[n].ctm) != left)
            break;
        for (int i = 0; ok && i < q->path.n; ++i) {
            Point z = map(ops[n].ctm, q->path.v[i].p.x, q->path.v[i].p.y);
            ok = vertex(&path, q->path.v[i].verb, z.x, z.y);
        }
    }
    d.ctm = IDENTITY;
    d.path = view_path(&path);
    Placed all = {&d, IDENTITY, ops->base, ops->bounds};
    ok = ok && pattern_fill(r, im, all);
    clear_path(&path);
    return ok ? n : -1;
}

// Form the nonzero union of stroke components in device space, keeping
// the enclosing program's transform for pattern phase and clipping.
static bool pattern_stroke(Renderer *r, Frame *im, Placed op)
{
    Draw d = *op.draw;
    if (d.ink.mode != NORMAL || d.ink.mask) return false;
    if (!d.ink.alpha) return true;
    Builder path = {0};
    bool ok = stroke_outline(&path, d.path, op.ctm, d.pen, .01);
    if (ok && path.n) {
        d.kind = FILL;
        d.path = view_path(&path);
        d.even = false;
        d.ctm = op.ctm = IDENTITY;
        op.draw = &d;
        ok = pattern_fill(r, im, op);
    }
    clear_path(&path);
    return ok;
}

static int by_y0(const void *a, const void *b)
{
    double p = ((const Contour *)a)->box.y0, q = ((const Contour *)b)->box.y0;
    return (p > q) - (p < q);
}

static bool index_contours(Contours *c, Path path)
{
    c->path = NULL;
    c->n = 0;
    for (int i = 0; i < path.n;) {
        Contour part = {{INFINITY, INFINITY, -INFINITY, -INFINITY}, 0, i, i};
        do {
            Point p = path.v[i].p;
            part.box =
                (Box){fmin(part.box.x0, p.x), fmin(part.box.y0, p.y), fmax(part.box.x1, p.x), fmax(part.box.y1, p.y)};
        } while (++i < path.n && path.v[i].verb != MOVE);
        part.end = i;
        if (c->n == c->cap) {
            int cap = c->cap ? 2 * c->cap : 64;
            Contour *v = mem_resize(c->v, (size_t)cap, sizeof *v);
            if (!v) return false;
            c->v = v;
            c->cap = cap;
        }
        c->v[c->n++] = part;
    }
    qsort(c->v, (size_t)c->n, sizeof *c->v, by_y0);
    for (int i = 0; i < c->n; ++i) c->v[i].reach = i ? fmax(c->v[i - 1].reach, c->v[i].box.y1) : c->v[i].box.y1;
    c->path = path.v;
    return true;
}

// A contour winds around nothing outside its box. Leave those out that do not
// touch the window, so that many small marks can show through a long text
// without all of its glyphs being drawn for each of them.
static Path nearby(Contours *c, Arena *arena, Path path, Matrix m, Box window)
{
    Matrix back;
    if (path.n < 64 || !invert(m, &back) || (c->path != path.v && !index_contours(c, path))) return path;
    Box b = mapped_box(back, window);
    // Rounding in the transforms must not lose anything.
    double slack = 1e-9 * (fabs(b.x0) + fabs(b.y0) + fabs(b.x1) + fabs(b.y1));
    b = (Box){b.x0 - slack, b.y0 - slack, b.x1 + slack, b.y1 + slack};
    int n = 0, from = 0, to = c->n;
    while (from < to) {
        int mid = (from + to) / 2;
        if (c->v[mid].reach < b.y0) from = mid + 1;
        else to = mid;
    }
    for (int pass = 0; pass < 2; ++pass) {
        Vertex *v = pass ? take(arena, (size_t)n, sizeof *v) : NULL;
        if (pass && !v) return path;
        n = 0;
        // Keep the first one, so that there is always a path.
        for (int i = 0; i < c->n && (!i || c->v[i].box.y0 <= b.y1); i = i ? i + 1 : from ? from : 1) {
            const Contour *part = c->v + i;
            if (i && !(part->box.x1 >= b.x0 && part->box.x0 <= b.x1 && part->box.y1 >= b.y0)) continue;
            if (pass) memcpy(v + n, path.v + part->first, (size_t)(part->end - part->first) * sizeof *v);
            n += part->end - part->first;
        }
        if (pass) return (Path){v, n};
        if (n > path.n / 2 || (size_t)n > c->left) return path;
        c->left -= (size_t)n;
    }
    return path;
}

// For a rectangular fill, its intersection with a path clip is also
// the clipped path filled inside that rectangle. Keep the paint and
// pattern origin unchanged, and leave the parent's clip in force.
static bool exchange_clip(Renderer *r, Arena *arena, Placed *op)
{
    const Draw *d = op->draw;
    const Clip *c = d->clip;
    Box rect, other;
    if (!c || d->kind != FILL || !axial(op->ctm) || !path_box(d->path, &rect) ||
        (axial(concat(op->base, c->ctm)) && path_box(c->path, &other)))
        return true;
    Matrix m = concat(op->base, c->ctm);
    if (!matrix_ok(m)) return false;
    Draw *fill = take(arena, 1, sizeof *fill);
    if (!fill) return false;
    *fill = *d;
    fill->clip = c->parent;
    fill->path = c->path;
    fill->even = c->even;
    fill->ctm = c->ctm;
    op->draw = fill;
    op->bounds = intersect(op->bounds, mapped_box(op->ctm, rect));
    op->ctm = m;
    fill->path = nearby(&r->contours, arena, c->path, m, op->bounds);
    return true;
}

static bool render_marks(Renderer *r, Frame *im, List list, Arena *arena, bool clear, const Byte *initial);
static bool blended(const Program *p, bool multiplied, int depth, int *left);
static bool blend_or_not(Renderer *r, Frame *im, const Placed *op);
static bool paint_sheet(Renderer *r, Sheet *s, List list, Arena *arena);
static void lay_papers(Sheet *s, Byte paper);
static void forget_kept(Renderer *r);
static Box reached(const Placed *op, Box page);
static bool clip_layer(Renderer *r, Frame *im, const Placed *ops, int count, const Clip *outer, bool heavy);
static bool paint_others(void *arg, Frame *im, const Placed *ops, int count, const Clip *inside, Box part);

// Whether a clip is one of those of a mark, at most so many clips further out. The colours
// of a batch have been counted for its place on the page: it does not go with others.
enum { NEAR = 63 };
static bool within(const Placed *op, const Clip *outer, Matrix base, int steps)
{
    const Clip *c = op->draw->clip;
    const int depth = outer ? outer->depth : 0;
    return op->draw->kind != BATCH && !memcmp(&op->base, &base, sizeof base) && (c ? c->depth : 0) - depth <= steps &&
           clip_up(c, depth) == outer;
}

// W f and W* f* can paint the very path which clips the next mark.
// A solid fill with the same winding rule supplies the backdrop anywhere
// that mark can be seen. Upright boxes use a different rule for clips.
static bool paints_clip(const Placed *op, const Clip *c)
{
    const Draw *d = op->draw;
    Box box;
    if (d->kind != FILL || d->path.v != c->path.v || d->path.n != c->path.n || d->even != c->even ||
        d->clip != c->parent || !plain(d->ink) || (axial(op->ctm) && path_box(d->path, &box)) ||
        memcmp(&op->base, &op[1].base, sizeof op->base) || !rectangular_clip(op, &box))
        return false;
    Matrix m = concat(op->base, c->ctm);
    return !memcmp(&m, &op->ctm, sizeof m);
}

// Marks that lie within one clip, if it is not a box.
typedef struct {
    const Clip *clip;
    int first, end;
} Shared;

// The clip that the marks before and after some place in a list have in common, and
// all marks around that place that it cuts.
static Shared shared_clip(const Placed *ops, int at, int count, int most)
{
    Shared s = {NULL, at, at};
    if (at < 1 || at >= count) return s;
    const Clip *c = clip_common(ops[at - 1].draw->clip, ops[at].draw->clip);
    if (at == 1 && ops->draw->clip == c && ops[1].draw->clip != c) {
        const Clip *inner = clip_up(ops[1].draw->clip, c ? c->depth + 1 : 1);
        if (paints_clip(ops, inner)) {
            c = inner;
            s.first = 0;
        }
    }
    // A painted edge must cover the whole stack. Cutting it into
    // shorter runs would apply the same coverage again at every break.
    const int steps = s.first ? most : INT_MAX;
    Draw all = {.clip = c};
    Placed cut = {&all, ops[at].base, ops[at].base, ops[at].bounds};
    Box b;
    if (!c || (s.first && !within(ops + at - 1, c, cut.base, steps)) ||
        !within(ops + at, c, cut.base, steps) || rectangular_clip(&cut, &b))
        return s;
    s.clip = c;
    while (s.first && within(ops + s.first - 1, c, cut.base, steps)) --s.first;
    while (s.end < count && within(ops + s.end, c, cut.base, steps)) ++s.end;
    return s;
}

// Do only boxes clip this mark? Most have the clip of the one before.
static bool boxed(const Placed *op, const Placed **last)
{
    Box b;
    const Placed *p = *last;
    if (!op->draw->clip || (p && p->draw->clip == op->draw->clip && !memcmp(&p->base, &op->base, sizeof p->base)))
        return true;
    if (!rectangular_clip(op, &b)) return false;
    *last = op;
    return true;
}

// Whether there are not too many marks in a form for those that have been read. In others each is
// drawn again and again.
static bool bounded(const Renderer *r, const Program *form) { return form->drawn <= 65536 + 4. * r->read; }

// Count the work an opened form would expose. A smooth shading
// does not repeat a pattern cell, and a group alone can be tiny.
static bool heavy_form(const Program *form, int *left)
{
    for (const Draw *d = form->first; d; d = d->next) {
        for (const Letters *l = d->kind == LETTERS ? d->letters : NULL; l && *left > 0; l = l->next) *left -= l->n;
        if (--*left <= 0 || d->path.n > 8192 || (d->ink.pattern && !d->ink.pattern->shading.kind)) return true;
        if (d->kind == FORM && heavy_form(d->child, left)) return true;
    }
    return false;
}

// Whether a form is not for the compositor, which gets the marks one by one: many that only cover what lies below them
// are painted together on a page. It has either too many of them in a row or too many marks at all. In a knockout group
// each mark is a matter of its own.
static bool long_form(const Program *form, int *left)
{
    int row = FEW;
    if (form->drawn > *left) return true;
    for (const Draw *d = form->first; d; d = d->next) {
        const bool alone = form->knockout || d->kind == FORM || d->ink.mode != NORMAL || d->ink.mask;
        for (const Letters *l = d->kind == LETTERS ? d->letters : NULL; l && row > 0; l = l->next) row -= l->n;
        if (--*left <= 0 || --row <= 0 || d->path.n > 8192 || (d->ink.pattern && !d->ink.pattern->shading.kind) ||
            (d->kind == FORM && long_form(d->child, left)))
            return true;
        if (alone) row = FEW;
    }
    return false;
}

// A joint edge sweep would have to expand every form and split a
// dense path at every intersection. Leave these marks with their own
// painters, sharing just the outer clipping boundary. A short look
// ahead includes a background or labels under the same clip.
static bool heavy_layer(const Placed *v, int count)
{
    const Clip *clip = v->draw->clip;
    int dashes = 0;
    for (int i = 0; i < count && i < 64; ++i) {
        const Draw *d = v[i].draw;
        if (d->clip != clip || d->kind == BATCH || memcmp(&v[i].base, &v->base, sizeof v->base)) break;
        if ((d->kind == FILL && d->path.n > 8192) || (fine_dash(v + i) && ++dashes >= 16)) return true;
        // A shading has a colour for each pixel, but thousands of letters can cut it.
        const bool shade = d->kind == SHADING || (d->ink.pattern && d->ink.pattern->shading.kind);
        if (shade && clip->path.n > 8192) return true;
        int left = 64;
        if (d->kind == FORM && plain(d->ink) && d->stroke_alpha == 1 && heavy_form(d->child, &left)) return true;
    }
    return false;
}

static bool page_marks(Renderer *r, Frame *im, List list, Arena *arena, bool clear, const Byte *initial)
{
    Copies *copies = initial ? NULL : clip_copies(im, &list, arena, clear);
    if (!render_marks(r, im, list, arena, clear, initial)) return false;
    clip_complete(im, copies);
    return true;
}

// A mark that hides whatever has been painted before it.
static bool covering_cell(File *file, const Program *p, int *points);
static bool hides_box(File *file, const Placed *op, Box all, int *points)
{
    const Draw *d = op->draw;
    if (d->ink.pattern) {
        Draw outline = *d;
        outline.ink.pattern = NULL;
        return hides(&(Placed){&outline, op->ctm, op->base, op->bounds}, all, points) &&
               covering_cell(file, d->ink.pattern, points);
    }
    if (d->kind != SHADING) return hides(op, all, points);
    if (--*points < 0 || !plain(d->ink) || !contains(op->bounds, all) || !shading_endless(file, d->resource)) return false;
    for (const Clip *c = d->clip; c; c = c->parent)
        if (!surrounds_within(c->path, concat(op->base, c->ctm), c->even, all, points)) return false;
    return true;
}
static bool hides_all(File *file, const Frame *im, const Placed *op, int *points)
{ return hides_box(file, op, (Box){1e-6, 1e-6, im->w - 1e-6, im->h - 1e-6}, points); }

// Whether the copies of a cell, each cut to its box, leave no place of the plane free.
static bool covering_cell(File *file, const Program *p, int *points)
{
    if (p->shading.kind) return shading_endless(file, p->shading);
    const double x = 1e-6 * p->dx, y = 1e-6 * p->dy;
    const Box all = {p->box.x0 + x, p->box.y0 + y, p->box.x1 - x, p->box.y1 - y};
    if (!p->complete || all.x1 - all.x0 < p->dx - 3 * x || all.y1 - all.y0 < p->dy - 3 * y) return false;
    for (const Draw *d = p->first; d && *points > 0; d = d->next)
        if (!d->ink.pattern && hides_box(file, &(Placed){d, d->ctm, IDENTITY, p->box}, all, points)) return true;
    return false;
}

// The marks from the last one on that hides all others.
static List uncovered(Renderer *r, const Frame *im, List list)
{
    const Byte *open = NULL;
    int points = 1 << 20;  // to look at
    for (int i = list.n - 1; i > 0 && points > 0; --i) {
        const Draw *d = list.v[i].draw;
        if (d->kind == SHADING && d->resource.raw.data == open) continue;
        if (hides_all(r->file, im, list.v + i, &points)) return (List){list.v + i, list.n - i, list.cap - i, 0};
        if (d->kind == SHADING) open = d->resource.raw.data;
    }
    return list;
}

// A large isolated group may exceed the page compositor's expansion
// limit. Use the group painter on the prefix up to the first blend.
// Normal paints following the last blend can go on the finished RGB.
static bool over_group(Renderer *r, Frame *im, List list, Arena *arena, bool filtered)
{
    size_t area = (size_t)im->w * im->h;
    if (list.n < 2 || list.n > 4096 || area > (1u << 22)) return false;
    int first = list.n, end = 0;
    bool group = false;
    for (int i = 0; i < list.n; ++i) {
        const Draw *d = list.v[i].draw;
        if (d->kind == FORM) {
            if (!d->child->group || !d->child->isolated || d->ink.mode != NORMAL) return false;
            group = true;
        } else if (d->kind == SHADING) {
            // The compositor does not paint meshes.
            if (get(r->file, d->resource, "ShadingType").num >= 4) return false;
        } else if (d->kind != FILL && d->kind != STROKE && d->kind != IMAGE && d->kind != LETTERS) return false;
        if (d->ink.mode != NORMAL || (d->ink.pattern && d->ink.pattern->blends)) {
            if (i < first) first = i;
            end = i + 1;
        }
    }
    if (!group || !first || !end) return false;
    int group_at = first;
    if (filtered) {
        group_at = 0;
        while (group_at < first && !repeated_field(r->file, list.v + group_at)) ++group_at;
        if (group_at == first) return false;
        // A failed attempt can still go to the page compositor.
        Placed *copy = take(arena, (size_t)list.n, sizeof *copy);
        if (!copy) return false;
        memcpy(copy, list.v, (size_t)list.n * sizeof *copy);
        list.v = copy;
    }
    Placed *prefix = take(arena, (size_t)first, sizeof *prefix);
    if (!prefix) return false;
    Frame black = *im;
    black.data = mem_zero(area, 3);
    if (!black.data) return false;
    memcpy(prefix, list.v, (size_t)first * sizeof *prefix);
    memset(im->data, 255, area * 3);
    // Before the first blend, the shared isolated source looks the
    // same on both backgrounds. Filter it only once.
    bool ok = !group_at || (render_marks(r, im, (List){prefix, group_at, group_at, 0}, arena, false, NULL) &&
                            render_marks(r, &black, (List){list.v, group_at, group_at, 0}, arena, false, NULL));
    if (ok && group_at < first) {
        int n = first - group_at - 1;
        ok = blend_pair(r->file, im, &black, prefix + group_at) &&
             (!n || (render_marks(r, im, (List){prefix + group_at + 1, n, n, 0}, arena, false, NULL) &&
                     render_marks(r, &black, (List){list.v + group_at + 1, n, n, 0}, arena, false, NULL)));
    }
    for (int n; ok && first < end; first += n) {
        n = transparency_run(r->file, im, &black, list.v + first, end - first);
        ok = n > 0;
    }
    mem_free(black.data);
    int tail = list.n - end;
    return ok && (!tail || render_marks(r, im, (List){list.v + end, tail, tail, 0}, arena, false, NULL));
}

static bool opaque_image(File *file, const Draw *d)
{
    return !d->samples && !picture_masked(file, d->resource) && !field(d->resource, "Mask").kind &&
           !word(get(file, d->resource, "ImageMask"), "true");
}

// Pixels that are filled with opaque paint, as far as a clip that is no box lets them be seen.
typedef struct {
    Box box;
    const Clip *clip;
    Matrix base;
} Solid;

// Those that one mark surely fills. What is less than a pixel from the edge of the page is on it.
static Solid filled(File *file, const Placed *op, Box page)
{
    const Draw *d = op->draw;
    const Ink ink = d->ink;
    const Solid none = {.clip = NULL};
    Solid s = {op->bounds, NULL, op->base};
    Box b = {0, 0, 1, 1}, frame;
    int budget = 128;
    if (ink.mode != NORMAL || ink.alpha != 1 || ink.mask || ink.pattern || !matrix_ok(op->ctm)) return none;
    if (d->kind == SHADING) {
        if (!shading_endless(file, d->resource)) return none;
    } else if (axial(op->ctm) && (d->kind == IMAGE ? opaque_image(file, d) : d->kind == FILL && path_box(d->path, &b)))
        s.box = intersect(s.box, mapped_box(op->ctm, b));
    else return none;
    for (const Clip *c = d->clip; c; c = c->parent) {
        const Matrix m = concat(op->base, c->ctm);
        if (--budget < 0 || !matrix_ok(m)) return none;
        if (axial(m) && path_box(c->path, &frame)) s.box = intersect(s.box, clip_area(m, frame));
        else if (!s.clip) s.clip = c;
    }
    b = s.box;
    b = (Box){ceil(b.x0 - 1e-6), ceil(b.y0 - 1e-6), floor(b.x1 + 1e-6), floor(b.y1 + 1e-6)};
    if (b.x0 <= 1) b.x0 = page.x0;
    if (b.y0 <= 1) b.y0 = page.y0;
    if (b.x1 >= page.x1 - 1) b.x1 = page.x1;
    if (b.y1 >= page.y1 - 1) b.y1 = page.y1;
    s.box = b;
    return nonempty(b) ? s : none;
}

// No other pixels than these are changed by a mark.
static Box reached(const Placed *op, Box page)
{
    const Draw *d = op->draw;
    Box b, clip;
    (void)rectangular_clip(op, &clip);
    b = clip;
    if (matrix_ok(op->ctm)) {
        if (d->kind == FORM) b = mapped_box(concat(op->ctm, d->child->matrix), d->child->box);
        else if (d->kind == IMAGE) b = mapped_box(op->ctm, (Box){0, 0, 1, 1});
        else if (!mark_bounds(*op, &b)) b = clip;
    }
    b = intersect(b, clip);
    return intersect((Box){floor(b.x0), floor(b.y0), ceil(b.x1), ceil(b.y1)}, page);
}

enum { ZONES = 8, SOLIDS = 16 };
typedef struct {
    Box box[ZONES];
    int n;
} Zones;
typedef struct {
    Solid v[SOLIDS];
    int n;
} Solids;

static double extent(Box b) { return nonempty(b) ? (b.x1 - b.x0) * (b.y1 - b.y0) : 0; }

// Boxes that lie near each other become one.
static void add_zone(Zones *z, Box b)
{
    while (nonempty(b)) {
        double least = 4096;
        int best = -1;
        for (int i = 0; i < z->n; ++i) {
            double more = extent(hull(z->box[i], b)) - extent(z->box[i]) - extent(b);
            if (more <= least || (best < 0 && z->n == ZONES)) {
                least = more;
                best = i;
            }
        }
        if (best < 0) {
            z->box[z->n++] = b;
            return;
        }
        b = hull(z->box[best], b);
        z->box[best] = z->box[--z->n];
    }
}

// Two boxes that make up one become that, and the smallest gives way if there are too many.
static void add_solid(Solids *s, Solid new)
{
    if (!nonempty(new.box)) return;
    int small = 0;
    for (int i = 0; i < s->n; ++i) {
        const Box b = new.box, c = s->v[i].box, all = hull(b, c);
        if (s->v[i].clip != new.clip || memcmp(&s->v[i].base, &new.base, sizeof new.base)) continue;
        if (contains(c, b)) return;
        if (extent(all) <= extent(b) + extent(c) - extent(intersect(b, c))) {
            s->v[i] = s->v[--s->n];
            new.box = all;
            i = -1;
        }
    }
    if (s->n < SOLIDS) {
        s->v[s->n++] = new;
        return;
    }
    for (int i = 1; i < s->n; ++i)
        if (extent(s->v[i].box) < extent(s->v[small].box)) small = i;
    if (extent(new.box) > extent(s->v[small].box)) s->v[small] = new;
}

// Those below a mark, for what lies within its clips.
static Solids solid_below(const Solids *s, const Placed *op)
{
    Solids own = {.n = 0};
    for (int i = 0; i < s->n; ++i)
        if (!s->v[i].clip || within(op, s->v[i].clip, s->v[i].base, INT_MAX)) {
            own.v[own.n] = s->v[i];
            own.v[own.n++].clip = NULL;
        }
    return own;
}

// The parts of a box that have nothing opaque below them.
static void add_bare(Zones *open, Box b, const Solids *solid, int i)
{
    Box c = {0};
    if (!nonempty(b)) return;
    while (i < solid->n && !nonempty(c = intersect(b, solid->v[i].box))) ++i;
    if (i++ == solid->n) {
        add_zone(open, b);
        return;
    }
    add_bare(open, (Box){b.x0, b.y0, b.x1, c.y0}, solid, i);
    add_bare(open, (Box){b.x0, c.y1, b.x1, b.y1}, solid, i);
    add_bare(open, (Box){b.x0, c.y0, c.x0, c.y1}, solid, i);
    add_bare(open, (Box){c.x1, c.y0, b.x1, c.y1}, solid, i);
}

// Whether a mark shows pictures, which take long to load.
static bool pictured(const Draw *d, int depth, int *left)
{
    if (d->kind == IMAGE || d->ink.mask || depth > 8 || --*left < 0) return true;
    if (d->kind == FORM)
        for (const Draw *p = d->child->first; p; p = p->next)
            if (pictured(p, depth + 1, left)) return true;
    return false;
}

typedef struct {
    File *file;
    Box page;
    Zones *open;
    int left, pictures, work;
} Paper;

// Finds the marks of a list that are blended with what lies below them, and where that may be the paper.
static bool find_open(Paper *p, List list, Solids solid, Box around, int depth)
{
    enum { DEEPEST = 8, CALL = 256, MOST_WORK = 1 << 20 };
    for (int i = 0, seen = 0; i < list.n; ++i) {
        const Placed *op = list.v + i;
        const Draw *d = op->draw;
        const Program *form = d->child;
        if ((d->ink.mode == NORMAL || d->ink.mode == MULTIPLY) &&
            (!form || (form->group && form->isolated) || !blended(form, true, 0, &p->left)))
            continue;
        if (d->ink.mode == DIFFERENCE && fine_backdrop(list)) return false;
        for (; seen < i; ++seen) add_solid(&solid, filled(p->file, list.v + seen, p->page));
        const Solids below = solid_below(&solid, op);
        const Box b = intersect(reached(op, p->page), around);
        if (form && d->ink.mode == NORMAL && !form->knockout && depth < DEEPEST && p->work < MOST_WORK) {
            // Its marks may have something opaque below them in the form itself.
            const Matrix m = concat(op->ctm, form->matrix);
            List own = {0};
            const bool placed = matrix_ok(m) && place(&own, form, m, b);
            p->work += placed ? own.n + CALL : MOST_WORK / 4;
            const bool found = placed && find_open(p, own, below, b, depth + 1);
            mem_free(own.v);
            if (placed && !found) return false;
            if (placed) continue;
        }
        int some = 256;
        const bool picture = pictured(d, 0, &some);
        if (picture && ++p->pictures > 1) return false;
        Zones bare = {0};
        add_bare(picture ? &bare : p->open, b, &below, 0);
        if (bare.n) add_zone(p->open, b);
    }
    return true;
}

// To multiply with white paper is the same as to paint on nothing that is laid
// on the paper later. The other modes only need to know that where nothing opaque
// is below them. So all else can go straight onto the paper. False if only the
// compositor should paint: fine strokes, see fine_backdrop(), and marks that may
// have pictures in common, which it loads once.
static bool on_paper(File *file, List list, Box page, Zones *open)
{
    Paper p = {.file = file, .page = page, .open = open, .left = 65536};
    *open = (Zones){0};
    return find_open(&p, list, (Solids){0}, page, 0);
}

// Without the marks that will be painted again as a whole.
static List outside(List list, Box page, const Zones *open, Arena *arena)
{
    Placed *v = take(arena, (size_t)list.n, sizeof *v);
    int n = 0;
    if (!v) return list;
    for (int i = 0; i < list.n; ++i) {
        DrawKind kind = list.v[i].draw->kind;
        bool hidden = false;
        if (kind == FORM || kind == IMAGE) {
            Box b = reached(list.v + i, page);
            for (int k = 0; !hidden && k < open->n; ++k) hidden = !nonempty(b) || contains(open->box[k], b);
        }
        if (!hidden) v[n++] = list.v[i];
    }
    return (List){v, n, n, 0};
}

// The page is a group that begins with nothing. On white paper it is what is seen in the end.
static bool page_sheet(Renderer *r, Frame *im, List list, Arena *arena)
{
    Sheet s = {.white = *im, .black = {.w = im->w, .h = im->h, .data = mem_new((size_t)im->w * im->h, 3)}};
    if (s.black.data) lay_papers(&s, 255);
    const bool ok = s.black.data && paint_sheet(r, &s, list, arena);
    mem_free(s.black.data);
    return ok;
}

// Whether a page has a field that forms repeat, which gets its tone only where all of it is painted at once
static bool has_field(File *file, List list)
{
    const Program *known = NULL;
    int left = 1024;
    for (int i = 0; i < list.n && left > 0; ++i) {
        const Program *p = list.v[i].draw->child;
        if (!p || p == known) continue;
        if (repeated_field(file, list.v + i)) return true;
        known = p;
        --left;
    }
    return false;
}

static bool render_list(Renderer *r, Frame *im, List list, Arena *arena)
{
    list = uncovered(r, im, list);
    // Consecutive triangle shadings share a subpixel surface. When they
    // make up the whole page, keep its alpha until all modes are applied.
    if (list.n && list.v[0].draw->kind == SHADING) {
        int i = 0;
        while (i < list.n && triangle_mesh(r->file, list.v[i].draw)) ++i;
        if (i == list.n) return mesh_layers(r->file, im, list.v, i, true, NULL);
    }
    Box page = {0, 0, im->w, im->h};
    if (transparency_required(list, page)) {
        Zones open;
        bool stack = shader_stack(list), direct = on_paper(r->file, list, page, &open), paper = direct && !open.n;
        double size = 0;
        for (int i = 0; i < open.n; ++i) size += extent(open.box[i]);
        if (direct && !stack && 2 * size <= extent(page) && !(open.n && has_field(r->file, list)) &&
            page_marks(r, im, open.n ? outside(list, page, &open, arena) : list, arena, true, NULL)) {
            bool ok = true;
            for (int i = 0; ok && i < open.n; ++i) ok = transparency_page(r->file, im, list, open.box + i);
            if (ok) return true;
        }
        r->cells = r->copied = 0;
        if (over_group(r, im, list, arena, true) || transparency_page(r->file, im, list, NULL)) return true;
        // Shadings and patterns of them, with paths between them.
        if (mesh_layers(r->file, im, list.v, list.n, true, NULL)) return true;
        if (!paper) return over_group(r, im, list, arena, false) || page_sheet(r, im, list, arena);
        if (!stack) return page_sheet(r, im, list, arena);
    }
    // Both caches are document-local. Repeated viewports and renderings
    // of the same page can reuse them just as successive pages can.
    const Byte *initial = NULL;
#ifndef EMIPDF_NO_CACHE
    initial = backdrop(&r->backdrop, r->pool, im, list);
#endif
    return page_marks(r, im, list, arena, true, initial);
}

static bool pattern_cells(Renderer *, Frame *, const Program *, Matrix);

static bool opaque_cell(const Program *p, int depth, int *budget, bool *nested)
{
    if (depth > 8 || !p->complete || p->rich || p->shading.kind) return false;
    for (const Draw *d = p->first; d; d = d->next) {
        if (--*budget < 0 || (d->kind != FILL && d->kind != STROKE) || d->ink.alpha != 1 || d->ink.mode != NORMAL ||
            d->ink.mask)
            return false;
        if (d->ink.pattern) {
            *nested = true;
            if (!opaque_cell(d->ink.pattern, depth + 1, budget, nested)) return false;
        }
    }
    return true;
}

// Consecutive uses of one opaque pattern in the same default space all
// put the same ink at each covered point. Accumulate their shape and
// opacity first, so repeated uses cannot darken the cell's smoothed edge.
static int repeat_mask(Renderer *r, Frame *im, const Placed *v, int count, int *skip)
{
    const Program *p = v->draw->ink.pattern;
    size_t area = (size_t)im->w * im->h;
    if (count < 2 || area > (1u << 22) || !p->complete || p->rich || p->shading.kind) return 0;
    int n = 0;
    for (; n < count && n < 4096; ++n) {
        const Draw *d = v[n].draw;
        if ((d->kind != FILL && d->kind != STROKE) || d->ink.mode != NORMAL || d->ink.mask || d->ink.pattern != p ||
            memcmp(&v->base, &v[n].base, sizeof(Matrix)))
            break;
    }
    *skip = n;
    bool nested = false;
    int budget = 4096;
    // The short-run winding sweep already integrates a flat cell.
    // A nested texture needs the recursive filter even for two uses.
    if (n < 2 || !opaque_cell(p, 0, &budget, &nested) || (n < 16 && !nested)) return 0;
    if (!nested && repeat_apart(im, v, n)) {
        for (int i = 0; i < n; ++i)
            if (!(v[i].draw->kind == FILL ? pattern_fill(r, im, v[i]) : pattern_stroke(r, im, v[i]))) return -1;
        return n;
    }
    // A rotated rectangle at the tile boundary would be filtered once
    // as ink and again as the tile clip. Keep the joint winding sweep.
    Matrix world = concat(v->base, p->matrix);
    Box rect;
    if (!nested && !axial(world) && p->first && p->first->kind == FILL && path_box(p->first->path, &rect)) {
        Box b = mapped_box(p->first->ctm, rect);
        if (fmin(b.x0 - p->box.x0, p->box.x1 - b.x1) * hypot(world.a, world.b) < 1 ||
            fmin(b.y0 - p->box.y0, p->box.y1 - b.y1) * hypot(world.c, world.d) < 1)
            return 0;
    }
    if (r->copied + 2 * area > (size_t)1 << 30) return 0;
    r->copied += 2 * area;
    Arena arena = {0};
    Draw *draw = take(&arena, n, sizeof *draw);
    Placed *paths = take(&arena, n, sizeof *paths);
    Frame mask = {.w = im->w, .h = im->h, .data = mem_zero(area, 3)};
    Frame tile = {.w = im->w, .h = im->h, .data = mem_new(area, 3)};
    bool ok = draw && paths && mask.data && tile.data;
    Builder center = {0};
    for (int i = 0; ok && i < n; ++i) {
        draw[i] = *v[i].draw;
        draw[i].ink = (Ink){.alpha = draw[i].ink.alpha, .color = {1, 1, 1}};
        paths[i] = v[i];
        paths[i].draw = draw + i;
        // Bound the centerline work for the common opacity mask. Keep
        // stroke widths and dash lengths in the original coordinate space.
        if (draw[i].kind == STROKE && draw[i].pen.width > 0) {
            Matrix m = v[i].ctm;
            double norm = .5 * (hypot(m.a + m.d, m.b - m.c) + hypot(m.a - m.d, m.b + m.c));
            double tol = fmin(1. / 16, draw[i].pen.width * norm / 64);
            if (norm > 0 && tol > 1. / 128)
                ok = flatten(&center, draw[i].path, IDENTITY, tol / norm) && freeze(&center, &arena, &draw[i].path);
        }
    }
    clear_path(&center);
    if (ok && blend_stencils(NULL, &mask, paths, n, NULL) != n) {
        memset(mask.data, 0, 3 * area);
        ok = render_marks(r, &mask, (List){paths, n, n, 0}, &arena, false, NULL);
    }
    if (ok) {
        Builder box = {0};
        Draw fill = {.kind = FILL, .ink = {.alpha = 1, .pattern = v->draw->ink.pattern}};
        Placed cell = {&fill, IDENTITY, v->base, {0, 0, im->w, im->h}};
        ok = rectangle(&box, 0, 0, im->w, im->h);
        fill.path = view_path(&box);
        memcpy(tile.data, im->data, 3 * area);
        if (ok && !tile_fill(r->pool, &tile, &cell)) {
            memcpy(tile.data, im->data, 3 * area);
            ok = !nested && pattern_cells(r, &tile, p, world);
        }
        clear_path(&box);
    }
    for (size_t i = 0; ok && i < area * 3; ++i) {
        unsigned a = mask.data[i];
        im->data[i] = (Byte)((a * tile.data[i] + (255 - a) * im->data[i] + 127) / 255);
    }
    mem_free(tile.data);
    mem_free(mask.data);
    reset(&arena);
    return ok ? n : 0;
}

// Marks that show a shading, and nothing else about them is special. One after
// another, they can share what was loaded for it.
static bool only_shading(const Draw *d)
{
    return !d->clip && !d->ink.mask && d->ink.mode == NORMAL && d->ink.alpha > 0 &&
           (d->kind == SHADING || (d->kind == FILL && d->ink.pattern && d->ink.pattern->shading.kind));
}

// Small pictures stand between the lines of many texts. The marks before one
// that they do not touch can as well be painted after it, all together with
// the next ones. Here they wait for that.
typedef struct {
    Placed *v;
    Box *box;
    int n;
    Album *album;
} Waiting;
enum { WAITING = 1024 };

static bool paint_waiting(Renderer *r, Frame *im, Waiting *w, const Placed *v, int n, bool clear, const Byte *initial)
{
    if (w->n && n <= WAITING - w->n) {
        memcpy(w->v + w->n, v, (size_t)n * sizeof *v);
        v = w->v;
        n += w->n;
    } else if (w->n && !paint_over(r->pool, im, w->v, w->n, false, NULL)) return false;
    w->n = 0;
    return paint_over(r->pool, im, v, n, clear, initial);
}

// A line of text is there on both sides of a picture that stands in it.
static bool touches(const Placed *op, Box a, Box b)
{
    return a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1 &&
           (op->draw->kind != LETTERS || letters_touch(op, b));
}

// Whether the last n marks before a picture could join those that wait.
static bool may_wait(Waiting *w, const Placed *v, int n, const Placed *picture)
{
    if (!matrix_ok(picture->ctm) || n > WAITING - w->n) return false;
    Box b = intersect(picture->bounds, mapped_box(picture->ctm, (Box){0, 0, 1, 1}));
    b = (Box){floor(b.x0) - 1, floor(b.y0) - 1, ceil(b.x1) + 1, ceil(b.y1) + 1};
    for (int i = 0; i < w->n; ++i)
        if (touches(w->v + i, w->box[i], b)) return false;
    if (n && !w->v) {
        w->v = mem_new(WAITING, sizeof *w->v);
        w->box = mem_new(WAITING, sizeof *w->box);
    }
    if (n && (!w->v || !w->box)) return false;
    for (int i = 0; i < n; ++i) {
        Box c;
        const Draw *d = v[i].draw;
        if (d->clip || d->ink.pattern || !(d->kind == LETTERS ? letters_box(v + i, &c) : mark_bounds(v[i], &c)))
            return false;
        c = intersect(c, v[i].bounds);
        c = (Box){floor(c.x0), floor(c.y0), ceil(c.x1), ceil(c.y1)};
        if (touches(v + i, c, b)) return false;
        w->box[w->n + i] = c;
    }
    if (n) memcpy(w->v + w->n, v, (size_t)n * sizeof *v);
    w->n += n;
    return true;
}

static bool render_in_order(Renderer *r, Frame *im, List list, Arena *arena, bool clear, const Byte *initial,
                            Waiting *wait);

// With clear the frame is still to be filled with the paper, or with the
// backdrop that was kept from an earlier drawing.
static bool render_marks(Renderer *r, Frame *im, List list, Arena *arena, bool clear, const Byte *initial)
{
    Waiting wait = {0};
    bool ok = render_in_order(r, im, list, arena, clear, initial, &wait);
    album_drop(wait.album);
    mem_free(wait.v);
    mem_free(wait.box);
    return ok;
}

// A rectangle of a repeated picture.
static bool picture_fill(Renderer *r, Frame *im, const Placed *op)
{
    const Draw *d = op->draw;
    const Program *p = d->ink.pattern;
    Box box, clip;
    if (d->kind != FILL || d->ink.mode != NORMAL || d->ink.mask || p->shading.kind || !p->pattern || !axial(op->ctm) ||
        !path_box(d->path, &box) || !rectangular_clip(op, &clip))
        return false;
    clip = intersect(clip, mapped_box(op->ctm, box));
    return image_repeat(r->file, im, p, concat(op->base, p->matrix), clip, d->ink.alpha);
}

// The end of the marks from a place on that are painted one by one. The next ones have a clip in
// common and go into a layer, which looks after its own pictures.
static int one_by_one(List list, int i)
{
    const Placed *box = NULL;
    while (++i < list.n && (boxed(list.v + i, &box) || !shared_clip(list.v + i, 1, list.n - i, NEAR).clip)) {}
    return i;
}

// Draws the picture at i, together with some behind it if they are alike. Those before end can be
// made ahead of their turn. Returns their number, or 0 on failure.
static int pictures(Renderer *r, Frame *im, List list, int i, int end, Waiting *wait)
{
    if (album_picture(&wait->album, r->file, im, list.v, i, end)) return 1;
    const int left = list.n - i;
    const int n = left >= 4 ? image_run(r->file, im, list.v + i, left, wait->box, wait->n) : 0;
    if (n) return n > 0 ? n : 0;
    return image_layer(r->file, im, list.v + i) || page_layer(r, im, list.v[i]);
}

// A form that is no group, with a picture and nothing else. Others keep what it looks like, for when it comes again.
static bool only_picture(const Draw *d)
{
    const Draw *own = d->child->first;
    return plain(d->ink) && !d->child->group && own && own == d->child->last && own->kind == IMAGE && plain(own->ink);
}

// How many of the next marks the compositor should get together: groups of few marks, marks with a blend mode or a
// soft mask, and some others that lie between two of those.
static int composed_run(Renderer *r, const Placed *ops, int count)
{
    enum { BETWEEN = 1024 };  // points, or as much work
    const Program *known = NULL;
    int end = 0;
    for (int k = 0, left = BETWEEN; k < count && left > 0; ++k) {
        const Draw *d = ops[k].draw;
        int most = MOST_COMPOSED;
        if (d->kind == LETTERS)
            for (const Letters *l = d->letters; l && left > 0; l = l->next) left -= 32 * l->n;
        else if (d->kind == FORM) {
            if (only_picture(d)) break;
            if (d->child != known && (long_form(d->child, &most) || repeated_field(r->file, ops + k))) break;
            known = d->child;
        } else if ((d->kind != FILL && d->kind != STROKE) || d->ink.pattern || d->path.n > 8192) break;
        else if (d->ink.mode == NORMAL && !d->ink.mask) left -= 32 + d->path.n;
        if (d->kind != FORM && d->ink.mode == NORMAL && !d->ink.mask) continue;
        left = BETWEEN;
        end = k + 1;
    }
    return end;
}

// A fill with its outline that goes with the plain marks, as neither of the two needs a painter of its own.
static bool easy_pair(const Placed *op)
{
    Placed part[2];
    return plain_pair(op, part) && !sweep_preferred(part) && !sweep_preferred(part + 1) && !fine_dash(part + 1) &&
           !dotted_stroke(part + 1);
}

// Whether two chains have a clip of the same outline at the same depth, and not the very same clip
static bool alike(const Clip *a, const Clip *b)
{
    if (!a || !b) return false;
    a = clip_up(a, b->depth);
    b = clip_up(b, a->depth);
    for (int up = 0; a != b && up < CLIPS; ++up, a = a->parent, b = b->parent)
        if (a->even == b->even && !memcmp(&a->ctm, &b->ctm, sizeof a->ctm) && same_path(a->path, b->path)) return true;
    return false;
}

// Whether many of these marks mix with what lies below them
static bool often_mixed(const Placed *v, int n)
{
    enum { SOME = 8 };
    int mixed = 0;
    for (int i = 0; i < n; ++i) mixed += v[i].draw->ink.mode != NORMAL || v[i].draw->ink.alpha != 1;
    return SOME * mixed > n;
}

// Whether most marks lie within clips of their own: not within those of the mark before, and at another place than the
// last few, or their edges would add up.
static bool clips_apart(const Placed *v, int n)
{
    enum { LAST = 8 };
    int apart = 0;
    for (int i = 1; i < n; ++i) {
        const Clip *c = v[i].draw->clip, *before = v[i - 1].draw->clip;
        for (int up = 0; c && c != before && up < CLIPS; ++up) c = c->parent;
        bool again = c != NULL;
        for (int k = i - 1; !again && k >= 0 && k >= i - LAST; --k) again = alike(v[i].draw->clip, v[k].draw->clip);
        apart += !again;
    }
    return 2 * apart > n;
}

// Whether the clips of marks have corners in common, as the parts of one area do. Of very many corners a share is
// looked at, chosen by where they lie, so that those in common are in it together.
static bool corners_meet(const Placed *v, int n)
{
    enum { SLOTS = 1 << 16, MOST = 1 << 22, FINE = 64 };  // places in a pixel
    int64_t points = 0;
    for (int i = 0; i < n; ++i) points += v[i].draw->clip ? v[i].draw->clip->path.n : 0;
    uint64_t *seen = points > MOST ? NULL : mem_zero(SLOTS, sizeof *seen);
    if (!seen) return true;
    const uint64_t share = (uint64_t)points / (SLOTS / 2) + 1, prime = UINT64_C(0x9E3779B97F4A7C15);
    int all = 0, met = 0;
    for (int i = 0; i < n; ++i) {
        const Clip *c = v[i].draw->clip;
        if (!c || (i && c == v[i - 1].draw->clip)) continue;
        const Matrix m = concat(v[i].base, c->ctm);
        const Vertex *p = c->path.v;
        for (int k = 0; k < c->path.n; ++k) {
            const Point at = map(m, p[k].p.x, p[k].p.y);
            if (p[k].verb == CONTROL || p[k].verb == CLOSE || (k && p[k].p.x == p->p.x && p[k].p.y == p->p.y)) continue;
            if (!(fabs(at.x) < 1e6 && fabs(at.y) < 1e6)) continue;
            const int x = (int)floor(FINE * at.x + .5), y = (int)floor(FINE * at.y + .5);
            uint64_t h = ((uint64_t)(uint32_t)x << 32 | (uint32_t)y) * prime + 1;
            h = (h ^ h >> 32) * prime;
            if (h % share) continue;
            uint64_t *slot = seen + (h >> 48);
            met += *slot == h;
            *slot = h;
            ++all;
        }
    }
    mem_free(seen);
    return 3 * met > all;
}

// All of these marks, if they lie within one clip that is no upright box, and not far inside.
static Shared one_clip(const Placed *v, int n)
{
    const Clip *c = v->draw->clip;
    for (int i = 1; c && i < n; ++i) c = clip_common(c, v[i].draw->clip);
    for (int i = 0; c && i < n; ++i) c = within(v + i, c, v->base, NEAR) ? c : NULL;
    const Draw all = {.clip = c};
    const Placed cut = {&all, v->base, v->base, v->bounds};
    Box b;
    return (Shared){c && !rectangular_clip(&cut, &b) ? c : NULL, 0, n};
}

static bool render_in_order(Renderer *r, Frame *im, List list, Arena *arena, bool clear, const Byte *initial,
                            Waiting *wait)
{
    int first = initial ? list.prefix : 0, ordinary = 0, large = 0, next_mask = 0, single = 0, alone = 0, composed = 0;
    int vain = 0;   // runs that were too much work for the joint sweep, since the last one that was not
    int known = 0;  // the end of the marks that have been tried from the front
    Chain chain = {.inner = r->nested};
    const Clip *intricate = NULL;
    const Placed *box = NULL;
    for (int i = first; i < list.n;) {
        if (pool_weary(r->pool)) return false;
        int seen = 0;
        Box crowd;
        const int front = i < known ? 0 : front_run(im, list.v, i, list.n, &seen, &crowd);
        if (i >= known) known = i + seen;
        nest_find(&chain, list.v, list.n, i);
        const bool deep = chain.marks && i == chain.begin;
        bool layer = !deep && i >= large && !boxed(list.v + i, &box) && heavy_layer(list.v + i, list.n - i);
        bool skip_clip = layer || i < ordinary || (intricate && list.v[i].draw->clip == intricate);
        const int rest = (chain.marks ? chain.begin : list.n) - i;
        int clipped = front       ? front
                      : deep      ? chain.marks
                      : skip_clip ? 0
                                  : clip_run(list.v + i, rest < r->together ? rest : r->together);
        if (clipped < 0) {
            ordinary = i - clipped;
            clipped = 0;
        }
        // Chains and joint sweeps stop at a mark that they do not know. If that one has a
        // clip in common with those before it, they go into a layer together.
        Shared shared = {0};
        if (i >= large && !front)
            shared = shared_clip(list.v + i, clipped ? clipped : 1, list.n - i, deep ? INT_MAX : NEAR);
        // Within one clip a layer does as well, and a joint sweep of many marks takes longer.
        enum { LONG = 1000 };
        const bool one = clipped > FEW && !deep && !front && i >= large && !shared.clip;
        const Shared all = one ? one_clip(list.v + i, clipped) : (Shared){0};
        if (clipped > LONG && all.clip) shared = all;
        if (shared.clip) clipped = shared.first;
        if (clipped) {
            pool_quiet(r->pool, !clear && !initial && !wait->n && little(list.v + first, i - first));
            bool painted = paint_waiting(r, im, wait, list.v + first, i - first, clear, initial);
            pool_quiet(r->pool, false);
            if (!painted) return false;
            if (list.v[i].draw->kind == SHADING) {
                int n = blend_stencils(r->file, im, list.v + i, list.n - i, NULL);
                if (n) {
                    initial = NULL;
                    clear = false;
                    first = (i += n);
                    continue;
                }
            }
            clear = false;
            initial = NULL;
            first = i;
            if (front) {
                if (front_paint(r->pool, im, list.v + i, front, crowd)) first = (i += front);
                continue;
            }
            if (deep) {
                chain.marks = clipped;
                // A joint sweep is more exact, if it knows them all and they are not too many.
                enum { MOST = 1024 };
                const bool simple = chain.tangled && !r->nested && clipped <= MOST &&
                                    clip_run(list.v + i, clipped) == clipped;
                const int done = simple ? clip_sequence(r->pool, im, list.v + i, clipped, &r->spare, SPARE_WORK) : 2;
                if (done < 0) return false;
                if (done == 1) {
                    chain.marks = 0;
                    first = i = chain.begin += clipped;
                } else if (nest_paint(r->pool, im, list.v, &chain, (Others){paint_others, r})) first = i = chain.begin;
                continue;
            }
            enum { MANY = 8192 };
            const bool mixed = often_mixed(list.v + i, clipped);
            const bool apart = (mixed || clipped > MANY) && clips_apart(list.v + i, clipped);
            // One by one is quicker for very many, and as good unless they are the parts of one area.
            if (apart && clipped > MANY && !corners_meet(list.v + i, clipped)) {
                ordinary = i + clipped;
                continue;
            }
            int done = clipped == 1 ? repeat_run(r->pool, im, list.v + i, 1) : 0;
            const int64_t most = (apart && mixed) || all.clip ? SOME_WORK : SPARE_WORK;
            if (!done) done = clip_sequence(r->pool, im, list.v + i, clipped, &r->spare, most);
            if (done < 0) return false;
            if (done == 1) {
                vain = 0;
                first = (i += clipped);
                continue;
            }
            if (done == 2 && clipped > FEW && !(apart && mixed)) {
                r->together = clipped / 4;
                continue;
            }
            // A form can contain marks that only the ordinary painters know.
            ordinary = i + clipped;
            // It would be too much work for the next marks as well: for twice as many each time.
            if (done == 2) {
                intricate = list.v[i].draw->clip;
                ordinary = clipped > (list.n - i) >> vain ? list.n : i + (clipped << vain);
                if (vain < 16) ++vain;
            }
            continue;
        }
        if (!shared.clip && layer) shared = (Shared){list.v[i].draw->clip, 0, 1};
        if (shared.clip) {
            pool_quiet(r->pool, !clear && !initial && !wait->n && little(list.v + first, i - first));
            bool painted = paint_waiting(r, im, wait, list.v + first, i - first, clear, initial);
            pool_quiet(r->pool, false);
            if (!painted) return false;
            clear = false;
            initial = NULL;
            // If the layer is too much or fails, nothing has been painted, and
            // the marks are cut one after the other.
            if (clip_layer(r, im, list.v + i, shared.end, shared.clip, layer)) i += shared.end;
            else large = i + shared.end;
            first = i;
            continue;
        }
        if (list.v[i].draw->clip && !exchange_clip(r, arena, list.v + i)) return false;
        bool form = list.v[i].draw->kind == FORM && !easy_pair(list.v + i);
        bool batch = list.v[i].draw->kind == BATCH;
        bool points = list.v[i].draw->kind == POINTS;
        bool dotted = dotted_stroke(list.v + i);
        bool image = list.v[i].draw->kind == IMAGE;
        bool shading = list.v[i].draw->kind == SHADING;
        bool dense = sweep_preferred(list.v + i);
        bool pattern = list.v[i].draw->ink.pattern != NULL;
        const Draw *d = list.v[i].draw;
        bool composite = (d->kind == FILL || d->kind == STROKE) && (d->ink.mask || d->ink.mode != NORMAL);
        bool dash = !form && !batch && !points && !image && !shading && !dense && !pattern && !composite && !dotted;
        // Alone under a clip that is too much work for a joint sweep, and that the
        // painters of plain marks do not know.
        const bool cut = (dash || dotted || points || dense) && !boxed(list.v + i, &box);
        if (dash && !cut && !fine_dash(list.v + i)) {
            ++i;
            continue;
        }
        // The first hatch can initialize its own rows in one dispatch.
        bool dash_paper = dash && !cut && clear && !initial && i == first;
        const bool later = image && !pattern && may_wait(wait, list.v + first, i - first, list.v + i);
        if (later) {
            if ((clear || initial) && !paint_over(r->pool, im, list.v + first, 0, clear, initial)) return false;
        } else if (!dash_paper) {
            pool_quiet(r->pool, !clear && !initial && !wait->n && little(list.v + first, i - first));
            bool painted = paint_waiting(r, im, wait, list.v + first, i - first, clear, initial);
            pool_quiet(r->pool, false);
            if (!painted) return false;
        }
        initial = NULL;
        clear = false;
        if (cut) {
            if (!clip_layer(r, im, list.v + i, 1, d->clip, true)) return false;
            first = ++i;
            continue;
        }
        if (shading || pattern) {
            int n = blend_stencils(r->file, im, list.v + i, list.n - i, tile_fill);
            if (n) {
                first = (i += n);
                continue;
            }
            if (d->pattern_glyph) {
                n = pattern_glyphs(r, im, list.v + i, list.n - i);
                if (n <= 0) return false;
                first = (i += n);
                continue;
            }
        }
        if (only_shading(d)) {
            first = i++;
            while (i < list.n && only_shading(list.v[i].draw)) ++i;
            if (!mesh_layers(r->file, im, list.v + first, i - first, false, NULL)) return false;
            first = i;
            continue;
        }
        if (batch) {
            if (!batch_paint(r->pool, im, list.v + i)) return false;
            first = ++i;
            continue;
        }
        if (dotted) {
            first = i++;
            while (i < list.n && dotted_stroke(list.v + i) && boxed(list.v + i, &box)) ++i;
            if (!dotted_layer(r->pool, im, list.v + first, i - first)) return false;
            first = i;
            continue;
        }
        if (points) {
            first = i++;
            while (i < list.n && list.v[i].draw->kind == POINTS && boxed(list.v + i, &box)) ++i;
            if (!points_layer(r->pool, im, list.v + first, i - first)) return false;
            first = i;
            continue;
        }
        if (pattern && (image || (composite && d->ink.mode == NORMAL) ||
                        (!d->ink.pattern->shading.kind && d->ink.pattern->rich))) {
            if (!picture_fill(r, im, list.v + i) && !repeat_box(r->pool, r, pattern_cells, im, list.v + i) &&
                !direct_pattern_fill(r, im, list.v + i) && !page_layer(r, im, list.v[i]))
                return false;
            first = ++i;
            continue;
        }
        if (image) {
            const double before = pool_clock(r->pool);
            if (i >= alone) alone = i < large ? large : one_by_one(list, i);
            const int n = pictures(r, im, list, i, alone, wait);
            if (!n) return false;
            // Whoever reads a huge picture needs that long. It says nothing about our painters.
            const double time = pool_clock(r->pool) - before;
            if (time > .1) pool_excuse(r->pool, time);
            first = (i += n);
            continue;
        }
        if (form || composite) {
            if (i >= composed) composed = i + composed_run(r, list.v + i, rest);
            const int n = composed - i > 1 ? transparency_run(r->file, im, NULL, list.v + i, composed - i) : 0;
            if (n) {
                first = (i += n);
                continue;
            }
        }
        if (form) {
            const Program *p = d->child;
            if (i >= single) {
                int n = blend_run(r->file, im, list.v + i, list.n - i);
                if (n > 0) {
                    first = (i += n);
                    continue;
                }
                single = i - n;
            }
            // Replay ordinary groups in a bounded window. A repeated
            // field needs a filtered graph even when it would fit.
            // What blends nothing can be painted like the page itself, and what is
            // much is painted faster that way. A knockout group needs papers for each mark there.
            int most = MOST_COMPOSED;
            const bool simple = p->group && d->ink.mode == NORMAL && !p->mixes;
            const bool page = !p->knockout && bounded(r, p) && (simple || long_form(p, &most)) &&
                              !repeated_field(r->file, list.v + i);
            if (page && page_layer(r, im, list.v[i])) {
                first = ++i;
                continue;
            }
            // What is drawn again and again is first of all a matter for blend.c, which keeps pictures of it.
            const bool compose = p->group && bounded(r, p);
            if (!(compose && transparency_form(r->file, im, list.v[i])) && !blend_or_not(r, im, list.v + i) &&
                (page || !page_layer(r, im, list.v[i])) &&
                (compose || !transparency_form(r->file, im, list.v[i])))
                return false;
            first = ++i;
            continue;
        }
        if (composite) {
            if (pattern && d->ink.pattern->shading.kind) {
                if (!shade_pattern(r->file, im, list.v + i) && !page_layer(r, im, list.v[i])) return false;
            } else if (!blend_shape(r->file, im, list.v + i) && !page_layer(r, im, list.v[i])) return false;
            first = ++i;
            continue;
        }
        if (pattern) {
            int used = 0, skip = 0;
            if (i >= next_mask) {
                used = repeat_mask(r, im, list.v + i, list.n - i, &skip);
                next_mask = i + skip;
            }
            if (!used) used = repeat_run(r->pool, im, list.v + i, list.n - i);
            if (used < 0) return false;
            if (used) {
                first = (i += used);
                continue;
            }
            bool ok = d->kind == STROKE ? pattern_stroke(r, im, list.v[i]) : pattern_fill(r, im, list.v[i]);
            if (!ok) return false;
            first = ++i;
            continue;
        }
        if (dense) {
            if (!sweep_fill(r->pool, im, list.v + i)) return false;
            first = ++i;
            continue;
        }
        if (shading && triangle_mesh(r->file, d)) {
            // Only layer() knows all kinds of masks.
            first = i++;
            while (i < list.n && !d->ink.mask_options && !list.v[i].draw->ink.mask_options &&
                   triangle_mesh(r->file, list.v[i].draw))
                ++i;
            if (!mesh_layers(r->file, im, list.v + first, i - first, false, NULL) &&
                !(i - first == 1 && page_layer(r, im, list.v[first])))
                return false;
            first = i;
            continue;
        }
        if (shading) {
            if (!shade_layer(r->file, im, list.v + i) && !page_layer(r, im, list.v[i])) return false;
            first = ++i;
            continue;
        }
        first = i++;
        while (i < list.n && fine_dash(list.v + i) && boxed(list.v + i, &box)) ++i;
        if (!dash_paint(r->pool, im, list.v + first, i - first, dash_paper)) return false;
        first = i;
    }
    return paint_waiting(r, im, wait, first ? list.v + first : list.v, list.n - first, clear, initial);
}

typedef struct {
    Frame *im;
    const Frame *cell;
    int x0, y0, cw, ch;
} TileCopyJob;

static bool tile_copy_row(void *arg, int row, int slot)
{
    (void)slot;
    const TileCopyJob *tc = arg;
    const Frame *cell = tc->cell;
    const Byte *src = cell->data + 3 * (size_t)(row % cell->h) * (size_t)cell->w;
    Byte *dst = tc->im->data + 3 * ((size_t)(tc->y0 + row) * (size_t)tc->im->w + (size_t)tc->x0);
    int left = tc->cw;
    while (left > 0) {
        int take_w = left < cell->w ? left : cell->w;
        memcpy(dst, src, 3 * (size_t)take_w);
        dst += 3 * (size_t)take_w;
        left -= take_w;
    }
    return true;
}

static bool uniform_box(const Frame *im, int x0, int y0, int cw, int ch, Byte bg[3])
{
    const Byte *first = im->data + 3 * ((size_t)y0 * (size_t)im->w + (size_t)x0);
    bg[0] = first[0];
    bg[1] = first[1];
    bg[2] = first[2];
    size_t row_bytes = 3 * (size_t)cw;
    for (int x = 1; x < cw; ++x)
        if (first[3 * x] != bg[0] || first[3 * x + 1] != bg[1] || first[3 * x + 2] != bg[2]) return false;
    for (int y = 1; y < ch; ++y)
        if (memcmp(im->data + 3 * ((size_t)(y0 + y) * (size_t)im->w + (size_t)x0), first, row_bytes)) return false;
    return true;
}

static void solid_frame(Frame *im, const Byte rgb[3])
{
    size_t area = (size_t)im->w * im->h;
    if (rgb[0] == rgb[1] && rgb[0] == rgb[2]) memset(im->data, rgb[0], 3 * area);
    else
        for (size_t k = 0; k < area; ++k) memcpy(im->data + 3 * k, rgb, 3);
}

static bool mark_cell_images(Arena *arena, List *list)
{
    for (int k = 0; k < list->n; ++k)
        if (list->v[k].draw->kind == IMAGE) {
            Draw *own = take(arena, 1, sizeof *own);
            if (!own) return false;
            *own = *list->v[k].draw;
            own->cell = true;
            list->v[k].draw = own;
        }
    return true;
}

// Fast exact path for axial rectangular pattern fills that either touch at
// most one upright cell (avoiding full-window copy/shape/sum buffers) or tile
// a large exact integer-period cell on a uniform backdrop at large page sizes.
static bool direct_pattern_fill(Renderer *r, Frame *im, const Placed *op)
{
    const Draw *d = op->draw;
    const Program *p = d->ink.pattern;
    Box fbox, clip;
    if (d->kind != FILL || d->ink.mode != NORMAL || d->ink.alpha != 1 || d->ink.mask || !p || !p->complete ||
        !p->pattern || p->shading.kind || !(p->dx > 0 && p->dy > 0) || !axial(op->ctm) || !matrix_ok(op->ctm) ||
        !path_box(d->path, &fbox) || !rectangular_clip(op, &clip))
        return false;
    clip = intersect(intersect(clip, mapped_box(op->ctm, fbox)), (Box){0, 0, im->w, im->h});
    if (!nonempty(clip)) return true;
    Matrix world = concat(op->base, p->matrix), back;
    if (!axial(world) || !matrix_ok(world) || !invert(world, &back) || p->mixes) return false;
    Box seen = mapped_box(back, clip);
    double i0 = ceil((seen.x0 - p->box.x1) / p->dx), i1 = floor((seen.x1 - p->box.x0) / p->dx);
    double j0 = ceil((seen.y0 - p->box.y1) / p->dy), j1 = floor((seen.y1 - p->box.y0) / p->dy);
    if (!(fabs(i0) < 0x1p52 && fabs(j0) < 0x1p52)) return false;
    if (i0 > i1 || j0 > j1) return true;
    bool whole = clip.x0 == floor(clip.x0) && clip.y0 == floor(clip.y0) && clip.x1 == floor(clip.x1) &&
                 clip.y1 == floor(clip.y1);
    if (i0 == i1 && j0 == j1) {
        Matrix m = concat(world, (Matrix){1, 0, 0, 1, i0 * p->dx, j0 * p->dy});
        Box b = intersect(clip, mapped_box(m, p->box));
        if (!nonempty(b)) return true;
        if (r->cells + 1 > 1 << 16) return false;
        List list = {0};
        Arena arena = {0};
        bool ok = place(&list, p, m, b);
        if (ok && (whole || (list.n <= 1 && (list.n == 0 || list.v[0].draw->kind != FORM)))) {
            ++r->cells;
            ok = mark_cell_images(&arena, &list) && render_marks(r, im, list, &arena, false, NULL);
            mem_free(list.v);
            reset(&arena);
            return ok;
        }
        mem_free(list.v);
        reset(&arena);
        return false;
    }
    if (!whole || (size_t)im->w * (size_t)im->h <= (1u << 20)) return false;
    if (p->box.x1 - p->box.x0 > p->dx * (1 + 1e-7) || p->box.y1 - p->box.y0 > p->dy * (1 + 1e-7)) return false;
    double dx = fabs(world.a) * p->dx + fabs(world.c) * p->dy;
    double dy = fabs(world.b) * p->dx + fabs(world.d) * p->dy;
    if (!(dx >= 128 && dy >= 128 && dx <= (double)(1u << 22) && dy <= (double)(1u << 22) &&
          fabs(dx - round(dx)) <= 1e-6 && fabs(dy - round(dy)) <= 1e-6))
        return false;
    int nx = (int)round(dx), ny = (int)round(dy);
    int x0 = (int)clip.x0, y0 = (int)clip.y0, cw = (int)clip.x1 - x0, ch = (int)clip.y1 - y0;
    size_t cell_px = (size_t)nx * (size_t)ny;
    if (!cell_px || cell_px > (1u << 22) || (size_t)cw * (size_t)ch < 2 * cell_px) return false;
    Byte bg[3];
    if (!uniform_box(im, x0, y0, cw, ch, bg)) return false;
    Matrix shifted = concat((Matrix){1, 0, 0, 1, -x0, -y0}, world), sback;
    if (!invert(shifted, &sback)) return false;
    Box cseen = mapped_box(sback, (Box){0, 0, nx, ny});
    double ci0 = ceil((cseen.x0 - p->box.x1) / p->dx), ci1 = floor((cseen.x1 - p->box.x0) / p->dx);
    double cj0 = ceil((cseen.y0 - p->box.y1) / p->dy), cj1 = floor((cseen.y1 - p->box.y0) / p->dy);
    if (!(fabs(ci0) < 0x1p52 && fabs(cj0) < 0x1p52 && ci0 <= ci1 && cj0 <= cj1 && ci1 - ci0 <= 3 && cj1 - cj0 <= 3) ||
        r->cells + (int)((ci1 - ci0 + 1) * (cj1 - cj0 + 1)) > 1 << 16)
        return false;
    Frame cell = {.w = nx, .h = ny, .data = mem_new(cell_px, 3)};
    if (!cell.data) return false;
    solid_frame(&cell, bg);
    bool ok = true;
    for (double j = cj0; ok && j <= cj1; ++j)
        for (double i = ci0; ok && i <= ci1; ++i) {
            Matrix m = concat(shifted, (Matrix){1, 0, 0, 1, i * p->dx, j * p->dy});
            Box b = intersect(mapped_box(m, p->box), (Box){0, 0, nx, ny});
            if (!nonempty(b)) continue;
            ++r->cells;
            List list = {0};
            Arena arena = {0};
            ok = place(&list, p, m, b) && mark_cell_images(&arena, &list) &&
                 render_marks(r, &cell, list, &arena, false, NULL);
            mem_free(list.v);
            reset(&arena);
        }
    if (ok) {
        TileCopyJob tc = {im, &cell, x0, y0, cw, ch};
        ok = parallel(r->pool, ch, tile_copy_row, &tc);
    }
    mem_free(cell.data);
    return ok;
}

// Cells that need nothing but their box as a clip, or not even that, are marks like others, one after the other.
// The last argument says from which to which.
static bool cells_in_turn(Renderer *r, Frame *im, const Program *p, Matrix world, bool cut, Box cells)
{
    enum { MANY = 1 << 16 };
    const Box page = {0, 0, im->w, im->h};
    List list = {0};
    Arena arena = {0};
    bool ok = true;
    for (double j = cells.y0; ok && j <= cells.y1; ++j)
        for (double i = cells.x0; ok && i <= cells.x1; ++i) {
            const Matrix m = concat(world, (Matrix){1, 0, 0, 1, i * p->dx, j * p->dy});
            const Box b = cut ? intersect(mapped_box(m, p->box), page) : page;
            const bool last = i == cells.x1 && j == cells.y1;
            // Nested patterns multiply.
            ok = !nonempty(b) || (++r->cells <= 1 << 16 && place(&list, p, m, b));
            if (!ok || (!last && list.n < MANY)) continue;
            ok = mark_cell_images(&arena, &list) &&
                 render_marks(r, im, uncovered(r, im, list), &arena, false, NULL);
            list.n = list.prefix = 0;
            reset(&arena);
        }
    mem_free(list.v);
    reset(&arena);
    return ok;
}

// Draw the cells of a pattern one after the other over what is in the frame.
// Cells that do not overlap are added up, each against the same backdrop:
// then no seam shows where two of them share a pixel.
static bool pattern_cells(Renderer *r, Frame *im, const Program *p, Matrix world)
{
    enum { MAX_CELLS = 4096 };
    Matrix back;
    if (!p->complete || !p->pattern || !matrix_ok(world) || !invert(world, &back)) return false;
    Box seen = mapped_box(back, (Box){0, 0, im->w, im->h});
    double i0 = ceil((seen.x0 - p->box.x1) / p->dx), i1 = floor((seen.x1 - p->box.x0) / p->dx);
    double j0 = ceil((seen.y0 - p->box.y1) / p->dy), j1 = floor((seen.y1 - p->box.y0) / p->dy);
    if (!(fabs(i0) < 0x1p52 && fabs(j0) < 0x1p52)) return false;
    if (i0 > i1 || j0 > j1) return true;
    if (image_repeat(r->file, im, p, world, (Box){0, 0, im->w, im->h}, 1) ||
        repeat_picture(r->pool, r, pattern_cells, im, p, world))
        return true;
    const bool narrow = p->box.x1 - p->box.x0 <= p->dx && p->box.y1 - p->box.y0 <= p->dy;
    const bool apart = p->box.x1 - p->box.x0 <= p->dx * (1 + 1e-6) && p->box.y1 - p->box.y0 <= p->dy * (1 + 1e-6);
    const bool upright = axial(world);
    bool ok = true;
    if (narrow && contains(p->box, seen)) return cells_in_turn(r, im, p, world, false, (Box){0, 0, 0, 0});
    if (upright && (!apart || (i0 == i1 && j0 == j1)))
        return (i1 - i0 + 1) * (j1 - j0 + 1) <= 1 << 16 && cells_in_turn(r, im, p, world, true, (Box){i0, j0, i1, j1});
    if (!(i1 - i0 < MAX_CELLS && j1 - j0 < MAX_CELLS && (i1 - i0 + 1) * (j1 - j0 + 1) <= MAX_CELLS)) return false;
    size_t size = 3 * (size_t)im->w * im->h;
    float *sum = apart ? mem_zero(size, sizeof *sum) : NULL;
    if (apart && !sum) return false;
    Builder outline = {0};
    ok = rectangle(&outline, p->box.x0, p->box.y0, p->box.x1 - p->box.x0, p->box.y1 - p->box.y0);
    for (double j = j0; ok && j <= j1; ++j)
        for (double i = i0; ok && i <= i1; ++i) {
            Matrix m = concat(world, (Matrix){1, 0, 0, 1, i * p->dx, j * p->dy});
            Box b = intersect(mapped_box(m, p->box), (Box){0, 0, im->w, im->h});
            if (!nonempty(b)) continue;
            // Nested patterns multiply.
            if (++r->cells > 1 << 16) {
                ok = false;
                break;
            }
            int x0 = (int)floor(b.x0), y0 = (int)floor(b.y0), w = (int)ceil(b.x1) - x0, h = (int)ceil(b.y1) - y0;
            Matrix near = concat((Matrix){1, 0, 0, 1, -x0, -y0}, m);
            Frame cell = {.w = w, .h = h, .data = mem_new((size_t)w * h, 3)}, cover = {.w = w, .h = h};
            Arena arena = {0};
            List list = {0};
            ok = cell.data != NULL;
            for (int y = 0; ok && y < h; ++y)
                memcpy(cell.data + 3 * (size_t)y * w, im->data + 3 * ((size_t)(y + y0) * im->w + x0), 3 * (size_t)w);
            Box window = {0, 0, w, h};
            ok = ok && place(&list, p, near, upright ? intersect(window, mapped_box(near, p->box)) : window);
            for (int k = 0; ok && upright && k < list.n; ++k)
                if (list.v[k].draw->kind == IMAGE) {
                    Draw *own = take(&arena, 1, sizeof *own);
                    ok = own != NULL;
                    if (!ok) break;
                    *own = *list.v[k].draw;
                    own->cell = true;
                    list.v[k].draw = own;
                }
            ok = ok && render_marks(r, &cell, list, &arena, false, NULL);
            if (ok && !upright) {
                Draw d = {.kind = FILL,
                          .ctm = IDENTITY,
                          .path = view_path(&outline),
                          .ink = {.color = {1, 1, 1}, .alpha = 1}};
                Placed op = {&d, near, near, window};
                cover.data = mem_zero((size_t)w * h, 3);
                ok = cover.data && paint_over(r->pool, &cover, &op, 1, false, NULL);
            }
            for (int y = 0; ok && y < h; ++y) {
                Byte *q = im->data + 3 * ((size_t)(y + y0) * im->w + x0);
                const Byte *c = cell.data + 3 * (size_t)y * w, *k = cover.data ? cover.data + 3 * (size_t)y * w : NULL;
                float *s = sum ? sum + (q - im->data) : NULL;
                for (int x = 0; x < 3 * w; ++x) {
                    float v = (float)(c[x] - q[x]) * (k ? k[x] / 255.f : 1);
                    if (s) s[x] += v;
                    else q[x] = (Byte)(q[x] + v + .5f);
                }
            }
            reset(&arena);
            mem_free(list.v);
            mem_free(cell.data);
            mem_free(cover.data);
        }
    for (size_t i = 0; ok && sum && i < size; ++i)
        if (sum[i] != 0) im->data[i] = (Byte)fmaxf(0, fminf(255, im->data[i] + sum[i] + .5f));
    clear_path(&outline);
    mem_free(sum);
    return ok;
}

// ---- Layers --------------------------------------------------------------
// Groups, soft masks and blend modes, and what shows through an outline: whatever is seen only in
// part or changes what lies below it is painted like a page of its own first, see layer.h.

// The marks of a plain form with what the form is drawn with. The parser has made groups of the
// fills with outlines.
static bool hand_down(List *list, const Placed *op, Arena *arena)
{
    const Draw *form = op->draw;
    Ink from = form->ink;
    from.mask_ctm = concat(op->base, from.mask_ctm);
    Draw *own = take(arena, (size_t)list->n + 1, sizeof *own);
    for (int i = 0; own && i < list->n; ++i) {
        Draw *q = own + i;
        Ink ink = from;
        Matrix back;
        *q = *list->v[i].draw;
        if (q->kind == POINTS || q->kind == BATCH || (from.mask && !invert(list->v[i].base, &back))) return false;
        if (from.mask) ink.mask_ctm = concat(back, from.mask_ctm);
        const double stroke = form->child->glyph ? ink.alpha : form->stroke_alpha;
        inherit_ink(&q->ink, &q->stroke_alpha, q->kind == STROKE, &ink, stroke);
        if (q->kind == FORM && own_opacities(q->child)) {
            Program *pair = take(arena, 1, sizeof *pair);
            if (!pair) return false;
            *pair = *q->child;
            pair->first = pair->last = NULL;
            for (const Draw *part = q->child->first; part; part = part->next) {
                Draw *d = take(arena, 1, sizeof *d);
                if (!d) return false;
                *d = *part;
                d->next = NULL;
                const Ink opacity = {.alpha = form->ink.alpha};
                inherit_ink(&d->ink, &d->stroke_alpha, d->kind == STROKE, &opacity, form->stroke_alpha);
                if (pair->last) pair->last->next = d;
                else pair->first = d;
                pair->last = d;
            }
            q->child = pair;
        }
        list->v[i].draw = q;
    }
    return own != NULL;
}

// The clips of a mark within others, moved into the space of another program.
static bool clip_onto(Arena *arena, const Clip *around, const Clip **clip, Matrix move)
{
    enum { MOST = 256 };
    const Clip *chain[MOST];
    int n = 0;
    for (const Clip *c = *clip; c; c = c->parent) {
        if (n == MOST) return false;
        chain[n++] = c;
    }
    while (n--) {
        Clip *own = take(arena, 1, sizeof *own);
        if (!own) return false;
        *own = clip_within(around, chain[n]->path, concat(move, chain[n]->ctm), chain[n]->even);
        around = own;
    }
    *clip = around;
    return true;
}

// The marks of a plain form as marks of the program around it: with the state, the clips and the box of the form.
static bool unfold(const Placed *op, List *list, Arena *arena)
{
    const Program *form = op->draw->child;
    const Matrix m = concat(op->ctm, form->matrix);
    const Box b = form->box;
    Box seen;
    if (!form->complete || !matrix_ok(m)) return false;
    const bool cut = !rectangular_clip(op, &seen) || !axial(m);
    if (axial(m)) seen = intersect(seen, clip_area(m, b));
    if (!nonempty(seen)) return true;
    if (!place_whole(list, form, m, seen) || !hand_down(list, op, arena)) return false;
    Vertex *v = cut ? take(arena, 4, sizeof *v) : NULL;
    if (!v) return !cut;
    v[0] = (Vertex){{b.x0, b.y0}, MOVE};
    v[1] = (Vertex){{b.x1, b.y0}, LINE};
    v[2] = (Vertex){{b.x1, b.y1}, LINE};
    v[3] = (Vertex){{b.x0, b.y1}, LINE};
    const Clip *around = NULL;
    for (int i = 0; i < list->n; ++i) {
        const Placed *at = list->v + i;
        if (!i || memcmp(&at->base, &at[-1].base, sizeof at->base)) {
            Clip *frame = take(arena, 1, sizeof *frame);
            Matrix back;
            around = op->draw->clip;
            if (!frame || !invert(at->base, &back) || !clip_onto(arena, NULL, &around, concat(back, op->base)))
                return false;
            *frame = clip_within(around, (Path){v, 4}, concat(back, m), false);
            around = frame;
        }
        Draw *d = take(arena, 1, sizeof *d);
        if (!d) return false;
        *d = *at->draw;
        if (!clip_onto(arena, around, &d->clip, IDENTITY)) return false;
        list->v[i].draw = d;
    }
    return true;
}

static void forget_kept(Renderer *r)
{
    memset(r->bared, 0, sizeof r->bared);
    r->bares = 0;
    reset(&r->kept);
}

// A copy of a mark without blend modes and, if only its shape counts, without opacity and masks.
static bool bare(Renderer *r, Draw *d, bool shape);
static Program *bare_program(Renderer *r, Program *p, bool shape)
{
    enum { MOST = 1 << 20 };
    Bared **at = r->bared + (uintptr_t)p / _Alignof(Program) % BARED;
    for (const Bared *b = *at; b; b = b->next)
        if (b->from == p && b->shape == shape) return b->to;
    Program *own = take(&r->kept, 1, sizeof *own);
    Bared *known = take(&r->kept, 1, sizeof *known);
    if (!own || !known || !letters_apart(r->marks, p, true)) return NULL;
    *own = *p;
    own->first = own->last = NULL;
    own->blends = own->mingles = own->mixes = false;
    own->knockout &= !shape;
    for (const Draw *d = p->first; d; d = d->next) {
        Draw *q = ++r->bares > MOST ? NULL : take(&r->kept, 1, sizeof *q);
        if (!q) return NULL;
        *q = *d;
        if (!bare(r, q, shape)) return NULL;
        if (own->last) own->last->next = q;
        else own->first = q;
        own->last = q;
    }
    *known = (Bared){*at, p, own, shape};
    *at = known;
    return own;
}
static bool bare(Renderer *r, Draw *d, bool shape)
{
    static const Byte light = 255;
    static const Samples white = {.raw = {&light, 1}, .stride = 1, .w = 1, .h = 1, .n = 1, .bits = 8, .decode = {0, 1}};
    d->next = NULL;
    d->ink.mode = NORMAL;
    // The mask that belongs to a picture is no part of its shape, but a stencil is all of that.
    if (shape && d->kind == IMAGE && !d->samples &&
        (picture_masked(r->file, d->resource) ||
         (!field(d->resource, "Mask").kind && !word(get(r->file, d->resource, "ImageMask"), "true"))))
        d->samples = &white;
    if (shape) {
        d->ink.alpha = d->stroke_alpha = 1;
        d->ink.mask = NULL;
        d->ink.mask_options = NULL;
    }
    Program *form = d->child, *p = d->ink.pattern;
    if (form && (shape || form->mixes)) d->child = bare_program(r, form, shape);
    if (p && !p->shading.kind && (shape || p->mixes)) d->ink.pattern = bare_program(r, p, shape);
    return !form == !d->child && !p == !d->ink.pattern;
}

static bool sheet_new(Sheet *s, int w, int h, bool both)
{
    const size_t area = (size_t)w * h;
    *s = (Sheet){{.w = w, .h = h, .data = mem_new(area, 3)}, {.w = w, .h = h, .data = both ? mem_new(area, 3) : NULL}};
    return s->white.data && (!both || s->black.data);
}
static void sheet_drop(Sheet *s)
{
    mem_free(s->white.data);
    mem_free(s->black.data);
    s->white.data = s->black.data = NULL;
}
static void lay_papers(Sheet *s, Byte paper)
{
    const size_t size = 3 * (size_t)s->white.w * s->white.h;
    memset(s->white.data, paper, size);
    if (s->black.data) memset(s->black.data, 0, size);
}

// Not all painters know letters that are one mark together. Any other clip than a box and a program
// that is drawn as a whole need one for each.
static bool letters_stay(List list, bool alone)
{
    Box b;
    for (int i = 0; i < list.n; ++i)
        if (list.v[i].draw->kind == LETTERS && (!alone || !rectangular_clip(list.v + i, &b))) return false;
    return true;
}

// Marks that are blended with what lies below them, or within themselves.
static bool mixes(const Draw *d)
{ return d->ink.mode != NORMAL || (d->child && d->child->mixes) || (d->ink.pattern && d->ink.pattern->mixes); }

// Marks that only cover what lies below them are painted on both papers like on a page.
static bool cover_sheet(Renderer *r, Sheet *s, List list, Arena *arena)
{
    List again = list;
    if (s->black.data) {
        // Some painters change the list that they get.
        again.v = take(arena, (size_t)list.n + 1, sizeof *again.v);
        if (!again.v) return false;
        memcpy(again.v, list.v, (size_t)list.n * sizeof *list.v);
    }
    return page_marks(r, &s->white, list, arena, false, NULL) &&
           (!s->black.data || page_marks(r, &s->black, again, arena, false, NULL));
}

static bool layer(Renderer *r, Sheet *below, Placed op);

// Whether this is an isolated group that draws the marks in it very often.
static bool crowded_group(const Draw *d)
{
    const Program *p = d->child;
    return d->kind == FORM && d->ink.mode == NORMAL && p->isolated && !p->knockout && p->drawn > 1024 &&
           p->drawn > 4. * p->draws;
}

// An isolated group covers what lies below it like any other mark, but it would be painted twice for the two
// papers, and what is in it four times. Only the painter that keeps what is drawn there again and again is asked
// for both. Returns how many groups are done.
static int paint_kept_groups(Renderer *r, Sheet *s, const Placed *v, int count)
{
    const bool both = s->black.data != NULL;
    int n = 0;
    while (n < count && crowded_group(v[n].draw)) ++n;
    if (!n) return 0;
    const int run = blend_run(r->file, &s->white, v, n);
    if (run > 0) return !both || blend_run(r->file, &s->black, v, run) == run ? run : -1;
    const Box b = reached(v, (Box){0, 0, s->white.w, s->white.h});
    if (!nonempty(b)) return 1;
    Layer before = {.below = *s, .x0 = (int)b.x0, .y0 = (int)b.y0, .alpha = 1, .copied = true};
    bool ok = sheet_new(&before.marks, (int)(b.x1 - b.x0), (int)(b.y1 - b.y0), both) && layer_copy(r->pool, &before);
    if (ok && !(both ? blend_pair(r->file, &s->white, &s->black, v) : blend_form(r->file, &s->white, v))) {
        // It can have painted some of the marks. Then they go again.
        layer_put(r->pool, &before);
        ok = false;
    }
    sheet_drop(&before.marks);
    return ok;
}

// What the first mark hides does not matter, and black paper is of no use any more if that is all of the sheet.
static bool paint_sheet(Renderer *r, Sheet *s, List list, Arena *arena)
{
    int points = 1 << 16;
    list = uncovered(r, &s->white, list);
    if (s->black.data && list.n && hides_all(r->file, &s->white, list.v, &points)) {
        mem_free(s->black.data);
        s->black.data = NULL;
    }
    if (!s->black.data) return cover_sheet(r, s, list, arena);
    for (int i = 0, end; i < list.n; i = end) {
        const int kept = paint_kept_groups(r, s, list.v + i, list.n - i);
        end = i + kept;
        if (kept < 0) return false;
        if (kept) continue;
        while (end < list.n && !mixes(list.v[end].draw) && (end == i || !crowded_group(list.v[end].draw))) ++end;
        const List some = {list.v + i, end - i, end - i, 0};
        if (some.n) {
            if (!cover_sheet(r, s, some, arena)) return false;
            continue;
        }
        const int run = composed_run(r, list.v + i, list.n - i),
                  done = run ? transparency_run(r->file, &s->white, &s->black, list.v + i, run) : 0;
        if (!done && !layer(r, s, list.v[i])) return false;
        end = i + (done ? done : 1);
    }
    return true;
}

// A mark of a knockout group on what the group began with. It takes the place of those before it.
static bool knock(Renderer *r, const Layer *l, const Placed *op, Arena *arena)
{
    const Frame *im = &l->marks.white;
    const Box b = reached(op, (Box){0, 0, im->w, im->h});
    if (!nonempty(b)) return true;
    const int w = (int)(b.x1 - b.x0), h = (int)(b.y1 - b.y0);
    const size_t area = (size_t)w * h;
    if ((r->copied += 2 * area) > (size_t)1 << 30) return false;
    const Matrix shift = {1, 0, 0, 1, -b.x0, -b.y0};
    Placed at = {op->draw, concat(shift, op->ctm), concat(shift, op->base),
                 intersect(mapped_box(shift, op->bounds), (Box){0, 0, w, h})};
    Knockout k = {.group = l->marks,
                  .ground = l->copied ? &l->below : NULL,
                  .x0 = (int)b.x0,
                  .y0 = (int)b.y0,
                  .left = l->x0 + (int)b.x0,
                  .top = l->y0 + (int)b.y0};
    Sheet shape = {0};
    Draw *outline = take(&r->kept, 1, sizeof *outline);
    float *cover = mem_new(area, sizeof *cover);
    bool ok = outline && cover && sheet_new(&k.mark, w, h, l->marks.black.data != NULL);
    if (ok) {
        *outline = *op->draw;
        // With AIS the alpha and soft mask contribute to the shape
        // that replaces earlier marks, as well as to the paint itself.
        ok = bare(r, outline, !op->draw->shaped);
        if (!k.ground) lay_papers(&k.mark, 255);
        else ok = layer_copy(r->pool, &(Layer){.below = l->below, .marks = k.mark, .x0 = k.left, .y0 = k.top}) && ok;
    }
    ok = ok && paint_sheet(r, &k.mark, (List){&at, 1, 1, 0}, arena) && sheet_new(&shape, w, h, true);
    if (ok) {
        lay_papers(&shape, 255);
        at.draw = outline;
        ok = paint_sheet(r, &shape, (List){&at, 1, 1, 0}, arena);
    }
    if (ok && !shape.black.data)
        for (size_t i = 0; i < area; ++i) cover[i] = 1;
    else ok = ok && layer_shape(r->pool, &shape, cover);
    k.shape = cover;
    ok = ok && layer_knock(r->pool, &k);
    sheet_drop(&shape);
    sheet_drop(&k.mark);
    mem_free(cover);
    return ok;
}

// The marks of a knockout group (ISO 32000-1, 11.4.6). Those that hide what lies below them anyway are
// painted as ever.
static bool knock_out(Renderer *r, Layer *l, List list, Arena *arena)
{
    bool ok = true;
    for (int i = 0, end; ok && i < list.n; i = end) {
        for (end = i; end < list.n && mark_hides(r->file, list.v[end].draw); ++end) {}
        const List some = {list.v + i, end - i, end - i, 0};
        const Placed *op = list.v + end;
        if (some.n) ok = cover_sheet(r, &l->marks, some, arena);
        else if (op->draw->kind == FORM && !op->draw->child->group && !op->draw->shaped) {
            List marks = {0};
            ok = unfold(op, &marks, arena) && knock_out(r, l, marks, arena);
            mem_free(marks.v);
        } else ok = knock(r, l, op, arena);
        end += !some.n;
    }
    return ok;
}

// A pattern all over a window.
static bool paint_pattern(Renderer *r, Frame *im, const Placed *op)
{
    const Program *p = op->draw->ink.pattern;
    const Box window = {0, 0, im->w, im->h};
    if (p->rich) return pattern_cells(r, im, p, concat(op->base, p->matrix));
    Builder path = {0};
    bool ok = rectangle(&path, 0, 0, im->w, im->h);
    Draw fill = {.kind = FILL, .ctm = IDENTITY, .path = view_path(&path), .ink = op->draw->ink};
    fill.ink.alpha = 1;
    fill.ink.mode = NORMAL;
    fill.ink.mask = NULL;
    fill.ink.mask_options = NULL;
    const Placed whole = {&fill, IDENTITY, op->base, window};
    ok = ok && (p->shading.kind ? shade_pattern(r->file, im, &whole) : tile_fill(r->pool, im, &whole));
    clear_path(&path);
    return ok;
}

// What a layer holds, at full strength: the marks of a group, a pattern, or one mark. With framed
// the box of the form has cut them.
static bool paint_contents(Renderer *r, Layer *l, Sheet *s, const Placed *op, Matrix inside, bool *framed, Arena *arena)
{
    const Draw *d = op->draw;
    if (d->kind == FORM) {
        const Program *form = d->child;
        const Draw all = {.kind = FORM, .ctm = d->ctm, .child = d->child, .ink = {.alpha = 1}, .stroke_alpha = 1};
        const Placed group = {&all, op->ctm, op->base, op->bounds};
        // On one paper, marks that only cover what lies below them are painted like those of the page. To keep pictures
        // of them takes a hundred times as long where some are large. But fields of colour have to be averaged.
        const bool simple = !s->black.data && !form->mixes && bounded(r, form) && !repeated_field(r->file, &group);
        const int kept = !simple && crowded_group(&all) ? paint_kept_groups(r, s, &group, 1) : 0;
        *framed = kept > 0;
        if (kept) return kept > 0;
        List list = {0};
        // What a form is drawn with belongs to a group in it as a whole.
        const bool whole = form->knockout || !form->group;
        bool ok = (whole ? place_whole : place)(&list, form, inside, op->bounds);
        if (ok && !letters_stay(list, !whole)) {
            list.n = list.prefix = 0;
            ok = letters_apart(r->marks, d->child, true) &&
                 (whole ? place_whole : place)(&list, form, inside, op->bounds);
        }
        ok = ok && (form->group || hand_down(&list, op, arena)) &&
             (form->knockout ? knock_out(r, l, list, arena) : paint_sheet(r, s, list, arena));
        mem_free(list.v);
        return ok;
    }
    if (d->ink.pattern)
        return (!s->black.data || (!d->ink.pattern->mingles && paint_pattern(r, &s->black, op))) &&
               paint_pattern(r, &s->white, op);
    Draw mark = *d;
    mark.next = NULL;
    mark.ink = (Ink){.color = d->ink.color, .alpha = 1};
    Placed at = *op;
    at.draw = &mark;
    return cover_sheet(r, s, (List){&at, 1, 1, 0}, arena);
}

// How much of a layer its outline leaves: that of a mark, or the box of a form within its clips. With
// framed that box has already cut the marks.
static bool outlined(Renderer *r, const Placed *op, Matrix inside, bool framed, int w, int h, float *cover,
                     Arena *arena)
{
    const Program *form = op->draw->kind == FORM ? op->draw->child : NULL;
    Sheet s;
    Builder path = {0};
    Draw mark = *op->draw;
    mark.next = NULL;
    mark.ink = (Ink){.color = {1, 1, 1}, .alpha = 1};
    Placed at = *op;
    at.draw = &mark;
    bool ok = sheet_new(&s, w, h, false);
    if (ok && form) {
        const Box b = framed ? (Box){0, 0, w, h} : form->box;
        ok = rectangle(&path, b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
        mark.kind = FILL;
        mark.even = false;
        mark.path = view_path(&path);
        at.ctm = framed ? IDENTITY : inside;
    }
    if (ok) lay_papers(&s, 0);
    ok = ok && render_marks(r, &s.white, (List){&at, 1, 1, 0}, arena, false, NULL) && layer_shape(r->pool, &s, cover);
    clear_path(&path);
    sheet_drop(&s);
    return ok;
}

// What a soft mask lets through of a layer (11.5). blend.c reads the usual ones. The group of any other is
// drawn like others: on the colour that /BC gives, or on both papers to find its opacity.
static bool mask_light(Renderer *r, const Ink *ink, Matrix base, int w, int h, float *cover)
{
    const Obj o = ink->mask_options ? *ink->mask_options : (Obj){0};
    const bool alpha = name(get(r->file, o, "S"), "Alpha");
    float lut[256];
    Sheet s;
    bool ok = sheet_new(&s, w, h, false);
    if (ok) lay_papers(&s, 0);
    if (ok && !blend_mask(r->file, &s.white, *ink, base, lut)) {
        Program alone = *ink->mask;
        alone.isolated = true;
        const Draw group = {
            .kind = FORM, .ctm = ink->mask_ctm, .child = &alone, .ink = {.alpha = 1}, .stroke_alpha = 1};
        const Placed op = {&group, concat(base, ink->mask_ctm), base, {0, 0, w, h}};
        double v[3];
        mask_paper(r->file, *ink, v);
        if (!alpha) solid_frame(&s.white, (Byte[]){channel(v[0]), channel(v[1]), channel(v[2])});
        else {
            sheet_drop(&s);
            ok = sheet_new(&s, w, h, true);
            if (ok) lay_papers(&s, 255);
        }
        ok = ok && mask_table(r->file, get(r->file, o, "TR"), lut) && layer(r, &s, op);
    }
    ok = ok && layer_light(r->pool, &s, alpha, lut, cover);
    sheet_drop(&s);
    return ok;
}

// The pixels that a mark or a group can change.
static bool layer_window(const Frame *im, const Placed *op, Matrix inside, Box *window)
{
    const Draw *d = op->draw;
    const Program *form = d->kind == FORM ? d->child : NULL;
    Box box = op->bounds;
    if (form) box = intersect(box, clip_area(inside, form->box));
    else if ((d->kind == FILL || d->kind == STROKE) && !mark_bounds(*op, &box)) return false;
    else if (d->kind == LETTERS && !letters_box(op, &box)) return false;
    for (const Clip *c = d->clip; c; c = c->parent) {
        Matrix m = concat(op->base, c->ctm);
        if (matrix_ok(m)) box = intersect(box, touched(outline_box(c->path, m)));
    }
    Box marks = box;
    if (d->kind == IMAGE) marks = mapped_box(op->ctm, (Box){0, 0, 1, 1});
    if (form && nonempty(box)) {
        // Often there is far less in a form than its box has room for.
        Box all = {INFINITY, INFINITY, -INFINITY, -INFINITY};
        const Draw *q = form->first;
        for (int n = 0; q && n < 4096; q = q->next, ++n) {
            Placed one = {q, concat(inside, q->ctm), inside, box};
            Box b = reached(&one, box);
            if (nonempty(b)) all = hull(all, b);
        }
        if (!q) marks = all;
    }
    // A pixel more on each side for pictures that are thinner than one.
    if (form || d->kind == IMAGE) marks = (Box){marks.x0 - 1, marks.y0 - 1, marks.x1 + 1, marks.y1 + 1};
    box = intersect(intersect(box, marks), (Box){0, 0, im->w, im->h});
    *window = nonempty(box) ? (Box){floor(box.x0), floor(box.y0), ceil(box.x1), ceil(box.y1)} : (Box){0};
    return true;
}

// Paints a mark or a group on a layer of its own and puts that on the sheet. It needs a copy of what lies below
// if something in it is blended with that, and it can have one if it is not blended itself: then
// what is seen of the copy says it all. Else it begins with nothing.
static bool layer(Renderer *r, Sheet *below, Placed op)
{
    const Draw *d = op.draw;
    const Program *form = d->kind == FORM ? d->child : NULL, *p = d->ink.pattern, *inner = form ? form : p;
    const bool spread = form && !form->group && (!plain(d->ink) || d->stroke_alpha != 1);
    const bool page = !below->black.data, mingles = inner && inner->mingles, open = !form || !form->isolated;
    if ((!form && plain(d->ink)) || !matrix_ok(op.ctm)) return false;  // nothing here that the others do not know
    if (form && !form->complete) return false;
    if (!d->ink.alpha && !spread) return true;
    const Matrix inside = form ? concat(op.ctm, form->matrix) : op.ctm;
    Box box;
    if (!matrix_ok(inside) || !layer_window(&below->white, &op, inside, &box)) return false;
    if (!nonempty(box)) return true;
    const int w = (int)(box.x1 - box.x0), h = (int)(box.y1 - box.y0);
    const size_t area = (size_t)w * h;
    if (area > (1u << 25) || (r->copied += area) > (size_t)1 << 30) return false;
    Layer l = {.below = *below,
               .x0 = (int)box.x0,
               .y0 = (int)box.y0,
               .mode = spread ? NORMAL : d->ink.mode,
               .alpha = spread ? 1 : (float)d->ink.alpha};
    l.copied = mingles ? open : l.mode == NORMAL;
    const bool single = page && !(inner && inner->mixes) && !(form && form->knockout) &&
                        (l.mode == MULTIPLY || l.mode == SCREEN || l.mode == EXCLUSION);
    const Matrix shift = {1, 0, 0, 1, -box.x0, -box.y0}, near = concat(shift, inside);
    const Box window = {0, 0, w, h};
    Placed at = {d, concat(shift, op.ctm), concat(shift, op.base), intersect(window, mapped_box(shift, op.bounds))};
    Box seen;
    const bool cut = form ? !axial(near) || !rectangular_clip(&at, &seen) : p != NULL;
    if (form && !cut) at.bounds = intersect(seen, clip_area(near, form->box));
    Arena arena = {0};
    Sheet own = {0};
    float *cover = NULL;
    bool ok = sheet_new(&l.marks, w, h, l.copied ? !page : !single);
    if (ok && l.copied) ok = layer_copy(r->pool, &l);
    else if (ok) lay_papers(&l.marks, single && l.mode != MULTIPLY ? 0 : 255);
    bool framed = false;
    ok = ok && paint_contents(r, &l, &l.marks, &at, near, &framed, &arena);
    if (ok && l.copied && l.mode != NORMAL) {
        // Without the modes the opacity is the same.
        Draw *alone = take(&r->kept, 1, sizeof *alone);
        Layer second = {0};
        ok = alone && sheet_new(&own, w, h, true);
        if (ok) {
            *alone = *d;
            lay_papers(&own, 255);
            at.draw = alone;
            second.marks = own;
            ok = bare(r, alone, false) && paint_contents(r, &second, &own, &at, near, &framed, &arena);
            at.draw = d;
        }
        l.own = &own;
    }
    if (ok && (cut || (d->ink.mask && !spread))) {
        cover = mem_new(area, sizeof *cover);
        ok = cover != NULL;
        for (size_t i = 0; ok && !cut && i < area; ++i) cover[i] = 1;
        ok = ok && (!cut || outlined(r, &at, near, framed, w, h, cover, &arena)) &&
             (!d->ink.mask || spread || mask_light(r, &d->ink, at.base, w, h, cover));
        l.cover = cover;
    }
    ok = ok && layer_put(r->pool, &l);
    reset(&arena);
    sheet_drop(&l.marks);
    sheet_drop(&own);
    mem_free(cover);
    return ok;
}

static bool page_layer(Renderer *r, Frame *im, Placed op) { return layer(r, &(Sheet){.white = *im}, op); }

// blend.c can have painted some of the marks before it gives up. Then they go again.
static bool blend_or_not(Renderer *r, Frame *im, const Placed *op)
{
    const Box b = reached(op, (Box){0, 0, im->w, im->h});
    if (!nonempty(b)) return true;
    Layer before = {.below = {.white = *im}, .x0 = (int)b.x0, .y0 = (int)b.y0, .alpha = 1, .copied = true};
    bool ok = sheet_new(&before.marks, (int)(b.x1 - b.x0), (int)(b.y1 - b.y0), false) && layer_copy(r->pool, &before);
    if (ok && !blend_form(r->file, im, op)) {
        layer_put(r->pool, &before);
        ok = false;
    }
    sheet_drop(&before.marks);
    return ok;
}

// When a whole layer shares the clip, the glyph can again use
// exactly the chords it would use in unframed text.
static void framed_letter(Arena *arena, Draw *d, Placed *op)
{
    Letters *letters = take(arena, 1, sizeof *letters);
    Hand *hand = take(arena, 1, sizeof *hand);
    if (!letters || !hand) return;
    Matrix m = d->ctm;
    *hand = (Hand){{m.a, m.b, m.c, m.d, 0, 0}, d->ink.color, d->ink.alpha};
    *letters = (Letters){.n = 1, .v = {{d->stamp, hand, {m.e, m.f}}}};
    *d = (Draw){.kind = LETTERS, .letters = letters, .ctm = IDENTITY, .ink = {.alpha = 1}};
    op->ctm = op->base;
}

// The clips of a mark that lie within an outer one, without that one. Those that it has in
// common with the marks before stay the same.
typedef struct {
    const Clip *old, *own;
} Inner;
typedef struct {
    const Clip *outer;
    Inner *v;  // by depth
    int room;
} Inners;

static bool inner_clips(Arena *arena, Inners *s, const Clip *outer, const Clip *c, const Clip **inner)
{
    const int top = outer ? outer->depth : 0, n = c ? c->depth - top : 0;
    *inner = NULL;
    if (n <= 0) return true;
    if (outer != s->outer && s->room) memset(s->v, 0, (size_t)s->room * sizeof *s->v);
    s->outer = outer;
    if (n > s->room) {
        const int room = 2 * n + 16;
        Inner *v = mem_resize(s->v, (size_t)room, sizeof *v);
        if (!v) return false;
        memset(v + s->room, 0, (size_t)(room - s->room) * sizeof *v);
        s->v = v;
        s->room = room;
    }
    int k = n;
    for (; k && s->v[k - 1].old != c; c = c->parent) s->v[--k].old = c;
    for (; k < n; ++k) {
        const Clip *old = s->v[k].old;
        Clip *own = take(arena, 1, sizeof *own);
        if (!own) return false;
        *own = clip_within(k ? s->v[k - 1].own : NULL, old->path, old->ctm, old->even);
        s->v[k].own = own;
    }
    *inner = s->v[n - 1].own;
    return true;
}

// The innermost clip of a mark that is also one of those around some place. A mark can have been read without some
// of its clips.
static const Clip *clip_around(const Clip *c, const Clip *place)
{
    for (; c; c = c->parent) {
        const Clip *whole = whole_chain(c);
        if (clip_up(place, whole->depth) == whole) break;
    }
    return c;
}

// Whether a mark fills the outline of a clip or of one of the next few around it, as with `W n` and the same path
// once more for `f`. Where one rule for overlaps is not the other, a clip by the even-odd rule shows less.
static bool fills_clip(const Draw *d, const Clip *c)
{
    Draw all = *d;
    for (int up = 0; c && up < CLIPS && d->kind == FILL; ++up, c = c->parent) {
        all.even = d->even || c->even;
        if (same_outline(&all, c)) return true;
    }
    return false;
}

// Paint marks as they are inside of a clip, without this one and those around it.
static bool paint_inside(Renderer *r, Frame *im, const Placed *ops, int count, const Clip *outer, Matrix shift,
                         Box window)
{
    Arena arena = {0};
    Builder page = {0};
    Draw *own = take(&arena, (size_t)count, sizeof *own);
    Placed *marks = take(&arena, (size_t)count, sizeof *marks);
    const Matrix base = concat(shift, ops->base);
    Matrix back;
    const bool known = invert(base, &back);
    bool ok = own && marks && rectangle(&page, window.x0, window.y0, window.x1 - window.x0, window.y1 - window.y0);
    bool form = false, same = true;
    const Clip *seen = NULL, *inner = NULL, *next = NULL;
    Inners inners = {0};
    outer = whole_chain(outer);
    for (int i = 0; ok && i < count; ++i) {
        Draw *d = own + i;
        *d = *ops[i].draw;
        if (!i || d->clip != seen) {
            seen = d->clip;
            const Clip *around = clip_around(seen, outer);
            const int depth = around ? whole_chain(around)->depth : 0;
            ok = inner_clips(&arena, &inners, around, seen, &inner);
            next = !inner && outer && outer->depth > depth ? clip_up(outer, depth + 1) : NULL;
        }
        d->clip = inner;
        form |= d->kind == FORM && !d->child->isolated && !d->child->knockout;
        Matrix m = concat(ops[i].base, d->ctm);
        const bool original = !memcmp(&ops[i].ctm, &m, sizeof m);
        same &= original && !memcmp(&ops[i].bounds, &ops->bounds, sizeof ops->bounds);
        marks[i] = (Placed){d, concat(shift, ops[i].ctm), base, intersect(window, mapped_box(shift, ops[i].bounds))};
        if (known && original && (fills_clip(d, outer) || (next && same_outline(d, next)))) {
            // Everything that is seen of the layer gets its colour. The clip cuts the edge, and only once.
            d->path = view_path(&page);
            d->ctm = back;
            marks[i].ctm = concat(base, back);
        } else if (original && !inner && d->kind == FILL && d->stamp) framed_letter(&arena, d, marks + i);
    }
    mem_free(inners.v);
    // Without the outer clip an upright form can be opened up, under exactly the same conditions as an ordinary
    // placement.
    List flat = {0}, inside = {marks, count, count, 0};
    if (ok && form && same) {
        for (int i = 0; i < count; ++i) own[i].next = i + 1 < count ? own + i + 1 : NULL;
        Program group = {.first = own, .last = own + count - 1, .complete = true};
        if (place(&flat, &group, base, marks->bounds)) inside = flat;
    }
    ok = ok && render_marks(r, im, inside, &arena, false, NULL);
    mem_free(flat.v);
    reset(&arena);
    clear_path(&page);
    return ok;
}

// The same for nest.c
static bool paint_others(void *arg, Frame *im, const Placed *ops, int count, const Clip *inside, Box part)
{
    Renderer *r = arg;
    if (r->layers >= 2 * CLIPS) return false;
    const bool nested = r->nested;
    r->nested = true;
    ++r->layers;
    const bool ok = paint_inside(r, im, ops, count, inside, IDENTITY, part);
    --r->layers;
    r->nested = nested;
    return ok;
}

// One after the other, marks under one clip shine through each other at its
// edge, where each covers only a part of a pixel. clip.c cuts them all exactly,
// but not everything and not at any price. The others are painted without the
// clip on a copy, and the clip says how much of the copy is seen. If false,
// nothing was painted.
static bool clip_layer(Renderer *r, Frame *im, const Placed *ops, int count, const Clip *outer, bool heavy)
{
    enum { SOME = 64 };
    const Box page = {0, 0, im->w, im->h};
    Box box = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    // A layer as large as the clip of a few small marks would take far longer than they do.
    for (int i = 0; i < count; ++i) box = hull(box, count <= SOME ? reached(ops + i, page) : ops[i].bounds);
    for (const Clip *c = outer; c; c = c->parent) {
        Draw inside = {.kind = FILL, .path = c->path, .ink = {.alpha = 1}};
        Placed at = {&inside, concat(ops->base, c->ctm), ops->base, box};
        if (!matrix_ok(at.ctm) || !mark_bounds(at, &box)) return false;
    }
    box = intersect((Box){floor(box.x0), floor(box.y0), ceil(box.x1), ceil(box.y1)}, page);
    if (!nonempty(box)) return true;
    int x0 = (int)box.x0, y0 = (int)box.y0, w = (int)box.x1 - x0, h = (int)box.y1 - y0;
    size_t area = (size_t)w * h;
    // The first mark can have painted the clip itself, see paints_clip().
    bool painted = count > 1 && ops->draw->clip == outer->parent;
    // One mark alone comes here because nobody else knows it.
    if (r->layers >= (count > 1 ? CLIPS : 2 * CLIPS) || (painted && !contains(ops->bounds, box))) return false;
    if (area > (1u << 25) || r->copied + area > (size_t)1 << 30) return false;
    r->copied += area;
    ++r->layers;
    Frame copy = {.w = w, .h = h, .data = mem_new(area, 3)}, shape = {.w = w, .h = h, .data = mem_zero(area, 3)};
    Matrix shift = {1, 0, 0, 1, -x0, -y0}, base = concat(shift, ops->base);
    Box window = {0, 0, w, h};
    Arena arena = {0};
    Builder path = {0};
    bool ok = copy.data && shape.data && rectangle(&path, 0, 0, w, h);
    for (int y = 0; ok && y < h; ++y)
        memcpy(copy.data + 3 * (size_t)y * w, im->data + 3 * ((size_t)(y + y0) * im->w + x0), 3 * (size_t)w);
    if (painted) heavy = heavy_layer(ops + 1, count - 1);
    if (ok) {
        const Ink white = {.color = {1, 1, 1}, .alpha = 1};
        Draw all = {.kind = FILL, .ctm = IDENTITY, .clip = outer, .path = view_path(&path), .ink = white};
        Placed at = {&all, IDENTITY, base, window};
        if (heavy && !clip_long(&shape, &at, &r->spare, SPARE_WORK)) {
            Draw edge = {.kind = FILL, .clip = outer->parent, .path = outer->path, .even = outer->even, .ink = white};
            Placed mask = {&edge, concat(base, outer->ctm), base, window};
            ok = matrix_ok(mask.ctm) &&
                 (outer->parent ? render_marks(r, &shape, (List){&mask, 1, 1, 0}, &arena, false, NULL)
                                : paint(r->pool, &shape, &mask, 1, false));
            if (!ok) memset(shape.data, 0, 3 * area);
        }
        if (!heavy || !ok) ok = render_marks(r, &shape, (List){&at, 1, 1, 0}, &arena, false, NULL);
        ok = ok && paint_inside(r, &copy, ops, count, outer, shift, window);
    }
    for (int y = 0; ok && y < h; ++y) {
        Byte *q = im->data + 3 * ((size_t)(y + y0) * im->w + x0);
        const Byte *c = copy.data + 3 * (size_t)y * w, *s = shape.data + 3 * (size_t)y * w;
        for (int i = 0; i < 3 * w; ++i)
            q[i] = s[i] == 255 ? c[i] : (Byte)((q[i] * (255 - s[i]) + c[i] * s[i] + 127) / 255);
    }
    --r->layers;
    reset(&arena);
    clear_path(&path);
    mem_free(copy.data);
    mem_free(shape.data);
    return ok;
}

// Whether a mark is blended with what lies below it. With multiplied that
// mode does not count.
static bool blended(const Program *p, bool multiplied, int depth, int *left)
{
    if (depth > 64 || --*left < 0) return true;
    for (const Draw *d = p->first; d; d = d->next)
        if ((d->ink.mode != NORMAL && !(multiplied && d->ink.mode == MULTIPLY)) ||
            (d->child && blended(d->child, multiplied, depth + 1, left)))
            return true;
    return false;
}

// The page is a group of its own, but annotations are blended with the
// finished page and with the paper that shows through it.
static bool render_notes(Renderer *r, Frame *im, const Program *notes)
{
    const Box page = {0, 0, im->w, im->h};
    for (const Draw *d = notes->first; d; d = d->next) {
        Placed op = {d, concat(notes->matrix, d->ctm), notes->matrix, page};
        int points = 1 << 16;
        if (matrix_ok(op.ctm) && hides_all(r->file, im, &op, &points)) {
            // It is a page on the page.
            Draw own = *d;
            own.next = NULL;
            Program one = {.first = &own, .last = &own, .matrix = notes->matrix, .box = notes->box, .complete = true};
            List list = {0};
            Arena arena = {0};
            bool ok = place(&list, &one, notes->matrix, page) && render_list(r, im, list, &arena);
            mem_free(list.v);
            reset(&arena);
            if (!ok) return false;
        } else if (!matrix_ok(op.ctm) || (!transparency_form(r->file, im, op) && !page_layer(r, im, op))) return false;
    }
    return true;
}

// ---- Pages in parts ------------------------------------------------------
// A mark that only covers what lies below it need not wait for the end of the page.
// So long pages are painted while they are read, and take no more memory than
// short ones. If a mark comes that depends on the page as a whole, the page is
// read again and painted at the end.
typedef struct {
    Renderer *r;
    Frame *im;
    const Page *page;
    List list;
    const Scene *scene;
    bool begun, covered;  // something is painted, and an opaque mark over all of the page
    bool whole;
} Ahead;

static bool room_to_paint(Frame *im)
{
    if (!im->data) im->data = mem_picture((size_t)im->w * im->h * 3);
    return im->data != NULL;
}

// The marks of this part. Those under an opaque mark over all of the page do not matter.
static List next_marks(Ahead *a)
{
    int points = 1 << 20;
    List l = uncovered(a->r, a->im, a->list);
    a->covered = a->covered || (l.n && hides_all(a->r->file, a->im, l.v, &points));
    return l;
}

// Would these marks be drawn in another way with all that is before them? Over an opaque mark each
// can be blended with the picture so far, and on a long page it is, see transparency_required().
static bool needs_all(const Ahead *a, List l, const Scene *s)
{
    Box page = {0, 0, a->im->w, a->im->h};
    bool special = false;
    for (int i = 0; i < l.n; ++i) {
        const Draw *d = l.v[i].draw;
        special |= d->kind == FORM || d->ink.mode != NORMAL || d->ink.mask;
    }
    if (!special || (a->covered && s->decoded > LONG_TEXT)) return false;
    Zones open;
    if (on_paper(a->r->file, l, page, &open) && !open.n && !shader_stack(l)) return false;
    if (!a->covered) return transparency_required(l, page);
    // That mark may be gone, and have any shape. Put a rectangle in its place.
    Vertex v[5] = {
        {{0, 0}, MOVE}, {{page.x1, 0}, LINE}, {{page.x1, page.y1}, LINE}, {{0, page.y1}, LINE}, {{0, 0}, LINE}};
    Draw cover = {.kind = FILL, .ctm = IDENTITY, .path = {v, 5}, .ink = {.alpha = 1}};
    List with = {.v = mem_new((size_t)l.n + 1, sizeof *l.v), .n = l.n + 1};
    if (!with.v) return true;
    with.v[0] = (Placed){&cover, IDENTITY, IDENTITY, page};
    memcpy(with.v + 1, l.v, (size_t)l.n * sizeof *l.v);
    bool all = transparency_required(with, page);
    mem_free(with.v);
    return all;
}

// Whether the painter of whole pages knows a way for marks that failed.
static bool compositor(const Ahead *a) { return transparency_required(a->list, (Box){0, 0, a->im->w, a->im->h}); }

static void rule_contrast(List list, Arena *arena);
static void join_outlines(List list, Arena *arena);

// Paints the marks in the list if they need no others: 1, or 0 if they do, 2 if a long page can do
// without them, -1 if that failed. known: nothing that comes later depends on the page as a whole.
static int paint_ahead(Ahead *a, Arena *arena, bool known)
{
    if (a->scene->painted_clip) return -1;
    const List l = next_marks(a);
    const bool all = needs_all(a, l, a->scene);
    if (all && a->covered) return 2;
    if (all || !(a->begun || a->covered || known)) return 0;
    a->r->contours.path = NULL;  // of a clip that will be gone
    rule_contrast(l, arena);
    join_outlines(l, arena);
    bool ok = room_to_paint(a->im) && page_marks(a->r, a->im, l, arena, !a->begun, NULL);
    a->r->contours.path = NULL;
    repeat_forget(a->r->pool);
    forget_kept(a->r);
    a->begun = true;
    return ok ? 1 : -1;
}

static bool paint_full(void *arg)
{
    Arena arena = {0};
    const bool ok = paint_ahead(arg, &arena, true) == 1;
    reset(&arena);
    return ok;
}

typedef enum { NO_NOTES, NOTES, NOTES_APART } Notes;
// The letters of the page itself go with a part of it, but its forms, patterns and masks come back in later ones.
static bool page_letters(Scene *s, bool all)
{ return letters_within(&s->arena, &s->page, all) && letters_apart(&s->marks, &s->page, all); }

static bool place_page(Ahead *a, Scene *s, Notes notes)
{
    List *list = &a->list;
    const Matrix m = a->page->ctm;
    const Box page = {0, 0, a->im->w, a->im->h};
    bool ok = true;
    a->r->read = s->nodes;
    a->r->marks = &s->arena;
    // The marks of a group can take their place here, with the letters that it has kept.
    for (int again = 0; again < 3; ++again) {
        list->n = list->prefix = 0;
        ok = ok && place(list, &s->page, m, page) && (notes != NOTES || place(list, &s->notes, m, page));
        if (!ok || again == 2 || letters_stay(*list, true)) break;
        ok = page_letters(s, again) && (notes == NO_NOTES || letters_apart(&s->arena, &s->notes, again));
    }
    if (!ok) {
        // Forms in forms can repeat a few marks a million times.
        list->n = 0;
        ok = page_letters(s, true) && (notes == NO_NOTES || letters_apart(&s->arena, &s->notes, true)) &&
             place_parts(list, &s->page, m, page, paint_full, a) &&
             (notes != NOTES || place_parts(list, &s->notes, m, page, paint_full, a));
        list->prefix = 0;
    }
    for (int i = 0; ok && i < list->n; ++i) {
        const Draw *d = list->v[i].draw;
        ok = (!d->child || letters_apart(&s->arena, d->child, false)) &&
             (!d->ink.pattern || letters_apart(&s->arena, d->ink.pattern, true)) &&
             (!d->ink.mask || letters_apart(&s->arena, d->ink.mask, false));
    }
    return ok && (notes != NOTES_APART || letters_apart(&s->arena, &s->notes, false));
}

static int paint_part(void *arg, Scene *s)
{
    Ahead *a = arg;
    s->page.complete = true;
    if (!place_page(a, s, NO_NOTES)) return -1;
    s->page.complete = false;
    const bool begun = a->begun;
    const int done = paint_ahead(a, &s->marks, s->promised);
    if (!done) a->whole = begun;
    if (done < 0) a->whole = compositor(a);
    return done;
}

static bool settle_part(void *arg, Scene *s)
{
    Ahead *a = arg;
    return dust_settle(s->dust, a->r->pool, a->im);
}

// Give isolated ruled lines enough contrast at screen resolution. Close
// parallel strokes read as a shade and need their original coverage. Decide
// this after placing the forms: one thin rule can make a whole hatch.
#define RULE_WIDTH .75
typedef struct {
    Placed *op;
    double width;
    bool widen;
} NibChoice;
typedef struct {
    double at, lo, hi;
    NibChoice *choice;
    bool vertical;
} Ruling;

static int by_position(const void *x, const void *y)
{
    const Ruling *a = x, *b = y;
    if (a->vertical != b->vertical) return a->vertical ? 1 : -1;
    return (a->at > b->at) - (a->at < b->at);
}

static bool possible_rule(const Placed *op)
{
    const Draw *d = op->draw;
    return d->kind == STROKE && d->path.n >= 2 && !d->letter &&
           plain(d->ink) && axial(op->ctm) && axial(d->ctm) &&
           (!d->pen.dash || (!d->pen.cap && d->path.n == 2 && d->pen.dash->n == 2));
}

// Some table borders are outlined strips. If both sides fit within two
// fine rules, treat them as one for the spacing test. Keep the stroke of
// an isolated strip at least one pixel wide, as for a device hairline.
static int strip_ruling(Placed *op, Box box, Ruling *out, NibChoice *choice)
{
    const Path path = op->draw->path;
    const Vertex *last = path.v + path.n - 1;
    if (last->verb != CLOSE && (last->p.x != path.v[0].p.x || last->p.y != path.v[0].p.y)) return 0;
    box = mapped_box(op->ctm, box);
    const double dx = box.x1 - box.x0, dy = box.y1 - box.y0;
    if (!isfinite(dx) || !isfinite(dy) || fmin(dx, dy) <= 0 || fmin(dx, dy) > 2 * RULE_WIDTH || fmax(dx, dy) < 8) return 0;
    const double scale = longest(op->ctm), width = scale * op->draw->pen.width;
    if (!(width >= UNSEEN && width < 1) || !isfinite(1 / scale)) return 0;
    const bool up = dy > dx;
    const double at = up ? box.x0 + .5 * dx : box.y0 + .5 * dy;
    if (!isfinite(at)) return 0;
    *choice = (NibChoice){op, 1 / scale, true};
    *out = (Ruling){at, up ? box.y0 : box.x0, up ? box.y1 : box.x1, choice, up};
    return 1;
}

// In a grid, at least two lines on each axis cross the interior of
// every line on the other axis. Segments tracing a frame meet only at
// their ends. Compare the extrema instead of visiting every pair.
static bool ruled_grid(const Ruling *lines, int n)
{
    for (int axis = 0; axis < 2; ++axis) {
        double first = INFINITY, last = -INFINITY, lo = -INFINITY, hi = INFINITY;
        for (int i = 0; i < n; ++i) {
            const Ruling *r = lines + i;
            if (r->vertical == axis) {
                first = fmin(first, r->at);
                last = fmax(last, r->at);
            } else {
                lo = fmax(lo, r->lo);
                hi = fmin(hi, r->hi);
            }
        }
        if (!(lo < first && first < last && last < hi)) return false;
    }
    return true;
}

// A pen serves every subpath. Open rules on both axes can share it if
// they need the same scale. Count a retraced segment over its full span.
static int rulings(Placed *op, Ruling *out, NibChoice *choice)
{
    const Draw *d = op->draw;
    const Matrix m = op->ctm;
    Box box;
    if (d->path.n >= 5 && path_box(d->path, &box)) return strip_ruling(op, box, out, choice);
    double scale = 0;
    const Vertex *v = d->path.v;
    int count = 0;
    bool mixed = false;
    for (int i = 0, end; i < d->path.n; i = end) {
        if (v[i].verb != MOVE || i + 1 == d->path.n) return 0;
        Point a = map(m, v[i].p.x, v[i].p.y), b = a;
        if (!isfinite(a.x) || !isfinite(a.y)) return 0;
        bool across = true, up = true;
        double x0 = a.x, x1 = a.x, y0 = a.y, y1 = a.y;
        for (end = i + 1; end < d->path.n && v[end].verb != MOVE; ++end) {
            if (v[end].verb != LINE) return 0;
            b = map(m, v[end].p.x, v[end].p.y);
            if (!isfinite(b.x) || !isfinite(b.y)) return 0;
            x0 = fmin(x0, b.x);
            x1 = fmax(x1, b.x);
            y0 = fmin(y0, b.y);
            y1 = fmax(y1, b.y);
            across &= a.y == b.y;
            up &= a.x == b.x;
        }
        if ((!across && !up) || !(fmax(fabs(b.x - a.x), fabs(b.y - a.y)) >= 1)) return 0;
        if (count && out[0].vertical != up) mixed = true;
        if (!count) {
            // Measure normal to the line, even when one axis has been stretched.
            // A projecting or round cap also grows along the line. Limit both axes then.
            scale = d->pen.cap ? longest(m) : (up ? hypot(m.a, m.c) : hypot(m.b, m.d));
            const double width = scale * d->pen.width;
            if (!(width >= UNSEEN && width < RULE_WIDTH) || !isfinite(RULE_WIDTH / scale)) return 0;
        }
        double at = up ? a.x : a.y;
        out[count++] = (Ruling){at, up ? y0 : x0, up ? y1 : x1, choice, up};
    }
    if (mixed && ((!d->pen.cap && hypot(m.a, m.c) != hypot(m.b, m.d)) || !ruled_grid(out, count))) return 0;
    double target = RULE_WIDTH;
    if (d->pen.dash) {
        // Dots smaller than a pixel lose contrast in both directions.
        // Preserve the phase, length and pitch. Make a dot at most as
        // wide as it is long, fading out the adjustment on longer dashes.
        const double along = out[0].vertical ? hypot(m.b, m.d) : hypot(m.a, m.c);
        const double on = along * d->pen.dash->lengths[0], off = along * d->pen.dash->lengths[1];
        if (!(on > 0 && on < 2 && off >= 1 && out[0].hi - out[0].lo >= 3 * (on + off))) return 0;
        target = fmin(fmin(target, off - 1), fmin(on, 2 - on));
        if (!(target > scale * d->pen.width)) return 0;
    }
    *choice = (NibChoice){op, target / scale, true};
    return count;
}

// A midtone stroke has less contrast against *any* background. For
// simple solid rules, apply the fine-line minimum to its largest possible
// channel change. This adds at most THINNEST to the minimum width.
static bool tint_rule(NibChoice *choice)
{
    const Draw *d = choice->op->draw;
    if (d->path.n != 2 || d->pen.dash) return false;
    const Color c = d->ink.color;
    const double hi = fmax(c.r, fmax(c.g, c.b)), lo = fmin(c.r, fmin(c.g, c.b));
    const double contrast = fmax(hi, 1 - lo);
    if (!(contrast < 1)) return false;
    const double width = choice->width * (THINNEST / RULE_WIDTH) / contrast;
    if (!(width > d->pen.width)) return false;
    choice->width = width;
    return true;
}

// Close parallel lines in different columns need not form a hatch.
// Search both ways, skipping the coincident group [begin, end). If the
// neighbourhood is crowded, leave the line at its original width.
static bool adjust_rule(const Ruling *lines, int n, int begin, int end, const Ruling *r)
{
    bool nearby = false;
    int budget = 64;
    for (int dir = -1; dir <= 1; dir += 2) {
        for (int k = dir < 0 ? begin - 1 : end; k >= 0 && k < n; k += dir) {
            const Ruling *other = lines + k;
            // Two pixels leave room for a one-pixel pen and its antialiasing.
            if (r->vertical != other->vertical || fabs(other->at - r->at) > 2) break;
            if (--budget < 0) return false;
            if (other->lo > r->hi + RULE_WIDTH || r->lo > other->hi + RULE_WIDTH) continue;
            if (fabs(other->at - r->at) < APART) return false;
            nearby = true;
        }
    }
    return !nearby || tint_rule(r->choice);
}

// A stroke adjustment requested by the document also applies to a lone
// rectangular frame. Use the same minimum as a device hairline, measured
// along the wider axis so a stretched pen cannot grow past a pixel.
static bool adjust_frame(Placed *op, NibChoice *choice)
{
    const Draw *d = op->draw;
    Box box;
    if (!d->adjust || d->path.n < 5 || !path_box(d->path, &box) || !nonempty(box)) return false;
    const Vertex *v = d->path.v, *last = v + d->path.n - 1;
    if (last->verb != CLOSE && (last->p.x != v->p.x || last->p.y != v->p.y)) return false;
    const double scale = longest(op->ctm), width = scale * d->pen.width;
    if (!(width > 0 && width < 1) || !isfinite(1 / scale)) return false;
    *choice = (NibChoice){op, 1 / scale, true};
    return true;
}

static void rule_contrast(List list, Arena *arena)
{
    // Bound the sort and the number of copies even on large engineering drawings.
    enum { COPIES = 8192, LINES = 65536 };
    int paths = 0, parts = 0;
    for (int i = 0; i < list.n; ++i)
        if (possible_rule(list.v + i)) {
            int room = list.v[i].draw->path.n / 2;
            if (room > LINES - parts) return;
            ++paths;
            parts += room;
        }
    if (!paths) return;
    NibChoice *pens = mem_new((size_t)paths, sizeof *pens);
    Ruling *lines = mem_new((size_t)parts, sizeof *lines);
    if (lines && pens) {
        int n = 0, m = 0;
        for (int i = 0; i < list.n; ++i)
            if (possible_rule(list.v + i)) {
                if (adjust_frame(list.v + i, pens + m)) {
                    ++m;
                    continue;
                }
                int count = rulings(list.v + i, lines + n, pens + m);
                n += count;
                if (count) ++m;
            }
        qsort(lines, (size_t)n, sizeof *lines, by_position);
        // Coincident edges are one line, possibly painted several times.
        for (int i = 0, end; i < n; i = end) {
            for (end = i + 1; end < n && by_position(lines + i, lines + end) == 0; ++end) {}
            for (int j = i; j < end; ++j)
                if (lines[j].choice->widen && !adjust_rule(lines, n, i, end, lines + j))
                    lines[j].choice->widen = false;
        }
        // A draw can belong to a cached form. Only the placed copy changes.
        int needed = 0;
        for (int i = 0; i < m; ++i) needed += pens[i].widen;
        Draw *copy = needed && needed <= COPIES ? take(arena, (size_t)needed, sizeof *copy) : NULL;
        if (copy) for (int i = 0; i < m; ++i)
            if (pens[i].widen) {
                *copy = *pens[i].op->draw;
                copy->pen.width = pens[i].width;
                pens[i].op->draw = copy++;
            }
    }
    mem_free(lines);
    mem_free(pens);
}

// An outline can be made of many separate strokes. At screen size their
// corners disappear even when each stroke alone is long enough to see.
// Join only distinct outlines meeting at a vertex. A crossing in the
// middle, a repeated stroke and a pair of parallel hatch lines do not count.
typedef struct {
    Point at;
    int nib;
} Corner;
typedef struct {
    Placed *op;
    Box box;
    double width;
    bool joined;
} Outline;

static int by_corner(const void *x, const void *y)
{
    Point a = ((const Corner *)x)->at, b = ((const Corner *)y)->at;
    if (a.x != b.x) return a.x > b.x ? 1 : -1;
    return (a.y > b.y) - (a.y < b.y);
}

static bool meet(const Outline *u, const Outline *v)
{
    const Box a = u->box, b = v->box;
    if (a.x0 == b.x0 && a.y0 == b.y0 && a.x1 == b.x1 && a.y1 == b.y1) return false;
    if ((a.x0 == a.x1 && b.x0 == b.x1) || (a.y0 == a.y1 && b.y0 == b.y1)) return false;
    const Path p = u->op->draw->path, q = v->op->draw->path;
    if (p.n == 2 && q.n == 2) {
        const Point x = map(u->op->ctm, p.v[0].p.x, p.v[0].p.y);
        const Point y = map(u->op->ctm, p.v[1].p.x, p.v[1].p.y);
        const Point z = map(v->op->ctm, q.v[0].p.x, q.v[0].p.y);
        const Point t = map(v->op->ctm, q.v[1].p.x, q.v[1].p.y);
        return (y.x - x.x) * (t.y - z.y) != (y.y - x.y) * (t.x - z.x);
    }
    return true;
}

static bool fine_outline(const Placed *op)
{
    if (!possible_rule(op) || op->draw->pen.dash || op->draw->path.n > 256) return false;
    double width = longest(op->ctm) * op->draw->pen.width;
    if (!(width >= UNSEEN && width < RULE_WIDTH)) return false;
    // Two curves can share a point without forming the corner of a rule.
    const Path path = op->draw->path;
    for (int i = 0; i < path.n; ++i)
        if (path.v[i].verb == CONTROL) return false;
    return true;
}

static void join_outlines(List list, Arena *arena)
{
    enum { CORNERS = 65536, COPIES = 8192 };
    int room = 0, paths = 0;
    for (int i = 0; i < list.n; ++i)
        if (fine_outline(list.v + i)) {
            int n = list.v[i].draw->path.n;
            if (n > CORNERS - room) return;
            room += n;
            ++paths;
        }
    if (!paths) return;
    Corner *corners = mem_new((size_t)room, sizeof *corners);
    Outline *pens = mem_new((size_t)paths, sizeof *pens);
    if (corners && pens) {
        int n = 0, count = 0;
        for (int i = 0; i < list.n; ++i) {
            Placed *op = list.v + i;
            if (!fine_outline(op)) continue;
            const Path path = op->draw->path;
            const Linework l = lines_of(path);
            const Box b = mapped_box(op->ctm, l.box);
            const double x = b.x1 - b.x0, y = b.y1 - b.y0, extent = fmax(x, y);
            const double unit = longest(op->ctm), width = fmin(RULE_WIDTH, extent) / unit;
            Box bounds;
            if (!(x >= 0 && y >= 0 && isfinite(extent) && extent >= .5 && isfinite(width) &&
                  width > op->draw->pen.width && rectangular_clip(op, &bounds))) continue;
            // The two sides of a shared border can both get wider. In a mesh of
            // little cells that would change the shade of the entire region.
            Box cell;
            if (fmin(x, y) < 8 * RULE_WIDTH && path_box(path, &cell)) continue;
            // Keep dots and tightly packed sets of subpaths at their original coverage.
            const double gap = 2 * RULE_WIDTH;
            if (!((x + gap) * (y + gap) >= gap * l.length * unit)) continue;
            int begin = n;
            for (int j = 0; j < path.n; ++j) {
                Vertex v = path.v[j];
                if (v.verb == CONTROL || v.verb == CLOSE) continue;
                if (v.verb == MOVE && (j + 1 == path.n || path.v[j + 1].verb == MOVE || path.v[j + 1].verb == CLOSE))
                    continue;
                Point p = map(op->ctm, v.p.x, v.p.y);
                if (!(p.x >= bounds.x0 && p.x <= bounds.x1 && p.y >= bounds.y0 && p.y <= bounds.y1)) continue;
                // Put endpoints within rounding error on the same subpixel grid.
                Point at = {round(p.x * 64), round(p.y * 64)};
                if (isfinite(at.x) && isfinite(at.y)) corners[n++] = (Corner){at, count};
            }
            // The outline of a filled box has to stand out from the
            // background of the box even when no other cell touches it.
            const Placed *fill = i ? list.v + i - 1 : NULL;
            const bool border = fill && fill->draw->kind == FILL && plain(fill->draw->ink) &&
                                fill->draw->clip == op->draw->clip && !memcmp(&fill->ctm, &op->ctm, sizeof op->ctm) &&
                                same_path(fill->draw->path, path) && path_box(path, &cell);
            if (n > begin) pens[count++] = (Outline){op, b, width, border};
        }
        qsort(corners, (size_t)n, sizeof *corners, by_corner);
        for (int i = 0, end; i < n; i = end) {
            for (end = i + 1; end < n && by_corner(corners + i, corners + end) == 0; ++end) {}
            // Skip crowded junctions, bounding the work irrespective of paint order.
            if (end - i > 64) continue;
            for (int j = i; j < end; ++j)
                for (int k = j + 1; k < end; ++k) {
                    Outline *u = pens + corners[j].nib, *v = pens + corners[k].nib;
                    if (u != v && !(u->joined && v->joined) && meet(u, v)) u->joined = v->joined = true;
                }
        }
        int needed = 0;
        for (int i = 0; i < count; ++i) needed += pens[i].joined;
        // A dense mesh can exhaust the allowance for copies by itself.
        // In that case keep the larger outlines, where a lost corner is
        // visible. Decide by extent, independent of the order of painting.
        if (needed > COPIES) {
            needed = 0;
            for (int i = 0; i < count; ++i) {
                const Box b = pens[i].box;
                if (fmax(b.x1 - b.x0, b.y1 - b.y0) < 8 * RULE_WIDTH) pens[i].joined = false;
                needed += pens[i].joined;
            }
        }
        Draw *copy = needed && needed <= COPIES ? take(arena, (size_t)needed, sizeof *copy) : NULL;
        if (copy) for (int i = 0; i < count; ++i)
            if (pens[i].joined) {
                *copy = *pens[i].op->draw;
                copy->pen.width = pens[i].width;
                pens[i].op->draw = copy++;
            }
    }
    mem_free(corners);
    mem_free(pens);
}

// A solid-colour fill of a clip's own path, or of a rectangle
// containing every control point, is exactly the clip's interior.
// Retain its winding rule. A clip shared by neighbouring marks must
// stay with its layer, so the group sees the edge only once.
static void own_outlines(List list, Arena *arena)
{
    int copies = 8192, left = 1 << 22;
    for (int i = 0; i < list.n; ++i) {
        Placed *op = list.v + i;
        const Draw *d = op->draw;
        const Clip *c = d->clip;
        if (!c || c->parent || c->whole || c->shown || d->kind != FILL ||
            (d->path.n != c->path.n && d->path.n > 6))
            continue;
        if (c->path.n > left) return;
        left -= c->path.n;
        if ((i && clip_up(list.v[i - 1].draw->clip, 1) == c) ||
            (i + 1 < list.n && clip_up(list.v[i + 1].draw->clip, 1) == c))
            continue;
        Matrix m = concat(op->base, c->ctm);
        if (memcmp(&m, &op->ctm, sizeof m)) continue;
        if (!same_outline(d, c)) {
            // The visibility sweep resolves overlapping opaque clips together.
            // Keep those boxes intact, including boxes over clipped text.
            Box box, bounds;
            if (plain(d->ink) || d->ink.pattern || d->pattern_glyph || d->letter || d->cell || d->stamp ||
                d->path.n > 6 || !c->path.n || c->path.n > 1024 || memcmp(&d->ctm, &c->ctm, sizeof m) ||
                !path_box(d->path, &box) || path_box(c->path, &bounds) || !contains(box, path_hull(c->path)))
                continue;
        }
        Draw *fill = take(arena, 1, sizeof *fill);
        if (!fill) return;
        *fill = *d;
        fill->clip = NULL;
        fill->path = c->path;
        fill->even = c->even;
        op->draw = fill;
        if (!--copies) return;
    }
}

static bool paint_rest(Ahead *a, Scene *s)
{
    Renderer *r = a->r;
    int left = 1 << 22;
    bool apart = blended(&s->notes, false, 0, &left);
    if (s->painted_clip && !page_letters(s, true)) return false;
    if (!place_page(a, s, apart ? NOTES_APART : NOTES) || !room_to_paint(a->im)) return false;
    const List l = a->begun ? next_marks(a) : a->list;
    rule_contrast(l, &s->marks);
    join_outlines(l, &s->marks);
    if (!s->painted_clip) own_outlines(l, &s->marks);
    if (s->painted_clip)
        return !a->begun && !apart && clip_text(r->pool, a->im, l.v, l.n, &r->spare);
    if (a->begun && needs_all(a, l, s)) {
        a->whole = true;
        return false;
    }
    r->contours.path = NULL;
    if (a->begun) {
        if (!page_marks(r, a->im, l, &s->marks, false, NULL)) {
            a->whole = compositor(a);
            return false;
        }
    } else if (!render_list(r, a->im, a->list, &s->marks)) return false;
    return !apart || render_notes(r, a->im, &s->notes);
}

static bool draw_page(Renderer *r, int number, int side, Frame *im)
{
    Page page;
    if (!file_page(r->file, number, side, &page, im)) return false;
    FormCache **forms = NULL;
#ifndef EMIPDF_NO_CACHE
    forms = &r->forms;
#endif
    Reading reading = BY_ALL;
    bool plain_paths = false, whole = false, entire = false, closed = false;
    for (;;) {
        Scene scene = {0};
        Ahead ahead = {.r = r, .im = im, .page = &page, .scene = &scene};
        r->contours.path = NULL;
        r->contours.left = 1 << 22;
        r->cells = r->copied = 0;
        bool ok = interpret(&scene, r->file, &r->fonts, &page, forms, reading, plain_paths, closed,
                            whole ? (Painter){0} : (Painter){paint_part, settle_part, &ahead, entire});
        ok = ok && paint_rest(&ahead, &scene);
        bool fragments = scene.fragments != NULL, miscut = scene.miscut, packed = scene.packed;
        bool misled = scene.misled, opened = scene.openings;
        im->lacking = scene.lacking;
        mem_free(ahead.list.v);
        repeat_forget(r->pool);
        forget_kept(r);
        scene_free(&scene);
        if (ok) return true;
        mem_picture_free(im->data);
        im->data = NULL;
        if (pool_weary(r->pool)) return false;
        // A failed boundary guess says nothing about the document.
        // First retry as one verified stream, then as ordinary paths.
        if (misled && !entire) entire = true;
        else if ((misled || ahead.whole) && !whole) whole = true;
        else if (fragments && !miscut && reading == BY_ALL) reading = IN_PIECES;
        else if ((fragments || miscut || packed) && reading != AS_ONE) reading = AS_ONE;
        else if (packed && !plain_paths) plain_paths = true;
        else if (opened && !closed) closed = true;
        else return false;
        if (plain_paths) reading = AS_ONE;
    }
}

#ifndef EMIPDF_NO_CACHE
// Repeated lookups in a small dictionary otherwise parse all preceding
// arrays and subdictionaries for every key. Borrow only bytes covered by
// this renderer's read-only mapping. No pointers survive this page.
enum { FIELD_SETS = 8, FIELD_LIMIT = 24 };
typedef struct {
    Bytes raw;
    int count;
    Obj names[FIELD_LIMIT], values[FIELD_LIMIT];
} Directory;

typedef struct {
    Bytes source;
    Directory slots[FIELD_SETS];
} PageFields;

static bool page_lookup(void *context, Obj dict, const char *key, Obj *value)
{
    PageFields *p = context;
    uintptr_t offset = (uintptr_t)dict.raw.data - (uintptr_t)p->source.data;
    if (dict.raw.len < 64 || dict.raw.len > 1024 || offset > p->source.len || dict.raw.len > p->source.len - offset)
        return false;
    Directory *d = p->slots + ((offset >> 6) % FIELD_SETS);
    if (d->raw.data != dict.raw.data || d->raw.len != dict.raw.len) {
        d->raw = dict.raw;
        d->count = -1;
        Lexer input = elements(dict);
        int n = 0;
        for (;;) {
            Obj name_token = token(&input);
            if (name_token.kind == END) break;
            if (name_token.kind != NAME || n == FIELD_LIMIT) return false;
            Obj v = object(&input);
            if (v.kind <= INVALID) return false;
            d->names[n] = name_token;
            d->values[n++] = v;
        }
        d->count = n;
    }
    if (d->count < 0) return false;
    for (int i = d->count; i-- > 0;) {
        if (name(d->names[i], key)) {
            *value = d->values[i];
            return true;
        }
    }
    *value = (Obj){0};
    return true;
}
#endif

bool render_page(Renderer *r, int number, int side, Frame *im)
{
#ifndef EMIPDF_NO_CACHE
    PageFields fields;
    fields.source = r->source;
    for (int i = 0; i < FIELD_SETS; ++i) fields.slots[i].raw = (Bytes){0};
    FieldIndex saved = active_fields;
    active_fields = (FieldIndex){page_lookup, &fields};
#endif
    // Damage may only show when a page is read. Opening the file cannot
    // look for it, since that would mean to read all of it.
    r->together = RUN;
    r->spare = SPARE_WORK;
    pool_begin_page(r->pool);
    bool ok = draw_page(r, number, side, im) ||
              (!pool_weary(r->pool) && file_damaged(r->file) && start_over(r) && draw_page(r, number, side, im));
#ifndef EMIPDF_NO_CACHE
    active_fields = saved;
#endif
    return ok;
}
