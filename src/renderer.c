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
#include "sweep.h"
#include "tile.h"
#include "repeat.h"
#include "blend.h"
#include "transparency.h"
#include "album.h"
#include "image.h"
#include "fallback.h"
#include "points.h"
#include "batch.h"
#include "text.h"
#include <limits.h>
#include <string.h>
#include <time.h>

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
    double begun[3];       // the clocks below when this page began
    int together;          // marks at most that the geometric clipper gets at once
    bool crowded;          // it gave up on the way because they overlap too often
    unsigned steps;
    int layers;  // for clips, one in the other
};
enum { FEW = 64, CLIPS = 16 };

// Our painters are quick with what they were made for, and can be slower than
// the library by any factor with a hundred thousand marks of another kind. So
// stop between two marks after a few seconds, and let it have the rest of the
// time. Processor time does not depend on what else the machine is doing, but
// this thread can also wait for the others to do the work.
static double spent(const Renderer *r, int i)
{
    static const clockid_t clocks[] = {CLOCK_MONOTONIC, CLOCK_THREAD_CPUTIME_ID, CLOCK_PROCESS_CPUTIME_ID};
    struct timespec t;
    return clock_gettime(clocks[i], &t) ? 0 : t.tv_sec + t.tv_nsec * 1e-9 - r->begun[i];
}
static bool weary(const Renderer *r)
{
    double t = spent(r, 0);
    return t > 5 && (spent(r, 1) > 5 || (t > 8 && spent(r, 2) > 8));
}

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

// Small fill-and-stroke groups need just two vector masks. Retire
// overlaps in page order, but let disjoint windows run concurrently.
// While these tickets are live, their inner row jobs run inline.
enum { PAIR_LIMIT = 512, PAIR_MIN = 8 };
typedef struct {
    File *file;
    Frame *im;
    const Placed *ops;
    Box windows[PAIR_LIMIT];
} PairRun;

static bool pair_job(void *arg, int index, int slot)
{
    (void)slot;
    PairRun *run = arg;
    Placed op = run->ops[index];
    op.bounds = intersect(op.bounds, run->windows[index]);
    return transparency_form(run->file, run->im, op);
}

static int paint_pairs(Renderer *r, Frame *im, const Placed *ops, int count)
{
    if (pool_threads(r->pool) < 2) return 0;
    PairRun run;
    run.file = r->file;
    run.im = im;
    run.ops = ops;
    int n = 0;
    for (; n < count && n < PAIR_LIMIT; ++n) {
        const Draw *d = ops[n].draw;
        // A synthesized pair has no source dictionary. Its two marks
        // share a path and transform, so the pen bounds enclose both.
        // Mask evaluation can resolve objects and must stay on the owner.
        if (d->kind != FORM || !d->child->knockout || d->child->object.kind) break;
        const Draw *fill = d->child->first, *pen = d->child->last;
        if (!fill || !pen || fill->kind != FILL || pen->kind != STROKE || fill->next != pen ||
            fill->path.v != pen->path.v || d->ink.mask || pen->ink.mask || fill->ink.mask)
            break;
        Placed stroke = {pen, concat(ops[n].ctm, pen->ctm), ops[n].ctm, ops[n].bounds};
        Box b;
        if (!mark_bounds(stroke, &b)) break;
        b = nonempty(b) ? (Box){floor(b.x0), floor(b.y0), ceil(b.x1), ceil(b.y1)} : (Box){0};
        if ((b.x1 - b.x0) * (b.y1 - b.y0) > 65536) break;
        run.windows[n] = b;
    }
    if (n < PAIR_MIN || !begin_stream(r->pool)) return 0;
    enum { SLOTS = 32 };
    Ticket tickets[SLOTS];
    bool ok = true;
    for (int i = 0; ok && i < n; ++i) {
        // Wait for a slot before reuse, and for every previous write
        // which touches one of our pixels. Even fractional edges count.
        for (int j = i > SLOTS ? i - SLOTS : 0; j < i; ++j) {
            if (i - j < SLOTS && !nonempty(intersect(run.windows[i], run.windows[j]))) continue;
            if (!receive_ticket(r->pool, &tickets[j % SLOTS])) {
                ok = false;
                break;
            }
            run.windows[j] = (Box){0};
        }
        if (ok) submit(r->pool, &tickets[i % SLOTS], pair_job, &run, i, false);
    }
    return finish_stream(r->pool) && ok ? n : -1;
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
static bool copy_layer(Renderer *r, Frame *im, Placed op);
static Box reached(const Placed *op, Box page);
static bool clip_layer(Renderer *r, Frame *im, const Placed *ops, int count, const Clip *outer, bool heavy);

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
static Shared shared_clip(const Placed *ops, int at, int count)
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
    const int steps = s.first ? NEAR : INT_MAX;
    Draw all = {.clip = c};
    Placed cut = {&all, ops[at].base, ops[at].base, ops[at].bounds};
    Box b;
    if (!c || (s.first && !within(ops + at - 1, c, cut.base, NEAR)) ||
        !within(ops + at, c, cut.base, steps) || rectangular_clip(&cut, &b))
        return s;
    s.clip = c;
    while (s.first && within(ops + s.first - 1, c, cut.base, NEAR)) --s.first;
    while (s.end < count && within(ops + s.end, c, cut.base, steps)) ++s.end;
    return s;
}

// The quick painters of a stack of clips, one within the other with a mark in each, know only
// boxes around it. Below other clips the general sweep cuts all areas exactly, but it takes up
// to a third of a millisecond for each level. A longer stack goes into a layer below its first
// clip: the share of a pixel that this one and those around it leave is found in one go.
static Shared shared_frame(const Placed *ops, int count)
{
    enum { LONG = 1000 };
    Shared s = {NULL, 0, count};
    const Clip *first = ops->draw->clip;
    int i = 1;
    if (count <= LONG || !first || !first->parent) return s;
    while (i < count && ops[i].draw->clip == first) ++i;
    Draw all = {.clip = first->parent};
    Placed frame = {&all, ops->base, ops->base, ops->bounds};
    Box b;
    if (i == count || !ops[i].draw->clip || ops[i].draw->clip->parent != first || rectangular_clip(&frame, &b)) return s;
    for (; i < count; ++i)
        if (!within(ops + i, first, ops->base, INT_MAX)) return s;
    s.clip = first;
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

// Count the work an opened form would expose. A smooth shading
// does not repeat a pattern cell, and a group alone can be tiny.
static bool heavy_form(const Program *form, int *left)
{
    for (const Draw *d = form->first; d; d = d->next) {
        if (--*left <= 0 || d->path.n > 8192 || (d->ink.pattern && !d->ink.pattern->shading.kind)) return true;
        if (d->kind == FORM && heavy_form(d->child, left)) return true;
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

// Whether a shading has a colour everywhere: between two different points, or two
// circles one inside the other, and on beyond them.
static bool endless(File *file, Obj shading)
{
    double type = get(file, shading, "ShadingType").num, v[6];
    int n = type == 2 ? 2 : 3;
    Obj extend = get(file, shading, "Extend");
    if ((type != 2 && type != 3) || field(shading, "BBox").kind || extend.kind != ARRAY ||
        !word(item(extend, 0), "true") || !word(item(extend, 1), "true") ||
        !numbers(get(file, shading, "Coords"), v, 2 * n))
        return false;
    double x = v[n] - v[0], y = v[n + 1] - v[1], far = x * x + y * y;
    return n == 2 ? far > 0 : v[2] >= 0 && v[5] >= 0 && (v[5] - v[2]) * (v[5] - v[2]) > far;
}

// A mark that hides whatever has been painted before it.
static bool hides_all(File *file, const Frame *im, const Placed *op, int *points)
{
    const Draw *d = op->draw;
    const Box all = {1e-6, 1e-6, im->w - 1e-6, im->h - 1e-6};
    if ((d->kind != FILL && d->kind != SHADING) || d->ink.alpha != 1 || d->ink.mode != NORMAL || d->ink.mask ||
        d->ink.pattern || !contains(op->bounds, all))
        return false;
    if (d->kind == FILL && ((*points -= d->path.n) < 0 || !surrounds(d->path, op->ctm, d->even, all))) return false;
    for (const Clip *c = d->clip; c; c = c->parent)
        if ((*points -= c->path.n) < 0 || !surrounds(c->path, concat(op->base, c->ctm), c->even, all)) return false;
    return d->kind == FILL || endless(file, d->resource);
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
        } else if (d->kind != FILL && d->kind != STROKE && d->kind != IMAGE) return false;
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
    if (ok) ok = transparency_over(r->file, im, &black, (List){list.v + first, end - first, end - first, 0});
    mem_free(black.data);
    int tail = list.n - end;
    return ok && (!tail || render_marks(r, im, (List){list.v + end, tail, tail, 0}, arena, false, NULL));
}

static bool opaque_image(File *file, const Draw *d)
{
    return !d->samples && !field(d->resource, "SMask").kind && !field(d->resource, "Mask").kind &&
           !(get(file, d->resource, "SMaskInData").num > 0) && !word(get(file, d->resource, "ImageMask"), "true");
}

// The pixels that one mark surely fills with opaque paint. What is less than a
// pixel from the edge of the page is on it.
static Box filled(File *file, const Placed *op, Box page)
{
    const Draw *d = op->draw;
    const Ink ink = d->ink;
    const Box none = {0};
    Box b = {0, 0, 1, 1}, clip;
    if (ink.mode != NORMAL || ink.alpha != 1 || ink.mask || ink.pattern || !matrix_ok(op->ctm) ||
        !rectangular_clip(op, &clip))
        return none;
    if (d->kind == SHADING) {
        if (!endless(file, d->resource)) return none;
    } else if (axial(op->ctm) && (d->kind == IMAGE ? opaque_image(file, d) : d->kind == FILL && path_box(d->path, &b)))
        clip = intersect(clip, mapped_box(op->ctm, b));
    else return none;
    b = (Box){ceil(clip.x0 - 1e-6), ceil(clip.y0 - 1e-6), floor(clip.x1 + 1e-6), floor(clip.y1 + 1e-6)};
    if (b.x0 <= 1) b.x0 = page.x0;
    if (b.y0 <= 1) b.y0 = page.y0;
    if (b.x1 >= page.x1 - 1) b.x1 = page.x1;
    if (b.y1 >= page.y1 - 1) b.y1 = page.y1;
    return nonempty(b) ? b : none;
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

enum { ZONES = 8 };
typedef struct {
    Box box[ZONES];
    int n;
} Zones;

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

// Whether a mark shows pictures, which take long to load.
static bool pictured(const Draw *d, int depth, int *left)
{
    if (d->kind == IMAGE || d->ink.mask || depth > 8 || --*left < 0) return true;
    if (d->kind == FORM)
        for (const Draw *p = d->child->first; p; p = p->next)
            if (pictured(p, depth + 1, left)) return true;
    return false;
}

// To multiply with white paper is the same as to paint on nothing that is laid
// on the paper later. The other modes only need to know that where nothing opaque
// is below them. So all else can go straight onto the paper. False if only the
// compositor should paint: fine strokes, see transparency_required(), and marks that
// may have pictures in common, which it loads once.
static bool on_paper(File *file, List list, Box page, Zones *open)
{
    int left = 65536, pictures = 0;
    Box solid = {0};
    *open = (Zones){0};
    for (int i = 0, seen = 0; i < list.n; ++i) {
        const Draw *d = list.v[i].draw;
        bool apart = d->child && d->child->group && d->child->isolated;
        if ((d->ink.mode == NORMAL || d->ink.mode == MULTIPLY) &&
            (!d->child || apart || !blended(d->child, true, 0, &left)))
            continue;
        if (d->ink.mode == DIFFERENCE) return false;
        for (; seen < i; ++seen) {
            Box b = filled(file, list.v + seen, page);
            if (extent(b) > extent(solid)) solid = b;
        }
        Box b = reached(list.v + i, page), c = intersect(b, solid);
        int some = 256;
        bool picture = pictured(d, 0, &some);
        if (picture && ++pictures > 1) return false;
        if (contains(solid, b)) continue;
        if (!nonempty(c) || picture) {
            add_zone(open, b);
            continue;
        }
        add_zone(open, (Box){b.x0, b.y0, b.x1, c.y0});
        add_zone(open, (Box){b.x0, c.y1, b.x1, b.y1});
        add_zone(open, (Box){b.x0, c.y0, c.x0, c.y1});
        add_zone(open, (Box){c.x1, c.y0, b.x1, c.y1});
    }
    return true;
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
        if (direct && !stack && 2 * size <= extent(page) &&
            page_marks(r, im, open.n ? outside(list, page, &open, arena) : list, arena, true, NULL)) {
            bool ok = true;
            for (int i = 0; ok && i < open.n; ++i) ok = transparency_page(r->file, im, list, open.box + i);
            if (ok) return true;
        }
        r->cells = r->copied = 0;
        if (over_group(r, im, list, arena, true) || transparency_page(r->file, im, list, NULL)) return true;
        // Shadings and patterns of them, with paths between them.
        if (mesh_layers(r->file, im, list.v, list.n, true, NULL)) return true;
        if (!paper) return over_group(r, im, list, arena, false);
        if (!stack) return false;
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
    while (++i < list.n && (boxed(list.v + i, &box) || !shared_clip(list.v + i, 1, list.n - i).clip)) {}
    return i;
}

// Draws the picture at i, together with some behind it if they are alike. Those before end can be
// made ahead of their turn. Returns their number, or 0 on failure.
static int pictures(Renderer *r, Frame *im, List list, int i, int end, Album **album)
{
    if (album_picture(album, r->file, im, list.v, i, end)) return 1;
    const int n = list.n - i >= 4 ? image_run(r->file, im, list.v + i, list.n - i) : 0;
    if (n) return n > 0 ? n : 0;
    return image_layer(r->file, im, list.v + i) || (list.v[i].draw->ink.mask && copy_layer(r, im, list.v[i]));
}

static bool render_in_order(Renderer *r, Frame *im, List list, Arena *arena, bool clear, const Byte *initial,
                            Waiting *wait)
{
    int first = initial ? list.prefix : 0, ordinary = 0, large = 0, next_mask = 0, single = 0, alone = 0;
    const Clip *intricate = NULL;
    const Placed *box = NULL;
    for (int i = first; i < list.n;) {
        if (!(++r->steps & 15) && weary(r)) return false;
        bool layer = i >= large && !boxed(list.v + i, &box) && heavy_layer(list.v + i, list.n - i);
        bool skip_clip = layer || i < ordinary || (intricate && list.v[i].draw->clip == intricate);
        int clipped = skip_clip ? 0 : clip_run(list.v + i, list.n - i);
        // The joint sweep stops at a mark that it does not know. If that one has a
        // clip in common with those before it, they go into a layer together.
        Shared shared = {0};
        if (i >= large) {
            shared = shared_frame(list.v + i, clipped);
            if (!shared.clip) shared = shared_clip(list.v + i, clipped ? clipped : 1, list.n - i);
        }
        if (shared.clip) clipped = shared.first;
        if (clipped > r->together) clipped = r->together;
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
            int done = clipped == 1 ? repeat_run(r->pool, im, list.v + i, 1) : 0;
            if (!done && (done = clip_sequence(r->pool, im, list.v + i, clipped)) == 2) {
                // It would be too much work for the next marks as well.
                intricate = list.v[i].draw->clip;
                done = 0;
            }
            if (done < 0) r->crowded = clipped > FEW;
            if (done < 0) return false;
            clear = false;
            initial = NULL;
            // A form can contain marks that only the ordinary painters know.
            if (done) i += clipped;
            else ordinary = i + clipped;
            first = i;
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
        bool form = list.v[i].draw->kind == FORM;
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
                !direct_pattern_fill(r, im, list.v + i) && !copy_layer(r, im, list.v[i]))
                return false;
            first = ++i;
            continue;
        }
        if (image) {
            const double before = spent(r, 0);
            if (i >= alone) alone = i < large ? large : one_by_one(list, i);
            const int n = pictures(r, im, list, i, alone, &wait->album);
            if (!n) return false;
            // Whoever reads a huge picture needs that long. It says nothing about our painters.
            const double time = spent(r, 0) - before;
            if (time > .1) r->begun[0] += time;
            first = (i += n);
            continue;
        }
        if (form) {
            const Program *p = d->child;
            if (p->knockout && !p->object.kind && list.n - i >= PAIR_MIN) {
                int n = paint_pairs(r, im, list.v + i, list.n - i);
                if (n < 0) return false;
                if (n) {
                    first = (i += n);
                    continue;
                }
            }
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
            // What blends nothing can be painted like the page itself.
            int left = 65536;
            bool simple = p->group && d->ink.mode == NORMAL && !p->knockout && !blended(p, false, 0, &left) &&
                          !repeated_field(r->file, list.v + i);
            if (simple && copy_layer(r, im, list.v[i])) {
                first = ++i;
                continue;
            }
            if (!(p->group && transparency_form(r->file, im, list.v[i])) && !blend_form(r->file, im, list.v + i) &&
                !copy_layer(r, im, list.v[i]) && (p->group || !transparency_form(r->file, im, list.v[i])))
                return false;
            first = ++i;
            continue;
        }
        if (composite) {
            if (pattern && d->ink.pattern->shading.kind) {
                if (!shade_pattern(r->file, im, list.v + i)) return false;
            } else if (!blend_shape(r->file, im, list.v + i) && !copy_layer(r, im, list.v[i])) return false;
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
            // Only copy_layer() knows all kinds of masks.
            first = i++;
            while (i < list.n && !d->ink.mask_options && !list.v[i].draw->ink.mask_options &&
                   triangle_mesh(r->file, list.v[i].draw))
                ++i;
            if (!mesh_layers(r->file, im, list.v + first, i - first, false, NULL) &&
                !(i - first == 1 && d->ink.mask && copy_layer(r, im, list.v[first])))
                return false;
            first = i;
            continue;
        }
        if (shading) {
            if (!shade_layer(r->file, im, list.v + i) && !(d->ink.mask && copy_layer(r, im, list.v[i]))) return false;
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
    int left = 65536;
    if (!axial(world) || !matrix_ok(world) || !invert(world, &back) || blended(p, false, 0, &left)) return false;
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

// Draw the cells of a pattern one after the other over what is in the frame.
// Cells that do not overlap are added up, each against the same backdrop:
// then no seam shows where two of them share a pixel.
static bool pattern_cells(Renderer *r, Frame *im, const Program *p, Matrix world)
{
    enum { MAX_CELLS = 4096 };
    int left = 65536;
    Matrix back;
    if (!p->complete || !p->pattern || !matrix_ok(world) || blended(p, false, 0, &left) || !invert(world, &back))
        return false;
    Box seen = mapped_box(back, (Box){0, 0, im->w, im->h});
    double i0 = ceil((seen.x0 - p->box.x1) / p->dx), i1 = floor((seen.x1 - p->box.x0) / p->dx);
    double j0 = ceil((seen.y0 - p->box.y1) / p->dy), j1 = floor((seen.y1 - p->box.y0) / p->dy);
    if (!(fabs(i0) < 0x1p52 && fabs(j0) < 0x1p52)) return false;
    if (i0 > i1 || j0 > j1) return true;
    if (image_repeat(r->file, im, p, world, (Box){0, 0, im->w, im->h}, 1) ||
        repeat_picture(r->pool, r, pattern_cells, im, p, world))
        return true;
    if (!(i1 - i0 < MAX_CELLS && j1 - j0 < MAX_CELLS && (i1 - i0 + 1) * (j1 - j0 + 1) <= MAX_CELLS)) return false;
    bool apart = p->box.x1 - p->box.x0 <= p->dx * (1 + 1e-6) && p->box.y1 - p->box.y0 <= p->dy * (1 + 1e-6);
    bool upright = axial(world), ok = true;
    // A single upright cell (or one uncut cell covering the frame) needs
    // neither a backdrop copy nor an accumulator.
    if (i0 == i1 && j0 == j1 && upright) {
        Matrix m = concat(world, (Matrix){1, 0, 0, 1, i0 * p->dx, j0 * p->dy});
        Box b = intersect(mapped_box(m, p->box), (Box){0, 0, im->w, im->h});
        if (!nonempty(b)) return true;
        List list = {0};
        Arena arena = {0};
        ok = ++r->cells <= 1 << 16 && place(&list, p, m, b) && mark_cell_images(&arena, &list) &&
             render_marks(r, im, list, &arena, false, NULL);
        mem_free(list.v);
        reset(&arena);
        return ok;
    }
    if (p->box.x1 - p->box.x0 <= p->dx && p->box.y1 - p->box.y0 <= p->dy && contains(p->box, seen)) {
        List list = {0};
        Arena arena = {0};
        ok = ++r->cells <= 1 << 16 && place(&list, p, world, (Box){0, 0, im->w, im->h}) &&
             render_marks(r, im, list, &arena, false, NULL);
        mem_free(list.v);
        reset(&arena);
        return ok;
    }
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

// The light of a soft mask at each pixel of a window, whatever its group holds.
// blend.c reads the usual ones, the others are drawn like any group: on the
// colour that /BC gives, or on black and on white to find the opacity.
static bool all_white_marks(const List *list)
{
    for (int i = 0; i < list->n; ++i) {
        const Draw *d = list->v[i].draw;
        if (d->ink.mode != NORMAL || d->ink.mask || d->ink.pattern) return false;
        if (d->kind == FILL || d->kind == STROKE) {
            if (d->ink.color.r != 1 || d->ink.color.g != 1 || d->ink.color.b != 1) return false;
        } else if (d->kind == LETTERS) {
            for (const Letters *l = d->letters; l; l = l->next)
                for (int k = 0; k < l->n; ++k) {
                    Color c = l->v[k].hand->color;
                    if (c.r != 1 || c.g != 1 || c.b != 1) return false;
                }
        } else return false;
    }
    return true;
}

static bool mask_light(Renderer *r, Frame *light, const Ink *ink, Matrix base, float lut[256])
{
    size_t size = 3 * (size_t)light->w * light->h;
    memset(light->data, 0, size);
    if (blend_mask(r->file, light, *ink, base, lut)) return true;
    const Program *p = ink->mask;
    Obj o = ink->mask_options ? *ink->mask_options : (Obj){0};
    Obj transfer = get(r->file, o, "TR");
    bool alpha = name(get(r->file, o, "S"), "Alpha");
    int left = 65536;
    if ((transfer.kind && !name(transfer, "Identity")) || p->knockout || blended(p, false, 0, &left)) return false;
    double v[3] = {0};
    if (!alpha) mask_paper(r->file, *ink, v);
    for (int i = 0; i < 256; ++i) lut[i] = i / 255.f;
    Byte vr = channel(v[0]), vg = channel(v[1]), vb = channel(v[2]);
    if (vr == vg && vg == vb) {
        if (vr) memset(light->data, vr, size);
    } else
        for (size_t i = 0; i < size; i += 3) {
            light->data[i] = vr;
            light->data[i + 1] = vg;
            light->data[i + 2] = vb;
        }
    Matrix inside = concat(base, concat(ink->mask_ctm, p->matrix));
    if (p->complete && axial(inside) && matrix_ok(inside)) {
        Box box = intersect(mapped_box(inside, p->box), (Box){0, 0, light->w, light->h});
        if (!nonempty(box)) return true;
        List list = {0};
        Arena arena = {0};
        bool ok = place(&list, p, inside, box);
        if (ok && (!alpha || all_white_marks(&list))) {
            ok = render_marks(r, light, list, &arena, false, NULL);
            mem_free(list.v);
            reset(&arena);
            return ok;
        }
        if (ok) {
            Frame white = {.w = light->w, .h = light->h, .data = mem_new(size, 1)};
            ok = white.data != NULL;
            if (ok) {
                memset(white.data, 255, size);
                ok = render_marks(r, light, list, &arena, false, NULL) &&
                     render_marks(r, &white, list, &arena, false, NULL);
            }
            for (size_t i = 0; ok && i < size; i += 3)
                light->data[i] = light->data[i + 1] = light->data[i + 2] =
                    (Byte)(255 - (white.data[i + 1] - light->data[i + 1]));
            mem_free(white.data);
        }
        mem_free(list.v);
        reset(&arena);
        return ok;
    }
    Draw group = {.kind = FORM, .ctm = ink->mask_ctm, .child = (Program *)p, .ink = {.alpha = 1}, .stroke_alpha = 1};
    Placed op = {&group, concat(base, ink->mask_ctm), base, {0, 0, light->w, light->h}};
    if (!alpha) return copy_layer(r, light, op);
    Frame white = {.w = light->w, .h = light->h, .data = mem_new(size, 1)};
    bool ok = white.data != NULL;
    if (ok) {
        memset(white.data, 255, size);
        ok = copy_layer(r, light, op) && copy_layer(r, &white, op);
    }
    for (size_t i = 0; ok && i < size; i += 3)
        light->data[i] = light->data[i + 1] = light->data[i + 2] =
            (Byte)(255 - (white.data[i + 1] - light->data[i + 1]));
    mem_free(white.data);
    return ok;
}

// Whether the marks of a plain form without an opacity of their own surely
// have that of the form. A state that sets an opacity of 1 leaves no trace.
static bool inherits(File *f, const Draw *d, const Program *p, int depth, int *left)
{
    if (depth > 64 || !unambiguous(f, p, &d->ink, d->stroke_alpha)) return false;
    for (const Draw *q = p->first; q; q = q->next)
        if (--*left < 0 || (q->kind == FORM && !q->child->group && !inherits(f, d, q->child, depth + 1, left)))
            return false;
    return true;
}

// Give the opacity of a plain form to its marks. The parser has made groups of
// the fills with outlines.
static bool dim(List *list, const Draw *form, Arena *arena)
{
    Draw *own = take(arena, (size_t)list->n + 1, sizeof *own);
    for (int i = 0; own && i < list->n; ++i) {
        Draw *q = own + i;
        *q = *list->v[i].draw;
        if (q->kind == POINTS || q->kind == BATCH) return false;
        if (q->ink.alpha == 1) q->ink.alpha = q->kind == STROKE ? form->stroke_alpha : form->ink.alpha;
        if (q->stroke_alpha == 1)
            q->stroke_alpha = q->kind == FORM && q->child->glyph ? form->ink.alpha : form->stroke_alpha;
        list->v[i].draw = q;
    }
    return own != NULL;
}

// A part of the page, a copy of it with other marks on top, and how much of the copy
// is to be seen: also by a picture of the outline, and by a mask.
enum { REVEALED = 32 };
typedef struct {
    Frame *im, *copy;
    const Frame *shape, *light;
    int x0, y0;
    float alpha;
    const float *lut;
} Reveal;

static bool copy_rows(void *arg, int band, int slot)
{
    (void)slot;
    const Reveal *r = arg;
    const size_t w = (size_t)r->copy->w;
    for (int y = band * REVEALED; y < r->copy->h && y < (band + 1) * REVEALED; ++y)
        memcpy(r->copy->data + 3 * (size_t)y * w, r->im->data + 3 * ((size_t)(y + r->y0) * r->im->w + r->x0), 3 * w);
    return true;
}

static bool reveal_rows(void *arg, int band, int slot)
{
    (void)slot;
    const Reveal *r = arg;
    const int w = r->copy->w;
    for (int y = band * REVEALED; y < r->copy->h && y < (band + 1) * REVEALED; ++y) {
        const size_t at = 3 * (size_t)y * w;
        const Byte *c = r->copy->data + at, *s = r->shape->data ? r->shape->data + at : NULL,
                   *l = r->light->data ? r->light->data + at : NULL;
        Byte *q = r->im->data + 3 * ((size_t)(y + r->y0) * r->im->w + r->x0);
        float a = r->alpha;
        if (!s && !l) {
            if (a == 1) memcpy(q, c, 3 * (size_t)w);
            else
                for (int i = 0; i < 3 * w; ++i) q[i] = (Byte)(q[i] + a * (c[i] - q[i]) + .5f);
            continue;
        }
        if (s && !l && a == 1.f) {
            for (int x = 0; x < w; ++x) {
                Byte sv = s[3 * x];
                if (!sv) continue;
                int i = 3 * x;
                if (sv == 255) {
                    q[i] = c[i];
                    q[i + 1] = c[i + 1];
                    q[i + 2] = c[i + 2];
                } else {
                    float f = sv * (1.f / 255.f);
                    q[i] = (Byte)(q[i] + f * (c[i] - q[i]) + .5f);
                    q[i + 1] = (Byte)(q[i + 1] + f * (c[i + 1] - q[i + 1]) + .5f);
                    q[i + 2] = (Byte)(q[i + 2] + f * (c[i + 2] - q[i + 2]) + .5f);
                }
            }
            continue;
        }
        for (int x = 0; x < w; ++x) {
            a = r->alpha * (s ? s[3 * x] / 255.f : 1);
            if (l) a *= r->lut[(30 * l[3 * x] + 59 * l[3 * x + 1] + 11 * l[3 * x + 2] + 50) / 100];
            if (a > 0)
                for (int i = 3 * x; i < 3 * x + 3; ++i) q[i] = (Byte)(q[i] + a * (c[i] - q[i]) + .5f);
        }
    }
    return true;
}

// What nothing else can draw, as long as it is not blended: groups and marks
// with any soft mask, patterns with pictures or shadings in their cells, and
// patterns that show through a picture. It is drawn on a copy of the
// backdrop. Shape, opacity and mask then say how much of the copy is seen.
static bool copy_layer(Renderer *r, Frame *im, Placed op)
{
    const Draw *d = op.draw;
    const Program *p = d->ink.pattern;
    const Program *form = d->kind == FORM ? d->child : NULL;
    int left = 65536;
    if ((d->ink.mode != NORMAL && (form || p)) || !matrix_ok(op.ctm)) return false;
    // What a group blends within itself needs its own opacity, unless it is
    // open to the backdrop.
    bool spread = form && !form->group && (d->ink.alpha != 1 || d->stroke_alpha != 1);
    if (form && (!form->complete || form->knockout || (form->isolated && blended(form, false, 0, &left)) ||
                 (!form->group && d->ink.mask) || (spread && !inherits(r->file, d, form, 0, &left))))
        return false;
    if (!d->ink.alpha && !spread) return true;
    Matrix inside = form ? concat(op.ctm, form->matrix) : op.ctm;
    if (!matrix_ok(inside)) return false;
    Box box = op.bounds;
    if (d->kind == IMAGE) box = intersect(box, mapped_box(op.ctm, (Box){0, 0, 1, 1}));
    else if (form) box = intersect(box, clip_area(inside, form->box));
    else if (d->kind != SHADING && !mark_bounds(op, &box)) return false;
    for (const Clip *c = d->clip; c; c = c->parent) {
        Matrix m = concat(op.base, c->ctm);
        Box b;
        if (matrix_ok(m) && axial(m) && path_box(c->path, &b)) box = intersect(box, clip_area(m, b));
    }
    if (form) {
        // Often there is far less in a form than its box has room for.
        Box marks = {INFINITY, INFINITY, -INFINITY, -INFINITY};
        const Draw *q = form->first;
        for (int n = 0; q && n < 4096; q = q->next, ++n) {
            Placed one = {q, concat(inside, q->ctm), inside, box};
            Box b = reached(&one, box);
            if (nonempty(b)) marks = hull(marks, b);
        }
        if (!q) box = intersect(box, marks);
    }
    if (!nonempty(box)) return true;
    // A pixel more on each side for pictures that are thinner than one.
    box = intersect((Box){floor(box.x0) - 1, floor(box.y0) - 1, ceil(box.x1) + 1, ceil(box.y1) + 1},
                    (Box){0, 0, im->w, im->h});
    if (!nonempty(box)) return true;
    int x0 = (int)box.x0, y0 = (int)box.y0, w = (int)box.x1 - x0, h = (int)box.y1 - y0;
    size_t area = (size_t)w * h;
    if (area > (1u << 25) || (r->copied += area) > (size_t)1 << 30) return false;
    Frame copy = {.w = w, .h = h, .data = mem_new(area, 3)}, shape = {.w = w, .h = h}, light = {.w = w, .h = h};
    Matrix shift = {1, 0, 0, 1, -x0, -y0}, base = concat(shift, op.base);
    Box window = {0, 0, w, h};
    Arena arena = {0};
    Builder path = {0};
    float lut[256];
    Draw mark = *d;
    mark.next = NULL;
    Placed at = {&mark, concat(shift, op.ctm), base, intersect(window, mapped_box(shift, op.bounds))};
    bool ok = copy.data != NULL;
    Reveal all = {im, &copy, &shape, &light, x0, y0, spread ? 1 : (float)d->ink.alpha, lut};
    const int bands = (h + REVEALED - 1) / REVEALED;
    Pool *pool = area < 1 << 14 ? NULL : r->pool;
    ok = ok && parallel(pool, bands, copy_rows, &all);
    Box within;
    if (form && axial(inside) && rectangular_clip(&op, &within)) {
        // The marks themselves end at an upright box.
        window = intersect(window, mapped_box(shift, intersect(within, mapped_box(inside, form->box))));
    } else if (ok && (p || form)) {
        // The outline of the mark, or the box of the form, within the clips.
        shape.data = mem_zero(area, 3);
        ok = shape.data != NULL;
        mark.ink = (Ink){.color = {1, 1, 1}, .alpha = 1};
        if (ok && form) {
            ok = rectangle(&path, form->box.x0, form->box.y0, form->box.x1 - form->box.x0, form->box.y1 - form->box.y0);
            mark.kind = FILL;
            mark.even = false;
            mark.path = view_path(&path);
            at.ctm = concat(shift, inside);
        }
        ok = ok && render_marks(r, &shape, (List){&at, 1, 1, 0}, &arena, false, NULL);
    }
    if (ok && form) {
        List list = {0};
        ok = place(&list, form, concat(shift, inside), window) && (!spread || dim(&list, d, &arena)) &&
             render_marks(r, &copy, list, &arena, false, NULL);
        mem_free(list.v);
    } else if (ok && p) {
        ok = rectangle(&path, 0, 0, w, h);
        Draw fill = {.kind = FILL, .ctm = IDENTITY, .path = view_path(&path), .ink = d->ink};
        fill.ink.alpha = 1;
        fill.ink.mask = NULL;
        Placed whole = {&fill, IDENTITY, base, window};
        ok = ok && (p->shading.kind ? shade_pattern(r->file, &copy, &whole)
                    : p->rich       ? pattern_cells(r, &copy, p, concat(base, p->matrix))
                                    : tile_fill(r->pool, &copy, &whole));
    } else if (ok) {
        if (!d->ink.mask) ok = false;  // nothing here that the others do not know
        mark.ink.alpha = 1;
        mark.ink.mask = NULL;
        mark.ink.mask_options = NULL;
        ok = ok && render_marks(r, &copy, (List){&at, 1, 1, 0}, &arena, false, NULL);
    }
    if (ok && d->ink.mask) {
        light.data = mem_new(area, 3);
        ok = light.data && mask_light(r, &light, &d->ink, base, lut);
    }
    ok = ok && parallel(pool, bands, reveal_rows, &all);
    reset(&arena);
    clear_path(&path);
    mem_free(copy.data);
    mem_free(shape.data);
    mem_free(light.data);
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

static bool inner_clips(Arena *arena, Inners *s, const Clip *c, const Clip **inner)
{
    const int top = s->outer ? s->outer->depth : 0, n = c ? c->depth - top : 0;
    *inner = NULL;
    if (n <= 0) return true;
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

// One after the other, marks under one clip shine through each other at its
// edge, where each covers only a part of a pixel. clip.c cuts them all exactly,
// but not everything and not at any price. The others are painted without the
// clip on a copy, and the clip says how much of the copy is seen. If false,
// nothing was painted.
static bool clip_layer(Renderer *r, Frame *im, const Placed *ops, int count, const Clip *outer, bool heavy)
{
    Box box = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < count; ++i)
        box = hull(box, count == 1 ? reached(ops, (Box){0, 0, im->w, im->h}) : ops[i].bounds);
    for (const Clip *c = outer; c; c = c->parent) {
        Draw inside = {.kind = FILL, .path = c->path, .ink = {.alpha = 1}};
        Placed at = {&inside, concat(ops->base, c->ctm), ops->base, box};
        if (!matrix_ok(at.ctm) || !mark_bounds(at, &box)) return false;
    }
    box = intersect((Box){floor(box.x0), floor(box.y0), ceil(box.x1), ceil(box.y1)}, (Box){0, 0, im->w, im->h});
    if (!nonempty(box)) return true;
    int x0 = (int)box.x0, y0 = (int)box.y0, w = (int)box.x1 - x0, h = (int)box.y1 - y0;
    size_t area = (size_t)w * h;
    bool painted = count > 1 && ops->draw->clip == outer->parent;
    // One mark alone comes here because nobody else knows it.
    if (r->layers >= (count > 1 ? CLIPS : 2 * CLIPS) || (painted && !contains(ops->bounds, box))) return false;
    if (area > (1u << 25) || r->copied + area > (size_t)1 << 30) return false;
    r->copied += area;
    r->steps |= 15;  // layers take long: ask the clocks before the next mark
    ++r->layers;
    Frame copy = {.w = w, .h = h, .data = mem_new(area, 3)}, shape = {.w = w, .h = h, .data = mem_zero(area, 3)};
    Matrix shift = {1, 0, 0, 1, -x0, -y0}, base = concat(shift, ops->base);
    Box window = {0, 0, w, h};
    Arena arena = {0};
    Builder path = {0};
    Draw *own = take(&arena, (size_t)count, sizeof *own);
    Placed *marks = take(&arena, (size_t)count, sizeof *marks);
    bool ok = copy.data && shape.data && own && marks && rectangle(&path, 0, 0, w, h);
    if (ok && painted) {
        // The first mark painted the clip. Apply its edge only once,
        // after the marks inside it, just as for a separate clipped fill.
        Color c = ops->draw->ink.color;
        solid_frame(&copy, (Byte[]){channel(c.r), channel(c.g), channel(c.b)});
        ++ops;
        --count;
        heavy = heavy_layer(ops, count);
    } else {
        for (int y = 0; ok && y < h; ++y)
            memcpy(copy.data + 3 * (size_t)y * w, im->data + 3 * ((size_t)(y + y0) * im->w + x0), 3 * (size_t)w);
    }
    bool form = false, same = true;
    const Clip *seen = outer, *inner = NULL;
    Inners inners = {.outer = outer};
    for (int i = 0; ok && i < count; ++i) {
        own[i] = *ops[i].draw;
        if (own[i].clip != seen) {
            seen = own[i].clip;
            ok = inner_clips(&arena, &inners, seen, &inner);
        }
        own[i].clip = inner;
        form |= own[i].kind == FORM && !own[i].child->isolated && !own[i].child->knockout;
        Matrix m = concat(ops[i].base, own[i].ctm);
        bool original = !memcmp(&ops[i].ctm, &m, sizeof m);
        same &= original && !memcmp(&ops[i].bounds, &ops->bounds, sizeof ops->bounds);
        marks[i] =
            (Placed){own + i, concat(shift, ops[i].ctm), base, intersect(window, mapped_box(shift, ops[i].bounds))};
        if (original && !inner && own[i].kind == FILL && own[i].stamp) framed_letter(&arena, own + i, marks + i);
    }
    mem_free(inners.v);
    if (ok) {
        Draw all = {.kind = FILL,
                    .ctm = IDENTITY,
                    .clip = outer,
                    .path = view_path(&path),
                    .ink = {.color = {1, 1, 1}, .alpha = 1}};
        Placed at = {&all, IDENTITY, base, window};
        const Clip *clip = all.clip;
        if (heavy) {
            Draw white = {.kind = FILL, .clip = clip->parent, .path = clip->path, .even = clip->even, .ink = all.ink};
            Placed mask = {&white, concat(base, clip->ctm), base, window};
            ok = matrix_ok(mask.ctm) &&
                 (clip->parent ? render_marks(r, &shape, (List){&mask, 1, 1, 0}, &arena, false, NULL)
                               : paint(r->pool, &shape, &mask, 1, false));
            if (!ok) memset(shape.data, 0, 3 * area);
        }
        if (!heavy || !ok) ok = render_marks(r, &shape, (List){&at, 1, 1, 0}, &arena, false, NULL);
        // Without the outer clip an upright form can be opened up,
        // under exactly the same conditions as an ordinary placement.
        List flat = {0}, inside = {marks, count, count, 0};
        if (ok && form && same) {
            for (int i = 0; i < count; ++i) own[i].next = i + 1 < count ? own + i + 1 : NULL;
            Program group = {.first = own, .last = own + count - 1, .complete = true};
            if (place(&flat, &group, base, marks->bounds)) inside = flat;
        }
        ok = ok && render_marks(r, &copy, inside, &arena, false, NULL);
        mem_free(flat.v);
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
    for (const Draw *d = notes->first; d; d = d->next) {
        Placed op = {d, concat(notes->matrix, d->ctm), notes->matrix, {0, 0, im->w, im->h}};
        if (!matrix_ok(op.ctm) || (!transparency_form(r->file, im, op) && !copy_layer(r, im, op))) return false;
    }
    return true;
}

// Only the painter of ordinary marks knows letters that are one mark together.
// Blending, any other clip than a box, and a program that is drawn as a whole
// need one for each. A page in parts is never blended as a whole.
static bool letters_only(List list, Box page, bool parts)
{
    bool some = false;
    Box b;
    for (int i = 0; i < list.n; ++i)
        if (list.v[i].draw->kind == LETTERS) {
            if (!rectangular_clip(list.v + i, &b)) return false;
            some = true;
        }
    return !some || parts || !transparency_required(list, page);
}
typedef enum { NO_NOTES, NOTES, NOTES_APART } Notes;
static bool place_page(Scene *s, List *list, Matrix m, Box page, Notes notes, bool parts)
{
    bool ok = true;
    for (int again = 0; again < 2; ++again) {
        list->n = list->prefix = 0;
        ok = ok && place(list, &s->page, m, page) && (notes != NOTES || place(list, &s->notes, m, page));
        if (!ok || again || letters_only(*list, page, parts)) break;
        ok = letters_apart(&s->marks, &s->page) && (notes == NO_NOTES || letters_apart(&s->arena, &s->notes));
    }
    for (int i = 0; ok && i < list->n; ++i) {
        const Draw *d = list->v[i].draw;
        ok = (!d->child || letters_apart(&s->arena, d->child)) &&
             (!d->ink.pattern || letters_apart(&s->arena, d->ink.pattern)) &&
             (!d->ink.mask || letters_apart(&s->arena, d->ink.mask));
    }
    return ok && (notes != NOTES_APART || letters_apart(&s->arena, &s->notes));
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

static int paint_part(void *arg, Scene *s)
{
    Ahead *a = arg;
    Box page = {0, 0, a->im->w, a->im->h};
    s->page.complete = true;
    if (!place_page(s, &a->list, a->page->ctm, page, NO_NOTES, true)) return -1;
    s->page.complete = false;
    const List l = next_marks(a);
    const bool all = needs_all(a, l, s);
    if (all && a->covered) return 2;
    if (all || !(a->begun || a->covered || s->promised)) {
        a->whole = a->begun;
        return 0;
    }
    a->r->contours.path = NULL;  // of a clip that will be gone
    bool ok = room_to_paint(a->im) && page_marks(a->r, a->im, l, &s->marks, !a->begun, NULL);
    a->r->contours.path = NULL;
    repeat_forget(a->r->pool);
    a->begun = true;
    if (!ok) a->whole = compositor(a);
    return ok ? 1 : -1;
}

static bool settle_part(void *arg, Scene *s)
{
    Ahead *a = arg;
    return dust_settle(s->dust, a->r->pool, a->im);
}

static bool paint_rest(Ahead *a, Scene *s)
{
    Renderer *r = a->r;
    int left = 65536;
    bool apart = blended(&s->notes, false, 0, &left);
    const Box page = {0, 0, a->im->w, a->im->h};
    if (!place_page(s, &a->list, a->page->ctm, page, apart ? NOTES_APART : NOTES, a->begun) || !room_to_paint(a->im))
        return false;
    const List l = a->begun ? next_marks(a) : a->list;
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
    if (clip_page(r->file, &page, im)) return true;
    FormCache **forms = NULL;
#ifndef EMIPDF_NO_CACHE
    forms = &r->forms;
#endif
    bool contiguous = false, plain_paths = false, whole = false, entire = false, closed = false;
    for (;;) {
        Scene scene = {0};
        Ahead ahead = {.r = r, .im = im, .page = &page};
        r->contours.path = NULL;
        r->contours.left = 1 << 22;
        r->cells = r->copied = 0;
        bool ok = interpret(&scene, r->file, &r->fonts, &page, forms, contiguous, plain_paths, closed,
                            whole ? (Painter){0} : (Painter){paint_part, settle_part, &ahead, entire});
        ok = ok && paint_rest(&ahead, &scene);
        bool fragments = scene.fragments != NULL || scene.miscut, packed = scene.packed;
        bool misled = scene.misled, oversized = scene.oversized, opened = scene.opened != NULL;
        mem_free(ahead.list.v);
        repeat_forget(r->pool);
        scene_free(&scene);
        if (ok) return true;
        mem_picture_free(im->data);
        im->data = NULL;
        if (weary(r)) return false;
        if (r->crowded && r->together > FEW) {
            r->together = FEW;
            continue;
        }
        // A failed boundary guess says nothing about the document.
        // First retry as one verified stream, then as ordinary paths.
        if (oversized && !plain_paths) contiguous = plain_paths = true;
        else if (misled && !entire) entire = true;
        else if (misled || ahead.whole) whole = true;
        else if ((fragments || packed) && !contiguous) contiguous = true;
        else if (packed && !plain_paths) contiguous = plain_paths = true;
        else if (opened && !closed) closed = true;
        else return false;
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
    for (int i = 0; i < d->count; ++i) {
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
    for (int i = 0; i < 3; ++i) r->begun[i] = 0, r->begun[i] = spent(r, i);
    r->together = INT_MAX;
    r->crowded = false;
    bool ok = draw_page(r, number, side, im) ||
              (!weary(r) && file_damaged(r->file) && start_over(r) && draw_page(r, number, side, im));
#ifndef EMIPDF_NO_CACHE
    active_fields = saved;
#endif
    return ok;
}
