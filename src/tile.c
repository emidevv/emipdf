// SPDX-License-Identifier: AGPL-3.0-or-later
// Normal tiling fills and strokes. Backdrop-dependent blend modes and
// soft masks belong to the compositing path.
#include "tile.h"
#include "repeat.h"
#include "periodic.h"
#include "blend.h"
#include "text.h"
#include "rect.h"
#include "mark.h"
#include <float.h>
#include <stdlib.h>
#include <string.h>

// The cache holds decisions, never samples from the output page. Interior
// bins identify an opaque paint; bins touching geometry retain an exact
// winding query. This works even when the CTM spans many orders of magnitude.
#define GRID 128
// A terminal square has area 1/1024 of a device pixel (4x finer than 8-bit
// output precision). Leaf and flat subtrees use exact Green's theorem instead.
#define MAX_SUBDIV 5
#define CLEAR 65534
#define BORDER 65535
#define MAX_CELLS 512
#define MAX_PAINTS 4096
#define COPIES 1024
#define MAX_CLIPS 32
#define MAX_CONTOUR 32768
#define MAX_OUTLINE 65536

typedef struct Tile Tile;
typedef CellEdge Segment;
typedef struct {
    double scale;
    int start[GRID + 1];
    Segment *edges;
} Index;
typedef struct {
    Segment *edges;
    int count;
    bool even, rect, ring;
    Box box, hole;
    Index *index;
} Region;
typedef struct {
    Region region;
    Box clip_box;
    bool has_clip_box, knocks_out_fill;
    Region *clips;
    int nclips;
    Tile *child;
    Matrix child_inv;
    double child_scale;
    Color ink;
    double alpha;
    Blend mode;
} Paint;
typedef struct {
    double a, b, c, d;
} Basis;
typedef struct {
    Basis b;
    PeriodicTable *table;
} TableSlot;
struct Tile {
    const Program *source;
    Matrix inverse;
    double scale, dx, dy, ix, iy;
    double max_dev_scale, min_dev_scale;
    bool need_mean;
    Box box;
    Paint *paint;
    int n, level, index;
    bool solid, has_trans, deep_trans, has_child, needed;
    Color mean;
    double alpha;
    PeriodicCell *periodic;
    TableSlot tables[16];
    int ntables;
    uint16_t *bin;
};
typedef struct {
    const Program *source;
    double max_scale;
} ScaleEntry;
typedef struct {
    Arena arena;
    Tile *tiles[MAX_CELLS];
    int n;
    ScaleEntry scales[MAX_CELLS];
    int nscales;
} Library;
typedef struct {
    double r, g, b, a;
} RGBA;
typedef struct {
    Color ink;
    double clear;
} Filtered;
typedef struct {
    Frame *im;
    BlendPixel *layer;
    Region path;
    Region clips[MAX_CLIPS];
    int nclips;
    Box clip;
    Tile *tile;
    Matrix transform;
    double scale, outer_alpha;
    Filtered *period;
    Byte *stamp;
    RGBA *phases;
    CellStencil *stencil;
    int nx, ny;
    Frame whole[2];  // what a pixel shows that lies all inside, on white and, if that can matter, on black paper
} JobData;

// Limit actual scan work before a difficult cell can monopolize the
// whole page. The counter belongs to one scan job at a time.
static _Thread_local uint64_t edge_visits;

static inline bool inside(Box r, double x, double y) { return x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1; }

static inline int strip(const Region *r, double y)
{
    double v = (y - r->box.y0) * r->index->scale;
    return v <= 0 ? 0 : v >= GRID ? GRID - 1 : (int)v;
}

static double norm(Matrix m)
{
    // Largest singular value of the linear transform.
    return 0.5 * (hypot(m.a + m.d, m.b - m.c) + hypot(m.a - m.d, m.b + m.c));
}

// Replicate a segment in just the horizontal strips that it can cross.
// The full contour remains available for rectangle intersection tests.
static void index_region(Arena *arena, Region *r)
{
#ifndef EMIPDF_NO_TILE_INDEX
    if (r->count < 16 || r->box.y1 - r->box.y0 < 1e-20) return;
    Index *map = take(arena, 1, sizeof *map);
    if (!map) return;
    r->index = map;
    *map = (Index){.scale = GRID / (r->box.y1 - r->box.y0)};
    for (int i = 0; i < r->count; ++i) {
        Segment e = r->edges[i];
        int j = strip(r, fmin(e.a.y, e.b.y)), k = strip(r, fmax(e.a.y, e.b.y));
        for (; j <= k; ++j) ++map->start[j + 1];
    }
    for (int i = 1; i <= GRID; ++i) map->start[i] += map->start[i - 1];
    map->edges = take(arena, (size_t)map->start[GRID], sizeof(Segment));
    if (!map->edges) {
        r->index = NULL;
        return;
    }
    int pos[GRID];
    memcpy(pos, map->start, sizeof pos);
    for (int i = 0; i < r->count; ++i) {
        Segment e = r->edges[i];
        int j = strip(r, fmin(e.a.y, e.b.y)), k = strip(r, fmax(e.a.y, e.b.y));
        for (; j <= k; ++j) map->edges[pos[j]++] = e;
    }
#else
    (void)arena;
    (void)r;
#endif
}

static bool build_region_from_flat(Arena *arena, Region *r, const Builder *flat, bool even, bool *empty)
{
    *r = (Region){0};
    if (flat->n < 2) {
        *empty = true;
        return true;
    }
    r->even = even;
    r->edges = take(arena, (size_t)flat->n, sizeof *r->edges);
    if (!r->edges) return false;
    Point first = flat->v[0].p, prev = first;
    Box b = {first.x, first.y, first.x, first.y};
    for (int i = 1; i < flat->n; ++i) {
        Vertex v = flat->v[i];
        if (v.verb == MOVE) {
            r->edges[r->count++] = (Segment){prev, first};
            first = v.p;
        } else r->edges[r->count++] = (Segment){prev, v.p};
        prev = v.p;
        b.x0 = fmin(b.x0, prev.x);
        b.x1 = fmax(b.x1, prev.x);
        b.y0 = fmin(b.y0, prev.y);
        b.y1 = fmax(b.y1, prev.y);
    }
    r->edges[r->count++] = (Segment){prev, first};
    r->box = b;
    if (!nonempty(b)) {
        *empty = true;
        return true;
    }
    *empty = false;
    return true;
}

static bool region_from_box_matrix(Arena *arena, Region *r, Matrix m, Box b, bool *empty)
{
    *r = (Region){0};
    if (!nonempty(b)) {
        *empty = true;
        return true;
    }
    if (axial(m)) {
        r->rect = true;
        r->box = mapped_box(m, b);
        *empty = !nonempty(r->box);
        return true;
    }
    r->edges = take(arena, 4, sizeof *r->edges);
    if (!r->edges) return false;
    Point p[4] = {map(m, b.x0, b.y0), map(m, b.x1, b.y0), map(m, b.x1, b.y1), map(m, b.x0, b.y1)};
    Box bb = {p[0].x, p[0].y, p[0].x, p[0].y};
    for (int i = 0; i < 4; ++i) {
        r->edges[i] = (Segment){p[i], p[(i + 1) & 3]};
        bb.x0 = fmin(bb.x0, p[i].x);
        bb.x1 = fmax(bb.x1, p[i].x);
        bb.y0 = fmin(bb.y0, p[i].y);
        bb.y1 = fmax(bb.y1, p[i].y);
    }
    r->count = 4;
    r->even = true;
    r->box = bb;
    *empty = !nonempty(bb);
    return true;
}

static bool outline_path(Arena *arena, Region *r, Path path, Matrix m, bool even, double tol, int limit, bool *empty)
{
    *r = (Region){0};
    Box b;
    if (axial(m) && path_box(path, &b)) {
        r->rect = true;
        r->box = mapped_box(m, b);
        *empty = !nonempty(r->box);
        return true;
    }
    Builder flat = {0};
    bool ok = flatten_fill(&flat, path, m, tol);
    if (!ok || flat.n > limit) {
        clear_path(&flat);
        return false;
    }
    ok = build_region_from_flat(arena, r, &flat, even, empty);
    clear_path(&flat);
    if (ok && !*empty) index_region(arena, r);
    return ok;
}

static bool box_outline(Region *r, const Draw *d, Matrix m, bool *empty)
{
    Box b;
    if (axial(m) && path_box(d->path, &b)) {
        if (d->kind == FILL) {
            r->rect = true;
            r->box = mapped_box(m, b);
            *empty = !nonempty(r->box);
            return true;
        }
        if (d->kind == STROKE && !d->pen.dash && d->pen.join == 0 && d->pen.miter >= 1.415 && d->pen.width > 0 &&
            d->path.v[d->path.n - 1].verb == CLOSE) {
            double t = d->pen.width * 0.5;
            r->rect = r->ring = true;
            r->box = mapped_box(m, (Box){b.x0 - t, b.y0 - t, b.x1 + t, b.y1 + t});
            Box hole = {b.x0 + t, b.y0 + t, b.x1 - t, b.y1 - t};
            if (nonempty(hole)) r->hole = mapped_box(m, hole);
            *empty = !nonempty(r->box);
            return true;
        }
    }
    return false;
}

static bool outline(Arena *arena, Region *r, const Draw *d, Matrix m, double tol, double dev_scale, int limit,
                    bool *empty)
{
    *r = (Region){0};
    if (box_outline(r, d, m, empty)) return true;
    Builder flat = {0};
    bool ok;
    if (d->kind == FILL) {
        // Preserve area just as for a page fill. An error in a cell repeats across the pattern.
        ok = flatten_fill(&flat, d->path, m, tol);
    } else {
        Pen pen = d->pen;
        if (pen.width == 0) {
            if (pen.dash) return false;
            double ns = dev_scale * norm(m);
            if (!(ns > 0)) return false;
            pen.width = 1.0 / ns;
        }
        double stol = tol;
        if (pen.width > 0) {
            double pscale = norm(m);
            if (pscale > 0) stol = fmin(tol, fmax(pen.width * pscale * 0.04, tol * 0.25));
        }
        ok = stroke_outline(&flat, d->path, m, pen, stol);
        if (!ok && stol < tol) {
            clear_path(&flat);
            ok = stroke_outline(&flat, d->path, m, pen, tol);
        }
    }
    if (!ok || flat.n > limit) {
        clear_path(&flat);
        return false;
    }
    ok = build_region_from_flat(arena, r, &flat, d->kind == FILL ? d->even : false, empty);
    clear_path(&flat);
    return ok;
}

static inline bool hit(const Region *r, double x, double y)
{
    if (!inside(r->box, x, y)) return false;
    if (r->rect) return !r->ring || !inside(r->hole, x, y);
    int w = 0;
    const Segment *edges = r->edges;
    int n = r->count;
    if (r->index) {
        int row = strip(r, y);
        edges = r->index->edges + r->index->start[row];
        n = r->index->start[row + 1] - r->index->start[row];
    }
    edge_visits += (unsigned)n;
    for (int i = 0; i < n; ++i) {
        Point a = edges[i].a, b = edges[i].b;
        if ((a.y > y) == (b.y > y)) continue;
        double det = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
        if (b.y > a.y) w += det > 0;
        else w -= det < 0;
    }
    return r->even ? (w & 1) : w != 0;
}

static bool touches_box(Box b, Box q) { return nonempty(intersect(q, b)) && !contains(b, q); }

static bool boundary(const Region *r, Box q)
{
    if (!nonempty(intersect(q, r->box))) return false;
    if (r->rect) return touches_box(r->box, q) || (r->ring && touches_box(r->hole, q));
    const Segment *edges = r->edges;
    int n = r->count;
    if (r->index) {
        int lo = strip(r, q.y0), hi = strip(r, q.y1);
        edges = r->index->edges + r->index->start[lo];
        n = r->index->start[hi + 1] - r->index->start[lo];
    }
    edge_visits += (unsigned)n;
    for (int i = 0; i < n; ++i) {
        Point a = edges[i].a, b = edges[i].b;
        if ((a.x <= q.x0 && b.x <= q.x0) || (a.x >= q.x1 && b.x >= q.x1) || (a.y <= q.y0 && b.y <= q.y0) ||
            (a.y >= q.y1 && b.y >= q.y1))
            continue;
        double nx = a.y - b.y, ny = b.x - a.x;
        double l = nx * ((nx > 0 ? q.x0 : q.x1) - a.x);
        double u = ny * ((ny > 0 ? q.y0 : q.y1) - a.y);
        if (l + u > 8 * DBL_EPSILON * (fabs(l) + fabs(u))) continue;
        l = nx * ((nx > 0 ? q.x1 : q.x0) - a.x);
        u = ny * ((ny > 0 ? q.y1 : q.y0) - a.y);
        if (l + u < -8 * DBL_EPSILON * (fabs(l) + fabs(u))) continue;
        return true;
    }
    return false;
}

static inline bool paint_hit(const Paint *p, double x, double y)
{
    if (p->has_clip_box && !inside(p->clip_box, x, y)) return false;
    if (!hit(&p->region, x, y)) return false;
    for (int i = 0; i < p->nclips; ++i)
        if (!hit(&p->clips[i], x, y)) return false;
    return true;
}

static bool paint_boundary(const Paint *p, Box q)
{
    Box eff = p->has_clip_box ? intersect(p->region.box, p->clip_box) : p->region.box;
    if (!nonempty(intersect(q, eff))) return false;
    for (int i = 0; i < p->nclips; ++i)
        if (!nonempty(intersect(q, p->clips[i].box))) return false;
    if (p->has_clip_box && touches_box(p->clip_box, q)) return true;
    if (boundary(&p->region, q)) return true;
    for (int i = 0; i < p->nclips; ++i)
        if (boundary(&p->clips[i], q)) return true;
    return false;
}

// Prove opacity by the union of solid rectangular backgrounds. Checking
// each vertical slab handles overlapping backgrounds and arbitrary ordering.
static bool opaque(const Tile *t)
{
    double x = t->box.x0;
    while (x < t->box.x1) {
        double end = t->box.x1;
        for (int i = 0; i < t->n; ++i) {
            const Paint *p = t->paint + i;
            const Region *r = &p->region;
            if (!r->rect || r->ring || p->nclips || p->alpha < 1.0 || p->mode != NORMAL ||
                (p->child && !p->child->solid))
                continue;
            Box b = p->has_clip_box ? intersect(r->box, p->clip_box) : r->box;
            if (!nonempty(b)) continue;
            if (b.x0 > x) end = fmin(end, b.x0);
            if (b.x1 > x) end = fmin(end, b.x1);
        }
        double y = t->box.y0;
        while (y < t->box.y1) {
            double stop = y;
            for (int i = 0; i < t->n; ++i) {
                const Paint *p = t->paint + i;
                const Region *r = &p->region;
                if (p->nclips || p->alpha < 1.0 || p->mode != NORMAL || (p->child && !p->child->solid) || !r->rect ||
                    r->ring)
                    continue;
                Box b = p->has_clip_box ? intersect(r->box, p->clip_box) : r->box;
                if (nonempty(b) && b.x0 <= x && b.x1 >= end && b.y0 <= y) stop = fmax(stop, b.y1);
            }
            if (stop <= y) return false;
            y = stop;
        }
        x = end;
    }
    return true;
}

static void measure_program_scales(Library *lib, const Program *prog, double dev_scale, int *visits);

static void measure_tile_scale(Library *lib, const Program *p, double dev_scale, int *visits)
{
    if (!p || --*visits < 0 || !isfinite(dev_scale) || !(dev_scale > 0)) return;
    int idx = -1;
    for (int i = 0; i < lib->nscales; ++i) {
        if (lib->scales[i].source == p) {
            idx = i;
            break;
        }
    }
    if (idx >= 0) {
        if (dev_scale <= lib->scales[idx].max_scale * 1.25) return;
        lib->scales[idx].max_scale = dev_scale;
    } else {
        if (lib->nscales >= MAX_CELLS) return;
        idx = lib->nscales++;
        lib->scales[idx] = (ScaleEntry){p, dev_scale};
    }
    measure_program_scales(lib, p, dev_scale, visits);
}

static void measure_program_scales(Library *lib, const Program *prog, double dev_scale, int *visits)
{
    if (!prog || *visits < 0) return;
    for (const Draw *d = prog->first; d; d = d->next) {
        if (d->kind == FORM && d->child) {
            double fs = dev_scale * norm(concat(d->ctm, d->child->matrix));
            measure_program_scales(lib, d->child, fs, visits);
        } else if (d->ink.pattern && !d->ink.pattern->shading.kind) {
            double ps = dev_scale * norm(d->ink.pattern->matrix);
            measure_tile_scale(lib, d->ink.pattern, ps, visits);
        }
    }
}

static double lookup_dev_scale(const Library *lib, const Program *p)
{
    for (int i = 0; i < lib->nscales; ++i)
        if (lib->scales[i].source == p) return lib->scales[i].max_scale;
    return 0;
}

typedef struct {
    Paint *v;
    int n, cap;
} PaintBuf;

static bool push_paint(PaintBuf *buf, Paint p)
{
    if (buf->n >= MAX_PAINTS) return false;
    if (buf->n == buf->cap) {
        int cap = buf->cap ? buf->cap * 2 : 32;
        if (cap > MAX_PAINTS) cap = MAX_PAINTS;
        Paint *nv = mem_resize(buf->v, (size_t)cap, sizeof *nv);
        if (!nv) return false;
        buf->v = nv;
        buf->cap = cap;
    }
    buf->v[buf->n++] = p;
    return true;
}

// A single fill-and-stroke operator is represented by a synthetic
// isolated knockout pair. At a covered point the stroke replaces the
// fill, while everything beneath the pair remains the backdrop.
static bool paired_path(const Program *p)
{
    const Draw *a = p->first, *b = a ? a->next : NULL;
    return p->group && p->isolated && !p->object.kind && b && !b->next && a->kind == FILL && b->kind == STROKE &&
           b->ink.alpha > 0 && !a->ink.pattern && !b->ink.pattern;
}

static bool form_is_plain_normal(const Program *p)
{
    if (!p || !p->complete || (p->knockout && !paired_path(p))) return false;
    for (const Draw *d = p->first; d; d = d->next) {
        if (d->ink.mode != NORMAL || d->ink.mask) return false;
        if (d->kind == FORM && !form_is_plain_normal(d->child)) return false;
    }
    return true;
}

static int split_at(double *cuts, int n, double v)
{
    if (!(v > cuts[0] && v < cuts[n - 1])) return n;
    int i = n - 1;
    while (cuts[i - 1] > v) --i;
    if (cuts[i - 1] == v) return n;
    memmove(cuts + i + 1, cuts + i, (size_t)(n - i) * sizeof *cuts);
    cuts[i] = v;
    return n + 1;
}

// A compound path (separate rectangles, holes, reversed contours)
// may provide the same cover as a stack of simple boxes. Between
// consecutive coordinates of orthogonal edges every winding is constant.
// Check the open faces, including gaps as narrow as one representable
// interval. If there is no representable interior point, decline.
static bool orthogonal_cover(const Tile *t)
{
    enum { LIMIT = 128 };
    double x[LIMIT + 2] = {t->box.x0, t->box.x1}, y[LIMIT + 2] = {t->box.y0, t->box.y1};
    int nx = 2, ny = 2, budget = LIMIT;
    for (int i = 0; i < t->n; ++i) {
        const Paint *a = t->paint + i;
        const Region *r = &a->region;
        if (a->nclips || a->has_clip_box || r->ring || (a->child && !a->child->solid) ||
            (budget -= r->rect ? 2 : r->count) < 0)
            return false;
        if (r->rect) {
            nx = split_at(x, nx, r->box.x0);
            nx = split_at(x, nx, r->box.x1);
            ny = split_at(y, ny, r->box.y0);
            ny = split_at(y, ny, r->box.y1);
        } else
            for (int j = 0; j < r->count; ++j) {
                Segment e = r->edges[j];
                if (e.a.x != e.b.x && e.a.y != e.b.y) return false;
                nx = split_at(x, nx, e.a.x);
                ny = split_at(y, ny, e.a.y);
            }
    }
    for (int j = 1; j < ny; ++j)
        for (int i = 1; i < nx; ++i) {
            double u = .5 * (x[i - 1] + x[i]), v = .5 * (y[j - 1] + y[j]);
            if (!(x[i - 1] < u && u < x[i] && y[j - 1] < v && v < y[j])) return false;
            int k = t->n;
            while (k && !paint_hit(t->paint + k - 1, u, v)) --k;
            if (!k) return false;
        }
    return true;
}

// A closed contour contributes no winding outside its convex hull. In
// opaque cells a later rectangle hides every contour it encloses. An
// earlier one does too if its ink is identical and the marks are adjacent.
// Compact before making any winding indices. Keep the conservative bounds.
static void remove_hidden(Region *r, const Paint *cover)
{
    if (!cover->region.rect || cover->region.ring || cover->nclips || cover->has_clip_box) return;
    Box b = cover->region.box;
    int kept = 0;
    for (int i = 0; i < r->count;) {
        int start = i;
        Point first = r->edges[i].a, prev = first;
        bool hidden = true;
        do {
            Segment s = r->edges[i++];
            hidden &= s.a.x == prev.x && s.a.y == prev.y && inside(b, s.a.x, s.a.y);
            prev = s.b;
        } while (i < r->count && (prev.x != first.x || prev.y != first.y));
        if (hidden && prev.x == first.x && prev.y == first.y) continue;
        if (kept < start) memmove(r->edges + kept, r->edges + start, (size_t)(i - start) * sizeof(Segment));
        kept += i - start;
    }
    r->count = kept;
}

static Tile *build(Library *lib, const Program *p);

static bool collect_paints(Library *lib, Tile *t, const Program *prog, Matrix base_m, Box clip_box,
                           const Region *in_clips, int in_nclips, double tol, PaintBuf *buf)
{
    for (const Draw *d = prog->first; d; d = d->next) {
        if (d->ink.mask) return false;
        Box dbox = clip_box;
        Region dclips[MAX_CLIPS];
        int dnclips = in_nclips;
        if (dnclips > 0) memcpy(dclips, in_clips, (size_t)dnclips * sizeof(Region));
        int clip_budget = 64;
        for (const Clip *c = d->clip; c; c = c->parent) {
            if (--clip_budget < 0) return false;
            Matrix cm = concat(base_m, c->ctm);
            if (!matrix_ok(cm)) return false;
            Box cb;
            if (axial(cm) && path_box(c->path, &cb)) {
                dbox = intersect(dbox, mapped_box(cm, cb));
            } else {
                if (dnclips >= MAX_CLIPS) return false;
                bool empty = false;
                if (!outline_path(&lib->arena, &dclips[dnclips], c->path, cm, c->even, tol, MAX_CONTOUR, &empty))
                    return false;
                if (empty) {
                    dbox = (Box){0, 0, 0, 0};
                    break;
                }
                dbox = intersect(dbox, dclips[dnclips].box);
                ++dnclips;
            }
        }
        if (!nonempty(dbox)) continue;
        if (d->kind == FORM) {
            const Program *form = d->child;
            if (!form || !form->complete || (form->knockout && !form->group)) return false;
            if (d->ink.alpha != 1.0 || d->stroke_alpha != 1.0 || d->ink.mode != NORMAL) return false;
            if (form->group && !form_is_plain_normal(form)) return false;
            Matrix fm = concat(base_m, concat(d->ctm, form->matrix));
            if (!matrix_ok(fm)) return false;
            if (axial(fm)) {
                dbox = intersect(dbox, mapped_box(fm, form->box));
            } else {
                if (dnclips >= MAX_CLIPS) return false;
                bool empty = false;
                if (!region_from_box_matrix(&lib->arena, &dclips[dnclips], fm, form->box, &empty)) return false;
                if (empty) continue;
                dbox = intersect(dbox, dclips[dnclips].box);
                ++dnclips;
            }
            if (!nonempty(dbox)) continue;
            int first = buf->n;
            if (!collect_paints(lib, t, form, fm, dbox, dclips, dnclips, tol, buf)) return false;
            if (form->knockout && buf->n == first + 2) buf->v[first + 1].knocks_out_fill = true;
            continue;
        }
        if (d->kind != FILL && d->kind != STROKE) return false;
        if (d->ink.alpha <= 0 && d->ink.mode == NORMAL) continue;
        Matrix dm = concat(base_m, d->ctm);
        if (!matrix_ok(dm)) return false;
        Region reg = {0};
        bool empty = false;
        if (!outline(&lib->arena, &reg, d, dm, tol, t->max_dev_scale, MAX_CONTOUR, &empty)) return false;
        if (empty || !nonempty(intersect(reg.box, dbox))) continue;
        Paint op = {0};
        op.region = reg;
        op.clip_box = dbox;
        if (reg.rect && !reg.ring && dnclips == 0) {
            op.region.box = intersect(reg.box, dbox);
            if (!nonempty(op.region.box)) continue;
            op.has_clip_box = false;
        } else {
            op.has_clip_box = !contains(dbox, op.region.box);
        }
        if (dnclips > 0) {
            op.clips = take(&lib->arena, (size_t)dnclips, sizeof(Region));
            if (!op.clips) return false;
            memcpy(op.clips, dclips, (size_t)dnclips * sizeof(Region));
            op.nclips = dnclips;
        }
        op.ink = d->ink.color;
        op.alpha = d->ink.alpha;
        op.mode = d->ink.mode;
        if (op.alpha < 1.0 || op.mode != NORMAL) t->has_trans = t->deep_trans = true;
        if (d->ink.pattern) {
            if (d->ink.pattern->shading.kind) return false;
            op.child = build(lib, d->ink.pattern);
            if (!op.child) return false;
            if (op.child->deep_trans) t->deep_trans = true;
            Matrix m_c2p = concat(base_m, d->ink.pattern->matrix);
            if (!invert(m_c2p, &op.child_inv)) return false;
            op.child_scale = norm(m_c2p);
            if (!(op.child_scale > 0)) return false;
            t->has_child = true;
            if (op.child->level + 1 > t->level) t->level = op.child->level + 1;
        }
        if (!push_paint(buf, op)) return false;
    }
    return true;
}

// Steps so small that thousands of copies lie on each other everywhere. If all
// marks of the cell have one opaque colour, it covers the plane as soon as one
// of them has room for a whole step. Any other cell of this kind is refused.
static bool buried(Library *lib, Tile *t, const Program *p, double tol)
{
    enum { TRIES = 9 };
    const Draw *first = p->first;
    for (const Draw *d = first; d; d = d->next) {
        Color a = d->ink.color, b = first->ink.color;
        if ((d->kind != FILL && d->kind != STROKE) || d->clip || d->ink.mask || d->ink.pattern || d->ink.alpha != 1 ||
            d->ink.mode != NORMAL || a.r != b.r || a.g != b.g || a.b != b.b)
            return false;
    }
    for (const Draw *d = first; d; d = d->next) {
        Region r;
        bool empty = false;
        if (!outline(&lib->arena, &r, d, d->ctm, tol, t->max_dev_scale, MAX_CONTOUR, &empty)) return false;
        Box b = intersect(r.box, p->box);
        for (int i = 0; !empty && i < TRIES * TRIES; ++i) {
            double x = b.x0 + (b.x1 - b.x0) * (i % TRIES + 1) / (TRIES + 1),
                   y = b.y0 + (b.y1 - b.y0) * (i / TRIES + 1) / (TRIES + 1);
            Box step = {x - t->dx / 2 - tol, y - t->dy / 2 - tol, x + t->dx / 2 + tol, y + t->dy / 2 + tol};
            if (!contains(b, step) || !hit(&r, x, y) || boundary(&r, step)) continue;
            t->paint = take(&lib->arena, 1, sizeof *t->paint);
            if (!t->paint) return false;
            *t->paint =
                (Paint){.region = {.rect = true, .box = t->box}, .ink = d->ink.color, .alpha = 1, .mode = NORMAL};
            t->n = 1;
            return t->solid = true;
        }
    }
    return false;
}

// How many copies at the end of the last row hide all others, 0 if none do.
static int hiding(Library *lib, Tile *t, const Program *p, Box cell, int most, double tol)
{
    PaintBuf buf = {0};
    int found = 0;
    for (int n = 0; n < most && !found; ++n) {
        double x = -n * t->dx;
        Box box = intersect(t->box, (Box){cell.x0 + x, cell.y0, cell.x1 + x, cell.y1});
        if (!nonempty(box) || !collect_paints(lib, t, p, (Matrix){1, 0, 0, 1, x, 0}, box, NULL, 0, tol, &buf))
            break;
        if (opaque(&(Tile){.box = t->box, .paint = buf.v, .n = buf.n})) found = n + 1;
    }
    mem_free(buf.v);
    return found;
}

static Tile *build(Library *lib, const Program *p)
{
    if (!p || !p->complete || !p->pattern || lib->n >= MAX_CELLS ||
        !(p->dx > 1e-12 && p->dy > 1e-12 && p->dx < 1e15 && p->dy < 1e15))
        return NULL;
    for (int i = 0; i < lib->n; ++i)
        if (lib->tiles[i]->source == p) return lib->tiles[i];
    double bw = p->box.x1 - p->box.x0, bh = p->box.y1 - p->box.y0;
    if (!(bw > 0 && bh > 0 && isfinite(bw) && isfinite(bh))) return NULL;
    Box pbox = p->box;
    if (bw > p->dx && bw <= p->dx * (1.0 + 1e-7)) {
        bw = p->dx;
        pbox.x1 = pbox.x0 + p->dx;
    }
    if (bh > p->dy && bh <= p->dy * (1.0 + 1e-7)) {
        bh = p->dy;
        pbox.y1 = pbox.y0 + p->dy;
    }
    double kx = bw > p->dx ? ceil((bw - 1e-9 * p->dx) / p->dx) : 1,
           ky = bh > p->dy ? ceil((bh - 1e-9 * p->dy) / p->dy) : 1;
    int marks = 0;
    for (const Draw *d = p->first; d && marks < COPIES; d = d->next) ++marks;
    if (!marks) kx = ky = 1;  // the box of an empty cell may be as large as it likes
    // Below this it is quick to look at each copy, whatever is in it.
    bool many = kx * ky > 64 && kx * ky * marks > COPIES;
    if (many && (bw < p->dx || bh < p->dy)) return NULL;

    Tile *t = take(&lib->arena, 1, sizeof *t);
    if (!t) return NULL;
    Box fund = {pbox.x0, pbox.y0, fmin(pbox.x1, pbox.x0 + p->dx), fmin(pbox.y1, pbox.y0 + p->dy)};
    *t = (Tile){.source = p,
                .box = fund,
                .scale = norm(p->matrix),
                .dx = p->dx,
                .dy = p->dy,
                .ix = GRID / p->dx,
                .iy = GRID / p->dy,
                .max_dev_scale = lookup_dev_scale(lib, p)};
    if (!invert(p->matrix, &t->inverse) || !(t->scale > 0)) return NULL;

    double cell_min = fmin(t->dx, t->dy);
    double tol = t->max_dev_scale > 0 ? 0.015 / t->max_dev_scale : cell_min * 0.001;
    tol = fmin(tol, cell_min * 0.0002);
    tol = fmax(tol, cell_min * 1e-5);
    if (many && buried(lib, t, p, cell_min * 0.05)) {
        t->index = lib->n;
        return lib->tiles[lib->n++] = t;
    }
    if (many) {
        kx = hiding(lib, t, p, pbox, (int)fmin(kx, 64), tol);
        ky = 1;
        if (!kx || lib->n == MAX_CELLS) return NULL;
    }

    PaintBuf buf = {0};
    bool ok = true;
    // Overlapping cells paint in ascending y (j) outer, ascending x (i) inner order.
    for (int cj = -((int)ky - 1); ok && cj <= 0; ++cj) {
        for (int ci = -((int)kx - 1); ok && ci <= 0; ++ci) {
            double sx = ci * p->dx, sy = cj * p->dy;
            Box copy_box = intersect(fund, (Box){pbox.x0 + sx, pbox.y0 + sy, pbox.x1 + sx, pbox.y1 + sy});
            if (!nonempty(copy_box)) continue;
            Matrix shift = {1, 0, 0, 1, sx, sy};
            ok = collect_paints(lib, t, p, shift, copy_box, NULL, 0, tol, &buf);
        }
    }
    if (ok && buf.n > 0) {
        t->paint = take(&lib->arena, (size_t)buf.n, sizeof(Paint));
        if (!t->paint) ok = false;
        else {
            memcpy(t->paint, buf.v, (size_t)buf.n * sizeof(Paint));
            t->n = buf.n;
        }
    }
    mem_free(buf.v);
    if (!ok || lib->n == MAX_CELLS) return NULL;
    if (!t->has_trans && !t->has_child)
        for (int i = 0; i < t->n; ++i) {
            Paint *a = t->paint + i;
            if (a->region.count < 64) continue;
            if (i + 1 < t->n) remove_hidden(&a->region, a + 1);
            if (i && a->ink.r == a[-1].ink.r && a->ink.g == a[-1].ink.g && a->ink.b == a[-1].ink.b)
                remove_hidden(&a->region, a - 1);
        }
    bool full_box = pbox.x1 >= pbox.x0 + t->dx && pbox.y1 >= pbox.y0 + t->dy;
    t->solid = full_box && !t->has_trans && (opaque(t) || (t->has_child && orthogonal_cover(t)));
    for (int i = 0; i < t->n; ++i)
        if (t->paint[i].child && !t->paint[i].child->solid) t->solid = false;
    t->index = lib->n;
    lib->tiles[lib->n++] = t;
    return t;
}

static int choose(const Tile *t, double x, double y)
{
    for (int i = t->n - 1; i >= 0; --i)
        if (paint_hit(&t->paint[i], x, y)) return i;
    return -1;
}

static bool classify_tile(Arena *arena, Tile *t)
{
    // The sweep uses the complete contour. Build horizontal winding
    // indices only for paints that will actually get point queries.
    for (int i = 0; i < t->n; ++i) index_region(arena, &t->paint[i].region);
    uint16_t *bin = take(arena, GRID * GRID, sizeof *bin);
    if (!bin) return false;
    double dx = t->dx / GRID, dy = t->dy / GRID;
    edge_visits = 0;
    for (int j = 0; j < GRID; ++j)
        for (int i = 0; i < GRID; ++i) {
            Box q = {t->box.x0 + dx * i, t->box.y0 + dy * j, t->box.x0 + dx * (i + 1), t->box.y0 + dy * (j + 1)};
            int k = CLEAR;
            if (nonempty(intersect(q, t->box))) {
                if (!contains(t->box, q) && !t->solid) k = BORDER;
                else {
                    double mx = (q.x0 + q.x1) * 0.5, my = (q.y0 + q.y1) * 0.5;
                    for (int a = t->n - 1; a >= 0; --a) {
                        const Paint *p = t->paint + a;
                        if (paint_boundary(p, q)) {
                            k = BORDER;
                            break;
                        }
                        if (paint_hit(p, mx, my)) {
                            if (p->alpha < 1.0 || p->mode != NORMAL) {
                                k = BORDER;
                                break;
                            }
                            k = a;
                            break;
                        }
                    }
                }
            }
            if (t->solid && k == CLEAR) return false;
            bin[j * GRID + i] = (uint16_t)k;
            if (edge_visits > (1u << 27)) return false;
        }
    t->bin = bin;
    return true;
}

static inline int cell(double u) { return u <= 0 ? 0 : u >= GRID ? GRID - 1 : (int)u; }

static inline double wrap(double x, double a, double b, double step)
{
    if (x >= a && x < b) return x;
    x -= floor((x - a) / step) * step;
    return x < a || x >= b ? a : x;
}

static int uniform(const Tile *t, Box q, double x, double y)
{
    if (!contains(t->box, q)) return BORDER;
    if (t->bin) {
        int x0 = cell((q.x0 - t->box.x0) * t->ix), x1 = cell((q.x1 - t->box.x0) * t->ix);
        int y0 = cell((q.y0 - t->box.y0) * t->iy), y1 = cell((q.y1 - t->box.y0) * t->iy);
        int k = t->bin[y0 * GRID + x0];
        if (k != BORDER && (x1 - x0 + 1) * (y1 - y0 + 1) <= 64) {
            for (int j = y0; j <= y1; ++j)
                for (int i = x0; i <= x1; ++i) {
                    int next = t->bin[j * GRID + i];
                    if (next != k) {
                        if (next != BORDER) return BORDER;
                        goto exact;
                    }
                }
            return k;
        }
    }
exact:
    for (int k = t->n; k--;) {
        const Paint *p = t->paint + k;
        if (paint_boundary(p, q)) return BORDER;
        if (paint_hit(p, x, y)) return (p->alpha < 1.0 || p->mode != NORMAL) ? BORDER : k;
    }
    return CLEAR;
}

// Whether two paints show the same pattern in the same place.
static bool same_child(const Paint *p, const Paint *q)
{
    return q && p->child == q->child && !memcmp(&p->child_inv, &q->child_inv, sizeof p->child_inv);
}

// Point evaluation returning premultiplied RGBA (handles solid, transparent,
// blend modes, clips, and nested patterns).
static bool evaluate_point(const Tile *t, double u, double v, double scale, double mean_cut, RGBA *out, int *budget)
{
    for (;;) {
        if (--*budget < 0 || !isfinite(scale)) return false;
        if (fmax(t->dx, t->dy) * scale < mean_cut) {
            *out = (RGBA){t->mean.r, t->mean.g, t->mean.b, t->alpha};
            return true;
        }
        if (!(fabs(u) < 1e14 * t->dx && fabs(v) < 1e14 * t->dy)) return false;
        if (t->periodic) {
            periodic_point(t->periodic, u, v, &out->r, &out->g, &out->b, &out->a);
            return true;
        }
        double x = wrap(u, t->box.x0, t->box.x0 + t->dx, t->dx);
        double y = wrap(v, t->box.y0, t->box.y0 + t->dy, t->dy);
        if (!inside(t->box, x, y)) {
            *out = (RGBA){0};
            return true;
        }
        int k = BORDER;
#ifndef EMIPDF_NO_TILE_CACHE
        if (t->bin && !t->has_trans) {
            int i = cell((x - t->box.x0) * t->ix), j = cell((y - t->box.y0) * t->iy);
            k = t->bin[j * GRID + i];
        }
#endif
        if (!t->has_trans) {
            if (k == BORDER) k = choose(t, x, y);
            if (k < 0 || k == CLEAR) {
                *out = (RGBA){0};
                return true;
            }
            for (;;) {
                const Paint *p = t->paint + k;
                if (!p->child) {
                    *out = (RGBA){p->ink.r, p->ink.g, p->ink.b, 1.0};
                    return true;
                }
                Point local = map(p->child_inv, x, y);
                if (p->child->solid) {
                    scale *= p->child_scale;
                    t = p->child;
                    u = local.x;
                    v = local.y;
                    break;
                }
                RGBA ch = {0};
                if (!evaluate_point(p->child, local.x, local.y, scale * p->child_scale, mean_cut, &ch, budget))
                    return false;
                if (ch.a >= 1.0 - 1e-9) {
                    *out = ch;
                    return true;
                }
                // Composite child over paint(s) below k.
                while (--k >= 0)
                    if (paint_hit(&t->paint[k], x, y)) break;
                if (k < 0) {
                    *out = ch;
                    return true;
                }
                RGBA bg = {0};
                // Find background below k recursively via remaining opaque/non-solid stack.
                const Paint *bp = t->paint + k;
                if (!bp->child) {
                    bg = (RGBA){bp->ink.r, bp->ink.g, bp->ink.b, 1.0};
                } else {
                    Point bl = map(bp->child_inv, x, y);
                    if (!evaluate_point(bp->child, bl.x, bl.y, scale * bp->child_scale, mean_cut, &bg, budget))
                        return false;
                    // If bg is still not opaque, composite further down.
                    while (bg.a < 1.0 - 1e-9 && --k >= 0) {
                        if (!paint_hit(&t->paint[k], x, y)) continue;
                        RGBA below = {0};
                        const Paint *np = t->paint + k;
                        if (!np->child) below = (RGBA){np->ink.r, np->ink.g, np->ink.b, 1.0};
                        else {
                            Point nl = map(np->child_inv, x, y);
                            if (!evaluate_point(np->child, nl.x, nl.y, scale * np->child_scale, mean_cut, &below,
                                                budget))
                                return false;
                        }
                        double rem = 1.0 - bg.a;
                        bg.r += rem * below.r;
                        bg.g += rem * below.g;
                        bg.b += rem * below.b;
                        bg.a += rem * below.a;
                    }
                }
                double rem = 1.0 - ch.a;
                *out = (RGBA){ch.r + rem * bg.r, ch.g + rem * bg.g, ch.b + rem * bg.b, ch.a + rem * bg.a};
                return true;
            }
        } else {
            // General transparent / blended stack inside cell.
            int stack[64];
            int sp = 0;
            for (int i = t->n - 1; i >= 0; --i) {
                const Paint *p = t->paint + i;
                if (!paint_hit(p, x, y)) continue;
                if (sp < 64) stack[sp++] = i;
                if (p->alpha >= 1.0 && p->mode == NORMAL && (!p->child || p->child->solid)) break;
                if (p->knocks_out_fill) --i;
            }
            if (!sp) {
                *out = (RGBA){0};
                return true;
            }
            BlendPixel acc = {0, 0, 0, 0};
            RGBA ch = {0};
            const Paint *last = NULL;
            for (int s = sp - 1; s >= 0; --s) {
                const Paint *p = t->paint + stack[s];
                BlendPixel src;
                if (!p->child) {
                    float a = (float)p->alpha;
                    src = (BlendPixel){(float)p->ink.r * a, (float)p->ink.g * a, (float)p->ink.b * a, a};
                } else {
                    Point local = map(p->child_inv, x, y);
                    if (!same_child(p, last) &&
                        !evaluate_point(p->child, local.x, local.y, scale * p->child_scale, mean_cut, &ch, budget))
                        return false;
                    last = p;
                    float a = (float)p->alpha;
                    src = (BlendPixel){(float)ch.r * a, (float)ch.g * a, (float)ch.b * a, (float)ch.a * a};
                }
                acc = blend_over(acc, src, p->mode);
            }
            *out = (RGBA){acc.r, acc.g, acc.b, acc.a};
            return true;
        }
    }
}

static void box_edges(CellEdge *out, Box b)
{
    Point p[] = {{b.x0, b.y0}, {b.x1, b.y0}, {b.x1, b.y1}, {b.x0, b.y1}};
    for (int i = 0; i < 4; ++i) out[i] = (CellEdge){p[i], p[(i + 1) & 3]};
}

enum LayerMode { FLAT_ONLY, USE_MEANS, LABEL_PAINTS };
static bool build_cell_layers(Arena *arena, const Tile *t, enum LayerMode mode, CellPaint **out_layers,
                              CellClip **out_clips, int *out_nclips, int **out_clip_ids)
{
    int n = t->n;
    CellPaint *layers = take(arena, (size_t)(n > 0 ? n : 1), sizeof *layers);
    if (!layers) return false;
    int max_clips = 0;
    for (int i = 0; i < n; ++i) max_clips += t->paint[i].nclips + (t->paint[i].has_clip_box ? 1 : 0);
    CellClip *clips = max_clips ? take(arena, (size_t)max_clips, sizeof *clips) : NULL;
    int *clip_ids = max_clips ? take(arena, (size_t)max_clips, sizeof *clip_ids) : NULL;
    if (max_clips && (!clips || !clip_ids)) return false;
    int nclips = 0, nids = 0;

    for (int i = 0; i < n; ++i) {
        const Paint *p = t->paint + i;
        Color ink = p->ink;
        double alpha = p->alpha;
        if (p->child && mode != LABEL_PAINTS) {
            if (mode == FLAT_ONLY) return false;
            const Tile *c = p->child;
            double c_dev = fmax(c->dx, c->dy) * t->max_dev_scale * p->child_scale;
            double c_in_t = fmax(c->dx, c->dy) * p->child_scale;
            bool ok = false;
            if (c_dev < 0.0625 && c_in_t <= 0.25 * fmin(t->dx, t->dy)) ok = true;
            else if (p->region.rect && !p->region.ring && !p->nclips && c_dev <= 0.125) {
                Box rb = p->has_clip_box ? intersect(p->region.box, p->clip_box) : p->region.box;
                if (c_in_t <= 0.205 * fmin(rb.x1 - rb.x0, rb.y1 - rb.y0)) ok = true;
            }
            if (!ok) return false;
            alpha = p->alpha * c->alpha;
            if (c->alpha > 0) ink = (Color){c->mean.r / c->alpha, c->mean.g / c->alpha, c->mean.b / c->alpha};
            else ink = (Color){0, 0, 0};
        }
        const Region *r = &p->region;
        const CellEdge *edges = r->edges;
        int ecount = r->count;
        bool even = r->even;
        if (r->rect) {
            bool hole = r->ring && nonempty(r->hole);
            CellEdge *be = take(arena, hole ? 8 : 4, sizeof *be);
            if (!be) return false;
            box_edges(be, r->box);
            if (hole) box_edges(be + 4, r->hole);
            edges = be;
            ecount = hole ? 8 : 4;
            even = true;
        }
        int cstart = nids;
        if (p->has_clip_box) {
            CellEdge *ce = take(arena, 4, sizeof *ce);
            if (!ce) return false;
            box_edges(ce, p->clip_box);
            clips[nclips] = (CellClip){true, ce, 4};
            clip_ids[nids++] = nclips++;
        }
        for (int j = 0; j < p->nclips; ++j) {
            const Region *cr = &p->clips[j];
            if (cr->rect) {
                CellEdge *ce = take(arena, 4, sizeof *ce);
                if (!ce) return false;
                box_edges(ce, cr->box);
                clips[nclips] = (CellClip){true, ce, 4};
            } else {
                clips[nclips] = (CellClip){cr->even, cr->edges, cr->count};
            }
            clip_ids[nids++] = nclips++;
        }
        layers[i] = (CellPaint){ink, alpha, p->mode, even, edges, ecount, cstart, nids - cstart, p->knocks_out_fill};
    }
    *out_layers = layers;
    *out_clips = clips;
    *out_nclips = nclips;
    *out_clip_ids = clip_ids;
    return true;
}

typedef struct {
    Tile *t;
    RGBA row_sum[GRID];
} AvgJob;

static bool average_row(void *ctx, int j, int slot)
{
    (void)slot;
    AvgJob *aj = ctx;
    Tile *t = aj->t;
    double dx = t->dx / GRID, dy = t->dy / GRID;
    double scale = GRID / fmin(t->dx, t->dy);
    RGBA acc = {0};
    edge_visits = 0;
    for (int i = 0; i < GRID; ++i) {
        int k = t->bin[j * GRID + i];
        if (k == CLEAR) continue;
        if (k != BORDER && !t->has_trans && !t->paint[k].child) {
            Color c = t->paint[k].ink;
            acc.r += c.r;
            acc.g += c.g;
            acc.b += c.b;
            acc.a += 1.0;
            continue;
        }
        // Fast exact integration when an interior bin hits a single child with a PeriodicCell.
        if (k != BORDER && !t->has_trans && t->paint[k].child && t->paint[k].child->periodic) {
            const Paint *p = t->paint + k;
            const Tile *c = p->child;
            double cx = t->box.x0 + dx * (i + 0.5), cy = t->box.y0 + dy * (j + 0.5);
            Point local = map(p->child_inv, cx, cy);
            double hx = 0.5 * dx, hy = 0.5 * dy;
            double ba = p->child_inv.a * hx, bb = p->child_inv.b * hx;
            double bc = p->child_inv.c * hy, bd = p->child_inv.d * hy;
            double pr, pg, pb, pa;
            if (periodic_sample(c->periodic, local.x, local.y, ba, bb, bc, bd, &pr, &pg, &pb, &pa)) {
                if (pa >= 1.0 - 1e-9 || c->solid) {
                    acc.r += pr;
                    acc.g += pg;
                    acc.b += pb;
                    acc.a += pa;
                    continue;
                }
                // Non-solid child: check if a single solid paint lies behind it across the bin.
                Box q = {t->box.x0 + dx * i, t->box.y0 + dy * j, t->box.x0 + dx * (i + 1), t->box.y0 + dy * (j + 1)};
                int bk = -1;
                bool clean = true;
                for (int m = k - 1; m >= 0; --m) {
                    if (paint_boundary(&t->paint[m], q)) {
                        clean = false;
                        break;
                    }
                    if (paint_hit(&t->paint[m], cx, cy)) {
                        bk = m;
                        break;
                    }
                }
                if (clean && (bk < 0 || !t->paint[bk].child)) {
                    double rem = 1.0 - pa;
                    if (bk >= 0) {
                        Color bg = t->paint[bk].ink;
                        acc.r += pr + rem * bg.r;
                        acc.g += pg + rem * bg.g;
                        acc.b += pb + rem * bg.b;
                        acc.a += 1.0;
                    } else {
                        acc.r += pr;
                        acc.g += pg;
                        acc.b += pb;
                        acc.a += pa;
                    }
                    continue;
                }
            }
        }
        int order = k == BORDER ? 4 : 2;
        double weight = 1.0 / (order * order);
        for (int y = 0; y < order; ++y)
            for (int x = 0; x < order; ++x) {
                double u = t->box.x0 + dx * (i + (x + .5) / order);
                double v = t->box.y0 + dy * (j + (y + .5) / order);
                RGBA sample = {0};
                int budget = MAX_CELLS;
                if (!evaluate_point(t, u, v, scale, 0.25, &sample, &budget)) return false;
                acc.r += weight * sample.r;
                acc.g += weight * sample.g;
                acc.b += weight * sample.b;
                acc.a += weight * sample.a;
            }
        if (edge_visits > (1u << 27)) return false;
    }
    aj->row_sum[j] = acc;
    return true;
}

static bool average_tile(Pool *pool, Tile *t)
{
    AvgJob aj = {.t = t};
    if (!parallel(pool, GRID, average_row, &aj)) return false;
    RGBA sum = {0};
    for (int j = 0; j < GRID; ++j) {
        sum.r += aj.row_sum[j].r;
        sum.g += aj.row_sum[j].g;
        sum.b += aj.row_sum[j].b;
        sum.a += aj.row_sum[j].a;
    }
    double inv = 1.0 / (GRID * GRID);
    t->mean = (Color){sum.r * inv, sum.g * inv, sum.b * inv};
    t->alpha = sum.a * inv;
    return !t->solid || t->alpha >= 1.0 - 1e-6;
}

// Children are added to the library before their parents. In reverse
// order we can bound the smallest scale of every reachable instance,
// including subtrees shared by several levels. A mean is only read at
// very small scales or while estimating another mean.
static void mark_needed(Library *lib, Tile *root, double scale)
{
    root->needed = true;
    root->min_dev_scale = scale;
    for (int i = lib->n; i--;) {
        Tile *t = lib->tiles[i];
        if (!t->needed) continue;
        if (fmax(t->dx, t->dy) * t->min_dev_scale <= .126) t->need_mean = true;
        for (int j = 0; j < t->n; ++j) {
            Paint *p = t->paint + j;
            Tile *c = p->child;
            if (!c) continue;
            double size = t->min_dev_scale * p->child_scale;
            if (!c->needed || c->min_dev_scale > size) c->min_dev_scale = size;
            if (t->need_mean || fmax(c->dx, c->dy) * t->max_dev_scale * p->child_scale <= .126) c->need_mean = true;
            c->needed = true;
        }
    }
}

static void try_build_periodic(Arena *arena, Tile *t)
{
    if (t->periodic || t->n > 512) return;
    CellPaint *layers = NULL;
    CellClip *clips = NULL;
    int *clip_ids = NULL;
    int nclips = 0;
    if (!build_cell_layers(arena, t, USE_MEANS, &layers, &clips, &nclips, &clip_ids)) return;
    bool swap = t->dx > t->dy;
    t->periodic = periodic_build(arena, t->box, t->dx, t->dy, layers, t->n, clips, nclips, clip_ids, swap, 16384);
}

// Test the viewport itself before indexing a zoomed-in cell. With no
// boundaries in this box, the top paint at its centre covers the view.
static const Paint *narrow(JobData *job, const Paint **backdrop)
{
    edge_visits = 0;
    for (;;) {
        Tile *t = job->tile;
        Matrix m = job->transform;
        Box b = mapped_box(m, job->clip);
        if (!nonempty(b)) return NULL;
        // A whole view inside another copy has the same support after
        // translating by whole steps. Keep the original phase if the
        // viewport straddles the seam or the winding is ambiguous.
        if (!contains(t->box, b)) {
            double u = floor((b.x0 - t->box.x0) / t->dx), v = floor((b.y0 - t->box.y0) / t->dy);
            if (!(fabs(u) < 1e7 && fabs(v) < 1e7)) return NULL;
            m.e -= u * t->dx;
            m.f -= v * t->dy;
            b = mapped_box(m, job->clip);
            if (!nonempty(b) || !contains(t->box, b)) return NULL;
        }
        int k = uniform(t, b, (b.x0 + b.x1) * .5, (b.y0 + b.y1) * .5);
        if (k == BORDER || k == CLEAR || edge_visits > (1u << 24)) return NULL;
        const Paint *p = t->paint + k;
        if (!p->child) return p;
        if (!p->child->solid) {
            if (!backdrop || p->knocks_out_fill) return NULL;
            // A gap in the child reveals the next paint below it.
            // Descend only when that paint is constant over the entire
            // viewport, or the view is clear down to the previous level.
            Tile below = *t;
            below.bin = NULL;
            below.n = k;
            int j = uniform(&below, b, (b.x0 + b.x1) * .5, (b.y0 + b.y1) * .5);
            if (j == BORDER || (j != CLEAR && t->paint[j].child)) return NULL;
            if (j != CLEAR) *backdrop = t->paint + j;
        }
        job->tile = p->child;
        job->scale *= p->child_scale;
        job->transform = concat(p->child_inv, m);
    }
}

#ifndef EMIPDF_NO_TILE_CACHE
static void prepare_tables(Pool *pool, Arena *arena, Tile *t, Basis b, double scale, int depth, int *total_tables,
                           double mul, int *visits)
{
    if (--*visits < 0 || !t || depth >= 16 || *total_tables >= 64 || fmax(t->dx, t->dy) * scale < 0.0625) return;
    if (t->periodic) {
        Basis target = {b.a * mul, b.b * mul, b.c * mul, b.d * mul};
        for (int i = 0; i < t->ntables; ++i)
            if (!memcmp(&t->tables[i].b, &target, sizeof target)) return;
        if (t->ntables >= 16) return;
        PeriodicTable *pt = periodic_table_build(pool, arena, t->periodic, target.a, target.b, target.c, target.d);
        if (pt) {
            t->tables[t->ntables++] = (TableSlot){target, pt};
            ++*total_tables;
        }
        return;
    }
    for (int i = 0; i < t->n; ++i) {
        const Paint *p = t->paint + i;
        if (!p->child) continue;
        Matrix m = p->child_inv;
        Basis cb = {m.a * b.a + m.c * b.b, m.b * b.a + m.d * b.b, m.a * b.c + m.c * b.d, m.b * b.c + m.d * b.d};
        prepare_tables(pool, arena, p->child, cb, scale * p->child_scale, depth + 1, total_tables, mul, visits);
        if (*visits <= 0) break;
    }
}
#endif

enum { MOST_LAYERS = 64 };

static Basis child_basis(Matrix m, Basis b)
{
    return (Basis){m.a * b.a + m.c * b.b, m.b * b.a + m.d * b.b, m.a * b.c + m.c * b.d, m.b * b.c + m.d * b.d};
}

// The colour of a tile if it is the same all over a footprint.
static bool even_tile(const Tile *t, double u, double v, Basis b, double scale, RGBA *out, int *budget)
{
    if (--*budget < 0 || !isfinite(scale)) return false;
    if (fmax(t->dx, t->dy) * scale < 0.0625) {
        *out = (RGBA){t->mean.r, t->mean.g, t->mean.b, t->alpha};
        return true;
    }
    if (!(fabs(u) < 1e14 * t->dx && fabs(v) < 1e14 * t->dy)) return false;
    double x = wrap(u, t->box.x0, t->box.x0 + t->dx, t->dx);
    double y = wrap(v, t->box.y0, t->box.y0 + t->dy, t->dy);
    double rx = fabs(b.a) + fabs(b.c), ry = fabs(b.b) + fabs(b.d);
    Box q = {x - rx, y - ry, x + rx, y + ry};
    RGBA sum = {0}, c = {0};
    int k = t->n - 1;
    if (!contains(t->box, q)) return false;
    if (!t->has_trans && (k = uniform(t, q, x, y)) == BORDER) return false;
    for (const Paint *last = NULL; k >= 0 && k != CLEAR && sum.a < 1 - 1e-9; --k) {
        const Paint *p = t->paint + k;
        if (paint_boundary(p, q)) return false;
        if (!paint_hit(p, x, y)) continue;
        if (p->mode != NORMAL) return false;
        if (!p->child) c = (RGBA){p->ink.r, p->ink.g, p->ink.b, 1};
        else if (!same_child(p, last)) {
            Point at = map(p->child_inv, x, y);
            if (!even_tile(p->child, at.x, at.y, child_basis(p->child_inv, b), scale * p->child_scale, &c, budget))
                return false;
        }
        double w = (1 - sum.a) * p->alpha;
        sum = (RGBA){sum.r + w * c.r, sum.g + w * c.g, sum.b + w * c.b, sum.a + w * c.a};
        last = p->child ? p : NULL;
        if (p->knocks_out_fill) --k;
    }
    *out = sum;
    return true;
}

static bool integrate_tile(const Tile *t, double u, double v, Basis b, double scale, int depth, double area, RGBA *sum,
                           int *budget);

// Of paints on each other the average is that of their averages, unless the opacity of one
// varies within the footprint and what lies below it varies as well. Zero: it does.
static int average_stack(const Tile *t, const int *stack, int n, Point z, Basis b, double scale, int depth, RGBA *out,
                         int *budget)
{
    RGBA part[MOST_LAYERS];
    bool varies[MOST_LAYERS], below = false;
    const Paint *last = NULL;
    for (int s = n; s--;) {
        const Paint *p = t->paint + stack[s];
        varies[s] = false;
        part[s] = (RGBA){p->ink.r, p->ink.g, p->ink.b, 1};
        if (p->child && same_child(p, last)) {
            varies[s] = varies[s + 1];
            part[s] = part[s + 1];
        } else if (p->child) {
            Point at = map(p->child_inv, z.x, z.y);
            varies[s] = !even_tile(p->child, at.x, at.y, child_basis(p->child_inv, b), scale * p->child_scale, part + s,
                                   budget);
        }
        if ((p->mode != NORMAL && (varies[s] || below)) || (varies[s] && below && !p->child->solid)) return 0;
        below |= varies[s];
        last = p->child ? p : NULL;
    }
    BlendPixel sum = {0};
    last = NULL;
    for (int s = n; s--;) {
        const Paint *p = t->paint + stack[s];
        if (varies[s] && same_child(p, last)) part[s] = part[s + 1];
        else if (varies[s]) {
            Point at = map(p->child_inv, z.x, z.y);
            part[s] = (RGBA){0};
            if (!integrate_tile(p->child, at.x, at.y, child_basis(p->child_inv, b), scale * p->child_scale, depth, 1,
                                part + s, budget))
                return -1;
        }
        double a = p->alpha;
        sum = blend_over(sum, (BlendPixel){part[s].r * a, part[s].g * a, part[s].b * a, part[s].a * a}, p->mode);
        last = p->child ? p : NULL;
    }
    *out = (RGBA){sum.r, sum.g, sum.b, sum.a};
    return 1;
}

// The paints over a footprint from the top down to the first that hides the others.
// Negative: the edge of one crosses it.
static int paints_over(const Tile *t, int top, Box q, double x, double y, int stack[MOST_LAYERS])
{
    int n = 0;
    for (int i = top; i >= 0; --i) {
        const Paint *p = t->paint + i;
        if (paint_boundary(p, q)) return -1;
        if (!paint_hit(p, x, y)) continue;
        if (n == MOST_LAYERS) return -1;
        stack[n++] = i;
        if (p->alpha >= 1 && p->mode == NORMAL && (!p->child || p->child->solid)) break;
        if (p->knocks_out_fill) --i;
    }
    return n;
}

// Unified exact/adaptive integrator for any tile (solid, non-solid, nested,
// transparent or blended). Uses PeriodicCell Green's theorem wherever a leaf
// or effectively-flat tile is reached, avoiding unnecessary deep subdivision.
static bool integrate_tile(const Tile *t, double u, double v, Basis b, double scale, int depth, double area, RGBA *sum,
                           int *budget)
{
    for (;;) {
        if (--*budget < 0 || !isfinite(scale)) return false;
        if (fmax(t->dx, t->dy) * scale < 0.0625) {
            sum->r += area * t->mean.r;
            sum->g += area * t->mean.g;
            sum->b += area * t->mean.b;
            sum->a += area * t->alpha;
            return true;
        }
        if (!(fabs(u) < 1e14 * t->dx && fabs(v) < 1e14 * t->dy)) return false;
        if (t->periodic) {
            double pr, pg, pb, pa;
#ifndef EMIPDF_NO_TILE_CACHE
            for (int i = 0; i < t->ntables; ++i) {
                if (!memcmp(&t->tables[i].b, &b, sizeof b)) {
                    periodic_table_sample(t->tables[i].table, u, v, &pr, &pg, &pb, &pa);
                    sum->r += area * pr;
                    sum->g += area * pg;
                    sum->b += area * pb;
                    sum->a += area * pa;
                    return true;
                }
            }
#endif
            double sx = 2.0 * (fabs(b.a) + fabs(b.c)) / t->dx;
            double sy = 2.0 * (fabs(b.b) + fabs(b.d)) / t->dy;
            if (depth <= 1 && fmax(sx, sy) < 0.25) {
                periodic_point(t->periodic, u, v, &pr, &pg, &pb, &pa);
                sum->r += area * pr;
                sum->g += area * pg;
                sum->b += area * pb;
                sum->a += area * pa;
                return true;
            }
            if (periodic_sample(t->periodic, u, v, b.a, b.b, b.c, b.d, &pr, &pg, &pb, &pa)) {
                sum->r += area * pr;
                sum->g += area * pg;
                sum->b += area * pb;
                sum->a += area * pa;
                return true;
            }
        }
        if (!depth) {
            RGBA c = {0};
            int pbudget = MAX_CELLS;
            if (!evaluate_point(t, u, v, scale, 0.0625, &c, &pbudget)) return false;
            sum->r += area * c.r;
            sum->g += area * c.g;
            sum->b += area * c.b;
            sum->a += area * c.a;
            return true;
        }
        double x = wrap(u, t->box.x0, t->box.x0 + t->dx, t->dx);
        double y = wrap(v, t->box.y0, t->box.y0 + t->dy, t->dy);
        double rx = fabs(b.a) + fabs(b.c), ry = fabs(b.b) + fabs(b.d);
        Box q = {x - rx, y - ry, x + rx, y + ry};
        if (!t->solid && x - rx >= t->box.x0 && x + rx <= t->box.x0 + t->dx && y - ry >= t->box.y0 &&
            y + ry <= t->box.y0 + t->dy && !nonempty(intersect(q, t->box)))
            return true;

        int k = !contains(t->box, q) ? BORDER : t->has_trans ? t->n - 1 : uniform(t, q, x, y);
        if (k == CLEAR) return true;
        if (k != BORDER && !t->has_trans && !t->paint[k].child) {
            const Paint *p = t->paint + k;
            sum->r += area * p->ink.r;
            sum->g += area * p->ink.g;
            sum->b += area * p->ink.b;
            sum->a += area;
            return true;
        }
        if (k != BORDER && !t->has_trans && t->paint[k].child->solid) {
            const Paint *p = t->paint + k;
            Point at = map(p->child_inv, x, y);
            t = p->child;
            u = at.x;
            v = at.y;
            b = child_basis(p->child_inv, b);
            scale *= p->child_scale;
            continue;
        }
        int stack[MOST_LAYERS], n = k == BORDER ? -1 : paints_over(t, k, q, x, y, stack);
        if (!n) return true;
        RGBA c;
        int done = n < 0 ? 0 : average_stack(t, stack, n, (Point){x, y}, b, scale, depth, &c, budget);
        if (done < 0) return false;
        if (done) {
            sum->r += area * c.r;
            sum->g += area * c.g;
            sum->b += area * c.b;
            sum->a += area * c.a;
            return true;
        }

        Basis h = {b.a * 0.5, b.b * 0.5, b.c * 0.5, b.d * 0.5};
        for (int j = -1; j <= 1; j += 2)
            for (int i = -1; i <= 1; i += 2) {
                double nu = u + i * h.a + j * h.c, nv = v + i * h.b + j * h.d;
                if (!integrate_tile(t, nu, nv, h, scale, depth - 1, area * 0.25, sum, budget)) return false;
            }
        return true;
    }
}

static inline bool outer_hit(const JobData *job, double x, double y)
{
    if (job->stencil) return periodic_coverage(job->stencil, (Box){x, y, x, y}) == 1;
    if (!inside(job->clip, x, y) || !hit(&job->path, x, y)) return false;
    for (int i = 0; i < job->nclips; ++i)
        if (!hit(&job->clips[i], x, y)) return false;
    return true;
}

static inline bool outer_boundary(const JobData *job, Box b)
{
    if (job->stencil) return periodic_coverage(job->stencil, b) < 0;
    if (touches_box(job->clip, b) || boundary(&job->path, b)) return true;
    for (int i = 0; i < job->nclips; ++i)
        if (boundary(&job->clips[i], b)) return true;
    return false;
}

static bool integrate(JobData *job, double x, double y, double r, int depth, bool partial, RGBA *total, int *budget)
{
    if (partial) {
        Box b = {x - r, y - r, x + r, y + r};
        if (depth && outer_boundary(job, b)) {
            double h = 0.5 * r;
            for (int j = -1; j <= 1; j += 2)
                for (int i = -1; i <= 1; i += 2)
                    if (!integrate(job, x + i * h, y + j * h, h, depth - 1, true, total, budget)) return false;
            return true;
        }
        if (!outer_hit(job, x, y)) return true;
    }
    Matrix m = job->transform;
    Point q = map(m, x, y);
    Basis b = {r * m.a, r * m.b, r * m.c, r * m.d};
    return integrate_tile(job->tile, q.x, q.y, b, job->scale, depth, 4.0 * r * r, total, budget);
}

#ifndef EMIPDF_NO_TILE_CACHE
// For small cells containing more patterns, both the shape of the pixel
// footprint in pattern space and the painting within one period are fixed.
// Integrate the nested paints on a fine mesh once, then convolve with
// the actual affine footprint. Retain the filtered values, including alpha,
// for interpolation at arbitrary phases. Partial outer pixels still use
// their own geometry.
enum { OVERSAMPLE = 2, MAX_TAPS = 4096, SMALL_CELL = 32 };
typedef struct {
    int x, y;
    double weight;
} Tap;
typedef struct {
    const Tile *tile;
    double scale;
    RGBA *prefix, *filtered;
    int width, height, pad, stride;
    Tap taps[MAX_TAPS];
    int count;
} Kernel;

static inline void add_rgba(RGBA *c, RGBA src, double w)
{
    c->r += src.r * w;
    c->g += src.g * w;
    c->b += src.b * w;
    c->a += src.a * w;
}

static bool prefix_row(void *ctx, int y, int slot)
{
    (void)slot;
    Kernel *k = ctx;
    const Tile *t = k->tile;
    double dx = t->dx / k->width, dy = t->dy / k->height;
    double v = t->box.y0 + (y + .5) * dy;
    Basis b = {dx * .5, 0, 0, dy * .5};
    RGBA *row = k->prefix + (size_t)y * k->stride + k->pad;
    row[0] = (RGBA){0};
    edge_visits = 0;
    for (int i = 0; i < k->width; ++i) {
        double u = t->box.x0 + (i + .5) * dx;
        RGBA c = {0};
        int budget = 8192;
        if (!integrate_tile(t, u, v, b, k->scale, 2, 1, &c, &budget) || edge_visits > (1u << 23)) return false;
        add_rgba(&c, row[i], 1);
        row[i + 1] = c;
    }
    RGBA all = row[k->width];
    for (int i = 1; i <= k->pad; ++i) {
        row[-i] = row[k->width - i];
        add_rgba(row - i, all, -1);
        row[k->width + i] = row[i];
        add_rgba(row + k->width + i, all, 1);
    }
    return true;
}

static void filter_tap(Kernel *k, int x, int y, double weight)
{
    int n = k->count;
    if (n && k->taps[n - 1].x == x && k->taps[n - 1].y == y) k->taps[n - 1].weight += weight;
    else k->taps[k->count++] = (Tap){x, y, weight};
}

// Integrate the horizontal primitive along a directed footprint edge.
// It is piecewise linear along the edge, so splitting at the horizontal
// and vertical grid crossings leaves just two prefix weights per piece.
static bool kernel_edge(Kernel *k, Point a, Point b, double inv)
{
    if (a.y == b.y) return true;
    double dx = b.x - a.x, dy = b.y - a.y;
    double x = dx > 0 ? floor(a.x) + 1 : ceil(a.x) - 1;
    double y = dy > 0 ? floor(a.y) + 1 : ceil(a.y) - 1;
    double u = 0;
    while (u < 1) {
        double tx = dx ? (x - a.x) / dx : 2, ty = (y - a.y) / dy;
        double v = fmin(1, fmin(tx, ty));
        if (tx <= ty) x += dx > 0 ? 1 : -1;
        if (ty <= tx) y += dy > 0 ? 1 : -1;
        if (!(v > u)) return false;
        double t = (u + v) * .5, mx = a.x + t * dx;
        int i = (int)floor(mx), j = (int)floor(a.y + t * dy);
        if (i < -k->pad || i >= k->pad || k->count > MAX_TAPS - 2) return false;
        double fraction = mx - i, w = (v - u) * dy * inv;
        filter_tap(k, i, j, w * (1 - fraction));
        filter_tap(k, i + 1, j, w * fraction);
        u = v;
    }
    return true;
}

static bool convolve_row(void *ctx, int y, int slot)
{
    (void)slot;
    const Kernel *k = ctx;
    int n = k->width / OVERSAMPLE;
    RGBA *out = k->filtered + (size_t)y * n;
    memset(out, 0, (size_t)n * sizeof *out);
    for (int j = 0; j < k->count; ++j) {
        Tap tap = k->taps[j];
        int row = (y * OVERSAMPLE + tap.y) % k->height;
        if (row < 0) row += k->height;
        const RGBA *src = k->prefix + (size_t)row * k->stride + (k->pad + tap.x);
        for (int i = 0; i < n; ++i) add_rgba(out + i, src[OVERSAMPLE * i], tap.weight);
    }
    return true;
}

static void cache_phases(Pool *pool, JobData *job, Library *lib)
{
    const Tile *t = job->tile;
    if (!t->has_child || t->periodic || job->period || fmax(t->dx, t->dy) * job->scale < .0625) return;
    Matrix m = job->transform, world;
    if (!invert(m, &world)) return;
    double w = t->dx * hypot(world.a, world.b), h = t->dy * hypot(world.c, world.d);
    if (!(w < 48 && h < 48 && w > 0 && h > 0)) return;
    Box view = mapped_box(m, job->clip);
    if (fmax(fabs(view.x0), fabs(view.x1)) >= 1e12 * t->dx || fmax(fabs(view.y0), fabs(view.y1)) >= 1e12 * t->dy)
        return;
    int nx = (int)ceil(fmax(40, 22 * w)), ny = (int)ceil(fmax(40, 22 * h));
    double area = (job->clip.x1 - job->clip.x0) * (job->clip.y1 - job->clip.y0);
    if (nx * ny > area * 2.5) return;
    // Keep a minimum of 14 filtered phases per pixel when we can
    // afford the mesh. Large patterns use adaptive scan conversion.
    if (nx * ny > 225000) {
        nx = (int)ceil(fmax(40, 15 * w));
        ny = (int)ceil(fmax(40, 15 * h));
        if (nx * ny > 180000 || nx * ny > area * 1.25) return;
    }

    Kernel k = {.tile = t, .scale = job->scale, .width = nx * OVERSAMPLE, .height = ny * OVERSAMPLE};
    double x = k.width / t->dx, y = k.height / t->dy;
    double ax = m.a * x * .5, ay = m.b * y * .5, bx = m.c * x * .5, by = m.d * y * .5;
    double det = 4 * (ax * by - bx * ay);
    if (!(fabs(det) > 1e-10 && fabs(ax) + fabs(bx) < 225 && fabs(ay) + fabs(by) < 225)) return;
    k.pad = (int)ceil(fabs(ax) + fabs(bx)) + 1;
    k.stride = k.width + 2 * k.pad + 1;
    Point corners[4] = {{-ax - bx, -ay - by}, {ax - bx, ay - by}, {ax + bx, ay + by}, {bx - ax, by - ay}};
    for (int i = 0; i < 4; ++i)
        if (!kernel_edge(&k, corners[i], corners[(i + 1) & 3], 1 / det)) return;
    if ((double)k.count * nx * ny > 1.2e8) return;
    k.filtered = take(&lib->arena, (size_t)nx * ny, sizeof(RGBA));
    if (!k.filtered) return;
    k.prefix = mem_new((size_t)k.stride * k.height, sizeof(RGBA));
    if (k.prefix && parallel(pool, k.height, prefix_row, &k) && parallel(pool, ny, convolve_row, &k)) {
        job->phases = k.filtered;
        job->nx = nx;
        job->ny = ny;
    }
    mem_free(k.prefix);
}

static RGBA lookup_phase(const JobData *job, Point p)
{
    const Tile *t = job->tile;
    double u = (p.x - t->box.x0) / t->dx, v = (p.y - t->box.y0) / t->dy;
    double x = (u - floor(u)) * job->nx, y = (v - floor(v)) * job->ny;
    if (!(x >= 0 && x < job->nx)) x = 0;
    if (!(y >= 0 && y < job->ny)) y = 0;
    int i = (int)x, j = (int)y;
    x -= i;
    y -= j;
    int a = i + 1 == job->nx ? 0 : i + 1, b = j + 1 == job->ny ? 0 : j + 1;
    const RGBA *lo = job->phases + (size_t)j * job->nx;
    const RGBA *hi = job->phases + (size_t)b * job->nx;
    RGBA out = {0};
    add_rgba(&out, lo[i], (1 - x) * (1 - y));
    add_rgba(&out, lo[a], x * (1 - y));
    add_rgba(&out, hi[i], (1 - x) * y);
    add_rgba(&out, hi[a], x * y);
    return out;
}

static int repeat_length(double step, int limit)
{
    if (!(step > 0 && step <= limit + .5)) return 0;
    for (int n = 1; n <= 64; ++n) {
        double pixels = step * n, length = round(pixels);
        if (length > limit) return 0;
        if (length >= 1 && fabs(pixels - length) * limit <= 1e-8 * length) return (int)length;
    }
    return 0;
}

static bool prefilter(void *ctx, int y, int slot)
{
    (void)slot;
    JobData *job = ctx;
    edge_visits = 0;
    for (int x = 0; x < job->nx; ++x) {
        int budget = 1 << 18;
        RGBA sum = {0};
        if (!integrate(job, x + .5, y + .5, .5, MAX_SUBDIV, false, &sum, &budget)) return false;
        Filtered *p = job->period + (size_t)y * job->nx + x;
        p->ink = (Color){sum.r, sum.g, sum.b};
        p->clear = fmin(1.0, fmax(0.0, 1.0 - sum.a));
        if (edge_visits > (UINT64_C(1) << 35) / (unsigned)job->ny) return false;
    }
    return true;
}

static bool repeat_cache(Pool *pool, JobData *job, Library *lib)
{
    Matrix world;
    if (!axial(job->transform) || !invert(job->transform, &world)) return true;
    const Tile *t = job->tile;
    int w = job->im->w, h = job->im->h;
    job->nx = repeat_length(fabs(world.a) * t->dx + fabs(world.c) * t->dy, w);
    job->ny = repeat_length(fabs(world.b) * t->dx + fabs(world.d) * t->dy, h);
    size_t cells = (size_t)job->nx * job->ny;
    Box b = intersect(job->clip, job->path.box);
    if (!cells || cells > (1u << 20) || !nonempty(b) || 2 * cells > (b.x1 - b.x0) * (b.y1 - b.y0)) return true;
    job->period = take(&lib->arena, cells, sizeof *job->period);
    return job->period && parallel(pool, job->ny, prefilter, job);
}

// For rectilinear masks on the pixel grid there are no partially covered
// pixels. Keep the winding rule, including holes and coincident contours.
enum { MAX_CROSSINGS = 64 };
static bool rectilinear_mask(const JobData *job, bool aligned)
{
    const Region *r = &job->path;
    Box b = job->clip;
    if (job->nclips || r->ring || r->count > MAX_CROSSINGS) return false;
    if (aligned && (fabs(b.x0 - round(b.x0)) > 1e-9 || fabs(b.x1 - round(b.x1)) > 1e-9 ||
                    fabs(b.y0 - round(b.y0)) > 1e-9 || fabs(b.y1 - round(b.y1)) > 1e-9))
        return false;
    for (int i = 0; i < r->count; ++i) {
        Point a = r->edges[i].a, z = r->edges[i].b;
        if (a.x != z.x && a.y != z.y) return false;
        if (aligned && (fabs(a.x - round(a.x)) > 1e-9 || fabs(a.y - round(a.y)) > 1e-9)) return false;
    }
    return true;
}

typedef struct {
    int x, delta;
} Cut;

static int mask_cuts(const JobData *job, int row, Cut *cuts)
{
    const Region *r = &job->path;
    int lo = (int)round(job->clip.x0), hi = (int)round(job->clip.x1);
    if (r->rect) {
        cuts[0] = (Cut){lo, 1};
        cuts[1] = (Cut){hi, -1};
        return 2;
    }
    int n = 0;
    for (int i = 0; i < r->count; ++i) {
        Point a = r->edges[i].a, b = r->edges[i].b;
        if ((a.y > row + .5) == (b.y > row + .5)) continue;
        int x = (int)round(fmax(lo, fmin(hi, a.x)));
        int k = n++;
        while (k && cuts[k - 1].x > x) {
            cuts[k] = cuts[k - 1];
            --k;
        }
        cuts[k] = (Cut){x, b.y > a.y ? 1 : -1};
    }
    return n;
}

static void pack_period(JobData *job, Arena *arena)
{
    if (!job->period || job->outer_alpha != 1 || !job->tile->solid || !rectilinear_mask(job, true)) return;
    size_t n = (size_t)job->nx * job->ny;
    Byte *rgb = take(arena, n, 3);
    if (!rgb) return;
    for (size_t i = 0; i < n; ++i) {
        const Filtered *p = job->period + i;
        // Test both extrema of the backdrop in case an integral rounded
        // down from full coverage. Only cache backdrop-independent bytes.
        rgb[3 * i] = channel(p->ink.r);
        rgb[3 * i + 1] = channel(p->ink.g);
        rgb[3 * i + 2] = channel(p->ink.b);
        if (p->clear && (channel(p->ink.r + p->clear) != rgb[3 * i] || channel(p->ink.g + p->clear) != rgb[3 * i + 1] ||
                         channel(p->ink.b + p->clear) != rgb[3 * i + 2]))
            return;
    }
    job->stamp = rgb;
}

static bool copy_period(void *ctx, int row, int slot)
{
    (void)slot;
    const JobData *job = ctx;
    row += (int)round(job->clip.y0);
    const Byte *src = job->stamp + 3 * (size_t)(row % job->ny) * job->nx;
    Byte *dst = job->im->data + 3 * (size_t)row * job->im->w;
    Cut cuts[MAX_CROSSINGS];
    int count = mask_cuts(job, row, cuts), winding = 0;
    for (int i = 0; i + 1 < count; ++i) {
        winding += cuts[i].delta;
        if (job->path.even ? !(winding & 1) : !winding) continue;
        int x = cuts[i].x, end = cuts[i + 1].x;
        while (x < end) {
            int phase = x % job->nx, length = job->nx - phase;
            if (length > end - x) length = end - x;
            memcpy(dst + 3 * x, src + 3 * phase, (size_t)length * 3);
            x += length;
        }
    }
    return true;
}

// Work in unit cells. Layout and averages depend on the paint DAG alone,
// whereas the filter footprint depends on the path through that DAG.
// Arena blocks are aligned to max_align_t, which can be smaller than a
// vector on ARM. Use the alignment the allocator actually guarantees.
typedef float Texel __attribute__((vector_size(16), aligned(_Alignof(max_align_t))));
enum { LAYERS = 16, MAX_NODES = 96, GRID_LIMIT = 1 << 23, TRANSFERS = 32 };
typedef struct {
    Texel *v;
    int n;
} Texture;

// Display knots have one guard on either end of each varying axis.
static inline int texture_pad(int n, int line) { return line ? 1 : n + 3; }
static inline int texture_count(int n, int line) { return (n + 2) * (line ? 1 : n + 2); }
typedef struct Plane Plane;
// A stack of constant paints and one varying source-over layer is an
// affine function of that layer's premultiplied colour and alpha. Thus
// its integral over *any* region needs just that layer's four integrals.
typedef struct {
    Texel back, front;
    float opacity;
} Composite;
typedef struct {
    Plane *child;
    Matrix m;
    Texel ink;
    Texture filtered;
    Composite *stack;
} Material;
enum { PGRID = 128, PCOARSE = 16, PSHIFT = 3, PCLEAR = 254, PBORDER = 255 };
typedef struct {
    double lo, hi, l0, sl, r0, sr;
    int paint;
} FastPiece;
struct Plane {
    Arena indices;
    CellPiece *pieces;
    FastPiece *fpieces;
    int count, paints, rim;
    bool alpha, multiple;
    double side, major, radius;
    Matrix device;
    Material *layers;
    Texel *prefix;
    const Texture *sides;
    int n, height, pad, stride;
    int line;  // only x (1) or only y (2) varies, else 0
    Texture resampled;
    Matrix footprint;
    int *start;
    uint16_t *index;
    uint16_t *bin;
    int *pstart;
    uint16_t *pindex;
    uint8_t *pbin;
    uint8_t *pcoarse;
    bool leaf_resolved;
};
typedef struct Node Node;
struct Node {
    Plane *plane;
    Matrix m;
    uint32_t dux32, dvx32, duy32, dvy32;
    Node *next[LAYERS];
    Texture image;
    Byte *advance;
    bool on_paper;
};
typedef struct {
    const CellPiece *parent, *child;
    Matrix m;
    int paint, np, nc;
    double weights[LAYERS];
} Transfer;
typedef struct {
    Pool *pool;
    Arena arena;
    Arena transient;
    Plane *planes;
    int count, space;
    size_t pixels;
    Node nodes[MAX_NODES];
    Node *root;
    JobData *job;
    Transfer bands[TRANSFERS];
    int used;
    double work;
} Pyramid;

static inline Matrix to_unit(const Tile *t)
{ return (Matrix){1 / t->dx, 0, 0, 1 / t->dy, -t->box.x0 / t->dx, -t->box.y0 / t->dy}; }

static inline Texel colour(Color c) { return (Texel){(float)c.r, (float)c.g, (float)c.b, 1}; }

static Texel *texture_space(Pyramid *p, int width, int height, bool temporary)
{
    if (width <= 0 || height <= 0 || width > p->space / height) return NULL;
    p->space -= width * height;
    return take(temporary ? &p->transient : &p->arena, (size_t)width * height, sizeof(Texel));
}

static bool same_layout(const Plane *a, const Plane *b)
{
    if (a->count != b->count || a->paints != b->paints) return false;
    for (int i = 0; i < a->count; ++i) {
        const CellPiece *r = a->pieces + i, *s = b->pieces + i;
        if (r->paint != s->paint || r->lo != s->lo || r->hi != s->hi || r->l0 != s->l0 || r->l1 != s->l1 ||
            r->r0 != s->r0 || r->r1 != s->r1)
            return false;
    }
    return true;
}

// A horizontal ray sees only non-horizontal edges. Match their multiset
// exactly, independently of subpath order and redundant closing verbs.
// Under nonzero winding allow a reversal only if every edge crossing
// that scanline reverses with it. Then the winding merely changes sign.
static bool same_aperture(const Region *a, const Region *b)
{
    if (a->rect != b->rect || a->ring != b->ring || memcmp(&a->box, &b->box, sizeof a->box)) return false;
    if (a->rect) return !a->ring || !memcmp(&a->hole, &b->hole, sizeof a->hole);
    if (a->even != b->even || a->count > 64 || b->count > 64) return false;
    uint64_t used = 0, reversed = 0;
    for (int i = 0; i < a->count; ++i) {
        Segment s = a->edges[i];
        if (s.a.y == s.b.y) continue;
        int j = 0;
        for (; j < b->count; ++j) {
            uint64_t bit = UINT64_C(1) << j;
            if (used & bit) continue;
            Segment t = b->edges[j];
            if (s.a.y == t.a.y && s.a.x == t.a.x && s.b.x == t.b.x && s.b.y == t.b.y) {
                used |= bit;
                break;
            }
            if (s.a.y == t.b.y && s.a.x == t.b.x && s.b.x == t.a.x && s.b.y == t.a.y) {
                used |= bit;
                reversed |= bit;
                break;
            }
        }
        if (j == b->count) return false;
    }
    for (int i = 0; i < b->count; ++i) {
        Segment s = b->edges[i];
        if (s.a.y == s.b.y) continue;
        if (!((used >> i) & 1)) return false;
        if (a->even || !((reversed >> i) & 1)) continue;
        for (uint64_t rest = used ^ reversed; rest; rest &= rest - 1) {
            Segment t = b->edges[__builtin_ctzll(rest)];
            if (fmax(s.a.y, s.b.y) > fmin(t.a.y, t.b.y) && fmax(t.a.y, t.b.y) > fmin(s.a.y, s.b.y)) return false;
        }
    }
    return true;
}

static bool same_cell(const Tile *a, const Tile *b)
{
    if (a->dx != b->dx || a->dy != b->dy || a->n != b->n || memcmp(&a->box, &b->box, sizeof a->box)) return false;
    for (int i = 0; i < a->n; ++i) {
        const Paint *u = a->paint + i, *v = b->paint + i;
        if (u->alpha != 1 || u->mode != NORMAL || u->knocks_out_fill != v->knocks_out_fill || u->nclips || v->nclips ||
            u->has_clip_box != v->has_clip_box ||
            (u->has_clip_box && memcmp(&u->clip_box, &v->clip_box, sizeof u->clip_box)) ||
            !same_aperture(&u->region, &v->region))
            return false;
    }
    return true;
}

static inline Texel apply_stack(const Material *l, Texel c, float area)
{
    if (!l->stack) return c;
    const Composite *s = l->stack;
    c *= s->opacity;
    return s->front * area + (1 - s->front[3]) * (c + (area - c[3]) * s->back);
}

static bool stack_material(Pyramid *p, const Tile *t, Material *l, const Material *layers, unsigned mask)
{
    // Do not retain paints hidden by an opaque foreground. A knockout
    // stroke excludes its paired fill in the region they share.
    unsigned visible = 0;
    for (int i = t->n; i--;) {
        if (!(mask & (1u << i))) continue;
        const Paint *a = t->paint + i;
        visible |= 1u << i;
        if (a->alpha == 1 && (!a->child || a->child->solid)) break;
        if (a->knocks_out_fill && i) --i;
    }
    Texel ink = {0};
    Composite s = {0};
    *l = (Material){0};
    for (int i = 0; i < t->n; ++i) {
        if (!(visible & (1u << i))) continue;
        const Paint *a = t->paint + i;
        if (a->child) {
            if (l->child) {
                if (l->child == layers[i].child && !memcmp(&l->m, &layers[i].m, sizeof l->m) && !ink[3] &&
                    !a->child->deep_trans) {
                    s.opacity = (float)(1.0 - (1.0 - s.opacity) * (1.0 - a->alpha));
                    continue;
                }
                return false;
            }
            *l = layers[i];
            s.back = ink;
            s.opacity = (float)a->alpha;
            ink = (Texel){0};
        } else {
            float alpha = (float)a->alpha;
            ink = alpha * layers[i].ink + (1 - alpha) * ink;
        }
    }
    if (!l->child) l->ink = ink;
    else if (s.back[3] || ink[3] || s.opacity != 1) {
        s.front = ink;
        l->stack = take(&p->arena, 1, sizeof *l->stack);
        if (!l->stack) return false;
        *l->stack = s;
    }
    return true;
}

static bool stack_layout(Pyramid *p, Plane *q, const Tile *t)
{
    Material *layers = q->layers;
    q->layers = take(&p->arena, LAYERS, sizeof *q->layers);
    if (!q->layers) return false;
    int seen[LAYERS], count = 0;
    for (int k = 0; k < q->count; ++k) {
        int mask = q->pieces[k].paint;
        int i = 0;
        while (i < count && seen[i] != mask) ++i;
        if (i == count) {
            if (count == LAYERS || !stack_material(p, t, q->layers + i, layers, (unsigned)mask)) return false;
            seen[count++] = mask;
        }
        q->pieces[k].paint = i;
    }
    q->paints = count;
    return true;
}

static bool layout_plane(Pyramid *p, Plane *q, Tile *t, const Library *lib)
{
    if (t->n > LAYERS || t->n == 0) return false;
    bool stacks = !t->solid || t->has_trans || t->source->box.x1 - t->source->box.x0 != t->dx ||
                  t->source->box.y1 - t->source->box.y0 != t->dy;
    q->alpha = stacks;
    q->paints = t->n;
    q->layers = take(&p->arena, (size_t)t->n, sizeof *q->layers);
    if (!q->layers) return false;
    Matrix base = {t->dx, 0, 0, t->dy, t->box.x0, t->box.y0};
    int edges = 0;
    for (int i = 0; i < t->n; ++i) {
        const Paint *a = t->paint + i;
        Material *l = q->layers + i;
        *l = (Material){.ink = colour(a->ink)};
        edges += a->region.count;
        if (edges > 1024 || a->mode != NORMAL) return false;
        if (!a->child) continue;
        Plane *c = p->planes + a->child->index;
        Matrix m = concat(to_unit(a->child), concat(a->child_inv, base));
        double det = fabs(determinant(m)), mag = sqrt(det), stretch = norm(m);
        if (!(mag > 1 && mag <= 32 && stretch <= 2 * mag && fabs(m.e) < 1e7 && fabs(m.f) < 1e7)) return false;
        double side = q->side / mag;
        if (!(side > 0) || (c->side && fabs(c->side - side) > .01 * side)) return false;
        // Compose first, then bound. Multiplying singular values alone
        // can grow exponentially pessimistic for alternating directions.
        // Keep that upper bound for a shared parent with multiple bases.
        Matrix basis = concat(m, q->device);
        basis.e = basis.f = 0;
        double major = q->multiple ? q->major * (stretch / det) : norm(basis) * side * side;
        if (q->multiple || (c->side && memcmp(&basis, &c->device, sizeof basis))) c->multiple = true;
        c->device = basis;
        c->side = side;
        c->major = fmax(c->major, major);
        l->child = c;
        l->m = m;
    }
    if (!stacks)
        for (int j = t->index + 1; j < lib->n && j <= t->index + 16; ++j) {
            if (p->planes[j].pieces && !p->planes[j].alpha && same_cell(t, lib->tiles[j])) {
                q->pieces = p->planes[j].pieces;
                q->count = p->planes[j].count;
                return true;
            }
        }
    CellPaint *layers;
    CellClip *clips;
    int nclips, *ids;
    Box cell = t->box;
    if (stacks) {
        cell.x1 = cell.x0 + t->dx;
        cell.y1 = cell.y0 + t->dy;
    }
    if (!build_cell_layers(&p->arena, t, LABEL_PAINTS, &layers, &clips, &nclips, &ids) ||
        !periodic_layout(&p->arena, cell, t->dx, t->dy, layers, t->n, clips, nclips, ids, &q->pieces, &q->count, 2048,
                         stacks))
        return false;
    return !stacks || stack_layout(p, q, t);
}

static bool unresolved(const Plane *q)
{
    const double sigma = 1. / 8;
    return q->major <= sigma;
}

static bool transfer_job(void *ctx, int i, int slot)
{
    (void)slot;
    Transfer *a = (Transfer *)ctx + i;
    return periodic_weights(a->parent, a->np, a->paint, a->m, a->child, a->nc, a->weights);
}

static Transfer *transfer(Pyramid *p, const Plane *q, int id, Transfer *scratch)
{
    const Material *l = q->layers + id;
    const Plane *c = l->child;
    for (int i = 0; i < p->used; ++i) {
        Transfer *a = p->bands + i;
        if (a->paint == id && a->parent == q->pieces && a->child == c->pieces && !memcmp(&l->m, &a->m, sizeof a->m))
            return a;
    }
    // Bound pairwise strip work independently of DAG depth or fan-out.
    p->work += q->count * c->count * (1 + fabs(l->m.b) + fabs(l->m.d));
    if (p->work > 8e6) return NULL;
    Transfer *a = scratch ? scratch : p->bands + p->used++;
    *a = (Transfer){.parent = q->pieces, .np = q->count, .child = c->pieces, .nc = c->count, .paint = id, .m = l->m};
    if (scratch && !transfer_job(a, 0, 0)) return NULL;
    return a;
}

// The geometry of an aperture is independent of every colour below it.
// Collect a bounded batch before the bottom-up pass, which then only
// needs to combine these weights with the child colours. Extra transfers
// are evaluated synchronously under the same work limit.
static bool prepare_transfers(Pyramid *p, int count)
{
    for (int i = 0; i < count; ++i) {
        const Plane *q = p->planes + i;
        if (!unresolved(q) || q->side > 18) continue;
        for (int k = 0; k < q->paints; ++k) {
            if (p->used == TRANSFERS) goto dispatch;
            if (q->layers[k].child && fabs(determinant(q->layers[k].m)) < 25.0 && !transfer(p, q, k, NULL))
                return false;
        }
    }
dispatch:
    return parallel(p->pool, p->used, transfer_job, p->bands);
}

// Integrate the child's visible paints over the actual aperture, including
// the fractional repeats at its edges. The child's own unresolved material
// has already been averaged over the aperture in which it was visible.
static bool average_material(Pyramid *p, Plane *q, int id)
{
    Material *l = q->layers + id;
    const Plane *c = l->child;
    const double *weights = NULL;
    Transfer scratch;
    if (!unresolved(q) || fabs(determinant(l->m)) >= 25.0) {
        // A resolved parent samples the prefiltered child before its
        // own mask is applied. Use the DC of one full child period here.
        // Within unresolved levels we instead integrate the actual
        // apertures, including partial repeats, to obtain that DC.
        scratch = (Transfer){0};
        for (int i = 0; i < c->count; ++i) {
            const CellPiece *s = c->pieces + i;
            scratch.weights[s->paint] += .5 * (s->hi - s->lo) * (s->r0 - s->l0 + s->r1 - s->l1);
        }
        weights = scratch.weights;
    } else {
        const Transfer *a = transfer(p, q, id, &scratch);
        if (!a) return false;
        weights = a->weights;
    }
    double total = 0;
    for (int i = 0; i < c->paints; ++i) total += weights[i];
    if (fabs(total) < 1e-14) return true;
    Texel ink = {0};
    for (int i = 0; i < c->paints; ++i) {
        double f = weights[i] / total;
        if (!(f >= -1e-8 && f <= 1 + 1e-8)) return false;
        ink += c->layers[i].ink * (float)f;
    }
    l->ink = apply_stack(l, ink, 1);
    return true;
}

static inline Texel texture_at(Texture t, double u, double v)
{
    double x = (u - floor(u)) * t.n, y = (v - floor(v)) * t.n;
    int i = (int)x, j = (int)y;
    if (i >= t.n) {
        i = 0;
        x = 0;
    }
    if (j >= t.n) {
        j = 0;
        y = 0;
    }
    float tx = (float)(x - i), ty = (float)(y - j);
    const Texel *a = t.v + j * (t.n + 2) + i, *b = a + t.n + 2;
    Texel lo = a[0] + (a[1] - a[0]) * tx, hi = b[0] + (b[1] - b[0]) * tx;
    return lo + (hi - lo) * ty;
}

// Mean of clamp(x,0,1) along a straight segment, for exact box coverage
// of one sloping side. Only boundary columns need this calculation.
static inline void extend_row(Texel *row, int n, int pad)
{
    for (int i = 1; i <= pad; ++i) {
        row[-i] = row[n - i] - row[n];
        row[n + i] = row[i] + row[n];
    }
}

typedef struct {
    Kernel k;
    const Plane *plane;
    Texture out;
} FilterJob;

static inline const Texel *tap_row(const Plane *q, int y, Tap tap)
{
    int row = y + tap.y;
    if (row < 0) row += q->height;
    if (row >= q->height) row -= q->height;
    return q->prefix + (size_t)row * q->stride + q->pad + tap.x;
}

static bool filter_row(void *ctx, int y, int slot)
{
    (void)slot;
    const FilterJob *f = ctx;
    const Plane *q = f->plane;
    int n = f->out.n, step = q->n / n;
    Texel *restrict dst = f->out.v + (size_t)y * (n + 2);
    y *= q->height / n;
    memset(dst, 0, (size_t)n * sizeof *dst);
    // Keep an accumulator live across several weights to reduce row traffic.
    int j = 0;
    for (; j + 3 < f->k.count; j += 4) {
        const Tap *t = f->k.taps + j;
        const Texel *a = tap_row(q, y, t[0]), *b = tap_row(q, y, t[1]);
        const Texel *c = tap_row(q, y, t[2]), *d = tap_row(q, y, t[3]);
        float wa = (float)t[0].weight, wb = (float)t[1].weight;
        float wc = (float)t[2].weight, wd = (float)t[3].weight;
#if defined(__aarch64__) && defined(__clang__)
        // The display grid takes every second texel. Use fixed offsets
        // and keep four independent RGBA sums in flight.
        if (step == 2) {
#pragma clang loop unroll_count(4)
            for (int i = 0; i < n; ++i) dst[i] = dst[i] + wa * a[2 * i] + wb * b[2 * i] + wc * c[2 * i] + wd * d[2 * i];
            continue;
        }
#pragma clang loop unroll_count(4)
#endif
        for (int i = 0; i < n; ++i) {
            int x = i * step;
            dst[i] = dst[i] + wa * a[x] + wb * b[x] + wc * c[x] + wd * d[x];
        }
    }
    for (; j < f->k.count; ++j) {
        Tap tap = f->k.taps[j];
        const Texel *src = tap_row(q, y, tap);
        float w = (float)tap.weight;
        for (int i = 0; i < n; ++i) dst[i] += w * src[i * step];
    }
    return true;
}

// At an integer knot the quadratic B-spline weights are (1,6,1)/8.
// Invert that stencil by a causal and an anticausal pass with the stable
// root of z^2+6z+1. Warm up across the periodic seam: |z|^13 < 2e-10.
static void spline_line(Texel *row, int n, int stride)
{
    const float z = -.1715728752538099f, a = 1 - z;
    Texel s = row[(n - 14) * stride];
    for (int i = n - 13; i < n; ++i) s = a * row[i * stride] + z * s;
    for (int i = 0; i < n; ++i) row[i * stride] = s = a * row[i * stride] + z * s;
    s = row[13 * stride];
    for (int i = 12; i >= 0; --i) s = a * row[i * stride] + z * s;
    for (int i = n; i--;) row[i * stride] = s = a * row[i * stride] + z * s;
}

static void close_texture(Texture image, bool spline)
{
    int n = image.n, w = n + 2;
    Texel *v = image.v - w - 1;
    if (spline) {
        for (int y = 0; y < n; ++y) spline_line(image.v + y * w, n, 1);
        for (int x = 0; x < n; ++x) spline_line(image.v + x, n, w);
    }
    for (int y = 0; y < n; ++y) {
        Texel *r = image.v + y * w;
        r[-1] = r[n - 1];
        r[n] = r[0];
    }
    memcpy(v, v + n * w, (size_t)w * sizeof *v);
    memcpy(v + (n + 1) * w, v + w, (size_t)w * sizeof *v);
}

// The box of one device pixel (or one texel of the next larger repeat)
// is a fixed parallelogram in this cell. Integrate its edges once against
// the row prefixes, then slide those weights across all translation phases.
static bool phase_filter(Pyramid *p, const Plane *q, Matrix m, Texture *out, bool display, bool top_pool)
{
    int n = q->n;
    FilterJob f = {.plane = q};
    f.k.pad = q->pad;
    double ax = m.a * q->n * .5, ay = m.b * q->height * .5, bx = m.c * q->n * .5, by = m.d * q->height * .5;
    double det = 4 * (ax * by - ay * bx);
    if (!(fabs(det) > 1e-8 && fabs(ax) + fabs(bx) < q->pad - 1 &&
          fabs(ay) + fabs(by) < (display ? MAX_TAPS : q->height - 1)))
        return false;
    Point corners[] = {{-ax - bx, -ay - by}, {ax - bx, ay - by}, {ax + bx, ay + by}, {bx - ax, by - ay}};
    for (int i = 0; i < 4; ++i)
        if (!kernel_edge(&f.k, corners[i], corners[(i + 1) & 3], 1 / det)) return false;
    // A row index is periodic. Fold it before sliding the filter,
    // even if an edge spans many small periods. The x primitive is
    // instead extended by adding a complete integral on every wrap.
    if (fabs(ay) + fabs(by) >= q->height - 1)
        for (int i = 0; i < f.k.count; ++i) f.k.taps[i].y %= q->height;
    // Integrate the final pixel at half as many phases on each axis.
    // Keep the underlying area grid for child resampling and clipped pixels.
    if (display) {
        if (n < 28 || n % 2) return false;
        n /= 2;
    }
    if ((double)n * (q->line ? 1 : n) * f.k.count > 6e7) return false;
    int w = n + 2;
    // Display filters run side by side, with space reserved by the
    // owner before dispatch. Intermediate filters dispatch their rows.
    Texel *v = display ? out->v : texture_space(p, w, w, true);
    if (!v) return false;
    f.out = (Texture){v + texture_pad(n, q->line), n};
    if (q->line) {
        // All rows or all columns were identical on both backdrops.
        // The translated integral then depends on only one coordinate.
        // Keep the full footprint kernel, but slide it along just that axis.
        Texel *line = f.out.v;
        if (q->line == 1) {
            if (!filter_row(&f, 0, 0)) return false;
        } else
            for (int j = 0; j < n; ++j) {
                int y = j * (q->height / n);
                Texel c = {0};
                for (int i = 0; i < f.k.count; ++i) {
                    Tap tap = f.k.taps[i];
                    c += *tap_row(q, y, tap) * (float)tap.weight;
                }
                line[j] = c;
            }
        spline_line(line, n, 1);
        line[-1] = line[n - 1];
        line[n] = line[0];
    } else {
        if (!parallel((!display || top_pool) ? p->pool : NULL, n, filter_row, &f)) return false;
        close_texture(f.out, display);
    }
    *out = f.out;
    return true;
}

// Low-pass criterion for a periodic detail layer. Preserve the integral
// in its visible aperture, and consider the remaining variation after a
// Gaussian prefilter of standard deviation sigma in device pixels. For a
// unit-cell transform A, harmonic k has frequency |A^-T k| >= |k|/major.
// Each coefficient of a channel in [0,1] has modulus <= 1. If major is
// at most sigma, their filtered sum off DC is bounded by
//   sum(k != 0) exp(-2 pi^2 |k|^2) <= 4a/(1-a)^2, a = exp(-2 pi^2),
// using k^2 >= |k| in both dimensions. Subtracting the aperture average
// at most doubles that bound. Positive area weights add at most one such
// error per level: < 0.00053 byte over 96 levels. This bounds omission of
// filtered detail, separately from curve flattening and grid interpolation.
// All levels still participate in the area calculation.
static inline int pcell(double x)
{
    int i = (int)floor(x);
    return i < 0 ? 0 : i >= PGRID ? PGRID - 1 : i;
}

static bool index_point_plane(Plane *q)
{
    if (q->pbin) return true;
    enum { PBINS = PGRID * PGRID };
    FastPiece *fp = take(&q->indices, (size_t)q->count, sizeof *fp);
    int *start = take(&q->indices, PBINS + 1, sizeof *start);
    uint8_t *bin = take(&q->indices, PBINS, sizeof *bin);
    uint8_t *coarse = take(&q->indices, PCOARSE * PCOARSE, sizeof *coarse);
    if (!fp || !start || !bin || !coarse) return false;
    for (int i = 0; i < q->count; ++i) {
        const CellPiece *s = q->pieces + i;
        double h = s->hi - s->lo;
        fp[i] = (FastPiece){.lo = s->lo,
                            .hi = s->hi,
                            .l0 = s->l0,
                            .sl = h > 0 ? (s->l1 - s->l0) / h : 0.0,
                            .r0 = s->r0,
                            .sr = h > 0 ? (s->r1 - s->r0) / h : 0.0,
                            .paint = s->paint};
    }
    memset(start, 0, (PBINS + 1) * sizeof *start);
    memset(bin, PCLEAR, PBINS);
    int total = 0;
    const double invg = 1.0 / PGRID;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < q->count; ++i) {
            const FastPiece *f = fp + i;
            int y0 = pcell((f->lo - 1e-12) * PGRID), y1 = pcell((f->hi + 1e-12) * PGRID);
            for (int y = y0; y <= y1; ++y) {
                double by0 = y * invg, by1 = (y + 1) * invg;
                double va = fmax(f->lo, by0), vb = fmin(f->hi, by1);
                if (vb <= va && !(y == PGRID - 1 && f->hi >= 1.0 - 1e-12)) continue;
                if (va > vb) va = vb = f->lo;
                double la = f->l0 + (va - f->lo) * f->sl;
                double lb = f->l0 + (vb - f->lo) * f->sl;
                double ra = f->r0 + (va - f->lo) * f->sr;
                double rb = f->r0 + (vb - f->lo) * f->sr;
                int x0 = pcell((fmin(la, lb) - 1e-12) * PGRID);
                int x1 = pcell((fmax(ra, rb) + 1e-12) * PGRID);
                if (pass == 0) {
                    for (int x = x0; x <= x1; ++x) {
                        int j = y * PGRID + x;
                        uint8_t cur = bin[j];
                        if (cur == PCLEAR) bin[j] = (uint8_t)f->paint;
                        else if (cur != f->paint) bin[j] = PBORDER;
                    }
                } else {
                    for (int x = x0; x <= x1; ++x) {
                        int j = y * PGRID + x;
                        if (bin[j] == PBORDER) {
                            q->pindex[start[j + 1]++] = (uint16_t)i;
                        }
                    }
                }
            }
        }
        if (pass == 0) {
            for (int i = 0; i < q->count; ++i) {
                const FastPiece *f = fp + i;
                int y0 = pcell((f->lo - 1e-12) * PGRID), y1 = pcell((f->hi + 1e-12) * PGRID);
                for (int y = y0; y <= y1; ++y) {
                    double by0 = y * invg, by1 = (y + 1) * invg;
                    double va = fmax(f->lo, by0), vb = fmin(f->hi, by1);
                    if (vb <= va && !(y == PGRID - 1 && f->hi >= 1.0 - 1e-12)) continue;
                    if (va > vb) va = vb = f->lo;
                    double la = f->l0 + (va - f->lo) * f->sl;
                    double lb = f->l0 + (vb - f->lo) * f->sl;
                    double ra = f->r0 + (va - f->lo) * f->sr;
                    double rb = f->r0 + (vb - f->lo) * f->sr;
                    int x0 = pcell((fmin(la, lb) - 1e-12) * PGRID);
                    int x1 = pcell((fmax(ra, rb) + 1e-12) * PGRID);
                    for (int x = x0; x <= x1; ++x)
                        if (bin[y * PGRID + x] == PBORDER) ++start[y * PGRID + x + 1];
                }
            }
            for (int j = 0; j < PBINS; ++j) {
                int c = start[j + 1];
                start[j + 1] = total;
                total += c;
            }
            q->pindex = take(&q->indices, (size_t)(total ? total : 1), sizeof(uint16_t));
            if (!q->pindex) return false;
        }
    }
    for (int cy = 0; cy < PCOARSE; ++cy) {
        for (int cx = 0; cx < PCOARSE; ++cx) {
            int x0 = cx << PSHIFT, y0 = cy << PSHIFT;
            uint8_t k = bin[y0 * PGRID + x0];
            if (k < LAYERS) {
                for (int dy = 0; dy < (1 << PSHIFT) && k < LAYERS; ++dy) {
                    const uint8_t *row = bin + (y0 + dy) * PGRID + x0;
                    for (int dx = 0; dx < (1 << PSHIFT); ++dx)
                        if (row[dx] != k) {
                            k = PBORDER;
                            break;
                        }
                }
            } else {
                k = PBORDER;
            }
            coarse[cy * PCOARSE + cx] = k;
        }
    }
    q->fpieces = fp;
    q->pstart = start;
    q->pbin = bin;
    q->pcoarse = coarse;
    return true;
}

static int point_paint_border_fallback(const Plane *q, int j, double u, double v)
{
    int fallback = -1;
    double best_d = 1e9;
    const FastPiece *fp = q->fpieces;
    const uint16_t *pindex = q->pindex;
    int end = q->pstart[j + 1];
    for (int i = q->pstart[j]; i < end; ++i) {
        const FastPiece *f = fp + pindex[i];
        if (v < f->lo || v > f->hi) continue;
        double dv = v - f->lo;
        double l = f->l0 + dv * f->sl;
        double r = f->r0 + dv * f->sr;
        double d = 0.0;
        if (u < l) d = l - u;
        else if (u > r) d = u - r;
        if (v == f->hi) d += 1e-12;
        if (d < best_d) {
            best_d = d;
            fallback = f->paint;
        }
    }
    return fallback >= 0 ? fallback : fp[0].paint;
}

static inline int point_paint_border(const Plane *q, int j, double u, double v)
{
    const FastPiece *restrict fp = q->fpieces;
    const uint16_t *restrict pindex = q->pindex;
    int end = q->pstart[j + 1];
    for (int i = q->pstart[j]; i < end; ++i) {
        const FastPiece *f = fp + pindex[i];
        if (v >= f->lo && v < f->hi) {
            double dv = v - f->lo;
            double l = f->l0 + dv * f->sl;
            double r = f->r0 + dv * f->sr;
            if (u >= l && u < r) return f->paint;
        }
    }
    return point_paint_border_fallback(q, j, u, v);
}

static inline uint32_t to_u32_phase(double x)
{
    x -= floor(x);
    double s = x * 4294967296.0;
    if (s >= 4294967296.0) return 0u;
    return (uint32_t)s;
}

// Valid when |x| < 200 (guaranteed for wrapped l->m on unit square [0,1)^2 since stretch <= 64).
static inline uint32_t frac_u32_fast(double x)
{
    return (uint32_t)(uint64_t)((x + 256.0) * 4294967296.0);
}

static Texel point_plane_u32(const Plane *q, uint32_t ru, uint32_t rv, int depth)
{
    for (;;) {
        int j = (int)(((rv >> 25) << 7) | (ru >> 25));
        uint8_t k = q->pbin[j];
        double u = (double)ru * 0x1p-32, v = (double)rv * 0x1p-32;
        int id = __builtin_expect(k < LAYERS, 1) ? (int)k : point_paint_border(q, j, u, v);
        const Material *l = q->layers + id;
        if (!l->child || unresolved(l->child) || depth >= 16) return l->ink;
        double cx = l->m.a * u + l->m.c * v + l->m.e;
        double cy = l->m.b * u + l->m.d * v + l->m.f;
        uint32_t cu = frac_u32_fast(cx), cv = frac_u32_fast(cy);
        if (l->stack) return apply_stack(l, point_plane_u32(l->child, cu, cv, depth + 1), 1);
        q = l->child;
        ru = cu;
        rv = cv;
        ++depth;
    }
}

static inline Texel point_plane(const Plane *q, double u, double v, int depth)
{
    return point_plane_u32(q, to_u32_phase(u), to_u32_phase(v), depth);
}

static inline Texel leaf_grid_sum_u32(const Plane *q, uint32_t u_row, uint32_t v_row, uint32_t dux32, uint32_t dvx32,
                                      uint32_t duy32, uint32_t dvy32, int nx, int ny)
{
    const uint8_t *restrict pbin = q->pbin;
    const Material *restrict layers = q->layers;
    Texel s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0};
    for (int sj = 0; sj < ny; ++sj, u_row += duy32, v_row += dvy32) {
        uint32_t ru = u_row, rv = v_row;
        for (int si = 0; si < nx; si += 4) {
            int j0 = (int)(((rv >> 25) << 7) | (ru >> 25));
            uint8_t k0 = pbin[j0];
            s0 += __builtin_expect(k0 < LAYERS, 1)
                      ? layers[k0].ink
                      : layers[point_paint_border(q, j0, (double)ru * 0x1p-32, (double)rv * 0x1p-32)].ink;
            ru += dux32;
            rv += dvx32;

            int j1 = (int)(((rv >> 25) << 7) | (ru >> 25));
            uint8_t k1 = pbin[j1];
            s1 += __builtin_expect(k1 < LAYERS, 1)
                      ? layers[k1].ink
                      : layers[point_paint_border(q, j1, (double)ru * 0x1p-32, (double)rv * 0x1p-32)].ink;
            ru += dux32;
            rv += dvx32;

            int j2 = (int)(((rv >> 25) << 7) | (ru >> 25));
            uint8_t k2 = pbin[j2];
            s2 += __builtin_expect(k2 < LAYERS, 1)
                      ? layers[k2].ink
                      : layers[point_paint_border(q, j2, (double)ru * 0x1p-32, (double)rv * 0x1p-32)].ink;
            ru += dux32;
            rv += dvx32;

            int j3 = (int)(((rv >> 25) << 7) | (ru >> 25));
            uint8_t k3 = pbin[j3];
            s3 += __builtin_expect(k3 < LAYERS, 1)
                      ? layers[k3].ink
                      : layers[point_paint_border(q, j3, (double)ru * 0x1p-32, (double)rv * 0x1p-32)].ink;
            ru += dux32;
            rv += dvx32;
        }
    }
    return (s0 + s1) + (s2 + s3);
}

static inline int uniform_pbin_box(const Plane *q, double x0, double y0, double x1, double y1)
{
    if (x0 < 0.0 || x1 >= 1.0 || y0 < 0.0 || y1 >= 1.0) return PBORDER;
    int ix0 = (int)(x0 * PGRID), ix1 = (int)(x1 * PGRID);
    int iy0 = (int)(y0 * PGRID), iy1 = (int)(y1 * PGRID);
    int cx0 = ix0 >> PSHIFT, cx1 = ix1 >> PSHIFT;
    int cy0 = iy0 >> PSHIFT, cy1 = iy1 >> PSHIFT;
    const uint8_t *restrict coarse = q->pcoarse;
    uint8_t ck = coarse[cy0 * PCOARSE + cx0];
    if (ck < LAYERS) {
        bool all_same = true;
        for (int cy = cy0; cy <= cy1 && all_same; ++cy) {
            const uint8_t *row = coarse + cy * PCOARSE;
            for (int cx = cx0; cx <= cx1; ++cx)
                if (row[cx] != ck) {
                    all_same = false;
                    break;
                }
        }
        if (all_same) return (int)ck;
    }
    const uint8_t *restrict pbin = q->pbin;
    uint8_t k = pbin[iy0 * PGRID + ix0];
    if (k >= LAYERS) return PBORDER;
    for (int y = iy0; y <= iy1; ++y) {
        const uint8_t *row = pbin + y * PGRID;
        for (int x = ix0; x <= ix1; ++x)
            if (row[x] != k) return PBORDER;
    }
    return (int)k;
}

static Texel ssaa_mixed4(const Node *node, double bu0, double bv0, double du_shift, double dv_shift, bool inside_unit)
{
    const Plane *q = node->plane;
    uint32_t dux32 = node->dux32, dvx32 = node->dvx32;
    uint32_t duy32 = node->duy32, dvy32 = node->dvy32;
    const uint8_t *restrict pbin = q->pbin;
    const Material *restrict layers = q->layers;
    Texel sum = {0};
    if (inside_unit) {
        double fu0 = bu0 - du_shift, fv0 = bv0 - dv_shift;
        uint32_t u_row = (uint32_t)(uint64_t)(fu0 * 4294967296.0);
        uint32_t v_row = (uint32_t)(uint64_t)(fv0 * 4294967296.0);
        unsigned child_ready = 0;
        uint32_t cu0[LAYERS], cv0[LAYERS];
        for (int sj = 0; sj < 4; ++sj, u_row += duy32, v_row += dvy32) {
            uint32_t ru = u_row, rv = v_row;
            for (int si = 0; si < 4; ++si, ru += dux32, rv += dvx32) {
                int j = (int)(((rv >> 25) << 7) | (ru >> 25));
                uint8_t k = pbin[j];
                int id = __builtin_expect(k < LAYERS, 1)
                             ? (int)k
                             : point_paint_border(q, j, (double)ru * 0x1p-32, (double)rv * 0x1p-32);
                const Material *l = layers + id;
                if (!l->child || unresolved(l->child)) {
                    sum += l->ink;
                    continue;
                }
                const Plane *child = l->child;
                const Node *cn = node->next[id];
                if (!(child_ready & (1u << id))) {
                    double cx = l->m.a * fu0 + l->m.c * fv0 + l->m.e;
                    double cy = l->m.b * fu0 + l->m.d * fv0 + l->m.f;
                    cu0[id] = frac_u32_fast(cx);
                    cv0[id] = frac_u32_fast(cy);
                    child_ready |= 1u << id;
                }
                uint32_t cu = cu0[id] + (uint32_t)si * cn->dux32 + (uint32_t)sj * cn->duy32;
                uint32_t cv = cv0[id] + (uint32_t)si * cn->dvx32 + (uint32_t)sj * cn->dvy32;
                Texel c;
                if (child->leaf_resolved) {
                    int cj = (int)(((cv >> 25) << 7) | (cu >> 25));
                    uint8_t ck = child->pbin[cj];
                    c = __builtin_expect(ck < LAYERS, 1)
                            ? child->layers[ck].ink
                            : child->layers[point_paint_border(child, cj, (double)cu * 0x1p-32, (double)cv * 0x1p-32)].ink;
                } else {
                    c = point_plane_u32(child, cu, cv, 1);
                }
                sum += l->stack ? apply_stack(l, c, 1) : c;
            }
        }
        return sum;
    }
    uint32_t u_row = to_u32_phase(bu0), v_row = to_u32_phase(bv0);
    for (int sj = 0; sj < 4; ++sj, u_row += duy32, v_row += dvy32) {
        uint32_t ru = u_row, rv = v_row;
        for (int si = 0; si < 4; ++si, ru += dux32, rv += dvx32) sum += point_plane_u32(q, ru, rv, 0);
    }
    return sum;
}

static Texel ssaa_block4(const Node *node, double bu0, double bv0, double dux, double dvx, double duy, double dvy,
                         double brx, double bry, bool px_inside, int depth)
{
    const Plane *q = node->plane;
    if (q->leaf_resolved)
        return leaf_grid_sum_u32(q, to_u32_phase(bu0), to_u32_phase(bv0), node->dux32, node->dvx32, node->duy32,
                                 node->dvy32, 4, 4);
    double cu = bu0 + 1.5 * (dux + duy), cv = bv0 + 1.5 * (dvx + dvy);
    double du_shift, dv_shift, cux, cvy;
    bool inside_unit;
    if (px_inside) {
        du_shift = 0.0;
        dv_shift = 0.0;
        cux = cu;
        cvy = cv;
        inside_unit = true;
    } else {
        du_shift = floor(cu);
        dv_shift = floor(cv);
        cux = cu - du_shift;
        cvy = cv - dv_shift;
        inside_unit = cux - brx >= 0.0 && cux + brx < 1.0 && cvy - bry >= 0.0 && cvy + bry < 1.0;
    }
    if (inside_unit) {
        int k = uniform_pbin_box(q, cux - brx, cvy - bry, cux + brx, cvy + bry);
        if (k < LAYERS) {
            const Material *l = q->layers + k;
            if (!l->child || unresolved(l->child) || depth >= 16) return l->ink * 16.f;
            Point cp0 = map(l->m, bu0 - du_shift, bv0 - dv_shift);
            const Node *cn = node->next[k];
            Matrix cm = cn->m;
            double cdux = cm.a * (1.0 / 16.0), cdvx = cm.b * (1.0 / 16.0);
            double cduy = cm.c * (1.0 / 16.0), cdvy = cm.d * (1.0 / 16.0);
            double cbrx = 0.125 * (fabs(cm.a) + fabs(cm.c)) + 1e-12;
            double cbry = 0.125 * (fabs(cm.b) + fabs(cm.d)) + 1e-12;
            Texel sub = ssaa_block4(cn, cp0.x, cp0.y, cdux, cdvx, cduy, cdvy, cbrx, cbry, false, depth + 1);
            return l->stack ? apply_stack(l, sub, 16.f) : sub;
        }
    }
    return ssaa_mixed4(node, bu0, bv0, du_shift, dv_shift, inside_unit);
}

static Texel ssaa16_node(const Node *node, Point p)
{
    const Plane *q = node->plane;
    Matrix m = node->m;
    double dux = m.a * (1.0 / 16.0), dvx = m.b * (1.0 / 16.0);
    double duy = m.c * (1.0 / 16.0), dvy = m.d * (1.0 / 16.0);
    double u0 = p.x - 0.5 * (m.a + m.c) + 0.5 * (dux + duy);
    double v0 = p.y - 0.5 * (m.b + m.d) + 0.5 * (dvx + dvy);
    if (q->leaf_resolved)
        return leaf_grid_sum_u32(q, to_u32_phase(u0), to_u32_phase(v0), node->dux32, node->dvx32, node->duy32,
                                 node->dvy32, 16, 16) *
               (1.f / 256.f);

    double px_rx = 0.5 * (fabs(m.a) + fabs(m.c)) + 1e-12;
    double px_ry = 0.5 * (fabs(m.b) + fabs(m.d)) + 1e-12;
    bool px_inside = p.x >= px_rx && p.x < 1.0 - px_rx && p.y >= px_ry && p.y < 1.0 - px_ry;
    double brx = 0.25 * px_rx;
    double bry = 0.25 * px_ry;
    Texel sum = {0};
    for (int bj = 0; bj < 4; ++bj) {
        double bu = u0 + (4 * bj) * duy;
        double bv = v0 + (4 * bj) * dvy;
        for (int bi = 0; bi < 4; ++bi, bu += 4.0 * dux, bv += 4.0 * dvx) {
            sum += ssaa_block4(node, bu, bv, dux, dvx, duy, dvy, brx, bry, px_inside, 0);
        }
    }
    return sum * (1.f / 256.f);
}

static bool prepare_plane(Pyramid *p, Plane *q)
{
    bool has_resolved_child = false;
    for (int i = 0; i < q->paints; ++i) {
        Material *l = q->layers + i;
        if (!l->child) continue;
        if (unresolved(l->child)) {
            if (!average_material(p, q, i)) return false;
        } else {
            if (unresolved(q)) return false;
            l->m.e -= floor(l->m.e);
            l->m.f -= floor(l->m.f);
            has_resolved_child = true;
        }
    }
    if (unresolved(q)) return true;
    q->leaf_resolved = !has_resolved_child;
    return index_point_plane(q);
}

// For each possible pixel centre store only the trapezoids its footprint
// could touch. Enclose every device orientation that uses this plane.
static bool index_plane(Pyramid *p, Plane *q)
{
    (void)p;
    if (q->start) return true;
    enum { BINS = GRID * GRID };
    int *start = take(&q->indices, BINS + 1, sizeof(int));
    if (!start) return false;
    q->start = start;
    memset(start, 0, (BINS + 1) * sizeof(int));
    uint16_t *bin = take(&q->indices, BINS, sizeof *bin);
    if (!bin) return false;
    q->bin = bin;
    for (int i = 0; i < BINS; ++i) bin[i] = CLEAR;
    double r = fmax(.8 / q->side, q->radius);
    // A footprint crossing the seam is contained in the strip of width
    // 2r around the unit square, after wrapping. If that entire strip
    // has one flat paint there is no seam to integrate.
    int rim = CLEAR;
    for (int i = 0; i < q->count; ++i) {
        const CellPiece *s = q->pieces + i;
        if (s->lo >= 2 * r && s->hi <= 1 - 2 * r && s->l0 >= 2 * r && s->l1 >= 2 * r && s->r0 <= 1 - 2 * r &&
            s->r1 <= 1 - 2 * r)
            continue;
        if (rim == CLEAR) rim = s->paint;
        if (rim != s->paint || q->layers[rim].child) {
            rim = BORDER;
            break;
        }
    }
    q->rim = rim == CLEAR ? BORDER : rim;
    int total = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < q->count; ++i) {
            const CellPiece *s = q->pieces + i;
            int y0 = cell((s->lo - r) * GRID), y1 = cell((s->hi + r) * GRID);
            int x0 = cell((fmin(s->l0, s->l1) - r) * GRID), x1 = cell((fmax(s->r0, s->r1) + r) * GRID);
            for (int y = y0; y <= y1; ++y) {
                if (!pass && (total += x1 - x0 + 1) > (1 << 19)) return false;
                for (int j = y * GRID + x0; j <= y * GRID + x1; ++j) {
                    if (!pass) {
                        ++start[j];
                        if (bin[j] == CLEAR) bin[j] = (uint16_t)s->paint;
                        else if (bin[j] != s->paint) bin[j] = BORDER;
                    } else q->index[--start[j]] = (uint16_t)i;
                }
            }
        }
        if (!pass) {
            for (int j = 1; j <= BINS; ++j) start[j] += start[j - 1];
            q->index = take(&q->indices, (size_t)total, sizeof(uint16_t));
            if (!q->index) return false;
        }
    }
    (void)0;
    if (q->rim == BORDER) {
        int margin = (int)ceil(r * GRID);
        for (int i = 0; i < GRID; ++i)
            for (int j = 0; j < margin; ++j) {
                bin[i * GRID + j] = bin[i * GRID + GRID - 1 - j] = BORDER;
                bin[j * GRID + i] = bin[(GRID - 1 - j) * GRID + i] = BORDER;
            }
    }
    return true;
}

// On a scan line let one step advance a bin on the faster axis. During
// this step a centre can enter only three neighbouring bins, and it ends
// in one of the two forward bins. Compute a conservative run length from
// their smaller clearance, working backwards along both axes. Orientation
// belongs to this placement, even when its plane is shared.
static void index_runs(Pyramid *p, Node *node)
{
    if (p->pixels < 4 * GRID * GRID) return;
    Byte *d = take(&node->plane->indices, GRID * GRID, 1);
    if (!d) return;
    const uint16_t *bin = node->plane->bin;
    Matrix m = node->m;
    int sx = m.a < 0 ? -1 : 1, sy = m.b < 0 ? -GRID : GRID;
    int along = fabs(m.a) >= fabs(m.b) ? sx : sy;
    double width = 1 / (GRID * fmax(fabs(m.a), fabs(m.b)));
    int step = sx + sy;
    for (int j = 0; j < GRID; ++j) {
        int y = sy < 0 ? j : GRID - 1 - j;
        for (int i = 0; i < GRID; ++i) {
            int x = sx < 0 ? i : GRID - 1 - i;
            int k = y * GRID + x, c = bin[k];
            d[k] = 0;
            if (i && j && c < LAYERS && bin[k + step] == c && bin[k + sx] == c && bin[k + sy] == c) {
                int a = d[k + along], b = d[k + step];
                d[k] = (Byte)(1 + (a < b ? a : b));
            }
        }
    }
    for (int j = 0; j < GRID * GRID; ++j) {
        int n = (int)(d[j] * width);
        d[j] = (Byte)(n > 254 ? 254 : n);
    }
    node->advance = d;
}

static bool prepare_node(Pyramid *p, Plane *q, Matrix m, Node **out, int depth)
{
    if (depth > 16 || !matrix_ok(m)) return false;
    for (int i = 0; i < p->count; ++i) {
        Node *a = p->nodes + i;
        Matrix b = a->m;
        if (a->plane == q && fabs(m.a - b.a) + fabs(m.b - b.b) + fabs(m.c - b.c) + fabs(m.d - b.d) < 1e-13) {
            *out = a;
            return true;
        }
    }
    if (p->count >= MAX_NODES || !(norm(m) * q->side < 2)) return false;
    q->radius = fmax(q->radius, .5 * fmax(fabs(m.a) + fabs(m.c), fabs(m.b) + fabs(m.d)));
    Node *node = p->nodes + p->count++;
    *node = (Node){.plane = q,
                   .m = m,
                   .dux32 = to_u32_phase(m.a * (1.0 / 16.0)),
                   .dvx32 = to_u32_phase(m.b * (1.0 / 16.0)),
                   .duy32 = to_u32_phase(m.c * (1.0 / 16.0)),
                   .dvy32 = to_u32_phase(m.d * (1.0 / 16.0))};
    *out = node;
    for (int i = 0; i < q->paints; ++i) {
        Material *l = q->layers + i;
        if (l->child && !unresolved(l->child) &&
            !prepare_node(p, l->child, concat(l->m, m), node->next + i, depth + 1))
            return false;
    }
    return true;
}

// Final phase filters depend only on finished area grids. Index each
// large plane once and build all of its orientation-dependent run maps
// in the same task. The immutable placement graph never shares scratch.
static bool finish_node(void *ctx, int i, int slot)
{
    (void)slot;
    Pyramid *p = ctx;
    Node *node = p->nodes + i;
    Plane *q = node->plane;
    if (q->radius >= 0.25) return true;
    for (int j = 0; j < i; ++j)
        if (p->nodes[j].plane == q) return true;
    if (!index_plane(p, q)) return false;
    for (int j = i; j < p->count; ++j)
        if (p->nodes[j].plane == q) index_runs(p, p->nodes + j);
    return true;
}

enum { POLY_LIMIT = 64 };
typedef struct {
    Point p[POLY_LIMIT];
    int n;
} Polygon;

static double oriented_area(const Polygon *s)
{
    Point a = s->p[0], b = s->p[1];
    double area = 0;
    for (int i = 2; i < s->n; ++i) {
        Point c = s->p[i];
        area += (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        b = c;
    }
    return .5 * area;
}

static double polygon_area(const Polygon *s) { return fabs(oriented_area(s)); }

// Integrate a clipped edge in horizontal texture bands. The mean x of
// each piece is its midpoint, so this preserves area exactly. Interpolate
// the horizontal colour primitive there instead of tracing every crossed
// column as well. Full pixel footprints still use the exact grid kernel.
static inline Texel integrate_segment(const Plane *q, Point a, Point b)
{
    if (fabs(a.y - b.y) < 1.e-14) return (Texel){0};
    float sign = 1;
    if (a.y > b.y) {
        Point t = a;
        a = b;
        b = t;
        sign = -1;
    }
    double dy = b.y - a.y, dx = b.x - a.x;
    int j = (int)floor(a.y), n = q->height;
    int row = j < 0 ? j + n : j >= n ? j - n : j;
    if ((unsigned)row >= (unsigned)n) row = (row % n + n) % n;
    double start = q->pad + a.x;
    const Texel *r = q->prefix + row * q->stride;
    if (b.y <= j + 1) {
        double x = start + .5 * dx;
        int i = (int)x;
        return (r[i] + (r[i + 1] - r[i]) * (float)(x - i)) * (sign * (float)dy);
    }
    double slope = dx / dy, hi = j + 1 - a.y;
    double x = start + .5 * hi * slope;
    int i = (int)x;
    Texel sum = (r[i] + (r[i + 1] - r[i]) * (float)(x - i)) * (float)hi;
    x = start + (hi + .5) * slope;
    int stop = (int)floor(b.y);
    for (++j; j < stop; ++j) {
        if (++row == n) {
            row = 0;
            r = q->prefix;
        } else r += q->stride;
        i = (int)x;
        sum += r[i] + (r[i + 1] - r[i]) * (float)(x - i);
        x += slope;
    }
    if (b.y > stop) {
        if (++row == n) r = q->prefix;
        else r += q->stride;
        double h = b.y - stop;
        x = q->pad + b.x - .5 * h * slope;
        i = (int)x;
        sum += (r[i] + (r[i + 1] - r[i]) * (float)(x - i)) * (float)h;
    }
    return sign * sum;
}

// Evaluate a clipped pixel against the same finite-area representation
// as the full-pixel filter. Only the fragments touching a parent edge
// need this integration. The footprint spans less than half a period.
static Texel partial_texture(const Plane *q, const Polygon *s)
{
    int n = q->n, h = q->height;
    double ox = floor(s->p[0].x), oy = floor(s->p[0].y);
    Point last = s->p[s->n - 1];
    Point a = {(last.x - ox) * n, (last.y - oy) * h};
    Texel integral = {0};
    for (int i = 0; i < s->n; ++i) {
        Point b = {(s->p[i].x - ox) * n, (s->p[i].y - oy) * h};
        integral += integrate_segment(q, a, b);
        a = b;
    }
    if (q->alpha) return integral * (float)(copysign(1., oriented_area(s)) / (n * h));
    double weight = polygon_area(s);
    if (fabsf(integral[3]) <= 1.e-6f) return (Texel){0};
    return integral * (float)(weight / integral[3]);
}

static inline bool crosses_piece(const CellPiece *s, double x0, double y0, double x1, double y1)
{
    if (s->lo >= y1 || s->hi <= y0 || (s->l0 >= x1 && s->l1 >= x1) || (s->r0 <= x0 && s->r1 <= x0)) return false;
    // Test the sloping sides only over the common vertical extent.
    if (s->l0 >= x1 || s->l1 >= x1 || s->r0 <= x0 || s->r1 <= x0) {
        double h = s->hi - s->lo;
        double lo = y0 > s->lo ? y0 - s->lo : 0, hi = y1 < s->hi ? y1 - s->lo : h;
        double l = s->l1 - s->l0, r = s->r1 - s->r0;
        if (l * (l > 0 ? lo : hi) > (x1 - s->l0 + 1.e-14) * h || r * (r > 0 ? hi : lo) < (x0 - s->r0 - 1.e-14) * h)
            return false;
    }
    return true;
}

// The last phase grid uses quadratic splines with a one-texel halo.

static inline Texel spline_at(Texture t, int i, int j, float a, float b)
{
    const Texel *r = t.v + (j - 1) * (t.n + 2) + (i - 1);
    float x0 = .5f * (.5f - a) * (.5f - a), x2 = .5f * (.5f + a) * (.5f + a), x1 = .75f - a * a;
    Texel row[3];
    for (int k = 0; k < 3; ++k) {
        const Texel *c = r + k * (t.n + 2);
        row[k] = c[0] * x0 + c[1] * x1 + c[2] * x2;
    }
    return row[0] * (.5f * (.5f - b) * (.5f - b)) + row[1] * (.75f - b * b) + row[2] * (.5f * (.5f + b) * (.5f + b));
}

static inline Texel interpolate(Texture t, double u, double v)
{
    double x = (u - floor(u)) * t.n, y = (v - floor(v)) * t.n;
    int i = (int)(x + .5), j = (int)(y + .5);
    return spline_at(t, i == t.n ? 0 : i, j == t.n ? 0 : j, (float)(x - i), (float)(y - j));
}

static inline int single_paint(const Plane *q, int j, Point p, double rx, double ry)
{
    if (p.x < rx || p.x > 1 - rx || p.y < ry || p.y > 1 - ry) return q->rim;
    int k = CLEAR;
    for (int i = q->start[j]; i < q->start[j + 1]; ++i) {
        const CellPiece *s = q->pieces + q->index[i];
        if (s->paint == k || !crosses_piece(s, p.x - rx, p.y - ry, p.x + rx, p.y + ry)) continue;
        if (k != CLEAR) return BORDER;
        k = s->paint;
    }
    return k;
}

// The scanline has already wrapped the centre and located its bin.
// Only recompute those coordinates when descending to another plane.
static Texel sample_node(const Node *node, Point p, int j)
{
    for (;;) {
        const Plane *q = node->plane;
        Matrix m = node->m;
        int k = q->bin ? q->bin[j] : BORDER;
        if (k == BORDER && q->bin) {
            double rx = .5 * (fabs(m.a) + fabs(m.c)), ry = .5 * (fabs(m.b) + fabs(m.d));
            k = single_paint(q, j, p, rx, ry);
        }
        if (k == BORDER || k == CLEAR) return ssaa16_node(node, p);
        const Material *l = q->layers + k;
        if (!l->child || unresolved(l->child)) return l->ink;
        p = map(l->m, p.x, p.y);
        node = node->next[k];
        p.x -= floor(p.x);
        p.y -= floor(p.y);
        j = cell(p.y * GRID) * GRID + cell(p.x * GRID);
        if (l->stack) return apply_stack(l, sample_node(node, p, j), 1);
    }
}

static inline void paint_texel(Byte *dst, Texel c)
{
    // Clamp all channels before conversion. Reconstruction at a steep
    // colour transition can ring slightly outside the display gamut.
    typedef int Wide __attribute__((vector_size(16)));
    Texel v = 255.f * c + .5f, lo = {0}, hi = {255, 255, 255, 255};
    v = (Texel)((Wide)(v >= lo) & (Wide)v);
    Wide high = v > hi;
    v = (Texel)((~high & (Wide)v) | (high & (Wide)hi));
    Wide w = __builtin_convertvector(v, Wide);
    dst[0] = (Byte)w[0];
    dst[1] = (Byte)w[1];
    dst[2] = (Byte)w[2];
}

// In a run of whole pixels a translation is a constant phase step.
// Bias by half a knot so that the high bits select the nearest knot,
// including at the seam. Rounding the step once contributes at most
// 2^-41 knot per pixel. Restart from the transform at every span.
typedef struct {
    int64_t pos, step, period;
} PhaseStep;

static inline PhaseStep phase_step(double u, double du, int n)
{
    int64_t period = (int64_t)n << 40;
    int64_t pos = (int64_t)((u - floor(u)) * period) + (1LL << 39);
    if (pos >= period) pos -= period;
    return (PhaseStep){pos, (int64_t)((du - floor(du)) * period + .5), period};
}

static inline int next_knot(PhaseStep *s, float *offset)
{
    int64_t p = s->pos;
    s->pos += s->step;
    if (s->pos >= s->period) s->pos -= s->period;
    *offset = (float)((p & ((1LL << 40) - 1)) - (1LL << 39)) * 0x1p-40f;
    return (int)(p >> 40);
}

static inline void texture_span(Texture t, Byte *dst, int length, Point p, Matrix m, bool over, float opacity)
{
    PhaseStep u = phase_step(p.x, m.a, t.n), v = phase_step(p.y, m.b, t.n);
    if (!over) {
        for (int i = 0; i < length; ++i, dst += 3) {
            float a, b;
            int x = next_knot(&u, &a), y = next_knot(&v, &b);
            paint_texel(dst, spline_at(t, x, y, a, b));
        }
        return;
    }
    const float inv255 = 1.f / 255.f;
    for (int i = 0; i < length; ++i, dst += 3) {
        float a, b;
        int x = next_knot(&u, &a), y = next_knot(&v, &b);
        Texel c = spline_at(t, x, y, a, b) * opacity;
        if (c[3] <= 1e-4f) continue;
        if (c[3] < 1.f - 1e-4f) c += (1.f - c[3]) * (Texel){dst[0] * inv255, dst[1] * inv255, dst[2] * inv255, 0};
        paint_texel(dst, c);
    }
}

static void paint_span(const Node *node, Byte *dst, int length, Point p)
{
    const Plane *q = node->plane;
    Matrix m = node->m;
    if (q->leaf_resolved) {
        double dux = m.a * (1.0 / 16.0), dvx = m.b * (1.0 / 16.0);
        double duy = m.c * (1.0 / 16.0), dvy = m.d * (1.0 / 16.0);
        uint32_t dux32 = node->dux32, dvx32 = node->dvx32;
        uint32_t duy32 = node->duy32, dvy32 = node->dvy32;
        double u0 = p.x - 0.5 * (m.a + m.c) + 0.5 * (dux + duy);
        double v0 = p.y - 0.5 * (m.b + m.d) + 0.5 * (dvx + dvy);
        if (q->alpha && !node->on_paper) {
            for (int i = 0; i < length; ++i, dst += 3, u0 += m.a, v0 += m.b) {
                Texel c = leaf_grid_sum_u32(q, to_u32_phase(u0), to_u32_phase(v0), dux32, dvx32, duy32, dvy32, 16, 16) *
                          (1.f / 256.f);
                paint_texel(dst, c + (1 - c[3]) * (Texel){dst[0] / 255.f, dst[1] / 255.f, dst[2] / 255.f, 0});
            }
        } else {
            for (int i = 0; i < length; ++i, dst += 3, u0 += m.a, v0 += m.b) {
                Texel c = leaf_grid_sum_u32(q, to_u32_phase(u0), to_u32_phase(v0), dux32, dvx32, duy32, dvy32, 16, 16) *
                          (1.f / 256.f);
                paint_texel(dst, c);
            }
        }
        return;
    }
    if (node->image.v) {
        texture_span(node->image, dst, length, p, m, q->alpha && !node->on_paper, 1);
        return;
    }
    if (q->alpha && !node->on_paper) {
        for (int i = 0; i < length; ++i, dst += 3, p.x += m.a, p.y += m.b) {
            Point u = {p.x - floor(p.x), p.y - floor(p.y)};
            Texel c = sample_node(node, u, cell(u.y * GRID) * GRID + cell(u.x * GRID));
            paint_texel(dst, c + (1 - c[3]) * (Texel){dst[0] / 255.f, dst[1] / 255.f, dst[2] / 255.f, 0});
        }
        return;
    }
    while (length > 0) {
        Point u = {p.x - floor(p.x), p.y - floor(p.y)};
        int j = cell(u.y * GRID) * GRID + cell(u.x * GRID);
        int n = node->advance ? 1 + node->advance[j] : 1;
        if (n > length) n = length;
        if (q->bin && q->bin[j] < LAYERS) {
            int k = q->bin[j];
            const Material *l = q->layers + k;
            if (l->child && !unresolved(l->child)) {
                Point z = map(l->m, u.x, u.y);
                const Node *c = node->next[k];
                if (n == 1 && c->image.v) paint_texel(dst, interpolate(c->image, z.x, z.y));
                else paint_span(c, dst, n, z);
            } else {
                Byte rgb[3];
                paint_texel(rgb, l->ink);
                for (int i = 0; i < n; ++i) {
                    dst[3 * i] = rgb[0];
                    dst[3 * i + 1] = rgb[1];
                    dst[3 * i + 2] = rgb[2];
                }
            }
        } else paint_texel(dst, sample_node(node, u, j));
        p.x += n * m.a;
        p.y += n * m.b;
        length -= n;
        dst += 3 * n;
    }
}

static void sample_run(const Node *root, Byte *dst, int row, int x, int end)
{ paint_span(root, dst + 3 * x, end - x, map(root->m, x + .5, row + .5)); }

static bool sample_row(void *ctx, int row, int slot)
{
    (void)slot;
    const Pyramid *p = ctx;
    const JobData *job = p->job;
    if (job->stamp) {
        sample_run(p->root, job->stamp + (size_t)row * 3 * job->nx, row, 0, job->nx);
        return true;
    }
    row += (int)round(job->clip.y0);
    Byte *dst = job->im->data + (size_t)row * 3 * job->im->w;
    Cut cuts[MAX_CROSSINGS];
    int count = mask_cuts(job, row, cuts), winding = 0;
    for (int i = 0; i + 1 < count; ++i) {
        winding += cuts[i].delta;
        if (job->path.even ? !(winding & 1) : !winding) continue;
        sample_run(p->root, dst, row, cuts[i].x, cuts[i + 1].x);
    }
    return true;
}

// At fractional zoom, cut boundary pixels at the actual mask coordinates.
// The winding is constant in each open rectangle. Integrate the pattern
// over that rectangle, preserving its correlation with the mask.
static bool fractional_row(void *ctx, int row, int slot)
{
    (void)slot;
    const Pyramid *p = ctx;
    const JobData *job = p->job;
    row += (int)floor(job->clip.y0);
    Byte *dst = job->im->data + (size_t)row * 3 * job->im->w;
    Matrix m = p->root->m;
    double scale = 1 / fabs(determinant(m));
    for (int x = (int)floor(job->clip.x0); x < job->clip.x1; ++x) {
        Box pixel = {x, row, x + 1, row + 1};
        // Between consecutive vertical edges a complete scanline
        // interval has a single winding. Integrate edge pixels below.
        int end = (int)floor(job->clip.x1);
        for (int i = 0; i < job->path.count; ++i) {
            double a = job->path.edges[i].a.x;
            if (a > x && a < end) end = (int)floor(a);
        }
        Box span = {x, row, end, row + 1};
        if (end > x && contains(job->clip, span) && !boundary(&job->path, span)) {
            if (hit(&job->path, x + .5, row + .5)) sample_run(p->root, dst, row, x, end);
            x = end - 1;
            continue;
        }
        (void)pixel;
        (void)scale;
        Texel sum = {0};
        int hits = 0;
        for (int sj = 0; sj < 16; ++sj) {
            double sy = row + (sj + 0.5) * (1.0 / 16.0);
            if (sy < job->clip.y0 || sy >= job->clip.y1) continue;
            for (int si = 0; si < 16; ++si) {
                double sx = x + (si + 0.5) * (1.0 / 16.0);
                if (sx < job->clip.x0 || sx >= job->clip.x1 || !hit(&job->path, sx, sy)) continue;
                Point pt = map(m, sx, sy);
                sum += point_plane(p->root->plane, pt.x, pt.y, 0);
                ++hits;
            }
        }
        if (hits > 0) {
            Byte *d = dst + 3 * x;
            double inv = 1.0 / 256.0;
            double alpha = p->root->plane->alpha ? sum[3] * inv : hits * inv;
            for (int i = 0; i < 3; ++i) d[i] = channel(sum[i] * inv + (1.0 - alpha) * d[i] / 255.);
        }
    }
    return true;
}

// Fold a known uniform backdrop into the remaining root, including
// transparent gaps. No pixels are modified if preparation later fails.
static bool underpaint(Pyramid *p, Plane *q, Color ink)
{
    Texel back = colour(ink);
    for (int i = 0; i < q->paints; ++i) {
        Material *l = q->layers + i;
        if (!l->child) l->ink += (1 - l->ink[3]) * back;
        else {
            if (!l->stack) {
                l->stack = take(&p->arena, 1, sizeof *l->stack);
                if (!l->stack) return false;
                *l->stack = (Composite){.opacity = 1};
            }
            l->stack->back += (1 - l->stack->back[3]) * back;
        }
    }
    return true;
}

static bool build_pyramid(Pyramid *p, const Library *lib)
{
    JobData view = *p->job;
    const Paint *backdrop = NULL;
    if (!view.tile->solid) narrow(&view, &backdrop);
    Tile *t = view.tile;
    Matrix m = concat(to_unit(t), view.transform);
    double size = 1 / sqrt(fabs(determinant(m)));
    if (!(size >= 3 && size < 1e6 && norm(m) * size < 2 && fabs(m.e) < 1e7 && fabs(m.f) < 1e7)) return false;
    p->planes = take(&p->arena, (size_t)lib->n, sizeof *p->planes);
    if (!p->planes) return false;
    memset(p->planes, 0, (size_t)lib->n * sizeof *p->planes);
    p->planes[t->index].side = size;
    p->planes[t->index].major = norm(m) * size * size;
    p->planes[t->index].device = m;
    for (int i = t->index; i >= 0; --i) {
        Plane *q = p->planes + i;
        if (!q->side) continue;
        if (!layout_plane(p, q, lib->tiles[i], lib)) return false;
        if (i == t->index && backdrop && q->alpha && !underpaint(p, q, backdrop->ink)) return false;
        // Colours can change at every level while aperture geometry stays
        // the same. Intern only identical labelled partitions.
        for (int j = i + 1; j < lib->n && j <= i + 16; ++j) {
            if (same_layout(q, p->planes + j)) {
                q->pieces = p->planes[j].pieces;
                break;
            }
        }
    }
    if (!prepare_transfers(p, lib->n)) return false;
    for (int i = 0; i < lib->n; ++i) {
        if (!p->planes[i].side) continue;
        if (!prepare_plane(p, p->planes + i)) return false;
    }
    // Resampling ends here. A display node needs its own prefix, but
    // prepare_node rejects display grids smaller than three pixels.
    reset(&p->transient);
    return prepare_node(p, p->planes + t->index, m, &p->root, 0) && parallel(p->pool, p->count, finish_node, p);
}

// The last phase table owns all full-pixel lookups. For clipped
// fragments halve the number of row intervals in the line integral.
// The extra pair of box averages contributes h^2/4 times the second
// derivative. Subtract a centered difference over the two neighbours
// to restore this term while conserving the periodic integral.
static void pair_bands(Plane *q)
{
    int n = q->n, stride = q->stride;
    Texel *v = q->prefix;
    Texel first[512 + 1 + 2 * 40];
    memcpy(first, v, (size_t)stride * sizeof *v);
    for (int j = 0; j < n; j += 2) {
        Texel *r = v + j * stride, *dst = v + j / 2 * stride;
        const Texel *prev = j ? r - stride : v + (n - 1) * stride;
        const Texel *next = j + 2 < n ? r + 2 * stride : first;
        for (int i = 0; i < stride; ++i) dst[i] = .625f * (r[i] + r[stride + i]) - .125f * (prev[i] + next[i]);
    }
    q->height = n / 2;
}

static bool repeats_under(const Frame *im, int nx, int ny)
{
    size_t stride = 3 * (size_t)im->w;
    for (int j = 0; j < ny; ++j) {
        const Byte *row = im->data + j * stride;
        if (memcmp(row, row + 3 * nx, stride - 3 * nx)) return false;
    }
    return !memcmp(im->data, im->data + ny * stride, (im->h - ny) * stride);
}

// Filtering an associated colour over a uniform paper commutes with
// interpolation. Composite the root's display knots once. The area grid
// stays unmodified for the pixels cut by a path or a fractional clip.
static void finish_paper(Pyramid *p)
{
    Node *root = p->root;
    Frame *im = p->job->im;
    int w = root->image.n + 2;
    if (!root->image.v || !root->plane->alpha || p->job->stamp || p->pixels < (size_t)w * w * 3 ||
        4 * p->pixels < (size_t)im->w * im->h || !repeats_under(im, 1, 1))
        return;
    Byte *q = im->data;
    Texel paper = {q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1};
    Texel *v = root->image.v - texture_pad(root->image.n, root->plane->line);
    int size = texture_count(root->image.n, root->plane->line);
    for (int i = 0; i < size; ++i) v[i] += (1 - v[i][3]) * paper;
    root->on_paper = true;
}

static bool clipped_row(void *ctx, int row, int slot)
{
    (void)slot;
    const Pyramid *p = ctx;
    const JobData *job = p->job;
    const Frame *im = job->im;
    row += (int)floor(job->clip.y0);
    edge_visits = 0;
    uint64_t limit = (UINT64_C(1) << 35) / (unsigned)im->h;
#ifdef EMIPDF_NO_TILE_INDEX
    limit *= GRID;
#endif
    Byte *dst = im->data + (size_t)row * 3 * im->w;
    const Byte *stamp_row = job->stamp ? job->stamp + 3 * (size_t)(row % job->ny) * job->nx : NULL;
    Matrix m = p->root->m;
    int col_start = (int)floor(job->clip.x0);
    int col_end = (int)ceil(job->clip.x1);
    enum { RUN = 32 };
    int col = col_start;
    while (col < col_end) {
        if (edge_visits > limit) return false;
        Box b = {col, row, col + 1, row + 1};
        if (!nonempty(intersect(b, job->clip)) || !nonempty(intersect(b, job->path.box))) {
            ++col;
            continue;
        }
        bool out_clip = false;
        for (int i = 0; i < job->nclips; ++i)
            if (!nonempty(intersect(b, job->clips[i].box))) {
                out_clip = true;
                break;
            }
        if (out_clip) {
            ++col;
            continue;
        }
        int run_len = col_end - col;
        if (run_len > RUN) run_len = RUN;
        if (run_len >= 4 && !outer_boundary(job, (Box){col, row, col + run_len, row + 1})) {
            if (!outer_hit(job, col + 0.5, row + 0.5)) {
                col += run_len;
                continue;
            }
            int end = col + run_len;
            while (end < col_end && edge_visits <= limit) {
                int step = col_end - end;
                if (step > RUN) step = RUN;
                if (step < 4 || outer_boundary(job, (Box){end, row, end + step, row + 1})) break;
                if (!outer_hit(job, end + 0.5, row + 0.5)) break;
                end += step;
            }
            if (stamp_row) {
                int x = col;
                while (x < end) {
                    int phase = x % job->nx, len = job->nx - phase;
                    if (len > end - x) len = end - x;
                    memcpy(dst + 3 * x, stamp_row + 3 * phase, (size_t)len * 3);
                    x += len;
                }
            } else {
                sample_run(p->root, dst, row, col, end);
            }
            col = end;
            continue;
        }
        if (!outer_boundary(job, b)) {
            if (outer_hit(job, col + 0.5, row + 0.5)) {
                if (stamp_row) {
                    int phase = col % job->nx;
                    memcpy(dst + 3 * col, stamp_row + 3 * phase, 3);
                } else {
                    sample_run(p->root, dst, row, col, col + 1);
                }
            }
            ++col;
            continue;
        }
        Texel sum = {0};
        int hits = 0;
        for (int sj = 0; sj < 16; ++sj) {
            double sy = row + (sj + 0.5) * (1.0 / 16.0);
            if (sy < job->clip.y0 || sy >= job->clip.y1) continue;
            for (int si = 0; si < 16; ++si) {
                double sx = col + (si + 0.5) * (1.0 / 16.0);
                if (!outer_hit(job, sx, sy)) continue;
                Point pt = map(m, sx, sy);
                sum += point_plane(p->root->plane, pt.x, pt.y, 0);
                ++hits;
            }
        }
        if (hits > 0) {
            Byte *d = dst + 3 * col;
            double inv = 1.0 / 256.0;
            double alpha = p->root->plane->alpha ? sum[3] * inv : hits * inv;
            for (int i = 0; i < 3; ++i) d[i] = channel(sum[i] * inv + (1.0 - alpha) * d[i] / 255.);
        }
        ++col;
    }
    return true;
}

static int pyramid_fill(Pool *pool, JobData *job, Library *lib)
{
    if (!job->tile->has_child || job->outer_alpha != 1)
        return 0;
    bool aligned = rectilinear_mask(job, true);
    bool rect_frac = !aligned && rectilinear_mask(job, false);
    Pyramid p = {.job = job, .pool = pool, .space = GRID_LIMIT};
    Matrix w;
    int rows = aligned ? (int)round(job->clip.y1) - (int)round(job->clip.y0)
                       : (int)ceil(job->clip.y1) - (int)floor(job->clip.y0);
    p.pixels = (size_t)rows * (int)ceil(job->clip.x1 - job->clip.x0);
    if (job->tile->solid && axial(job->transform) && invert(job->transform, &w)) {
        const Tile *t = job->tile;
        int nx = repeat_length(fabs(w.a) * t->dx + fabs(w.c) * t->dy, job->im->w);
        int ny = repeat_length(fabs(w.b) * t->dx + fabs(w.d) * t->dy, job->im->h);
        size_t cells = (size_t)nx * ny;
        if (cells && cells <= (1 << 20) && 2 * cells < p.pixels && t->source->box.x1 - t->source->box.x0 == t->dx &&
            t->source->box.y1 - t->source->box.y0 == t->dy) {
            job->stamp = take(&p.arena, cells, 3);
            if (job->stamp) p.pixels = cells;
            job->nx = nx;
            job->ny = ny;
        }
    }
    int result = 0;
    if (build_pyramid(&p, lib)) {
        finish_paper(&p);
        for (int i = 0; i < p.count; ++i) {
            Plane *q = p.nodes[i].plane;
            if (p.nodes[i].image.v && q->height == q->n) pair_bands(q);
        }
        bool ok;
        if (job->stamp) {
            ok = parallel(pool, job->ny, sample_row, &p) &&
                 (aligned ? parallel(pool, rows, copy_period, job) : parallel(pool, rows, clipped_row, &p));
        } else {
            ok = parallel(pool, rows, aligned ? sample_row : (rect_frac ? fractional_row : clipped_row), &p);
        }
        result = ok ? 1 : -1;
    }
    job->stamp = NULL;
    reset(&p.transient);
    if (p.planes)
        for (int i = 0; i < lib->n; ++i) reset(&p.planes[i].indices);
    reset(&p.arena);
    return result;
}

static void drop_whole(JobData *job)
{
    for (int i = 0; i < 2; ++i) mem_free(job->whole[i].data);
    job->whole[0].data = job->whole[1].data = NULL;
}

// The quick painter of cells in cells knows upright edges and no opacity. Under any other outline it paints
// the window that this lies in, so that only pixels at the edges are left to be integrated.
static void paint_whole(Pool *pool, JobData *job, Library *lib)
{
    enum { MANY = 2048 };  // pixels
    const int w = job->im->w, h = job->im->h;
    const Box b = {floor(job->clip.x0), floor(job->clip.y0), ceil(job->clip.x1), ceil(job->clip.y1)};
    if (!job->tile->has_child || (b.x1 - b.x0) * (b.y1 - b.y0) < MANY) return;
    for (int i = 0; i < (job->tile->solid ? 1 : 2); ++i) {
        Frame *paper = job->whole + i;
        *paper = (Frame){.w = w, .h = h, .data = mem_new((size_t)w * h, 3)};
        JobData all = *job;
        all.im = paper;
        all.layer = NULL;
        all.path = (Region){.rect = true, .box = b};
        all.clip = b;
        all.nclips = 0;
        all.outer_alpha = 1;
        if (paper->data)
            memset(paper->data + (size_t)b.y0 * w * 3, i ? 0 : 255, (size_t)(b.y1 - b.y0) * w * 3);
        if (!paper->data || pyramid_fill(pool, &all, lib) <= 0) {
            drop_whole(job);
            return;
        }
    }
}

static inline RGBA whole_pixel(const JobData *job, size_t at)
{
    const Byte *w = job->whole[0].data + 3 * at, *k = job->whole[1].data;
    if (!k) return (RGBA){w[0] / 255., w[1] / 255., w[2] / 255., 1};
    k += 3 * at;
    return (RGBA){k[0] / 255., k[1] / 255., k[2] / 255.,
                  fmax(0, 1 - (w[0] - k[0] + w[1] - k[1] + w[2] - k[2]) / 765.)};
}

#endif

static bool scan(void *ctx, int row, int slot)
{
    (void)slot;
    JobData *job = ctx;
    Frame *im = job->im;
    row += (int)floor(job->clip.y0);
    edge_visits = 0;
    uint64_t limit = (UINT64_C(1) << 35) / (unsigned)im->h;
#ifdef EMIPDF_NO_TILE_INDEX
    limit *= GRID;
#endif
    double oa = job->outer_alpha;
    enum { RUN = 32 };
    int inner = 0, next = 0;  // where pixels known to be uncut end, and where to look for more of them
    for (int col = (int)floor(job->clip.x0); col < job->clip.x1; ++col) {
        if (edge_visits > limit) return false;
        Box b = {col, row, col + 1, row + 1};
        if (!nonempty(intersect(b, job->clip)) || !nonempty(intersect(b, job->path.box))) continue;
        bool out_clip = false;
        for (int i = 0; i < job->nclips; ++i)
            if (!nonempty(intersect(b, job->clips[i].box))) {
                out_clip = true;
                break;
            }
        if (out_clip) continue;
        bool partial;
        if (job->stencil) {
            int kind = periodic_coverage(job->stencil, b);
            if (!kind) continue;
            partial = kind < 0;
        } else if (col < inner) {
            partial = false;
        } else {
            const bool run = col >= next && !outer_boundary(job, (Box){col, row, col + RUN, row + 1});
            if (!run && col >= next) next = col + RUN / 4;
            partial = !run && outer_boundary(job, b);
            if (!partial && !outer_hit(job, col + 0.5, row + 0.5)) {
                if (run) col += RUN - 1;
                continue;
            }
            if (run) inner = col + RUN;
        }
        double tr, tg, tb, ta;
#ifndef EMIPDF_NO_TILE_CACHE
        if ((job->phases || job->whole[0].data) && !partial) {
            RGBA c = job->phases ? lookup_phase(job, map(job->transform, col + .5, row + .5))
                                 : whole_pixel(job, (size_t)row * im->w + col);
            tr = c.r;
            tg = c.g;
            tb = c.b;
            ta = c.a;
        } else
#endif
            if (job->period && !partial) {
            const Filtered *p = job->period + (size_t)(row % job->ny) * job->nx + col % job->nx;
            tr = p->ink.r;
            tg = p->ink.g;
            tb = p->ink.b;
            ta = 1.0 - p->clear;
        } else {
            int budget = 1 << 18;
            RGBA total = {0};
            if (!integrate(job, col + .5, row + .5, .5, MAX_SUBDIV, partial, &total, &budget)) return false;
            tr = total.r;
            tg = total.g;
            tb = total.b;
            ta = total.a;
        }
        if (job->layer) {
            job->layer[(size_t)row * im->w + col] = (BlendPixel){tr, tg, tb, ta};
            continue;
        }
        Byte *dst = im->data + ((size_t)row * im->w + col) * 3;
        double br = dst[0] / 255., bg = dst[1] / 255., bb = dst[2] / 255.;
        double rem = 1.0 - oa * ta;
        dst[0] = channel(oa * tr + rem * br);
        dst[1] = channel(oa * tg + rem * bg);
        dst[2] = channel(oa * tb + rem * bb);
    }
    return true;
}

static int footprint(const void *ctx, Box q, bool leaf)
{
    const JobData *job = ctx;
    if (!leaf) {
        if (boundary(&job->path, q)) return -1;
        for (int i = 0; i < job->nclips; ++i)
            if (boundary(&job->clips[i], q)) return -1;
    }
    double mx = 0.5 * (q.x0 + q.x1), my = 0.5 * (q.y0 + q.y1);
    if (!hit(&job->path, mx, my)) return 0;
    for (int i = 0; i < job->nclips; ++i)
        if (!hit(&job->clips[i], mx, my)) return 0;
    return 1;
}

#ifndef EMIPDF_NO_TILE_CACHE
// A placement changes the aperture and the phase, not the cell. Keep a
// compact copy of the visible trapezoids, without the sweep workspace.
// Only the pool owner can access the bank. repeat_forget drops every
// pointer into the display list before the scene is released.
enum { CELL_SLOTS = 32, CELL_BYTES = 16 << 20 };
typedef struct {
    Texture image;
    double width;
    size_t pixels;
} Side;
typedef struct {
    const Program *source;
    Matrix local;
    Box box;
    PeriodicCell *cell;
    Texture image;
    float *coverage;
    Texel *prefix;
    bool alpha;
    int work, line;
    Side sides[4];
    size_t pixels;
    size_t bytes;
    unsigned stamp;
} Prepared;

typedef struct {
    Prepared entries[CELL_SLOTS];
    unsigned clock;
    size_t bytes;
} CellBank;

static void discard_cell(Prepared *q)
{
    for (int i = 0; i < 4; ++i) {
        Texture t = q->sides[i].image;
        if (t.v) mem_free(t.v - texture_pad(t.n, q->line));
    }
    mem_free(q->cell);
    mem_free(q->coverage);
    if (q->image.v) mem_free(q->image.v - texture_pad(q->image.n, q->line));
    *q = (Prepared){0};
}

static void drop_bank(void *data)
{
    CellBank *bank = data;
    for (int i = 0; i < CELL_SLOTS; ++i) discard_cell(bank->entries + i);
    mem_free(bank);
}

static CellBank *cell_bank(Pool *pool)
{
    Keepsake *k = pool_keepsake(pool, KEEP_CELL);
    if (!k) return NULL;
    if (!k->data) {
        CellBank *bank = mem_zero(1, sizeof *bank);
        if (!bank) return NULL;
        *k = (Keepsake){bank, drop_bank};
    }
    return k->data;
}

static Prepared *reserve_cell(CellBank *bank, size_t bytes)
{
    if (bytes > CELL_BYTES) return NULL;
    Prepared *available = NULL;
    do {
        Prepared *old = NULL;
        for (int i = 0; i < CELL_SLOTS; ++i) {
            Prepared *q = bank->entries + i;
            if (!q->source) available = q;
            else if (!old || q->stamp < old->stamp) old = q;
        }
        if (available && bank->bytes + bytes <= CELL_BYTES) break;
        if (!old) return NULL;
        bank->bytes -= old->bytes;
        discard_cell(old);
        available = old;
    } while (bank->bytes + bytes > CELL_BYTES);
    bank->bytes += bytes;
    available->stamp = ++bank->clock;
    available->bytes = bytes;
    return available;
}

static bool same_basis(Matrix x, Matrix y) { return x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d; }

// The one-texel periodic border is part of the interpolant. Keep the
// associated colours, before finishing on the current paper.
static void keep_texture(CellBank *bank, const Program *source, Matrix m, Texture t, const Plane *q)
{
    if (!bank) return;
    size_t prefix = q->prefix ? (size_t)q->stride * q->height : 0;
    size_t display = texture_count(t.n, q->line);
    int pad = texture_pad(t.n, q->line);
    size_t bytes = (display + prefix) * sizeof *t.v;
    if (bytes > CELL_BYTES) return;
    Texel *v = mem_new(1, bytes);
    if (!v) return;
    Prepared *item = reserve_cell(bank, bytes);
    if (!item) {
        mem_free(v);
        return;
    }
    memcpy(v, t.v - pad, display * sizeof *t.v);
    if (prefix) {
        item->prefix = v + display;
        memcpy(item->prefix, q->prefix, prefix * sizeof *t.v);
    }
    item->source = source;
    item->local = m;
    item->image = (Texture){v + pad, t.n};
    item->alpha = q->alpha;
    item->line = q->line;
}

// PaintType 2 can give us a new display list for every colour. Verify
// the actual operations, including stroke and winding, rather than the
// PDF resource name. For normal layers in one ink even translucent
// overlaps have premultiplied colour equal to that ink times coverage.
static bool same_stencil(const Program *a, const Program *b)
{
    if (!a->first || !b->first || !b->complete || !b->pattern || b->rich || a->dx != b->dx || a->dy != b->dy ||
        memcmp(&a->box, &b->box, sizeof a->box))
        return false;
    const Draw *x = a->first, *y = b->first;
    int vertices = 8192;
    for (; x && y; x = x->next, y = y->next) {
        if ((x->kind != FILL && x->kind != STROKE) || x->kind != y->kind || x->even != y->even || x->ink.pattern ||
            y->ink.pattern || x->ink.mask || y->ink.mask || x->ink.mode != NORMAL || y->ink.mode != NORMAL ||
            x->ink.alpha != y->ink.alpha || x->clip != y->clip || memcmp(&x->ctm, &y->ctm, sizeof x->ctm) ||
            memcmp(&x->ink.color, &a->first->ink.color, sizeof(Color)) ||
            memcmp(&y->ink.color, &b->first->ink.color, sizeof(Color)) || x->path.n != y->path.n ||
            (vertices -= 1 + x->path.n) < 0)
            return false;
        if (x->kind == STROKE &&
            (x->pen.width != y->pen.width || x->pen.cap != y->pen.cap || x->pen.join != y->pen.join ||
             x->pen.miter != y->pen.miter || x->pen.dash != y->pen.dash))
            return false;
        for (int j = 0; j < x->path.n; ++j) {
            const Vertex *p = x->path.v + j, *q = y->path.v + j;
            if (p->verb != q->verb || p->p.x != q->p.x || p->p.y != q->p.y) return false;
        }
    }
    return !x && !y;
}

static Prepared *prepared_cell(CellBank *bank, const Program *source, Matrix m)
{
    if (!bank) return NULL;
    for (int i = 0; i < CELL_SLOTS; ++i) {
        Prepared *q = bank->entries + i;
        if (!q->cell || !same_basis(q->local, m) || (source != q->source && !same_stencil(q->source, source))) continue;
        q->stamp = ++bank->clock;
        return q;
    }
    return NULL;
}
#endif

static int flat_tile(Pool *pool, JobData *job, Arena *arena, CellMask mask)
{
    const Region *rgn = &job->path;
    bool need_mask = (!rgn->rect || rgn->ring || job->nclips > 0);
    if (need_mask) {
        double w = job->clip.x1 - job->clip.x0, h = job->clip.y1 - job->clip.y0;
        double est = rgn->ring ? 4 * (w + h) + 8 : 0;
        const CellEdge *medges = (!rgn->rect || rgn->ring) ? rgn->edges : NULL;
        int mcount = (!rgn->rect || rgn->ring) ? rgn->count : 0;
        bool meven = rgn->even;
        if (rgn->ring) {
            bool hole = nonempty(rgn->hole);
            CellEdge *be = take(arena, hole ? 8 : 4, sizeof *be);
            if (!be) return 0;
            box_edges(be, rgn->box);
            if (hole) box_edges(be + 4, rgn->hole);
            medges = be;
            mcount = hole ? 8 : 4;
            meven = true;
        }
        for (int i = 0; i < mcount; ++i) {
            Segment e = medges[i];
            est += 2 + fmin(w, fabs(e.b.x - e.a.x)) + fmin(h, fabs(e.b.y - e.a.y));
        }
        CellClip *oclips = NULL;
        if (job->nclips > 0) {
            oclips = take(arena, (size_t)job->nclips, sizeof *oclips);
            if (!oclips) return 0;
            for (int c = 0; c < job->nclips; ++c) {
                const Region *cr = &job->clips[c];
                oclips[c] = (CellClip){cr->even, cr->edges, cr->count};
                for (int i = 0; i < cr->count; ++i) {
                    Segment e = cr->edges[i];
                    est += 2 + fmin(w, fabs(e.b.x - e.a.x)) + fmin(h, fabs(e.b.y - e.a.y));
                }
            }
        }
        mask.test = footprint;
        mask.context = job;
        mask.depth = MAX_SUBDIV + 1;
        mask.outline = est;
        mask.edges = medges;
        mask.count = mcount;
        mask.even = meven;
        mask.clips = oclips;
        mask.nclips = job->nclips;
    }
    const Tile *t = job->tile;
    if (t->has_child) return 0;
    mask.layer = job->layer;
    CellPaint *layers = NULL;
    CellClip *clips = NULL;
    int *clip_ids = NULL;
    int nclips = 0;
    if (!mask.ready && !build_cell_layers(arena, t, FLAT_ONLY, &layers, &clips, &nclips, &clip_ids)) return 0;
#ifndef EMIPDF_NO_TILE_CACHE
    CellBank *bank = mask.ready ? NULL : cell_bank(pool);
    StoredCell saved = {0};
    if (bank) mask.save = &saved;
#endif
    int done = periodic_fill(pool, job->im, job->clip, job->transform, t->box, t->dx, t->dy, layers, t->n, clips,
                             nclips, clip_ids, job->outer_alpha, mask);
#ifndef EMIPDF_NO_TILE_CACHE
    if (saved.cell) {
        Prepared *q = reserve_cell(bank, saved.bytes);
        if (q) {
            q->cell = saved.cell;
            q->local = job->transform;
            q->box = t->box;
            q->source = t->source;
            q->work = saved.work;
            q->pixels = (size_t)(job->clip.x1 - job->clip.x0) * (size_t)(job->clip.y1 - job->clip.y0);
        } else mem_free(saved.cell);
    }
#endif
    return done;
}

// Each use has its own winding rule and clips. Count the paths that
// cover this pixel. At a boundary the winding sweep resolves the count
// separately on each side before antialiasing the overlapping marks.
static int union_hit(const void *ctx, Box b, bool leaf)
{
    const Tile *paths = ctx;
    double x = .5 * (b.x0 + b.x1), y = .5 * (b.y0 + b.y1);
    int status = 0;
    for (int i = 0; i < paths->n; ++i) {
        const Paint *a = paths->paint + i;
        if (!leaf && paint_boundary(a, b)) return -1;
        if (paint_hit(a, x, y)) ++status;
    }
    return status;
}

static double edge_length(const Region *r)
{
    if (r->rect) return 4 * (r->box.x1 - r->box.x0 + r->box.y1 - r->box.y0) + 8;
    double length = 0;
    for (int i = 0; i < r->count; ++i) {
        Segment e = r->edges[i];
        length += 2 + fabs(e.b.x - e.a.x) + fabs(e.b.y - e.a.y);
    }
    return length;
}

static int paint_union(Library *lib, Pool *pool, Frame *im, const Placed *v, int n)
{
    const Program *source = v->draw->ink.pattern;
    Obj type = field(source->object, "PaintType");
    if (type.kind != NUMBER || type.num != 1 || source->shading.kind) return 0;
    // A speculative batch must not build the descendants of a nested
    // pattern or flatten a form whose blending depends on the backdrop.
    for (const Draw *d = source->first; d; d = d->next)
        if (d->ink.pattern || d->ink.mode != NORMAL || d->ink.mask ||
            (d->kind == FORM && (!d->child || !paired_path(d->child))))
            return 0;
    Matrix world = concat(v->base, source->matrix), local;
    if (!invert(world, &local)) return 0;
    int budget = 16384;
    measure_tile_scale(lib, source, norm(world), &budget);
    Tile *t = build(lib, source);
    if (!t || lib->n != 1 || t->has_child) return 0;
    Arena *arena = &lib->arena;
    Paint *shapes = take(arena, (size_t)n, sizeof *shapes);
    if (!shapes) return 0;
    Tile paths = {.paint = shapes, .n = n};
    CellMask mask = {.test = union_hit, .context = &paths, .uses = n};
    Box bounds = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    int edges = 0;
    double area = 0;
    for (int i = 0; i < n; ++i) {
        const Draw *d = v[i].draw;
        Paint *a = shapes + i;
        *a = (Paint){.ink = {1, 1, 1}, .alpha = 1};
        bool empty = false;
        if (!outline(arena, &a->region, d, v[i].ctm, .01, 1, MAX_CONTOUR, &empty) || empty) return 0;
        index_region(arena, &a->region);
        edges += a->region.count;
        mask.outline += edge_length(&a->region);
        Box b = a->region.box;
        for (const Clip *c = d->clip; c; c = c->parent) {
            if (a->nclips == MAX_CLIPS) return 0;
            if (!a->clips) a->clips = take(arena, MAX_CLIPS, sizeof(Region));
            if (!a->clips) return 0;
            Region *r = a->clips + a->nclips++;
            Matrix m = concat(v[i].base, c->ctm);
            if (!matrix_ok(m) || !outline_path(arena, r, c->path, m, c->even, .015, MAX_CONTOUR, &empty) || empty)
                return 0;
            edges += r->count;
            mask.outline += edge_length(r);
            b = intersect(b, r->box);
        }
        if (edges > 4096 || !nonempty(b)) return 0;
        area += (b.x1 - b.x0) * (b.y1 - b.y0);
        bounds.x0 = fmin(bounds.x0, b.x0);
        bounds.x1 = fmax(bounds.x1, b.x1);
        bounds.y0 = fmin(bounds.y0, b.y0);
        bounds.y1 = fmax(bounds.y1, b.y1);
    }
    // Avoid walking the empty space between distant marks.
    if ((bounds.x1 - bounds.x0) * (bounds.y1 - bounds.y0) > 2 * area) return 0;
    bounds = intersect(bounds, v->bounds);
    CellPaint *layers, *masks;
    CellClip *clips, *path_clips;
    int nclips, *clip_ids, *mask_ids;
    if (!build_cell_layers(arena, &paths, FLAT_ONLY, &masks, &path_clips, &mask.nclips, &mask_ids) ||
        !build_cell_layers(arena, t, FLAT_ONLY, &layers, &clips, &nclips, &clip_ids))
        return 0;
    mask.paths = masks;
    mask.clips = path_clips;
    mask.clip_ids = mask_ids;
    int ok =
        periodic_fill(pool, im, bounds, local, t->box, t->dx, t->dy, layers, t->n, clips, nclips, clip_ids, 1, mask);
    return ok > 0 ? n : ok;
}

// A form without a transparency group paints directly on the current
// backdrop. For an oblique form the device bounding rectangle alone
// cannot represent its clip. Retain the actual box as a local contour,
// keeping the same default space for the pattern and all child clips.
static int tiled_form(Pool *pool, Frame *im, const Placed *op)
{
    const Draw *call = op->draw;
    const Program *p = call->child;
    Box bounds;
    if (!p || !p->complete || !p->first || p->group || p->knockout || p->isolated || !plain(call->ink) ||
        call->stroke_alpha != 1 || !rectangular_clip(op, &bounds))
        return 0;
    Matrix base = concat(op->ctm, p->matrix);
    if (axial(base) || !matrix_ok(base)) return 0;
    // Each tile_fill rebuilds the cell and its clipped outline. Keep
    // this route for short forms so a long list cannot multiply the
    // setup cost of a complex pattern by its number of uses.
    int count = 0;
    for (const Draw *d = p->first; d; d = d->next)
        if (++count > 16 || (d->kind != FILL && d->kind != STROKE) || !d->ink.pattern || d->ink.pattern->shading.kind ||
            d->ink.mask || d->ink.mode != NORMAL || (d->kind == STROKE && d->pen.width <= 0) ||
            !matrix_ok(concat(base, d->ctm)))
            return 0;
    Box b = p->box;
    bounds = intersect(bounds, mapped_box(base, b));
    if (!nonempty(bounds)) return 1;
    Vertex box[] = {
        {{b.x0, b.y0}, MOVE}, {{b.x1, b.y0}, LINE}, {{b.x1, b.y1}, LINE}, {{b.x0, b.y1}, LINE}, {{b.x0, b.y0}, CLOSE}};
    for (const Draw *d = p->first; d; d = d->next) {
        Clip clip = {.parent = d->clip, .path = {box, 5}, .ctm = IDENTITY};
        Draw local = *d;
        local.clip = &clip;
        Placed v = {&local, concat(base, d->ctm), base, bounds};
        if (!tile_fill(pool, im, &v)) return -1;
    }
    return 1;
}

#ifndef EMIPDF_NO_TILE_CACHE
// Distinct pixel projections are independent even with nonzero winding.
// Cache their masks, then integrate the pattern over the visible spans.
// The x resolution is the width of one mask word.
enum { SUBX = 32, SUBY = 16, DENSE_LIMIT = 128, HASH_BITS = 12, SLOTS = 1 << HASH_BITS };
typedef struct {
    double x, step;
    int end, next, sign;
} RowCut;
typedef struct {
    Path path;
    Matrix m;
    Pen pen;
    bool stroke, even;
    Box box;
} Outline;
typedef struct {
    int nx, ny;
    Frame *im;
    Texel *prefix;
    Matrix unit;
    Texture phases[SUBX + 1];
    Outline shapes[DENSE_LIMIT];
} Stamps;

static bool dense_path(Path p)
{
    if (p.n < 384) return false;
    int n = 0;
    for (int i = 0; i < p.n; ++i)
        if (p.v[i].verb == MOVE && ++n >= 64) return true;
    return false;
}

static bool stamp_outline(Placed op, Outline *s)
{
    const Draw *d = op.draw;
    if ((d->kind != FILL && d->kind != STROKE) || d->ink.alpha != 1 || d->ink.mode != NORMAL || d->ink.mask ||
        !matrix_ok(op.ctm) || (d->kind == STROKE && !(d->pen.width > 0)))
        return false;
    *s = (Outline){d->path, op.ctm, d->pen, d->kind == STROKE, d->kind == FILL && d->even, op.bounds};
    int left = 128;
    bool clipped = false;
    for (const Clip *c = d->clip; c; c = c->parent) {
        Matrix m = concat(op.base, c->ctm);
        Box b;
        if (--left < 0 || !matrix_ok(m)) return false;
        if (axial(m) && path_box(c->path, &b)) s->box = intersect(s->box, clip_area(m, b));
        else {
            if (clipped || s->stroke || !axial(op.ctm) || !path_box(d->path, &b)) return false;
            s->box = intersect(s->box, mapped_box(op.ctm, b));
            s->path = c->path;
            s->m = m;
            s->even = c->even;
            clipped = true;
        }
    }
    return dense_path(s->path);
}

// Walk a bitset of occupied abscissas in increasing order. Accumulating
// signed changes at the same coordinate handles holes and coincidences.
static inline void deposit(uint32_t *row, int a, int b)
{
    int x = a / SUBX, y = (b - 1) / SUBX;
    uint32_t first = ~0u << (a & 31), last = ~0u >> (31 - ((b - 1) & 31));
    if (x == y) row[x] |= first & last;
    else {
        row[x] |= first;
        for (int i = x + 1; i < y; ++i) row[i] = ~0u;
        row[y] |= last;
    }
}

static bool raster_stamp(const Outline *s, uint32_t *mask_bits)
{
    Box b = s->box;
    int y0 = (int)floor(b.y0), y1 = (int)ceil(b.y1);
    int x0 = (int)floor(b.x0), x1 = (int)ceil(b.x1);
    int first = (int)ceil(b.y0 * SUBY - .5), last = (int)ceil(b.y1 * SUBY - .5);
    int l = (int)(b.x0 * SUBX + .5), h = (int)(b.x1 * SUBX + .5);
    int origin = x0 * SUBX;
    l -= origin;
    h -= origin;
    int words = h / 64 + 1;
    Builder path = {0};
    Arena arena = {0};
    bool ok = false;
    if (s->stroke ? !stroke_outline(&path, s->path, s->m, s->pen, .01) : !flatten_fill(&path, s->path, s->m, .015))
        goto done;
    if (!path.n || first == last || l == h) {
        ok = true;
        goto done;
    }
    if (path.n > (1 << 21)) goto done;
    RowCut *cuts = take(&arena, (size_t)path.n, sizeof *cuts);
    int *start = take(&arena, (size_t)(y1 - y0) * SUBY, sizeof *start);
    int *delta = take(&arena, (size_t)h + 1, sizeof *delta);
    uint64_t *bits = take(&arena, (size_t)words, sizeof *bits);
    if (!cuts || !start || !delta || !bits) goto done;
    memset(bits, 0, (size_t)words * sizeof *bits);
    memset(delta, 0, ((size_t)h + 1) * sizeof *delta);
    memset(start, -1, (size_t)(y1 - y0) * SUBY * sizeof *start);
    int budget = 1 << 27;
    for (int i = 0, begin = 0; i < path.n; ++i) {
        if (path.v[i].verb == MOVE) begin = i;
        Point a = path.v[i].p, c = path.v[i + 1 < path.n && path.v[i + 1].verb != MOVE ? i + 1 : begin].p;
        if (a.y == c.y) continue;
        int sign = 1;
        if (a.y > c.y) {
            Point tmp = a;
            a = c;
            c = tmp;
            sign = -1;
        }
        if (!(fabs(a.x) < 1e10 && fabs(c.x) < 1e10 && fabs(a.y) < 1e10 && fabs(c.y) < 1e10)) goto done;
        int from = (int)fmin(last, fmax(first, ceil(a.y * SUBY - .5)));
        int to = (int)fmin(last, fmax(first, ceil(c.y * SUBY - .5)));
        if (from >= to) continue;
        if ((budget -= to - from) < 0) goto done;
        double step = (c.x - a.x) / (c.y - a.y) * (SUBX / (double)SUBY);
        if (!isfinite(step)) goto done;
        int *head = start + (from - y0 * SUBY);
        cuts[i] = (RowCut){(a.x - x0) * SUBX + .5 + (from + .5 - a.y * SUBY) * step, step, to, *head, sign};
        *head = i;
    }
    int head = -1;
    for (int y = y0; y < y1; ++y) {
        for (int sub = y * SUBY; sub < (y + 1) * SUBY; ++sub) {
            for (int j = start[sub - y0 * SUBY]; j >= 0;) {
                int next = cuts[j].next;
                cuts[j].next = head;
                head = j;
                j = next;
            }
            if (head < 0) continue;
            for (int *p = &head; *p >= 0;) {
                RowCut *c = cuts + *p;
                int x = c->x > l ? (c->x < h ? (int)c->x : h) : l;
                bits[x / 64] |= UINT64_C(1) << (x & 63);
                delta[x] += c->sign;
                c->x += c->step;
                if (c->end == sub + 1) *p = c->next;
                else p = &c->next;
            }
            uint32_t *row = mask_bits + (size_t)(sub - y0 * SUBY) * (x1 - x0);
            int a = 0, winding = 0, mask = s->even ? 1 : -1;
            for (int k = l / 64; k < words; ++k) {
                uint64_t active = bits[k];
                if (!active) continue;
                bits[k] = 0;
                for (; active; active &= active - 1) {
                    int x = k * 64 + __builtin_ctzll(active);
                    int old = winding;
                    winding += delta[x];
                    delta[x] = 0;
                    if (!(old & mask)) a = x;
                    else if (!(winding & mask)) deposit(row, a, x);
                }
            }
        }
    }
    ok = true;
done:
    clear_path(&path);
    reset(&arena);
    return ok;
}

// Subpaths with disjoint pixel projections can be filtered independently.
// The stack coalesces overlapping projections, including out-of-order
// contours, until a gap separates the two groups. Never separate a hole
// from its outer path. Keep a horizontal split even for a vertical clip.
typedef struct {
    Box b;
    int start;
} Projection;

typedef struct Patch {
    Outline shape;
    Texel *pixels;
    int width, height, x, y;
    bool shared;
    uint32_t *bits;
    struct Patch *pieces;
    int count;
} Patch;

typedef struct {
    Stamps *r;
    Patch *items;
} StencilRun;

static bool same_patch(const Patch *a, const Patch *b)
{
    const Outline *s = &a->shape, *t = &b->shape;
    if (s->path.n != t->path.n || s->even != t->even || a->width != b->width || a->height != b->height ||
        s->stroke != t->stroke)
        return false;
    if (s->stroke &&
        (s->pen.dash != t->pen.dash || s->pen.width != t->pen.width || s->pen.cap != t->pen.cap ||
         s->pen.join != t->pen.join || s->pen.miter != t->pen.miter || memcmp(&s->m, &t->m, 4 * sizeof(double))))
        return false;
    int dx = a->x - b->x, dy = a->y - b->y;
    if (s->box.x0 != t->box.x0 + dx || s->box.x1 != t->box.x1 + dx || s->box.y0 != t->box.y0 + dy ||
        s->box.y1 != t->box.y1 + dy)
        return false;
    for (int i = 0; i < s->path.n; ++i) {
        const Vertex *p = s->path.v + i, *q = t->path.v + i;
        Point u = map(s->m, p->p.x, p->p.y), v = map(t->m, q->p.x, q->p.y);
        if (p->verb != q->verb || fabs(u.x - v.x - dx) > 1e-9 || fabs(u.y - v.y - dy) > 1e-9) return false;
    }
    return true;
}

static int split_projection(Projection *out, const Projection *in, int length, bool rows)
{
    int n = 0;
    bool reverse = rows ? in[0].b.y0 > in[length - 1].b.y0 : in[0].b.x0 > in[length - 1].b.x0;
    for (int i = 0; i < length; ++i) {
        Projection p = in[i];
        while (n) {
            Box a = out[n - 1].b;
            if (rows ? (reverse ? a.y0 >= p.b.y1 : a.y1 <= p.b.y0) : (reverse ? a.x0 >= p.b.x1 : a.x1 <= p.b.x0)) break;
            p.start = out[--n].start;
            if (a.x0 < p.b.x0) p.b.x0 = a.x0;
            if (a.x1 > p.b.x1) p.b.x1 = a.x1;
            if (a.y0 < p.b.y0) p.b.y0 = a.y0;
            if (a.y1 > p.b.y1) p.b.y1 = a.y1;
        }
        out[n++] = p;
    }
    return n;
}

static bool project_contour(const Outline *s, int first, double radius, int *next, Box *box)
{
    if (s->path.v[first].verb != MOVE) return false;
    int end = first;
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    do {
        Point a = s->path.v[end].p, p = map(s->m, a.x, a.y);
        if (!(fabs(p.x) < 1e8 && fabs(p.y) < 1e8)) return false;
        if (p.x < b.x0) b.x0 = p.x;
        if (p.x > b.x1) b.x1 = p.x;
        if (p.y < b.y0) b.y0 = p.y;
        if (p.y > b.y1) b.y1 = p.y;
    } while (++end < s->path.n && s->path.v[end].verb != MOVE);
    double extra = radius * (end - first <= 2 || s->pen.join ? 1.415 : fmax(1.415, s->pen.miter));
    *next = end;
    *box = (Box){floor(b.x0 - extra), floor(b.y0 - extra), ceil(b.x1 + extra), ceil(b.y1 + extra)};
    return true;
}

static int patch_index(const Patch *item, int nx, int ny)
{
    unsigned key = ((unsigned)item->shape.path.n * 24499u + 31u * (item->x % nx) + 41u * (item->y % ny));
    Point a = item->shape.path.v[0].p, p = map(item->shape.m, a.x, a.y);
    key += ((unsigned)(int)((p.x - floor(p.x)) * 1024 + .5) * 257u) ^ (unsigned)(int)((p.y - floor(p.y)) * 1024 + .5);
    return (int)((key * 2654435761u) >> (32 - HASH_BITS));
}

// The index is only a hint. Check the phase and every vertex before
// sharing. Bound the search even when many contours have the same start.
static int match_patch(int *slots, const Patch *items, int n, int nx, int ny)
{
    const Patch *p = items + n;
    int index = patch_index(p, nx, ny);
    for (int probe = 1;; ++probe) {
        int old = slots[index];
        if (old < 0) break;
        if ((p->x - items[old].x) % nx == 0 && (p->y - items[old].y) % ny == 0 && same_patch(items + old, p))
            return old;
        if (probe == 8) break;
        index = (index + 1) & (SLOTS - 1);
    }
    slots[index] = n;
    return -1;
}

// Stroke components all have the same winding. Form the union of their
// subpixel masks before applying any paint, even if the expanded miter
// boxes overlap. A changed glyph need not invalidate an entire line.
typedef struct {
    Patch *parts;
    int *slots;
    int n;
    size_t space;
} StrokeMasks;

static bool stroke_parts(Arena *arena, StrokeMasks *store, Patch *item)
{
    const Outline *s = &item->shape;
    double radius = .5 * s->pen.width * norm(s->m);
    item->pieces = store->parts + store->n;
    for (int first = 0; first < s->path.n;) {
        Box b;
        int end;
        if (!project_contour(s, first, radius, &end, &b)) return false;
        b = intersect(b, s->box);
        if (nonempty(b)) {
            int x = (int)floor(b.x0), y = (int)floor(b.y0);
            int w = (int)ceil(b.x1) - x, h = (int)ceil(b.y1) - y;
            Patch *part = store->parts + store->n;
            *part = (Patch){.shape = *s, .x = x, .y = y, .width = w, .height = h};
            part->shape.box = b;
            part->shape.path = (Path){s->path.v + first, end - first};
            int old = match_patch(store->slots, store->parts, store->n, 1, 1);
            if (old >= 0) {
                part->bits = store->parts[old].bits;
                part->shared = true;
            } else {
                size_t area = (size_t)w * h;
                if (area > store->space) return false;
                store->space -= area;
                part->bits = take(arena, area * SUBY, sizeof *part->bits);
                if (!part->bits) return false;
                memset(part->bits, 0, area * SUBY * sizeof *part->bits);
            }
            ++store->n;
            ++item->count;
        }
        first = end;
    }
    return true;
}

static uint32_t *stroke_union(const Patch *item)
{
    uint32_t *words = mem_zero((size_t)item->width * item->height * SUBY, sizeof *words);
    if (!words) return NULL;
    for (int i = 0; i < item->count; ++i) {
        const Patch *p = item->pieces + i;
        uint32_t *v = words + (size_t)(p->y - item->y) * SUBY * item->width + (p->x - item->x);
        for (int j = 0; j < p->height * SUBY; ++j)
            for (int k = 0; k < p->width; ++k) v[j * item->width + k] |= p->bits[j * p->width + k];
    }
    return words;
}

static bool accumulate_patch(void *arg, int job, int slot)
{
    (void)slot;
    const StencilRun *run = arg;
    Patch *item = run->items + job;
    if (item->shared || item->pieces) return true;
    return raster_stamp(&item->shape, item->bits);
}

// Sum the pre-integrated strips selected by the outline mask. At a
// non-periodic device phase the same strip is looked up in cell space.
static bool colour_patch(void *arg, int job, int slot)
{
    (void)slot;
    const StencilRun *run = arg;
    const Stamps *r = run->r;
    Patch *item = run->items + job;
    if (item->shared && r->prefix) return true;
    Texel *out = item->pixels;
    uint32_t *merged = item->pieces ? stroke_union(item) : NULL;
    const uint32_t *bits = item->pieces ? merged : item->bits;
    if (!bits) return false;
    int w = item->width;
    for (int y = item->y; y < item->y + item->height; ++y) {
        for (int x = item->x; x < item->x + w; ++x) {
            Texel c = {0};
            const Texel *p = r->prefix;
            if (p) p += ((y % r->ny) * SUBY * r->nx + x % r->nx) * (SUBX + 1);
            for (int j = 0; j < SUBY; ++j) {
                uint32_t word = bits[j * w];
                while (word) {
                    int l = __builtin_ctz(word);
                    uint32_t tail = word + (1u << l);
                    int h = tail ? __builtin_ctz(tail) : SUBX;
                    word &= tail;
                    if (p) {
                        const Texel *q = p + j * r->nx * (SUBX + 1);
                        c += q[h] - q[l];
                    } else {
                        Point z = map(r->unit, x + .5 * (l + h) / SUBX, y + (j + .5) / SUBY);
                        c += texture_at(r->phases[h - l], z.x, z.y);
                    }
                }
            }
            *out++ = c;
            ++bits;
        }
        bits += w * (SUBY - 1);
    }
    mem_free(merged);
    return true;
}

static void show_patch(const StencilRun *run, int job)
{
    const Patch *item = run->items + job;
    Frame *im = run->r->im;
    const Texel *p = item->pixels;
    for (int y = 0; y < item->height; ++y) {
        Byte *q = im->data + 3 * ((size_t)(item->y + y) * im->w + item->x);
        for (int x = 0; x < item->width; ++x, q += 3) {
            Texel v = *p++;
            if (v[3] > 0) paint_texel(q, v + (1 - v[3]) * (Texel){q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 0});
        }
    }
}

static bool stamp_batch(Pool *pool, Arena *arena, Stamps *r, int count)
{
    enum { MAX_PATCHES = 65536 };
    int size = 0;
    for (int i = 0; i < count; ++i) {
        const Outline *s = r->shapes + i;
        for (int k = 0; k < s->path.n; ++k)
            if (s->path.v[k].verb == MOVE && ++size > MAX_PATCHES) return false;
    }
    if (!size) return false;
    Patch *items = take(arena, (size_t)size, sizeof *items);
    Projection *parts = take(arena, (size_t)size + 1, sizeof *parts);
    Projection *rows = take(arena, (size_t)size + 1, sizeof *rows);
    int *slots = take(arena, SLOTS, sizeof *slots);
    if (!items || !parts || !rows || !slots) return false;
    memset(slots, -1, SLOTS * sizeof *slots);
    int length = 0;
    size_t space = 1 << 21;
    StrokeMasks store = {.space = 1 << 18};
    for (int j = 0; j < count; ++j) {
        Outline s = r->shapes[j];
        Box bounds = intersect(s.box, (Box){0, 0, r->im->w, r->im->h});
        if (!nonempty(bounds)) continue;
        int n = 0;
        double radius = s.stroke ? .5 * s.pen.width * norm(s.m) : 0;
        for (int first = 0; first < s.path.n;) {
            parts[n].start = first;
            if (!project_contour(&s, first, radius, &first, &parts[n].b)) return false;
            ++n;
        }
        parts[n].start = s.path.n;
        int nr = split_projection(rows, parts, n, true);
        int start = 0;
        for (int k = 0; k < nr; ++k) {
            int stop = start + 1;
            if (k + 1 == nr) stop = n;
            else
                while (stop < n && parts[stop].start < rows[k + 1].start) ++stop;
            int nc = split_projection(parts + start, parts + start, stop - start, false);
            for (int i = start; i < start + nc; ++i) {
                Box b = intersect(bounds, parts[i].b);
                if (!nonempty(b)) continue;
                int x = (int)floor(b.x0), y = (int)floor(b.y0);
                int w = (int)ceil(b.x1) - x, h = (int)ceil(b.y1) - y;
                int end = parts[i + 1 < start + nc ? i + 1 : stop].start;
                Patch *item = items + length;
                *item = (Patch){.shape = s, .width = w, .height = h, .x = x, .y = y};
                item->shape.box = b;
                item->shape.path = (Path){s.path.v + parts[i].start, end - parts[i].start};
                int old = match_patch(slots, items, length, r->nx, r->ny);
                if (old >= 0) {
                    item->bits = items[old].bits;
                    if (r->prefix) item->pixels = items[old].pixels;
                    item->shared = true;
                }
                if (!item->pixels) {
                    size_t cells = (size_t)w * h;
                    if (cells > space) return false;
                    space -= cells;
                    item->pixels = take(arena, cells, sizeof *item->pixels);
                    if (!item->pixels) return false;
                    if (s.stroke && r->prefix && item->shape.path.n >= 384 && cells >= 256 && store.space) {
                        if (!store.parts) {
                            store.parts = take(arena, (size_t)size, sizeof *store.parts);
                            store.slots = take(arena, SLOTS, sizeof *store.slots);
                            if (!store.parts || !store.slots) return false;
                            memset(store.slots, -1, SLOTS * sizeof *store.slots);
                        }
                        if (!stroke_parts(arena, &store, item)) {
                            store.space = 0;
                            item->pieces = NULL;
                        }
                    }
                    if (!item->bits && !item->pieces) {
                        item->bits = take(arena, cells * SUBY, sizeof *item->bits);
                        if (!item->bits) return false;
                        memset(item->bits, 0, cells * SUBY * sizeof *item->bits);
                    }
                }
                ++length;
            }
            start = stop;
        }
    }
    StencilRun run = {r, items}, strokes = {r, store.parts};
    if (store.n && !parallel(pool, store.n, accumulate_patch, &strokes)) return false;
    if (!parallel(pool, length, accumulate_patch, &run) || !parallel(pool, length, colour_patch, &run)) return false;
    // The patches of distinct marks may overlap. Always composite in
    // drawing order, after every worker has finished its local image.
    for (int i = 0; i < length; ++i) show_patch(&run, i);
    return true;
}

// Preintegrate the same rectangular footprint at every phase, with the
// opposite sides repeated for interpolation. Both sparse outlines and
// complete stencil interiors use the same subpixel area integral.
typedef struct {
    const Tile *t;
    Matrix inv;
    Texel *grid;
    int n;
    double hw, hh;
} PhaseTexJob;

static bool phase_tex_row(void *ctx, int j, int slot)
{
    (void)slot;
    const PhaseTexJob *pt = ctx;
    const Tile *t = pt->t;
    int n = pt->n;
    double hw = pt->hw, hh = pt->hh;
    Matrix inv = pt->inv;
    double y = t->box.y0 + t->dy * j / n;
    float scale = (float)(4 * hw * hh);
    Texel *dst = pt->grid + (size_t)j * (size_t)(n + 2);
    for (int i = 0; i < n; ++i) {
        double x = t->box.x0 + t->dx * i / n;
        double a, b, c, d;
        if (!periodic_sample(t->periodic, x, y, hw * inv.a, hw * inv.b, hh * inv.c, hh * inv.d, &a, &b, &c, &d))
            return false;
        dst[i] = (Texel){a, b, c, d} * scale;
    }
    return true;
}

static bool phase_texture(Pool *pool, Arena *arena, Texture *out, const Tile *t, Matrix inv, int n, double hw,
                          double hh)
{
    Texel *grid = take(arena, (size_t)(n + 2) * (n + 2), sizeof *grid);
    if (!grid) return false;
    grid += n + 3;
    *out = (Texture){grid, n};
    PhaseTexJob job = {t, inv, grid, n, hw, hh};
    if (!parallel(n >= 32 ? pool : NULL, n, phase_tex_row, &job)) return false;
    close_texture(*out, hw == .5 && hh == .5);
    return true;
}

typedef struct {
    const Prepared *cell;
    Frame *im;
    Matrix m;
    Color ink;
    float opacity;
} PhaseRun;

// Scalar version of the same quadratic spline. The input coordinates
// advance by a constant fraction of the lattice across each span.
static inline float cover_sample(const float *v, int n, PhaseStep *x, PhaseStep *y)
{
    float a, b;
    int i = next_knot(x, &a), j = next_knot(y, &b);
    const float *base = v + j * (n + 2) + i;
    float left = .5f * (.5f - a) * (.5f - a), right = .5f * (.5f + a) * (.5f + a), mid = .75f - a * a;
    float row[3];
    for (int k = 0; k < 3; ++k) {
        const float *c = base + k * (n + 2);
        row[k] = c[0] * left + c[1] * mid + c[2] * right;
    }
    return row[0] * (.5f * (.5f - b) * (.5f - b)) + row[1] * (.75f - b * b) + row[2] * (.5f * (.5f + b) * (.5f + b));
}

static void phase_span(const void *phases, int y, int x, int end)
{
    const PhaseRun *run = phases;
    const Prepared *cell = run->cell;
    Matrix m = run->m;
    Point z = map(m, x + .5, y + .5);
    Byte *d = run->im->data + 3 * ((size_t)y * run->im->w + x);
    if (cell->coverage) {
        int n = cell->image.n;
        PhaseStep u = phase_step(z.x, m.a, n), v = phase_step(z.y, m.b, n);
        float r = (float)(255 * run->ink.r), g = (float)(255 * run->ink.g), b = (float)(255 * run->ink.b);
        for (; x < end; ++x, d += 3) {
            float a = cover_sample(cell->coverage, n, &u, &v) * run->opacity;
            if (a > 0) {
                if (a > run->opacity) a = run->opacity;
                d[0] = (Byte)(d[0] + a * (r - d[0]) + .5f);
                d[1] = (Byte)(d[1] + a * (g - d[1]) + .5f);
                d[2] = (Byte)(d[2] + a * (b - d[2]) + .5f);
            }
        }
    } else texture_span(cell->image, d, end - x, z, m, cell->alpha || run->opacity < 1.f, run->opacity);
}

// Once a repeated stencil has covered a grid's worth of pixels, tabulate
// the integral of a full device pixel against its swept winding intervals.
// The outline still uses the exact intersections, including fractional
// sides and any clips. A stripe and a commensurate period already have
// cheaper exact full-pixel evaluations.
static void flat_phases(Pool *pool, CellBank *bank, Prepared *item, const JobData *job, Arena *arena, CellMask *mask)
{
    if (!item->work || job->layer) return;
    if (!item->image.n) {
        const Tile *t = job->tile;
        Matrix world;
        if (!invert(item->local, &world)) return;
        double length = norm(concat(world, (Matrix){t->dx, 0, 0, t->dy, 0, 0}));
        if (!(length >= 1 && length <= 128 && fabs(t->box.x0 / t->dx) + fabs(t->box.y0 / t->dy) < 1e8)) return;
        int n = length <= 16 ? 8 * (int)fmax(4, ceil(length)) : 8 * (int)fmin(32, fmax(16, ceil(length * 0.5)));
        int w = n + 2;
        item->pixels += (size_t)(job->clip.x1 - job->clip.x0) * (size_t)(job->clip.y1 - job->clip.y0);
        if (item->pixels < (size_t)n * n) return;
        bool single = same_stencil(item->source, item->source);
        size_t bytes = (size_t)w * w * (single ? sizeof(float) : sizeof(Texel));
        Matrix m = item->local;
        double span = fmin((fabs(m.a) + fabs(m.c)) / t->dx, (fabs(m.b) + fabs(m.d)) / t->dy);
        double budget = 2e6;
        if (length > 16 && item->pixels > (size_t)n * n * 4) {
            double scaled = 0.25 * (double)item->pixels * (1 + span) * item->work;
            if (scaled > budget) budget = fmin(5e7, scaled);
        }
        if (bytes + bank->bytes > CELL_BYTES || (double)n * n * (1 + span) * item->work > budget) return;
        Texture texture;
        if (!phase_texture(pool, arena, &texture, t, item->local, n, .5, .5)) return;
        const Texel *grid = texture.v - w - 1;
        if (single) {
            float *v = mem_new(1, bytes);
            if (!v) return;
            for (int i = 0; i < w * w; ++i) v[i] = grid[i][3];
            item->coverage = v;
            item->image.n = n;
            item->alpha = true;
        } else {
            Texel *v = mem_new(1, bytes);
            if (!v) return;
            memcpy(v, grid, bytes);
            bool has_alpha = false;
            for (int i = 0; i < w * w; ++i)
                if (grid[i][3] < 1.f - 1e-4f) {
                    has_alpha = true;
                    break;
                }
            item->image = (Texture){v + w + 1, n};
            item->alpha = has_alpha;
        }
        item->bytes += bytes;
        bank->bytes += bytes;
    }
    PhaseRun *run = take(arena, 1, sizeof *run);
    if (!run) return;
    *run = (PhaseRun){item, job->im, concat(to_unit(job->tile), job->transform), job->tile->source->first->ink.color,
                      (float)job->outer_alpha};
    Color c = run->ink;
    if (!(c.r >= 0 && c.r <= 1 && c.g >= 0 && c.g <= 1 && c.b >= 0 && c.b <= 1 && run->opacity >= 0 &&
          run->opacity <= 1))
        return;
    mask->phases = run;
    mask->span = phase_span;
}

static int dense_run(Pool *pool, Frame *im, const Placed *v, int count, Library *lib)
{
    const Program *source = v->draw->ink.pattern;
    Stamps r = {.im = im};
    if (!source || source->rich || source->shading.kind || im->w > 16384 || im->h > 16384 ||
        !stamp_outline(*v, r.shapes))
        return 0;
    Matrix m = concat(v->base, source->matrix), inv;
    if (!invert(m, &inv)) return 0;
    r.nx = repeat_length(fabs(m.a) * source->dx + fabs(m.c) * source->dy, 128);
    r.ny = repeat_length(fabs(m.b) * source->dx + fabs(m.d) * source->dy, 128);
    if (!axial(m)) r.nx = r.ny = 0;
    for (const Draw *d = source->first; d; d = d->next)
        if (d->ink.pattern || d->kind == FORM) return 0;
    int visits = 16384;
    measure_tile_scale(lib, source, norm(m), &visits);
    Tile *t = build(lib, source);
    if (!t || t->has_child) return 0;
    // Bound the cost of all phase integrals before filling any patch.
    // The integrator sweeps the shorter of the two periods horizontally.
    CellPaint *layers;
    CellClip *clips;
    int *ids, nclips;
    if (!build_cell_layers(&lib->arena, t, FLAT_ONLY, &layers, &clips, &nclips, &ids)) return 0;
    bool swap = t->dx > t->dy;
    double span = swap ? (fabs(inv.a) + fabs(inv.c)) / t->dx : (fabs(inv.b) + fabs(inv.d)) / t->dy;
    if (!(span < 16)) return 0;
    t->periodic = periodic_build(&lib->arena, t->box, t->dx, t->dy, layers, t->n, clips, nclips, ids, swap, 128);
    if (!t->periodic) return 0;
    if (r.nx && r.ny && r.nx * r.ny <= 64) {
        r.prefix = take(&lib->arena, (size_t)r.nx * r.ny * SUBY * (SUBX + 1), sizeof *r.prefix);
        if (!r.prefix) return 0;
        Texel *dst = r.prefix;
        for (int j = 0; j < r.ny * SUBY; ++j)
            for (int x = 0; x < r.nx; ++x) {
                *dst++ = (Texel){0};
                for (int i = 1; i <= SUBX; ++i) {
                    double w = i / (double)SUBX, h = 1. / SUBY;
                    Point p = map(inv, x + .5 * w, (j + .5) * h);
                    double a, b, c, d;
                    if (!periodic_sample(t->periodic, p.x, p.y, .5 * w * inv.a, .5 * w * inv.b, .5 * h * inv.c,
                                         .5 * h * inv.d, &a, &b, &c, &d))
                        return 0;
                    *dst++ = (Texel){a, b, c, d} * (float)(w * h);
                }
            }
    } else {
        r.nx = r.ny = 1;
        r.unit = concat(to_unit(t), inv);
        double length = norm(m) * fmax(t->dx, t->dy);
        if (!(length > 0 && length <= 32 && fabs(r.unit.e) + fabs(r.unit.f) < 1e10)) return 0;
        int n = (int)fmin(80, fmax(24, ceil(length * 12)));
        for (int k = 1; k <= SUBX; ++k)
            if (!phase_texture(pool, &lib->arena, r.phases + k, t, inv, n, k * (.5 / SUBX), .5 / SUBY)) return 0;
    }
    int n = 1;
    for (; n < count && n < DENSE_LIMIT; ++n) {
        if (v[n].draw->ink.pattern != source || memcmp(&v->base, &v[n].base, sizeof(Matrix)) ||
            !stamp_outline(v[n], r.shapes + n))
            break;
    }
    return stamp_batch(pool, &lib->arena, &r, n) ? n : 0;
}

#endif

// Separate apertures commute with the common ink only when they cannot
// touch the same device pixel. Test the conservative control bounds,
// rounded outwards, including the pen and the enclosing form clip.
bool repeat_apart(const Frame *im, const Placed *v, int count)
{
    size_t area = (size_t)im->w * im->h;
    if (area > (1u << 24)) return false;
    // At a cut pixel the analytic path walks the cell edges. Keep the
    // shared raster mask if this would dominate filtering the page.
    double edges = 0, border = 0;
    for (const Draw *d = v->draw->ink.pattern->first; d; d = d->next) edges += d->path.n;
    Byte *seen = mem_zero(area, 1);
    if (!seen) return false;
    bool ok = true;
    for (int i = 0; ok && i < count; ++i) {
        Box b;
        if (!mark_bounds(v[i], &b)) {
            ok = false;
            break;
        }
        // A compound outline can have many more edges than its outer
        // box suggests. Preserve the joint mask for these and for text.
        Path path = v[i].draw->path;
        for (int j = 1; j < path.n; ++j)
            if (path.v[j].verb == MOVE) {
                ok = false;
                break;
            }
        if (!ok) break;
        b = intersect(b, (Box){0, 0, im->w, im->h});
        if (!nonempty(b)) continue;
        border += 2 * (b.x1 - b.x0 + b.y1 - b.y0);
        if (edges * border > 4 * area) {
            ok = false;
            break;
        }
        int x = (int)b.x0, width = (int)ceil(b.x1) - x;
        for (int y = (int)b.y0; y < b.y1; ++y) {
            Byte *row = seen + (size_t)y * im->w + x;
            if (memchr(row, 1, width)) {
                ok = false;
                break;
            }
            memset(row, 1, width);
        }
    }
    mem_free(seen);
    return ok;
}

int repeat_run(Pool *pool, Frame *im, const Placed *v, int count)
{
    if (count > 0 && v->draw->kind == FORM) return tiled_form(pool, im, v);
#ifndef EMIPDF_NO_TILE_CACHE
    if (count > 0 && (v->draw->path.n >= 384 || v->draw->clip)) {
        Library batch = {0};
        int done = dense_run(pool, im, v, count, &batch);
        reset(&batch.arena);
        if (done) return done;
    }
#endif
    int n = 0;
    for (; n < count && n < 8; ++n) {
        const Draw *d = v[n].draw;
        if ((d->kind != FILL && d->kind != STROKE) || d->ink.alpha != 1 || (d->kind == STROKE && d->pen.width <= 0) ||
            d->ink.mask || d->ink.mode != NORMAL || !d->ink.pattern || d->ink.pattern != v->draw->ink.pattern ||
            memcmp(&v->base, &v[n].base, sizeof(Matrix)) || memcmp(&v->bounds, &v[n].bounds, sizeof(Box)))
            break;
    }
    if (n < 2) return 0;
    Library lib = {0};
    int result = paint_union(&lib, pool, im, v, n);
    reset(&lib.arena);
    return result;
}

static bool prepare_library(Pool *pool, Library *lib, Tile *root, Matrix m, double scale)
{
    if (!root->needed) mark_needed(lib, root, scale);
    // Construction already visits descendants before a referring tile.
    for (int i = 0; i < lib->n; ++i) {
        Tile *t = lib->tiles[i];
        if (!t->needed) continue;
        try_build_periodic(&lib->arena, t);
        if (t->periodic) {
            periodic_mean(t->periodic, &t->mean.r, &t->mean.g, &t->mean.b, &t->alpha);
            if (t->solid && t->alpha < 1.0 - 1e-6) return false;
        } else {
            if (!classify_tile(&lib->arena, t)) return false;
            if (t->need_mean && !average_tile(pool, t)) return false;
        }
    }
#ifndef EMIPDF_NO_TILE_CACHE
    Basis b = {0.5 * m.a, 0.5 * m.b, 0.5 * m.c, 0.5 * m.d};
    int total_tables = 0, visits = 32768;
    prepare_tables(pool, &lib->arena, root, b, scale, 0, &total_tables, 1.0, &visits);
    prepare_tables(pool, &lib->arena, root, b, scale, 0, &total_tables, 0.5, &visits);
#else
    (void)m;
#endif
    return true;
}

static bool filter_texture(Library *lib, Program *p, int w, int h, Byte *rgb, Byte *alpha)
{
    double scale = fmax(w / p->dx, h / p->dy);
    int visits = 16384;
    measure_tile_scale(lib, p, scale, &visits);
    Tile *t = build(lib, p);
    if (!t || !t->has_child) return false;
    Matrix m = {p->dx / w, 0, 0, -p->dy / h, p->box.x0, p->box.y0 + p->dy};
    if (!prepare_library(NULL, lib, t, m, scale)) return false;
    Basis b = {.a = m.a * .5, .d = m.d * .5};
    edge_visits = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            RGBA c = {0};
            int budget = 8192;
            Point q = map(m, x + .5, y + .5);
            if (!integrate_tile(t, q.x, q.y, b, scale, 3, 1, &c, &budget) || edge_visits > (1u << 28)) return false;
            double v = c.a > 0 ? 1 / c.a : 0;
            *rgb++ = channel(c.r * v);
            *rgb++ = channel(c.g * v);
            *rgb++ = channel(c.b * v);
            *alpha++ = channel(c.a);
        }
    }
    return true;
}

bool tile_texture(Bytes data, int w, int h, Byte *rgb, Byte *alpha)
{
    int count = 0;
    File *file = file_open(data, NULL, &count);
    if (!file) return false;
    Scene scene = {0};
    Page page = {0};
    Frame im = {0};
    FontCache *fonts = NULL;
    Library lib = {0};
    bool ok = count == 1 && file_page(file, 1, w, &page, &im) &&
              interpret(&scene, file, &fonts, &page, NULL, AS_ONE, true, false, (Painter){0});
    if (ok) {
        Draw *d = scene.page.first;
        ok = d && d->kind == FILL && d->ink.pattern && filter_texture(&lib, d->ink.pattern, w, h, rgb, alpha);
    }
    reset(&lib.arena);
    scene_free(&scene);
    font_drop(fonts);
    file_close(file);
    return ok;
}

#ifndef EMIPDF_NO_TILE_CACHE
static bool simple_repeat(const Program *p)
{
    if (!p->complete || !p->pattern || p->group || p->rich ||
        !(p->dx > 1e-12 && p->dy > 1e-12 && p->dx < 1e15 && p->dy < 1e15) || p->box.x1 - p->box.x0 != p->dx ||
        p->box.y1 - p->box.y0 != p->dy)
        return false;
    Obj type = field(p->object, "PaintType");
    return type.kind == NUMBER && type.num == 1;
}

// A Bezier arc stays in the convex hull of its controls. If every
// subpath lies on one side of the viewport, the fill cannot touch it.
// Include the implicitly closed edge by testing the entire subpath.
static bool outside_view(Path path, Matrix m, Box view)
{
    int sides = 15;
    for (int i = 0; i < path.n; ++i) {
        Vertex a = path.v[i];
        if (a.verb == MOVE) sides = 15;
        Point z = map(m, a.p.x, a.p.y);
        sides &= (z.x < view.x0) | (z.x > view.x1) << 1 | (z.y < view.y0) << 2 | (z.y > view.y1) << 3;
        if (!sides) return false;
    }
    return true;
}

// Look through a covering rectangle before flattening the enclosing
// cells. No neighbouring copy can paint into a gapless, nonoverlapping
// cell. A later stroke must miss the view, including its whole width.
static const Program *view_child(const Program *p, Box view)
{
    if (!nonempty(view) || !contains(p->box, view) || !simple_repeat(p)) return NULL;
    const Program *next = NULL;
    for (const Draw *d = p->first; d; d = d->next) {
        if (d->clip || d->ink.mask || d->ink.alpha != 1 || d->ink.mode != NORMAL ||
            (d->kind != FILL && d->kind != STROKE) || d->path.n > MAX_CONTOUR || !matrix_ok(d->ctm))
            return NULL;
        Region r = {0};
        bool empty;
        if (box_outline(&r, d, d->ctm, &empty)) {
            if (empty || !nonempty(intersect(r.box, view)) || (r.ring && contains(r.hole, view))) continue;
            next = !r.ring && contains(r.box, view) ? d->ink.pattern : NULL;
        } else if (d->kind != FILL || !outside_view(d->path, d->ctm, view)) next = NULL;
    }
    return next;
}
#endif

static Tile *visible_tile(Library *lib, const Program *source, JobData *job)
{
#ifndef EMIPDF_NO_TILE_CACHE
    Matrix m = job->transform;
    double scale = job->scale;
    const Program *p = source;
    while (!job->nclips) {
        const Program *c = view_child(p, mapped_box(m, job->clip));
        Matrix inv;
        if (!c || !c->pattern || c->shading.kind || !invert(c->matrix, &inv)) break;
        Matrix next = concat(inv, m);
        double size = scale * norm(c->matrix);
        if (!matrix_ok(next) || !(size > 0 && isfinite(size))) break;
        m = next;
        scale = size;
        p = c;
    }
    if (p != source && simple_repeat(p)) {
        // Only a proved opaque descendant hides all earlier paints.
        Tile *t = build(lib, p);
        if (t && t->solid && t->level >= 2) {
            job->transform = m;
            job->scale = scale;
            return t;
        }
        // No clip contours were allocated when entering this shortcut.
        reset(&lib->arena);
        lib->n = 0;
    }
#else
    (void)job;
#endif
    return build(lib, source);
}

#ifndef EMIPDF_NO_TILE_CACHE
static inline void over_texel(Byte *dst, Texel c)
{ paint_texel(dst, c + (1 - c[3]) * (Texel){dst[0] / 255.f, dst[1] / 255.f, dst[2] / 255.f, 0}); }

// Translating a constant row or column along itself leaves every box
// integral unchanged, even for an oblique footprint. The other axis
// still needs the ordinary spline, including its periodic border.
static inline Texel line_at(Texture image, int i, float t)
{
    const Texel *v = image.v + i;
    return v[-1] * (.5f * (.5f - t) * (.5f - t)) + v[0] * (.75f - t * t) + v[1] * (.5f * (.5f + t) * (.5f + t));
}

static inline Texel picture_at(Texture image, int axis, Point p)
{
    if (!axis) return interpolate(image, p.x, p.y);
    double u = axis == 1 ? p.x : p.y;
    u = (u - floor(u)) * image.n;
    int i = (int)(u + .5);
    return line_at(image, i == image.n ? 0 : i, (float)(u - i));
}

static void line_span(const Node *node, Byte *dst, int length, Point p, float opacity)
{
    int axis = node->plane->line, n = node->image.n;
    double u = axis == 1 ? p.x : p.y, du = axis == 1 ? node->m.a : node->m.b;
    PhaseStep phase = phase_step(u, du, n);
    bool opaque = opacity == 1 && (!node->plane->alpha || node->on_paper);
    for (int j = 0; j < length; ++j, dst += 3) {
        float t;
        int i = next_knot(&phase, &t);
        Texel c = line_at(node->image, i, t);
        if (opaque) paint_texel(dst, c);
        else over_texel(dst, c * opacity);
    }
}

// At fractional mask edges the covered part of a pixel can have a
// different colour from the whole pixel. Use the same area grid that
// supplied the interior, when one wrap accommodates all four vertices.
static void picture_edge(const Pyramid *p, Byte *dst, int x, int y)
{
    const JobData *job = p->job;
    const Node *node = p->root;
    Matrix m = node->m;
    Box b = intersect(job->clip, (Box){x, y, x + 1, y + 1});
    Texel c;
    int side = b.y1 - b.y0 == 1 ? (b.x0 > x ? 0 : 1) : b.x1 - b.x0 == 1 ? (b.y0 > y ? 2 : 3) : -1;
    if (side >= 0 && node->plane->sides && node->plane->sides[side].v) {
        Point a = map(m, .5 * (b.x0 + b.x1), .5 * (b.y0 + b.y1));
        c = picture_at(node->plane->sides[side], node->plane->line, a) * (float)((b.x1 - b.x0) * (b.y1 - b.y0));
    } else if (node->plane->prefix) {
        Polygon s;
        s.n = 4;
        s.p[0] = map(m, b.x0, b.y0);
        s.p[1] = map(m, b.x1, b.y0);
        s.p[2] = map(m, b.x1, b.y1);
        s.p[3] = map(m, b.x0, b.y1);
        c = partial_texture(node->plane, &s) * (float)job->scale;
    } else {
        Point a = map(m, x + .5, y + .5);
        c = picture_at(node->image, node->plane->line, a) * (float)((b.x1 - b.x0) * (b.y1 - b.y0));
    }
    over_texel(dst + 3 * x, c * (float)job->outer_alpha);
}

static bool rich_row(void *ctx, int y, int slot)
{
    (void)slot;
    const Pyramid *p = ctx;
    const JobData *job = p->job;
    Box b = job->clip;
    y += (int)floor(b.y0);
    Byte *dst = job->im->data + 3 * (size_t)y * job->im->w;
    int x = (int)floor(b.x0), end = (int)floor(b.x1);
    if (y < b.y0 || y + 1 > b.y1) end = x;
    if (x < end && x < b.x0) picture_edge(p, dst, x++, y);
    if (x < end) {
        const Node *root = p->root;
        Matrix m = root->m;
        int width = end - x;
        if (job->nx && job->nx < width && job->outer_alpha == 1 && (!root->plane->alpha || root->on_paper))
            width = job->nx;
        Point z = map(m, x + .5, y + .5);
        if (root->plane->line) line_span(root, dst + 3 * x, width, z, (float)job->outer_alpha);
        else
            texture_span(root->image, dst + 3 * x, width, z, m,
                         job->outer_alpha != 1 || (root->plane->alpha && !root->on_paper), (float)job->outer_alpha);
        while (width < end - x) {
            int count = width < end - x - width ? width : end - x - width;
            memcpy(dst + 3 * (x + width), dst + 3 * x, (size_t)count * 3);
            width += count;
        }
        x = end;
    }
    for (; x < b.x1; ++x) picture_edge(p, dst, x, y);
    return true;
}

// Normal marks, whatever their opacity and masks, change what is beneath them by a
// share that does not depend on it.
static bool affine_picture(const Program *source, int *left)
{
    if (!source || !source->complete || source->knockout || --*left < 0) return false;
    for (const Draw *d = source->first; d; d = d->next) {
        if (d->ink.mode != NORMAL || --*left < 0) return false;
        if (d->kind == FORM && !affine_picture(d->child, left)) return false;
        if (d->ink.pattern && !affine_picture(d->ink.pattern, left)) return false;
    }
    return true;
}

// Recurring fractional sides have the same box integral at every
// translation. Tabulate that narrower footprint once there is enough
// work, just as for the interior. Corners keep their individual polygons.
static void side_filters(Pyramid *p, CellBank *bank, Prepared *item, Texture sides[4])
{
    Box b = p->job->clip;
    double width[] = {ceil(b.x0) - b.x0, b.x1 - floor(b.x1), ceil(b.y0) - b.y0, b.y1 - floor(b.y1)};
    int n = item->image.n;
    size_t bytes = texture_count(n, item->line) * sizeof(Texel);
    for (int k = 0; k < 4; ++k) {
        double span = k < 2 ? b.x1 - b.x0 : b.y1 - b.y0;
        double length = k < 2 ? b.y1 - b.y0 : b.x1 - b.x0;
        double w = width[k];
        if (w < 1. / 255 || span < 1 || length < 1) continue;
        Side *s = item->sides + k;
        if (s->width != 0 && fabs(s->width - w) > 1e-10) continue;
        if (!s->image.v) {
            s->width = w;
            s->pixels += (size_t)length;
            if (s->pixels < (size_t)n * (item->line ? 4 : n) || bank->bytes + bytes > CELL_BYTES) continue;
            Matrix m = p->root->m;
            if (k < 2) {
                m.a *= w;
                m.b *= w;
            } else {
                m.c *= w;
                m.d *= w;
            }
            Texel *grid = mem_new(1, bytes);
            if (!grid) continue;
            Texture out = {grid, 0};
            if (!phase_filter(p, p->root->plane, m, &out, true, true)) {
                mem_free(grid);
                continue;
            }
            s->image = out;
            item->bytes += bytes;
            bank->bytes += bytes;
        }
        sides[k] = s->image;
    }
    p->root->plane->sides = sides;
}

// The side of a square of pixels that both sides of an upright cell divide, if it is small.
static int whole_period(Matrix m)
{
    double x = fabs(m.a) + fabs(m.c), y = fabs(m.b) + fabs(m.d);
    if (!axial(m) || x < .5 || y < .5 || fabs(x - round(x)) > 1e-6 || fabs(y - round(y)) > 1e-6) return 0;
    int n = 1;
    while (n < SMALL_CELL && (n % (int)round(x) || n % (int)round(y))) ++n;
    return n < SMALL_CELL ? n : 0;
}

// One axis of the cell. A pixel is so many periods wide and high along it, and has so
// many samples between its middle and its corners.
typedef struct {
    double x, y, start, reach, step;
    double mean;  // the share of the whole periods in a pixel
} Axis;

// Of the periods that a pixel spans, all whole ones show the mean of the cell. Without
// them the filter is small. A thin cell with many samples is joined to its neighbours.
static void narrow_axis(Axis *v, bool upright)
{
    enum { WHOLE = 3, MANY = 16, FEW = 64, MOST = MAX_TAPS / 20 };
    double span = fabs(v->x) + fabs(v->y), share = 1;
    if (upright && span >= WHOLE && span < 1e9) {
        double whole = floor(span) - 1;
        v->start = fmod(v->start + copysign(.5 * whole, v->x + v->y), 1);
        v->mean = whole / span;
        share = 1 - v->mean;
    } else if (span >= MANY) {
        v->start = 0;
        v->mean = 1;
        share = FEW / v->reach;
    }
    double n = ceil(fmax(1, v->reach * share / MOST));
    v->x *= share / n;
    v->y *= share / n;
    v->start /= n;
    v->reach *= share / n;
    v->step *= n;
}

// Mix the samples of a cell with their means along both axes. Then sum up each row.
static void sum_picture(Plane *q, float mean_x, float mean_y)
{
    int n = q->n;
    Texel *all = q->prefix + q->pad + 1;
    for (int x = 0; mean_y > 0 && x < n; ++x) {
        Texel sum = {0};
        for (int y = 0; y < n; ++y) sum += all[(size_t)y * q->stride + x];
        sum *= mean_y / n;
        for (int y = 0; y < n; ++y) all[(size_t)y * q->stride + x] = sum + all[(size_t)y * q->stride + x] * (1 - mean_y);
    }
    for (int y = 0; y < n; ++y) {
        Texel *row = all + (size_t)y * q->stride - 1, sum = {0};
        for (int x = 1; mean_x > 0 && x <= n; ++x) sum += row[x];
        sum *= mean_x / n;
        for (int x = 1; mean_x > 0 && x <= n; ++x) row[x] = sum + row[x] * (1 - mean_x);
        row[0] = (Texel){0};
        for (int x = 0; x < n; ++x) row[x + 1] = row[x] + row[x + 1];
        extend_row(row, n, q->pad);
    }
}

static bool filter_picture(Pool *pool, struct Renderer *r, DrawCells draw, Frame *im, const Program *source,
                           Matrix world, Box clip, double opacity)
{
    if (source->mingles) return false;  // the cell does not look the same everywhere
    Matrix lattice = concat(world, (Matrix){source->dx, 0, 0, source->dy, source->box.x0, source->box.y0}), unit;
    double major = norm(lattice);
    if (!(major > 0 && major <= 384 && invert(lattice, &unit))) return false;
    int w = (int)ceil(clip.x1) - (int)floor(clip.x0);
    int h = (int)ceil(clip.y1) - (int)floor(clip.y0);
    double cell_area = fabs(lattice.a * lattice.d - lattice.b * lattice.c);
    if (major > 96 && (!(cell_area > 0) || (double)w * h < 1.5 * cell_area)) return false;
    // Aim for eight area samples and four display knots per device
    // pixel, with finer integration on small cells. For large cells
    // (above 96 pixels) scale up to 1024 area samples (512 display knots).
    double samples = major <= 96 ? fmin(384, fmax(8 * major, fmin(160, 12 * major))) : fmin(1024, fmax(384, 4 * major));
    int n = 8 * (int)fmax(8, ceil(samples / 8)), left = 65536, pixels = whole_period(lattice);
    // Pixels that recur with the cell have samples of their own, and a knot in the middle.
    if (pixels) n = 8 * pixels * ((n + 8 * pixels - 1) / (8 * pixels));
    size_t area = (size_t)w * h;
    Pool *rows = area < 16384 ? NULL : pool;
    double rx = .5 * n * (fabs(unit.a) + fabs(unit.c)), ry = .5 * n * (fabs(unit.b) + fabs(unit.d));
    if (n == 64 && rx + ry > MAX_TAPS / 8) {
        n /= 2;
        rx *= .5;
        ry *= .5;
    }
    Axis across = {unit.a, unit.c, unit.e, rx, source->dx, 0}, along = {unit.b, unit.d, unit.f, ry, source->dy, 0};
    const bool upright = axial(lattice);
    if (8 * ((upright ? 0 : rx) + ry) >= MAX_TAPS - 16) {
        narrow_axis(&across, upright);
        narrow_axis(&along, upright);
        unit = (Matrix){across.x, along.x, across.y, along.y, across.start, along.start};
        rx = across.reach;
        ry = along.reach;
    }
    if (!(fabs(unit.e) + fabs(unit.f) < 1e8 && fabs(determinant(unit)) > 0)) return false;
    bool edges = n * (n + 4 * rx + 8) < (1 << 18);
    bool pair = 2 * rx <= n - 2 && 2 * ry < n - 1 && n + 4 * rx + 8 <= 512 + 1 + 2 * 40;
    bool cuts = edges && (clip.x1 - clip.x0 != w || clip.y1 - clip.y0 != h);
    int pad = (int)ceil(edges ? 2 * rx : rx) + 2;
    Plane q = {.n = n, .height = n, .pad = pad, .stride = n + 2 * pad + 1};
    Node node = {.plane = &q, .m = unit};
    JobData job = {.im = im, .clip = clip, .outer_alpha = opacity, .scale = 1 / fabs(determinant(unit))};
    int period = periodic_cycle(unit, unit.a, unit.b, w);
    if (period < w) job.nx = period;
    Pyramid p = {.job = &job, .pool = pool, .root = &node, .space = GRID_LIMIT};
    CellBank *bank = cell_bank(pool);
    size_t seen = area;
    if (bank)
        for (int i = 0; i < CELL_SLOTS; ++i) {
            Prepared *item = bank->entries + i;
            if (item->cell || item->source != source || !same_basis(item->local, unit)) continue;
            item->stamp = ++bank->clock;
            if (!item->image.v) {
                seen += item->pixels;
                if (seen < job.scale) {
                    item->pixels = seen;
                    return false;
                }
                discard_cell(item);
                break;
            }
            if (2 * item->image.n != n) continue;
            // A window that will be masked later only needs full pixels.
            // Upgrade it once if a later rectangle needs the area grid.
            if (cuts && !item->prefix) {
                bank->bytes -= item->bytes;
                discard_cell(item);
                seen = (size_t)ceil(job.scale);
                break;
            }
            node.image = item->image;
            q.alpha = item->alpha;
            q.line = item->line;
            q.prefix = item->prefix;
            if (q.prefix && pair) q.height = n / 2;
            Texture sides[4] = {0};
            if (cuts && !axial(lattice)) side_filters(&p, bank, item, sides);
            return parallel(rows, h, rich_row, &p);
        }
    // Amortize the filter over all the uses of a cell, including small
    // apertures. A pending slot owns no buffers and can be evicted too.
    if (seen < job.scale) {
        Prepared *item = bank ? reserve_cell(bank, 0) : NULL;
        if (item) {
            item->source = source;
            item->local = unit;
            item->pixels = seen;
        }
        return false;
    }
    if (!affine_picture(source, &left)) return false;
    bool ok = false;
    size_t bytes = 3 * (size_t)n * n;
    Frame black = {.w = n, .h = n, .data = take(&p.arena, bytes, 1)};
    Frame white = {.w = n, .h = n, .data = take(&p.arena, bytes, 1)};
    q.prefix = texture_space(&p, q.stride, n, false);
    if (!black.data || !white.data || !q.prefix) goto done;
    // Normal source-over is affine in the backdrop. Black gives the
    // premultiplied colour. White minus black gives transmittance.
    double a = n / across.step, d = n / along.step;
    Matrix view = {a, 0, 0, d, -a * source->box.x0, -d * source->box.y0};
    memset(black.data, 0, bytes);
    memset(white.data, 255, bytes);
    if (!matrix_ok(view) || !draw(r, &black, source, view) || !draw(r, &white, source, view)) goto done;
    bool rows_equal = !memcmp(black.data, black.data + 3 * n, bytes - 3 * n) &&
                      !memcmp(white.data, white.data + 3 * n, bytes - 3 * n);
    bool cols_equal = !rows_equal;
    for (int y = 0; y < n; ++y) {
        if (cols_equal) {
            const Byte *b = black.data + 3 * y * n, *l = white.data + 3 * y * n;
            cols_equal = !memcmp(b, b + 3, 3 * (n - 1)) && !memcmp(l, l + 3, 3 * (n - 1));
        }
        Texel *out = q.prefix + (size_t)y * q.stride + q.pad + 1;
        for (int x = 0; x < n; ++x) {
            const Byte *b = black.data + 3 * (y * n + x), *light = white.data + 3 * (y * n + x);
            int i = light[0] - b[0], j = light[1] - b[1], k = light[2] - b[2];
            if (i < 0 || j < 0 || k < 0 || abs(i - j) > 3 || abs(i - k) > 3) goto done;
            if (i || j || k) q.alpha = true;
            // These are already rendered colours. Use them as the
            // source raster without the vector grid's deconvolution.
            out[x] = (Texel){b[0], b[1], b[2], 255 - (i + j + k) / 3.f} * (1.f / 255);
        }
    }
    sum_picture(&q, (float)across.mean, (float)along.mean);
    q.line = rows_equal || along.mean == 1 ? 1 : cols_equal || across.mean == 1 ? 2 : 0;
    node.image.v = texture_space(&p, n / 2 + 2, q.line ? 1 : n / 2 + 2, false);
    if (!node.image.v) goto done;
    if (phase_filter(&p, &q, unit, &node.image, true, true)) {
        if (!cuts) q.prefix = NULL;
        else if (pair) pair_bands(&q);
        keep_texture(bank, source, unit, node.image, &q);
        p.pixels = area;
        if (opacity == 1) finish_paper(&p);
        ok = parallel(rows, h, rich_row, &p);
    }
done:
    reset(&p.arena);
    return ok;
}
#endif

bool repeat_box(Pool *pool, struct Renderer *r, DrawCells draw, Frame *im, const Placed *op)
{
#ifndef EMIPDF_NO_TILE_CACHE
    const Draw *d = op->draw;
    const Program *p = d->ink.pattern;
    Box box, clip;
    if (d->kind != FILL || d->ink.mode != NORMAL || d->ink.mask || !p->rich || !p->pattern ||
        !(p->dx > 0 && p->dy > 0) || !matrix_ok(op->ctm) || !axial(op->ctm) || !path_box(d->path, &box) ||
        !rectangular_clip(op, &clip))
        return false;
    clip = intersect(intersect(clip, mapped_box(op->ctm, box)), (Box){0, 0, im->w, im->h});
    if (!nonempty(clip) || d->ink.alpha <= 0) return true;
    Matrix m = concat(op->base, p->matrix);
    if (!matrix_ok(m)) return false;
    // A picture being drawn in the grid of its parent can itself
    // contain whole, pixel-aligned cells. Paint such a period directly
    // before applying the parent's filter to avoid filtering it twice.
    if (d->ink.alpha == 1 && axial(m) && clip.x0 == 0 && clip.y0 == 0 && clip.x1 == im->w && clip.y1 == im->h) {
        double x = fabs(m.a) * p->dx + fabs(m.c) * p->dy, y = fabs(m.b) * p->dx + fabs(m.d) * p->dy;
        if (x == floor(x) && y == floor(y) && fmin(x, y) >= SMALL_CELL) return repeat_picture(pool, r, draw, im, p, m);
    }
    return filter_picture(pool, r, draw, im, p, m, clip, d->ink.alpha);
#else
    (void)pool;
    (void)r;
    (void)draw;
    (void)im;
    (void)op;
    return false;
#endif
}

bool repeat_picture(Pool *pool, struct Renderer *r, DrawCells draw, Frame *im, const Program *source, Matrix world)
{
#ifndef EMIPDF_NO_TILE_CACHE
    if (!(source->dx > 0 && source->dy > 0)) return false;
    const double x = fabs(world.a) * source->dx + fabs(world.c) * source->dy;
    const double y = fabs(world.b) * source->dx + fabs(world.d) * source->dy;
    const Box all = {0, 0, im->w, im->h};
    // A cell sampled in its own coordinates occupies one period.
    // Do not filter that sample a second time.
    if (axial(world) && im->w <= x + 1e-8 && im->h <= y + 1e-8) return false;
    // Shadings and clips fill whole pixels, which is much of a small cell.
    const bool small = source->rich && fmin(x, y) < SMALL_CELL;
    if (small && filter_picture(pool, r, draw, im, source, world, all, 1)) return true;
    if (axial(world)) {
        int nx = repeat_length(x, im->w), ny = repeat_length(y, im->h);
        size_t area = (size_t)nx * ny;
        if (area && area <= (1 << 20) && 4 * area <= (size_t)im->w * im->h && repeats_under(im, nx, ny)) {
            Frame cell = {.w = nx, .h = ny, .data = mem_new(area, 3)};
            if (!cell.data) return false;
            for (int j = 0; j < ny; ++j)
                memcpy(cell.data + 3 * (size_t)j * nx, im->data + 3 * (size_t)j * im->w, 3 * (size_t)nx);
            bool ok = draw(r, &cell, source, world);
            if (ok) {
                JobData job = {.im = im,
                               .clip = {0, 0, im->w, im->h},
                               .path = {.rect = true},
                               .stamp = cell.data,
                               .nx = nx,
                               .ny = ny};
                ok = parallel(pool, im->h, copy_period, &job);
            }
            mem_free(cell.data);
            return ok;
        }
    }
    // For ordinary vector marks the shared outline sweep can resolve
    // coverage and ink together. Do not resample a separate picture.
    return source->rich && !small && filter_picture(pool, r, draw, im, source, world, all, 1);
#else
    (void)pool;
    (void)r;
    (void)draw;
    (void)im;
    (void)source;
    (void)world;
    return false;
#endif
}

static bool draw_tile(Pool *pool, Frame *im, const Placed *op, BlendPixel *layer)
{
    const Draw *d = op->draw;
    if ((d->kind != FILL && d->kind != STROKE) || d->ink.mode != NORMAL || d->ink.mask) return false;
    if (d->ink.alpha <= 0) return true;
    Library lib = {0};
    JobData job = {.im = im, .clip = op->bounds, .outer_alpha = d->ink.alpha, .layer = layer};
    bool rect_clip = true;
    int clip_budget = 128;
    for (const Clip *c = d->clip; c; c = c->parent) {
        if (--clip_budget < 0) {
            reset(&lib.arena);
            return false;
        }
        Matrix cm = concat(op->base, c->ctm);
        if (!matrix_ok(cm)) {
            reset(&lib.arena);
            return false;
        }
        Box cb;
        if (axial(cm) && path_box(c->path, &cb)) {
            job.clip = intersect(job.clip, clip_area(cm, cb));
        } else {
            rect_clip = false;
            if (job.nclips >= MAX_CLIPS) {
                reset(&lib.arena);
                return false;
            }
            bool empty = false;
            if (!outline_path(&lib.arena, &job.clips[job.nclips], c->path, cm, c->even, 0.015, MAX_OUTLINE, &empty)) {
                reset(&lib.arena);
                return false;
            }
            if (empty) {
                reset(&lib.arena);
                return true;
            }
            index_region(&lib.arena, &job.clips[job.nclips]);
            job.clip = intersect(job.clip, job.clips[job.nclips].box);
            ++job.nclips;
        }
    }
    job.clip = intersect(job.clip, (Box){0, 0, im->w, im->h});
    if (!nonempty(job.clip)) {
        reset(&lib.arena);
        return true;
    }
    if (!layer && rect_clip && d->kind == FILL) {
        int repeated = repeat_fill(pool, im, op, job.clip);
        if (repeated) {
            reset(&lib.arena);
            return repeated > 0;
        }
    }
    Matrix world = concat(op->base, d->ink.pattern->matrix);
    job.scale = norm(world);
    if (!invert(world, &job.transform)) {
        reset(&lib.arena);
        return false;
    }
    CellMask mask = {0};
#ifndef EMIPDF_NO_TILE_CACHE
    const Program *source = d->ink.pattern;
    CellBank *bank = cell_bank(pool);
    Prepared *hit = prepared_cell(bank, source, job.transform);
    Tile cached;
    if (hit) {
        cached = (Tile){.source = source, .dx = source->dx, .dy = source->dy, .box = hit->box, .periodic = hit->cell};
        job.tile = &cached;
        mask.ready = hit->cell;
        if (hit->source != source) mask.tint = &source->first->ink.color;
    } else
#endif
    {
        int scale_visits = 16384;
        measure_tile_scale(&lib, d->ink.pattern, job.scale, &scale_visits);
        job.tile = visible_tile(&lib, d->ink.pattern, &job);
    }
    bool planar = job.tile && (mask.ready || lib.n == 1) && !job.tile->has_child &&
                  fmax(job.tile->dx, job.tile->dy) * job.scale >= .0625;
    bool empty_path = false;
    bool ok = job.tile &&
              outline(&lib.arena, &job.path, d, op->ctm, 0.015, 1.0, planar ? MAX_OUTLINE : MAX_CONTOUR, &empty_path);
    if (ok && empty_path) {
        reset(&lib.arena);
        return true;
    }
    if (ok) {
        index_region(&lib.arena, &job.path);
        job.clip = intersect(job.clip, job.path.box);
        if (!nonempty(job.clip)) {
            reset(&lib.arena);
            return true;
        }
        Matrix m = job.transform;
        double u = (fabs(m.a) + fabs(m.c)) / job.tile->dx;
        double v = (fabs(m.b) + fabs(m.d)) / job.tile->dy;
        if (lib.n > 1 && fmax(job.tile->dx, job.tile->dy) * job.scale >= .0625 &&
            (fmin(u, v) >= 64 || fmax(u, v) >= 1e8))
            ok = false;
    }
#ifndef EMIPDF_NO_TILE_CACHE
    if (ok && planar && hit) flat_phases(pool, bank, hit, &job, &lib.arena, &mask);
#endif
    int flat = ok && planar ? flat_tile(pool, &job, &lib.arena, mask) : 0;
    if (flat) {
        reset(&lib.arena);
        return flat > 0;
    }
    if (ok && mask.ready) {
        // A new aperture can be unsuitable for the sweep. The generic
        // renderer needs the full library, never the temporary header.
        int visits = 16384;
        measure_tile_scale(&lib, d->ink.pattern, job.scale, &visits);
        job.tile = visible_tile(&lib, d->ink.pattern, &job);
        ok = job.tile != NULL;
    }
    if (ok) ok = job.path.count <= MAX_CONTOUR;
    if (ok) {
#ifndef EMIPDF_NO_TILE_CACHE
        const Paint *flat_ink = layer ? NULL : narrow(&job, NULL);
        if (flat_ink && !job.nclips) {
            Draw mark = *d;
            mark.ink.pattern = NULL;
            mark.ink.color = flat_ink->ink;
            Placed at = *op;
            at.draw = &mark;
            reset(&lib.arena);
            return paint(pool, im, &at, 1, false);
        }
#else
        (void)narrow;
#endif
    }
    if (ok) {
        mark_needed(&lib, job.tile, job.scale);
#ifndef EMIPDF_NO_TILE_CACHE
        int fast = layer ? 0 : pyramid_fill(pool, &job, &lib);
        if (fast) {
            reset(&lib.arena);
            return fast > 0;
        }
#endif
        ok = prepare_library(pool, &lib, job.tile, job.transform, job.scale);
#ifndef EMIPDF_NO_TILE_CACHE
        if (ok) {
            ok = repeat_cache(pool, &job, &lib);
            if (ok) cache_phases(pool, &job, &lib);
            if (ok && !layer) pack_period(&job, &lib.arena);
        }
        if (ok && job.stamp) ok = parallel(pool, (int)round(job.clip.y1) - (int)round(job.clip.y0), copy_period, &job);
        else
#endif
            if (ok) {
            if (!job.nclips)
                job.stencil = periodic_stencil(&lib.arena, job.clip, job.path.edges, job.path.count, job.path.even);
#ifndef EMIPDF_NO_TILE_CACHE
            if (!job.phases && !job.period) paint_whole(pool, &job, &lib);
#endif
            ok = parallel(pool, (int)ceil(job.clip.y1) - (int)floor(job.clip.y0), scan, &job);
#ifndef EMIPDF_NO_TILE_CACHE
            drop_whole(&job);
#endif
        }
    }
    reset(&lib.arena);
    return ok;
}

bool tile_fill(Pool *pool, Frame *im, const Placed *op) { return draw_tile(pool, im, op, NULL); }

// Integrate only blends affine in the source colour and alpha. Overlay
// selects its branch from the backdrop. Against a transparent backdrop
// every blend mode reduces to the source alone.
const Placed *repeat_source(Arena *arena, Placed op, Blend mode, bool empty)
{
    const Draw *d = op.draw;
    if ((d->kind != FILL && d->kind != STROKE) || d->ink.pattern->rich || d->ink.pattern->shading.kind) return NULL;
    if (!empty && mode != NORMAL && mode != MULTIPLY && mode != SCREEN && mode != OVERLAY && mode != EXCLUSION)
        return NULL;
    Placed *p = take(arena, 1, sizeof *p);
    if (p) *p = op;
    return p;
}

// A blend on an isolated page must see its true backdrop, including
// transparent areas outside earlier paints. Keep the pattern's own alpha
// through the same winding and footprint integrals as an ordinary fill.
BlendPixel *repeat_layer(Pool *pool, Placed op, int x, int y, int w, int h)
{
    if (w <= 0 || h <= 0 || (size_t)w * h > (1u << 24)) return NULL;
    Frame window = {.w = w, .h = h};
    BlendPixel *out = mem_zero((size_t)w * h, sizeof *out);
    if (!out) return NULL;
    Matrix shift = {1, 0, 0, 1, -x, -y};
    Draw d = *op.draw;
    d.ink = (Ink){.pattern = d.ink.pattern, .alpha = 1};
    Placed at = {&d, concat(shift, op.ctm), concat(shift, op.base),
                 intersect((Box){0, 0, w, h}, mapped_box(shift, op.bounds))};
    if (draw_tile(pool, &window, &at, out)) return out;
    mem_free(out);
    return NULL;
}
