// SPDX-License-Identifier: AGPL-3.0-or-later
#include "clip.h"
#include "blend.h"
#include "dash.h"
#include "mark.h"
#include "points.h"
#include "samples.h"
#include "rect.h"
#include "sheet.h"
#include <limits.h>
#include <string.h>

// A clip may wrap an arbitrary sequence of vector paints. Keep the
// boundaries in device space until after intersection and compositing.
// The caller supplies no File*, so marks needing resource lookup stay with their respective renderers.
enum { BAND = 16, MOST_OUTLINE = 1 << 22, MOST_SIDES = 1 << 23 };  // rows, sides in one outline and in a scene

static bool covers(const Placed *op, Box window)
{
    const Draw *d = op->draw;
    Box b;
    return d->kind == FILL && plain(d->ink) && d->clip && axial(op->ctm) && path_box(d->path, &b) &&
           contains(op->bounds, window) && covers_window(mapped_box(op->ctm, b), window);
}

// General clips. Keep the actual boundary of a region, split at vertices
// and edge crossings. At each height the intervals are disjoint. Clipping
// another path, or resolving the paint order, uses the same sweep.
typedef struct {
    double y, end, x, slope;
    int tag;
} Side;
typedef struct {
    Side *v;
    int n, cap;
} Outline;
typedef struct {
    const Side *e;
    double x;
    int saved[2];
} Crossing;
typedef struct {
    const Side *side;
    int next, count;
} Stream;
typedef struct {
    Stream input[2];
    Crossing *v;
    int n, cap;
    int64_t work;           // that it may still do
    _Atomic int64_t *more;  // where it gets more, if several of them share what may be done
} Sweep;

// A sweep can be far too much work, so that it is counted. When it is stopped, more has been done than
// was allowed for sure: LATITUDE is more than all threads together can have in hand.
enum { PORTION = 1 << 11, LATITUDE = 1 << 18 };
static bool spend(Sweep *s, int64_t work)
{
    if ((s->work -= work) >= 0) return true;
    if (!s->more) return false;
    const int64_t portion = PORTION - s->work;
    s->work = PORTION;
    return atomic_fetch_sub(s->more, portion) > -LATITUDE;
}

static bool push_side(Outline *p, Side edge)
{
    if (p->n == p->cap) {
        if (p->cap >= MOST_OUTLINE) return false;
        int cap = p->cap ? p->cap * 2 : 16;
        Side *v = mem_resize(p->v, (size_t)cap, sizeof *v);
        if (!v) return false;
        p->cap = cap;
        p->v = v;
    }
    p->v[p->n++] = edge;
    return true;
}

static int by_y(const void *p, const void *q)
{
    const Side *a = p, *b = q;
    return (a->y > b->y) - (a->y < b->y);
}

// In order of height. Those of an outline are spread evenly enough: each goes right to its
// place, or close to it. If too many of them are far from it, qsort() does the work.
static void order_by_y(Side *v, int n)
{
    enum { FEW = 32 };
    double lo = INFINITY, hi = -INFINITY;
    int behind = 0;
    for (int i = 0; i < n; ++i) {
        behind += v[i].y < hi;
        lo = fmin(lo, v[i].y);
        hi = fmax(hi, v[i].y);
    }
    if (!behind) return;
    // Often just the closing edge belongs at the beginning.
    const double scale = n > FEW && behind > 2 ? (n - 1) / (hi - lo) : 0;
    Side *copy = scale > 0 && isfinite(scale) ? mem_new((size_t)n, sizeof *copy) : NULL;
    int *place = copy ? mem_zero((size_t)n + 1, sizeof *place) : NULL;
    if (place) {
        memcpy(copy, v, (size_t)n * sizeof *v);
        for (int i = 0; i < n; ++i) ++place[(int)((copy[i].y - lo) * scale) + 1];
        for (int i = 1; i < n; ++i) place[i] += place[i - 1];
        for (int i = 0; i < n; ++i) v[place[(int)((copy[i].y - lo) * scale)]++] = copy[i];
    }
    int64_t steps = INT64_C(16) * n;
    for (int i = 1; i < n && steps >= 0; ++i) {
        const Side one = v[i];
        int j = i;
        for (; j && v[j - 1].y > one.y && --steps >= 0; --j) v[j] = v[j - 1];
        v[j] = one;
    }
    if (steps < 0) qsort(v, (size_t)n, sizeof *v, by_y);
    mem_free(place);
    mem_free(copy);
}

static inline double at_y(const Side *e, double y) { return e->x + (y - e->y) * e->slope; }

static inline bool later(Crossing a, Crossing b) { return a.x > b.x || (a.x == b.x && a.e->slope > b.e->slope); }

static int by_x(const void *p, const void *q)
{
    const Crossing *a = p, *b = q;
    return later(*a, *b) - later(*b, *a);
}

// Both inputs are sorted by lower ordinate. Restrict the slab so that
// the order of ALL boundaries is constant on its open interior.
static bool slab(Sweep *s, double y, double *bottom)
{
    double z = *bottom;
    int n = 0;
    for (int j = 0; j < s->n; ++j) {
        Crossing a = s->v[j];
        if (a.e->end > y) {
            if (a.e->end < z) z = a.e->end;
            if (n != j) s->v[n] = a;
            ++n;
        }
    }
    int old = n;
    for (int k = 0; k < 2; ++k) {
        Stream *r = s->input + k;
        while (r->next < r->count) {
            const Side *e = r->side + r->next;
            if (e->y > y) {
                if (e->y < z) z = e->y;
                break;
            }
            // A clip of very many sides that end above the mark takes time too.
            if (!spend(s, 1)) return false;
            ++r->next;
            if (e->end <= y) continue;
            if (e->end < z) z = e->end;
            if (n == s->cap) {
                if (n >= (1 << 18)) return false;
                int cap = n ? 2 * n : 32;
                Crossing *v = mem_resize(s->v, (size_t)cap, sizeof *v);
                if (!v) return false;
                s->v = v;
                s->cap = cap;
            }
            s->v[n++] = (Crossing){e, 0, {-1, -1}};
        }
    }
    s->n = n;
    if (!spend(s, n + 1) || !(z > y)) return false;
    Crossing *v = s->v;
    // Probe just inside the slab. This breaks ties consistently at
    // computed intersections that round back to the current ordinate.
    double probe = y + fmin((z - y) * .5, 1e-10);
    for (int i = 0; i < n; ++i) v[i].x = at_y(v[i].e, probe);
    if (n - old > 32) qsort(v, (size_t)n, sizeof *v, by_x);
    else
        for (int i = 1; i < n; ++i) {
            if (!later(v[i - 1], v[i])) continue;
            Crossing key = v[i];
            int j = i;
            do {
                v[j] = v[j - 1];
                --j;
            } while (j && later(v[j - 1], key));
            v[j] = key;
            if (!spend(s, i - j)) return false;
        }
    for (int i = 1; i < n; ++i) {
        double rate = v[i - 1].e->slope - v[i].e->slope;
        if (rate > 0) {
            double gap = v[i].x - v[i - 1].x;
            if (gap < rate * (z - probe)) {
                double cross = probe + gap / rate;
                if (cross > y && cross < z) z = cross;
            }
        }
    }
    *bottom = z;
    return true;
}

static bool save_side(Outline *out, Crossing *a, double y, double z, int tag, int k)
{
    // A vertex on some unrelated boundary must not subdivide a line
    // permanently. Only extend segments contiguous in both y and sign.
    if (a->saved[k] >= 0) {
        Side *e = out->v + a->saved[k];
        if (e->end == y && e->tag == tag) {
            e->end = z;
            return true;
        }
    }
    a->saved[k] = out->n;
    return push_side(out, (Side){y, z, at_y(a->e, y), a->e->slope, tag});
}

// Integral of the area to the RIGHT of a linear boundary. The row is
// stored in first differences. A fully covered run costs two updates,
// and only the pixels touched by an inclined edge need subdivision.
static inline void change(Pixel *dst, Pixel c, double a)
{
    dst->r += a * c.r;
    dst->g += a * c.g;
    dst->b += a * c.b;
    dst->a += a * c.a;
}

static inline void boundary(Pixel *line, int w, double x0, double x1, double h, Pixel c)
{
    double lo = x0, hi = x1;
    if (lo > hi) {
        lo = x1;
        hi = x0;
    }
    if (lo >= w) return;
    if (hi <= 0) {
        change(line, c, h);
        return;
    }
    int x = lo <= 0 ? 0 : (int)lo;
    if (lo >= 0 && hi <= x + 1) {
        double f = .5 * (lo + hi) - x;
        change(line + x, c, h * (1 - f));
        change(line + x + 1, c, h * f);
        return;
    }
    double prev = 0;
    double inv = 1 / (hi - lo);
    for (; x < w && x < hi; ++x) {
        double a = fmax(lo, x), b = fmin(hi, x + 1.);
        double now = (a - lo + (b - a) * ((x + 1.) - .5 * (a + b))) * inv;
        change(line + x, c, h * (now - prev));
        prev = now;
    }
    change(line + x, c, h * (1 - prev));
}

typedef struct {
    Delta *pixels;
    Pixel ink;
    int w, first, left;
} Sheet;

static void paint_side(const Sheet *dst, const Side *e, double y, double z, int sign)
{
    int w = dst->w;
    double x = at_y(e, y);
    Channels color;
    memcpy(&color, &dst->ink, sizeof color);
    color *= 0x1p30;
    while (y < z) {
        int row = (int)y;
        double to = fmin(row + 1., z);
        double x1 = at_y(e, to);
        Delta *line = dst->pixels + (size_t)(row - dst->first) * (w + 1);
        double lo = (x < x1 ? x : x1) - dst->left;
        double hi = (x < x1 ? x1 : x) - dst->left;
        double h = sign * (to - y);
        if (hi <= 0) line[0] += pack_delta(color * h);
        else if (lo < w) {
            if (lo >= 0 && hi < w) span(line + (int)lo, lo, hi, h, &color);
            else {
                // A side can start outside a tile. Difference the
                // cumulative integral only at visible columns.
                Delta prev = {0};
                double scale = h / (hi - lo);
                for (int i = lo <= 0 ? 0 : (int)lo; i < w && i < hi; ++i) {
                    double a = fmax(lo, i), b = fmin(hi, i + 1.);
                    double area = a - lo + (b - a) * ((i + 1.) - .5 * (a + b));
                    Delta now = pack_delta(color * (area * scale));
                    line[i] += now - prev;
                    prev = now;
                    if (hi <= i + 1) line[i + 1] += pack_delta(color * h) - prev;
                }
            }
        }
        x = x1;
        y = to;
    }
}

static bool cut(Sweep *s, const Outline *parent, const Outline *path, int rule, Outline *out, double limit,
                Outline *removed)
{
    out->n = 0;
    if (removed) removed->n = 0;
    if (!parent->n || (!path->n && !removed)) return true;
    s->n = 0;
    s->input[0] = (Stream){parent->v, 0, parent->n};
    s->input[1] = (Stream){path->v, 0, path->n};
    double y = removed ? parent->v->y : fmax(parent->v->y, path->v->y);
    while (y < limit && (s->n || (s->input[0].next < parent->n && (removed || s->input[1].next < path->n)))) {
        double z = limit;
        if (!slab(s, y, &z)) return false;
        int inside = 0, winding = 0;
        bool on = false, lost = false;
        for (int i = 0; i < s->n; ++i) {
            Crossing *a = s->v + i;
            int sign = a->e->tag;
            if (sign == 1 || sign == -1) inside += sign;
            else winding += sign / 2;
            bool next = inside && (winding & rule);
            if (on != next && !save_side(out, a, y, z, next ? 1 : -1, 0)) return false;
            if (removed) {
                bool gone = inside && !next;
                if (lost != gone && !save_side(removed, a, y, z, gone ? 1 : -1, 1)) return false;
                lost = gone;
            }
            on = next;
        }
        y = z;
    }
    return true;
}

static bool line_side(Outline *out, Point a, Point b, Box bounds)
{
    if (a.y == b.y) return true;
    int tag = 2;
    if (a.y > b.y) {
        Point tmp = a;
        a = b;
        b = tmp;
        tag = -2;
    }
    double lo = fmax(bounds.y0, a.y), hi = fmin(bounds.y1, b.y);
    if (hi <= lo) return true;
    double k = (b.x - a.x) / (b.y - a.y);
    double x = a.x + (lo - a.y) * k;
    if (!(fabs(x) < 1e16 && fabs(k) < 1e15)) return false;
    return push_side(out, (Side){lo, hi, x, k, tag});
}

// A hole can run the other way without ever reversing the winding
// of the compound fill. Test the intervals between crossings, after
// summing coincident sides (including edges walked both ways).
bool clip_orientation(const ClipEdge *edges, int count, int sign)
{
    Box box = {-INFINITY, -INFINITY, INFINITY, INFINITY};
    Outline path = {0};
    Sweep s = {.work = 16000000};
    bool ok = true;
    double end = -INFINITY, error = 0;
    for (int i = 0; ok && i < count; ++i) {
        Point p = edges[i].p, q = edges[i].q;
        ok = edges[i].weight > 0 ? line_side(&path, p, q, box) : line_side(&path, q, p, box);
        end = fmax(end, fmax(p.y, q.y));
    }
    if (ok && path.n) {
        order_by_y(path.v, path.n);
        s.input[0] = (Stream){path.v, 0, path.n};
        for (double y = path.v->y, z; ok && y < end; y = z) {
            z = end;
            if (!slab(&s, y, &z)) {
                ok = false;
                break;
            }
            int winding = 0;
            for (int i = 0; i < s.n; ++i) {
                winding -= s.v[i].e->tag;
                if (winding * sign >= 0) continue;
                // At a vertex the slab can be only one ulp high.
                // Bound the total area in doubt by the widths at both ends.
                if (i + 1 == s.n) {
                    ok = false;
                    break;
                }
                const Side *a = s.v[i].e, *b = s.v[i + 1].e;
                error += (z - y) * (fabs(at_y(a, y) - at_y(b, y)) + fabs(at_y(a, z) - at_y(b, z)));
                if (!(error <= 1e-8)) {
                    ok = false;
                    break;
                }
            }
            if (ok && winding) ok = false;
        }
    }
    mem_free(s.v);
    mem_free(path.v);
    return ok;
}

// A y-monotone closed contour has two sorted chains. Read them
// directly from the flattened path, checking monotonicity as we go.
static bool monotone(Outline *p, const Vertex *v, int n, Box b)
{
    int top = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i].verb == MOVE) return false;
        if (v[i].p.y < v[top].p.y) top = i;
    }
    int a = top, z = top;
    for (int i = 0; i < n; ++i) {
        if (v[a].p.y <= v[z].p.y) {
            int k = a + 1 == n ? 0 : a + 1;
            if (v[a].p.y > v[k].p.y || !line_side(p, v[a].p, v[k].p, b)) return false;
            a = k;
        } else {
            int k = z ? z - 1 : n - 1;
            if (v[z].p.y > v[k].p.y || !line_side(p, v[k].p, v[z].p, b)) return false;
            z = k;
        }
    }
    return true;
}

// A polygon can be read directly, without an intermediate copy of its
// transformed vertices. A flattened outline is already in device space.
static bool append_edges(Outline *out, Path flat, Box box, const Matrix *m)
{
    Point prev = {0}, start = {0};
    for (int i = 0; i < flat.n; ++i) {
        Vertex a = flat.v[i];
        if (m) {
            a.p = map(*m, a.p.x, a.p.y);
            if (!(fabs(a.p.x) < 1e40 && fabs(a.p.y) < 1e40)) return false;
        }
        if (!i) start = a.p;
        else if (a.verb == MOVE) {
            if (!line_side(out, prev, start, box)) return false;
            start = a.p;
        } else if (!line_side(out, prev, a.p, box)) return false;
        prev = a.p;
    }
    return line_side(out, prev, start, box);
}

static bool flat_edges(Outline *out, Builder *flat, Box box, bool fill)
{
    out->n = 0;
    if (!flat->n) return true;
    if (flat->n >= 32 && fill) {
        if (monotone(out, flat->v, flat->n, box)) return true;
        out->n = 0;
    }
    if (!append_edges(out, view_path(flat), box, NULL)) return false;
    order_by_y(out->v, out->n);
    return true;
}

// Subpaths of a compound clip must retain their direction, including
// rectangles. A reversed rectangle can cut a hole in a nonzero fill.
static bool directed_edges(Outline *out, Builder *flat, Path path, Matrix m, Box box, const Pen *pen)
{
    out->n = 0;
    if (pen) {
        if (!stroke_outline(flat, path, m, *pen, 1. / 128)) return false;
    } else if (!flatten(flat, path, m, 1. / 512)) return false;
    return flat_edges(out, flat, box, !pen);
}

static bool shape_edges(Outline *out, Builder *flat, Path path, Matrix m, Box box, const Pen *pen)
{
    out->n = 0;
    if (!matrix_ok(m)) return false;
    Box b;
    if (!pen && axial(m) && path_box(path, &b)) {
        b = intersect(mapped_box(m, b), box);
        if (!nonempty(b)) return true;
        return push_side(out, (Side){b.y0, b.y1, b.x0, 0, 2}) && push_side(out, (Side){b.y0, b.y1, b.x1, 0, -2});
    }
    return directed_edges(out, flat, path, m, box, pen);
}

typedef struct Group {
    const struct Group *parent;
    struct Group *before;  // the one that was made before
    int end;
    bool isolated, knockout;
    double alpha;
    Blend mode;
} Group;
typedef struct {
    Color start, end;
    double dx, dy, offset;
    bool extend[2];
} Linear;
typedef struct {
    Pixel color;
    const Linear *linear;
    const Group *group;
    Blend mode;
    Box box;           // around its sides
    const Side *side;  // sorted by y
    int n, op;         // the place of the mark in the run
} Material;
typedef struct {
    Sweep sweep;
    Builder flat;
    Outline raw, near, mark;
    Material *ink;
    Group *last;
    Arena arena;  // for groups, shadings and the sides of all marks
    bool composite, varying, translucent;
    int count, cap, sides, op;
    const Clip **path;
    int path_cap;
    size_t calls;
} Drawing;

// The cached leaf is valid only within a single invocation and base
// matrix. A restore to some other branch replays its unshared geometry
// from that invocation's window. No recursion on the clip list.
typedef struct {
    const Outline *root;
    const Group *group;
    const Clip *leaf;
    Outline cache, temp;
    Box bounds;
    Matrix base;
    bool curbed;  // by more than upright boxes
    int boxes;    // so many clips from the outermost to the cached leaf are upright boxes
} Scope;

// An outline with one side on its left and one on its right at every height is
// already what a sweep would make of it.
static bool two_chains(const Outline *raw, Outline *out)
{
    out->n = 0;
    if (raw->n < 2) return false;
    const Side *v = raw->v, *now[2] = {v, v + 1};
    if (v->y != v[1].y || v->tag + v[1].tag) return false;
    if (v->x > v[1].x || (v->x == v[1].x && v->slope > v[1].slope)) {
        now[0] = v + 1;
        now[1] = v;
    }
    for (int i = 0; i < 2; ++i)
        if (!push_side(out, (Side){now[i]->y, now[i]->end, now[i]->x, now[i]->slope, i ? -1 : 1})) return false;
    for (int i = 2;; ++i) {
        const double y = fmin(now[0]->end, now[1]->end), x[2] = {at_y(now[0], y), at_y(now[1], y)};
        const double slack = 1e-9 * (1 + fabs(x[0]));
        if (x[0] > x[1] + slack) return false;
        if (i == raw->n) return now[0]->end == now[1]->end;
        const Side *e = v + i;
        int k = 0;
        while (k < 2 && !(now[k]->end == y && e->tag == now[k]->tag && fabs(e->x - x[k]) <= slack)) ++k;
        if (k == 2 || e->y != y || !push_side(out, (Side){e->y, e->end, e->x, e->slope, k ? -1 : 1})) return false;
        now[k] = e;
    }
}

// What of a region matters to a mark in this box? The sides that come into it, and
// those on its left as long lines beside it. 1 if the box is all inside and 0 if it
// is all outside, -1 if that differs from place to place, -2 without memory.
static int around(const Outline *region, Box b, Outline *near)
{
    enum { LINES = 8 };
    int line[LINES], lines = 0, inside = 0;
    bool alike = true;
    near->n = 0;
    for (int i = 0; i < region->n && region->v[i].y < b.y1; ++i) {
        Side e = region->v[i];
        if (e.end <= b.y0) continue;
        const double x = at_y(&e, fmax(e.y, b.y0)), z = at_y(&e, fmin(e.end, b.y1));
        if (x >= b.x1 && z >= b.x1) continue;
        if (x > b.x0 || z > b.x0) alike = false;
        else {
            int k = 0;
            while (k < lines && !(near->v[line[k]].end == e.y && near->v[line[k]].tag == e.tag)) ++k;
            if (k < lines) {
                near->v[line[k]].end = e.end;
                continue;
            }
            if (lines < LINES) line[lines++] = near->n;
            e.x = b.x0 - 1;
            e.slope = 0;
        }
        if (!push_side(near, e)) return -2;
    }
    for (int i = 0; i < near->n && alike; ++i) {
        alike = near->v[i].y <= b.y0 && near->v[i].end >= b.y1;
        inside += near->v[i].tag;
    }
    return alike ? inside != 0 : -1;
}

static bool clipped(Drawing *d, const Outline *parent, Box b, Path path, Matrix m, bool even, const Pen *pen,
                    Outline *out)
{
    out->n = 0;
    if (!parent->n || !nonempty(b)) return true;
    if (!shape_edges(&d->raw, &d->flat, path, m, b, pen)) return false;
    Outline *raw = &d->raw;
    if (!raw->n) return true;
    Box all = {INFINITY, raw->v->y, -INFINITY, -INFINITY};
    for (int i = 0; i < raw->n; ++i) {
        const Side *e = raw->v + i;
        const double x = at_y(e, e->end);
        all = (Box){fmin(all.x0, fmin(e->x, x)), all.y0, fmax(all.x1, fmax(e->x, x)), fmax(all.y1, e->end)};
    }
    if ((d->sweep.work -= parent->n / 8) < 0) return false;
    const int inside = around(parent, all, &d->near);
    if (inside == -2) return false;
    if (!inside || (inside == 1 && two_chains(raw, out))) return true;
    return cut(&d->sweep, &d->near, raw, even ? 1 : -1, out, b.y1, NULL);
}

static bool box_clip(Drawing *d, const Outline *parent, Box b, Matrix m, Box box, Outline *out)
{
    Vertex v[4] = {
        {{box.x0, box.y0}, MOVE}, {{box.x1, box.y0}, LINE}, {{box.x1, box.y1}, LINE}, {{box.x0, box.y1}, LINE}};
    return clipped(d, parent, b, (Path){v, 4}, m, false, NULL, out);
}

// Whether there are only upright boxes around what lies in the clip that was resolved last. As everywhere, one more
// box in these takes all pixels that it touches.
static bool only_boxes(const Scope *s, const Clip *c) { return !s->curbed && (!c || s->boxes == c->depth); }

static const Outline *resolve_clip(Drawing *d, Scope *scope, const Clip *leaf)
{
    if (!leaf) return scope->root;
    if (leaf == scope->leaf) return &scope->cache;
    int n = 0;
    const Clip *c = leaf;
    while (c && c != scope->leaf) {
        if (++d->calls > 2000000) return NULL;
        if (n == d->path_cap) {
            int cap = n ? n * 2 : 32;
            const Clip **p = mem_resize(d->path, (size_t)cap, sizeof *p);
            if (!p) return NULL;
            d->path = p;
            d->path_cap = cap;
        }
        d->path[n++] = c;
        c = c->parent;
    }
    const Outline *region = c ? &scope->cache : scope->root;
    if (!c) scope->boxes = 0;
    while (n) {
        c = d->path[--n];
        const Matrix m = concat(scope->base, c->ctm);
        Box b;
        const bool whole = only_boxes(scope, c->parent) && matrix_ok(m) && axial(m) && path_box(c->path, &b);
        if (!(whole ? box_clip(d, region, scope->bounds, IDENTITY, clip_area(m, b), &scope->temp)
                    : clipped(d, region, scope->bounds, c->path, m, c->even, NULL, &scope->temp)))
            return NULL;
        scope->boxes += whole;
        Outline swap = scope->cache;
        scope->cache = scope->temp;
        scope->temp = swap;
        region = &scope->cache;
        if (!region->n) break;
    }
    scope->leaf = leaf;
    return region;
}

static void release_scope(Scope *s)
{
    mem_free(s->cache.v);
    mem_free(s->temp.v);
}

static bool record(Drawing *d, const Outline *r, Ink ink, const Group *group, const Linear *g)
{
    if (!r->n) return true;
    if (d->count == d->cap) {
        int cap = d->cap ? 2 * d->cap : 32;
        Material *p = mem_resize(d->ink, (size_t)cap, sizeof *p);
        if (!p) return false;
        d->cap = cap;
        d->ink = p;
    }
    d->sides += r->n;
    if (d->sides > MOST_SIDES) d->sweep.work = -1;
    Side *side = d->sides <= MOST_SIDES ? take(&d->arena, (size_t)r->n, sizeof *side) : NULL;
    if (!side) return false;
    memcpy(side, r->v, (size_t)r->n * sizeof *side);
    Box b = {INFINITY, side->y, -INFINITY, -INFINITY};
    for (Side *e = side; e < side + r->n; ++e) {
        const double x = at_y(e, e->end);
        e->tag = 2;  // wherever such an outline is cut out of another one, it is inside between two of them
        b = (Box){fmin(b.x0, fmin(e->x, x)), b.y0, fmax(b.x1, fmax(e->x, x)), fmax(b.y1, e->end)};
    }
    const Color c = ink.color;
    const double alpha = ink.alpha;
    const Pixel color = {c.r * alpha, c.g * alpha, c.b * alpha, alpha};
    if (g) d->varying = true;
    if (alpha != 1) d->translucent = true;
    if (g || group || ink.mode != NORMAL) d->composite = true;
    d->ink[d->count++] = (Material){color, g, group, ink.mode, b, side, r->n, d->op};
    return true;
}

// The clip interface has no document handle. Only inspect direct
// dictionary values, and decline resources requiring indirect lookup.
static double parameter(const Linear *g, Point p) { return g->dx * p.x + g->dy * p.y + g->offset; }

static bool linear_load(Linear *g, Matrix m, Obj dict)
{
    Matrix inv;
    Obj space = field(dict, "ColorSpace"), fn = field(dict, "Function");
    int n = name(space, "DeviceRGB") ? 3 : name(space, "DeviceGray") ? 1 : 0;
    double v[4], domain[2], from[3] = {0}, to[3] = {1, 1, 1};
    if (!n || !invert(m, &inv) || field(dict, "ShadingType").num != 2 || field(dict, "Domain").kind ||
        field(dict, "BBox").kind || !numbers(field(dict, "Coords"), v, 4) || fn.kind != DICT ||
        field(fn, "FunctionType").num != 2 || field(fn, "N").num != 1 || field(fn, "Range").kind ||
        !numbers(field(fn, "Domain"), domain, 2) || domain[0] != 0 || domain[1] != 1)
        return false;
    Obj a = field(fn, "C0"), b = field(fn, "C1");
    if (((a.kind || n == 3) && !numbers(a, from, n)) || ((b.kind || n == 3) && !numbers(b, to, n))) return false;
    if (n == 1) {
        from[1] = from[2] = from[0];
        to[1] = to[2] = to[0];
    }
    for (int i = 0; i < 3; ++i)
        if (!(from[i] >= 0 && from[i] <= 1 && to[i] >= 0 && to[i] <= 1)) return false;
    Obj extend = field(dict, "Extend");
    for (int i = 0; i < 2; ++i) {
        Obj value = extend.kind == ARRAY ? item(extend, i) : (Obj){0};
        g->extend[i] = word(value, "true");
        if (extend.kind && !g->extend[i] && !word(value, "false")) return false;
    }
    double dx = v[2] - v[0], dy = v[3] - v[1], denom = dx * dx + dy * dy;
    if (!(denom > 1e-24 && denom < 1e32)) return false;
    g->dx = (inv.a * dx + inv.b * dy) / denom;
    g->dy = (inv.c * dx + inv.d * dy) / denom;
    g->offset = ((inv.e - v[0]) * dx + (inv.f - v[1]) * dy) / denom;
    g->start = (Color){from[0], from[1], from[2]};
    g->end = (Color){to[0], to[1], to[2]};
    return fabs(g->dx) < 1e10 && fabs(g->dy) < 1e10 && fabs(g->offset) < 1e12;
}

// Clip a convex polygon by one end of the shading. Each pass adds at
// most one vertex. This leaves an affine color on every resulting piece.
static int trim(const Linear *g, const Point *p, int n, Point *q, int end, int dir)
{
    if (!n) return 0;
    int m = 0;
    Point prev = p[n - 1];
    double a = dir * (parameter(g, prev) - end);
    for (int i = 0; i < n; ++i) {
        double b = dir * (parameter(g, p[i]) - end);
        if ((a < 0 && b > 0) || (a > 0 && b < 0)) {
            double t = a / (a - b);
            q[m++] = (Point){prev.x + t * (p[i].x - prev.x), prev.y + t * (p[i].y - prev.y)};
        }
        if (b >= 0) q[m++] = p[i];
        prev = p[i];
        a = b;
    }
    return m;
}

static bool shading(Drawing *d, const Scope *s, const Outline *r, const Draw *op, Matrix m)
{
    Linear *g = take(&d->arena, 1, sizeof *g);
    if (!g || !linear_load(g, m, op->resource) || op->ink.mode != NORMAL) return false;
    Box b = s->bounds;
    Point rect[4] = {{b.x0, b.y0}, {b.x1, b.y0}, {b.x1, b.y1}, {b.x0, b.y1}};
    double lo = INFINITY, hi = -INFINITY;
    for (int i = 0; i < 4; ++i) {
        double t = parameter(g, rect[i]);
        lo = fmin(lo, t);
        hi = fmax(hi, t);
    }
    if (lo >= 0 && hi <= 1) return record(d, r, op->ink, s->group, g);
    for (int i = 0; i < 3; ++i) {
        if (i < 2 && !g->extend[i]) continue;
        Point mid[8], pts[12];
        int n;
        if (i < 2) n = trim(g, rect, 4, pts, i, i ? 1 : -1);
        else {
            n = trim(g, rect, 4, mid, 0, 1);
            n = trim(g, mid, n, pts, 1, -1);
        }
        if (n < 3) continue;
        Vertex v[12];
        for (int j = 0; j < n; ++j) v[j] = (Vertex){pts[j], j ? LINE : MOVE};
        Ink ink = op->ink;
        ink.color = i == 0 ? g->start : g->end;
        if (!clipped(d, r, b, (Path){v, n}, IDENTITY, false, NULL, &d->mark) ||
            !record(d, &d->mark, ink, s->group, i == 2 ? g : NULL))
            return false;
    }
    return true;
}

static bool local_image(const Samples *a)
{
    if (!a || a->keyed || a->interpolate || a->w < 1 || a->h < 1 || (size_t)a->w * a->h > 16384 || (a->n != 1 && a->n != 3) ||
        (a->bits != 1 && a->bits != 2 && a->bits != 4 && a->bits != 8) ||
        a->stride < (size_t)(a->w * a->n * a->bits + 7) / 8 || !a->raw.data || a->stride > a->raw.len / a->h)
        return false;
    return true;
}

// Small inline images already carry decoded samples. Turn constant
// runs of texels into transformed rectangles, so even a skewed stencil
// is intersected with the clip in precisely the same way as a fill.
static bool image_marks(Drawing *d, const Scope *s, const Outline *r, const Draw *op, Matrix m)
{
    const Samples *a = op->samples;
    if (!local_image(a)) return false;
    m = picture_place(m, s->bounds, op);
    unsigned mask = (1u << a->bits) - 1;
    for (int y = 0; y < a->h; ++y) {
        const Byte *row = a->raw.data + (size_t)y * a->stride;
        unsigned prev = 0;
        int begin = 0;
        for (int x = 0; x <= a->w; ++x) {
            unsigned sample = 0;
            if (x < a->w)
                for (int j = 0; j < a->n; ++j) {
                    int bit = (x * a->n + j) * a->bits;
                    unsigned v = (row[bit / 8] >> (8 - a->bits - bit % 8)) & mask;
                    sample |= v << (8 * j);
                }
            if (x && x < a->w && sample == prev) continue;
            if (x && (!a->stencil || prev == a->decode[0])) {
                Ink ink = op->ink;
                if (!a->stencil) {
                    double c[3];
                    for (int j = 0; j < a->n; ++j) {
                        double u = a->decode[2 * j], v = a->decode[2 * j + 1];
                        double f = ((prev >> (8 * j)) & mask) / (double)mask;
                        c[j] = fmax(0, fmin(1, u + (v - u) * f));
                    }
                    ink.color = a->n == 1 ? (Color){c[0], c[0], c[0]} : (Color){c[0], c[1], c[2]};
                }
                Box b = {(double)begin / a->w, 1 - (y + 1.) / a->h, (double)x / a->w, 1 - (double)y / a->h};
                if (!box_clip(d, r, s->bounds, m, b, &d->mark) || !record(d, &d->mark, ink, s->group, NULL))
                    return false;
            }
            prev = sample;
            begin = x;
        }
    }
    return true;
}

static bool add_mark(Drawing *d, Scope *scope, const Draw *op, Matrix m, int depth)
{
    if (++d->calls > 2000000 || !matrix_ok(m) || op->ink.pattern || op->ink.mask) return false;
    // The top-level compositor supplies an opaque backdrop for modes
    // routed here. Blending inside an ordinary form may need page alpha
    // that isn't available from the RGB frame.
    if (depth && op->ink.mode != NORMAL && !scope->group) return false;
    const Outline *r = resolve_clip(d, scope, op->clip);
    if (!r) return false;
    if (!r->n) return true;
    if (op->kind == FORM) {
        const Program *p = op->child;
        if (depth >= 48 || !p || !p->complete) return false;
        if (!p->group && (!plain(op->ink) || op->stroke_alpha != 1)) return false;
        const Matrix base = concat(m, p->matrix);
        const bool whole = only_boxes(scope, op->clip) && matrix_ok(base) && axial(base);
        Outline window = {0};
        Scope child = {.root = p->glyph ? r : &window,
                       .base = base,
                       .bounds = scope->bounds,
                       .group = scope->group,
                       .curbed = !whole || p->glyph};
        Group *group = NULL;
        if (p->group) {
            group = take(&d->arena, 1, sizeof *group);
            if (!group) return false;
            *group = (Group){scope->group, d->last, 0, p->isolated, p->knockout, op->ink.alpha, op->ink.mode};
            d->last = group;
            child.group = group;
        }
        bool ok = matrix_ok(base) && (p->glyph || box_clip(d, r, child.bounds, whole ? IDENTITY : base,
                                                           whole ? clip_area(base, p->box) : p->box, &window));
        for (const Draw *o = p->first; ok && child.root->n && o; o = o->next)
            ok = add_mark(d, &child, o, concat(base, o->ctm), depth + 1);
        if (group) group->end = d->count;
        release_scope(&child);
        mem_free(window.v);
        return ok;
    }
    if (op->kind == IMAGE) return image_marks(d, scope, r, op, m);
    if (op->kind == SHADING) return shading(d, scope, r, op, m);
    if (op->kind != FILL && op->kind != STROKE) return false;
    double alpha = op->ink.alpha;
    if (!alpha && !scope->group) return true;
    const Pen *pen = op->kind == STROKE ? &op->pen : NULL;
    Box b;
    if (pen || !axial(m) || !path_box(op->path, &b) || !contains(mapped_box(m, b), scope->bounds)) {
        if (!clipped(d, r, scope->bounds, op->path, m, op->even, pen, &d->mark)) return false;
        r = &d->mark;
    }
    return record(d, r, op->ink, scope->group, NULL);
}

// ---- What can be seen ----
// The page in small tiles. An opaque mark that covers one of them hides what lies below it there.
enum { TILES = 64 };
typedef struct {
    int w, h, tile, bands;      // of the page, of a tile, and rows of tiles
    _Atomic int (*top)[TILES];  // the highest mark that covers each tile
    int (*known)[TILES];        // the same for the marks of earlier rounds
} Cover;

static bool cover_new(Cover *c, const Frame *im)
{
    *c = (Cover){im->w, im->h, (im->w + TILES - 1) / TILES, (im->h + BAND - 1) / BAND, NULL, NULL};
    c->top = mem_zero((size_t)c->bands, sizeof *c->top);
    c->known = mem_new((size_t)c->bands, sizeof *c->known);
    return c->top && c->known;
}

static void cover_known(Cover *c)
{
    for (int y = 0; y < c->bands; ++y)
        for (int x = 0; x < TILES; ++x) c->known[y][x] = atomic_load(c->top[y] + x);
}

// Tiles from one on, those that have a part between two places, and those behind a place
static inline uint64_t tiles_from(int k) { return k <= 0 ? UINT64_MAX : k < TILES ? UINT64_MAX << k : 0; }

// The edges of the page are no part of a tile, even if they are rounded.
static inline double in_tiles(const Cover *c, double x)
{ return x <= 1e-9 ? -1 : x >= c->w - 1e-9 ? TILES : x / c->tile; }

static inline uint64_t tiles_between(const Cover *c, double x, double z)
{ return tiles_from((int)floor(in_tiles(c, x))) & ~tiles_from((int)floor(in_tiles(c, z)) + 1); }

static inline uint64_t tiles_behind(const Cover *c, double x) { return tiles_from((int)ceil(in_tiles(c, x))); }

// Sides begin and end at some height. Between them, two by two, the outline is level.
static uint64_t level_tiles(const Cover *c, double *x, int n)
{
    uint64_t all = 0;
    for (int i = 1; i < n; ++i)
        for (int j = i; j && x[j - 1] > x[j]; --j) {
            const double t = x[j];
            x[j] = x[j - 1];
            x[j - 1] = t;
        }
    for (int i = 0; i < n; i += 2) all |= tiles_between(c, x[i], i + 1 < n ? x[i + 1] : INFINITY);
    return all;
}

// A mark covers a tile on its inner side that no part of its outline comes into.
static void cover_tiles(Cover *c, const Material *m)
{
    enum { LIVE = 32 };
    const Side *const end = m->side + m->n, *next = m->side, *live[LIVE];
    double at[2 * LIVE], y = fmax(m->box.y0, 0);
    int count = 0, band = (int)y / BAND;
    uint64_t inside = 0, touched = 0;
    while (y < c->h && (count || next < end)) {
        int changes = 0, kept = 0;
        for (int i = 0; i < count; ++i) {
            if (live[i]->end > y) live[kept++] = live[i];
            else at[changes++] = at_y(live[i], live[i]->end);
        }
        count = kept;
        for (; next < end && next->y <= y; ++next) {
            if (next->end <= y) continue;
            if (count == LIVE) return;
            live[count++] = next;
            at[changes++] = next->x;
        }
        if (y > band * BAND) touched |= level_tiles(c, at, changes);
        else
            for (int i = 0; i < count; ++i) inside ^= tiles_behind(c, at_y(live[i], y));
        const double limit = fmin((band + 1) * BAND, c->h);
        double z = next < end ? fmin(limit, next->y) : limit;
        for (int i = 0; i < count; ++i) z = fmin(z, live[i]->end);
        for (int i = 0; i < count; ++i) {
            const double a = at_y(live[i], y), b = at_y(live[i], z);
            touched |= tiles_between(c, fmin(a, b), fmax(a, b));
        }
        y = z;
        if (y < limit) continue;
        for (uint64_t all = inside & ~touched; all; all &= all - 1) {
            _Atomic int *top = c->top[band] + __builtin_ctzll(all);
            int old = atomic_load(top);
            while (old < m->op && !atomic_compare_exchange_weak(top, &old, m->op)) {}
        }
        inside = touched = 0;
        ++band;
    }
}

static void cover_marks(Cover *c, const Drawing *d)
{
    for (int k = 0; c->top && k < d->count; ++k) {
        const Material *m = d->ink + k;
        if (m->color.a == 1 && !m->group && m->mode == NORMAL && m->box.x1 - m->box.x0 >= c->tile &&
            m->box.y1 - m->box.y0 >= BAND)
            cover_tiles(c, m);
    }
}

// Whether nothing of a mark can be seen below those that are known.
static bool hidden(const Cover *c, const Placed *op, int k, Box clip)
{
    Box b = op->bounds;
    (void)mark_bounds(*op, &b);
    b = intersect(b, clip);
    if (!nonempty(b) || b.x0 < 0 || b.y0 < 0) return false;
    for (int y = (int)b.y0 / BAND; y < c->bands && y * BAND < b.y1; ++y)
        for (int x = (int)b.x0 / c->tile; x < TILES && x * c->tile < b.x1; ++x)
            if (c->known[y][x] <= k) return false;
    return true;
}

static bool place_marks(Drawing *d, const Cover *cover, const Placed *ops, int begin, int end)
{
    for (int i = begin; i < end;) {
        const Box b = ops[i].bounds;
        const Matrix base = ops[i].base;
        const Clip *last = NULL;
        Box clip = b;
        Side page[2] = {{b.y0, b.y1, b.x0, 0, 1}, {b.y0, b.y1, b.x1, 0, -1}};
        Outline root = {page, nonempty(b) ? 2 : 0, 2};
        Scope s = {.root = &root, .base = base, .bounds = b};
        bool ok = true;
        do {
            const Clip *own = ops[i].draw->clip;
            if (cover && own && own != last) clip = outline_box(own->path, concat(base, own->ctm));
            last = own;
            d->op = i;
            ok = (cover && hidden(cover, ops + i, i, own ? clip : b)) || add_mark(d, &s, ops[i].draw, ops[i].ctm, 0);
            ++i;
        } while (ok && i < end && !memcmp(&base, &ops[i].base, sizeof base) && !memcmp(&b, &ops[i].bounds, sizeof b));
        release_scope(&s);
        if (!ok) return false;
    }
    return true;
}

static void drop_drawing(Drawing *d)
{
    clear_path(&d->flat);
    mem_free(d->path);
    mem_free(d->raw.v);
    mem_free(d->near.v);
    mem_free(d->mark.v);
    mem_free(d->ink);
    reset(&d->arena);
    mem_free(d->sweep.v);
}

// Each mark is cut by its clips on its own. The threads take shares of them. The last ones are
// placed first, so that what they hide need not be cut. How the marks are shared out depends on
// nothing but the marks.
enum { SHARES = 256, SHARE = 1024, ROUND = 8 };  // vertices in one, and how many are placed at first
typedef struct {
    const Placed *ops;
    Cover *cover;
    int n, first[SHARES + 1];
    int from;  // the first share of this round
    Drawing part[SHARES];
    bool ok[SHARES];
    _Atomic int bad;  // the first share that failed
} Shares;

static bool place_share(void *arg, int job, int slot)
{
    (void)slot;
    Shares *s = arg;
    const int i = s->from + job;
    int bad = atomic_load(&s->bad);
    if (i > bad) return true;
    s->ok[i] = place_marks(s->part + i, s->cover, s->ops, s->first[i], s->first[i + 1]);
    if (s->ok[i]) cover_marks(s->cover, s->part + i);
    while (!s->ok[i] && i < bad && !atomic_compare_exchange_weak(&s->bad, &bad, i));
    return true;
}

// The groups and sides stay in the arenas of the shares.
static bool join_shares(Drawing *d, Shares *s)
{
    size_t marks = 0, calls = 0;
    const int64_t work = d->sweep.work;
    for (int i = 0; i < s->n; ++i) {
        const Drawing *p = s->part + i;
        d->sweep.work -= work - p->sweep.work;
        d->composite |= p->composite;
        d->varying |= p->varying;
        d->translucent |= p->translucent;
        marks += (size_t)p->count;
        calls += p->calls;
    }
    if (calls > 2000000) d->sweep.work = -1;
    if (d->sweep.work < 0) return false;
    d->ink = mem_new(marks + 1, sizeof *d->ink);
    if (!d->ink) return false;
    for (int i = 0; i < s->n; ++i) {
        const Drawing *p = s->part + i;
        for (Group *g = p->last; g; g = g->before) g->end += d->count;
        if (p->count) memcpy(d->ink + d->count, p->ink, (size_t)p->count * sizeof *p->ink);
        d->count += p->count;
    }
    return true;
}

static bool place_shares(Pool *pool, Drawing *d, Cover *cover, const Placed *ops, int count, Shares **shares)
{
    int64_t weight = 0, done = 0;
    for (int i = 0; i < count; ++i) weight += 4 + ops[i].draw->path.n;
    const int n = weight / SHARE < SHARES ? (int)(weight / SHARE) : SHARES;
    Shares *s = n > 3 && count > 3 ? mem_zero(1, sizeof *s) : NULL;
    if (!s) {
        const bool ok = place_marks(d, NULL, ops, 0, count);
        if (ok) cover_marks(cover, d);
        return ok;
    }
    *shares = s;
    s->ops = ops;
    s->cover = cover;
    for (int i = 0; i < count; ++i) {
        // The mark that reaches the next part of the weight opens a share.
        if (s->n < n && done * n >= weight * s->n) {
            s->part[s->n].sweep.work = d->sweep.work;
            s->first[s->n++] = i;
        }
        done += 4 + ops[i].draw->path.n;
    }
    s->first[s->n] = count;
    atomic_store(&s->bad, s->n);
    for (int end = s->n; end; end = s->from) {
        const int most = s->n - end > ROUND ? s->n - end : ROUND;
        s->from = end > most ? end - most : 0;
        cover_known(cover);
        if (!parallel(pool, end - s->from, place_share, s)) return false;
        for (int i = s->from; i < end; ++i) d->sides += s->part[i].sides;
        if (d->sides > MOST_SIDES) d->sweep.work = -1;
        const int bad = atomic_load(&s->bad);
        if (bad < s->n) d->sweep.work = s->part[bad].sweep.work;
        if (bad < s->n || d->sweep.work < 0) return false;
    }
    return join_shares(d, s);
}

static void drop_shares(Shares *s)
{
    for (int i = 0; s && i < s->n; ++i) drop_drawing(s->part + i);
    mem_free(s);
}

static inline Pixel over(Pixel front, Pixel back)
{
    double q = 1 - front.a;
    return (Pixel){front.r + q * back.r, front.g + q * back.g, front.b + q * back.b, front.a + q * back.a};
}

static inline Pixel difference(Pixel a, Pixel b) { return (Pixel){a.r - b.r, a.g - b.g, a.b - b.b, a.a - b.a}; }

static void apply_row(Byte *dst, const Pixel *line, int w)
{
    Pixel p = {0};
    for (int x = 0; x < w; ++x, dst += 3) {
        change(&p, line[x], 1);
        apply_pixel(dst, p);
    }
}

// At a point between boundaries, every active object has unit shape.
// Evaluate each group in order, preserving its initial backdrop for
// knockout. A group's marks occupy a contiguous range in the list.
static BlendPixel group_color(const Material *ink, const int *live, int n, int *i, const Group *group,
                              BlendPixel initial, Point pos)
{
    BlendPixel total = initial;
    float alpha = 0;
    while (*i < n && (!group || live[*i] < group->end)) {
        const Material *a = ink + live[*i];
        const Group *g = a->group;
        bool knockout = group && group->knockout;
        BlendPixel back = knockout ? initial : total, src;
        Blend mode;
        if (g == group) {
            Pixel p = a->color;
            if (a->linear) {
                const Linear *l = a->linear;
                double t = fmax(0, fmin(1, parameter(l, pos)));
                p.r = p.a * (l->start.r + t * (l->end.r - l->start.r));
                p.g = p.a * (l->start.g + t * (l->end.g - l->start.g));
                p.b = p.a * (l->start.b + t * (l->end.b - l->start.b));
            }
            src = (BlendPixel){p.r, p.g, p.b, p.a};
            mode = a->mode;
            ++*i;
        } else {
            while (g->parent != group) g = g->parent;
            BlendPixel base = g->isolated ? (BlendPixel){0} : back;
            src = group_color(ink, live, n, i, g, base, pos);
            mode = g->mode;
        }
        total = blend_over(back, src, mode);
        alpha = knockout ? src.a : src.a + (1 - src.a) * alpha;
    }
    if (!group) return total;
    // Remove the initial backdrop before applying group opacity.
    float q = group->alpha, t = 1 - alpha;
    return (BlendPixel){q * (total.r - t * initial.r), q * (total.g - t * initial.g), q * (total.b - t * initial.b),
                        q * alpha};
}

// Fraction of a unit-width column to the right of a moving side.
static inline double right_area(double a, double b, int x)
{
    if (a > b) {
        double t = a;
        a = b;
        b = t;
    }
    if (a >= x + 1) return 0;
    if (b <= x) return 1;
    if (a >= x && b <= x + 1) return x + 1 - .5 * (a + b);
    double lo = fmax(a, x), hi = fmin(b, x + 1.);
    return (lo - a + (hi - lo) * (x + 1 - .5 * (lo + hi))) / (b - a);
}

// Area and first moments in the unit square to the right of an edge
// from (a,0) to (b,1). Integrate the constant and linear widths. Their
// difference for two sides gives the centroid of the clipped pixel.
typedef struct {
    double area, x, y;
} Moments;
static Moments moments(double a, double b)
{
    bool flip = a > b;
    if (flip) {
        double t = a;
        a = b;
        b = t;
    }
    if (b <= 0) return (Moments){1, .5, .5};
    if (a >= 1) return (Moments){0};
    double lo = fmax(0, a), hi = fmin(1, b);
    double start = a < 0 ? -a / (b - a) : 0;
    double width = (b > 1 ? (1 - a) / (b - a) : 1) - start;
    double u = 1 - lo, v = 1 - hi;
    double area = start + width * .5 * (u + v);
    double x = area - .5 * (start + width * (u * u + u * v + v * v) / 3);
    double y = .5 * start * start + width * (.5 * start * (u + v) + width * (u + 2 * v) / 6);
    return (Moments){area, x, flip ? area - y : y};
}

enum { BLENDING = 4 };  // steps of a sweep take as long as blending one mark
static bool composite_interval(Sweep *s, const int *live, int n, bool varying, const Drawing *drawing, Pixel *line,
                               int w, const Side *l, const Side *r, double y, double z, const Byte *dst, int origin)
{
    double a = at_y(l, y), b = at_y(l, z), c = at_y(r, y), d = at_y(r, z);
    double left = fmax(0, fmin(a, b)), right = fmin(w, fmax(c, d));
    if (left >= right) return true;
    int x0 = (int)left, x1 = (int)ceil(right);
    if (n == 1) {
        const Material *m = drawing->ink + live[0];
        if (m->linear && !m->group && m->mode == NORMAL && m->color.a == 1) {
            int in0 = (int)ceil(fmax(0, fmax(a, b)));
            int in1 = (int)floor(fmin(w, fmin(c, d)));
            if (in0 < x0) in0 = x0;
            if (in1 > x1) in1 = x1;
            if (in1 - in0 >= 2) {
                const Linear *lin = m->linear;
                double h = z - y, ym = .5 * (y + z);
                for (int part = 0; part < 2; ++part) {
                    int lo = part ? in1 : x0, hi = part ? x1 : in0;
                    for (int x = lo; x < hi; ++x) {
                        Moments u = moments(a - x, b - x), v = moments(c - x, d - x);
                        double f = u.area - v.area;
                        if (f <= 0) continue;
                        if (!spend(s, 1)) return false;
                        Point pos = {origin + x + (u.x - v.x) / f, y + h * (u.y - v.y) / f};
                        double t = fmax(0, fmin(1, parameter(lin, pos)));
                        Pixel res = {(float)(lin->start.r + t * (lin->end.r - lin->start.r)),
                                     (float)(lin->start.g + t * (lin->end.g - lin->start.g)),
                                     (float)(lin->start.b + t * (lin->end.b - lin->start.b)), 1};
                        double area = f * h;
                        change(line + x, res, area);
                        change(line + x + 1, res, -area);
                    }
                }
                if (!spend(s, in1 - in0)) return false;
                double dr = lin->end.r - lin->start.r, dg = lin->end.g - lin->start.g, db = lin->end.b - lin->start.b;
                double base_t = lin->dy * ym + lin->offset;
                if (lin->dx == 0) {
                    double t = fmax(0, fmin(1, base_t));
                    Pixel res = {(float)(lin->start.r + t * dr), (float)(lin->start.g + t * dg),
                                 (float)(lin->start.b + t * db), 1};
                    change(line + in0, res, h);
                    change(line + in1, res, -h);
                } else {
                    double t0 = base_t + lin->dx * (origin + in0 + .5);
                    for (int x = in0; x < in1; ++x) {
                        double t = t0 + (x - in0) * lin->dx;
                        if (t < 0) t = 0;
                        else if (t > 1) t = 1;
                        Pixel res = {(float)(lin->start.r + t * dr), (float)(lin->start.g + t * dg),
                                     (float)(lin->start.b + t * db), 1};
                        change(line + x, res, h);
                        change(line + x + 1, res, -h);
                    }
                }
                return true;
            }
        }
    }
    const Byte *last = NULL;
    Pixel result = {0};
    for (int x = x0; x < right; ++x) {
        double area;
        Point pos = {0};
        if (varying) {
            Moments u = moments(a - x, b - x), v = moments(c - x, d - x);
            double f = u.area - v.area;
            if (f <= 0) continue;
            area = f * (z - y);
            pos = (Point){origin + x + (u.x - v.x) / f, y + (z - y) * (u.y - v.y) / f};
        } else {
            area = (right_area(a, b, x) - right_area(c, d, x)) * (z - y);
            if (area <= 0) continue;
        }
        const Byte *bg = dst + 3 * x;
        if (varying || !last || memcmp(last, bg, 3)) {
            if (!spend(s, BLENDING * n)) return false;
            BlendPixel base = {bg[0] / 255.f, bg[1] / 255.f, bg[2] / 255.f, 1};
            int i = 0;
            BlendPixel p = group_color(drawing->ink, live, n, &i, NULL, base, pos);
            result = (Pixel){p.r, p.g, p.b, 1};
            last = bg;
        }
        change(line + x, result, area);
        change(line + x + 1, result, -area);
    }
    return true;
}

// The topmost of the active paints that hides all below it, or -1. varying: whether one that is seen has not the same
// colour everywhere.
static int topmost_opaque(const Drawing *d, const int *live, int n, bool *varying)
{
    *varying = false;
    for (int k = n - 1; k >= 0; --k) {
        const Material *m = d->ink + live[k];
        *varying |= m->linear != NULL;
        if (!m->group && m->mode == NORMAL && m->color.a == 1) return k;
    }
    return -1;
}

// The crossing of a normalized region simply toggles its paint. Keep
// active paints in display-list order and stop at the first opaque one.
static bool compose(Sweep *s, int *live, const Drawing *d, Pixel *line, int w, double y, double z, const Byte *dst,
                    int origin)
{
    const Side edge = {.x = w};
    int n = 0, low = 0;
    Pixel old = {0};
    for (int i = 0; i < s->n; ++i) {
        const Side *e = s->v[i].e;
        int k = e->tag, j = n;
        while (j && live[j - 1] > k) --j;
        if (!spend(s, n - j)) return false;
        const bool ends = j && live[j - 1] == k;
        if (ends) {
            memmove(live + j - 1, live + j, (size_t)(n - j) * sizeof(int));
            --n;
        } else {
            memmove(live + j + 1, live + j, (size_t)(n - j) * sizeof(int));
            live[j] = k;
            ++n;
        }
        Pixel c = {0};
        if (d->composite) {
            // Nothing of it is seen.
            if (old.a == 1 && j <= low) {
                low += ends ? -1 : 1;
                continue;
            }
            bool varying;
            low = topmost_opaque(d, live, n, &varying);
            const int first = low < 0 ? 0 : low;
            if (!spend(s, BLENDING * (n - first))) return false;
            if (low >= 0 && !varying) {
                int at = 0;
                const BlendPixel p = group_color(d->ink, live + low, n - low, &at, NULL, (BlendPixel){0}, (Point){0});
                c = (Pixel){p.r, p.g, p.b, 1};
            } else if (n && !composite_interval(s, live + first, n - first, varying, d, line, w, e,
                                                i + 1 < s->n ? s->v[i + 1].e : &edge, y, z, dst, origin))
                return false;
        } else if (n) {
            c = d->ink[live[n - 1]].color;
            for (int a = n - 2; a >= 0 && c.a < 1; --a) {
                if (!spend(s, 1)) return false;
                c = over(c, d->ink[live[a]].color);
            }
        }
        if (c.r != old.r || c.g != old.g || c.b != old.b || c.a != old.a) {
            boundary(line, w, at_y(e, y), at_y(e, z), z - y, difference(c, old));
            old = c;
        }
    }
    return true;
}

// With opaque sources only the last active paint contributes. Each
// level of this index marks the nonempty 64-bit words on the level
// below it. An entering or leaving span toggles one bit.
typedef struct {
    uint64_t *bits, *group;
    uint64_t top;
} ActiveSet;

static bool indexed(const Drawing *d) { return !d->composite && !d->translucent && d->count <= 1 << 18; }

static inline int highest(uint64_t a) { return 63 - __builtin_clzll(a); }

static void opaque_row(const Sweep *s, ActiveSet *set, const Drawing *d, Pixel *line, int w, double y, double z)
{
    int owner = -1;
    Pixel old = {0};
    for (int i = 0; i < s->n; ++i) {
        const Side *e = s->v[i].e;
        int k = e->tag, a = k >> 6, b = a >> 6;
        uint64_t old_bits = set->bits[a];
        set->bits[a] ^= UINT64_C(1) << (k & 63);
        if (!old_bits || !set->bits[a]) {
            uint64_t prev = set->group[b];
            set->group[b] ^= UINT64_C(1) << (a & 63);
            if (!prev || !set->group[b]) set->top ^= UINT64_C(1) << b;
        }
        if (k < owner) continue;
        if (k > owner) owner = k;
        else if (!set->top) owner = -1;
        else {
            int g = highest(set->top);
            int j = (g << 6) + highest(set->group[g]);
            owner = (j << 6) + highest(set->bits[j]);
        }
        Pixel c = owner < 0 ? (Pixel){0} : d->ink[owner].color;
        boundary(line, w, at_y(e, y), at_y(e, z), z - y, difference(c, old));
        old = c;
    }
    // Some go on beyond the last column.
    while (set->top) {
        const int g = highest(set->top), j = (g << 6) + highest(set->group[g]);
        set->bits[j] = 0;
        set->group[g] ^= UINT64_C(1) << (j & 63);
        if (!set->group[g]) set->top ^= UINT64_C(1) << g;
    }
}

// A scene is swept tile by tile: BAND rows, and the columns next to each other in which there are marks, or some
// of them if there are many sides.
enum { MANY = 256, MOST = 1 << 19 };  // sides in a band
enum { SPAN = 16 };                   // columns
typedef struct Strip Strip;
typedef struct {
    const Drawing *d;
    const Cover *cover;
    Frame *im;
    int first_band;
    _Atomic int64_t *left;  // of the work, if that is only to be measured in one row of each tile
    Strip *strips;          // one for each thread
} Raster;

// Whether something of a mark can be seen in some columns of a band
static bool seen(const Cover *c, int band, const Material *m, double left, double right)
{
    left = fmax(left, m->box.x0);
    right = fmin(right, m->box.x1);
    if (!c->top || left >= right) return left < right;
    for (int i = (int)left / c->tile; i * c->tile < right; ++i)
        if (atomic_load_explicit(c->top[band] + i, memory_order_relaxed) <= m->op) return true;
    return false;
}

typedef struct {
    int mark, first, n;
} Run;

struct Strip {
    Sweep sweep;
    Run *run;             // the marks that can be seen in a band, and one more
    Byte *used;           // by them: SPAN columns each
    Outline sides, part;  // of these marks, and those for some columns
    double *ends;         // of sides to the left of these
    int room;
    ActiveSet set;
    int *live;
    Pixel *line;
};

static int by_size(const void *p, const void *q)
{
    const double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}

// Takes the sides of one mark for a tile. Those to the right of it do not count. Of those to the left only one thing
// does: at which heights the mark is inside there, which is where their number is odd. They are replaced by as few as
// tell this, as the tiles come from the left to the right.
static bool take_sides(Strip *s, Run *a, Box tile)
{
    Side *v = s->sides.v + a->first;
    double *y = s->ends;
    int n = 0, ends = 0;
    for (int i = 0; i < a->n; ++i) {
        Side e = v[i];
        const double top = fmax(e.y, tile.y0), low = fmin(e.end, tile.y1), x0 = at_y(&e, top), x1 = at_y(&e, low);
        if (fmax(x0, x1) <= tile.x0) {
            y[ends++] = top;
            y[ends++] = low;
            continue;
        }
        v[n++] = e;
        if (fmin(x0, x1) >= tile.x1) continue;
        e.x -= tile.x0;
        e.tag = a->mark;
        if (!push_side(&s->part, e)) return false;
    }
    qsort(y, (size_t)ends, sizeof *y, by_size);
    int odd = 0;
    for (int i = 0; i < ends; ++i) {
        if (odd && y[odd - 1] == y[i]) --odd;
        else y[odd++] = y[i];
    }
    for (int i = 0; i + 1 < odd; i += 2) {
        v[n++] = (Side){y[i], y[i + 1], -INFINITY, 0, 0};
        if (!push_side(&s->part, (Side){y[i], y[i + 1], 0, 0, a->mark})) return false;
    }
    a->n = n;
    return true;
}

// Marks can be far smaller than a tile. Leaves only the row that is the most work for a sweep, which grows with
// the sides in a row and with the ends of sides, and returns how many rows like it the tile is worth.
static double busiest_row(const Outline *part, Box *tile)
{
    const int rows = (int)(tile->y1 - tile->y0);
    int change[BAND + 1] = {0}, ends[BAND] = {0}, at = 0, live = 0;
    double all = 0, most = 0;
    for (const Side *e = part->v; e < part->v + part->n; ++e) {
        const int a = (int)fmax(e->y - tile->y0, 0), b = (int)fmin(ceil(e->end - tile->y0), rows) - 1;
        ++change[a];
        --change[b + 1];
        ends[b] += e->end < tile->y1;
    }
    for (int k = 0; k < rows; ++k) {
        const double work = (double)(live += change[k]) * (ends[k] + 1);
        all += work;
        if (work <= most) continue;
        most = work;
        at = k;
    }
    tile->y0 += at;
    tile->y1 = tile->y0 + 1;
    return all / most;
}

static bool sweep_tile(const Raster *r, Strip *s, Box tile)
{
    const Drawing *d = r->d;
    const int x = (int)tile.x0, width = (int)tile.x1 - x;
    order_by_y(s->part.v, s->part.n);
    s->sweep.n = 0;
    s->sweep.input[0] = (Stream){s->part.v, 0, s->part.n};
    const double times = r->left ? busiest_row(&s->part, &tile) : 1;
    const int64_t most = r->left ? (int64_t)(atomic_load(r->left) / times) : 0;
    if (r->left) s->sweep.work = most;
    for (int row = (int)tile.y0; row < tile.y1; ++row) {
        Byte *dst = r->im->data + ((size_t)row * r->im->w + x) * 3;
        memset(s->line, 0, ((size_t)width + 1) * sizeof *s->line);
        for (double y = row; y < row + 1;) {
            double z = row + 1;
            if (!slab(&s->sweep, y, &z) ||
                (s->live && !compose(&s->sweep, s->live, d, s->line, width, y, z, dst, x)))
                return false;
            if (!s->live) opaque_row(&s->sweep, &s->set, d, s->line, width, y, z);
            y = z;
        }
        if (!r->left) apply_row(dst, s->line, width);
    }
    return !r->left || atomic_fetch_sub(r->left, (int64_t)((most - s->sweep.work) * times)) >= 0;
}

static bool strip_new(Strip *s, const Drawing *d, int width)
{
    s->run = mem_new((size_t)d->count + 1, sizeof *s->run);
    s->used = mem_new((size_t)width / SPAN + 1, sizeof *s->used);
    s->line = mem_new((size_t)width + 1, sizeof *s->line);
    if (!indexed(d)) s->live = mem_new((size_t)d->count, sizeof *s->live);
    else {
        s->set.bits = mem_zero((size_t)(d->count + 63) / 64, sizeof *s->set.bits);
        s->set.group = mem_zero((size_t)(d->count + 4095) / 4096, sizeof *s->set.group);
    }
    return s->run && s->used && s->line && (s->live || (s->set.bits && s->set.group));
}

static void strip_drop(Strip *s)
{
    mem_free(s->sweep.v);
    mem_free(s->run);
    mem_free(s->used);
    mem_free(s->sides.v);
    mem_free(s->part.v);
    mem_free(s->ends);
    mem_free(s->set.bits);
    mem_free(s->set.group);
    mem_free(s->live);
    mem_free(s->line);
}

// The marks that can be seen in a band, with their sides there. Returns from where to where they reach.
static bool strip_sides(const Raster *r, Strip *s, int y, Box *band)
{
    const Drawing *d = r->d;
    int runs = 0, longest = 0;
    double left = INFINITY, right = -INFINITY;
    s->sides.n = 0;
    memset(s->used, 0, (size_t)r->im->w / SPAN + 1);
    for (int k = 0; k < d->count; ++k) {
        const Material *m = d->ink + k;
        if (m->box.y0 >= band->y1 || m->box.y1 <= band->y0 || !seen(r->cover, y, m, 0, r->im->w)) continue;
        const int x = (int)fmax(0, m->box.x0) / SPAN, end = (int)fmin(r->im->w, m->box.x1) / SPAN;
        memset(s->used + x, 1, (size_t)(end - x + 1));
        const int before = s->sides.n;
        for (const Side *e = m->side; e < m->side + m->n && e->y < band->y1 && s->sides.n < MOST; ++e)
            if (e->end > band->y0 && !push_side(&s->sides, *e)) return false;
        if (s->sides.n == before) continue;
        s->run[runs++] = (Run){k, before, s->sides.n - before};
        longest = longest > s->sides.n - before ? longest : s->sides.n - before;
        left = fmin(left, m->box.x0);
        right = fmax(right, m->box.x1);
    }
    s->run[runs] = (Run){-1, s->sides.n, 0};
    if (s->room < longest) {
        mem_free(s->ends);
        s->ends = mem_new((size_t)longest, 2 * sizeof *s->ends);
        s->room = s->ends ? longest : 0;
        if (!s->ends) return false;
    }
    if (runs) {
        band->x0 = fmax(0, floor(left));
        band->x1 = fmin(r->im->w, ceil(right));
    }
    return s->sides.n < MOST;
}

static bool sweep_strip(const Raster *r, Strip *s, int y, Box band)
{
    const int n = s->sides.n, end = ((int)band.x1 + SPAN - 1) / SPAN;
    const int columns = n < MANY ? 1 : n / 16 < TILES ? n / 16 : TILES;
    for (int x = (int)band.x0 / SPAN, stop; x < end; x = stop) {
        const int most = (end - (int)band.x0 / SPAN - 1) / columns + 1;
        for (stop = x; stop < end && stop - x < most && s->used[stop];) ++stop;
        if (stop == x) {
            ++stop;
            continue;
        }
        const Box part = {fmax(x * SPAN, band.x0), band.y0, fmin(stop * SPAN, band.x1), band.y1};
        s->part.n = 0;
        for (Run *a = s->run; a->mark >= 0; ++a)
            if (seen(r->cover, y, r->d->ink + a->mark, part.x0, part.x1) && !take_sides(s, a, part)) return false;
        double top = band.y1, bottom = band.y0;
        for (int i = 0; i < s->part.n; ++i) {
            top = fmin(top, s->part.v[i].y);
            bottom = fmax(bottom, s->part.v[i].end);
        }
        const Box tile = {part.x0, fmax(part.y0, floor(top)), part.x1, fmin(part.y1, ceil(bottom))};
        if (s->part.n && !sweep_tile(r, s, tile)) return false;
    }
    return true;
}

static bool raster_band(void *arg, int job, int slot)
{
    const Raster *r = arg;
    const int y = r->first_band + job;
    Box band = {0, y * BAND, 0, fmin((y + 1) * BAND, r->im->h)};
    Strip *s = r->strips + slot;
    if (!s->run && !strip_new(s, r->d, r->im->w)) return false;
    s->sweep.work = INT64_MAX;
    return strip_sides(r, s, y, &band) && sweep_strip(r, s, y, band);
}

// How much work marks may be in any case: for each of them 2 us and what its box has in pixels, up to
// .2 ms. When intricate clips need much more, the ordinary painters are the faster ones.
static int64_t allowance(const Drawing *d, Box page)
{
    int64_t work = 0;
    for (int k = 0; k < d->count; ++k) {
        const Box b = intersect(d->ink[k].box, page);
        work += 200 + (nonempty(b) ? (int64_t)fmin((b.x1 - b.x0) * (b.y1 - b.y0), 19800) : 0);
    }
    return work;
}

// Returns 1, or 2 if so many marks should not take that long, which is known before anything is
// painted, or -1 without memory. A run can be more work, as this is the most exact way, as long as
// the page has some to spare. With hundreds of runs on a page a little for each would be too much.
static int raster_scene(Pool *pool, Frame *im, const Drawing *d, const Cover *cover, int64_t *spare, int64_t most)
{
    enum { SMALL = 256, LITTLE = 2048, PIXELS = 1 << 17 };  // sides
    double y0 = im->h, y1 = 0, area = 0;
    for (int k = 0; k < d->count; ++k) {
        const Box b = intersect(d->ink[k].box, (Box){0, 0, im->w, im->h});
        if (!nonempty(b)) continue;
        y0 = fmin(y0, b.y0);
        y1 = fmax(y1, b.y1);
        area += (b.x1 - b.x0) * (b.y1 - b.y0);
    }
    if (y0 >= y1) return 1;
    const int first = (int)y0 / BAND, bands = ((int)ceil(y1) - 1) / BAND + 1 - first;
    if (bands <= 2 || (d->sides < LITTLE && area < PIXELS)) pool = NULL;
    Raster r = {d, cover, im, first, NULL, mem_zero((size_t)pool_threads(pool), sizeof *r.strips)};
    int done = r.strips ? 1 : -1;
    if (done > 0 && d->sides >= SMALL) {
        const int64_t more = *spare < most ? *spare : most;
        _Atomic int64_t left = allowance(d, (Box){0, 0, im->w, im->h}) + more;
        r.left = &left;
        if (!parallel(pool, bands, raster_band, &r) || atomic_load(&left) < 0) done = 2;
        const int64_t rest = atomic_load(&left);
        if (done == 1 && rest < more) *spare -= more - rest;
        r.left = NULL;
    }
    if (done == 1 && !parallel(pool, bands, raster_band, &r)) done = -1;
    for (int i = 0; r.strips && i < pool_threads(pool); ++i) strip_drop(r.strips + i);
    mem_free(r.strips);
    return done;
}

static void swap_outlines(Outline *a, Outline *b)
{
    Outline old = *a;
    *a = *b;
    *b = old;
}

static Pixel solid(Color c) { return (Pixel){c.r, c.g, c.b, 1}; }

static void deposit(Sheet *dst, const Outline *out, Color c)
{
    dst->ink = solid(c);
    for (int i = 0; i < out->n; ++i) {
        const Side *e = out->v + i;
        paint_side(dst, e, e->y, e->end, e->tag);
    }
}

// ---- From the front ----
// When many large marks overlap, sweeping all their edges together is quadratic. Opaque ones can be taken
// off from the front instead: all that is seen of a mark is what those behind it in the list leave open.
enum { STRIP = 4 * BAND, MOST_PEELED = 1 << 22 };  // rows, pixels
typedef struct {
    const Drawing *d;
    Delta *pixels;
    int w, h;
    _Atomic int64_t left;  // of the work
} Peel;

static bool peel_strip(void *arg, int job, int slot)
{
    (void)slot;
    Peel *p = arg;
    const int top = job * STRIP, bottom = p->h - top < STRIP ? p->h : top + STRIP;
    Sheet dst = {.w = p->w, .first = top, .pixels = p->pixels + (size_t)top * (p->w + 1)};
    Outline open = {0}, visible = {0}, rest = {0};
    Sweep sweep = {.more = &p->left};
    bool ok = push_side(&open, (Side){top, bottom, 0, 0, 1}) && push_side(&open, (Side){top, bottom, p->w, 0, -1});
    for (int k = p->d->count; ok && open.n && k--;) {
        const Material *m = p->d->ink + k;
        if (m->box.y0 >= bottom || m->box.y1 <= top) continue;
        const Outline mark = {(Side *)(uintptr_t)m->side, m->n, 0};
        ok = cut(&sweep, &open, &mark, 1, &visible, bottom, &rest);
        deposit(&dst, &visible, (Color){m->color.r, m->color.g, m->color.b});
        swap_outlines(&open, &rest);
    }
    atomic_fetch_add(&p->left, sweep.work);
    mem_free(open.v);
    mem_free(rest.v);
    mem_free(visible.v);
    mem_free(sweep.v);
    return ok;
}

static bool peel(Pool *pool, Frame *im, const Drawing *d)
{
    const size_t room = (size_t)(im->w + 1) * im->h;
    if (d->composite || d->translucent || room > MOST_PEELED) return false;
    Peel p = {.d = d, .pixels = mem_zero(room, sizeof *p.pixels), .w = im->w, .h = im->h};
    p.left = SOME_WORK + allowance(d, (Box){0, 0, im->w, im->h});
    const bool ok = p.pixels && parallel(pool, (im->h - 1) / STRIP + 1, peel_strip, &p) && atomic_load(&p.left) >= 0;
    for (int y = 0; ok && y < im->h; ++y)
        apply_deltas(im->data + (size_t)y * im->w * 3, p.pixels + (size_t)y * (im->w + 1), im->w);
    mem_free(p.pixels);
    return ok;
}

// Clips in each other share what they cut: of the open area what lies in a clip is taken aside while its marks are
// painted, and the rest waits outside.
enum { ROWS = 256, MOST_LEVELS = 16, MOST_KEPT = 1 << 20 };  // sides that wait outside
typedef struct {
    const Clip *clip;
    Outline outside;
    bool box;  // upright, as all around it
} Level;
typedef struct {
    Sheet dst;
    Sweep sweep;
    Builder flat;
    Box strip;
    Outline open, raw, part, rest;
    Level level[MOST_LEVELS + 1];  // the first one is around all clips
    int depth, kept;
} Front;

// What of the open area lies in an outline becomes the part, and what does not the rest.
static bool divide(Front *f, Path path, Matrix m, bool even, const Pen *pen)
{
    return spend(&f->sweep, path.n) && shape_edges(&f->raw, &f->flat, path, m, f->strip, pen) &&
           spend(&f->sweep, f->raw.n) &&
           cut(&f->sweep, &f->open, &f->raw, even ? 1 : -1, &f->part, f->strip.y1, &f->rest);
}

static bool enter_clip(Front *f, Matrix base, const Clip *c)
{
    if (c == f->level[f->depth].clip) return true;
    if (!enter_clip(f, base, c->parent)) return false;
    Matrix m = concat(base, c->ctm);
    Path path = c->path;
    Box b;
    Vertex v[4];
    const bool box = f->level[f->depth].box && matrix_ok(m) && axial(m) && path_box(path, &b);
    if (box) {
        b = clip_area(m, b);
        const double x[] = {b.x0, b.x1, b.x1, b.x0}, y[] = {b.y0, b.y0, b.y1, b.y1};
        for (int i = 0; i < 4; ++i) v[i] = (Vertex){{x[i], y[i]}, i ? LINE : MOVE};
        path = (Path){v, 4};
        m = IDENTITY;
    }
    Level *l = f->level + ++f->depth;
    l->clip = c;
    l->box = box;
    l->outside.n = 0;
    if (!f->open.n) return true;
    if (!divide(f, path, m, c->even, NULL) || (f->kept += f->rest.n) > MOST_KEPT) return false;
    swap_outlines(&f->open, &f->part);
    swap_outlines(&l->outside, &f->rest);
    return true;
}

static bool leave_clip(Front *f)
{
    Outline *in = &f->open, *out = &f->level[f->depth--].outside, *all = &f->rest;
    f->kept -= out->n;
    if (!in->n) swap_outlines(in, out);
    if (!out->n) return true;
    all->n = 0;
    bool ok = true;
    for (int i = 0, k = 0; ok && (i < in->n || k < out->n);)
        ok = push_side(all, k == out->n || (i < in->n && in->v[i].y <= out->v[k].y) ? in->v[i++] : out->v[k++]);
    out->n = 0;
    swap_outlines(in, all);
    return ok;
}

typedef struct {
    const Placed *ops;
    int count;
    Box box;  // around all of them, in whole pixels
    Delta *pixels;
    int w;
    const Pool *pool;
    _Atomic int64_t left;  // of the work
} Fronts;

static bool front_strip(void *arg, int job, int slot)
{
    (void)slot;
    Fronts *p = arg;
    const int row = job * ROWS;
    const double top = p->box.y0 + row, bottom = fmin(p->box.y1, top + ROWS);
    Front f = {.sweep = {.more = &p->left}};
    f.strip = intersect(p->ops->bounds, (Box){p->box.x0, top, p->box.x1, bottom});
    if (!nonempty(f.strip)) return true;
    f.level[0].box = true;
    f.dst = (Sheet){.w = p->w, .first = (int)top, .pixels = p->pixels + (size_t)row * (p->w + 1)};
    const Box s = f.strip;
    bool ok = push_side(&f.open, (Side){s.y0, s.y1, s.x0, 0, 1}) && push_side(&f.open, (Side){s.y0, s.y1, s.x1, 0, -1});
    for (int i = p->count; ok && i-- && (f.open.n || f.depth);) {
        const Placed *op = p->ops + i;
        const Draw *d = op->draw;
        ok = i % 64 || !pool_weary(p->pool);
        const Clip *common = clip_common(f.level[f.depth].clip, d->clip);
        while (ok && f.level[f.depth].clip != common) ok = leave_clip(&f);
        ok = ok && enter_clip(&f, op->base, d->clip);
        if (!ok || !f.open.n) continue;
        const Color c = d->ink.color;
        if (covers(op, s)) {
            deposit(&f.dst, &f.open, c);
            f.open.n = 0;
            continue;
        }
        ok = divide(&f, d->path, op->ctm, d->even, d->kind == STROKE ? &d->pen : NULL);
        deposit(&f.dst, &f.part, c);
        swap_outlines(&f.open, &f.rest);
    }
    if (ok) atomic_fetch_add(&p->left, f.sweep.work);
    else atomic_store(&p->left, INT64_MIN / 2);
    clear_path(&f.flat);
    mem_free(f.sweep.v);
    mem_free(f.open.v);
    mem_free(f.raw.v);
    mem_free(f.part.v);
    mem_free(f.rest.v);
    for (int i = 0; i <= MOST_LEVELS; ++i) mem_free(f.level[i].outside.v);
    return ok;
}

// What a clip lets through, about. A ring in the box of the one before it is a hole, or it adds nothing.
static double clip_size(const Clip *c, Matrix m)
{
    const Path path = c->path;
    double area = 0, twice = 0, around = 0;
    Point start = {0}, last = {0};
    Box box = {0}, ring = {0};
    for (int i = 0; i <= path.n; ++i) {
        const bool ends = i == path.n || path.v[i].verb == MOVE;
        const Point p = i < path.n ? map(m, path.v[i].p.x, path.v[i].p.y) : start, q = ends ? start : p;
        twice += last.x * q.y - last.y * q.x;
        if (ends) {
            if (!nonempty(ring) || !contains(box, ring)) {
                area += fabs(twice);
                around = twice;
                box = ring;
            } else if (c->even || (twice > 0) != (around > 0)) area -= fabs(twice);
            twice = 0;
            start = p;
            ring = (Box){p.x, p.y, p.x, p.y};
        } else ring = (Box){fmin(ring.x0, p.x), fmin(ring.y0, p.y), fmax(ring.x1, p.x), fmax(ring.y1, p.y)};
        last = p;
    }
    return fmax(area, 0) / 2;
}

static bool front_mark(const Placed *op, const Placed *first)
{
    const Draw *d = op->draw;
    return (d->kind == FILL || (d->kind == STROKE && !fine_dash(op) && !dotted_stroke(op))) && plain(d->ink) &&
           !d->ink.pattern && !d->ink.mask && (!d->clip || d->clip->depth <= MOST_LEVELS) &&
           !memcmp(&op->base, &first->base, sizeof(Matrix)) && !memcmp(&op->bounds, &first->bounds, sizeof(Box));
}

// Whether all clips that two marks have in common are upright boxes
static bool boxes_around(const Placed *a, const Placed *b)
{
    Draw common = {.clip = clip_common(a->draw->clip, b->draw->clip)};
    Placed outer = *a;
    outer.draw = &common;
    Box box;
    return rectangular_clip(&outer, &box);
}

int front_run(const Frame *im, const Placed *v, int from, int end, int *seen, Box *box)
{
    enum { TIMES = 16, SMALL = 128 };
    const Placed *ops = v + from;
    const Clip *last = NULL;
    int n = 0, within = 0;
    bool curbed = false;
    *seen = 1;
    if (rectangular_clip(ops, box)) return 0;
    for (; from + n < end && front_mark(ops + n, ops); ++n) {
        const Clip *c = ops[n].draw->clip;
        if (c != last) curbed = !rectangular_clip(ops + n, box);
        last = c;
        within += curbed;
    }
    if (n) *seen = n;
    if (n <= TIMES || 2 * within <= n || (from && !boxes_around(ops - 1, ops)) ||
        (from + n < end && !boxes_around(ops + n - 1, ops + n)))
        return 0;
    const Box page = {0, 0, im->w, im->h};
    Box all = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    double sum = 0;
    int full = 0;
    // Many marks come back to a long clip from others in it.
    struct {
        const Clip *clip;
        Box box;
        double area;
    } deep[MOST_LEVELS + 1] = {{0}}, *in = deep;
    for (int i = 0; i < n; ++i) {
        const Draw *d = ops[i].draw;
        const Clip *c = d->clip;
        if (c && (in = deep + c->depth)->clip != c) {
            const Matrix m = concat(ops->base, c->ctm);
            in->clip = c;
            in->box = intersect(page, outline_box(c->path, m));
            in->area = clip_size(c, m);
        }
        Box b = c ? in->box : page;
        if (!c && mark_bounds(ops[i], &b)) b = intersect(b, page);
        if (!nonempty(b)) continue;
        all = hull(all, b);
        if (!c || !(covers(ops + i, b) || same_outline(d, c))) continue;
        ++full;
        sum += fmin(in->area, (b.x1 - b.x0) * (b.y1 - b.y0));
    }
    *box = (Box){floor(all.x0), floor(all.y0), ceil(all.x1), ceil(all.y1)};
    // Many small ones leave open too many pieces.
    const double times = n < TIMES * SMALL ? TIMES : (double)n / SMALL;
    return 3 * full >= n && nonempty(all) && sum > times * (all.x1 - all.x0) * (all.y1 - all.y0) ? n : 0;
}

bool front_paint(Pool *pool, Frame *im, const Placed *ops, int count, Box box)
{
    const int rows = (int)(box.y1 - box.y0);
    const size_t room = (size_t)(im->w + 1) * rows;
    Fronts p = {.ops = ops, .count = count, .box = box, .w = im->w, .pool = pool};
    p.pixels = room > MOST_PEELED ? NULL : mem_zero(room, sizeof *p.pixels);
    p.left = 2000000 + INT64_C(30000) * (count < 25000 ? count : 25000);
    const bool ok = p.pixels && parallel(pool, (rows - 1) / ROWS + 1, front_strip, &p) && atomic_load(&p.left) >= 0;
    Byte *data = im->data + (size_t)box.y0 * im->w * 3;
    for (int y = 0; ok && y < rows; ++y)
        apply_deltas(data + (size_t)y * im->w * 3, p.pixels + (size_t)y * (im->w + 1), im->w);
    mem_free(p.pixels);
    return ok;
}

// An opaque sequence of overlapping parallel rectangles on the same
// clip is a piecewise constant function of one affine coordinate. Clip
// their union once. Only visible edges of the clip and transitions of
// the function contribute to the integral.
typedef struct {
    double start;
    Color ink;
} Step;

typedef struct {
    Outline shape;
    Matrix projection;
    Box box;
    const Step *steps;
    int count;
} Field;

static bool arrange_field(Field *f, Step *steps, const Placed *ops, int count)
{
    Matrix inv;
    if (!invert(ops->ctm, &inv)) return false;
    Box b;
    bool swap = false, flip = false;
    for (int i = 0; i < count; ++i) {
        const Placed *p = ops + i;
        Box r;
        if (!plain(p->draw->ink) || p->draw->kind != FILL || !path_box(p->draw->path, &r) || !nonempty(r) ||
            memcmp(&p->base, &ops->base, sizeof(Matrix)) || memcmp(&p->ctm, &ops->ctm, sizeof(Matrix)) ||
            memcmp(&p->bounds, &ops->bounds, sizeof(Box)))
            return false;
        if (!i) {
            b = r;
            continue;
        }
        if (i == 1) {
            swap = b.x0 == r.x0 && b.x1 == r.x1;
            flip = swap ? r.y0 < b.y0 : r.x0 < b.x0;
            if (swap) inv = (Matrix){inv.b, inv.a, inv.d, inv.c, inv.f, inv.e};
            if (flip) {
                inv.a = -inv.a;
                inv.c = -inv.c;
                inv.e = -inv.e;
            }
            steps[0] = (Step){swap ? (flip ? -b.y1 : b.y0) : (flip ? -b.x1 : b.x0), ops->draw->ink.color};
        }
        double x = swap ? (flip ? -r.y1 : r.y0) : (flip ? -r.x1 : r.x0);
        if (x < steps[i - 1].start) return false;
        if (swap) {
            if (r.x0 != b.x0 || r.x1 != b.x1 || r.y0 > b.y1 || r.y1 < b.y0 || (flip ? r.y0 > b.y0 : r.y1 < b.y1))
                return false;
            if (flip) b.y0 = r.y0;
            else b.y1 = r.y1;
        } else {
            if (r.y0 != b.y0 || r.y1 != b.y1 || r.x0 > b.x1 || r.x1 < b.x0 || (flip ? r.x0 > b.x0 : r.x1 < b.x1))
                return false;
            if (flip) b.x0 = r.x0;
            else b.x1 = r.x1;
        }
        steps[i] = (Step){x, p->draw->ink.color};
    }
    if (count < 2 || !matrix_ok(inv)) return false;
    f->box = b;
    f->steps = steps;
    f->projection = inv;
    f->count = count;
    return true;
}

static int field_index(const Field *f, double x)
{
    int lo = 0, hi = f->count;
    while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (x < f->steps[mid].start) hi = mid;
        else lo = mid;
    }
    return lo;
}

typedef struct {
    Sweep sweep;
    Sheet dst;
    Outline ends, hits;
} FieldWork;

// Record each intersection with an internal transition. Half-open
// intervals make a vertex crossing count once and a tangency twice.
static bool field_side(FieldWork *w, const Field *f, Point a, Point b, int sign)
{
    Matrix m = f->projection;
    double x = m.a * a.x + m.c * a.y + m.e, z = m.a * b.x + m.c * b.y + m.e;
    int k = field_index(f, x), last = field_index(f, z);
    int dir = k < last ? 1 : -1;
    Side e = {a.y, b.y, a.x, sign ? (b.x - a.x) / (b.y - a.y) : 0, sign};
    double y = a.y;
    while (k != last) {
        int step = dir == 1 ? k + 1 : k;
        double t = fmax(0, fmin(1, (f->steps[step].start - x) / (z - x)));
        Point hit = {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t};
        hit.y = fmax(y, fmin(b.y, hit.y));
        if (--w->sweep.work < 0 || !push_side(&w->hits, (Side){hit.y, 0, hit.x, 0, step})) return false;
        if (sign && hit.y > y) {
            w->dst.ink = solid(f->steps[k].ink);
            paint_side(&w->dst, &e, y, hit.y, sign);
        }
        y = hit.y;
        k += dir;
    }
    if (sign && b.y > y) {
        w->dst.ink = solid(f->steps[last].ink);
        paint_side(&w->dst, &e, y, b.y, sign);
    }
    return true;
}

static int by_transition(const void *p, const void *q)
{
    const Side *a = p, *b = q;
    if (a->tag != b->tag) return a->tag - b->tag;
    if (a->y != b->y) return a->y < b->y ? -1 : 1;
    return (a->x > b->x) - (a->x < b->x);
}

static bool paint_field(FieldWork *w, const Field *f, const Outline *shape)
{
    w->ends.n = w->hits.n = 0;
    for (int i = 0; i < shape->n; ++i) {
        const Side *e = shape->v + i;
        Point a = {e->x, e->y}, b = {at_y(e, e->end), e->end};
        if (!field_side(w, f, a, b, e->tag) || !push_side(&w->ends, (Side){a.y, 0, a.x, 0, 0}) ||
            !push_side(&w->ends, (Side){b.y, 0, b.x, 0, 0}))
            return false;
    }
    // The scanline outline omits horizontal edges. At each event
    // height pair the unmatched ends to recover those crossings too.
    if (w->ends.n) qsort(w->ends.v, (size_t)w->ends.n, sizeof(Side), by_transition);
    for (int i = 0; i < w->ends.n; i += 2) {
        const Side *p = w->ends.v + i;
        if (p[0].y != p[1].y) return false;
        if (p[0].x != p[1].x && !field_side(w, f, (Point){p[0].x, p[0].y}, (Point){p[1].x, p[1].y}, 0)) return false;
    }
    if (w->hits.n & 1) return false;
    if (w->hits.n) qsort(w->hits.v, (size_t)w->hits.n, sizeof(Side), by_transition);
    for (int i = 0; i < w->hits.n; i += 2) {
        const Side *p = w->hits.v + i;
        int k = p->tag;
        if (k != p[1].tag) return false;
        double dy = p[1].y - p[0].y;
        if (dy <= 0 || !f->projection.a) continue;
        Side e = {p[0].y, p[1].y, p[0].x, (p[1].x - p[0].x) / dy, 0};
        w->dst.ink = difference(solid(f->steps[k].ink), solid(f->steps[k - 1].ink));
        paint_side(&w->dst, &e, e.y, e.end, f->projection.a > 0 ? 1 : -1);
    }
    return true;
}

enum { FIELD_WIDTH = 64, FIELD_HEIGHT = 2 * BAND };
typedef struct {
    Field *fields;
    int count, across;
    Frame frame;
    Byte **tiles;
} Fields;

static bool field_band(void *arg, int job, int slot)
{
    (void)slot;
    Fields *all = arg;
    int w = all->frame.w, first = job * FIELD_HEIGHT, end = first + FIELD_HEIGHT;
    if (end > all->frame.h) end = all->frame.h;
    FieldWork work = {.sweep.work = 20000000, .dst = {.w = FIELD_WIDTH, .first = first}};
    Outline space = {0}, covered = {0}, spare = {0};
    bool ok = true;
    for (int x = 0; ok && x < w; x += FIELD_WIDTH) {
        int right = x + FIELD_WIDTH < w ? x + FIELD_WIDTH : w;
        bool active = false;
        for (int i = all->count - 1; ok && i >= 0; --i) {
            const Field *f = all->fields + i;
            if (f->box.y1 <= first || f->box.y0 >= end || f->box.x1 <= x || f->box.x0 >= right) continue;
            if (!active) {
                size_t cells = (size_t)(end - first) * (FIELD_WIDTH + 1);
                if (!work.dst.pixels) work.dst.pixels = mem_new(cells, sizeof(Delta));
                space.n = 0;
                if (!work.dst.pixels || !push_side(&space, (Side){first, end, x, 0, 1}) ||
                    !push_side(&space, (Side){first, end, right, 0, -1})) {
                    ok = false;
                    break;
                }
                memset(work.dst.pixels, 0, cells * sizeof(Delta));
                work.dst.left = x;
                active = true;
            }
            Outline path = f->shape;
            while (path.n && path.v->end <= first) {
                ++path.v;
                --path.n;
            }
            ok = cut(&work.sweep, &space, &path, -1, &covered, end, &spare);
            if (ok && covered.n) ok = paint_field(&work, f, &covered);
            swap_outlines(&space, &spare);
            if (!space.n) break;
        }
        // Keep only completed tiles until all workers have succeeded.
        if (ok && active) {
            int width = right - x;
            Byte *tile = mem_new((size_t)(end - first) * width, 3);
            if (!tile) {
                ok = false;
                break;
            }
            all->tiles[job * all->across + x / FIELD_WIDTH] = tile;
            for (int j = first; j < end; ++j, tile += 3 * width) {
                memcpy(tile, all->frame.data + 3 * ((size_t)j * w + x), 3 * (size_t)width);
                apply_deltas(tile, work.dst.pixels + (size_t)(j - first) * (FIELD_WIDTH + 1), width);
            }
        }
    }
    mem_free(work.dst.pixels);
    mem_free(work.sweep.v);
    mem_free(work.ends.v);
    mem_free(work.hits.v);
    mem_free(space.v);
    mem_free(covered.v);
    mem_free(spare.v);
    return ok;
}

static bool paint_fields(Pool *pool, Frame *im, const Placed *ops, int count)
{
    int w = im->w, h = im->h;
    if (count < 16 || ops->draw->clip != ops[1].draw->clip || (int64_t)(w + 1) * h > (1 << 22)) return false;
    int n = 0;
    for (int i = 0; i < count;) {
        int j = i + 1;
        while (j < count && ops[j].draw->clip == ops[i].draw->clip) ++j;
        if (j - i < 2) return false;
        ++n;
        i = j;
    }
    Fields all = {.fields = mem_zero((size_t)n, sizeof(Field)), .count = n, .frame = *im};
    Step *steps = mem_new((size_t)count, sizeof *steps);
    Drawing d = {.sweep.work = 50000000};
    bool ok = all.fields && steps;
    for (int i = 0, j = 0; ok && i < n; ++i) {
        int first = j++;
        while (j < count && ops[j].draw->clip == ops[first].draw->clip) ++j;
        ok = arrange_field(all.fields + i, steps + first, ops + first, j - first);
    }
    for (int i = 0, j = 0; ok && i < n; ++i) {
        Field *f = all.fields + i;
        const Placed *op = ops + j;
        Box b = op->bounds;
        Side sides[] = {{b.y0, b.y1, b.x0, 0, 1}, {b.y0, b.y1, b.x1, 0, -1}};
        Outline root = {sides, 2, 2};
        Scope scope = {.root = &root, .base = op->base, .bounds = b};
        const Outline *mask = resolve_clip(&d, &scope, op->draw->clip);
        ok = mask && box_clip(&d, mask, b, op->ctm, f->box, &f->shape);
        release_scope(&scope);
        f->box = (Box){INFINITY, INFINITY, -INFINITY, -INFINITY};
        for (int k = 0; k < f->shape.n; ++k) {
            Side *e = f->shape.v + k;
            e->tag *= 2;
            double x = at_y(e, e->end);
            f->box.x0 = fmin(f->box.x0, fmin(x, e->x));
            f->box.x1 = fmax(f->box.x1, fmax(x, e->x));
            f->box.y0 = fmin(f->box.y0, e->y);
            f->box.y1 = fmax(f->box.y1, e->end);
        }
        j += f->count;
    }
    if (ok) {
        int bands = (h + FIELD_HEIGHT - 1) / FIELD_HEIGHT;
        all.across = (w + FIELD_WIDTH - 1) / FIELD_WIDTH;
        all.tiles = mem_zero((size_t)bands * all.across, sizeof *all.tiles);
        ok = all.tiles && parallel(pool, bands, field_band, &all);
        if (all.tiles)
            for (int i = 0; i < bands * all.across; ++i) {
                Byte *tile = all.tiles[i];
                if (!tile) continue;
                int x = (i % all.across) * FIELD_WIDTH, y = (i / all.across) * FIELD_HEIGHT;
                int width = w - x < FIELD_WIDTH ? w - x : FIELD_WIDTH;
                if (ok)
                    for (int j = 0; j < FIELD_HEIGHT && y + j < h; ++j)
                        memcpy(im->data + 3 * ((size_t)(y + j) * w + x), tile + 3 * j * width, 3 * (size_t)width);
                mem_free(tile);
            }
        mem_free(all.tiles);
    }
    if (all.fields)
        for (int i = 0; i < n; ++i) mem_free(all.fields[i].shape.v);
    mem_free(all.fields);
    mem_free(steps);
    drop_drawing(&d);
    return ok;
}

// Disjoint components of one compound clip need not share a sweep.
// Link contours whose conservative control boxes touch in area. This
// includes contours inside holes. Keep the original fill rule and all
// windings within each connected component.
typedef struct {
    Path path;
    Box box;
    int parent, next;
} Contour;

typedef struct {
    Outline shape;
    Box box;
    Color ink;
    int rule;
} SolidMark;

typedef struct {
    Frame frame;
    Matrix base;
    Box window;
    Contour *paths;
    SolidMark *marks;
    int n, count, rule;
} Islands;

static int by_left(const void *p, const void *q)
{
    const Contour *a = p, *b = q;
    return (a->box.x0 > b->box.x0) - (a->box.x0 < b->box.x0);
}

static int ancestor(Contour *v, int i)
{
    while (v[i].parent != i) {
        v[i].parent = v[v[i].parent].parent;
        i = v[i].parent;
    }
    return i;
}

static bool index_islands(Islands *s, Path path)
{
    int n = 0;
    for (int i = 0; i < path.n; ++i) n += path.v[i].verb == MOVE;
    if (n < 2 || !matrix_ok(s->base)) return false;
    Contour *v = s->paths = mem_new((size_t)n, sizeof *v);
    if (!v) return false;
    n = 0;
    for (int i = 0; i < path.n;) {
        if (path.v[i].verb != MOVE) return false;
        int first = i;
        Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
        do {
            Point p = path.v[i++].p;
            p = map(s->base, p.x, p.y);
            if (!(fabs(p.x) < 1e15 && fabs(p.y) < 1e15)) return false;
            if (p.x < b.x0) b.x0 = p.x;
            if (p.y < b.y0) b.y0 = p.y;
            if (p.x > b.x1) b.x1 = p.x;
            if (p.y > b.y1) b.y1 = p.y;
        } while (i < path.n && path.v[i].verb != MOVE);
        b = intersect(b, s->window);
        if (!nonempty(b)) continue;
        v[n++] = (Contour){{path.v + first, i - first}, b, 0, -1};
    }
    s->n = n;
    qsort(v, (size_t)n, sizeof *v, by_left);
    for (int i = 0; i < n; ++i) v[i].parent = i;
    int64_t left = 4000000;
    int groups = n;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n && v[j].box.x0 < v[i].box.x1; ++j) {
            if (--left < 0) return false;
            if (v[j].box.y0 >= v[i].box.y1 || v[i].box.y0 >= v[j].box.y1) continue;
            int a = ancestor(v, i), b = ancestor(v, j);
            if (a == b) continue;
            v[b].parent = a;
            --groups;
        }
    }
    if (groups < 2 || (int64_t)groups * s->count > 50000000) return false;
    for (int i = 0; i < n; ++i) {
        int a = ancestor(v, i);
        if (a == i) continue;
        v[i].next = v[a].next;
        v[a].next = i;
        v[a].box = hull(v[a].box, v[i].box);
    }
    return true;
}

// All active edges straddle the full height of the box and miss its
// interior. Winding is then constant, so a mark can take it all or
// can be skipped. Return -1 if an actual intersection is needed.
static int winding_box(const SolidMark *p, Box b)
{
    int winding = 0;
    for (int i = 0; i < p->shape.n; ++i) {
        const Side *e = p->shape.v + i;
        if (e->y >= b.y1) break;
        if (e->end <= b.y0) continue;
        if (e->y > b.y0 || e->end < b.y1) return -1;
        double x = at_y(e, b.y0), z = at_y(e, b.y1);
        if (x <= b.x0 && z <= b.x0) winding += e->tag / 2;
        else if (x < b.x1 || z < b.x1) return -1;
    }
    return (winding & p->rule) != 0;
}

static bool island_band(void *arg, int job, int slot)
{
    (void)slot;
    Islands *s = arg;
    Frame im = s->frame;
    int first = job * 4 * BAND, end = first + 4 * BAND;
    if (end > im.h) end = im.h;
    Box band = {0, first, im.w, end};
    Sheet dst = {.w = im.w, .first = first, .pixels = mem_zero((size_t)(end - first) * (im.w + 1), sizeof(Delta))};
    if (!dst.pixels) return false;
    Builder flat = {0};
    Sweep sweep = {.work = 20000000};
    Outline part = {0}, joined = {0}, a = {0}, z = {0}, exposed = {0};
    bool ok = true;
    for (int i = 0; ok && i < s->n; ++i) {
        const Contour *c = s->paths + i;
        if (c->parent != i || c->box.y1 <= first || c->box.y0 >= end) continue;
        Box b = intersect(c->box, band);
        joined.n = 0;
        for (int k = i; ok && k >= 0; k = s->paths[k].next) {
            if (s->paths[k].box.y1 <= first || s->paths[k].box.y0 >= end) continue;
            ok = directed_edges(&part, &flat, s->paths[k].path, s->base, b, NULL);
            if (c->next >= 0)
                for (int j = 0; ok && j < part.n; ++j) ok = push_side(&joined, part.v[j]);
        }
        if (!ok) break;
        order_by_y(joined.v, joined.n);
        Side sides[] = {{b.y0, b.y1, b.x0, 0, 1}, {b.y0, b.y1, b.x1, 0, -1}};
        Outline root = {sides, 2, 2};
        ok = cut(&sweep, &root, c->next < 0 ? &part : &joined, s->rule, &a, b.y1, NULL);
        for (int k = s->count - 1; ok && a.n && k >= 0; --k) {
            SolidMark *p = s->marks + k;
            if (p->box.x1 <= b.x0 || p->box.x0 >= b.x1 || p->box.y1 <= b.y0 || p->box.y0 >= b.y1) continue;
            int hit = winding_box(p, b);
            if (hit == 0) continue;
            if (hit > 0) {
                deposit(&dst, &a, p->ink);
                break;
            }
            ok = cut(&sweep, &a, &p->shape, p->rule, &exposed, b.y1, &z);
            if (ok) deposit(&dst, &exposed, p->ink);
            swap_outlines(&a, &z);
        }
    }
    if (ok)
        for (int j = first; j < end; ++j)
            apply_deltas(im.data + (size_t)j * im.w * 3, dst.pixels + (size_t)(j - first) * (im.w + 1), im.w);
    clear_path(&flat);
    mem_free(sweep.v);
    mem_free(part.v);
    mem_free(joined.v);
    mem_free(a.v);
    mem_free(z.v);
    mem_free(exposed.v);
    mem_free(dst.pixels);
    return ok;
}

static bool paint_islands(Pool *pool, Frame *im, const Placed *ops, int count)
{
    // It is for few marks and a clip of very many pieces: each mark is looked at for each piece.
    enum { FEW = 8192 };
    const Clip *c = ops->draw->clip;
    if (!c || count < 2 || count > FEW || (int64_t)c->path.n * count < (1 << 20) || (int64_t)im->w * im->h > (1 << 22))
        return false;
    for (int i = 0; i < count; ++i) {
        const Draw *d = ops[i].draw;
        if (d->clip != c || d->kind != FILL || !plain(d->ink) || memcmp(&ops[i].base, &ops->base, sizeof(Matrix)) ||
            memcmp(&ops[i].bounds, &ops->bounds, sizeof(Box)))
            return false;
    }
    Islands s = {.frame = *im, .base = concat(ops->base, c->ctm), .count = count, .rule = c->even ? 1 : -1};
    Draw parent = *ops->draw;
    parent.clip = c->parent;
    Placed root = *ops;
    root.draw = &parent;
    if (!rectangular_clip(&root, &s.window)) return false;
    bool ok = index_islands(&s, c->path);
    Builder flat = {0};
    if (ok) ok = (s.marks = mem_zero((size_t)count, sizeof *s.marks)) != NULL;
    for (int i = 0; ok && i < count; ++i) {
        const Draw *d = ops[i].draw;
        SolidMark *p = s.marks + i;
        p->ink = d->ink.color;
        p->rule = d->even ? 1 : -1;
        ok = shape_edges(&p->shape, &flat, d->path, ops[i].ctm, s.window, NULL);
        p->box = (Box){INFINITY, INFINITY, -INFINITY, -INFINITY};
        for (int j = 0; j < p->shape.n; ++j) {
            Side *e = p->shape.v + j;
            double x = at_y(e, e->end);
            p->box = hull(p->box, (Box){fmin(x, e->x), e->y, fmax(x, e->x), e->end});
        }
    }
    if (ok) {
        size_t bytes = (size_t)im->w * im->h * 3;
        s.frame.data = mem_new(bytes, 1);
        if (s.frame.data) memcpy(s.frame.data, im->data, bytes);
        ok = s.frame.data && parallel(pool, (im->h + 4 * BAND - 1) / (4 * BAND), island_band, &s);
        if (ok) memcpy(im->data, s.frame.data, bytes);
        mem_free(s.frame.data);
    }
    if (s.marks)
        for (int i = 0; i < count; ++i) mem_free(s.marks[i].shape.v);
    clear_path(&flat);
    mem_free(s.paths);
    mem_free(s.marks);
    return ok;
}

// A long, thinly divided outline can have very many edges across every
// row, yet only two across most columns. Sweep along the less crowded
// axis. For a single paint (including a layer's clip mask), intersect
// the winding intervals as we go, without saving or re-sorting them.
typedef struct {
    Path path;
    Matrix m;
    const Pen *pen;
    bool even, polygon;
} Operand;
enum { OPERANDS = MOST_LEVELS + 2, BUCKETS = 1 << 16 };

// A repeated contour, a shared side of two cells or a path retraced
// backwards need not contribute many identical crossings. Add their
// signed multiplicities within one operand, before testing its fill
// rule. A hash collision can only forgo a merge.
static void combine_sides(Outline *p, int first, int *slots)
{
    int n = first;
    for (int i = first; i < p->n; ++i) {
        const Side e = p->v[i];
        uint64_t x, y, z, k;
        memcpy(&x, &e.x, sizeof x);
        memcpy(&y, &e.y, sizeof y);
        memcpy(&z, &e.end, sizeof z);
        memcpy(&k, &e.slope, sizeof k);
        uint64_t h = (x ^ (y >> 11)) * UINT64_C(0x9e3779b97f4a7c15);
        h = (h ^ (h >> 32) ^ z ^ (k >> 7)) * UINT64_C(0x9e3779b97f4a7c15);
        int *slot = slots + (h >> 48);
        if (*slot > first && *slot <= n) {
            Side *a = p->v + *slot - 1;
            if (a->x == e.x && a->y == e.y && a->end == e.end && a->slope == e.slope) {
                a->tag += e.tag;
                continue;
            }
        }
        p->v[n++] = e;
        *slot = n;
    }
    p->n = n;
}

// The integral of the number of edges crossing a scan line is the sum
// of their projected lengths. Only an estimate, on the control polygon.
// Its bounds also contain the entire fill, even on a very large sheet.
static Point projected(Operand *o, Box b, Box *window)
{
    o->polygon = !o->pen;
    Point sum = {0}, prev = {0}, start = {0};
    Box reach = {b.x1, b.y1, b.x0, b.y0};
    for (int i = 0; i <= o->path.n; ++i) {
        const bool end = i == o->path.n;
        const Vertex *v = o->path.v + i;
        if (!end && (v->verb == CONTROL || v->verb == CURVE)) o->polygon = false;
        Point p = end ? start : map(o->m, v->p.x, v->p.y);
        p.x = fmax(b.x0, fmin(b.x1, p.x));
        p.y = fmax(b.y0, fmin(b.y1, p.y));
        reach = (Box){fmin(reach.x0, p.x), fmin(reach.y0, p.y), fmax(reach.x1, p.x), fmax(reach.y1, p.y)};
        const bool move = end || v->verb == MOVE;
        Point q = move ? start : p;
        sum.x += fabs(q.x - prev.x);
        sum.y += fabs(q.y - prev.y);
        if (move) start = p;
        prev = p;
    }
    if (!o->pen)
        *window = intersect(*window, (Box){floor(reach.x0), floor(reach.y0), ceil(reach.x1), ceil(reach.y1)});
    return sum;
}

// A linear boundary can cross thousands of columns in a fraction of
// a row. Its integrated area to the right is a ramp. The first
// difference is constant between its two end pixels, so add that
// constant to the whole interval with two changes of slope.
typedef struct {
    double delta, slope;
} Ramp;

static inline void add_ramp(Ramp *line, double a, double b, double h)
{
    const double lo = fmin(a, b), hi = fmax(a, b);
    const int i = (int)lo, j = (int)hi;
    if (i == j) {
        const double right = h * (.5 * (lo + hi) - i);
        line[i].delta += h - right;
        line[i + 1].delta += right;
        return;
    }
    const double t = i + 1. - lo, u = hi - j, step = h / (hi - lo);
    const double first = .5 * step * t * t, last = .5 * step * u * u;
    line[i].delta += first;
    line[j + 1].delta += last;
    if (j == i + 1) line[j].delta += h - first - last;
    else {
        line[i + 1].delta += step * (.5 + t) - first;
        line[j].delta += step * (.5 + u) - last;
        if (j > i + 2) {
            line[i + 2].slope += step;
            line[j].slope -= step;
        }
    }
}

// The frame must stay unchanged if the work estimate proves too low.
// Stage the coverage alone, then composite each touched pixel once.
static bool sweep_mask(Sweep *s, Box box, int w, const int *rule, int count, double *mask, Ramp *line)
{
    const int left = (int)box.x0, top = (int)box.y0;
    for (int row = top; row < box.y1; ++row) {
        memset(line, 0, ((size_t)w + 2) * sizeof *line);
        for (double y = fmax(row, box.y0); y < row + 1 && y < box.y1;) {
            double z = fmin(row + 1, box.y1);
            if (!slab(s, y, &z)) return false;
            int winding[OPERANDS] = {0}, inside = 0;
            for (int i = 0; i < s->n; ++i) {
                const Side *e = s->v[i].e;
                const int code = abs(e->tag) - 1, k = code % OPERANDS, weight = 1 + code / OPERANDS;
                bool before = winding[k] & rule[k], on = inside == count;
                winding[k] += e->tag > 0 ? weight : -weight;
                inside += ((winding[k] & rule[k]) != 0) - before;
                if (on == (inside == count)) continue;
                double a = at_y(e, y), b = at_y(e, z);
                // A transition must be within the window. A nearly
                // level line can amplify roundoff at a crossing.
                if (!(a >= box.x0 - 1e-7 && a <= box.x1 + 1e-7 && b >= box.x0 - 1e-7 && b <= box.x1 + 1e-7))
                    return false;
                add_ramp(line, fmax(0, fmin(a - left, w)), fmax(0, fmin(b - left, w)), on ? y - z : z - y);
            }
            y = z;
        }
        double slope = 0, area = 0;
        for (int x = 0; x < w; ++x) {
            slope += line[x].slope;
            area += slope + line[x].delta;
            if (!(area >= -1e-6 && area <= 1 + 1e-6)) return false;
            mask[(size_t)(row - top) * w + x] = fmax(0, fmin(1, area));
        }
    }
    return true;
}

bool clip_long(Frame *im, const Placed *op, int64_t *spare, int64_t most)
{
    const Draw *d = op->draw;
    if (!d->clip || (d->kind != FILL && d->kind != STROKE) || d->ink.mode != NORMAL || d->ink.mask || d->ink.pattern)
        return false;
    const Clip *chain[MOST_LEVELS];
    int depth = 0;
    for (const Clip *c = d->clip; c; c = c->parent) {
        if (depth == MOST_LEVELS) return false;
        chain[depth++] = c;
    }
    Box box = intersect(op->bounds, (Box){0, 0, im->w, im->h});
    Operand shape[MOST_LEVELS + 1];
    int n = 0;
    int64_t vertices = 0;
    for (int i = depth; i >= 0; --i) {
        const Clip *c = i ? chain[i - 1] : NULL;
        Path path = c ? c->path : d->path;
        Matrix m = c ? concat(op->base, c->ctm) : op->ctm;
        const Pen *pen = !c && d->kind == STROKE ? &d->pen : NULL;
        if (!matrix_ok(m) || !path.n || path.v->verb != MOVE) return false;
        Box b;
        if (!pen && axial(m) && path_box(path, &b)) {
            box = intersect(box, c && !n ? clip_area(m, b) : mapped_box(m, b));
            continue;
        }
        shape[n++] = (Operand){path, m, pen, c ? c->even : !pen && d->even, false};
        vertices += path.n;
    }
    const int64_t budget = *spare < most ? *spare : most;
    if (vertices < 8192 || vertices > budget || vertices > MOST_SIDES || !nonempty(box)) return false;
    double dx = 0, dy = 0;
    bool polygons = true;
    Box window = box;
    for (int i = 0; i < n; ++i) {
        Point p = projected(shape + i, box, &window);
        polygons &= shape[i].polygon;
        dx += p.x;
        dy += p.y;
    }
    if (!nonempty(window)) return false;
    dx /= window.x1 - window.x0;
    dy /= window.y1 - window.y0;
    // Scanning a dense active set after each vertex is costly even
    // when the page could afford it. Prefer the other painters then,
    // unless coalescing equal sides makes the sweep sparse again.
    const double target = fmin(budget, 64. * vertices);
    const bool crowded = fmin(dx, dy) * vertices > target;
    const bool turn = dx < dy;
    box = turn ? (Box){window.y0, window.x0, window.y1, window.x1} : window;
    const int left = (int)box.x0, top = (int)box.y0, w = (int)ceil(box.x1) - left, h = (int)ceil(box.y1) - top;
    if ((int64_t)w * h > MOST_PEELED) return false;
    Side sides[] = {{box.y0, box.y1, box.x0, 0, 1}, {box.y0, box.y1, box.x1, 0, -1}};
    Sweep s = {.work = budget - vertices, .input[0] = {sides, 0, 2}};
    int rule[OPERANDS] = {-1};
    Outline raw = {0};
    // A polygon has at most one side per vertex, including implicit closures.
    if (polygons && vertices <= MOST_OUTLINE) {
        raw.v = mem_new((size_t)vertices, sizeof *raw.v);
        if (!raw.v) return false;
        raw.cap = (int)vertices;
    }
    Builder flat = {0};
    int *slots = crowded ? mem_zero(BUCKETS, sizeof *slots) : NULL;
    bool ok = !crowded || slots;
    double length = 0;
    for (int i = 0; i < n && ok; ++i) {
        const Operand *o = shape + i;
        rule[i + 1] = o->even ? 1 : -1;
        const int first = raw.n;
        Matrix m = o->polygon ? o->m : IDENTITY;
        if (turn) m = (Matrix){m.b, m.a, m.d, m.c, m.f, m.e};
        if (!o->polygon)
            ok = o->pen ? stroke_outline(&flat, o->path, o->m, *o->pen, 1. / 128)
                        : flatten(&flat, o->path, o->m, 1. / 512);
        ok = ok && append_edges(&raw, o->polygon ? o->path : view_path(&flat), box, &m);
        if (!ok) break;
        if (!crowded && !i) continue;  // line_side's +/-2 already refers to the first operand.
        if (crowded) combine_sides(&raw, first, slots);
        // Low digit of |tag|-1: operand, higher digits: multiplicity
        // less one. At most 2^22 sides contributed to one tag.
        int kept = first;
        for (int k = first; k < raw.n; ++k) {
            Side e = raw.v[k];
            int weight = e.tag / 2;
            if (o->even) weight &= 1;
            if (!weight) continue;
            e.tag = (weight > 0 ? 1 : -1) * (i + 2 + OPERANDS * (abs(weight) - 1));
            raw.v[kept++] = e;
            length += e.end - e.y;
        }
        raw.n = kept;
    }
    clear_path(&flat);
    mem_free(slots);
    if (crowded && length * raw.n > target * (box.y1 - box.y0)) ok = false;
    if (ok) order_by_y(raw.v, raw.n);
    s.input[1] = (Stream){raw.v, 0, raw.n};
    Ramp *line = ok ? mem_new((size_t)w + 2, sizeof *line) : NULL;
    double *mask = line ? mem_new((size_t)w * h, sizeof *mask) : NULL;
    ok = mask && sweep_mask(&s, box, w, rule, n + 1, mask, line);
    if (ok) {
        *spare -= budget - s.work;
        Color c = d->ink.color;
        for (int y = top; y < box.y1; ++y)
            for (int x = left; x < box.x1; ++x) {
                double a = mask[(size_t)(y - top) * w + x - left] * d->ink.alpha;
                size_t at = turn ? (size_t)x * im->w + y : (size_t)y * im->w + x;
                apply_pixel(im->data + 3 * at, (Pixel){a * c.r, a * c.g, a * c.b, a});
            }
    }
    mem_free(s.v);
    mem_free(raw.v);
    mem_free(mask);
    mem_free(line);
    return ok;
}

// Inspect forms and local resources before building any intersections.
// A late foreign mark should terminate the run before the expensive
// work, including when nested inside a rotated form.
static bool vector_paint(const Draw *d, Matrix m, int depth, bool grouped, int *left)
{
    if (--*left < 0 || d->ink.pattern || d->ink.mask || (depth && d->ink.mode != NORMAL && !grouped)) return false;
    if (d->kind == FILL || d->kind == STROKE) return true;
    if (d->kind == IMAGE) return local_image(d->samples);
    if (d->kind == SHADING) {
        Linear gradient;
        return d->ink.mode == NORMAL && linear_load(&gradient, m, d->resource);
    }
    const Program *p = d->child;
    if (d->kind != FORM || depth >= 48 || !p || !p->complete || (!p->group && (!plain(d->ink) || d->stroke_alpha != 1)))
        return false;
    Matrix base = concat(m, p->matrix);
    if (!matrix_ok(base)) return false;
    for (const Draw *o = p->first; o; o = o->next)
        if (!vector_paint(o, concat(base, o->ctm), depth + 1, grouped || p->group, left)) return false;
    return true;
}

// A redundant rectangular clip must not turn a shared group graph
// into a tree of marks. Let the usual group renderer reuse its
// isolated child across calls, just as it does without the clip.
static bool replay_group(const Placed *op)
{
    const Draw *d = op->draw;
    if (d->kind != FORM || !d->child || !d->child->group || !d->child->isolated || d->child->knockout) return false;
    Box b;
    if (!rectangular_clip(op, &b) || !contains(b, op->bounds)) return false;
    const Program *last = NULL;
    for (const Draw *p = d->child->first; p; p = p->next) {
        if (p->kind != FORM || !p->child || !p->child->group || !p->child->isolated) continue;
        if (p->child == last) return true;
        last = p->child;
    }
    return false;
}

// A rectangular clip chain and an axial rectangle have just two
// vertical edges after intersection. Feed them directly to the same
// visibility sweep as paths, including fractional rows and columns.
static int clipped_boxes(const Placed *ops, int count, Drawing *d)
{
    if (d) {
        d->ink = mem_new((size_t)count, sizeof *d->ink);
        if (!d->ink) return -1;
        d->cap = count;
    }
    const Clip *last = NULL;
    Box clip = {0}, parent = {0};
    for (int i = 0; i < count; ++i) {
        const Placed *op = ops + i;
        const Draw *mark = op->draw;
        const Clip *c = mark->clip;
        Box b;
        if (!c || mark->kind != FILL || !plain(mark->ink) || !axial(op->ctm) || !path_box(mark->path, &b)) return i;
        if (i && (memcmp(&op->base, &ops[i - 1].base, sizeof(Matrix)) ||
                  memcmp(&op->bounds, &ops[i - 1].bounds, sizeof(Box))))
            last = NULL;
        if (c != last) {
            if (!last || c->parent != last->parent) {
                Draw root = {.clip = c->parent};
                Placed container = *op;
                container.draw = &root;
                if (!rectangular_clip(&container, &parent)) return i;
            }
            Matrix m = concat(op->base, c->ctm);
            Box r;
            if (!matrix_ok(m) || !axial(m) || !path_box(c->path, &r)) return i;
            if (d) clip = intersect(parent, clip_area(m, r));
            last = c;
        }
        if (!d) continue;
        b = intersect(mapped_box(op->ctm, b), clip);
        Side side[] = {{b.y0, b.y1, b.x0, 0, 0}, {b.y0, b.y1, b.x1, 0, 0}};
        d->op = i;
        if (nonempty(b) && !record(d, &(Outline){side, 2, 2}, mark->ink, NULL, NULL)) return -1;
    }
    return count;
}

// Many marks sharing one frame can be composited, in order, over
// a copy of the backdrop. Only the frame is filtered as a whole.
// Keep small runs in the exact joint sweep, unless a mark is painted again in one.
static int framed_marks(const Placed *v, int count, bool repaints)
{
    if (count < 2 || v[1].draw->clip != v->draw->clip) return 0;
    int n = 0;
    int64_t vertices = 0;
    for (; n < count; ++n) {
        const Draw *d = v[n].draw;
        const bool pair = d->kind == FORM && is_pair(d->child);
        if (d->clip != v->draw->clip || (d->kind != FILL && d->kind != STROKE && !pair) ||
            memcmp(&v[n].base, &v->base, sizeof(Matrix)))
            break;
        vertices += pair ? 2 * d->child->last->path.n : d->path.n;
        if (repaints && !covers(v + n, v[n].bounds)) repaints = false;
    }
    // Inside a stack, solid fills that cover the whole frame replace
    // just one colour. Breaking there would cut the same edges twice.
    return !repaints && n > 1 && ((n >= 16 && vertices >= 1024) || marks_apart(v, n) < n) ? n : 0;
}

// A box cuts the many marks of a group as well where they are composed.
static bool boxed_group(const Placed *op)
{
    enum { SOME = 64 };
    const Draw *d = op->draw;
    Box box;
    int n = 0;
    if (d->kind != FORM || !d->child || !d->child->group || !rectangular_clip(op, &box)) return false;
    for (const Draw *p = d->child->first; p && n < SOME; p = p->next) ++n;
    return n == SOME;
}

// Marks that begin anew within a box, after others with another clip.
static bool only_boxed(const Placed *ops, int n, int count)
{
    const Clip *c = ops[n].draw->clip;
    Placed part[2];
    Box box;
    return (ops[n].draw->kind != FORM || plain_pair(ops + n, part)) && c->parent != ops[n - 1].draw->clip &&
           !(n + 1 < count && ops[n + 1].draw->clip && ops[n + 1].draw->clip->parent == c) &&
           rectangular_clip(ops + n, &box);
}

// A fill with its outline under a clip of its own. Such pairs are painted side by side.
static bool lone_pair(const Placed *ops, int n, int count)
{
    const Draw *d = ops[n].draw;
    const Clip *next = n + 1 < count ? ops[n + 1].draw->clip : NULL, *before = n ? ops[n - 1].draw->clip : NULL;
    return d->kind == FORM && is_pair(d->child) && next != d->clip && !(next && next->parent == d->clip) &&
           !(n && (d->clip == before || d->clip->parent == before));
}

int clip_run(const Placed *ops, int count)
{
    if (count < 1) return 0;
    const Draw *d = ops->draw;
    int left = 2000000;
    if (!d->clip) {
        // place() leaves non-axial form BBoxes and multi-part/clipped Type 3 glyphs in the draw list.
        if (d->kind != FORM || !d->child || d->child->group || !plain(d->ink) ||
            (!d->child->glyph && axial(concat(ops->ctm, d->child->matrix))))
            return 0;
        return vector_paint(d, ops->ctm, 0, false, &left);
    }
    bool nested = count > 1 && ops[1].draw->clip && ops[1].draw->clip->parent == d->clip;
    Box box;
    Placed part[2];
    if (d->kind == FORM && d->child && d->child->glyph && !d->child->group && plain(d->ink) &&
        rectangular_clip(ops, &box))
        return vector_paint(d, ops->ctm, 0, false, &left);
    if (!nested && (d->kind != FORM || plain_pair(ops, part)) && rectangular_clip(ops, &box)) {
        // Intersect an isolated curved fill with a restrictive box at
        // the same tolerance as a box filled through a curved clip.
        // Leave whole paths and ordinary rectangular runs alone.
        if ((count == 1 || !ops[1].draw->clip) && d->kind == FILL && !d->ink.pattern && !d->ink.mask &&
            !contains(box, ops->bounds)) {
            for (int i = 0; i < d->path.n; ++i)
                if (d->path.v[i].verb == CURVE) {
                    Box hull;
                    return mark_bounds(*ops, &hull) && !contains(box, hull) && nonempty(intersect(box, hull));
                }
        }
        enum { FEW = 256 };
        if (count < FEW) return 0;
        for (int look = 4096;; look *= 8) {
            const int n = look < count ? look : count;
            const int boxes = clipped_boxes(ops, n, NULL), end = boxes < FEW ? 0 : marks_apart(ops, boxes);
            if (boxes < FEW) return 0;
            if (end < boxes || boxes < n || n == count) return end >= FEW ? end : -boxes;
        }
    }
    int frame = framed_marks(ops, count, false);
    if (frame) return frame;
    if (replay_group(ops) || (!nested && boxed_group(ops)) || lone_pair(ops, 0, count) ||
        !vector_paint(d, ops->ctm, 0, false, &left))
        return 0;
    int n = 1;
    while (n < count && ops[n].draw->clip) {
        const Clip *c = ops[n].draw->clip, *prev = ops[n - 1].draw->clip;
        if (c != prev && (framed_marks(ops + n, count - n, c->parent == prev) || only_boxed(ops, n, count))) break;
        if ((fine_dash(ops + n) && rectangular_clip(ops + n, &box)) || replay_group(ops + n) ||
            lone_pair(ops, n, count) || !vector_paint(ops[n].draw, ops[n].ctm, 0, false, &left))
            break;
        ++n;
    }
    return n;
}

static int sequence(Pool *pool, Frame *im, const Placed *ops, int count, int64_t *spare, int64_t most,
                    int64_t extra)
{
    if (count < 1) return 0;
    // A box as the only clip takes all pixels that it touches, as it does among other marks.
    Draw alone = *ops->draw;
    Placed whole = {&alone, ops->ctm, ops->base, ops->bounds};
    if (count == 1 && alone.clip && rectangular_clip(ops, &whole.bounds)) {
        alone.clip = NULL;
        ops = &whole;
    }
    Box clip_box;
    bool boxes = count >= 256 && count <= (1 << 18) && ops->draw->kind == FILL && ops->draw->clip &&
                 ops[1].draw->clip && ops[1].draw->clip->parent != ops->draw->clip && rectangular_clip(ops, &clip_box);
    // A restore can leave an intricate clip behind and paint over it.
    // Discard the prefix only if both the rectangle and every ancestor
    // of its clip cover the entire destination, including edge pixels.
    Box frame = {0, 0, im->w, im->h};
    for (int i = count - 1; !boxes && i > 0; --i) {
        Box clip;
        if (covers(ops + i, frame) && rectangular_clip(ops + i, &clip) && contains(clip, frame)) {
            ops += i;
            count -= i;
            break;
        }
    }
    if (!boxes) {
        if (count == 1 && clip_long(im, ops, spare, most)) return 1;
        if (paint_fields(pool, im, ops, count) || paint_islands(pool, im, ops, count)) return 1;
        // A field or a sparse compound mask can be solved more precisely
        // above. Otherwise shared_clip can apply the frame once, without
        // putting the boundaries of unrelated marks into the same sweep.
        if (framed_marks(ops, count, false)) return 0;
    }
    Drawing d = {.sweep.work = 2000000 + INT64_C(20000) * count + extra};
    Shares *shares = NULL;
    Cover cover = {0};
    int ok = -1;
    if (count <= 3 || cover_new(&cover, im)) {
        ok = boxes ? clipped_boxes(ops, count, &d) == count : place_shares(pool, &d, &cover, ops, count, &shares);
        if (ok && boxes) cover_marks(&cover, &d);
        if (ok) {
            if (d.sweep.work < extra) *spare -= extra - d.sweep.work;
            ok = raster_scene(pool, im, &d, &cover, spare, most);
            if (ok == 2 && peel(pool, im, &d)) ok = 1;
        } else if (d.sweep.work < 0) ok = 2;
    }
    drop_drawing(&d);
    drop_shares(shares);
    mem_free(cover.top);
    mem_free(cover.known);
    return ok;
}

int clip_sequence(Pool *pool, Frame *im, const Placed *ops, int count, int64_t *spare, int64_t most)
{
    return sequence(pool, im, ops, count, spare, most, 0);
}

bool clip_text(Pool *pool, Frame *im, const Placed *ops, int count, int64_t *spare)
{
    if (count < 1 || count > 4096) return false;
    for (int i = 0; i < count; ++i) {
        const Draw *d = ops[i].draw;
        if ((d->kind != FILL && d->kind != STROKE) || !plain(d->ink)) return false;
    }
    // Computing separate coverages would leave fringes of the glyph colour.
    // Outlining the letters can use part of the page's own work allowance.
    memset(im->data, 255, (size_t)im->w * im->h * 3);
    return sequence(pool, im, ops, count, spare, SPARE_WORK, *spare) == 1;
}

// Repeated words, emblems and masks often differ only by a translation.
// Two isolated boxes whose pixels, paints and paths agree can share the
// rendering of one of them. The program and any saved images die with
// this prefix. Hash collisions only cause missed opportunities.
typedef struct {
    int first, count, x, y, w, h, source;
} Patch;

typedef struct Stencil {
    struct Stencil *next;
    int x, y, w, h;
    Byte rgb[3];
    float alpha[];
} Stencil;

struct Copies {
    Stencil *stencils;
    int n;
    Patch patch[];
};

static bool moved(Matrix a, Matrix b, double dx, double dy)
{ return a.a == b.a && a.b == b.b && a.c == b.c && a.d == b.d && a.e + dx == b.e && a.f + dy == b.f; }

static bool same_point(Point a, Point b) { return fabs(a.x - b.x) <= 1e-10 && fabs(a.y - b.y) <= 1e-10; }

static bool same_shape(Path a, Matrix m, Path b, Matrix n, double dx, double dy)
{
    if (a.n != b.n) return false;
    if (a.v == b.v && moved(m, n, dx, dy)) return true;
    for (int i = 0; i < a.n; ++i) {
        if (a.v[i].verb != b.v[i].verb) return false;
        Point p = map(m, a.v[i].p.x, a.v[i].p.y), q = map(n, b.v[i].p.x, b.v[i].p.y);
        if (!same_point((Point){p.x + dx, p.y + dy}, q)) return false;
    }
    return true;
}

static bool same_pen(Pen a, Pen b)
{
    if (a.width != b.width || a.miter != b.miter || a.cap != b.cap || a.join != b.join) return false;
    const Dash *p = a.dash, *q = b.dash;
    return p == q || (p && q && p->n == q->n && p->phase == q->phase &&
                      (p->lengths == q->lengths || !memcmp(p->lengths, q->lengths, (size_t)p->n * sizeof(double))));
}

static bool same_patch(const Frame *im, bool clear, const Placed *ops, const Patch *a, const Patch *b)
{
    if (a->count != b->count || a->w != b->w || a->h != b->h) return false;
    int dx = b->x - a->x, dy = b->y - a->y;
    const Placed *p = ops + a->first, *q = ops + b->first;
    for (int i = 0; i < a->count; ++i, ++p, ++q) {
        const Draw *x = p->draw, *y = q->draw;
        if (x->kind != y->kind || x->even != y->even || x->child != y->child ||
            memcmp(&x->ink.color, &y->ink.color, sizeof(Color)) ||
            (x->kind == STROKE && (!same_pen(x->pen, y->pen) || !moved(p->ctm, q->ctm, dx, dy))) ||
            (x->kind == IMAGE &&
             (x->resource.raw.data != y->resource.raw.data || x->resource.raw.len != y->resource.raw.len)) ||
            ((x->kind == FORM || x->kind == IMAGE) && !moved(p->ctm, q->ctm, dx, dy)) ||
            !same_shape(x->path, p->ctm, y->path, q->ctm, dx, dy))
            return false;
        if (!i || !p[-1].draw->clip) {
            const Clip *c = x->clip, *d = y->clip;
            if (!!c != !!d || (c && (c->even != d->even || !same_shape(c->path, concat(p->base, c->ctm), d->path,
                                                                       concat(q->base, d->ctm), dx, dy))))
                return false;
        }
    }
    if (!clear)
        for (int j = 0; j < a->h; ++j) {
            const Byte *row = im->data + (size_t)j * im->w * 3;
            if (memcmp(row + 3 * ((size_t)a->y * im->w + a->x), row + 3 * ((size_t)b->y * im->w + b->x),
                       (size_t)a->w * 3))
                return false;
        }
    return true;
}

// Pure vector forms inherit a translation of their entire local program.
// Patterns, image sampling and blend groups can depend on page position.
static bool plain_form(const Program *p)
{
    if (!p || !p->complete || p->group || p->rich) return false;
    int left = 256;
    for (const Draw *d = p->first; d; d = d->next)
        if (--left < 0 || !plain(d->ink) || (d->kind != FILL && d->kind != STROKE)) return false;
    return true;
}

static bool patch_bounds(const Frame *im, const Placed *v, int n, Patch *p, Builder *stroke)
{
    const Draw *d = v->draw;
    int start = 0;
    Box b;
    // W S both paints a stroke and installs the path as a clip.
    if (!d->clip && d->kind == STROKE && n > 1 && v[1].draw->clip && v[1].draw->clip->path.v == d->path.v) {
        if (!plain(d->ink) || d->path.n > 128 || fine_dash(v)) return false;
        start = 1;
    }
    const Placed *at = v + start;
    const Clip *clip = at->draw->clip;
    int k = start + 1;
    if (clip) {
        if (clip->parent || clip->path.n > 2048) return false;
        Matrix m = concat(at->base, clip->ctm);
        if (!matrix_ok(m)) return false;
        b = (Box){INFINITY, INFINITY, -INFINITY, -INFINITY};
        for (int i = 0; i < clip->path.n; ++i) {
            Point t = clip->path.v[i].p, q = map(m, t.x, t.y);
            if (!isfinite(q.x) || !isfinite(q.y)) return false;
            if (q.x < b.x0) b.x0 = q.x;
            if (q.y < b.y0) b.y0 = q.y;
            if (q.x > b.x1) b.x1 = q.x;
            if (q.y > b.y1) b.y1 = q.y;
        }
        b = intersect(b, at->bounds);
        while (k < n && v[k].draw->clip == clip && !memcmp(&v[k].base, &at->base, sizeof(Matrix))) ++k;
        Box cover;
        if (k == 1 && d->kind == FILL && axial(v->ctm) && path_box(d->path, &cover))
            b = intersect(b, mapped_box(v->ctm, cover));
    } else if (d->kind == FORM && plain_form(d->child)) {
        b = mapped_box(concat(v->ctm, d->child->matrix), d->child->box);
    } else return false;
    if (start) {
        stroke->n = 0;
        if (!stroke_outline(stroke, d->path, v->ctm, d->pen, .0078125)) return false;
        Draw pen = {.kind = FILL, .path = view_path(stroke)};
        Box outline;
        if (!mark_bounds((Placed){&pen, IDENTITY, IDENTITY, v->bounds}, &outline)) return false;
        b = hull(b, outline);
    }
    if (!nonempty(b) || !contains((Box){0, 0, im->w, im->h}, b)) return false;
    p->count = k;
    p->x = (int)b.x0;
    p->y = (int)b.y0;
    p->w = (int)ceil(b.x1) - p->x;
    p->h = (int)ceil(b.y1) - p->y;
    if (p->w > 256 || p->h > 256) return false;
    Box pixels = {p->x, p->y, p->x + p->w, p->y + p->h};
    for (int i = 0; i < k; ++i) {
        d = v[i].draw;
        if (!contains(v[i].bounds, pixels) || !plain(d->ink)) return false;
        if (d->kind == IMAGE) {
            Box rect;
            if (d->samples || d->resource.kind != DICT || !d->resource.raw.data || !rectangular_clip(v + i, &rect))
                return false;
        } else if (d->kind != FILL && d->kind != STROKE &&
                   (d->kind != FORM || d->stroke_alpha != 1 || !plain_form(d->child)))
            return false;
    }
    return true;
}

// Even where whole words differ, many of their outlines are translations.
// Resolve winding once per outline. A fractional translation moves its
// geometry before integration, so no resampling of a stored bitmap occurs.
enum { STENCIL_SIDE = 64, SHAPES = 1024 };
typedef struct {
    Path path;
    Matrix m;
    Point first;
    bool even, clip;
    Outline edge;
    int serial;
} Resolved;
typedef struct {
    Point origin;
    int serial, w, h;
    float *alpha;
} Impression;
typedef struct {
    Resolved shape[SHAPES];
    Impression ink[2 * SHAPES];
    Arena cache;
    Sweep sweep;
    Builder flat;
    Outline raw;
    Delta cells[STENCIL_SIDE * (STENCIL_SIDE + 1)];
    int64_t budget;
    int hits, serial;
} Outlines;

static bool stencil_shape(Outlines *s, Path path, Matrix m, bool even, bool clip, Box hull, Stencil *p)
{
    Point a = path.v[0].p, b = path.v[path.n / 2].p;
    a = map(m, a.x, a.y);
    b = map(m, b.x, b.y);
    unsigned key = (unsigned)path.n * 139 + (unsigned)(int)((b.x - a.x) * 128) * 17 +
                   (unsigned)(int)((b.y - a.y) * 128);
    Resolved *t = s->shape + (key & (SHAPES - 1));
    double dx = 0, dy = 0;
    bool found = false;
    for (unsigned j = 0; j < 4; ++j) {
        Resolved *v = s->shape + ((key + j) & (SHAPES - 1));
        if (!v->serial) {
            t = v;
            break;
        }
        if (v->clip != clip || v->even != even || v->path.n != path.n) continue;
        dx = a.x - v->first.x;
        dy = a.y - v->first.y;
        if (!same_shape(v->path, v->m, path, m, dx, dy)) continue;
        t = v;
        found = true;
        break;
    }
    if (found) {
        ++s->hits;
    } else {
        // The entire path lies in this box. The integer clip will be
        // applied when its signed sides are integrated into pixels.
        Box large = {a.x - 2 * STENCIL_SIDE, a.y - 2 * STENCIL_SIDE, a.x + 2 * STENCIL_SIDE, a.y + 2 * STENCIL_SIDE};
        Side side[] = {{large.y0, large.y1, large.x0, 0, 1}, {large.y0, large.y1, large.x1, 0, -1}};
        Outline frame = {side, 2, 2};
        int capacity = t->edge.cap;
        if (!(clip ? directed_edges(&s->raw, &s->flat, path, m, large, NULL)
                   : flatten_fill(&s->flat, path, m, .0625) && flat_edges(&s->raw, &s->flat, large, true)) ||
            !cut(&s->sweep, &frame, &s->raw, even ? 1 : -1, &t->edge, large.y1, NULL))
            return false;
        s->budget -= (int64_t)(t->edge.cap - capacity) * (int64_t)sizeof(Side);
        t->serial = ++s->serial;
        t->path = path;
        t->m = m;
        t->first = a;
        t->even = even;
        t->clip = clip;
        dx = dy = 0;
    }
    int x = (int)floor(hull.x0), y = (int)floor(hull.y0);
    int w = (int)ceil(hull.x1) - x, h = (int)ceil(hull.y1) - y;
    if (w > STENCIL_SIDE || h > STENCIL_SIDE) return false;
    // The subpixel phase is part of the key. An integral translation
    // of a previously integrated outline can reuse all its pixel areas.
    Point phase = {a.x - x, a.y - y};
    key += (unsigned)(phase.x * 4096 + .5) * 227 + (unsigned)(phase.y * 4096 + .5) * 349;
    Impression *r = s->ink + (key & (2 * SHAPES - 1));
    if (t->serial != r->serial || !same_point(phase, r->origin) || w != r->w || h != r->h) {
        size_t bytes = (size_t)w * h * sizeof(float);
        if ((s->budget -= (int64_t)bytes) < 0) return false;
        *r = (Impression){phase, t->serial, w, h, take(&s->cache, 1, bytes)};
        if (!r->alpha) return false;
        Sheet dst = {s->cells, {0, 0, 0, 1}, w, 0, 0};
        memset(s->cells, 0, (size_t)(w + 1) * h * sizeof(Delta));
        for (int i = 0; i < t->edge.n; ++i) {
            Side v = t->edge.v[i];
            v.y += dy - y;
            v.x += dx - x;
            double lo = fmax(v.y, 0), hi = fmin(v.end + (dy - y), h);
            if (lo < hi) paint_side(&dst, &v, lo, hi, v.tag);
        }
        for (int j = 0; j < h; ++j) {
            Delta *row = s->cells + j * (w + 1);
            uint32_t area = 0;
            for (int i = 0; i < w; ++i) {
                area += row[i][3];
                r->alpha[j * w + i] = (float)(int32_t)area * 0x1p-30f;
            }
        }
    }
    int l = x < p->x ? p->x : x, u = x + w > p->x + p->w ? p->x + p->w : x + w;
    int top = y < p->y ? p->y : y, end = y + h > p->y + p->h ? p->y + p->h : y + h;
    for (int j = top; j < end; ++j)
        for (int i = l; i < u; ++i) p->alpha[(j - p->y) * p->w + i - p->x] += r->alpha[(j - y) * w + i - x];
    return true;
}

// The contours of a text clip have already been joined. Separate
// consecutive ranges only where their control hulls are disjoint.
// In particular an inner counter stays with its enclosing contour.
typedef struct {
    int start;
    Box box;
} Component;
static bool stencil_mark(Outlines *s, Arena *arena, Stencil ***tail, const Placed *op, const Patch *patch)
{
    const Draw *d = op->draw;
    if (!d->clip || d->kind != FILL) return false;
    Box crop;
    bool clip = !rectangular_clip(op, &crop);
    Path path = d->path;
    Matrix m = op->ctm;
    if (clip) {
        if (!axial(m) || !path_box(path, &crop)) return false;
        crop = intersect(mapped_box(m, crop), op->bounds);
        m = concat(op->base, d->clip->ctm);
        path = d->clip->path;
    }
    if (!matrix_ok(m) || path.n < 2 || path.n > 512 || !nonempty(crop) || floor(crop.x0) != crop.x0 ||
        floor(crop.y0) != crop.y0 || floor(crop.x1) != crop.x1 || floor(crop.y1) != crop.y1)
        return false;
    Component part[32];
    int n = 0;
    Box around = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < path.n;) {
        int start = i;
        Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
        do {
            Point t = path.v[i].p, q = map(m, t.x, t.y);
            if (!(fabs(q.x) < 1e7 && fabs(q.y) < 1e7)) return false;
            if (q.x < b.x0) b.x0 = q.x;
            if (q.y < b.y0) b.y0 = q.y;
            if (q.x > b.x1) b.x1 = q.x;
            if (q.y > b.y1) b.y1 = q.y;
        } while (++i < path.n && (!clip || path.v[i].verb != MOVE));
        around = hull(around, b);
        for (int j = 0; j < n; ++j) {
            if (!nonempty(intersect(b, part[j].box))) continue;
            start = part[j].start;
            while (n > j) b = hull(b, part[--n].box);
            j = -1;
        }
        if (n == 32) return false;
        part[n++] = (Component){start, b};
    }
    if (around.x1 - around.x0 > STENCIL_SIDE || around.y1 - around.y0 > STENCIL_SIDE) return false;
    Box window = intersect(around, crop);
    if (!nonempty(window)) return true;
    int x = (int)floor(window.x0), y = (int)floor(window.y0);
    int w = (int)ceil(window.x1) - x, h = (int)ceil(window.y1) - y;
    if (w > STENCIL_SIDE || h > STENCIL_SIDE || x < patch->x || y < patch->y || x + w > patch->x + patch->w ||
        y + h > patch->y + patch->h)
        return false;
    size_t bytes = sizeof(Stencil) + (size_t)w * h * sizeof(float);
    if ((s->budget -= (int64_t)bytes) < 0) return false;
    Stencil *p = take(arena, 1, bytes);
    if (!p) return false;
    Color ink = d->ink.color;
    *p = (Stencil){NULL, x, y, w, h, {channel((float)ink.r), channel((float)ink.g), channel((float)ink.b)}};
    **tail = p;
    *tail = &p->next;
    memset(p->alpha, 0, (size_t)w * h * sizeof(float));
    for (int j = 0; j < n; ++j) {
        if (!nonempty(intersect(crop, part[j].box))) continue;
        int last = j + 1 < n ? part[j + 1].start : path.n;
        Path group = {path.v + part[j].start, last - part[j].start};
        if (!stencil_shape(s, group, m, clip ? d->clip->even : d->even, clip, part[j].box, p)) {
            s->budget = -1;  // no cache entry is trusted after an incomplete outline
            return false;
        }
    }
    return true;
}

// A patch is either drawn entirely in order here or entirely by
// the ordinary painters. In particular runs of parallel rectangles
// can share one coverage profile. Keep those with the box painter.
enum { ORIGINAL = -1, COVERAGE = -2 };
static Stencil *stencils(const Placed *ops, Patch *patch, int count, Arena *arena)
{
    Outlines *s = mem_zero(1, sizeof *s);
    if (!s) return NULL;
    s->sweep.work = 1 << 22;
    s->budget = 2 << 20;
    Stencil *first = NULL, **tail = &first;
    int seen = 0;
    for (int i = 0; i < count; ++i) {
        Patch *p = patch + i;
        if (p->source != ORIGINAL) continue;
        if ((seen >= 32 && !s->hits) || s->budget < 0 || s->sweep.work < 0) break;
        const Placed *v = ops + p->first;
        Box b;
        if (p->count > 1 && !rectangular_clip(v, &b)) continue;
        bool rect = false;
        int j = 0;
        Stencil **start = tail;
        for (; j < p->count; ++j) {
            const Placed *op = v + j;
            bool next = axial(op->ctm) && path_box(op->draw->path, &b);
            ++seen;
            if ((rect && next) || !stencil_mark(s, arena, &tail, op, p)) break;
            rect = next;
        }
        if (j == p->count) p->source = COVERAGE;
        else {
            tail = start;
            *tail = NULL;
        }
    }
    for (int i = 0; i < SHAPES; ++i) mem_free(s->shape[i].edge.v);
    mem_free(s->raw.v);
    mem_free(s->sweep.v);
    reset(&s->cache);
    clear_path(&s->flat);
    mem_free(s);
    return first;
}

Copies *clip_copies(const Frame *im, List *list, Arena *arena, bool clear)
{
    const Placed *ops = list->v;
    int count = list->n;
    if (count < 2 || count > 32768 || (int64_t)im->w * im->h > (1 << 22) ||
        (!ops->draw->clip && ops->draw->kind != FORM && !(ops->draw->kind == STROKE && ops[1].draw->clip)))
        return NULL;
    int stride = (im->w + 63) / 64;
    uint64_t *bits = mem_zero((size_t)stride * im->h, sizeof *bits);
    Copies *copies = bits ? take(arena, 1, sizeof *copies + (size_t)count * sizeof(Patch)) : NULL;
    Patch *recent[256] = {0};
    int used = 0, hits = 0;
    Builder stroke = {0};
    for (int i = 0; copies && i < count;) {
        Patch *p = copies->patch + used++;
        p->first = i;
        if (!patch_bounds(im, ops + i, count - i, p, &stroke)) goto reject;
        for (int x = p->x; x < p->x + p->w;) {
            int end = (x | 63) + 1;
            if (end > p->x + p->w) end = p->x + p->w;
            uint64_t mask = (UINT64_MAX << (x & 63)) & (UINT64_MAX >> (63 - ((end - 1) & 63)));
            for (int y = p->y; y < p->y + p->h; ++y) {
                uint64_t *word = bits + stride * y + x / 64;
                if (*word & mask) goto reject;
                *word |= mask;
            }
            x = end;
        }
        Color ink = ops[i + p->count - 1].draw->ink.color;
        unsigned key = channel(ink.r) + 17 * channel(ink.g) + 31 * channel(ink.b) + p->count;
        Patch **slot = recent + (key & 255);
        p->source = ORIGINAL;
        if (*slot && same_patch(im, clear, ops, *slot, p)) {
            p->source = (int)(*slot - copies->patch);
            ++hits;
        } else *slot = p;
        i += p->count;
    }
    if (!copies) goto reject;
    copies->stencils = NULL;
    if (used - hits >= 32 && ops->draw->kind == FILL) copies->stencils = stencils(ops, copies->patch, used, arena);
    if (!hits && !copies->stencils) goto reject;
    copies->n = hits ? used : 0;
    list->n = 0;
    for (int i = 0; i < used; ++i) {
        Patch *p = copies->patch + i;
        if (p->source != ORIGINAL) continue;
        memmove(list->v + list->n, ops + p->first, (size_t)p->count * sizeof *ops);
        list->n += p->count;
    }
    goto done;
reject:
    copies = NULL;
done:
    clear_path(&stroke);
    mem_free(bits);
    return copies;
}

void clip_complete(Frame *im, const Copies *copies)
{
    if (!copies) return;
    for (const Stencil *p = copies->stencils; p; p = p->next) {
        const float *alpha = p->alpha;
        for (int y = p->y; y < p->y + p->h; ++y) {
            Byte *q = im->data + 3 * ((size_t)y * im->w + p->x);
            for (int i = 0; i < p->w; ++i, q += 3) {
                float a = *alpha++;
                if (a >= .99999f) memcpy(q, p->rgb, 3);
                else if (a > 0)
                    for (int k = 0; k < 3; ++k) q[k] = (Byte)(q[k] + (p->rgb[k] - q[k]) * a + .5f);
            }
        }
    }
    for (int i = 0; i < copies->n; ++i) {
        const Patch *p = copies->patch + i;
        if (p->source < 0) continue;
        const Patch *a = copies->patch + p->source;
        for (int j = 0; j < p->h; ++j)
            memcpy(im->data + 3 * ((size_t)(p->y + j) * im->w + p->x),
                   im->data + 3 * ((size_t)(a->y + j) * im->w + a->x), (size_t)p->w * 3);
    }
}
