// SPDX-License-Identifier: AGPL-3.0-or-later
#include "clip.h"
#include "blend.h"
#include "dash.h"
#include "decimal.h"
#include "flate.h"
#include "mark.h"
#include "samples.h"
#include "rect.h"
#include <limits.h>
#include <string.h>

// A clip may wrap an arbitrary sequence of vector paints. Keep the
// boundaries in device space until after intersection and compositing.
// The caller supplies no File*, so marks needing resource lookup stay with their respective renderers.
enum { BAND = 16 };
typedef struct {
    double r, g, b, a;
} Pixel;

static bool covers_window(Box b, Box window)
{
    // Translating the MediaBox and cancelling that translation in the
    // content can round a page edge inwards. Allow roundoff in device
    // space only, independent of how large the PDF coordinates are.
    const double eps = 1e-9;
    return b.x0 <= window.x0 + eps && b.y0 <= window.y0 + eps && b.x1 >= window.x1 - eps && b.y1 >= window.y1 - eps;
}

static bool covers(const Placed *op, Box window)
{
    const Draw *d = op->draw;
    Box b;
    return d->kind == FILL && plain(d->ink) && d->clip && axial(op->ctm) && path_box(d->path, &b) &&
           contains(op->bounds, window) && covers_window(mapped_box(op->ctm, b), window);
}

// A stack consists of a uniform covering paint at each clip, possibly
// followed by other vector marks. Only the part outside the next clip
// can show through. When several stacks overlap, the outer shape of a
// later stack hides all earlier marks inside it, even at subpixel edges.
typedef struct Detail {
    const Placed *op;
    const Clip *root;
    const struct Detail *previous;
} Detail;
typedef struct {
    const Clip *clip;
    Color ink;
    const Detail *marks;
    const Placed *first;
} Coat;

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
    int64_t work;
} Sweep;

static bool append_side(Budget *budget, Outline *p, Side edge)
{
    if (p->n == p->cap) {
        if (p->cap >= (1 << 22)) return false;
        int cap = p->cap ? p->cap * 2 : 16;
        Side *v = budget_resize(budget, p->v, (size_t)cap * sizeof *v);
        if (!v) return false;
        p->cap = cap;
        p->v = v;
    }
    p->v[p->n++] = edge;
    return true;
}

static bool push_side(Outline *p, Side edge) { return append_side(NULL, p, edge); }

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
    for (int i = 0; i < n; ++i) {
        lo = fmin(lo, v[i].y);
        hi = fmax(hi, v[i].y);
    }
    const double scale = n > FEW ? (n - 1) / (hi - lo) : 0;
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
            if (--s->work < 0) return false;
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
    if ((s->work -= n + 1) < 0 || !(z > y)) return false;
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
            if ((s->work -= i - j) < 0) return false;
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

typedef double Channels __attribute__((vector_size(32), aligned(8)));
// A first difference is the difference of two neighboring premultiplied
// colors, hence in [-1,1] after all sectors have contributed. Accumulate
// modulo 4 with thirty fractional bits. The partial sums need no bound.
typedef uint32_t Delta __attribute__((vector_size(16), aligned(4)));
typedef int32_t SignedDelta __attribute__((vector_size(16), aligned(4)));

static inline Delta pack_delta(Channels c)
{
    // The ink is already scaled by 2^30. Each tent's area
    // and each difference of input colors has magnitude at most one.
    Channels rounded = c + 0x1.8p52;
    typedef uint64_t Bits __attribute__((vector_size(32)));
    Bits bits;
    memcpy(&bits, &rounded, sizeof bits);
    return __builtin_convertvector(bits, Delta);
}

// The two coordinates have already been ordered and bounded by
// the caller. The element after the last column holds its remainder.
static inline void span(Delta *p, double lo, double hi, double h, const Channels *color)
{
    int i = (int)lo, j = (int)hi;
    if (i == j) {
        double f = .5 * (lo + hi) - i;
        // Preserve the sum across the two columns, even near a tie.
        Delta right = pack_delta(*color * (h * f));
        p[0] += pack_delta(*color * h) - right;
        p[1] += right;
    } else {
        double t = i + 1. - lo, u = hi - j;
        double l = .5 * t * t, r = .5 * u * u;
        Channels c = *color * (h / (hi - lo));
        p[0] += pack_delta(c * l);
        if (j == i + 1) {
            p[1] += pack_delta(c * ((hi - lo) - l - r));
        } else {
            p[1] += pack_delta(c * (.5 + t - l));
            Delta whole = pack_delta(c);
            for (int x = 2; x < j - i; ++x) p[x] += whole;
            p[j - i] += pack_delta(c * (.5 + u - r));
        }
        p[j - i + 1] += pack_delta(c * r);
    }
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

static bool cut(Sweep *s, const Outline *parent, const Outline *path, int rule, Outline *out, const Sheet *prior,
                double limit, Outline *removed)
{
    out->n = 0;
    bool subtract = prior || removed;
    if (removed) removed->n = 0;
    if (!parent->n || (!path->n && !subtract)) return true;
    s->n = 0;
    s->input[0] = (Stream){parent->v, 0, parent->n};
    s->input[1] = (Stream){path->v, 0, path->n};
    double y = subtract ? parent->v->y : fmax(parent->v->y, path->v->y);
    while (y < limit && (s->n || (s->input[0].next < parent->n && (subtract || s->input[1].next < path->n)))) {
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
            if (subtract) {
                bool gone = inside && !next;
                if (lost != gone) {
                    int dir = gone ? 1 : -1;
                    if (prior) paint_side(prior, a->e, y, z, dir);
                    else if (!save_side(removed, a, y, z, dir, 1)) return false;
                }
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

static bool flat_edges(Outline *out, Builder *flat, Box box, bool fill)
{
    out->n = 0;
    if (!flat->n) return true;
    if (flat->n >= 32 && fill) {
        if (monotone(out, flat->v, flat->n, box)) return true;
        out->n = 0;
    }
    Point prev = flat->v[0].p, start = prev;
    for (int i = 1; i < flat->n; ++i) {
        Vertex a = flat->v[i];
        if (a.verb == MOVE) {
            if (!line_side(out, prev, start, box)) return false;
            start = a.p;
        } else if (!line_side(out, prev, a.p, box)) return false;
        prev = a.p;
    }
    if (!line_side(out, prev, start, box)) return false;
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
    double left, right;
} Material;
typedef struct {
    Sweep sweep;
    Builder flat;
    Outline raw, near, mark, scene;
    Material *ink;
    Color *rgb;  // opaque boxes need no group, blend or tile bounds
    Group *last;
    Arena groups;
    bool composite, varying, translucent, boxes;
    int count, cap;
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
    return cut(&d->sweep, &d->near, raw, even ? 1 : -1, out, NULL, b.y1, NULL);
}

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
    while (n) {
        c = d->path[--n];
        Matrix m = concat(scope->base, c->ctm);
        if (!clipped(d, region, scope->bounds, c->path, m, c->even, NULL, &scope->temp)) return NULL;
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

static bool box_clip(Drawing *d, const Outline *parent, Box b, Matrix m, Box box, Outline *out)
{
    Vertex v[4] = {
        {{box.x0, box.y0}, MOVE}, {{box.x1, box.y0}, LINE}, {{box.x1, box.y1}, LINE}, {{box.x0, box.y1}, LINE}};
    return clipped(d, parent, b, (Path){v, 4}, m, false, NULL, out);
}

static bool record(Drawing *d, const Scope *scope, const Outline *r, Ink ink, const Linear *g)
{
    double alpha = ink.alpha;
    if (!r->n) return true;
    if (d->count == d->cap) {
        int cap = d->cap ? 2 * d->cap : 32;
        Material *p = mem_resize(d->ink, (size_t)cap, sizeof *p);
        if (!p) return false;
        d->cap = cap;
        d->ink = p;
    }
    Color c = ink.color;
    Pixel color = {c.r * alpha, c.g * alpha, c.b * alpha, alpha};
    Material *paint = d->ink + d->count;
    *paint = (Material){color, g, scope->group, ink.mode, INFINITY, -INFINITY};
    if (g) d->varying = true;
    if (alpha != 1) d->translucent = true;
    if (g || scope->group || ink.mode != NORMAL) d->composite = true;
    for (int i = 0; i < r->n; ++i) {
        Side e = r->v[i];
        double x = at_y(&e, e.end);
        if (e.x < paint->left) paint->left = e.x;
        if (x < paint->left) paint->left = x;
        if (e.x > paint->right) paint->right = e.x;
        if (x > paint->right) paint->right = x;
        e.tag = d->count;
        if (!push_side(&d->scene, e)) return false;
    }
    ++d->count;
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
    Linear *g = take(&d->groups, 1, sizeof *g);
    if (!g || !linear_load(g, m, op->resource) || op->ink.mode != NORMAL) return false;
    Box b = s->bounds;
    Point rect[4] = {{b.x0, b.y0}, {b.x1, b.y0}, {b.x1, b.y1}, {b.x0, b.y1}};
    double lo = INFINITY, hi = -INFINITY;
    for (int i = 0; i < 4; ++i) {
        double t = parameter(g, rect[i]);
        lo = fmin(lo, t);
        hi = fmax(hi, t);
    }
    if (lo >= 0 && hi <= 1) return record(d, s, r, op->ink, g);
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
            !record(d, s, &d->mark, ink, i == 2 ? g : NULL))
            return false;
    }
    return true;
}

static bool local_image(const Samples *a)
{
    if (!a || a->keyed || a->w < 1 || a->h < 1 || (size_t)a->w * a->h > 16384 || (a->n != 1 && a->n != 3) ||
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
                if (!box_clip(d, r, s->bounds, m, b, &d->mark) || !record(d, s, &d->mark, ink, NULL)) return false;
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
        Matrix base = concat(m, p->matrix);
        Outline window = {0};
        Scope child = {.root = &window, .base = base, .bounds = scope->bounds, .group = scope->group};
        Group *group = NULL;
        if (p->group) {
            group = take(&d->groups, 1, sizeof *group);
            if (!group) return false;
            *group = (Group){scope->group, d->last, 0, p->isolated, p->knockout, op->ink.alpha, op->ink.mode};
            d->last = group;
            child.group = group;
        }
        bool ok = matrix_ok(base) && box_clip(d, r, child.bounds, base, p->box, &window);
        for (const Draw *o = p->first; ok && window.n && o; o = o->next)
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
    return record(d, scope, r, op->ink, NULL);
}

static bool place_marks(Drawing *d, const Placed *ops, int count)
{
    int i = 0;
    while (i < count) {
        Box b = ops[i].bounds;
        Side page[2] = {{b.y0, b.y1, b.x0, 0, 1}, {b.y0, b.y1, b.x1, 0, -1}};
        Outline root = {page, nonempty(b) ? 2 : 0, 2};
        Scope s = {.root = &root, .base = ops[i].base, .bounds = b};
        bool ok = true;
        do {
            ok = add_mark(d, &s, ops[i].draw, ops[i].ctm, 0);
            ++i;
        } while (ok && i < count && !memcmp(&s.base, &ops[i].base, sizeof(Matrix)) &&
                 !memcmp(&b, &ops[i].bounds, sizeof(Box)));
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
    mem_free(d->scene.v);
    mem_free(d->ink);
    mem_free(d->rgb);
    reset(&d->groups);
    mem_free(d->sweep.v);
}

// Each mark is cut by its clips on its own. The threads take shares of them,
// and what they have made is joined in order. How the marks are shared out
// depends on nothing but the marks.
enum { SHARES = 48, SHARE = 1024 };  // vertices
typedef struct {
    const Placed *ops;
    int n, first[SHARES + 1];
    Drawing part[SHARES], *whole;
    int sides[SHARES + 1], marks[SHARES + 1];  // where those of each begin in the whole
    bool ok[SHARES];
    _Atomic int bad;  // the first share that failed
} Shares;

static bool place_share(void *arg, int i, int slot)
{
    (void)slot;
    Shares *s = arg;
    int bad = atomic_load(&s->bad);
    if (i > bad) return true;
    s->ok[i] = place_marks(s->part + i, s->ops + s->first[i], s->first[i + 1] - s->first[i]);
    while (!s->ok[i] && i < bad && !atomic_compare_exchange_weak(&s->bad, &bad, i));
    return true;
}

// The groups stay in the arenas of the shares.
static bool join_share(void *arg, int i, int slot)
{
    (void)slot;
    const Shares *s = arg;
    const Drawing *p = s->part + i;
    const int marks = s->marks[i];
    Side *v = s->whole->scene.v + s->sides[i];
    for (int j = 0; j < p->scene.n; ++j) {
        v[j] = p->scene.v[j];
        v[j].tag += marks;
    }
    for (Group *g = p->last; g; g = g->before) g->end += marks;
    if (p->count) memcpy(s->whole->ink + marks, p->ink, (size_t)p->count * sizeof *p->ink);
    return true;
}

static bool join_shares(Pool *pool, Drawing *d, Shares *s)
{
    size_t sides = 0, marks = 0, calls = 0;
    int64_t work = d->sweep.work;
    for (int i = 0; i < s->n; ++i) {
        Drawing *p = s->part + i;
        work -= d->sweep.work - p->sweep.work;
        if (!s->ok[i]) {
            if (p->sweep.work < 0) d->sweep.work = -1;
            return false;
        }
        s->sides[i] = (int)sides;
        s->marks[i] = (int)marks;
        if (sides > 1 << 22) return false;
        sides += (size_t)p->scene.n;
        marks += (size_t)p->count;
        calls += p->calls;
    }
    if ((d->sweep.work = work) < 0 || sides > 1 << 22 || calls > 2000000) return false;
    if (!marks) return true;
    d->scene.v = mem_new(sides, sizeof *d->scene.v);
    d->ink = mem_new(marks, sizeof *d->ink);
    if (!d->scene.v || !d->ink) return false;
    d->scene.n = d->scene.cap = (int)sides;
    d->count = d->cap = (int)marks;
    for (int i = 0; i < s->n; ++i) {
        const Drawing *p = s->part + i;
        d->composite |= p->composite;
        d->varying |= p->varying;
        d->translucent |= p->translucent;
    }
    s->whole = d;
    return parallel(pool, s->n, join_share, s);
}

static bool place_shares(Pool *pool, Drawing *d, const Placed *ops, int count, Shares **shares)
{
    int64_t weight = 0, done = 0;
    for (int i = 0; i < count; ++i) weight += 4 + ops[i].draw->path.n;
    int n = weight / SHARE < SHARES ? (int)(weight / SHARE) : SHARES;
    Shares *s = n > 3 && count > 3 ? mem_zero(1, sizeof *s) : NULL;
    if (!s) return place_marks(d, ops, count);
    *shares = s;
    s->ops = ops;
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
    return parallel(pool, s->n, place_share, s) && join_shares(pool, d, s);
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

// Quantize once after compositing. Round nearest with ties to even.
// Storing normalized intensities in float before the last rounding
// avoids breaking half-level ties on double summation noise.
static inline Byte quantize(double x) { return x <= 0 ? 0 : x < 1 ? (Byte)lrint(255. * (float)x) : 255; }

static inline void apply_pixel(Byte *dst, Pixel p)
{
    if (p.a <= 0) return;
    double bg = (1 - p.a) / 255.;
    dst[0] = quantize(p.r + bg * dst[0]);
    dst[1] = quantize(p.g + bg * dst[1]);
    dst[2] = quantize(p.b + bg * dst[2]);
}

static void apply_row(Byte *dst, const Pixel *line, int w)
{
    Pixel p = {0};
    for (int x = 0; x < w; ++x, dst += 3) {
        change(&p, line[x], 1);
        apply_pixel(dst, p);
    }
}

static void apply_deltas(Byte *dst, const Delta *line, int w)
{
    Delta sum = {0};
    for (int x = 0; x < w; ++x, dst += 3) {
        sum += line[x];
        Channels value = __builtin_convertvector((SignedDelta)sum, Channels) * 0x1p-30;
        Pixel c;
        memcpy(&c, &value, sizeof c);
        apply_pixel(dst, c);
    }
}

typedef struct {
    Drawing *d;
    Frame *im;
    int first_band;
} Raster;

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

static bool composite_interval(Sweep *s, const int *live, int n, const Drawing *drawing, Pixel *line, int w,
                               const Side *l, const Side *r, double y, double z, const Byte *dst, int origin)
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
                        if ((s->work -= 1) < 0) return false;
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
                if ((s->work -= (in1 - in0)) < 0) return false;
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
        if (drawing->varying) {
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
        if (drawing->varying || !last || memcmp(last, bg, 3)) {
            if ((s->work -= n) < 0) return false;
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

// The crossing of a normalized region simply toggles its paint. Keep
// active paints in display-list order and stop at the first opaque one.
static bool compose(Sweep *s, int *live, const Drawing *d, Pixel *line, int w, double y, double z, const Byte *dst,
                    int origin)
{
    int n = 0;
    Pixel old = {0};
    for (int i = 0; i < s->n; ++i) {
        const Side *e = s->v[i].e;
        int k = e->tag, j = n;
        while (j && live[j - 1] > k) --j;
        if ((s->work -= n - j) < 0) return false;
        if (j && live[j - 1] == k) {
            memmove(live + j - 1, live + j, (size_t)(n - j) * sizeof(int));
            --n;
        } else {
            memmove(live + j + 1, live + j, (size_t)(n - j) * sizeof(int));
            live[j] = k;
            ++n;
        }
        if (d->composite) {
            if (n && i + 1 < s->n && !composite_interval(s, live, n, d, line, w, e, s->v[i + 1].e, y, z, dst, origin))
                return false;
            continue;
        }
        Pixel c = {0};
        if (n) {
            c = d->ink[live[n - 1]].color;
            for (int a = n - 2; a >= 0 && c.a < 1; --a) {
                if (--s->work < 0) return false;
                c = over(c, d->ink[live[a]].color);
            }
        }
        if (c.r != old.r || c.g != old.g || c.b != old.b || c.a != old.a) {
            boundary(line, w, at_y(e, y), at_y(e, z), z - y, difference(c, old));
            old = c;
        }
    }
    return n == 0;
}

// With opaque sources only the last active paint contributes. Each
// level of this index marks the nonempty 64-bit words on the level
// below it. An entering or leaving span toggles one bit.
typedef struct {
    uint64_t *bits, *group;
    uint64_t top;
} ActiveSet;

static inline int highest(uint64_t a) { return 63 - __builtin_clzll(a); }

static Pixel solid(Color c);

static bool opaque_row(const Sweep *s, ActiveSet *set, const Drawing *d, Pixel *line, int w, double y, double z)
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
        Pixel c = owner < 0 ? (Pixel){0} : d->boxes ? solid(d->rgb[owner]) : d->ink[owner].color;
        boundary(line, w, at_y(e, y), at_y(e, z), z - y, difference(c, old));
        old = c;
    }
    return !set->top;
}

// Every new slab scans the active crossings again. Count both ends of
// each side in its own band, rather than averaging the load over the
// page. Narrow marks visit only the horizontal tiles they overlap.
// Rectangular grids share many event ordinates and need no estimate.
enum { LOADS = 64, LOAD_SIDES = 1 << 13 };
typedef struct {
    double length, change;
    int events;
} Load;
typedef struct {
    const Drawing *d;
    const Frame *im;
    int height;
    Load (*part)[LOADS];
} Loads;

static bool weigh_sides(void *arg, int part, int slot)
{
    (void)slot;
    const Loads *l = arg;
    const Drawing *d = l->d;
    const int height = l->height;
    Load band[LOADS] = {0};
    for (int i = part * LOAD_SIDES; i < d->scene.n && i < (part + 1) * LOAD_SIDES; ++i) {
        const Side *e = d->scene.v + i;
        const Material *m = d->ink + e->tag;
        double width = fmax(1. / 32., fmin(1., 2. * (m->right - m->left) / l->im->w));
        double y = fmax(0, e->y), z = fmin(l->im->h, e->end);
        if (z <= y) continue;
        int a = (int)y / height, b = ((int)ceil(z) - 1) / height;
        ++band[a].events;
        ++band[b].events;
        if (a == b) {
            band[a].length += width * (z - y);
        } else {
            band[a].length += width * ((a + 1) * height - y);
            band[b].length += width * (z - b * height);
            band[a + 1].change += width;
            band[b].change -= width;
        }
    }
    memcpy(l->part[part], band, sizeof band);
    return true;
}

static bool affordable(Pool *pool, const Drawing *d, const Frame *im)
{
    if (d->boxes || d->scene.n < 2048 || d->count < 16) return true;
    const int parts = (d->scene.n - 1) / LOAD_SIDES + 1, height = ((im->h - 1) / (LOADS * BAND) + 1) * BAND;
    Loads l = {d, im, height, mem_new((size_t)parts, sizeof *l.part)};
    if (!l.part) return false;
    (void)parallel(parts > 1 ? pool : NULL, parts, weigh_sides, &l);
    double steps = (im->h / (2. * BAND)) * d->scene.n, live = 0;
    for (int i = 0; i * height < im->h; ++i) {
        Load band = {0};
        for (int k = 0; k < parts; ++k) {
            band.length += l.part[k][i].length;
            band.change += l.part[k][i].change;
            band.events += l.part[k][i].events;
        }
        int rows = im->h - i * height < height ? im->h - i * height : height;
        live += band.change;
        double active = live + band.length / rows;
        steps += active * (rows + band.events);
    }
    mem_free(l.part);
    return steps <= 2000000. + 20000. * d->count;
}

static bool raster_band(void *arg, int job, int slot)
{
    (void)slot;
    Raster *r = arg;
    Drawing *d = r->d;
    int w = r->im->w, first = (r->first_band + job) * BAND, end = first + BAND;
    if (end > r->im->h) end = r->im->h;
    // Bound a tile by whole paint extents, never by individual
    // crossings: sides to its left can still determine winding inside.
    // Avoid revisiting the rest of the row at every vertex of a tiny
    // shape. For scattered marks the mean span is a useful tile size.
    Side *all = d->scene.v;
    int a = 0, n = 0;
    while (a < d->scene.n && all[a].end <= first) ++a;
    double widths = 0, min_x = INFINITY, max_x = -INFINITY;
    int limit = a;
    for (; limit < d->scene.n && all[limit].y < end; ++limit) {
        if (all[limit].end <= first) continue;
        if (!d->boxes) {
            const Material *m = d->ink + all[limit].tag;
            widths += m->right - m->left;
            if (m->left < min_x) min_x = m->left;
            if (m->right > max_x) max_x = m->right;
        }
        ++n;
    }
    if (!n) return true;
    int x0 = 0, x1 = w;
    if (!d->boxes && min_x < max_x) {
        if (min_x > 0) x0 = (int)floor(min_x);
        if (max_x < w) x1 = (int)ceil(max_x);
        if (x0 >= x1) return true;
    }
    int span_w = x1 - x0, tile = span_w;
    if (!d->boxes && n > 256 && widths < .35 * n * span_w) {
        tile = (int)(widths / n) + 1;
        if (tile < 32) tile = 32;
        if (tile * 32 < span_w) tile = (span_w + 31) / 32;
    }
    Sweep sweep = {.work = 50000000};
    Side *part = (tile < span_w || x0 > 0) ? mem_new((size_t)n, sizeof *part) : NULL;
    Pixel *line = mem_new((size_t)tile + 1, sizeof *line);
    bool indexed = !d->composite && !d->translucent && d->count <= (1 << 18);
    ActiveSet set = {0};
    int *live = NULL;
    if (indexed) {
        set.bits = mem_zero((d->count + 63) / 64, sizeof(uint64_t));
        set.group = mem_zero((d->count + 4095) / 4096, sizeof(uint64_t));
    } else live = mem_new((size_t)d->count, sizeof *live);
    bool ok = (indexed ? set.bits && set.group : live != NULL) && line;
    if ((tile < span_w || x0 > 0) && !part) ok = false;
    for (int x = x0; ok && x < x1; x += tile) {
        int width = tile < x1 - x ? tile : x1 - x;
        sweep.n = 0;
        sweep.input[0] = (Stream){all + a, 0, limit - a};
        if (part) {
            int k = 0;
            for (int i = a; i < limit; ++i) {
                if (all[i].end <= first) continue;
                const Material *m = d->ink + all[i].tag;
                if (m->right <= x || m->left >= x + width) continue;
                part[k] = all[i];
                part[k++].x -= x;
            }
            if (!k) continue;
            sweep.input[0] = (Stream){part, 0, k};
        }
        for (int row = first; ok && row < end; ++row) {
            Byte *dst = r->im->data + ((size_t)row * w + x) * 3;
            memset(line, 0, (width + 1) * sizeof *line);
            for (double y = row; y < row + 1;) {
                double z = row + 1;
                if (!slab(&sweep, y, &z) || !(indexed ? opaque_row(&sweep, &set, d, line, width, y, z)
                                                      : compose(&sweep, live, d, line, width, y, z, dst, x))) {
                    ok = false;
                    break;
                }
                y = z;
            }
            if (ok) apply_row(dst, line, width);
        }
    }
    mem_free(part);
    mem_free(sweep.v);
    mem_free(line);
    mem_free(live);
    mem_free(set.group);
    mem_free(set.bits);
    return ok;
}

// When each covering paint is opaque and extends the previous clip,
// the last color seen at a point is final as soon as the point leaves
// the visible region. Resolve that difference during intersection.
// Only two generations of geometry need to be kept alive.
// Look ahead a bounded distance to share the same flattened paths
// across workers. An index into each sorted table skips all sides that
// have already ended. Each band retains only its current intersection.
enum { BLOCK = 128, MAX_BANDS = 128 };
typedef struct {
    Outline shape;
    int pos[MAX_BANDS];
} Layer;

typedef struct {
    Outline current, next;
    Sweep sweep;
    Sheet dst;
    double left, right;
    int last;
} Strip;

typedef struct {
    Layer *layers;
    Strip *strips;
    Builder *flat;
    const Coat *ops;
    Frame *im;
    Box box;
    Matrix base;
    int first, height, bands, begin, count;
} Stack;

static bool prepare_layer(void *ctx, int job, int slot)
{
    Stack *s = ctx;
    const Clip *c = s->ops[s->begin + job].clip;
    Layer *l = s->layers + job;
    Outline *p = &l->shape;
    if (!shape_edges(p, s->flat + slot, c->path, concat(s->base, c->ctm), s->box, NULL)) return false;
    int j = 0;
    for (int i = 0; i < s->bands; ++i) {
        double y = s->first + i * s->height;
        while (j < p->n && p->v[j].end <= y) ++j;
        l->pos[i] = j;
    }
    return true;
}

static void measure_strip(Strip *b)
{
    double left = INFINITY, right = -INFINITY;
    for (int i = 0; i < b->current.n; ++i) {
        const Side *e = b->current.v + i;
        double x = e->x, u = at_y(e, e->end);
        if (x < left) left = x;
        if (u < left) left = u;
        if (x > right) right = x;
        if (u > right) right = u;
    }
    b->left = left;
    b->right = right;
}

// If every side misses the open bounding box the winding is
// constant across it, unless an omitted horizontal edge spans the
// box. That would require endpoints on both sides within this band.
// Otherwise it is enough to count one horizontal section.
static bool contains_strip(const Outline *p, Strip *b, int rule)
{
    int winding = 0, ends = 0;
    double top = b->dst.first, end = b->last;
    for (int i = 0; i < p->n && p->v[i].y < end; ++i) {
        const Side *e = p->v + i;
        if (e->end <= top) continue;
        if (b->left > b->right) measure_strip(b);
        double x = e->y <= top ? at_y(e, top) : e->x;
        double u = at_y(e, e->end < end ? e->end : end);
        bool left = x <= b->left && u <= b->left;
        if (!left && (x < b->right || u < b->right)) return false;
        if (left && e->y <= top) winding += e->tag / 2;
        if (e->y > top || e->end < end) {
            ends |= left ? 1 : 2;
            if (ends == 3) return false;
        }
    }
    return (winding & rule) != 0;
}

// If a band is cut by two noncrossing sides, intersect by clamping
// each boundary x(y) to [L(y), R(y)]. At each y, projecting the signed
// endpoints this way preserves their order, including cancellations.
// Only displacements contribute to the difference painted in this step.
static bool projected_piece(Outline *p, const Side *src, const Side *wall, double lo, double hi, int *last,
                            const Sheet *prior)
{
    if (hi <= lo) return true;
    if (!wall) return push_side(p, (Side){lo, hi, at_y(src, lo), src->slope, src->tag});
    if (prior) {
        paint_side(prior, src, lo, hi, src->tag);
        paint_side(prior, wall, lo, hi, -src->tag);
    }
    int *idx = last + (src->tag > 0);
    if (*idx >= 0 && p->v[*idx].end == lo) {
        p->v[*idx].end = hi;
        return true;
    }
    *idx = p->n;
    return push_side(p, (Side){lo, hi, at_y(wall, lo), wall->slope, src->tag});
}

static bool project(Strip *b, const Side *left, const Side *right, const Sheet *prior)
{
    int saved[4] = {-1, -1, -1, -1};
    Outline *p = &b->next;
    p->n = 0;
    bool split = false;
    b->sweep.work -= b->current.n;
    if (b->sweep.work < 0) return false;
    for (int i = 0; i < b->current.n; ++i) {
        const Side *e = b->current.v + i;
        double y = e->y, z = e->end;
        double a = e->x, u = at_y(e, z);
        double la = at_y(left, y), lz = at_y(left, z);
        double ra = at_y(right, y), rz = at_y(right, z);
        if (a >= la && u >= lz && a <= ra && u <= rz) {
            if (!push_side(p, *e)) return false;
        } else if (a <= la && u <= lz) {
            if (!projected_piece(p, e, left, y, z, saved, prior)) return false;
        } else if (a >= ra && u >= rz) {
            if (!projected_piece(p, e, right, y, z, saved + 2, prior)) return false;
        } else {
            split = true;
            double lo = y, hi = z;
            if (a < la || a > ra) {
                bool lower = a < la;
                double d = lower ? la - a : a - ra, f = lower ? u - lz : rz - u;
                lo = fmin(z, y + (z - y) * (d / (d + f)));
                if (!projected_piece(p, e, lower ? left : right, y, lo, saved + (lower ? 0 : 2), prior)) return false;
            }
            if (u < lz || u > rz) {
                double d = u < lz ? lz - u : u - rz, f = u < lz ? a - la : ra - a;
                hi = z - (z - y) * (d / (d + f));
                if (hi < lo) hi = lo;
            }
            if (!projected_piece(p, e, NULL, lo, hi, NULL, prior)) return false;
            if (hi < z && !projected_piece(p, e, u < lz ? left : right, hi, z, saved + (u < lz ? 0 : 2), prior))
                return false;
        }
    }
    // Only the newly split pieces can arrive out of order.
    if (split)
        for (int i = 1; i < p->n; ++i) {
            if (p->v[i - 1].y <= p->v[i].y) continue;
            Side v = p->v[i];
            int j = i;
            while (j && p->v[j - 1].y > v.y) {
                p->v[j] = p->v[j - 1];
                --j;
            }
            p->v[j] = v;
            if ((b->sweep.work -= i - j) < 0) return false;
        }
    return true;
}

static bool step_strip(Strip *b, Outline *path, int rule, const Sheet *prior)
{
    const Side *l = NULL, *r = NULL;
    int first = b->dst.first, z = b->last;
    for (int i = 0; i < path->n && path->v[i].y < z; ++i) {
        const Side *e = path->v + i;
        if (e->end <= first) continue;
        if (e->y > first || e->end < z || r) goto general;
        if (l) r = e;
        else l = e;
    }
    if (r && l->tag == -r->tag) {
        if (at_y(l, first) > at_y(r, first)) {
            const Side *t = l;
            l = r;
            r = t;
        }
        if (at_y(l, z) <= at_y(r, z)) return project(b, l, r, prior);
    }
general:
    // Only the winding within the current strip can affect its next
    // intersection. A side that stays to its right contributes nothing.
    // Replace full-height sides to the left by their signed sum.
    if (b->left <= b->right) {
        Side v[33];
        Outline near = {v + 1, 0, 32};
        int winding = 0;
        for (int i = 0; i < path->n && path->v[i].y < z; ++i) {
            const Side *e = path->v + i;
            if (e->end <= first) continue;
            double x = e->y < first ? at_y(e, first) : e->x;
            double u = at_y(e, e->end < z ? e->end : z);
            if (x >= b->right && u >= b->right) continue;
            if (e->y <= first && e->end >= z && x <= b->left && u <= b->left) {
                winding += e->tag / 2;
                continue;
            }
            if (near.n == 32) goto all;
            near.v[near.n++] = *e;
        }
        if (near.n == 1 && near.v->y <= first && near.v->end >= z) {
            bool before = (winding & rule) != 0;
            bool after = ((winding + near.v->tag / 2) & rule) != 0;
            if (before != after) {
                Side outside = {first, z, before ? -INFINITY : INFINITY, 0, 0};
                return project(b, before ? &outside : near.v, before ? near.v : &outside, prior);
            }
        }
        if (winding) {
            *--near.v = (Side){fmin(first, path->v->y), z, b->left, 0, 2 * winding};
            ++near.n;
        }
        return cut(&b->sweep, &b->current, &near, rule, &b->next, prior, z, NULL);
    }
all:
    return cut(&b->sweep, &b->current, path, rule, &b->next, prior, z, NULL);
}

static bool narrow(Strip *b, Outline *path, int rule, const Sheet *prior)
{
    if (contains_strip(path, b, rule)) return true;
    if (!step_strip(b, path, rule, prior)) return false;
    Outline tmp = b->current;
    b->current = b->next;
    b->next = tmp;
    b->left = INFINITY;
    b->right = -INFINITY;
    return true;
}

static bool finish_strip(Strip *b, Box box, const Coat *coat, const Outline *path, int rule);

static bool intersect_strip(void *ctx, int job, int slot)
{
    (void)slot;
    Stack *s = ctx;
    Strip *b = s->strips + job;
    for (int i = 0; b->current.n && i < s->count; ++i) {
        const Layer *l = s->layers + i;
        int skip = l->pos[job];
        Outline path = l->shape;
        if (skip) {
            path.v += skip;
            path.n -= skip;
        }
        const Coat *op = s->ops + s->begin + i;
        int rule = op->clip->even ? 1 : -1;
        if (s->begin + i && op[-1].marks) {
            if (!finish_strip(b, s->box, op - 1, &path, rule)) return false;
        } else if (!narrow(b, &path, rule, s->begin + i ? &b->dst : NULL)) return false;
        Color c = op->ink;
        b->dst.ink = (Pixel){c.r, c.g, c.b, 1};
    }
    return true;
}

static void complete_strip(Frame *im, Strip *b)
{
    int w = im->w;
    for (int i = 0; i < b->current.n; ++i) {
        Side *e = b->current.v + i;
        paint_side(&b->dst, e, e->y, e->end, e->tag);
    }
    for (int y = b->dst.first; y < b->last; ++y)
        apply_deltas(im->data + (size_t)y * w * 3, b->dst.pixels + (size_t)(y - b->dst.first) * (w + 1), w);
}

static bool paint_stack(Pool *pool, Frame *im, Box window, Matrix base, const Coat *ops, int count)
{
    int w = im->w, workers = count > BLOCK ? pool_threads(pool) : 1;
    int start = (int)window.y0, end = (int)ceil(window.y1);
    int rows = (1 << 22) / (w + 1);
    if (rows > end - start) rows = end - start;
    int block = count < BLOCK ? count : BLOCK;
    Stack s = {.base = base, .im = im, .ops = ops};
    s.layers = mem_zero((size_t)block, sizeof *s.layers);
    s.flat = mem_zero((size_t)workers, sizeof *s.flat);
    s.height = (rows + MAX_BANDS - 1) / MAX_BANDS;
    if (s.height < BAND) s.height = BAND;
    if (count <= BLOCK) s.height = rows;
    int bands = (rows + s.height - 1) / s.height;
    s.strips = mem_zero((size_t)bands, sizeof *s.strips);
    Delta *pixels = mem_new((size_t)rows * (w + 1), sizeof *pixels);
    bool ok = s.layers && s.strips && s.flat && pixels;
    int64_t budget = INT64_C(4000000000);
    for (int first = start; ok && first < end; first += rows) {
        int last = first + rows < end ? first + rows : end;
        s.first = first;
        s.box = window;
        s.box.y0 = fmax(first, window.y0);
        s.box.y1 = fmin(last, window.y1);
        s.bands = (last - first + s.height - 1) / s.height;
        memset(pixels, 0, (size_t)(last - first) * (w + 1) * sizeof *pixels);
        for (int i = 0; ok && i < s.bands; ++i) {
            Strip *b = s.strips + i;
            int y = first + i * s.height;
            b->dst = (Sheet){.w = w, .first = y, .pixels = pixels + (size_t)(y - first) * (w + 1)};
            b->last = y + s.height < last ? y + s.height : last;
            b->left = window.x0;
            b->right = window.x1;
            double lo = fmax(y, window.y0), hi = fmin(b->last, window.y1);
            b->current.n = 0;
            ok = push_side(&b->current, (Side){lo, hi, b->left, 0, 1}) &&
                 push_side(&b->current, (Side){lo, hi, b->right, 0, -1});
        }
        for (int k = 0; ok && k < count; k += block) {
            s.begin = k;
            s.count = count - k < block ? count - k : block;
            const int64_t allowance = 100000000;
            for (int i = 0; i < s.bands; ++i) s.strips[i].sweep.work = allowance;
            ok = parallel(workers > 1 ? pool : NULL, s.count, prepare_layer, &s) &&
                 parallel(workers > 1 ? pool : NULL, s.bands, intersect_strip, &s);
            int remaining = 0;
            for (int i = 0; i < s.bands; ++i) {
                budget -= allowance - s.strips[i].sweep.work;
                remaining += s.strips[i].current.n != 0;
            }
            if (budget < 0) ok = false;
            if (!remaining) break;
        }
        if (ops[count - 1].marks)
            for (int i = 0; ok && i < s.bands; ++i) ok = finish_strip(s.strips + i, s.box, ops + count - 1, NULL, 0);
        if (ok)
            for (int i = 0; i < s.bands; ++i) complete_strip(im, s.strips + i);
    }
    if (s.strips)
        for (int i = 0; i < bands; ++i) {
            mem_free(s.strips[i].sweep.v);
            mem_free(s.strips[i].current.v);
            mem_free(s.strips[i].next.v);
        }
    if (s.flat)
        for (int i = 0; i < workers; ++i) clear_path(s.flat + i);
    if (s.layers)
        for (int i = 0; i < block; ++i) mem_free(s.layers[i].shape.v);
    mem_free(s.layers);
    mem_free(s.flat);
    mem_free(s.strips);
    mem_free(pixels);
    return ok;
}

// A stack of star-shaped clips sharing a kernel point has one live
// boundary per ray from that point. Split it into angular sectors. In
// each sector we merge two polylines, keeping the nearer one. At every
// switch they meet at the ordinary Cartesian line intersection. There is
// no angular sampling, and no need to intersect the distant sides again.
//
// The ink just outside a boundary is fixed when it is introduced. Its
// inside ink is known when it is cut away, or at the end of the stack.
// Integrate that color difference once, on the actual exposed segment.
// The radial seams cancel between adjacent sectors.
enum { FACE = 16, SECTORS = 4 * FACE, ARC_LEVEL = 2 };
typedef struct {
    Point a, b, c, d;
    int pieces;
} Arc;
// Most sectors reject a piece from its chord alone. Keep shared
// endpoints together and fetch controls only for surviving curves.
typedef struct {
    Point p;
    int pieces;
    bool chord_inside;
} ArcEnd;
typedef struct {
    Point b, c;
} Controls;
typedef struct {
    int first[SECTORS];
    int n, cap, ink, last, steps;
    ArcEnd *v;
    Controls *controls;
} FanPath;
typedef struct {
    Point p;
    int outside;
} Knot;
typedef struct {
    Delta *diff;
    int lo, hi;
} FanRow;
typedef struct {
    Point start, end, normal, cap[2];
    double limit;
    Knot *old, *next;
    Point *points;
    Budget *scratch;
    int n, knots, room;
    FanRow *row;
    Arena pixels;
    Outline marks;
    int64_t work;
} Sector;
typedef struct {
    Strip *v;
    int count;
    bool live;
    int64_t work;
} Parts;
typedef struct {
    Lexer code;
    Matrix base;
} FanCode;
typedef struct {
    const Coat *ops;
    const FanCode *slice;
    Budget *scratch;
    Frame *im;
    Point origin;
    Box box;
    Matrix base;
    FanPath *path;
    Sector *sector;
    Channels *color;
    Delta *lines;
    int begin, count, depth, total, offset, block;
    bool mixed, more;
    struct FanReader *reader;
    Sheet extra;
    Parts tail;
    int last;
} Fan;

static bool fan_marks(Fan *f);
static bool read_tail(Fan *f, int first, int end);
static void drop_parts(Parts *p);

// A partial paint, or the remaining stack when the kernel disappears,
// needs the actual area on which this color would have been visible.
static inline bool needs_outline(const Fan *f, int k)
{
    if (f->slice) return k == f->depth;
    return k && (f->ops[k - 1].marks || (k == f->depth && k < f->total));
}

static inline double cross(Point a, Point b) { return a.x * b.y - a.y * b.x; }
static inline double dot(Point a, Point b) { return a.x * b.x + a.y * b.y; }
static inline Point sub(Point a, Point b) { return (Point){a.x - b.x, a.y - b.y}; }
static inline Point middle(Point a, Point b) { return (Point){.5 * (a.x + b.x), .5 * (a.y + b.y)}; }
static inline Point between(Point a, Point b, double t)
{ return (Point){a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t}; }

static Point ray(int sector)
{
    double t = (sector % FACE) * (2. / FACE) - 1;
    switch (sector / FACE) {
    case 0: return (Point){1, t};
    case 1: return (Point){-t, 1};
    case 2: return (Point){-1, -t};
    default: return (Point){t, -1};
    }
}

static int sector_of(Point p)
{
    double t;
    int face;
    if (fabs(p.x) >= fabs(p.y)) {
        face = p.x > 0 ? 0 : 2;
        t = p.y / p.x;
    } else {
        face = p.y > 0 ? 1 : 3;
        t = -p.x / p.y;
    }
    return (face * FACE + (int)((1 + t) * (FACE / 2))) % SECTORS;
}

// Match flatten()'s chord criterion at 1/512 device pixel.
static inline bool flat_arc(Arc e)
{
    double x = 3 * e.b.x - 2 * e.a.x - e.d.x, y = 3 * e.b.y - 2 * e.a.y - e.d.y;
    double u = 3 * e.c.x - e.a.x - 2 * e.d.x, v = 3 * e.c.y - e.a.y - 2 * e.d.y;
    return x * x + y * y <= 1. / 16384 && u * u + v * v <= 1. / 16384;
}

// On [t,t+h] the two errors in flat_arc are -h^2 times P''/2
// at t+h/3 and t+2h/3. Its norm is convex so bounding the two
// endpoints certifies all chords, including non-dyadic steps.
static int uniform_pieces(Point a, Point b, Point c, Point d)
{
    Point p = {3 * (a.x - 2 * b.x + c.x), 3 * (a.y - 2 * b.y + c.y)};
    Point q = {3 * (b.x - 2 * c.x + d.x), 3 * (b.y - 2 * c.y + d.y)};
    double hi = fmax(dot(p, p), dot(q, q));
    if (!(hi < 0x1p26)) return 0;
    return (int)sqrt(sqrt(hi * 16384.)) + 1;
}

static inline void split_arc(Arc e, Arc *l, Arc *r)
{
    Point a = middle(e.a, e.b), b = middle(e.b, e.c), c = middle(e.c, e.d);
    Point d = middle(a, b), g = middle(b, c), m = middle(d, g);
    *l = (Arc){e.a, a, d, m, e.pieces / 2};
    *r = (Arc){m, g, c, e.d, e.pieces / 2};
}

static inline bool index_piece(FanPath *p, Point d, int pieces, bool inside)
{
    // Keep each indexed piece plus a sector strictly below a half
    // turn so that cross products suffice for all angular comparisons.
    ArcEnd *e = p->v + p->n;
    double turn = cross(e->p, d);
    if (p->n == p->cap || turn <= 0 || dot(e->p, d) < -2 * turn) return false;
    int i = p->last, j = sector_of(d);
    while (i != j) {
        i = (i + 1) % SECTORS;
        if (++p->steps > SECTORS) return false;
        p->first[i] = p->n;
    }
    p->last = j;
    e->pieces = pieces;
    e->chord_inside = inside;
    p->v[++p->n].p = d;
    return true;
}

static bool index_arc(FanPath *p, Arc e, int level)
{
    if (level && !flat_arc(e)) {
        Arc l, r;
        split_arc(e, &l, &r);
        return index_arc(p, l, level - 1) && index_arc(p, r, level - 1);
    }
    // Check each indexed arc after subdivision. A whole cubic may
    // span half a turn even though every child is angularly monotone.
    if (cross(e.a, e.d) <= 1e-10 || cross(e.a, e.c) < 0 || cross(e.b, e.d) < 0 || cross(e.a, e.b) < 0 ||
        cross(e.b, e.c) < 0 || cross(e.c, e.d) < 0)
        return false;
    e.pieces = uniform_pieces(e.a, e.b, e.c, e.d);
    Point chord = sub(e.d, e.a);
    bool inside = e.pieces == 1 || (cross(chord, sub(e.b, e.a)) <= 0 && cross(chord, sub(e.c, e.a)) <= 0);
    if (!index_piece(p, e.d, e.pieces, inside)) return false;
    if (e.pieces != 1) p->controls[p->n - 1] = (Controls){e.b, e.c};
    return true;
}

// Between paints allow only operations that leave no visible state.
// In particular an empty marked content sequence can have a properties
// dictionary, and an empty graphics save cannot pop an outer clip.
static bool fan_begin(Lexer *s, Builder *path)
{
    while (spaces(s) && s->p < s->end) {
        if (quick_op(s, 'q')) {
            while (!quick_op(s, 'Q')) {
                double x, y, z;
                if (!quick_number(s, &x) || x < 0) return false;
                if (quick_op(s, 'w')) continue;
                if (x > 1) return false;
                if (quick_op(s, 'g') || quick_op(s, 'G')) continue;
                if (!quick_pair(s, &y, &z) || y < 0 || y > 1 || z < 0 || z > 1) return false;
                Obj op = token(s);
                if (!word(op, "rg") && !word(op, "RG")) return false;
            }
        } else if (*s->p == 'B') {
            Obj op = token(s);
            if (word(op, "BT")) {
                if (!word(token(s), "ET")) return false;
            } else if (!word(op, "BX") || !word(token(s), "EX")) return false;
        } else if (*s->p == '/') {
            Obj tag = token(s), op = object(s);
            if (tag.kind != NAME) return false;
            if (word(op, "ri") || word(op, "MP")) continue;
            if (op.kind == DICT || op.kind == NAME) {
                if (!word(token(s), "BDC")) return false;
            } else if (!word(op, "BMC")) return false;
            if (!word(token(s), "EMC")) return false;
        } else {
            Matrix m;
            if (!quick_pair(s, &m.a, &m.b)) return false;
            if (path && quick_op(s, 'm')) return vertex(path, MOVE, m.a, m.b);
            if (!quick_pair(s, &m.c, &m.d)) return false;
            if (path && s->p < s->end) {
                Lexer at = *s;
                if (word(token(&at), "re")) {
                    *s = at;
                    return rectangle(path, m.a, m.b, m.c, m.d);
                }
            }
            if (!quick_pair(s, &m.e, &m.f) || !word(token(s), "cm") || m.a != 1 || m.d != 1 || m.b || m.c || m.e || m.f)
                return false;
        }
    }
    return !path && s->p == s->end;
}

static bool read_rectangle(Lexer *s, Box *box, bool *reverse)
{
    Point a, b;
    if (!quick_pair(s, &a.x, &a.y)) return false;
    if (quick_op(s, 'm')) {
        Vertex v[4] = {{a, MOVE}};
        for (int i = 1; i < 4; ++i) {
            if (!quick_pair(s, &v[i].p.x, &v[i].p.y) || !quick_op(s, 'l')) return false;
            v[i].verb = LINE;
        }
        quick_op(s, 'h');
        if (!path_box((Path){v, 4}, box)) return false;
        if (reverse) *reverse = cross(sub(v[1].p, a), sub(v[2].p, a)) < 0;
    } else {
        if (!quick_pair(s, &b.x, &b.y) || !word(token(s), "re") || !b.x || !b.y) return false;
        *box = (Box){a.x, a.y, a.x + b.x, a.y + b.y};
        if (reverse) *reverse = (b.x < 0) != (b.y < 0);
    }
    return true;
}

static bool fan_cover(Lexer *s, Matrix base, Box window)
{
    Box box;
    return axial(base) && read_rectangle(s, &box, NULL) && covers_window(mapped_box(base, box), window);
}

// The initial fill color and the last paint covering the full window
// can differ. Carry both over a split between setup and content streams.
typedef struct {
    Color fill, ground;
} Paper;

static bool fan_setup(Lexer *s, Matrix *base, Box window, Paper *paper)
{
    Matrix ctm = IDENTITY, page = *base;
    for (int i = 0; i < 64; ++i) {
        Lexer p = *s;
        double v[6];
        int n = 0;
        while (n < 6 && quick_number(&p, v + n)) ++n;
        if (n == 6 && word(token(&p), "cm")) {
            ctm = concat(ctm, (Matrix){v[0], v[1], v[2], v[3], v[4], v[5]});
            *base = concat(page, ctm);
            if (!matrix_ok(ctm) || !matrix_ok(*base)) return false;
        } else if ((n == 1 && quick_op(&p, 'g')) || (n == 3 && word(token(&p), "rg"))) {
            for (int j = 0; j < n; ++j)
                if (v[j] < 0 || v[j] > 1) return false;
            paper->fill = n == 1 ? (Color){v[0], v[0], v[0]} : (Color){v[0], v[1], v[2]};
        } else {
            p = *s;
            if (!fan_cover(&p, *base, window)) break;
            Obj op = token(&p);
            if (word(op, "W") || word(op, "W*")) {
                if (!quick_op(&p, 'n')) return false;
            } else if (word(op, "f") || word(op, "f*")) paper->ground = paper->fill;
            else break;
        }
        *s = p;
    }
    return true;
}

// A slice must describe exactly one closed contour, its clip and one
// covering, opaque DeviceRGB fill. Control points and traversal order are
// checked by the same angular indexer used for interpreted paths.
static bool fan_slice(Lexer s, Builder *b, Matrix base, Box window, Color *ink, bool *even)
{
    if (!fan_begin(&s, b)) return false;
    while (spaces(&s) && s.p < s.end && *s.p != 'h' && *s.p != 'W') {
        Point a, c, d;
        if (!quick_pair(&s, &a.x, &a.y)) return false;
        if (quick_op(&s, 'l')) {
            if (!vertex(b, LINE, a.x, a.y)) return false;
            continue;
        }
        if (!quick_pair(&s, &c.x, &c.y)) return false;
        if (quick_op(&s, 'v')) {
            d = c;
            c = a;
            a = b->v[b->n - 1].p;
        } else if (quick_op(&s, 'y')) d = c;
        else if (!quick_pair(&s, &d.x, &d.y) || !quick_op(&s, 'c')) return false;
        if (!cubic(b, a, c, d)) return false;
    }
    if (quick_op(&s, 'h') && !close_path(b)) return false;
    Obj clip = token(&s);
    if ((!word(clip, "W") && !word(clip, "W*")) || !quick_op(&s, 'n') || !spaces(&s) || s.p == s.end) return false;
    if (even) *even = word(clip, "W*");
    bool cs = *s.p == '/';
    if (cs && (!name(token(&s), "DeviceRGB") || !word(token(&s), "cs"))) return false;
    if (!quick_pair(&s, &ink->r, &ink->g) || !quick_number(&s, &ink->b) || ink->r < 0 || ink->r > 1 || ink->g < 0 ||
        ink->g > 1 || ink->b < 0 || ink->b > 1)
        return false;
    Obj color = token(&s);
    if (cs ? !word(color, "sc") && !word(color, "scn") : !word(color, "rg")) return false;
    Box box;
    if (!read_rectangle(&s, &box, NULL)) return false;
    // In a turned coordinate system, a fill which contains every
    // control point of the new clip covers the whole surviving area.
    if (!axial(base) || !covers_window(mapped_box(base, box), window)) {
        box = mapped_box(IDENTITY, box);
        for (int i = 0; i < b->n; ++i) {
            Point q = b->v[i].p;
            if (q.x < box.x0 || q.x > box.x1 || q.y < box.y0 || q.y > box.y1) return false;
        }
    }
    Obj fill = token(&s);
    return s.p == s.end && (word(fill, "f") || word(fill, "f*"));
}

static bool prepare_fan(Fan *f, int job, Builder *builder)
{
    int k = f->begin + job;
    Color ink;
    Matrix m = f->base;
    Path path;
    if (f->slice) {
        builder->n = 0;
        FanCode layer = f->slice[k - f->offset];
        m = layer.base;
        if (!fan_slice(layer.code, builder, m, f->box, &ink, NULL)) return false;
        path = view_path(builder);
    } else {
        const Coat *op = f->ops + k;
        path = op->clip->path;
        m = concat(m, op->clip->ctm);
        ink = op->ink;
    }
    int n = path.n;
    if (n < 3 || !matrix_ok(m)) return false;
    // At most four indexed pieces replace the three vertices of a
    // cubic. Reuse each slot across blocks, regardless of path length.
    FanPath *out = f->path + job;
    size_t need = (size_t)n + (n - 1) / 3;
    if (need > INT_MAX) return false;
    if (need > (size_t)out->cap) {
        size_t stride = sizeof(ArcEnd) + sizeof(Controls) + sizeof(Point);
        if (need + 1 > f->scratch->limit / stride) return false;
        ArcEnd *v = budget_resize(f->scratch, out->v, (need + 1) * stride);
        if (!v) return false;
        out->v = v;
        out->cap = (int)need;
        out->controls = (Controls *)(v + need + 1);
    }
    Point *q = (Point *)(out->controls + out->cap);
    int dir = 0;
    for (int i = 0; i < n; ++i) {
        Vertex a = path.v[i];
        if ((a.verb == MOVE) != (i == 0)) return false;
        if (a.verb == CURVE && (i < 3 || path.v[i - 1].verb != CONTROL || path.v[i - 2].verb != CONTROL)) return false;
        if (a.verb == CONTROL &&
            (i + 1 == n || (path.v[i + 1].verb != CURVE &&
                            (i + 2 == n || path.v[i + 1].verb != CONTROL || path.v[i + 2].verb != CURVE))))
            return false;
        Point p = map(m, a.p.x, a.p.y);
        q[i] = sub(p, f->origin);
        double r = dot(q[i], q[i]);
        if (!(r > 1e-8 && r < 1e12)) return false;
    }
    // Require one consistently oriented turn, including ALL controls.
    // The pairwise cross products on a cubic then have the same sign,
    // so de Casteljau subdivision preserves the order of the rays.
    for (int i = 0; i < n; ++i) {
        Point a = q[i], b = q[i + 1 == n ? 0 : i + 1];
        if (a.x == b.x && a.y == b.y) continue;
        double d = cross(a, b);
        if (!dir) dir = d > 0 ? 1 : -1;
        if (dir * d <= 1e-10) return false;
    }
    if (!dir) return false;
    out->n = out->steps = 0;
    out->v[0].p = q[dir > 0 ? 0 : n - 1];
    out->last = sector_of(out->v[0].p);
    for (int j = 0; j < n;) {
        int i = dir > 0 ? j : n - 1 - j;
        int next = j + 1 == n ? (dir > 0 ? 0 : n - 1) : i + dir;
        Point a = q[i], b = q[next];
        if (j + 1 < n && path.v[next].verb == CONTROL) {
            if (j + 3 >= n || path.v[i + 2 * dir].verb != CONTROL) return false;
            Point u = q[i + 2 * dir], d = q[i + 3 * dir];
            Arc e = {a, b, u, d, 0};
            if (!index_arc(out, e, ARC_LEVEL)) return false;
            j += 3;
        } else {
            if ((a.x != b.x || a.y != b.y) && !index_piece(out, b, 1, true)) return false;
            ++j;
        }
    }
    f->color[k + 1] = f->mixed && needs_outline(f, k + 1) ? (Channels){0} : (Channels){ink.r, ink.g, ink.b, 1};
    return out->steps == SECTORS;
}

static bool index_fan(void *arg, int job, int slot)
{
    (void)slot;
    Fan *f = arg;
    int first = job * BAND, end = first + BAND;
    if (end > f->count) end = f->count;
    Builder b = {0};
    bool ok = true;
    for (int i = first; ok && i < end; ++i) {
        ok = prepare_fan(f, i, &b);
        if (!ok && f->slice) {
            // The common center may have left this path. Stop at
            // this layer and reparse it with the general clip sweep.
            f->path[i].n = -1;
            ok = true;
            break;
        }
    }
    clear_path(&b);
    return ok;
}

// Sector sizes depend on the actual distribution of the vertices.
// Keep two reusable fronts and one incoming polyline. A merge can add
// at most one intersection between consecutive input angles, so twice
// the sum of their sizes also bounds all new knots.
static inline bool front_space(Sector *s, int n)
{
    if (n <= s->knots) return true;
    int cap = n > 2 * s->knots ? n : 2 * s->knots;
    Knot *a = budget_resize(s->scratch, s->old, (size_t)cap * sizeof *a);
    if (!a) return false;
    s->old = a;
    Knot *b = budget_resize(s->scratch, s->next, (size_t)cap * sizeof *b);
    if (!b) return false;
    s->next = b;
    s->knots = cap;
    return true;
}

static inline bool chord_space(Sector *s, int n)
{
    if (n <= s->room) return true;
    if (n > s->work) return false;
    int cap = n > 2 * s->room ? n : 2 * s->room;
    Point *p = budget_resize(s->scratch, s->points, (size_t)cap * sizeof *p);
    if (!p) return false;
    s->points = p;
    s->room = cap;
    return true;
}

// Retain just the chords that meet this wedge. Its limiting rays can
// cut the start and end chords, but cannot split any interior chord.
static bool adaptive_chords(Sector *s, Arc e, int *n, int level)
{
    if (!flat_arc(e)) {
        if (level >= 18) return false;
        Arc l, r;
        split_arc(e, &l, &r);
        if (cross(s->start, l.d) > 0 && !adaptive_chords(s, l, n, level + 1)) return false;
        if (cross(s->end, r.a) < 0 && !adaptive_chords(s, r, n, level + 1)) return false;
        return true;
    }
    if (!chord_space(s, *n + 2)) return false;
    if (!*n) s->points[(*n)++] = e.a;
    s->points[(*n)++] = e.d;
    return true;
}

static inline Point arc_point(Point a, Point b, Point c, Point d, double t)
{ return (Point){a.x + t * (b.x + t * (c.x + t * d.x)), a.y + t * (b.y + t * (c.y + t * d.y))}; }

static inline bool fan_chords(Sector *s, Arc e, int *n)
{
    if (!e.pieces) return adaptive_chords(s, e, n, ARC_LEVEL);
    Point b = {3 * (e.b.x - e.a.x), 3 * (e.b.y - e.a.y)};
    Point c = {3 * (e.c.x - e.b.x) - b.x, 3 * (e.c.y - e.b.y) - b.y};
    Point d = {e.d.x - e.a.x - b.x - c.x, e.d.y - e.a.y - b.y - c.y};
    double step = 1. / e.pieces;
    int first = 0, last = e.pieces;
    Point a = e.a, z = e.d;
    // The chord predicts where a limiting ray cuts a long uniform
    // subdivision. Only discard points after evaluating the actual
    // curve at that knot and checking the sign. Angular monotonicity
    // then certifies the entire discarded range.
    if (e.pieces >= 8) {
        double x = cross(s->start, e.a), y = cross(s->end, e.d);
        if (!*n && x < 0) {
            int k = (int)(e.pieces * x / (x - cross(s->start, e.d))) - 1;
            if (k > 0) {
                Point p = arc_point(e.a, b, c, d, k * step);
                if (cross(s->start, p) <= 0) {
                    a = p;
                    first = k;
                }
            }
        }
        if (y > 0) {
            int k = e.pieces - (int)(e.pieces * y / (y - cross(s->end, e.a))) + 1;
            if (k < e.pieces && k > first) {
                Point p = arc_point(e.a, b, c, d, k * step);
                if (cross(s->end, p) >= 0) {
                    z = p;
                    last = k;
                }
            }
        }
    }
    if (!chord_space(s, *n + 1 + (last - first))) return false;
    Point *v = s->points;
    if (!*n) v[(*n)++] = a;
    Point *p = v + *n;
    for (int i = first + 1; i < last; ++i) p[i - first - 1] = arc_point(e.a, b, c, d, i * step);
    *n += last - first;
    v[*n - 1] = z;
    return true;
}

static inline Point on_ray(Point a, Point b, Point r)
{
    double l = cross(r, a), h = cross(r, b);
    return between(a, b, l / (l - h));
}

// Only rows reached by an exposed edge need differences. Allocate
// each at first use from a sector-local arena. The interior of a
// solid span is reconstructed by apply_deltas.
static bool start_row(Sector *s, FanRow *row)
{
    size_t n = (size_t)(row->hi - row->lo + 2);
    row->diff = take(&s->pixels, n, sizeof *row->diff);
    if (!row->diff) return false;
    memset(row->diff, 0, n * sizeof *row->diff);
    return true;
}

// Integrate a line segment in a single scanline. First differences
// are the integrals of unit tents centered on the pixel boundaries.
// Between the first and last partial columns, every tent has area 1.
static inline bool fan_span(Sector *s, int row, double a, double b, double h, const Channels *color)
{
    double lo = a < b ? a : b, hi = a < b ? b : a;
    int i = (int)lo, j = (int)hi;
    FanRow *entry = s->row + row;
    if (i < entry->lo || j > entry->hi || (!entry->diff && !start_row(s, entry))) return false;
    span(entry->diff + (i - entry->lo), lo, hi, h, color);
    return true;
}

static inline bool fan_edge(const Fan *f, Sector *s, Point a, Point b, int outer, int inner)
{
    if (outer == inner || a.y == b.y) return true;
    Channels ink = (f->color[inner] - f->color[outer]) * 0x1p30;
    bool up = a.y > b.y;
    if (up) {
        Point tmp = a;
        a = b;
        b = tmp;
    } else ink = -ink;
    double x = a.x + f->origin.x, y = a.y + f->origin.y;
    double u = b.x + f->origin.x, z = b.y + f->origin.y;
    if (!(y >= -1e-7 && z <= f->im->h + 1e-7 && x >= -1e-7 && x <= f->im->w + 1e-7 && u >= -1e-7 &&
          u <= f->im->w + 1e-7))
        return false;
    if (y < 0) y = 0;
    if (z > f->im->h) z = f->im->h;
    if (y >= z) return true;
    if (f->mixed) {
        int a1 = needs_outline(f, inner) ? inner : 0;
        int b1 = needs_outline(f, outer) ? outer : 0;
        if (a1 || b1) {
            double slope = (u - x) / (z - y);
            if (!(fabs(slope) < 1e15)) return false;
            if (a1 && !append_side(s->scratch, &s->marks, (Side){y, z, x, slope, up ? a1 : -a1})) return false;
            if (b1 && !append_side(s->scratch, &s->marks, (Side){y, z, x, slope, up ? -b1 : b1})) return false;
        }
    }
    int j = (int)y;
    double dx = (u - x) / (z - y);
    double start = y, first = x;
    for (;;) {
        double to = j + 1.;
        bool last = to >= z;
        double x1 = last ? u : first + (to - start) * dx;
        if (!fan_span(s, j, x, x1, (last ? z : to) - y, &ink)) return false;
        if (last) return true;
        x = x1;
        y = to;
        ++j;
    }
}

static inline bool same_point(Point a, Point b) { return fabs(a.x - b.x) <= 1e-10 && fabs(a.y - b.y) <= 1e-10; }

static inline bool add_knot(Knot *v, int *n, Point p, int outside)
{
    Point prev = v[*n - 1].p;
    if (same_point(prev, p)) return true;
    if (cross(prev, p) <= 0) return false;
    v[(*n)++] = (Knot){p, outside};
    return true;
}

// The supporting plane also bounds which end of a long chain can
// change. Along one straight side the plane test is linear. Skip all
// existing vertices before the first possible cut (or after the last).
static int unaffected(const Sector *s, Point a, Point b, bool start)
{
    double x = dot(s->normal, a) - s->limit;
    if (x <= 0) return 0;
    double y = dot(s->normal, b) - s->limit;
    Point bound = y >= 0 ? b : between(a, b, x / (x - y));
    int lo = 1, hi = s->n - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (cross(s->old[mid].p, bound) > 0) lo = mid + 1;
        else hi = mid;
    }
    return start ? lo : s->n - 1 - lo;
}

// Join corresponding vertices to triangulate the oriented difference
// of two chains. Interior diagonals cancel. If every triangle has the
// same orientation, that difference has only one sign on every ray,
// even when the vertex angles do not interleave.
static inline int strip_order(const Knot *old, int prior, const Point *v, int n)
{
    Point a = old[0].p, b = v[0];
    Point delta = sub(b, a);
    int sign = dot(a, a) > dot(b, b) ? 1 : -1;
    int paired = prior < n ? prior : n;
    for (int i = 1; i < paired; ++i) {
        Point c = old[i].p, d = v[i];
        Point next = sub(d, c);
        if (cross(sub(c, a), delta) * sign <= 0 || cross(sub(d, b), next) * sign <= 0) return 0;
        delta = next;
        a = c;
        b = d;
    }
    // Fan the remaining sides to the other chain's final vertex.
    for (int i = paired; i < prior; ++i) {
        Point c = old[i].p;
        if (cross(sub(c, a), sub(b, a)) * sign <= 0) return 0;
        a = c;
    }
    for (int i = paired; i < n; ++i) {
        Point d = v[i];
        if (cross(sub(d, b), sub(d, a)) * sign <= 0) return 0;
        b = d;
    }
    return sign;
}

static bool install_front(Sector *s, int m)
{
    if (m < 2) return false;
    int prior = s->n;
    Knot *old = s->old, *out = s->next;
    s->old = out;
    s->next = old;
    s->n = m;
    // When the ends survive a local cut the old half-plane remains
    // conservative. Keep it instead of reducing a long chain again.
    if (m > 16 && out[0].p.x == old[0].p.x && out[0].p.y == old[0].p.y && out[m - 1].p.x == old[prior - 1].p.x &&
        out[m - 1].p.y == old[prior - 1].p.y)
        return true;
    // A supporting half-plane of the live chain. A new Bezier whose
    // controls all lie beyond it cannot remove anything in this wedge.
    Point chord = sub(out[m - 1].p, out[0].p);
    s->normal = (Point){chord.y, -chord.x};
    double limit = 0;
    for (int z = 0; z < m; ++z) {
        double d = dot(s->normal, out[z].p);
        if (d > limit) limit = d;
    }
    s->limit = limit * (1 + 1e-12);
    // Where that supporting line meets the two limiting rays.
    double a = dot(s->normal, s->start), b = dot(s->normal, s->end);
    if (a <= 0 || b <= 0) return false;
    s->cap[0] = (Point){s->start.x * (s->limit / a), s->start.y * (s->limit / a)};
    s->cap[1] = (Point){s->end.x * (s->limit / b), s->end.y * (s->limit / b)};
    return limit > 0;
}

// Walk the knots of both chains by angle. Between successive events
// the two line segments can switch their order at most once. Preserve
// a surviving side across any number of unrelated vertices.
static bool merge_fan(const Fan *f, Sector *s, Point *v, int n, int k)
{
    if (!front_space(s, 2 * (s->n + n))) return false;
    Knot *old = s->old, *out = s->next;
    int m = 1;
#if defined(__APPLE__) && defined(__aarch64__)
    if (n >= 4 && s->n >= 4) {
#else
    if (s->n == n && n >= 4) {
#endif
        int order = strip_order(old, s->n, v, n);
        if (order < 0) return true;
        if (order > 0) {
            for (int q = 1; q < s->n; ++q)
                if (!fan_edge(f, s, old[q - 1].p, old[q].p, old[q].outside, k)) return false;
            for (int q = 0; q < n; ++q) out[q] = (Knot){v[q], k};
            return install_front(s, n);
        }
    }
    Point lost = old[0].p;
    bool replace = dot(v[0], v[0]) < dot(lost, lost);
    out[0] = (Knot){replace ? v[0] : lost, 0};
    int i = 1, j = 1, end = s->n, keep = 0;
    if (n <= 3 && s->n > 16) {
        int first = unaffected(s, v[0], v[1], true);
        int tail = unaffected(s, v[n - 1], v[n - 2], false);
        // The support plane need not be tight. Trim surviving vertices
        // right up to a change of side or the next corner. Between
        // adjacent vertices both boundaries are straight.
        Point a = sub(v[1], v[0]), b = sub(v[n - 1], v[n - 2]);
        if (!replace) {
            if (first < 1) first = 1;
            while (first < s->n - tail && (n == 2 || cross(old[first].p, v[1]) > 0) &&
                   cross(a, sub(old[first].p, v[0])) > 1e-10)
                ++first;
            if (first == s->n - tail && n == 2) return true;
        }
        int last = s->n - tail - 1;
        while (last >= first && (n == 2 || cross(old[last].p, v[1]) < 0) &&
               cross(b, sub(old[last].p, v[n - 2])) > 1e-10)
            --last;
        if (last + 2 < s->n) tail = s->n - last - 2;
        if (first > 1) {
            if (replace) return false;
            // Delay the prefix copy: a local splice usually preserves
            // both ends and only needs the last point before the cut.
            out[first - 1] = old[first - 1];
            i = m = keep = first;
            lost = old[i - 1].p;
        }
        end -= tail;
    }
    while (i < end && j < n) {
        Point a = old[i - 1].p, b = old[i].p, c = v[j - 1], d = v[j];
        int ink = old[i].outside;
        double order = cross(b, d);
        bool at_old = j + 1 == n || (i + 1 < s->n && order >= 0);
        bool at_new = i + 1 == s->n || (j + 1 < n && order <= 0);
        bool next = at_old ? cross(sub(d, c), sub(b, c)) < 0 : cross(sub(b, a), sub(d, a)) > 0;
        if (next != replace) {
            Point delta = sub(d, c);
            double l = cross(delta, sub(a, c)), r = cross(delta, sub(b, c));
            if (l == r) return false;
            double t = l / (l - r);
            Point meet = between(a, b, fmax(0, fmin(1, t)));
            if (replace) {
                if (!fan_edge(f, s, lost, meet, ink, k)) return false;
            } else lost = meet;
            if (!add_knot(out, &m, meet, replace ? k : ink)) return false;
            replace = next;
        }
        if (at_old) {
            if (replace) {
                if (!fan_edge(f, s, lost, b, ink, k)) return false;
                lost = b;
            } else if (!add_knot(out, &m, b, ink)) return false;
            ++i;
        }
        if (at_new) {
            if (replace && !add_knot(out, &m, d, k)) return false;
            ++j;
        }
    }
    if (i != end) return false;
    if (i < s->n) {
        if (replace || s->n - i > s->knots - m) return false;
        if (keep && m + s->n - i > 16) {
            if (i != m) memmove(old + m, old + i, (size_t)(s->n - i) * sizeof *old);
            memcpy(old + keep, out + keep, (size_t)(m - keep) * sizeof *old);
            s->n += m - i;
            return true;
        }
        memcpy(out + m, old + i, (size_t)(s->n - i) * sizeof *old);
        m += s->n - i;
    } else if (j != n) return false;
    if (keep) memcpy(out, old, (size_t)keep * sizeof *old);
    return install_front(s, m);
}

// For an outward-bowing arc the chord is an inner bound on every
// ray. Test the ends of that chord *within* the sector. At each seam
// it suffices to check which side contains the support point. Interior
// vertices can be compared directly with the supporting line.
static bool beyond_front(const Sector *s, const FanPath *p, int first, int last)
{
    if (s->limit == INFINITY) return false;
    for (int j = first;;) {
        if (!p->v[j].chord_inside) return false;
        Point a = p->v[j].p, d = p->v[j + 1].p;
        Point chord = sub(d, a);
        if (j == first && cross(chord, sub(s->cap[0], a)) < 0) return false;
        if (j == last) return cross(chord, sub(s->cap[1], a)) >= 0;
        if (dot(s->normal, d) < s->limit) return false;
        if (++j == p->n) j = 0;
    }
}

static bool sector_rows(Fan *f, Sector *s, int job);

static bool sweep_fan(void *arg, int job, int slot)
{
    (void)slot;
    Fan *f = arg;
    Sector *s = f->sector + job;
    if (!f->begin && !sector_rows(f, s, job)) return false;
    for (int i = 0; i < f->count; ++i) {
        const FanPath *p = f->path + i;
        int first = p->first[job], last = p->first[(job + 1) % SECTORS];
        if (beyond_front(s, p, first, last)) continue;
        int n = 0;
        for (int j = first;;) {
            Point a = p->v[j].p, d = p->v[j + 1].p;
            if (cross(s->start, d) > 0 && cross(s->end, a) < 0) {
                if (p->v[j].pieces == 1) {
                    if (!chord_space(s, n + 2)) return false;
                    if (!n) s->points[n++] = a;
                    s->points[n++] = d;
                } else {
                    Controls c = p->controls[j];
                    Arc e = {a, c.b, c.c, d, p->v[j].pieces};
                    if (!fan_chords(s, e, &n)) return false;
                }
            }
            if (j == last) break;
            if (++j == p->n) j = 0;
        }
        Point *v = s->points;
        while (n > 2 && cross(s->start, v[1]) <= 0) {
            ++v;
            --n;
        }
        while (n > 2 && cross(s->end, v[n - 2]) >= 0) --n;
        if (n < 2 || (s->work -= n + s->n) < 0 || !(cross(s->start, v[1]) > cross(s->start, v[0])) ||
            !(cross(s->end, v[n - 1]) > cross(s->end, v[n - 2])))
            return false;
        v[0] = on_ray(v[0], v[1], s->start);
        v[n - 1] = on_ray(v[n - 2], v[n - 1], s->end);
        // A seam can land within roundoff of an existing vertex.
        // Keep the seam point, never a zero-length side: its cross
        // product cannot classify a vertex on the other chain.
        while (n > 2 && same_point(v[0], v[1])) {
            v[1] = v[0];
            ++v;
            --n;
        }
        while (n > 2 && same_point(v[n - 2], v[n - 1])) {
            v[n - 2] = v[n - 1];
            --n;
        }
        // Trimming to the wedge tightens the test for long sides.
        for (int j = 0; j < n; ++j) {
            if (dot(s->normal, v[j]) < s->limit) {
                if (!merge_fan(f, s, v, n, p->ink)) return false;
                break;
            }
        }
    }
    if (!f->more && f->begin + f->count == f->depth)
        for (int j = 1; j < s->n; ++j)
            if (!fan_edge(f, s, s->old[j - 1].p, s->old[j].p, s->old[j].outside, f->depth)) return false;
    return true;
}

static Point window_edge(Box b, Point r)
{
    double x = r.x < 0 ? -b.x0 : b.x1, y = r.y < 0 ? -b.y0 : b.y1;
    double t = x * fabs(r.y) < y * fabs(r.x) ? x / fabs(r.x) : y / fabs(r.y);
    return (Point){t * r.x, t * r.y};
}

// Bound each row by the two ray half-planes, with one extra pixel for
// the first difference. Neighboring workers never write the same row.
static bool sector_rows(Fan *f, Sector *s, int job)
{
    int w = f->im->w, h = f->im->h;
    s->start = ray(job);
    s->end = ray((job + 1) % SECTORS);
    s->work = 20000000;
    s->scratch = f->scratch;
    if (!front_space(s, 32) || !chord_space(s, 32)) return false;
    s->row = mem_zero((size_t)h, sizeof *s->row);
    if (!s->row) return false;
    // The inherited window is the initial live boundary. A sector is
    // contained in one quadrant, hence contains at most one corner.
    Box box = {f->box.x0 - f->origin.x, f->box.y0 - f->origin.y, f->box.x1 - f->origin.x, f->box.y1 - f->origin.y};
    s->old[s->n++] = (Knot){window_edge(box, s->start), 0};
    for (int i = 0; i < 4; ++i) {
        Point q = {i & 1 ? box.x1 : box.x0, i & 2 ? box.y1 : box.y0};
        if (cross(s->start, q) > 0 && cross(q, s->end) > 0) s->old[s->n++] = (Knot){q, 0};
    }
    s->old[s->n++] = (Knot){window_edge(box, s->end), 0};
    s->limit = INFINITY;
    for (int j = 0; j < h; ++j) {
        double y = j - f->origin.y;
        double lo = 0, hi = w;
        for (int i = 0; i < 2; ++i) {
            Point r = i ? (Point){-s->end.x, -s->end.y} : s->start;
            double x = fmax(r.x * y, r.x * (y + 1));
            if (r.y > 0) hi = fmin(hi, f->origin.x + x / r.y);
            else if (r.y < 0) lo = fmax(lo, f->origin.x + x / r.y);
            else if (x < 0) hi = -1;
        }
        FanRow *row = s->row + j;
        if (lo > hi) {
            row->hi = -1;
            continue;
        }
        row->lo = (int)fmax(0, lo - 1);
        row->hi = (int)fmin(w, ceil(hi) + 1);
    }
    return true;
}

static bool finish_fan(void *arg, int job, int slot)
{
    Fan *f = arg;
    int w = f->im->w;
    Delta *line = f->lines + (size_t)slot * w;
    int last = (job + 1) * BAND;
    if (last > f->im->h) last = f->im->h;
    for (int j = job * BAND; j < last; ++j) {
        memset(line, 0, (size_t)w * sizeof *line);
        for (int k = 0; k < SECTORS; ++k) {
            FanRow row = f->sector[k].row[j];
            if (!row.diff) continue;
            for (int i = row.lo; i < w && i <= row.hi + 1; ++i) line[i] += row.diff[i - row.lo];
        }
        if (f->extra.pixels && j >= f->extra.first && j < f->last) {
            const Delta *extra = f->extra.pixels + (size_t)(j - f->extra.first) * (w + 1);
            for (int x = 0; x < w; ++x) line[x] += extra[x];
        }
        apply_deltas(f->im->data + (size_t)j * w * 3, line, w);
    }
    return true;
}

// A sweep is ordered within each wedge. Once all wedges are claimed,
// workers can already parse and index the next block in a second buffer.
// No new vertex or color can be read by the previous block.
typedef struct {
    Fan *now, *ahead;
} FanJobs;

static bool fan_jobs(void *arg, int job, int slot)
{
    FanJobs *jobs = arg;
    return job < SECTORS ? sweep_fan(jobs->now, job, slot) : index_fan(jobs->ahead, job - SECTORS, slot);
}

// A bounding-box center can miss the kernel of a concave path.
// Clip a convex polygon by the oriented half-planes of the control
// polygons. Stop at the last usable kernel and let the ordinary sweep
// continue from that outline. This is just an origin hint. index_arc
// and index_piece still certify every traversal from the chosen point.
static int shared_origin(Fan *f)
{
    Box b = f->box;
    enum { SIDES = 32 };
    int depth = 0, n = 4, work = 64000000;
    Point hull[SIDES], out[2 * SIDES];
    hull[0] = (Point){b.x0, b.y0};
    hull[1] = (Point){b.x1, b.y0};
    hull[2] = (Point){b.x1, b.y1};
    hull[3] = (Point){b.x0, b.y1};
    // A stream has no materialized control points. Take a small
    // cross-section from the end back for a candidate, keeping the
    // default origin when it satisfies all the sampled constraints.
    // The full index must still validate every edge, including those
    // between the probes. For placed paths, try every layer.
    Builder flat = {0};
    Point original = f->origin;
    bool centered = f->slice != NULL;
    int step = f->slice ? (f->depth + BLOCK - 1) / BLOCK : 1;
    for (; depth < f->depth; depth += step) {
        Path path;
        Matrix m = f->base;
        if (f->slice) {
            Color ink;
            flat.n = 0;
            FanCode layer = f->slice[f->depth - 1 - depth];
            m = layer.base;
            if (!fan_slice(layer.code, &flat, m, f->box, &ink, NULL)) break;
            path = view_path(&flat);
        } else {
            const Clip *c = f->ops[depth].clip;
            path = c->path;
            m = concat(m, c->ctm);
        }
        if (path.n < 3 || (work -= path.n) < 0) break;
        Point last = path.v[path.n - 1].p;
        Point first = map(m, last.x, last.y), p = first;
        double area = 0;
        for (int i = 0; i < path.n; ++i) {
            if (i && path.v[i].verb == MOVE) goto done;
            Point q = path.v[i].p;
            q = map(m, q.x, q.y);
            area += cross(sub(p, first), sub(q, first));
            p = q;
        }
        for (int i = 0; i < path.n; ++i) {
            Point q = path.v[i].p;
            q = map(m, q.x, q.y);
            Point d = area > 0 ? sub(q, p) : sub(p, q);
            Linear line = {.dx = -d.y, .dy = d.x, .offset = -cross(d, p) - 1e-8};
            p = q;
            Point corner = {d.y > 0 ? b.x1 : b.x0, d.x < 0 ? b.y1 : b.y0};
            if (!d.x && !d.y) continue;
            if (centered && parameter(&line, original) < 0) centered = false;
            if (parameter(&line, corner) >= 0) continue;
            if ((work -= n) < 0) goto done;
            int k = 0;
            while (k < n && parameter(&line, hull[k]) >= 0) ++k;
            if (k == n) continue;
            n = trim(&line, hull, n, out, 0, 1);
            if (n < 3 || n > SIDES + 1) goto done;
            // Many fine facets can survive as the boundary moves.
            // Replace the smallest ear by its chord. This can only
            // shrink the kernel, and keeps work per half-plane bounded.
            if (n > SIDES) {
                int least = 0;
                double best = INFINITY;
                for (int j = 0; j < n; ++j) {
                    Point a = out[j ? j - 1 : n - 1], z = out[j + 1 < n ? j + 1 : 0];
                    double area2 = fabs(cross(sub(a, out[j]), sub(z, out[j])));
                    if (area2 < best) {
                        best = area2;
                        least = j;
                    }
                }
                --n;
                memmove(out + least, out + least + 1, (size_t)(n - least) * sizeof *out);
            }
            b = (Box){INFINITY, INFINITY, -INFINITY, -INFINITY};
            for (int j = 0; j < n; ++j) {
                Point a = hull[j] = out[j];
                if (a.x < b.x0) b.x0 = a.x;
                if (a.y < b.y0) b.y0 = a.y;
                if (a.x > b.x1) b.x1 = a.x;
                if (a.y > b.y1) b.y1 = a.y;
            }
        }
        Point center = {0};
        for (int i = 0; i < n; ++i) {
            center.x += hull[i].x;
            center.y += hull[i].y;
        }
        f->origin = (Point){center.x / n, center.y / n};
    }
done:
    clear_path(&flat);
    if (centered) f->origin = original;
    return depth < f->depth ? depth : f->depth;
}

static bool angular(const Fan *f)
{
    for (int k = 0; k < f->depth; ++k) {
        const Clip *c = f->ops[k].clip;
        Matrix m = concat(f->base, c->ctm);
        Path path = c->path;
        if (path.n < 3) return false;
        Point p = path.v[path.n - 1].p;
        p = sub(map(m, p.x, p.y), f->origin);
        int dir = 0;
        for (int i = 0; i < path.n; ++i) {
            Point q = path.v[i].p;
            q = sub(map(m, q.x, q.y), f->origin);
            if (p.x != q.x || p.y != q.y) {
                double d = cross(p, q);
                if (!dir) dir = d > 0 ? 1 : -1;
                if (dir * d <= 1e-10) return false;
            }
            p = q;
        }
    }
    return true;
}

// The decoder and painter share the existing workers. While a flow
// owns the pool, let workers finishing a compressed fragment claim
// sectors of the current window as well. A ticket represents a worker,
// not a sector, so the queue need not be locked for each ray bundle.
typedef struct {
    Job job;
    void *ctx;
    int count;
    _Atomic int next;
} FanWork;

static bool fan_worker(void *arg, int job, int slot)
{
    (void)job;
    FanWork *w = arg;
    for (;;) {
        int i = atomic_fetch_add_explicit(&w->next, 1, memory_order_relaxed);
        if (i >= w->count) return true;
        if (!w->job(w->ctx, i, slot)) return false;
    }
}

static bool fan_ahead(struct FanReader *r);

static bool fan_parallel(Pool *pool, const Fan *f, int n, Job job, void *arg)
{
    if (!f->reader) return parallel(pool, n, job, arg);
    Ticket worker[32];
    int helpers = pool_threads(pool) - 1;
    if (helpers > 32) helpers = 32;
    if (helpers > n - 1) helpers = n - 1;
    FanWork w = {.job = job, .ctx = arg, .count = n};
    for (int i = 0; i < helpers; ++i) submit(pool, worker + i, fan_worker, &w, i, true);
    // Only the owner touches the decoder. While workers process
    // this block, it can collect the next loan and locate its layers.
    bool ok = fan_ahead(f->reader);
    if (!fan_worker(&w, 0, 0)) ok = false;
    for (int i = helpers - 1; i >= 0; --i)
        if (!receive_ticket(pool, worker + i)) ok = false;
    return ok;
}

// At a boundary between portions of a program only the colors on the
// surviving front and the current fill can ever be used again. Change
// their indices while all workers are idle, before recycling the palette.
static bool run_fan(Pool *pool, Fan *state, int layers)
{
    if (state->tail.v) return read_tail(state, 0, layers);
    int live = 0;
    if (!state->sector) {
        state->block = pool_threads(pool) > 1 ? 512 : 192;
#if defined(__APPLE__) && defined(__aarch64__)
        // A streamed pass wakes a ticket per helper. On Darwin, amortize
        // that cost over more layers, with bounded double-buffer storage.
        int threads = pool_threads(pool);
        if (state->reader && threads > 4) state->block = 128 * (threads < 12 ? threads : 12);
#endif
        state->path = mem_zero(2 * state->block, sizeof *state->path);
        state->sector = mem_zero(SECTORS, sizeof *state->sector);
        state->lines = mem_new((size_t)state->im->w * pool_threads(pool), sizeof *state->lines);
        if (!state->path || !state->sector || !state->lines) return false;
    } else {
        for (int i = 0; i < SECTORS; ++i) live += state->sector[i].n - 1;
        if (live > (1 << 20)) return false;
    }
    Channels *color = mem_new((size_t)live + layers + 1, sizeof *color);
    if (!color) return false;
    color[live] = state->color ? state->color[state->depth] : (Channels){0};
    if (live)
        for (int i = 0, k = 0; i < SECTORS; ++i) {
            Sector *s = state->sector + i;
            for (int j = 1; j < s->n; ++j) {
                color[k] = state->color[s->old[j].outside];
                s->old[j].outside = k++;
            }
        }
    mem_free(state->color);
    state->color = color;
    state->offset = state->begin = live;
    int depth = state->depth = live + layers;
    Fan f = *state;
    FanPath *storage = state->path;
    if (!layers) return fan_parallel(pool, &f, SECTORS, sweep_fan, &f);
    int ink = f.begin;
    // Divide the window evenly so a short tail need not wake the
    // entire pool for just a few layers. Keep the allocated stride
    // in state for the next window and for cleanup.
    int blocks = (layers + f.block - 1) / f.block;
    f.block = (layers + blocks - 1) / blocks;
    f.count = f.block;
    bool ok = fan_parallel(pool, &f, (f.count + BAND - 1) / BAND, index_fan, &f);
    while (ok && f.count) {
        // An edge separating equal consecutive colors contributes zero.
        for (int i = 0; i < f.count; ++i) {
            int k = f.begin + i;
            if (f.slice && f.path[i].n < 0) {
                f.more = true;
                f.count = i;
                if ((!f.begin || i) && !fan_parallel(pool, &f, SECTORS, sweep_fan, &f)) return false;
                return read_tail(state, k - f.offset, layers);
            }
            if (f.mixed || memcmp(&f.color[ink], &f.color[k], sizeof *f.color)) ink = k;
            f.path[i].ink = ink;
        }
        Fan next = f;
        next.begin += f.count;
        next.count = depth - next.begin < f.block ? depth - next.begin : f.block;
        next.path = f.path == storage ? storage + f.block : storage;
        FanJobs jobs = {&f, &next};
        ok = fan_parallel(pool, &f, SECTORS + (next.count + BAND - 1) / BAND, fan_jobs, &jobs);
        f = next;
    }
    return ok;
}

static void clear_fan(Fan f)
{
    if (f.sector)
        for (int i = 0; i < SECTORS; ++i) {
            Sector *s = f.sector + i;
            budget_resize(f.scratch, s->old, 0);
            budget_resize(f.scratch, s->next, 0);
            budget_resize(f.scratch, s->points, 0);
            reset(&s->pixels);
            budget_resize(f.scratch, s->marks.v, 0);
            mem_free(s->row);
        }
    mem_free(f.sector);
    mem_free(f.extra.pixels);
    drop_parts(&f.tail);
    if (f.path)
        for (int i = 0; i < 2 * f.block; ++i) budget_resize(f.scratch, f.path[i].v, 0);
    mem_free(f.path);
    mem_free(f.color);
    mem_free(f.lines);
}

static bool paint_fan(Pool *pool, Frame *im, Box box, Matrix base, const Coat *ops, int depth)
{
    if (depth <= BLOCK || depth > (1 << 20) || (int64_t)im->w * im->h > (1 << 22) || box.x1 - box.x0 < 1e-5 ||
        box.y1 - box.y0 < 1e-5)
        return false;
    Budget scratch = {.limit = 256u << 20};
    Fan f = {.im = im,
             .ops = ops,
             .scratch = &scratch,
             .depth = depth,
             .total = depth,
             .base = base,
             .box = box,
             .origin = {.5 * (box.x0 + box.x1), .5 * (box.y0 + box.y1)}};
    // A translated or shrinking stack can have a kernel far from the
    // middle of the page. Intersect control hull boxes for a candidate
    // point, then still prove angular monotonicity on every actual path.
    Box hull = box;
    for (int i = 0; i < depth; ++i) {
        const Clip *c = ops[i].clip;
        if (ops[i].marks) f.mixed = true;
        Matrix m = concat(base, c->ctm);
        Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
        for (int j = 0; j < c->path.n; ++j) {
            if (!i && j && c->path.v[j].verb == MOVE) return false;
            Point p = c->path.v[j].p;
            p = map(m, p.x, p.y);
            if (p.x < b.x0) b.x0 = p.x;
            if (p.y < b.y0) b.y0 = p.y;
            if (p.x > b.x1) b.x1 = p.x;
            if (p.y > b.y1) b.y1 = p.y;
        }
        hull = intersect(hull, b);
        // The last clips may have no common point. The prefix can
        // still be swept in sectors, leaving just the tail to reveal.
        if (!nonempty(hull)) break;
    }
    f.origin = (Point){.5 * (hull.x0 + hull.x1), .5 * (hull.y0 + hull.y1)};
    if (!nonempty(hull) || !angular(&f)) {
        depth = shared_origin(&f);
        if (depth <= BLOCK ||
            !(f.origin.x > box.x0 && f.origin.x < box.x1 && f.origin.y > box.y0 && f.origin.y < box.y1))
            return false;
        f.depth = depth;
        if (depth < f.total) f.mixed = true;
    }
    bool ok = run_fan(pool, &f, depth);
    if (ok && f.mixed) ok = fan_marks(&f);
    // Nothing above modified the frame. All storage for the final
    // reduction is already reserved, so fallback is safe on failure.
    if (ok) ok = parallel(pool, (im->h + BAND - 1) / BAND, finish_fan, &f);
    clear_fan(f);
    return ok;
}

// Guess boundaries after fill operators. A false match (e.g. in a
// string) makes a slice fail to parse. The ordinary interpreter then
// starts afresh. Workers do not resolve objects or access the File.
static const Byte *fill_end(const Byte *begin, const Byte *end)
{
    const Byte *p = begin;
    while ((p = memchr(p, 'f', (size_t)(end - p)))) {
        const Byte *op = p++;
        if (op == begin || !white(op[-1])) continue;
        if (p < end && *p == '*') ++p;
        if (p == end || delim(*p)) return p;
    }
    return NULL;
}

// The stream reader and the ordinary interpreter feed exactly the
// same pair of edges to the ordered sweep for a clipped rectangle.
static bool record_box(Drawing *d, Box b, Color color)
{
    if (!nonempty(b)) return true;
    if (d->count == (1 << 18)) return false;
    if (d->count == d->cap) {
        int cap = d->cap ? 2 * d->cap : 32;
        Color *rgb = mem_resize(d->rgb, (size_t)cap, sizeof *rgb);
        if (!rgb) return false;
        d->cap = cap;
        d->rgb = rgb;
    }
    int k = d->count++;
    d->rgb[k] = color;
    return push_side(&d->scene, (Side){b.y0, b.y1, b.x0, 0, k}) && push_side(&d->scene, (Side){b.y0, b.y1, b.x1, 0, k});
}

// An axial rectangle remains a box in device space. A path can hold
// many such contours. Retain the fraction of each pixel it intersects,
// including orientation, rather than a path plus a second edge list.
// Coordinates below are offsets from the pixel corner in [0,1].
typedef struct {
    float left, top, right, bottom;
    int prev;
} BoxPiece;
typedef struct {
    Matrix ctm;
    Box clip;
    Color color;
} BoxState;
// Group nearby pixels so that all their lists fit in the same cache.
enum { BIN = 1024 };
typedef struct {
    BoxPiece *v;
    int n, cap;
} BoxBin;
typedef struct {
    BoxState state, saved[128];
    Matrix page;
    int depth, contours, clips;
    Box first;
    bool reverse, even, probe, compound;
    Frame im;
    Pool *pool;
    Buffer pending;
    BoxBin *bins;
    Drawing *scene;
    int *active;
    int used, work;
    Budget memory;
    Byte rgb[3];
    size_t decoded;
} Rectangles;

static bool scatter_box(Rectangles *r, Box b, bool reverse)
{
    if (!nonempty(b)) return true;
    int left = (int)b.x0, top = (int)b.y0;
    int right = (int)ceil(b.x1), bottom = (int)ceil(b.y1);
    if ((r->work -= (right - left) * (bottom - top)) < 0) return false;
    for (int y = top; y < bottom; ++y) {
        float a = y == top ? (float)(b.y0 - y) : 0;
        float z = y + 1 == bottom ? (float)(b.y1 - y) : 1;
        for (int x = left; x < right; ++x) {
            float l = x == left ? (float)(b.x0 - x) : 0;
            float h = x + 1 == right ? (float)(b.x1 - x) : 1;
            int k = y * r->im.w + x;
            BoxBin *bin = r->bins + k / BIN;
            if (bin->n + 1 >= bin->cap) {
                int cap = bin->cap ? 2 * bin->cap : 32;
                BoxPiece *v = budget_resize(&r->memory, bin->v, (size_t)cap * sizeof *v);
                if (!v) return false;
                bin->v = v;
                bin->cap = cap;
            }
            if (!bin->n) r->active[r->used++] = k / BIN;
            bin->v[++bin->n] = (BoxPiece){reverse ? h : l, a, reverse ? l : h, z, k % BIN};
        }
    }
    return true;
}

typedef struct {
    float at;
    unsigned bit;
    int step;
} Cut;

static inline void insert_cut(Cut *v, int n, Cut e)
{
    while (n && v[n - 1].at > e.at) {
        v[n] = v[n - 1];
        --n;
    }
    v[n] = e;
}

// Integrate the exact winding between sorted sides. A change in x
// toggles one pair of horizontal sides. Most pixels have only one or
// two contributions, for which the overlap has a closed form.
static double box_coverage(const BoxPiece *pieces, int index, bool even)
{
    BoxPiece a = pieces[index];
    double area = fabs(a.right - a.left) * (a.bottom - a.top);
    if (!a.prev) return area;
    BoxPiece b = pieces[a.prev];
    if (!b.prev) {
        area += fabs(b.right - b.left) * (b.bottom - b.top);
        double x = fmin(fmax(a.right, a.left), fmax(b.right, b.left)) -
                   fmax(fmin(a.right, a.left), fmin(b.right, b.left));
        double y = fmin(a.bottom, b.bottom) - fmax(a.top, b.top);
        bool twice = even || ((a.right < a.left) != (b.right < b.left));
        return x > 0 && y > 0 ? area - x * y * (twice ? 2 : 1) : area;
    }
    Cut xs[64], ys[64];
    int n = 0;
    while (index) {
        if (n == 64) return -1;
        BoxPiece p = pieces[index];
        unsigned bit = 1u << (n / 2);
        int sign = p.right < p.left ? -1 : 1;
        insert_cut(xs, n, (Cut){p.left, bit, 0});
        insert_cut(xs, n + 1, (Cut){p.right, bit, 0});
        insert_cut(ys, n, (Cut){p.top, bit, sign});
        insert_cut(ys, n + 1, (Cut){p.bottom, bit, -sign});
        index = p.prev;
        n += 2;
    }
    unsigned live = 0;
    area = 0;
    for (int i = 0; i + 1 < n; ++i) {
        live ^= xs[i].bit;
        if (!live || xs[i].at == xs[i + 1].at) continue;
        double height = 0;
        int winding = 0;
        for (int j = 0; j + 1 < n; ++j) {
            if (ys[j].bit & live) winding += ys[j].step;
            if (winding & (even ? 1 : -1)) height += ys[j + 1].at - ys[j].at;
        }
        area += height * (xs[i + 1].at - xs[i].at);
    }
    return area;
}

static inline void mix_box(Byte *dst, const Byte *rgb, float a)
{
    if (a >= .99999f) memcpy(dst, rgb, 3);
    else if (a > 0)
        for (int i = 0; i < 3; ++i) dst[i] = (Byte)(dst[i] + (rgb[i] - dst[i]) * a + .5f);
}

static bool paint_boxes(void *arg, int job, int slot)
{
    (void)slot;
    Rectangles *r = arg;
    int end = (job + 1) * 8;
    if (end > r->used) end = r->used;
    int head[BIN] = {0}, touched[BIN];
    for (int i = job * 8; i < end; ++i) {
        int base = r->active[i];
        BoxBin *bin = r->bins + base;
        int n = 0;
        // The pixel number becomes a link to the previous fragment.
        for (int j = 1; j <= bin->n; ++j) {
            BoxPiece *p = bin->v + j;
            int k = p->prev;
            p->prev = head[k];
            if (!head[k]) touched[n++] = k;
            head[k] = j;
        }
        for (int j = 0; j < n; ++j) {
            int k = touched[j];
            double a = box_coverage(bin->v, head[k], r->even);
            if (a < -.5) return false;
            mix_box(r->im.data + 3 * (base * BIN + k), r->rgb, (float)a);
            head[k] = 0;
        }
        bin->n = 0;
    }
    return true;
}

static bool end_boxes(Rectangles *r, bool fill)
{
    Color color = r->state.color;
    r->rgb[0] = channel((float)color.r);
    r->rgb[1] = channel((float)color.g);
    r->rgb[2] = channel((float)color.b);
    if (r->contours == 1) {
        // A single, possibly page-sized, rectangle needs no storage.
        Box b = r->first;
        if (fill && nonempty(b)) {
            int right = (int)ceil(b.x1), bottom = (int)ceil(b.y1);
            if ((r->work -= (bottom - (int)b.y0) * (right - (int)b.x0)) < 0) return false;
            for (int y = (int)b.y0; y < bottom; ++y) {
                double h = fmin(y + 1, b.y1) - fmax(y, b.y0);
                for (int x = (int)b.x0; x < right; ++x) {
                    double w = fmin(x + 1, b.x1) - fmax(x, b.x0);
                    mix_box(r->im.data + 3 * (y * r->im.w + x), r->rgb, (float)(w * h));
                }
            }
        }
    } else if (fill) {
        Pool *pool = r->contours > 4096 ? r->pool : NULL;
        if (!parallel(pool, (r->used + 7) / 8, paint_boxes, r)) return false;
    } else
        for (int i = 0; i < r->used; ++i) r->bins[r->active[i]].n = 0;
    r->used = r->contours = 0;
    return true;
}

// Saved states affect only the next contour. A path is consumed
// by one fill or n. A clip must be a single box. A fractional clip
// shared by successive paints belongs to the geometric sweep.
static bool box_commands(Rectangles *r, Lexer *code, bool final)
{
    Drawing *d = r->scene;
    Lexer s = *code;
    BoxState *state = &r->state;
    for (;;) {
        if (!spaces(&s)) return false;
        if (s.p == s.end || (!final && s.end - s.p < 256)) break;
        Lexer p = s;
        Box b;
        bool reverse;
        if (read_rectangle(&p, &b, &reverse)) {
            if (!final && p.p == p.end) return false;
            s = p;
            if (r->contours && r->probe) {
                r->compound = true;
                return true;
            }
            if (r->contours && d) return false;
            Matrix m = concat(r->page, state->ctm);
            if (!matrix_ok(m)) return false;
            b = intersect(mapped_box(m, b), state->clip);
            if (!r->contours) {
                r->first = b;
                r->reverse = reverse;
            } else if ((r->contours == 1 && !scatter_box(r, r->first, r->reverse)) || !scatter_box(r, b, reverse))
                return false;
            ++r->contours;
        } else if (r->contours) {
            Obj op = token(&s);
            if (word(op, "W") || word(op, "W*")) {
                if (r->contours != 1) return false;
                b = state->clip = r->first;
                if (r->probe && ++r->clips >= 2) return true;
                if (!r->probe && !d && nonempty(b) &&
                    (b.x0 != floor(b.x0) || b.x1 != floor(b.x1) || b.y0 != floor(b.y0) || b.y1 != floor(b.y1)))
                    return false;
                op = token(&s);
            }
            if (!final && s.p == s.end) return false;
            r->even = word(op, "f*");
            bool fill = r->even || word(op, "f") || word(op, "F");
            if (!fill && !word(op, "n")) return false;
            if (r->probe || d) {
                if (d && fill && !record_box(d, r->first, state->color)) return false;
                r->contours = 0;
            } else if (!end_boxes(r, fill)) return false;
        } else if (quick_op(&s, 'q')) {
            if (r->depth == 128) return false;
            r->saved[r->depth++] = *state;
        } else if (quick_op(&s, 'Q')) {
            if (!r->depth) return false;
            *state = r->saved[--r->depth];
        } else {
            double v[6];
            int n = 0;
            while (n < 6 && quick_number(&s, v + n)) ++n;
            Obj op = token(&s);
            if (!final && s.p == s.end) return false;
            if (n == 1 && (word(op, "w") || word(op, "M") || word(op, "J") || word(op, "j") || word(op, "i"))) continue;
            if (n == 6 && word(op, "cm")) {
                Matrix m = {v[0], v[1], v[2], v[3], v[4], v[5]};
                state->ctm = concat(state->ctm, m);
                if (!matrix_ok(state->ctm) || !axial(state->ctm)) return false;
            } else if ((n == 3 && word(op, "rg")) || (n == 1 && word(op, "g"))) {
                for (int j = 0; j < n; ++j)
                    if (v[j] < 0 || v[j] > 1) return false;
                state->color = n == 1 ? (Color){v[0], v[0], v[0]} : (Color){v[0], v[1], v[2]};
            } else return false;
        }
    }
    *code = s;
    return !r->probe && (!final || (!r->depth && !r->contours));
}

static void order_sides(Pool *pool, Outline *p);

static bool raster_scene(Pool *pool, Frame *im, Drawing *d)
{
    if (!d->scene.n) return true;
    order_sides(pool, &d->scene);
    double lo = d->scene.v[0].y, hi = -INFINITY;
    for (int i = 0; i < d->scene.n; ++i)
        if (d->scene.v[i].end > hi) hi = d->scene.v[i].end;
    int y0 = lo <= 0 ? 0 : lo >= im->h ? im->h : (int)floor(lo);
    int y1 = hi <= 0 ? 0 : hi >= im->h ? im->h : (int)ceil(hi);
    if (y0 >= y1) return true;
    int b0 = y0 / BAND, b1 = (y1 + BAND - 1) / BAND;
    Raster r = {d, im, b0};
    return parallel(b1 - b0 <= 2 ? NULL : pool, b1 - b0, raster_band, &r);
}

enum { FAN_LIMIT = 128 << 20, FAN_WINDOW = 2 << 20 };

// A split can fall inside an operator. Carry its bytes and any
// unfinished path, never a pointer into a retired decoder window.
static bool box_feed(void *ctx, Bytes part)
{
    Rectangles *r = ctx;
    if (part.len > FAN_LIMIT - r->decoded) return false;
    r->decoded += part.len;
    for (size_t i = 0; i < part.len;) {
        size_t n = part.len - i;
        if (n > (64u << 10)) n = 64u << 10;
        if (!append(&r->pending, part.data + i, n, 128u << 10)) return false;
        Lexer s = lexer(bytes(&r->pending));
        if (!box_commands(r, &s, false)) return false;
        r->pending.len = (size_t)(s.end - s.p);
        if (r->pending.len) memmove(r->pending.data, s.p, r->pending.len);
        i += n;
    }
    return true;
}

// The streams of a page to be read piece by piece, each plain or packed by Flate.
static bool fronts(File *file, Payload *part, int n)
{
    for (int i = 0; i < n; ++i)
        if (!stream_front(file, part + i) || part[i].data.len > FAN_LIMIT) return false;
    return true;
}

static Byte *box_page(File *file, Frame *im, Matrix page, Lexer hint, Payload *part, int n)
{
    Box window = {0, 0, im->w, im->h};
    Rectangles r = {.page = page, .state = {.ctm = IDENTITY, .clip = window}, .probe = true};
    if (!box_commands(&r, &hint, true) || !fronts(file, part, n)) return NULL;
    Pool *pool = file_pool(file);
    Drawing boxes = {.boxes = true};
    bool compound = r.compound;
    r = (Rectangles){
        .page = page, .state = {.ctm = IDENTITY, .clip = window}, .pool = pool, .im = *im, .work = 64000000};
    size_t cells = (size_t)im->w * im->h;
    int bins = (int)((cells + BIN - 1) / BIN);
    bool ok = true;
    r.im.data = NULL;
    if (compound) {
        r.memory.limit = 96u << 20;
        r.bins = mem_zero((size_t)bins, sizeof(BoxBin));
        r.active = mem_new((size_t)bins, sizeof(int));
        r.im.data = mem_picture(3 * cells);
        ok = r.bins && r.active && r.im.data;
        if (ok) memset(r.im.data, 255, 3 * cells);
    } else r.scene = &boxes;
    for (int i = 0; ok && i < n; ++i) {
        if (i && !box_feed(&r, (Bytes){(const Byte *)"\n", 1})) {
            ok = false;
            break;
        }
        ok = part[i].count ? flate_send(part[i].data, box_feed, &r, FAN_LIMIT - r.decoded) : box_feed(&r, part[i].data);
    }
    Lexer tail = lexer(bytes(&r.pending));
    ok = ok && box_commands(&r, &tail, true);
    discard(&r.pending);
    if (ok && r.scene) {
        r.im.data = boxes.count ? mem_picture(3 * cells) : NULL;
        if (r.im.data) memset(r.im.data, 255, 3 * cells);
        ok = r.im.data && raster_scene(pool, &r.im, &boxes);
    }
    mem_free(boxes.scene.v);
    mem_free(boxes.rgb);
    if (r.bins)
        for (int i = 0; i < bins; ++i) budget_resize(&r.memory, r.bins[i].v, 0);
    mem_free(r.bins);
    mem_free(r.active);
    if (!ok) {
        mem_picture_free(r.im.data);
        return NULL;
    }
    return r.im.data;
}

// A prefix is only a hint to avoid a second inflate for unrelated
// pages. Verify the complete streams and every byte of the program
// before allowing any of the speculative work to reach the output.
typedef struct {
    Buffer pending;
    FanCode *code;
    Fan fan;
    Paper paper;
    Pool *pool;
    Matrix base;
    size_t decoded;
    int cap, layers;
    bool serial, tried;
    Byte *raster;
} FanProgram;

// Collect complete layers from a borrowed range. Leave the leading
// bytes of the next one with the caller, including a possible partial
// operator at the very end.
static bool fan_collect(FanProgram *data, Lexer *code, bool complete, int *count)
{
    Lexer s = *code;
    if (!data->layers && !*count && !fan_setup(&s, &data->base, data->fan.box, &data->paper)) return false;
    const Byte *end;
    int n = *count;
    while ((end = fill_end(s.p, s.end)) && (complete || end != s.end)) {
        if (data->layers + n == (1 << 20)) return false;
        if (n == data->cap) {
            int cap = data->cap ? 2 * data->cap : 256;
            FanCode *v = mem_resize(data->code, (size_t)cap, sizeof *v);
            if (!v) return false;
            data->code = v;
            data->cap = cap;
        }
        // Only a leading matrix can change the coordinates of a
        // complete layer. The layer parser rejects any other change.
        const Byte *m = memchr(s.p, 'm', (size_t)(end - s.p));
        if (m && m > s.p && m[-1] == 'c') {
            Lexer pre = {s.p, end};
            for (;;) {
                Lexer t = pre;
                Matrix a;
                if (!quick_pair(&t, &a.a, &a.b) || !quick_pair(&t, &a.c, &a.d) || !quick_pair(&t, &a.e, &a.f) ||
                    !word(token(&t), "cm"))
                    break;
                data->base = concat(data->base, a);
                if (!matrix_ok(data->base)) return false;
                pre = t;
            }
            s.p = pre.p;
        }
        data->code[n++] = (FanCode){{s.p, end}, data->base};
        s.p = end;
    }
    *code = s;
    *count = n;
    return true;
}

static bool fan_flush(FanProgram *data, const FanCode *code, int n, bool final)
{
    Fan *f = &data->fan;
    f->slice = code;
    f->more = !final;
    if (!data->layers) {
        f->depth = n;
        if (n <= BLOCK) return false;
        Point center = f->origin;
        if (shared_origin(f) != n ||
            !(f->origin.x > 0 && f->origin.x < f->im->w && f->origin.y > 0 && f->origin.y < f->im->h))
            f->origin = center;
    }
    data->layers += n;
    return (n || final) && run_fan(data->pool, f, n);
}

static bool fan_portion(FanProgram *data, bool final)
{
    Buffer *b = &data->pending;
    if (!b->len) return final && data->layers && fan_flush(data, NULL, 0, true);
    Lexer s = lexer(bytes(b));
    int n = 0;
    if (!fan_collect(data, &s, final, &n) || (final && !fan_begin(&s, NULL)) || !fan_flush(data, data->code, n, final))
        return false;
    b->len = (size_t)(s.end - s.p);
    if (b->len) memmove(b->data, s.p, b->len);
    return true;
}

static bool fan_feed(void *ctx, Bytes part)
{
    FanProgram *data = ctx;
    if (part.len > FAN_LIMIT - data->decoded) return false;
    data->decoded += part.len;
    size_t window = FAN_WINDOW;
    if (data->pending.len + part.len > window && !fan_portion(data, false)) return false;
    return append(&data->pending, part.data, part.len, window);
}

// Keep each layer in the decoder's own storage until the workers
// finish this window. Only the layer straddling a split needs copying.
// Its two pieces fit into the decoder's spare space in the common case.
static bool fan_borrow(FanProgram *data, Buffer part, int *count)
{
    if (part.len > FAN_LIMIT - data->decoded) return false;
    data->decoded += part.len;
    Buffer *tail = &data->pending;
    Lexer s = lexer(bytes(&part));
    if (tail->len) {
        size_t room = part.cap - part.len;
        if (tail->len >= room || tail->len > 8192) return false;
        size_t take = room - tail->len;
        if (take > 8192) take = 8192;
        if (take > part.len) take = part.len;
        Byte *p = part.data + part.len;
        memcpy(p, tail->data, tail->len);
        memcpy(p + tail->len, part.data, take);
        const Byte *limit = p + tail->len + take;
        const Byte *end = fill_end(p, limit);
        if (!end || end == limit || end < p + tail->len) return false;
        Lexer seam = {p, end};
        if (!fan_collect(data, &seam, true, count) || seam.p != end) return false;
        s.p += end - (p + tail->len);
        tail->len = 0;
    }
    return fan_collect(data, &s, false, count) && append(tail, s.p, (size_t)(s.end - s.p), FAN_WINDOW);
}

// Two disjoint sets of loans and layer indices. The painter only
// references the current set. The owner writes the other one, with a
// single, ordered cursor for changes of matrix and split operators.
enum { LOANS = 2 };
typedef struct FanReader {
    FanProgram *data;
    FlateFlow *flow;
    int left, count, used;
    Buffer part[LOANS];
} FanReader;

static bool fan_ahead(FanReader *r)
{
    if (!r->left || r->used == LOANS) return true;
    Buffer *b = r->part + r->used;
    --r->left;
    if (!flate_next(r->flow, b, NULL)) return false;
    if (!b->len) {
        r->left = 0;
        return true;
    }
    ++r->used;
    return fan_borrow(r->data, *b, &r->count);
}

static bool fan_read(FanProgram *data, Bytes raw)
{
    int n = 0;
    size_t room = FAN_LIMIT - data->decoded;
    FlateFlow *flow =
        !data->serial && !data->pending.len && raw.len >= (1u << 20) ? flate_lend(raw, room, data->pool, &n) : NULL;
    if (!flow) return flate_send(raw, fan_feed, data, room);
    FanReader next = {.data = data, .flow = flow, .left = n};
    data->tried = true;
    data->fan.reader = &next;
    FanCode *spare = NULL;
    int room_for_code = 0;
    bool ok = true;
    while (ok && (next.left || next.used)) {
        if (!next.used) ok = fan_ahead(&next);
        if (!ok || !next.used) break;
        FanReader current = next;
        next = (FanReader){.data = data, .flow = flow, .left = current.left};
        FanCode *code = data->code;
        int cap = data->cap;
        data->code = spare;
        data->cap = room_for_code;
        ok = fan_flush(data, code, current.count, false);
        for (int j = 0; j < current.used; ++j) flate_recycle(flow, current.part + j);
        spare = code;
        room_for_code = cap;
    }
    for (int j = 0; j < next.used; ++j) flate_recycle(flow, next.part + j);
    mem_free(spare);
    data->fan.reader = NULL;
    return flate_end(flow) && ok;
}

static bool fan_streams(File *file, Payload *part, int n, FanProgram *data)
{
    Box window = data->fan.box;
    Matrix page = data->base;
    int probe = 0;
    // Probe the first long stream. An unrelated first paint
    // should be enough to reject a whole-page interpretation.
    for (int i = 0; i < n; ++i)
        if (part[probe].data.len < (16 << 10) && part[i].data.len > part[probe].data.len) probe = i;
    if (part[probe].data.len < (16 << 10)) return false;
    Byte p[4096];
    size_t len = stream_peek(part + probe, p, sizeof p);
    int clips = 0;
    for (size_t i = 1; i + 1 < len; ++i)
        if (p[i] == 'W' && white(p[i - 1]) && (p[i + 1] == '*' || white(p[i + 1]))) ++clips;
    if (clips < 2) goto rectangles;
    if (!fronts(file, part, n)) return false;

    Buffer *out = &data->pending;
    for (int i = 0; i < n; ++i) {
        const Bytes raw = part[i].data;
        if (!raw.len) continue;
        if (i == probe) {
            if (out->len) {
                Lexer header = {out->data, out->data + out->len};
                if (!fan_setup(&header, &data->base, window, &data->paper) || !spaces(&header) ||
                    header.p != header.end)
                    return false;
                discard(out);
            }
            // Two W tokens alone are common in unrelated drawings.
            // Check that the first paint has the required syntax too.
            Matrix m = data->base;
            Lexer sample = {p, p + len};
            Paper paper = data->paper;
            if (!fan_setup(&sample, &m, window, &paper)) return false;
            sample.end = fill_end(sample.p, sample.end);
            Builder path = {0};
            Color ink;
            bool valid = sample.end && fan_slice(sample, &path, m, window, &ink, NULL);
            clear_path(&path);
            if (!valid) goto rectangles;
        }
        if (out->len && !fan_feed(data, (Bytes){(const Byte *)"\n", 1})) return false;
        if (part[i].count) {
            if (!fan_read(data, raw)) return false;
            mem_past(raw.data, raw.len);
        } else {
            for (size_t j = 0; j < raw.len; j += FAN_WINDOW / 2) {
                size_t size = raw.len - j < FAN_WINDOW / 2 ? raw.len - j : FAN_WINDOW / 2;
                if (!fan_feed(data, (Bytes){raw.data + j, size})) return false;
            }
        }
    }
    return fan_portion(data, true);
rectangles:
    data->raster = box_page(file, data->fan.im, page, (Lexer){p, p + len}, part, n);
    return data->raster != NULL;
}

static bool fan_program(File *file, Obj contents, FanProgram *data)
{
    enum { PARTS = 63 };
    Payload part[PARTS];
    const bool list = contents.kind == ARRAY;
    Lexer s = list ? elements(contents) : (Lexer){0};
    int n = 0;
    bool ok = list || contents.kind == DICT;
    for (Obj v = list ? object(&s) : contents; ok && v.kind; v = list ? object(&s) : (Obj){0}) {
        ok = n < PARTS && (!list || v.kind == REF) && stream_open(file, v, part + n);
        if (!ok) break;
        const Payload *one = part + n++;
        ok = one->data.len <= FAN_LIMIT && (!one->count || !one->filter[one->count - 1].params.kind);
    }
    ok = ok && n && fan_streams(file, part, n, data);
    while (n--) stream_close(part + n);
    return ok;
}

bool clip_page(File *file, const Page *page, Frame *im)
{
    if ((int64_t)im->w * im->h > (1 << 22) || !axial(page->ctm) || field(page->dict, "Annots").kind) return false;
    Budget scratch = {.limit = 256u << 20};
    Box window = {0, 0, im->w, im->h};
    Pool *pool = file_pool(file);
    FanProgram data = {.paper.ground = {1, 1, 1},
                       .base = page->ctm,
                       .pool = pool,
                       .fan = {.im = im, .box = window, .origin = {.5 * im->w, .5 * im->h}, .scratch = &scratch}};
    FanProgram initial = data;
    bool ok = fan_program(file, page->contents, &data);
    if (!ok && data.tried) {
        discard(&data.pending);
        mem_free(data.code);
        clear_fan(data.fan);
        data = initial;
        data.serial = true;
        ok = fan_program(file, page->contents, &data);
    }
    if (ok) {
        Obj cs = get(file, page->resources, "ColorSpace");
        ok = !field(cs, "DefaultGray").kind && !field(cs, "DefaultRGB").kind;
    }
    discard(&data.pending);
    mem_free(data.code);
    if (data.raster) {
        if (ok) im->data = data.raster;
        else mem_picture_free(data.raster);
    } else if (ok) {
        size_t bytes = (size_t)im->w * im->h * 3;
        im->data = mem_picture(bytes);
        if (im->data) {
            Color c = data.paper.ground;
            Byte rgb[] = {channel((float)c.r), channel((float)c.g), channel((float)c.b)};
            if (rgb[0] == rgb[1] && rgb[0] == rgb[2]) memset(im->data, rgb[0], bytes);
            else
                for (size_t j = 0; j < bytes; j += 3) memcpy(im->data + j, rgb, 3);
        }
        ok = im->data && parallel(pool, (im->h + BAND - 1) / BAND, finish_fan, &data.fan);
        if (!ok) {
            mem_picture_free(im->data);
            im->data = NULL;
        }
    }
    clear_fan(data.fan);
    return ok;
}

typedef struct {
    Matrix base;
    Box box;
    const Clip *parent;
    int first;
} Branch;

// A Bezier curve stays inside its control hull. A changing fill
// rectangle can therefore be equivalent to the inherited window, or
// to the same fixed crop as on the preceding layer.
static bool encloses(Path path, Matrix m, Box b)
{
    if (!matrix_ok(m) || !nonempty(b)) return false;
    for (int i = 0; i < path.n; ++i) {
        Point p = path.v[i].p;
        p = map(m, p.x, p.y);
        if (!(p.x >= b.x0 && p.x <= b.x1 && p.y >= b.y0 && p.y <= b.y1)) return false;
    }
    return true;
}

static bool cover_area(const Placed *op, Box window, const Box *crop, Box *box)
{
    const Draw *d = op->draw;
    const Clip *c = d->clip;
    Box b;
    if (d->kind != FILL || !path_box(d->path, &b)) return false;
    if (!axial(op->ctm)) {
        if (memcmp(&c->ctm, &d->ctm, sizeof(Matrix)) || !encloses(c->path, IDENTITY, b)) return false;
        *box = window;
    } else {
        *box = intersect(window, mapped_box(op->ctm, b));
        if (covers_window(*box, window)) *box = window;
    }
    if (!nonempty(*box)) return false;
    if (crop ? !memcmp(box, crop, sizeof *box) : contains(*box, window)) return true;
    Box common = crop ? intersect(*crop, *box) : *box;
    if (encloses(c->path, concat(op->base, c->ctm), common)) *box = crop ? *crop : window;
    else if (crop) return false;
    return true;
}

static bool uniform_paper(const Frame *im, Color *color)
{
    const Byte *p = im->data;
    size_t bytes = (size_t)im->w * im->h * 3;
    if (bytes < 3 || memcmp(p, p + 3, bytes - 3)) return false;
    *color = (Color){p[0] / 255., p[1] / 255., p[2] / 255.};
    return true;
}

// Validate all paints before flattening even the first contour. In
// particular, a blend can be evaluated once when its entire backdrop
// is the solid color established by the previous covering paint.
static int plan_branches(const Frame *im, const Placed *ops, int count, Branch *branch, Coat *coats, Detail *details,
                         int *length, const Color *paper)
{
    int n = 0, depth = 0;
    Box window = {0};
    Branch *b = NULL;
    int left = count;
    for (int i = 0; i < count; ++i) {
        const Placed *op = ops + i;
        const Draw *d = op->draw;
        const Clip *c = d->clip;
        if (!c || d->ink.pattern || d->ink.mask || (d->kind != FILL && d->kind != STROKE)) return 0;
        Coat *prior = depth ? coats + depth - 1 : NULL;
        bool same = b && !memcmp(&op->base, &b->base, sizeof(Matrix)) &&
                    !memcmp(&op->bounds, &ops[i - 1].bounds, sizeof(Box));
        if (same && prior->clip == c) {
            Box area;
            if (cover_area(op, window, &b->box, &area)) {
                Color ink = d->ink.color;
                if (!plain(d->ink)) {
                    if (prior->marks) return 0;
                    ink = blend_rgb(prior->ink, ink, d->ink.alpha, d->ink.mode);
                }
                *prior = (Coat){c, ink, NULL, prior->first};
            } else {
                if ((!plain(d->ink) && prior->marks) || (d->kind == STROKE && d->pen.dash) || !contains(b->box, window))
                    return 0;
                details[i] = (Detail){op, c, prior->marks};
                prior->marks = details + i;
            }
            continue;
        }
        // A short branch followed by a sibling is another painting
        // inside their common parent. Retire its stack entries and
        // evaluate those marks only where that parent remains visible.
        if (same && c->parent && c->parent != prior->clip && contains(b->box, window)) {
            for (int k = depth - 2; k >= b->first && depth - k <= 16; --k) {
                if (coats[k].clip == c) break;
                if (coats[k].clip != c->parent) continue;
                int first = (int)(coats[k + 1].first - ops);
                if (i - first > left) break;
                left -= i - first;
                prior = coats + k;
                for (int j = first; j < i; ++j) {
                    const Draw *a = ops[j].draw;
                    if (!plain(a->ink) || (a->kind == STROKE && a->pen.dash)) return 0;
                    details[j] = (Detail){ops + j, prior->clip, prior->marks};
                    prior->marks = details + j;
                }
                depth = k + 1;
                break;
            }
        }
        if (!same || c->parent != prior->clip) {
            if (prior && !plain(d->ink)) return 0;
            // A restore followed by another cover of an ancestor
            // discards all the paints in that subtree.
            if (same && c->parent) {
                int k = depth;
                while (k > b->first && coats[k - 1].clip != c) {
                    if (--left < 0) return 0;
                    --k;
                }
                if (k > b->first) {
                    Box area;
                    if (!cover_area(op, window, &b->box, &area)) return 0;
                    depth = k;
                    coats[k - 1] = (Coat){c, d->ink.color, NULL, coats[k - 1].first};
                    continue;
                }
            }
            Draw root = *d;
            root.clip = c->parent;
            Placed parent = *op;
            parent.draw = &root;
            b = branch + n++;
            b->parent = NULL;
            if (!rectangular_clip(&parent, &window)) {
                b->parent = c->parent;
                window = op->bounds;
            }
            b->base = op->base;
            b->first = depth;
            if (!prior && paper) {
                b->box = window;
                details[i] = (Detail){op, c, NULL};
                coats[depth++] = (Coat){c, *paper, details + i, op};
                continue;
            }
            if (!cover_area(op, window, NULL, &b->box)) return 0;
        } else {
            Box area;
            if (!cover_area(op, window, &b->box, &area)) {
                // A push changes visibility, not the current backdrop.
                // Carry the parent's paint list under the new mark.
                if (!contains(b->box, window) || (!plain(d->ink) && prior->marks) || (d->kind == STROKE && d->pen.dash))
                    return 0;
                details[i] = (Detail){op, c, prior->marks};
                coats[depth++] = (Coat){c, prior->ink, details + i, op};
                continue;
            }
        }
        Color ink = d->ink.color;
        if (!plain(d->ink)) {
            Color back;
            if (prior) {
                if (prior->marks) return 0;
                back = prior->ink;
            } else if (!uniform_paper(im, &back)) return 0;
            ink = blend_rgb(back, ink, d->ink.alpha, d->ink.mode);
        }
        coats[depth++] = (Coat){c, ink, NULL, op};
    }
    *length = depth;
    return n;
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

typedef struct {
    Sheet dst;
    Sweep sweep;
    Builder flat;
    Outline raw, extra, rest, next, strip;
} Exposure;

static void clear_exposure(Exposure *e)
{
    clear_path(&e->flat);
    mem_free(e->sweep.v);
    mem_free(e->raw.v);
    mem_free(e->extra.v);
    mem_free(e->rest.v);
    mem_free(e->next.v);
    mem_free(e->strip.v);
}

// A temporary subtree can only be seen in the part of its parent
// left uncovered by the next child. Intersect the paint with just
// the clips below that parent. All ancestors are already in the strip.
static bool extra_shape(Exposure *e, const Detail *mark, Box box)
{
    const Placed *op = mark->op;
    const Draw *d = op->draw;
    const Pen *pen = d->kind == STROKE ? &d->pen : NULL;
    if (!shape_edges(&e->raw, &e->flat, d->path, op->ctm, box, pen)) return false;
    if (d->clip == mark->root) return true;
    Side sides[] = {{box.y0, box.y1, box.x0, 0, 1}, {box.y0, box.y1, box.x1, 0, -1}};
    Outline frame = {sides, 2, 2};
    if (!cut(&e->sweep, &frame, &e->raw, d->even ? 1 : -1, &e->extra, NULL, box.y1, NULL)) return false;
    for (const Clip *c = d->clip; c != mark->root && e->extra.n; c = c->parent) {
        if (!c || --e->sweep.work < 0 ||
            !shape_edges(&e->raw, &e->flat, c->path, concat(op->base, c->ctm), box, NULL) ||
            !cut(&e->sweep, &e->extra, &e->raw, c->even ? 1 : -1, &e->rest, NULL, box.y1, NULL))
            return false;
        swap_outlines(&e->extra, &e->rest);
    }
    swap_outlines(&e->extra, &e->raw);
    for (int j = 0; j < e->raw.n; ++j) e->raw.v[j].tag *= 2;
    return true;
}

// Glyphs, strokes and other partial fills compete only over this
// exposed strip. Subtract each from the strip before the next paint.
static bool finish_coat(Exposure *e, Outline *area, const Coat *coat, Box box)
{
    for (const Detail *m = coat->marks; m && area->n; m = m->previous) {
        const Draw *d = m->op->draw;
        if (!extra_shape(e, m, box) ||
            !cut(&e->sweep, area, &e->raw, d->even ? 1 : -1, &e->extra, NULL, box.y1, &e->rest))
            return false;
        // Only the first partial paint may blend with the solid ground.
        Color ink = d->ink.color;
        if (!plain(d->ink)) ink = blend_rgb(coat->ink, ink, d->ink.alpha, d->ink.mode);
        deposit(&e->dst, &e->extra, ink);
        swap_outlines(area, &e->rest);
    }
    deposit(&e->dst, area, coat->ink);
    return true;
}

// The strip sweep is also the fallback for a mixed stack. Only the
// part lost to this cut needs its parent's extra paints. Keep the
// remainder live for the following clip, or finish it at end of input.
static bool finish_strip(Strip *b, Box box, const Coat *coat, const Outline *path, int rule)
{
    if (path && contains_strip(path, b, rule)) return true;
    Exposure e = {.sweep = b->sweep, .dst = b->dst};
    bool ok = true;
    if (path) {
        ok = cut(&e.sweep, &b->current, path, rule, &b->next, NULL, b->last, &e.strip);
        swap_outlines(&b->current, &b->next);
        b->left = INFINITY;
        b->right = -INFINITY;
    }
    box.y0 = fmax(box.y0, b->dst.first);
    box.y1 = fmin(box.y1, b->last);
    if (ok) ok = finish_coat(&e, path ? &e.strip : &b->current, coat, box);
    if (!path) b->current.n = 0;
    b->sweep = e.sweep;
    e.sweep.v = NULL;
    clear_exposure(&e);
    return ok;
}

// When the live outline has many more vertices than the next clip
// (e.g. glyphs cropped by moving polygons), reuse the strip sweep on
// just its remaining rows. A strip missed by the next boundary can
// retain its geometry through many layers without copying any edges.
static bool start_parts(Parts *p, const Outline *area, int64_t work)
{
    int top = (int)area->v[0].y, end = top;
    for (int i = 0; i < area->n; ++i)
        if (area->v[i].end > end) end = (int)ceil(area->v[i].end);
    if (end <= top) return false;
    int height = (end - top + MAX_BANDS - 1) / MAX_BANDS;
    int count = (end - top + height - 1) / height;
    Strip *strips = mem_zero((size_t)count, sizeof *strips);
    if (!strips) return false;
    *p = (Parts){strips, count, true, work};
    for (int k = 0; k < count; ++k) {
        Strip *b = strips + k;
        b->dst.first = top + k * height;
        b->last = b->dst.first + height;
        b->left = INFINITY;
        b->right = -INFINITY;
    }
    int room = 1 << 20;
    for (int i = 0; i < area->n; ++i) {
        const Side *a = area->v + i;
        for (int k = ((int)a->y - top) / height; k < count && strips[k].dst.first < a->end; ++k) {
            Strip *b = strips + k;
            double y = fmax(a->y, b->dst.first), z = fmin(a->end, b->last);
            Side part = {y, z, at_y(a, y), a->slope, a->tag};
            if (--room < 0 || !push_side(&b->current, part)) return false;
        }
    }
    return true;
}

static bool narrow_parts(Parts *p, const Outline *raw, int rule, const Sheet *prior)
{
    int skip = 0, stop = 0, retained = 0;
    p->live = false;
    for (int k = 0; k < p->count; ++k) {
        Strip *b = p->v + k;
        if (b->current.n) {
            Outline path = *raw;
            while (stop < path.n && path.v[stop].y < b->last) ++stop;
            while (skip < stop && path.v[skip].end <= b->dst.first) ++skip;
            if (skip) path.v += skip;
            path.n = stop - skip;
            if ((p->work -= path.n + 1) < 0) return false;
            b->sweep.work = p->work;
            if (!narrow(b, &path, rule, prior)) return false;
            p->work = b->sweep.work;
            if (b->current.n) p->live = true;
        }
        retained += b->current.cap + b->next.cap + b->sweep.cap;
        if (retained > (1 << 22)) return false;
    }
    return true;
}

static void finish_parts(Parts *p, Sheet *dst, Color ink)
{
    for (int k = 0; k < p->count; ++k) deposit(dst, &p->v[k].current, ink);
}

static void drop_parts(Parts *p)
{
    for (int k = 0; k < p->count; ++k) {
        Strip *b = p->v + k;
        mem_free(b->current.v);
        mem_free(b->next.v);
        mem_free(b->sweep.v);
    }
    mem_free(p->v);
}

static bool partition(Exposure *e, const Outline *area, const Coat *coat, int n, Matrix base, Box box)
{
    Parts p = {0};
    bool ok = start_parts(&p, area, e->sweep.work);
    for (int j = 1; ok && p.live && j < n; ++j) {
        const Clip *c = coat[j].clip;
        e->dst.ink = solid(coat[j - 1].ink);
        ok = (j == 1 || shape_edges(&e->raw, &e->flat, c->path, concat(base, c->ctm), box, NULL)) &&
             narrow_parts(&p, &e->raw, c->even ? 1 : -1, &e->dst);
    }
    if (ok) finish_parts(&p, &e->dst, coat[n - 1].ink);
    e->sweep.work = p.work;
    drop_parts(&p);
    return ok;
}

// Close the angular portion against transparency. Its surviving
// boundary, in device coordinates, is precisely the area on which
// the last color and any later layers compete.
static bool transfer_front(Fan *f, int at)
{
    Fan front = *f;
    front.mixed = true;
    front.depth = at + 1;
    front.color[front.depth] = (Channels){0};
    Outline area = {0};
    bool ok = true;
    int top = f->im->h, last = 0, w = f->im->w;
    for (int i = 0; ok && i < SECTORS; ++i) {
        Sector *s = f->sector + i;
        for (int j = 1; ok && j < s->n; ++j)
            ok = fan_edge(&front, s, s->old[j - 1].p, s->old[j].p, s->old[j].outside, front.depth);
        for (int j = 0; ok && j < s->marks.n; ++j) {
            Side e = s->marks.v[j];
            if (e.y < top) top = (int)e.y;
            if (e.end > last) last = (int)ceil(e.end);
            e.tag = e.tag > 0 ? 1 : -1;
            ok = push_side(&area, e);
        }
    }
    if (ok && area.n) {
        order_by_y(area.v, area.n);
        ok = start_parts(&f->tail, &area, 50000000);
    } else ok = false;
    mem_free(area.v);
    if (!ok) return false;
    f->extra = (Sheet){.w = w, .first = top, .pixels = mem_zero((size_t)(last - top) * (w + 1), sizeof(Delta))};
    memcpy(&f->extra.ink, &f->color[at], sizeof(Pixel));
    f->last = last;
    return f->extra.pixels != NULL;
}

static bool read_tail(Fan *f, int first, int end)
{
    if (!f->tail.v && !transfer_front(f, f->offset + first)) return false;
    Builder path = {0}, flat = {0};
    Outline raw = {0};
    bool ok = true;
    for (int i = first; ok && i < end; ++i) {
        FanCode layer = f->slice[i];
        Color ink;
        bool even;
        path.n = 0;
        // Continue checking the grammar even after the clip empties.
        ok = fan_slice(layer.code, &path, layer.base, f->box, &ink, &even);
        if (!ok || !f->tail.live) continue;
        ok = shape_edges(&raw, &flat, view_path(&path), layer.base, f->box, NULL) &&
             narrow_parts(&f->tail, &raw, even ? 1 : -1, f->extra.ink.a ? &f->extra : NULL);
        f->extra.ink = solid(ink);
    }
    if (ok && !f->more && f->tail.live) {
        Pixel c = f->extra.ink;
        finish_parts(&f->tail, &f->extra, (Color){c.r, c.g, c.b});
    }
    clear_path(&path);
    clear_path(&flat);
    mem_free(raw.v);
    return ok;
}

// The first paint is already clipped to area. Each additional clip
// exposes a strip of the preceding paint and narrows the live area.
static bool reveal(Exposure *e, Outline *area, const Coat *coat, int n, Matrix base, Box box)
{
    for (int j = 1; area->n && j < n; ++j) {
        const Clip *c = coat[j].clip;
        const Coat *prior = coat + j - 1;
        e->dst.ink = solid(prior->ink);
        if (!shape_edges(&e->raw, &e->flat, c->path, concat(base, c->ctm), box, NULL)) return false;
        if (j == 1 && n >= 32 && area->n >= 128 && area->n > 3 * e->raw.n && area->n < (1 << 20)) {
            int k = 0;
            while (k < n && !coat[k].marks) ++k;
            if (k == n) return partition(e, area, coat, n, base, box);
        }
        if (!cut(&e->sweep, area, &e->raw, c->even ? 1 : -1, &e->next, prior->marks ? NULL : &e->dst, box.y1,
                 prior->marks ? &e->strip : NULL) ||
            (prior->marks && !finish_coat(e, &e->strip, prior, box)))
            return false;
        swap_outlines(area, &e->next);
    }
    return !area->n || finish_coat(e, area, coat + n - 1, box);
}

// Only colors with extra paints need a geometric outline after the
// angular pass. Its boundary consists of all emitted segments whose
// left or right face has this label. Sort just those by label and y.
static int by_coat(const void *p, const void *q)
{
    const Side *a = p, *b = q;
    int k = abs(a->tag) - abs(b->tag);
    return k ? k : by_y(p, q);
}

static bool fan_marks(Fan *f)
{
    Outline edges = {0}, area = {0};
    int first = f->im->h, last = 0;
    bool ok = true;
    for (int i = 0; ok && i < SECTORS; ++i) {
        Outline *src = &f->sector[i].marks;
        for (int j = 0; ok && j < src->n; ++j) {
            Side e = src->v[j];
            if (e.y < first) first = (int)e.y;
            if (e.end > last) last = (int)ceil(e.end);
            ok = push_side(&edges, e);
        }
    }
    int w = f->im->w;
    Exposure e = {.sweep.work = 50000000};
    if (ok && edges.n) {
        qsort(edges.v, (size_t)edges.n, sizeof(Side), by_coat);
        f->extra = (Sheet){.w = w, .first = first, .pixels = mem_zero((size_t)(last - first) * (w + 1), sizeof(Delta))};
        f->last = last;
        e.dst = f->extra;
        ok = e.dst.pixels != NULL;
    }
    for (int i = 0; ok && i < edges.n;) {
        int k = abs(edges.v[i].tag);
        area.n = 0;
        while (ok && i < edges.n && abs(edges.v[i].tag) == k) {
            Side side = edges.v[i++];
            side.tag = side.tag > 0 ? 1 : -1;
            ok = push_side(&area, side);
        }
        int n = k == f->depth ? f->total - k + 1 : 1;
        if (ok) ok = reveal(&e, &area, f->ops + k - 1, n, f->base, f->box);
    }
    mem_free(edges.v);
    mem_free(area.v);
    clear_exposure(&e);
    return ok;
}

static bool expose_branches(Frame *im, const Branch *branch, int count, const Coat *coat, int depth)
{
    int w = im->w, h = im->h;
    Box frame = {0, 0, w, h};
    if ((int64_t)(w + 1) * h > (1 << 22)) return false;
    Exposure e = {.sweep.work = 10000000 + 30000 * (int64_t)depth,
                  .dst = {.w = w, .pixels = mem_zero((size_t)(w + 1) * h, sizeof(Delta))}};
    Outline free_area = {0}, tail = {0}, a = {0}, z = {0};
    bool ok = e.dst.pixels && push_side(&free_area, (Side){0, h, 0, 0, 1}) &&
              push_side(&free_area, (Side){0, h, w, 0, -1});
    for (int k = count - 1; ok && free_area.n && k >= 0; --k) {
        const Branch *b = branch + k;
        Box box = b->box;
        const Clip *c = coat[b->first].clip;
        int rule = c->even ? 1 : -1;
        if (!shape_edges(&e.raw, &e.flat, c->path, concat(b->base, c->ctm), box, NULL)) {
            ok = false;
            break;
        }
        Outline *root = &e.raw;
        if (b->parent || !contains(box, frame)) {
            Side sides[] = {{box.y0, box.y1, box.x0, 0, 1}, {box.y0, box.y1, box.x1, 0, -1}};
            Outline rect = {sides, 2, 2};
            if (!cut(&e.sweep, &rect, root, rule, &z, NULL, box.y1, NULL)) {
                ok = false;
                break;
            }
            // The first paint can already be inside a complex clip,
            // such as a path made by text rendering mode seven.
            for (const Clip *p = b->parent; z.n && p; p = p->parent) {
                if (--e.sweep.work < 0 || !shape_edges(&e.raw, &e.flat, p->path, concat(b->base, p->ctm), box, NULL) ||
                    !cut(&e.sweep, &z, &e.raw, p->even ? 1 : -1, &a, NULL, box.y1, NULL)) {
                    ok = false;
                    break;
                }
                swap_outlines(&z, &a);
            }
            if (!ok) break;
            for (int j = 0; j < z.n; ++j) z.v[j].tag *= 2;
            root = &z;
            rule = -1;
        }
        ok = cut(&e.sweep, &free_area, root, rule, &a, NULL, h, k ? &tail : NULL);
        swap_outlines(&free_area, &tail);
        if (ok) ok = reveal(&e, &a, coat + b->first, depth - b->first, b->base, box);
        depth = b->first;
    }
    if (ok)
        for (int j = 0; j < h; ++j) apply_deltas(im->data + (size_t)j * w * 3, e.dst.pixels + (size_t)j * (w + 1), w);
    clear_exposure(&e);
    mem_free(e.dst.pixels);
    mem_free(free_area.v);
    mem_free(tail.v);
    mem_free(a.v);
    mem_free(z.v);
    return ok;
}

// A frame with holes need not share an angular origin with the stack
// inside it. Draw the inner stack on its solid ground, then apply the
// common frame once. Neither attempt can disturb the original on failure.
static bool framed_fan(Pool *pool, Frame *im, const Branch *branch, const Coat *coat, int depth)
{
    size_t area = (size_t)im->w * im->h;
    if (depth <= BLOCK + 1 || area > (1u << 22)) return false;
    if (coat->marks) return false;
    Color c = coat->ink;
    Frame copy = *im, mask = *im;
    copy.data = mem_new(area, 3);
    mask.data = mem_zero(area, 3);
    bool ok = copy.data && mask.data;
    if (ok) {
        Byte rgb[] = {quantize(c.r), quantize(c.g), quantize(c.b)};
        if (rgb[0] == rgb[1] && rgb[0] == rgb[2]) memset(copy.data, rgb[0], 3 * area);
        else
            for (size_t j = 0; j < area; ++j) memcpy(copy.data + 3 * j, rgb, 3);
        Box frame = {0, 0, im->w, im->h};
        ok = paint_fan(pool, &copy, frame, branch->base, coat + 1, depth - 1);
    }
    if (ok) {
        Branch outside = {.base = branch->base, .box = branch->box};
        Coat white = {.clip = coat->clip, .ink = {1, 1, 1}};
        ok = expose_branches(&mask, &outside, 1, &white, 1);
    }
    if (ok)
        for (size_t j = 0; j < 3 * area; ++j) {
            unsigned a = mask.data[j];
            im->data[j] = a == 255 ? copy.data[j] : (Byte)((im->data[j] * (255 - a) + copy.data[j] * a + 127) / 255);
        }
    mem_free(mask.data);
    mem_free(copy.data);
    return ok;
}

static int paint_branches(Pool *pool, Frame *im, const Placed *ops, int count)
{
    if (count < 2 || !ops->draw->clip) return 0;
    Branch *branch = mem_new((size_t)count, sizeof *branch);
    Coat *coat = mem_new((size_t)count, sizeof *coat);
    Detail *details = mem_new((size_t)count, sizeof *details);
    int depth = 0;
    int n = 0;
    if (branch && coat && details) {
        n = plan_branches(im, ops, count, branch, coat, details, &depth, NULL);
        // A rectangle smaller than the window may be a common crop,
        // or just the very first partial paint. If the crop did not
        // hold throughout, start on the actual uniform backdrop.
        const Draw *first = ops->draw;
        Color paper;
        if (!n && ops[1].draw->clip && ops[1].draw->clip->parent == first->clip &&
            (first->kind == FILL || (first->kind == STROKE && !first->pen.dash)) && plain(first->ink) &&
            !covers(ops, ops->bounds) && uniform_paper(im, &paper))
            n = plan_branches(im, ops, count, branch, coat, details, &depth, &paper);
    }
    int ok = 0;
    if (n && depth >= 2 * n) {
        if (n == 1 && !branch->parent) {
            Box box = intersect(branch->box, (Box){0, 0, im->w, im->h});
            ok = !nonempty(box) || paint_fan(pool, im, box, branch->base, coat, depth);
            if (!ok) ok = framed_fan(pool, im, branch, coat, depth);
            if (!ok && paint_stack(pool, im, box, branch->base, coat, depth)) ok = 1;
            // A multi-pass sweep may have committed earlier rows.
            if (!ok && (int64_t)(im->w + 1) * im->h > (1 << 22)) ok = -1;
        }
        if (!ok) ok = expose_branches(im, branch, n, coat, depth);
    }
    mem_free(details);
    mem_free(coat);
    mem_free(branch);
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
        double t = (f->steps[step].start - x) / (z - x);
        Point hit = between(a, b, fmax(0, fmin(1, t)));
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
            ok = cut(&work.sweep, &space, &path, -1, &covered, NULL, end, &spare);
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
        ok = cut(&sweep, &root, c->next < 0 ? &part : &joined, s->rule, &a, NULL, b.y1, NULL);
        for (int k = s->count - 1; ok && a.n && k >= 0; --k) {
            SolidMark *p = s->marks + k;
            if (p->box.x1 <= b.x0 || p->box.x0 >= b.x1 || p->box.y1 <= b.y0 || p->box.y0 >= b.y1) continue;
            int hit = winding_box(p, b);
            if (hit == 0) continue;
            if (hit > 0) {
                deposit(&dst, &a, p->ink);
                break;
            }
            ok = cut(&sweep, &a, &p->shape, p->rule, &exposed, NULL, b.y1, &z);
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
    const Clip *c = ops->draw->clip;
    if (!c || count < 2 || (int64_t)c->path.n * count < (1 << 20) || (int64_t)im->w * im->h > (1 << 22)) return false;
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

// When many large marks overlap, sweeping all their edges together
// is quadratic. Peel off opaque paints from the front instead. record()
// kept each normalized outline contiguous and sorted by y. Its disjoint
// spans can be read by parity, irrespective of the discarded direction.
static bool peel(Frame *im, Drawing *d)
{
    int w = im->w, h = im->h;
    if ((int64_t)(w + 1) * h > (1 << 22)) return false;
    Sheet dst = {.w = w, .pixels = mem_zero((size_t)(w + 1) * h, sizeof(Delta))};
    Outline open = {0}, visible = {0}, rest = {0};
    Sweep sweep = {.work = 2000000 + 12000 * (int64_t)d->count};
    bool ok = dst.pixels && push_side(&open, (Side){0, h, 0, 0, 1}) && push_side(&open, (Side){0, h, w, 0, -1});
    for (int end = d->scene.n; ok && open.n && end;) {
        int begin = end;
        Side *v = d->scene.v;
        int k = v[end - 1].tag;
        while (begin && v[begin - 1].tag == k) v[--begin].tag = 2;
        Outline part = {v + begin, end - begin, 0};
        ok = cut(&sweep, &open, &part, 1, &visible, NULL, h, begin ? &rest : NULL);
        for (int i = begin; i < end; ++i) v[i].tag = k;
        if (!ok) break;
        Pixel c = d->ink[k].color;
        deposit(&dst, &visible, (Color){c.r, c.g, c.b});
        swap_outlines(&open, &rest);
        end = begin;
    }
    if (ok)
        for (int j = 0; j < h; ++j) apply_deltas(im->data + (size_t)j * w * 3, dst.pixels + (size_t)j * (w + 1), w);
    mem_free(dst.pixels);
    mem_free(open.v);
    mem_free(rest.v);
    mem_free(visible.v);
    mem_free(sweep.v);
    return ok;
}

// A rectangular clip chain and an axial rectangle have just two
// vertical edges after intersection. Feed them directly to the same
// visibility sweep as paths, including fractional rows and columns.
static int clipped_boxes(const Placed *ops, int count, Drawing *d)
{
    if (d) {
        d->scene.v = mem_new((size_t)count * 2, sizeof *d->scene.v);
        d->rgb = mem_new((size_t)count, sizeof *d->rgb);
        if (!d->scene.v || !d->rgb) return -1;
        d->scene.cap = 2 * count;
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
        if (!record_box(d, b, mark->ink.color)) return -1;
    }
    return count;
}

// Many sides are spread over bins by height first. Each bin is sorted on its own.
enum { SIDE_BINS = 512, SIDE_JOBS = 32 };
typedef struct {
    Side *v;
    int first[SIDE_BINS + 1];
} SideBins;

static bool sort_bins(void *arg, int job, int slot)
{
    (void)slot;
    SideBins *s = arg;
    enum { EACH = SIDE_BINS / SIDE_JOBS };
    for (int i = job * EACH; i < (job + 1) * EACH; ++i) order_by_y(s->v + s->first[i], s->first[i + 1] - s->first[i]);
    return true;
}

static bool spread_sides(Pool *pool, Outline *p)
{
    double lo = INFINITY, hi = -INFINITY;
    for (int i = 0; i < p->n; ++i) {
        lo = fmin(lo, p->v[i].y);
        hi = fmax(hi, p->v[i].y);
    }
    double scale = SIDE_BINS / (hi - lo);
    Side *v = isfinite(scale) ? mem_new((size_t)p->cap, sizeof *v) : NULL;
    if (!v) return false;
    SideBins s = {.v = v};
    int at[SIDE_BINS + 1] = {0};
#define SIDE_BIN(e) ((int)fmin(SIDE_BINS - 1, ((e)->y - lo) * scale))
    for (int i = 0; i < p->n; ++i) ++at[SIDE_BIN(p->v + i) + 1];
    for (int i = 0; i < SIDE_BINS; ++i) s.first[i + 1] = at[i + 1] += at[i];
    for (int i = 0; i < p->n; ++i) v[at[SIDE_BIN(p->v + i)]++] = p->v[i];
#undef SIDE_BIN
    mem_free(p->v);
    p->v = v;
    return parallel(pool, SIDE_JOBS, sort_bins, &s);
}

// Reverse order is common after mapping a bottom-up user space.
static void order_sides(Pool *pool, Outline *p)
{
    int i = 1;
    while (i < p->n && p->v[i - 1].y == p->v[i].y) ++i;
    if (i == p->n) return;
    bool reverse = p->v[i - 1].y > p->v[i].y;
    while (++i < p->n) {
        if (reverse ? p->v[i - 1].y < p->v[i].y : p->v[i - 1].y > p->v[i].y) {
            if (p->n < 4096 || !spread_sides(pool, p)) order_by_y(p->v, p->n);
            return;
        }
    }
    if (reverse)
        for (int j = 0; j < p->n / 2; ++j) {
            Side t = p->v[j];
            p->v[j] = p->v[p->n - 1 - j];
            p->v[p->n - 1 - j] = t;
        }
}

// Many marks sharing one frame can be composited, in order, over
// a copy of the backdrop. Only the frame is filtered as a whole.
// Keep small runs in the exact joint sweep. Bound the lookahead by
// the same limit as clip_run, even for empty paths.
static int framed_marks(const Placed *v, int count, bool repaints)
{
    if (count < 16 || v[1].draw->clip != v->draw->clip) return 0;
    int n = 0;
    int64_t vertices = 0;
    for (; n < count && n < 8192; ++n) {
        const Draw *d = v[n].draw;
        if (d->clip != v->draw->clip || (d->kind != FILL && d->kind != STROKE) ||
            memcmp(&v[n].base, &v->base, sizeof(Matrix)))
            break;
        vertices += d->path.n;
        if (repaints && !covers(v + n, v[n].bounds)) repaints = false;
    }
    // Inside a stack, solid fills that cover the whole frame replace
    // just one colour. Breaking there would cut the same edges twice.
    return !repaints && n >= 16 && vertices >= 1024 ? n : 0;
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
    Box box;
    return ops[n].draw->kind != FORM && c->parent != ops[n - 1].draw->clip &&
           !(n + 1 < count && ops[n + 1].draw->clip && ops[n + 1].draw->clip->parent == c) &&
           rectangular_clip(ops + n, &box);
}

int clip_run(const Placed *ops, int count)
{
    if (count < 1) return 0;
    const Draw *d = ops->draw;
    int left = 2000000;
    if (!d->clip) {
        // place() leaves non-axial form BBoxes in the draw list.
        if (d->kind != FORM || !d->child || d->child->group || !plain(d->ink) ||
            axial(concat(ops->ctm, d->child->matrix)))
            return 0;
        return vector_paint(d, ops->ctm, 0, false, &left);
    }
    bool nested = count > 1 && ops[1].draw->clip && ops[1].draw->clip->parent == d->clip;
    Box box;
    if (!nested && d->kind != FORM && rectangular_clip(ops, &box)) {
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
        if (count < 256) return 0;
        int boxes = clipped_boxes(ops, count < (1 << 18) ? count : (1 << 18), NULL);
        return boxes >= 256 ? boxes : 0;
    }
    int frame = framed_marks(ops, count, false);
    if (frame) return frame;
    if (replay_group(ops) || (!nested && boxed_group(ops)) || !vector_paint(d, ops->ctm, 0, false, &left)) return 0;
    int n = 1, pushes = 0, start = 0, levels = 0;
    while (n < count && n < (1 << 20) && ops[n].draw->clip) {
        if (n >= 8192 && 2 * pushes < n) break;
        const Clip *c = ops[n].draw->clip, *prev = ops[n - 1].draw->clip;
        if (c != prev && (framed_marks(ops + n, count - n, c->parent == prev) || only_boxed(ops, n, count))) break;
        if ((fine_dash(ops + n) && rectangular_clip(ops + n, &box)) || replay_group(ops + n) ||
            !vector_paint(ops[n].draw, ops[n].ctm, 0, false, &left))
            break;
        // An unrelated clip before or after a long stack should not
        // force them into a single geometric sweep. Keep marks on the
        // same clip together, including details between successive cuts.
        if (c->parent == prev) {
            ++pushes;
            if (++levels == BLOCK && start) return start;
        } else if (c == prev && levels && covers(ops + n, ops[n].bounds)) {
            ++pushes;
        } else if (c != prev) {
            if (levels >= BLOCK) break;
            start = n;
            levels = 0;
        }
        ++n;
    }
    return n;
}

int clip_sequence(Pool *pool, Frame *im, const Placed *ops, int count)
{
    if (count < 1) return 0;
    Box clip_box;
    bool boxes = count >= 256 && count <= (1 << 18) && ops->draw->kind == FILL && ops->draw->clip &&
                 ops[1].draw->clip && ops[1].draw->clip->parent != ops->draw->clip && rectangular_clip(ops, &clip_box);
    if (!boxes && count > 8192) return paint_branches(pool, im, ops, count);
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
        int stacks = paint_branches(pool, im, ops, count);
        if (stacks) return stacks;
        if (paint_fields(pool, im, ops, count) || paint_islands(pool, im, ops, count)) return 1;
        // A field or a sparse compound mask can be solved more precisely
        // above. Otherwise shared_clip can apply the frame once, without
        // putting the boundaries of unrelated marks into the same sweep.
        if (framed_marks(ops, count, false)) return 0;
    }
    // About 0.1 ms for a paint. When intricate clips need more, the
    // ordinary painters are the faster ones.
    Drawing d = {.sweep.work = 2000000 + 20000 * (int64_t)count, .boxes = boxes};
    Shares *shares = NULL;
    int ok = boxes ? clipped_boxes(ops, count, &d) == count : place_shares(pool, &d, ops, count, &shares);
    if (ok && d.scene.n && !affordable(pool, &d, im)) {
        if (d.composite || d.translucent) ok = 0;
        else if (peel(im, &d)) d.scene.n = 0;
    }
    if (ok && d.scene.n && !raster_scene(pool, im, &d)) ok = -1;
    drop_drawing(&d);
    drop_shares(shares);
    return !ok && d.sweep.work < 0 ? 2 : ok;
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
                      !memcmp(p->lengths, q->lengths, (size_t)p->n * sizeof(double)));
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
            !cut(&s->sweep, &frame, &s->raw, even ? 1 : -1, &t->edge, NULL, large.y1, NULL))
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
