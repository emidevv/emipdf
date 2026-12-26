// SPDX-License-Identifier: AGPL-3.0-or-later
#include "micro.h"
#include <stdlib.h>

// Between consecutive projected vertices (or crossings) the filled
// intervals are trapezoids. Their combined length is affine, so the
// cumulative area up to an arbitrary cut is a piecewise quadratic.
typedef struct {
    double a, b, lo, hi;
    int winding;
} Edge;
typedef struct {
    double a, b;
    int sign;
} Hit;
typedef struct {
    double lo, hi, top, bottom;
} Strip;
typedef struct {
    double x, end, sum, height, slope;
    int first, count;
} Knot;
enum { BINS = 128 };
typedef struct Marginal {
    Knot *knots;
    Strip *strips;
    int count, used;
    double start, per_unit;
    uint16_t bin[BINS];
} Marginal;

static int compare(const void *p, const void *q)
{
    double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}

static inline double ordinate(const Edge *e, double x)
{ return e->lo + (e->hi - e->lo) * ((x - e->a) / (e->b - e->a)); }

enum { EDGES = 1024, EVENTS = EDGES * 2, ACTIVE = 48, MAX_STRIPS = 16384 };

static bool prepare(Micro *g, Arena *arena, Path path, int axis)
{
    Edge line[EDGES];
    double events[EVENTS];
    int n = 0, m = path.n;
    if (m > EDGES) return false;
    for (int j = 0, start = 0; j < m; ++j) {
        if (path.v[j].verb == MOVE) start = j;
        Point a = path.v[j].p;
        Point b = path.v[j + 1 == m || path.v[j + 1].verb == MOVE ? start : j + 1].p;
        if (axis) {
            a = (Point){a.y, a.x};
            b = (Point){b.y, b.x};
        }
        events[j] = a.x;
        if (a.x < b.x) line[n++] = (Edge){a.x, b.x, a.y, b.y, 1};
        if (b.x < a.x) line[n++] = (Edge){b.x, a.x, b.y, a.y, -1};
    }
    if (!n) return false;
    // Real glyphs may contain overlapping contours. Split any reversal
    // of edge order before summing the nonzero spans.
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i) {
            const Edge *u = line + i, *v = line + j;
            if (u->a >= v->b || v->a >= u->b) continue;
            double a = u->a > v->a ? u->a : v->a, b = u->b < v->b ? u->b : v->b;
            double lo = ordinate(u, a) - ordinate(v, a), hi = ordinate(u, b) - ordinate(v, b);
            if (lo * hi < 0) {
                if (m == EVENTS) return false;
                events[m++] = a + (b - a) * lo / (lo - hi);
            }
        }
    qsort(events, (size_t)m, sizeof *events, compare);
    Marginal *curve = take(arena, 1, sizeof *curve);
    if (!curve) return false;
    // Wide event sets with many subpaths are handled by the ordinary
    // text renderer. A narrow table bounds setup work per font.
    *curve = (Marginal){.knots = take(arena, m, sizeof(Knot))};
    int capacity = m * 6 < MAX_STRIPS ? m * 6 : MAX_STRIPS;
    if (!axis) curve->strips = take(arena, capacity, sizeof(Strip));
    if (!curve->knots || (!axis && !curve->strips)) return false;
    g->axis[axis] = curve;
    double area = 0;
    for (int i = 1; i < m; ++i) {
        double a = events[i - 1], b = events[i];
        if (a == b) continue;
        Hit active[ACTIVE];
        int count = 0;
        for (int j = 0; j < n; ++j) {
            const Edge *e = line + j;
            if (e->a > a || e->b < b) continue;
            Hit h = {ordinate(e, a), ordinate(e, b), e->winding};
            if (count == ACTIVE) return false;
            int k = count++;
            while (k && active[k - 1].a + active[k - 1].b > h.a + h.b) {
                active[k] = active[k - 1];
                --k;
            }
            active[k] = h;
        }
        Knot *knot = curve->knots + curve->count++;
        *knot = (Knot){.x = a, .end = b, .sum = area, .first = curve->used};
        int wind = 0;
        double start = 0, end = 0;
        Hit first = {0};
        for (int j = 0; j < count; ++j) {
            Hit h = active[j];
            if (!wind) first = h;
            wind += h.sign;
            if (!wind) {
                start += h.a - first.a;
                end += h.b - first.b;
                if (!axis) {
                    if (curve->used == capacity) return false;
                    curve->strips[curve->used++] = (Strip){first.a, first.b, h.a, h.b};
                    ++knot->count;
                }
            }
        }
        if (wind) return false;
        knot->height = start;
        knot->slope = (end - start) / (b - a);
        area += .5 * (start + end) * (b - a);
        if (!isfinite(knot->slope)) return false;
    }
    if (!isfinite(area) || area < 0) return false;
    if (!curve->count) return false;
    curve->start = events[0];
    curve->per_unit = BINS / (events[m - 1] - events[0]);
    if (!isfinite(curve->per_unit)) return false;
    int pos = 0;
    for (int j = 0; j < BINS; ++j) {
        double x = events[0] + j / curve->per_unit;
        while (pos + 1 < curve->count && curve->knots[pos].end <= x) ++pos;
        curve->bin[j] = (uint16_t)pos;
    }
    if (axis) {
        g->box.y0 = events[0];
        g->box.y1 = events[m - 1];
        return fabs(g->area - area) <= 1e-8 * (1 + area);
    }
    g->box.x0 = events[0];
    g->box.x1 = events[m - 1];
    g->area = area;
    return true;
}

bool micro_prepare(Micro *g, Arena *arena, Path path, Matrix m)
{
    if (!path.n) return true;
    Builder b = {0};
    double scale = fmax(fabs(m.a) + fabs(m.c), fabs(m.b) + fabs(m.d));
    if (!(scale > 0 && scale < 1e12)) return false;
    bool ok = flatten(&b, path, m, scale / 8192.) && prepare(g, arena, view_path(&b), 0) &&
              prepare(g, arena, view_path(&b), 1);
    clear_path(&b);
    return ok;
}

// Average of min(y,limit) over a linear segment with endpoint heights a,b.
static inline double below(double a, double b, double limit)
{
    if (a <= limit && b <= limit) return .5 * (a + b);
    if (a >= limit && b >= limit) return limit;
    double t = (limit - a) / (b - a);
    if (a < limit) return limit - .5 * t * (limit - a);
    return limit - .5 * (1 - t) * (limit - b);
}

double micro_corner(const Micro *g, double x, double y)
{
    if (x <= g->box.x0 || y <= g->box.y0 || !g->area) return 0;
    const Marginal *c = g->axis[0];
    double sum = 0;
    for (int i = 0; i < c->count; ++i) {
        const Knot *k = c->knots + i;
        if (k->x >= x) break;
        // Only the last occupied interval can require interpolation
        // in x. Most have a full width and a trivial y cut.
        double width = k->end - k->x;
        if (k->end <= x) {
            for (int j = 0; j < k->count; ++j) {
                Strip s = c->strips[k->first + j];
                if (y <= s.lo && y <= s.hi) continue;
                double lo = below(s.lo, s.hi, y);
                double hi = below(s.top, s.bottom, y);
                sum += width * (hi - lo);
            }
        } else {
            double t = (x - k->x) / width;
            for (int j = 0; j < k->count; ++j) {
                Strip s = c->strips[k->first + j];
                double lo = below(s.lo, s.lo + t * (s.hi - s.lo), y);
                double hi = below(s.top, s.top + t * (s.bottom - s.top), y);
                sum += (x - k->x) * (hi - lo);
            }
            break;
        }
    }
    return sum;
}

double micro_cut(const Micro *g, int axis, double x)
{
#ifdef EMIPDF_NO_GLYPH_CDF
    return axis ? micro_corner(g, g->box.x1, x) : micro_corner(g, x, g->box.y1);
#else
    const Marginal *c = g->axis[axis];
    double index = (x - c->start) * c->per_unit;
    if (!(index > 0)) return 0;
    int a = c->bin[index >= BINS ? BINS - 1 : (int)index];
    // Bucket positions are hints. Resolve even exact knot hits in
    // double precision on the original coordinates.
    while (a > 0 && x < c->knots[a].x) --a;
    while (a < c->count && x >= c->knots[a].end) ++a;
    if (a == c->count) return g->area;
    const Knot *k = c->knots + a;
    double dx = x - k->x;
    return dx <= 0 ? k->sum : k->sum + dx * (k->height + .5 * dx * k->slope);
#endif
}
