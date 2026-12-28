// SPDX-License-Identifier: AGPL-3.0-or-later
#include "dash.h"
#include <string.h>

// Flat-ended microscopic dashes. Partition a pixel into convex polygons
// on which the set of covering strips is constant. A periodic primitive
// integrates phase along the boundary of each such polygon without ever
// expanding an unbounded sequence of dashes.
enum { OVERLAPS = 32, SIDES = 48, SWITCHES = 1024, MAX_STRIPS = 262144, ROWS = 16 };
typedef struct {
    double a, b, c;
} Plane;
typedef struct {
    int n;
    Point v[SIDES];
} Polygon;
typedef struct {
    Point p[4], origin, frequency;
    Plane plane[4];
    Point *vertices;
    Plane *boundary;
    int n;
    Box bounds, clip;
    Color ink;
    const Placed *owner;
    const Dash *dash;
    double phase;
} Strip;
typedef struct {
    Color color;
    const Placed *owner;
    double open;
} Mixture;
typedef struct {
    int n;
    union {
        const Strip *strip[OVERLAPS];
        Mixture mix;
    };
} ListAt;
typedef struct {
    Frame *im;
    Strip *strips;
    Arena arena;
    int count, capacity;
    int *near;  // for each thread the numbers of the strips that touch its rows
    ListAt *rows;
} Work;
typedef struct {
    const ListAt *list;
    const Strip *active[OVERLAPS];
    int x, y, budget;
    Color bg, sum;
} Integral;

static inline double dot(Point p, Point q) { return p.x * q.x + p.y * q.y; }
static inline double cross(Point p, Point q) { return p.x * q.y - p.y * q.x; }
static inline Point sub(Point a, Point b) { return (Point){a.x - b.x, a.y - b.y}; }
static inline Point scale(Point a, double s) { return (Point){a.x * s, a.y * s}; }
static inline double fraction(double t) { return t - floor(t); }
// Without the special cases of fmin and fmax, which cost a call on x86.
static inline double least(double a, double b) { return a < b ? a : b; }
static inline double most(double a, double b) { return a > b ? a : b; }

static Point normal(Point t) { return (Point){-t.y, t.x}; }
static Point bisector(Point a, Point b) { return scale(normal((Point){a.x + b.x, a.y + b.y}), 1 / (1 + dot(a, b))); }

static bool reserve_strip(Work *w)
{
    if (w->count == w->capacity) {
        int n = w->capacity ? 2 * w->capacity : 256;
        if (n > MAX_STRIPS) return false;
        Strip *p = mem_resize(w->strips, (size_t)n, sizeof *p);
        if (!p) return false;
        w->strips = p;
        w->capacity = n;
    }
    return true;
}

static bool append_strip(Work *w, const Placed *op, Box clip, Matrix inv, Point a, Point b, Point u, Point l, Point r,
                         double phase)
{
    const Draw *d = op->draw;
    const Dash *dash = own_dashes(op);
    Matrix m = op->ctm;
    double radius = d->pen.width * .5;
    Strip s = {.clip = clip,
               .ink = d->ink.color,
               .owner = op,
               .dash = dash,
               .phase = phase,
               .origin = map(m, a.x, a.y),
               .bounds = {INFINITY, INFINITY, -INFINITY, -INFINITY}};
    if (!radius) {
        // A hairline is a one-pixel strip in device space. Its
        // phase still advances by the original path length, even
        // when consecutive sides have different projected scales.
        Point v = sub(b, a);
        double length = hypot(v.x, v.y);
        v = (Point){m.a * v.x + m.c * v.y, m.b * v.x + m.d * v.y};
        s.frequency = scale(u, (length / hypot(v.x, v.y)) / dash->period);
        a = s.origin;
        b = map(m, b.x, b.y);
        m = IDENTITY;
        radius = .5;
    } else {
        s.frequency = (Point){(u.x * inv.a + u.y * inv.b) / dash->period, (u.x * inv.c + u.y * inv.d) / dash->period};
    }
    double freq = hypot(s.frequency.x, s.frequency.y);
    if (!(freq > 0 && freq < 1e30)) return false;
    l = scale(l, radius);
    r = scale(r, radius);
    s.p[0] = map(m, a.x - l.x, a.y - l.y);
    s.p[1] = map(m, b.x - r.x, b.y - r.y);
    s.p[2] = map(m, b.x + r.x, b.y + r.y);
    s.p[3] = map(m, a.x + l.x, a.y + l.y);
    double sign = determinant(m) > 0 ? 1 : -1;
    for (int i = 0; i < 4; ++i) {
        Point p = s.p[i], q = s.p[(i + 1) & 3], z = s.p[(i + 2) & 3];
        if (!(fabs(p.x) < 1e12 && fabs(p.y) < 1e12) || cross(sub(q, p), sub(z, q)) * sign <= 0) return false;
        Point v = scale(normal(sub(q, p)), sign);
        s.plane[i] = (Plane){v.x, v.y, -dot(p, v)};
        s.bounds.x0 = fmin(s.bounds.x0, p.x);
        s.bounds.y0 = fmin(s.bounds.y0, p.y);
        s.bounds.x1 = fmax(s.bounds.x1, p.x);
        s.bounds.y1 = fmax(s.bounds.y1, p.y);
    }
    s.bounds = intersect(s.bounds, clip);
    if (!nonempty(s.bounds)) return true;
    if (!reserve_strip(w)) return false;
    s.n = 4;
    w->strips[w->count++] = s;
    return true;
}

// For a convex loop the inner offset can shrink to a point. Prove
// collapse by measuring two opposite supports, then use just the outer
// convex boundary; individual bisector quadrilaterals would fold over.
static bool collapsed(Work *w, const Placed *op, Box clip, Matrix inv, Vertex *v, int n, bool *done)
{
    double radius = op->draw->pen.width * .5;
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < n; ++i) {
        b.x0 = fmin(b.x0, v[i].p.x);
        b.x1 = fmax(b.x1, v[i].p.x);
        b.y0 = fmin(b.y0, v[i].p.y);
        b.y1 = fmax(b.y1, v[i].p.y);
    }
    if (fmin(b.x1 - b.x0, b.y1 - b.y0) > 2 * radius * (1 + 1e-10)) return true;
    if (n > 4096) return false;
    Point *hull = take(&w->arena, n, sizeof *hull);
    Plane *boundary = take(&w->arena, n, sizeof *boundary);
    if (!hull || !boundary) return false;
    Matrix m = op->ctm;
    double sign = 0, rotation = 0;
    for (int i = 0; i < n; ++i) {
        Point p = v[i].p, a = sub(p, v[(i + n - 1) % n].p), c = sub(v[(i + 1) % n].p, p);
        a = scale(a, 1 / hypot(a.x, a.y));
        c = scale(c, 1 / hypot(c.x, c.y));
        double turn = cross(a, c);
        if (!i) sign = turn > 0 ? 1 : -1;
        if (sign * turn < 0 || dot(a, c) < .99) return false;
        rotation += atan2(fabs(turn), dot(a, c));
        Point q = sub(p, scale(bisector(a, c), sign * radius));
        hull[i] = map(m, q.x, q.y);
    }
    if (rotation > 7) return false;
    double orient = determinant(m) > 0 ? sign : -sign;
    b = (Box){INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < n; ++i) {
        Point p = hull[i], q = hull[(i + 1) % n];
        if (!(fabs(p.x) < 1e12 && fabs(p.y) < 1e12)) return false;
        Point normal_in = scale(normal(sub(q, p)), orient);
        boundary[i] = (Plane){normal_in.x, normal_in.y, -dot(p, normal_in)};
        b.x0 = fmin(b.x0, p.x);
        b.x1 = fmax(b.x1, p.x);
        b.y0 = fmin(b.y0, p.y);
        b.y1 = fmax(b.y1, p.y);
    }
    *done = true;
    b = intersect(b, clip);
    if (!nonempty(b)) return true;
    if (!reserve_strip(w)) return false;
    Point t = sub(v[1].p, v[0].p);
    t = scale(t, 1 / hypot(t.x, t.y));
    const Dash *dash = own_dashes(op);
    w->strips[w->count++] =
        (Strip){.vertices = hull,
                .boundary = boundary,
                .n = n,
                .clip = clip,
                .bounds = b,
                .dash = dash,
                .ink = op->draw->ink.color,
                .owner = op,
                .origin = map(m, v[0].p.x, v[0].p.y),
                .phase = dash->phase / dash->period,
                .frequency = {(t.x * inv.a + t.y * inv.b) / dash->period, (t.x * inv.c + t.y * inv.d) / dash->period}};
    return true;
}

static bool corner(Work *w, const Placed *op, Box clip, Point p, Point u, Point v)
{
    Pen pen = op->draw->pen;
    Matrix m = op->ctm;
    if (!pen.width) {
        pen.width = 1;
        p = map(m, p.x, p.y);
        m = IDENTITY;
    }
    double turn = cross(u, v), radius = .5 * pen.width;
    if (fabs(turn) < 1e-14 && (dot(u, v) >= 0 || pen.join != 1)) return true;
    double r = turn >= 0 ? -radius : radius;
    Point a = scale(normal(u), r), b = scale(normal(v), r);
    if (turn < 0) {
        Point q = a;
        a = b;
        b = q;
    }
    int steps = 1;
    double angle = atan2(fabs(turn), dot(u, v));
    Point sum = {u.x + v.x, u.y + v.y};
    double den = .5 * dot(sum, sum);
    bool miter = pen.join == 0 && den > 0 && 2 <= den * pen.miter * pen.miter;
    if (pen.join == 1) {
        double size = radius * (hypot(m.a, m.b) + hypot(m.c, m.d));
        double count = ceil(angle * fmax(3, sqrt(32 * size)));
        if (!(count > 0 && count <= 256)) return false;
        steps = (int)count;
    }
    int n = miter ? 4 : steps + 2;
    Point *q = take(&w->arena, n, sizeof *q);
    Plane *boundary = take(&w->arena, n, sizeof *boundary);
    if (!q || !boundary) return false;
    q[0] = map(m, p.x, p.y);
    q[1] = map(m, p.x + a.x, p.y + a.y);
    for (int j = 1; j < steps; ++j) {
        double s = sin(angle * j / steps), c = cos(angle * j / steps);
        q[j + 1] = map(m, p.x + a.x * c - a.y * s, p.y + a.x * s + a.y * c);
    }
    if (miter) q[2] = map(m, p.x + (a.x + b.x) / den, p.y + (a.y + b.y) / den);
    q[n - 1] = map(m, p.x + b.x, p.y + b.y);
    Box bounds = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < n; ++i) {
        Point t = q[i];
        if (!(fabs(t.x) < 1e12 && fabs(t.y) < 1e12)) return false;
        Point h = scale(normal(sub(q[(i + 1) % n], t)), determinant(m) > 0 ? 1 : -1);
        boundary[i] = (Plane){h.x, h.y, -dot(h, t)};
        bounds.x0 = fmin(bounds.x0, t.x);
        bounds.x1 = fmax(bounds.x1, t.x);
        bounds.y0 = fmin(bounds.y0, t.y);
        bounds.y1 = fmax(bounds.y1, t.y);
    }
    bounds = intersect(bounds, clip);
    if (!nonempty(bounds)) return true;
    if (!reserve_strip(w)) return false;
    w->strips[w->count++] = (Strip){.vertices = q,
                                    .boundary = boundary,
                                    .n = n,
                                    .clip = clip,
                                    .bounds = bounds,
                                    .ink = op->draw->ink.color,
                                    .owner = op};
    return true;
}

static Point direction(Point d, Matrix m)
{
    Point u = {m.a * d.x + m.c * d.y, m.b * d.x + m.d * d.y};
    return scale(u, 1 / hypot(u.x, u.y));
}

static bool add_run(Work *w, const Placed *op, Box clip, Matrix inv, Vertex *v, int n)
{
    bool closed = v[n - 1].verb == CLOSE && n > 2;
    int used = 1;
    for (int j = 1; j < n; ++j) {
        Point d = sub(v[j].p, v[used - 1].p);
        if (hypot(d.x, d.y) > 1e-25) v[used++] = v[j];
    }
    n = used;
    if (n < 2) return true;
    const Dash *dash = own_dashes(op);
    double phase = dash->phase / dash->period;
    bool hairline = !op->draw->pen.width;
    if (closed && n > 3 && !hairline) {
        bool done = false;
        if (!collapsed(w, op, clip, inv, v, n - 1, &done)) return false;
        if (done) return true;
    }
    Point prev = {0};
    for (int i = 1; i < n; ++i) {
        Point a = v[i - 1].p, b = v[i].p, t = sub(b, a);
        double len = hypot(t.x, t.y);
        Point u = hairline ? direction(t, op->ctm) : scale(t, 1 / len);
        Point l = normal(u), r = l;
        if (i > 1 && dot(prev, u) >= .99) l = bisector(prev, u);
        double end = fraction(phase + fmod(len, dash->period) / dash->period);
        if (i + 1 < n) {
            Point d = sub(v[i + 1].p, b);
            Point next = hairline ? direction(d, op->ctm) : scale(d, 1 / hypot(d.x, d.y));
            if (dot(u, next) >= .99) r = bisector(u, next);
            else if (ink_across(dash, end) && !corner(w, op, clip, b, u, next)) return false;
        }
        if (!append_strip(w, op, clip, inv, a, b, u, l, r, phase)) return false;
        phase = end;
        prev = u;
    }
    return true;
}

static bool add_path(Work *w, const Placed *op)
{
    Matrix m = op->ctm, inv;
    Box clip;
    if (!rectangular_clip(op, &clip) || !invert(m, &inv)) return false;
    if (!nonempty(clip)) return true;
    Builder path = {0};
    double scale_max = hypot(m.a, m.b) + hypot(m.c, m.d);
    bool ok = flatten(&path, op->draw->path, IDENTITY, 1. / (256 * scale_max));
    for (int i = 0; ok && i < path.n;) {
        int j = i + 1;
        while (j < path.n && path.v[j].verb != MOVE) ++j;
        ok = add_run(w, op, clip, inv, path.v + i, j - i);
        i = j;
    }
    clear_path(&path);
    return ok;
}

// Primitive of a unit-period rectangular pulse of width d minus its
// mean. Center it again so the second primitive is also periodic.
static inline double first(double t, double d)
{
    t = fraction(t);
    return fmin(t, d) - d * t - .5 * d * (1 - d);
}

static inline double second(double t, double d)
{
    t = fraction(t);
    return (t <= d ? .5 * t * t : d * (t - .5 * d)) - .5 * d * t * (t + 1 - d);
}

// Green's theorem with vector field grad(t)*first(t)/|grad(t)|².
// On each edge t is affine, so the boundary integral is a divided
// difference of second(), even when the edge crosses billions of cycles.
static double pulse(const Polygon *p, double area, Point g, double phase, double d)
{
    if (d <= 0) return 0;
    if (d >= 1) return area;
    double sum = 0;
    Point a = p->v[p->n - 1];
    double ta = dot(g, a) + phase;
    for (int i = 0; i < p->n; ++i) {
        Point b = p->v[i];
        double tb = dot(g, b) + phase;
        double avg = fabs(tb - ta) < 1e-7 ? first(.5 * (ta + tb), d) : (second(tb, d) - second(ta, d)) / (tb - ta);
        sum += cross(g, sub(b, a)) * avg;
        a = b;
        ta = tb;
    }
    return fmin(area, fmax(0, d * area + sum / dot(g, g)));
}

static double local_phase(const Strip *s, Point origin)
{ return fraction(dot(s->frequency, sub(origin, s->origin))) + s->phase; }

static double covered(const Strip *s, const Polygon *poly, Point origin, double area)
{
    const Dash *d = s->dash;
#ifndef EMIPDF_NO_DASH_LIMIT
    // For a convex subset of a pixel, perimeter <= 4. The centred
    // primitive is bounded by 1/2 for any pattern. Skip its boundary
    // term only when even the worst case changes less than 1/4096 of
    // one byte level. Phase coupling is resolved separately below.
    if (dot(s->frequency, s->frequency) > 0x1p42) return area * d->duty;
#endif
    double sum = 0, phase = local_phase(s, origin);
    int n = (d->n & 1) ? 2 * d->n : d->n;
    for (int j = 0; j < n; j += 2) {
        double on = d->lengths[j % d->n] / d->period;
        sum += pulse(poly, area, s->frequency, phase, on);
        phase -= on + d->lengths[(j + 1) % d->n] / d->period;
    }
    return fmin(area, fmax(0, sum));
}
// Resolve coincident frequencies before averaging. A backwards walk
// subtracts covered intervals of the shared phase from lower inks.
typedef struct {
    double a, b;
} Interval;

static bool coupled(const Integral *z, const Polygon *poly, double area, int i, int n, const int *group, Point g,
                    const int *cycles, double *value)
{
    Point origin = {z->x, z->y};
    Interval ranges[SWITCHES];
    int count = 0;
    for (int j = i; j < n; ++j)
        if (group[i] == group[j]) {
            const Strip *s = z->active[j];
            const Dash *d = s->dash;
            double phase = local_phase(s, origin);
            int entries = (d->n & 1) ? 2 * d->n : d->n;
            for (int k = 0; k < entries; k += 2) {
                double length = d->lengths[k % d->n] / d->period;
                double begin = fraction(dot(g, s->frequency) > 0 ? -phase : phase - length);
                int repeats = cycles ? cycles[j] : 1;
                for (int r = 0; r < repeats; ++r) {
                    double a = (begin + r) / repeats, b = (begin + r + length) / repeats;
                    if (count + 2 > SWITCHES) return false;
                    ranges[count++] = (Interval){a, fmin(1, b)};
                    if (b > 1) ranges[count++] = (Interval){0, b - 1};
                }
                phase -= length + d->lengths[(k + 1) % d->n] / d->period;
            }
        }
    for (int j = 1; j < count; ++j) {
        Interval v = ranges[j];
        int k = j;
        while (k && ranges[k - 1].a > v.a) {
            ranges[k] = ranges[k - 1];
            --k;
        }
        ranges[k] = v;
    }
    double sum = 0;
    for (int j = 0; j < count;) {
        Interval r = ranges[j++];
        while (j < count && ranges[j].a <= r.b) r.b = fmax(r.b, ranges[j++].b);
        sum += pulse(poly, area, g, -r.a, r.b - r.a);
    }
    *value = fmin(area, sum);
    return true;
}

static double polygon_area(const Polygon *p)
{
    Point a = p->v[p->n - 1];
    double area = 0;
    for (int i = 0; i < p->n; ++i) {
        area += cross(a, p->v[i]);
        a = p->v[i];
    }
    return area * .5;
}

static bool split(Polygon *in, Polygon *out, Plane plane);

// Integrate an intersection by cutting one periodic family into its
// visible bands, with the other family left to the boundary primitive.
// Work depends only on the smaller number of periods in this cell.
static bool crossed(const Strip *s, const Strip *t, const Polygon *p, Point origin, double *both)
{
    Point g = s->frequency;
    double lo = INFINITY, hi = -INFINITY;
    for (int i = 0; i < p->n; ++i) {
        double x = dot(g, p->v[i]);
        lo = fmin(lo, x);
        hi = fmax(hi, x);
    }
    const Dash *d = s->dash;
    int n = (d->n & 1) ? 2 * d->n : d->n;
    if ((hi - lo + 2) * n > 96 || p->n > SIDES - 2) return false;
    double phase = local_phase(s, origin), sum = 0;
    for (int i = 0; i < n; i += 2) {
        double on = d->lengths[i % d->n] / d->period;
        // A local cycle offset avoids ever incrementing a huge
        // floating point loop variable at very high frequency.
        double base = lo - fraction(lo + phase);
        for (int k = 0; on > 0 && k <= 1 + (hi - lo); ++k) {
            double a = base + k, b = a + on;
            if (a >= hi || b <= lo) continue;
            Polygon q, discard;
            q.n = p->n;
            memcpy(q.v, p->v, p->n * sizeof *p->v);
            if (a > lo && !split(&q, &discard, (Plane){g.x, g.y, -a})) return false;
            if (q.n < 3) continue;
            if (b < hi && !split(&q, &discard, (Plane){-g.x, -g.y, b})) return false;
            if (q.n < 3) continue;
            double area = polygon_area(&q);
            if (area > 0) sum += covered(t, &q, origin, area);
        }
        phase -= on + d->lengths[(i + 1) % d->n] / d->period;
    }
    *both = sum;
    return true;
}

static bool paired_union(const Integral *z, const Polygon *p, double area, double *value)
{
    const Strip *s = z->active[0], *t = z->active[1];
    Point a = s->frequency, b = t->frequency, origin = {z->x, z->y};
    // Commensurate parallel patterns repeat on a common period, even
    // when the number of cycles inside a pixel is effectively unbounded.
    if (fabs(cross(a, b)) <= 1e-12 * sqrt(dot(a, a) * dot(b, b))) {
        double ratio = fabs(dot(a, b)) / dot(a, a);
        for (int m = 1; m <= 32; ++m) {
            double k = floor(ratio * m + .5);
            if (!(k >= 1 && k <= 32) || fabs(k - ratio * m) > 1e-11) continue;
            Point base = scale(a, 1. / m), diff = sub(scale(base, dot(a, b) < 0 ? -k : k), b);
            if (dot(diff, diff) > 1e-14 + 1e-28 * dot(b, b)) continue;
            int group[2] = {0, 0}, cycles[2] = {m, (int)k};
            if (coupled(z, p, area, 0, 2, group, base, cycles, value)) return true;
            break;
        }
    }
    if (dot(a, a) * s->dash->n * s->dash->n > dot(b, b) * t->dash->n * t->dash->n) {
        const Strip *tmp = s;
        s = t;
        t = tmp;
    }
    double both;
    if (!crossed(s, t, p, origin, &both)) return false;
    *value = fmin(area, covered(s, p, origin, area) + covered(t, p, origin, area) - both);
    return true;
}

static bool opaque_sum(Integral *z, const Polygon *p, int n, double area)
{
    // At crossings of different stripe directions the fine-scale
    // approximation factors the phase averages. Equal or reversed
    // frequency vectors must instead share one phase variable.
    int group[OVERLAPS];
    double used[OVERLAPS];
    Point origin = {z->x, z->y};
    double remaining = area;
    for (int i = n; i-- && remaining > 1e-14;) {
        const Strip *s = z->active[i];
        if (!s->dash) {
            z->sum.r += remaining * s->ink.r;
            z->sum.g += remaining * s->ink.g;
            z->sum.b += remaining * s->ink.b;
            remaining = 0;
            break;
        }
        group[i] = i;
        used[i] = 0;
        for (int j = i + 1; j < n; ++j) {
            Point b = z->active[j]->frequency;
            if (dot(b, s->frequency) < 0) b = scale(b, -1);
            Point delta = sub(b, s->frequency);
            if (dot(delta, delta) <= 1e-14 + 1e-26 * dot(b, b)) {
                group[i] = group[j];
                break;
            }
        }
        int g = group[i];
        double sum;
        if (n == 2 && !i && g != 1 && paired_union(z, p, area, &sum)) {
            g = 1;
        } else if (g == i) sum = covered(s, p, origin, area);
        else if (!coupled(z, p, area, i, n, group, s->frequency, NULL, &sum)) return false;
        double amount = fmax(0, sum - used[g]);
        if (amount <= 0 || used[g] >= area) continue;
        double weight = remaining * (amount / (area - used[g]));
        z->sum.r += weight * s->ink.r;
        z->sum.g += weight * s->ink.g;
        z->sum.b += weight * s->ink.b;
        remaining -= weight;
        used[g] = sum;
    }
    z->sum.r += remaining * z->bg.r;
    z->sum.g += remaining * z->bg.g;
    z->sum.b += remaining * z->bg.b;
    return true;
}

static bool area_sum(Integral *z, const Polygon *p, int n)
{
    double area = polygon_area(p);
    if (area < 1e-14) return true;
    if (!n) return opaque_sum(z, p, 0, area);
    if (n == 1) {
        const Strip *s = z->active[0];
        double ink = s->owner->draw->ink.alpha * (s->dash ? covered(s, p, (Point){z->x, z->y}, area) : area);
        z->sum.r += ink * s->ink.r + (area - ink) * z->bg.r;
        z->sum.g += ink * s->ink.g + (area - ink) * z->bg.g;
        z->sum.b += ink * s->ink.b + (area - ink) * z->bg.b;
        return true;
    }

    // A stroke, including all its joins and self-crossings, is a single
    // transparent object. Normal compositing is affine in each object's
    // opacity. Interpolate the opaque results, retaining phase coupling
    // between different paints even when only some of them are opaque.
    enum { LAYERS = 4 };
    unsigned bit[OVERLAPS];
    double alpha[LAYERS];
    int m = 0;
    for (int i = 0; i < n; ++i) {
        const Placed *owner = z->active[i]->owner;
        if (owner->draw->ink.alpha == 1) bit[i] = 0;
        else if (i && owner == z->active[i - 1]->owner) bit[i] = bit[i - 1];
        else {
            if (m == LAYERS) return false;
            alpha[m] = owner->draw->ink.alpha;
            bit[i] = 1u << m++;
        }
    }
    if (!m) return opaque_sum(z, p, n, area);
    for (unsigned mask = 0; mask < (1u << m); ++mask) {
        double weight = 1;
        for (int i = 0; i < m; ++i) weight *= (mask & (1u << i)) ? alpha[i] : 1 - alpha[i];
        if (!weight) continue;
        Integral t = {.x = z->x, .y = z->y, .bg = z->bg};
        int k = 0;
        for (int i = 0; i < n; ++i)
            if (!bit[i] || (mask & bit[i])) t.active[k++] = z->active[i];
        if (!opaque_sum(&t, p, k, area)) return false;
        z->sum.r += weight * t.sum.r;
        z->sum.g += weight * t.sum.g;
        z->sum.b += weight * t.sum.b;
    }
    return true;
}

static inline double side(Plane v, Point p) { return v.a * p.x + v.b * p.y + v.c; }

// Slice a convex region at a supporting line. Intersections go into
// both halves so there are no cracks or independent AA decisions.
static bool split(Polygon *in, Polygon *out, Plane plane)
{
    Polygon pos;
    pos.n = out->n = 0;
    Point a = in->v[in->n - 1];
    double d = side(plane, a);
    for (int i = 0; i < in->n; ++i) {
        Point b = in->v[i];
        double e = side(plane, b);
        if ((d < 0 && e > 0) || (d > 0 && e < 0)) {
            double t = d / (d - e);
            Point q = {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)};
            if (out->n >= SIDES || pos.n >= SIDES) return false;
            out->v[out->n++] = pos.v[pos.n++] = q;
        }
        if (out->n >= SIDES || pos.n >= SIDES) return false;
        if (e <= 0) out->v[out->n++] = b;
        if (e >= 0) pos.v[pos.n++] = b;
        a = b;
        d = e;
    }
    in->n = pos.n;
    memcpy(in->v, pos.v, (size_t)pos.n * sizeof(Point));
    return true;
}

static bool partition(Integral *z, Polygon *p, int start, int n);

// With a list, recurse into the portion outside this strip. Without
// one, only the intersection is needed for an independent integral.
static bool cut(Integral *z, Polygon *p, const Strip *s, int next, int n)
{
    Box b = s->clip;
    bool whole = b.x0 <= z->x && b.x1 >= z->x + 1 && b.y0 <= z->y && b.y1 >= z->y + 1;
    Plane clip[4] = {{1, 0, -b.x0}, {-1, 0, b.x1}, {0, 1, -b.y0}, {0, -1, b.y1}};
    const Plane *edges = s->boundary ? s->boundary : s->plane;
    for (int j = 0; j < s->n + (whole ? 0 : 4); ++j) {
        Plane v = j < s->n ? edges[j] : clip[j - s->n];
        v.c += z->x * v.a + z->y * v.b;
        if (v.c + (v.a < 0 ? v.a : 0) + (v.b < 0 ? v.b : 0) >= 0) continue;
        Polygon out;
        if (!split(p, &out, v)) return false;
        if (z->list && out.n >= 3 && !partition(z, &out, next, n)) return false;
        if (p->n < 3) return true;
    }
    return true;
}

static bool partition(Integral *z, Polygon *p, int start, int n)
{
    if (--z->budget < 0) return false;
    for (int i = start; i < z->list->n; ++i) {
        const Strip *s = z->list->strip[i];
        if (!cut(z, p, s, i + 1, n)) return false;
        if (p->n < 3) return true;
        z->active[n++] = s;
    }
    return area_sum(z, p, n);
}

// When a pixel exceeds the exact partition's storage or work bound,
// retain the integral of each clipped strip. Treat the uncovered shares
// as independent within a stroke, then apply its opacity once.
static Color composite(Mixture m)
{
    if (!m.owner) return m.color;
    Ink ink = m.owner->draw->ink;
    double a = ink.alpha * (1 - m.open);
    return (Color){m.color.r + a * (ink.color.r - m.color.r), m.color.g + a * (ink.color.g - m.color.g),
                   m.color.b + a * (ink.color.b - m.color.b)};
}

static bool mix_strip(Mixture *m, int x, int y, const Strip *s)
{
    Polygon pixel = {4, {{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
    Integral z = {.x = x, .y = y};
    if (!cut(&z, &pixel, s, 0, 0)) return false;
    if (pixel.n < 3) return true;
    double area = polygon_area(&pixel);
    if (area < 1e-14) return true;
    if (m->owner != s->owner) {
        m->color = composite(*m);
        m->owner = s->owner;
        m->open = 1;
    }
    double amount = s->dash ? covered(s, &pixel, (Point){x, y}, area) : area;
    m->open *= fmax(0, 1 - amount);
    return true;
}

static bool mix_list(ListAt *l, int x, int y, Color bg)
{
    Mixture m = {.color = bg};
    for (int i = 0; i < l->n; ++i)
        if (!mix_strip(&m, x, y, l->strip[i])) return false;
    l->mix = m;
    l->n = -1;
    return true;
}

static Color backdrop(const Byte *p) { return (Color){p[0] / 255., p[1] / 255., p[2] / 255.}; }

static bool scan(const Work *w, const int *near, int count, int y, ListAt *line)
{
    int width = w->im->w;
    Byte *dst = w->im->data + (size_t)y * width * 3;
    for (int x = 0; x < width; ++x) line[x].n = 0;
    for (int i = 0; i < count; ++i) {
        const Strip *s = w->strips + near[i];
        if (s->bounds.y0 >= y + 1 || s->bounds.y1 <= y) continue;
        double lo = INFINITY, hi = -INFINITY;
        const Point *points = s->vertices ? s->vertices : s->p;
        for (int j = 0; j < s->n; ++j) {
            Point a = points[j], b = points[j + 1 == s->n ? 0 : j + 1];
            if (a.y >= y && a.y <= y + 1) {
                lo = fmin(lo, a.x);
                hi = fmax(hi, a.x);
            }
            for (int k = y; k <= y + 1; ++k)
                if ((a.y > k) != (b.y > k)) {
                    double x = a.x + (b.x - a.x) * ((k - a.y) / (b.y - a.y));
                    lo = fmin(lo, x);
                    hi = fmax(hi, x);
                }
        }
        lo = fmax(lo, s->bounds.x0);
        hi = fmin(hi, s->bounds.x1);
        if (lo >= hi) continue;
        if (!(lo >= 0 && hi <= width)) return false;
        for (int x = (int)lo; x < hi; ++x) {
            ListAt *l = line + x;
            if (l->n == OVERLAPS && !mix_list(l, x, y, backdrop(dst + 3 * x))) return false;
            if (l->n >= 0) l->strip[l->n++] = s;
            else if (!mix_strip(&l->mix, x, y, s)) return false;
        }
    }
    for (int x = 0; x < width; ++x, dst += 3)
        if (line[x].n) {
            Polygon pixel = {4, {{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
            Integral z = {.list = line + x, .x = x, .y = y, .budget = 4096, .bg = backdrop(dst)};
            if (line[x].n > 0 && !partition(&z, &pixel, 0, 0) && !mix_list(line + x, x, y, z.bg)) return false;
            if (line[x].n < 0) z.sum = composite(line[x].mix);
            dst[0] = channel(z.sum.r);
            dst[1] = channel(z.sum.g);
            dst[2] = channel(z.sum.b);
        }
    return true;
}

static bool scan_rows(void *arg, int job, int slot)
{
    const Work *w = arg;
    int *near = w->near + (size_t)w->count * slot, n = 0;
    const int from = job * ROWS, to = from + ROWS < w->im->h ? from + ROWS : w->im->h;
    for (int i = 0; i < w->count; ++i)
        if (w->strips[i].bounds.y0 < to && w->strips[i].bounds.y1 > from) near[n++] = i;
    for (int y = from; y < to; ++y)
        if (!scan(w, near, n, y, w->rows + (size_t)w->im->w * slot)) return false;
    return true;
}

// ---- Hatchings ----------------------------------------------------------
// Parallel strips without overlaps which cross the whole region form a
// family: paint and open share are step functions of the distance along
// their common normal. With dashes this fine only the duty of a strip
// counts. In a pixel where at most one family has a border the layers mix by
// their mean shares. Where borders of several families meet, the areas of
// all combinations of sides are integrated exactly.
enum { FAMILIES = 4, HATCH_ROWS = 8 };
#define SEAM 5e-5    // gaps and overlaps of neighbours not seen as such, in pixels
#define ZONE 1.4143  // no two borders of a family in one pixel
typedef float Quad __attribute__((vector_size(16), aligned(8)));  // ink times share, open share
typedef int32_t Levels __attribute__((vector_size(16)));
typedef struct {
    double from, to;
    Quad value;
} Zone;
typedef struct {
    Point n;
    Zone *zone;
    int count;
    Color ink;
    bool plain;
} Family;  // plain: all of one ink
typedef struct {
    Frame *im;
    Family family[FAMILIES];
    int count;
    Box clip;
    bool paper;  // No earlier marks. The wide kernel supplies its own white backdrop.
} Hatching;

static int zone_cmp(const void *p, const void *q)
{
    const Zone *a = p, *b = q;
    return (a->from > b->from) - (a->from < b->from);
}

// Sort the zones and fill the gaps between them with open ones.
static bool close_family(Family *f)
{
    qsort(f->zone, (size_t)f->count, sizeof *f->zone, zone_cmp);
    const Quad open = {0, 0, 0, 1};
    for (int i = 1; i < f->count; ++i) {
        double gap = f->zone[i].from - f->zone[i - 1].to;
        if (gap < -SEAM || (gap > SEAM && gap < ZONE)) return false;
    }
    // One more at either end. Strips were collected behind that space.
    Zone *z = f->zone + f->count;
    int k = 0;
    z[k++] = (Zone){-INFINITY, f->zone[0].from, open};
    for (int i = 0; i < f->count; ++i) {
        Zone v = f->zone[i];
        if (!(v.to - v.from >= ZONE)) return false;
        if (v.from - z[k - 1].to > SEAM) {
            z[k] = (Zone){z[k - 1].to, v.from, open};
            ++k;
        }
        v.from = z[k - 1].to;
        z[k++] = v;
    }
    z[k] = (Zone){z[k - 1].to, INFINITY, open};
    f->zone = z;
    f->count = k + 1;
    return true;
}

static bool find_families(Work *w, Hatching *h)
{
    if (w->count < 16) return false;
    h->clip = w->strips[0].clip;
    Zone *zone = take(&w->arena, w->count * 3 + 3 * FAMILIES, sizeof *zone);
    if (!zone) return false;
    for (int i = 0; i < w->count; ++i) {
        const Strip *s = w->strips + i;
        Box b = s->clip, c = h->clip;
        if (s->boundary || !s->dash || !dash_unseen(s->owner) || b.x0 != c.x0 || b.x1 != c.x1 || b.y0 != c.y0 ||
            b.y1 != c.y1)
            return false;
        // Both ends must lie outside the region.
        for (int j = 1; j < 4; j += 2) {
            Plane v = s->plane[j];
            if (v.c + fmin(v.a * b.x0, v.a * b.x1) + fmin(v.b * b.y0, v.b * b.y1) < 0) return false;
        }
        Plane u = s->plane[0], v = s->plane[2];
        double p = hypot(u.a, u.b), q = hypot(v.a, v.b);
        Point n = {u.a / p, u.b / p}, m = {-v.a / q, -v.b / q};
        double from = -u.c / p, to = v.c / q;
        if (fabs(cross(n, m)) > 1e-9 || dot(n, m) < 0) return false;
        if (n.x < 0 || (n.x == 0 && n.y < 0)) {
            double t = from;
            from = -to;
            to = -t;
            n = scale(n, -1);
        }
        Family *f = h->family + h->count - 1;
        if (!h->count || fabs(cross(f->n, n)) > 1e-9 || dot(f->n, n) < 0) {
            if (h->count == FAMILIES || (h->count && !close_family(f))) return false;
            f = h->family + h->count++;
            // Each strip needs up to three places, and either end one more.
            *f = (Family){n, zone + 3 * (i + h->count - 1), 0, s->owner->draw->ink.color, true};
            // Families of one direction would share their phase.
            for (int j = 0; j + 1 < h->count; ++j)
                if (fabs(cross(h->family[j].n, n)) < 1e-6) return false;
        }
        Ink ink = s->owner->draw->ink;
        float a = (float)(ink.alpha * s->dash->duty);
        f->plain = f->plain && ink.color.r == f->ink.r && ink.color.g == f->ink.g && ink.color.b == f->ink.b;
        f->zone[f->count++] =
            (Zone){from, to, {(float)ink.color.r * a, (float)ink.color.g * a, (float)ink.color.b * a, 1 - a}};
    }
    return close_family(h->family + h->count - 1);
}

// One family seen along a row of pixels.
typedef struct {
    const Zone *z;
    double at, step;  // least distance in the first pixel, and per pixel
    double a, b;      // its spread in a pixel, by the short and the long side
    double p, s;      // the border at distance 0: x < p+s*y
    double per_step, per_s, low;
} Walk;
typedef struct {
    const Zone *zone[FAMILIES];
    float share[FAMILIES];
} Cell;
typedef struct {
    double p, s, per_s, share;
} Side;  // x < p+s*y in the unit square

// Integral of x -> min(1,max(0,x)) from 0.
static inline double ramp(double x)
{
    double c = least(1, most(0, x));
    return .5 * c * c + most(0, x - 1);
}

// Area below two borders. Only between 0 and 1 a crossing matters.
static inline double common(const Side *v, const Side *w, double per_slope)
{
    double y = (v->p - w->p) * per_slope;
    if (!(y > 0 && y < 1)) return least(v->share, w->share);
    // The steeper one is the lower one first.
    if (v->s < w->s) {
        const Side *t = v;
        v = w;
        w = t;
    }
    double x = ramp(v->p + v->s * y);
    return (x - ramp(v->p)) * v->per_s + (ramp(w->p + w->s) - x) * w->per_s;
}

// The same for any number of borders.
static double below_all(const Side *v, int n)
{
    double at[FAMILIES * FAMILIES], sum = 0, y = 0;
    int k = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j) {
            double t = (v[i].p - v[j].p) / (v[j].s - v[i].s);
            if (!(t > 0 && t < 1)) continue;
            int m = k++;
            while (m && at[m - 1] > t) {
                at[m] = at[m - 1];
                --m;
            }
            at[m] = t;
        }
    at[k++] = 1;
    for (int i = 0; i < k; ++i) {
        double end = at[i], mid = .5 * (y + end);
        int low = 0;
        for (int j = 1; j < n; ++j)
            if (v[j].p + v[j].s * mid < v[low].p + v[low].s * mid) low = j;
        sum += (ramp(v[low].p + v[low].s * end) - ramp(v[low].p + v[low].s * y)) * v[low].per_s;
        y = end;
    }
    return sum;
}

static inline Quad over(Quad under, Quad v)
{
    Quad open = {v[3], v[3], v[3], v[3]};
    return v + under * open;
}

// A pixel where borders of several families meet.
static Quad meeting(const Walk *walk, double (*per_slope)[FAMILIES], const Cell *cell, int count, int i, Quad under)
{
    Side side[FAMILIES];
    int border[FAMILIES], m = 0;
    for (int k = 0; k < count; ++k)
        if (cell->share[k] < 1) {
            const Walk *w = walk + k;
            side[m] = (Side){w->p + cell->zone[k]->to * w->per_step - i, w->s, w->per_s, cell->share[k]};
            border[m++] = k;
        }
    if (m == 2) {
        // The layers mix by mean shares and a covariance of the two.
        double both = common(side, side + 1, per_slope[border[0]][border[1]]);
        float covariance = (float)(both - side[0].share * side[1].share);
        Quad v = under, change = {0, 0, 0, 0};
        for (int k = 0; k < count; ++k) {
            const Zone *z = cell->zone[k];
            Quad open = {z->value[3], z->value[3], z->value[3], z->value[3]};
            if (k != border[0] && k != border[1]) {
                v = z->value + v * open;
                change *= open;
                continue;
            }
            float s = cell->share[k];
            Quad step = z[0].value - z[1].value, lean = {step[3], step[3], step[3], step[3]};
            change = k == border[0] ? step + v * lean : change * lean * covariance;
            v = over(v, z[1].value + step * s);
        }
        return v + change;
    }
    double area[1 << FAMILIES];
    for (int set = 0; set < 1 << m; ++set) {
        Side part[FAMILIES];
        int n = 0;
        int at[FAMILIES];
        for (int j = 0; j < m; ++j)
            if (set >> j & 1) {
                at[n] = border[j];
                part[n++] = side[j];
            }
        area[set] = !n       ? 1
                    : n == 1 ? part[0].share
                    : n == 2 ? common(part, part + 1, per_slope[at[0]][at[1]])
                             : below_all(part, n);
    }
    // Areas of the sets as such, not of all sets which contain them.
    for (int j = 0; j < m; ++j)
        for (int set = 0; set < 1 << m; ++set)
            if (!(set >> j & 1)) area[set] -= area[set | 1 << j];
    Quad v = {0, 0, 0, 0};
    for (int set = 0; set < 1 << m; ++set) {
        Quad t = under;
        for (int k = 0, j = 0; k < count; ++k) {
            const Zone *z = cell->zone[k];
            if (j < m && border[j] == k) z += !(set >> j++ & 1);
            t = over(t, z->value);
        }
        v += t * (float)area[set];
    }
    return v;
}

// ---- Eight pixels at a time ----
// For up to three oblique families of one ink each. The color of a pixel is a
// sum of products of the covers of the families, so its mean needs only the
// means of these products: areas below one, two and three borders.
typedef float Wide __attribute__((vector_size(32)));
typedef int32_t Mask __attribute__((vector_size(32)));
typedef Byte Packed __attribute__((vector_size(32)));
enum { WIDE = 8, RUN = 256 };

static inline Wide pick(Mask m, Wide a, Wide b) { return (Wide)(((Mask)a & m) | ((Mask)b & ~m)); }
static inline Wide lesser(Wide a, Wide b) { return pick(a < b, a, b); }
static inline Wide positive(Wide a) { return (Wide)((Mask)a & (a > 0)); }
static inline Wide only(Mask m, Wide v) { return (Wide)((Mask)v & m); }
static inline Wide load(const float *p)
{
    Wide v;
    memcpy(&v, p, sizeof v);
    return v;
}
static inline Wide ramps(Wide x)
{
    Wide up = positive(x), c = lesser(up, (Wide){0} + 1);
    return .5f * c * c + (up - c);
}

static bool wide_ok(const Hatching *l, const Walk *walk)
{
    for (int k = 0; k < l->count; ++k)
        if (!l->family[k].plain || !(fabs(walk[k].s) > .01 && fabs(walk[k].s) < 100)) return false;
    return l->count <= 3;
}

// What a family has in the pixels of a run: the distance from the first one to
// the end of the zone each begins in, and the cover before and behind that end.
typedef struct {
    float to[RUN + WIDE], here[RUN + WIDE], next[RUN + WIDE];
} Lookup;

static void look_up(Walk *q, int first, int n, Lookup *l)
{
    double t = q->at + first * q->step;
    for (int i = 0;; ++q->z) {
        const Zone *z = q->z;
        double rest = z->to - t, left = rest * q->per_step;
        bool last = !(left < n);
        int end = last ? n : left > 0 ? (int)ceil(left) : 0;
        const Wide zero = {0};
        Wide to = zero + (float)least(rest, 1e9), here = zero + (1 - z->value[3]);
        Wide next = z->to < INFINITY ? zero + (1 - z[1].value[3]) : zero;
        for (; i < end; i += WIDE) {
            memcpy(l->to + i, &to, sizeof to);
            memcpy(l->here + i, &here, sizeof here);
            memcpy(l->next + i, &next, sizeof next);
        }
        i = end;
        if (last) return;
    }
}

static inline __attribute__((always_inline)) void hatch_wide(const Hatching *l, const Walk *walk, int n, Byte *dst,
                                                             const int count)
{
    const Wide lane = {0, 1, 2, 3, 4, 5, 6, 7}, zero = {0}, one = zero + 1;
    // The families by falling slope of their borders: of two borders the first
    // is the lower one up to where they cross, then the second.
    int order[3] = {0, 1, 2};
    for (int k = 1; k < count; ++k)
        for (int j = k; j && walk[order[j - 1]].s < walk[order[j]].s; --j) {
            int t = order[j];
            order[j] = order[j - 1];
            order[j - 1] = t;
        }
    Walk q[3];
    float ink[3][3], per_cross[3][3], turn[3][3];
    Mask below[3][3], bottom[3];
    for (int k = 0; k < count; ++k) {
        const Color c = l->family[order[k]].ink;
        ink[k][0] = (float)c.r;
        ink[k][1] = (float)c.g;
        ink[k][2] = (float)c.b;
        q[k] = walk[order[k]];
        bottom[k] = (Mask){0} - (order[k] == 0);
        for (int j = 0; j < k; ++j) {
            per_cross[j][k] = (float)(1 / (q[j].s - q[k].s));
            turn[j][k] = (float)(q[j].per_s - q[k].per_s);
            below[j][k] = (Mask){0} - (order[j] < order[k]);
            below[k][j] = ~below[j][k];
        }
    }
    for (int first = 0; first < n; first += RUN) {
        Lookup look[3];
        float ground[3][RUN + WIDE] = {{0}};
        Wide under[3];
        int m = n - first < RUN ? n - first : RUN;
        for (int k = 0; k < count; ++k) look_up(q + k, first, m, look + k);
        bool even = l->paper || !memcmp(dst, dst + 3, (size_t)(m - 1) * 3);
        for (int c = 0; c < 3; ++c) {
            under[c] = l->paper ? one : zero + dst[c] * (1 / 255.f);
            if (!even)
                for (int i = 0; i < m; ++i) ground[c][i] = dst[3 * i + c] * (1 / 255.f);
        }
        for (int i = 0; i < m; i += WIDE, dst += 3 * WIDE) {
            // Each border is at x < p+s*y in the unit square; share is the area
            // before it, low the integral of x up to y = 0 along it.
            Wide share[3], next[3], change[3], mean[3], p[3], low[3], w[3];
            for (int k = 0; k < count; ++k) {
                float a = (float)q[k].a, b = (float)q[k].b;
                Wide u = lesser(load(look[k].to + i) - (lane + (float)i) * (float)q[k].step, zero + (a + b));
                Wide c = lesser(u, zero + a), d = lesser(positive(u - a), zero + (b - a)),
                     e = lesser(a + b - u, zero + a);
                share[k] = ((c * c - e * e + a * a) * (float)(.5 / q[k].a) + d) * (float)(1 / q[k].b);
                p[k] = (u + (float)q[k].low) * (float)q[k].per_step;
                low[k] = ramps(p[k]) * (float)q[k].per_s;
                next[k] = load(look[k].next + i);
                change[k] = load(look[k].here + i) - next[k];
                w[k] = mean[k] = next[k] + change[k] * share[k];
            }
            // What the upper one of two families hides of the lower one.
            Wide cross[3][3], area[3][3], both[3][3], part[3][3], hidden[3][3];
            for (int k = 1; k < count; ++k)
                for (int j = 0; j < k; ++j) {
                    Wide y = cross[j][k] = (p[k] - p[j]) * per_cross[j][k];
                    area[j][k] = ramps(p[j] + (float)q[j].s * y) * turn[j][k];
                    both[j][k] = pick((y > zero) & (y < one), area[j][k] - low[j] + low[k] + share[k],
                                      lesser(share[j], share[k]));
                    part[j][k] = next[k] * share[j] + change[k] * both[j][k];
                    hidden[j][k] = next[j] * mean[k] + change[j] * part[j][k];
                    w[j] -= only(below[j][k], hidden[j][k]);
                    w[k] -= only(below[k][j], hidden[j][k]);
                }
            if (count == 3) {
                Mask starts = cross[0][1] > zero, ends = cross[1][2] < one, middle = cross[0][1] < cross[1][2];
                Wide all = area[0][1] + area[1][2] - low[0] + low[2] + share[2];
                all = pick(middle, pick(starts, pick(ends, all, both[0][1]), both[1][2]), both[0][2]);
                all = next[0] * hidden[1][2] +
                      change[0] * (next[1] * part[0][2] + change[1] * (next[2] * both[0][1] + change[2] * all));
                for (int k = 0; k < 3; ++k) w[k] += only(bottom[k], all);
            }
            Wide open = one;
            for (int k = 0; k < count; ++k) open -= w[k];
            Mask pixel = {0};
            for (int c = 0; c < 3; ++c) {
                Wide v = open * (even ? under[c] : load(ground[c] + i));
                for (int k = 0; k < count; ++k) v += w[k] * ink[k][c];
                pixel |= __builtin_convertvector(v * 255 + .5f, Mask) << 8 * c;
            }
            // Three bytes of each.
            Packed t = (Packed)pixel;
            t = __builtin_shufflevector(t, t, 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 3, 7, 11, 15, 16, 17, 18, 20, 21,
                                        22, 24, 25, 26, 28, 29, 30, 19, 23, 27, 31);
            pixel = __builtin_shufflevector((Mask)t, (Mask)t, 0, 1, 2, 4, 5, 6, 3, 7);
            if (m - i >= WIDE) memcpy(dst, &pixel, 3 * WIDE);
            else memcpy(dst, &pixel, (size_t)(m - i) * 3);
        }
        dst -= 3 * ((m + WIDE - 1) / WIDE * WIDE - m);
    }
}

// Pixels from x on, each w wide, in a row from y on, h high.
static void hatch(const Hatching *l, double x, double w, int n, double y, double h, Byte *dst)
{
    Walk walk[FAMILIES];
    double per_slope[FAMILIES][FAMILIES] = {{0}};
    int count = l->count;
    for (int k = 0; k < count; ++k) {
        const Family *f = l->family + k;
        double nx = fmax(1e-6, f->n.x * w), ny = f->n.y * h, t = f->n.x * x + f->n.y * y;
        if (fabs(ny) < 1e-6) ny = 1e-6;
        int lo = 0, hi = f->count - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (f->zone[mid].to > t + fmin(0, ny)) hi = mid;
            else lo = mid + 1;
        }
        walk[k] = (Walk){f->zone + lo, t + fmin(0, ny), nx,     fmin(nx, fabs(ny)), fmax(nx, fabs(ny)),
                         -t / nx,      -ny / nx,        1 / nx, -nx / ny,           fmin(0, ny)};
        for (int j = 0; j < k; ++j) per_slope[j][k] = 1 / (walk[k].s - walk[j].s);
    }
    float part = (float)(w * h);
    if (part == 1 && n > 1 && wide_ok(l, walk)) switch (count) {
        case 1: hatch_wide(l, walk, n, dst, 1); return;
        case 2: hatch_wide(l, walk, n, dst, 2); return;
        case 3: hatch_wide(l, walk, n, dst, 3); return;
        }
    if (l->paper) memset(dst, 255, (size_t)n * 3);
    for (int first = 0; first < n; first += RUN) {
        Cell cell[RUN];
        Quad row[RUN];
        Byte borders[RUN] = {0};
        int m = n - first < RUN ? n - first : RUN;
        for (int i = 0; i < m; ++i)
            row[i] = (Quad){dst[3 * i] * (1 / 255.f), dst[3 * i + 1] * (1 / 255.f), dst[3 * i + 2] * (1 / 255.f), 0};
        for (int k = 0; k < count; ++k) {
            Walk *q = walk + k;
            float a = (float)q->a, b = (float)q->b, step = (float)q->step, half = .5f / a, inv = 1 / b;
            for (int i = 0; i < m;) {
                // All pixels whose lowest corner lies in this zone.
                const Zone *z = q->z;
                double t = q->at + (first + i) * q->step, left = (z->to - t) * q->per_step;
                if (left <= 0) {
                    ++q->z;
                    continue;
                }
                int end = left < m - i ? i + (int)ceil(left) : m;
                // Counted back from the last one, some touch the border.
                float rest = (float)(z->to - t - (end - 1 - i) * q->step), touch = (a + b - rest) * (float)q->per_step;
                int from = touch <= 0 ? end : touch < end - i ? end - (int)touch - 1 : i;
                if (from < i) from = i;
                Quad value = z[0].value, open = {value[3], value[3], value[3], value[3]};
                for (; i < from; ++i) {
                    row[i] = value + row[i] * open;
                    cell[i].zone[k] = z;
                    cell[i].share[k] = 1;
                }
                for (; i < end; ++i) {
                    float u = rest + (end - 1 - i) * step, c = u < a ? u : a, d = u - a, e = a + b - u;
                    d = d < 0 ? 0 : d;
                    d = d < b - a ? d : b - a;
                    e = e < 0 ? 0 : e;
                    e = e < a ? e : a;
                    float s = ((c * c - e * e + a * a) * half + d) * inv;
                    cell[i].zone[k] = z;
                    cell[i].share[k] = s;
                    borders[i] += s < 1;
                    row[i] = over(row[i], z[1].value + (value - z[1].value) * s);
                }
            }
        }
        for (int i = 0; i < m; ++i, dst += 3) {
            Quad v = row[i];
            if (borders[i] > 1 || part < 1) {
                Quad under = {dst[0] * (1 / 255.f), dst[1] * (1 / 255.f), dst[2] * (1 / 255.f), 0};
                if (borders[i] > 1) v = meeting(walk, per_slope, cell + i, count, first + i, under);
                v = under + (v - under) * part;
            }
            Levels c = __builtin_convertvector(v * 255 + .5f, Levels);
            c &= c > 0;
            c |= c > 255;  // all ones have 255 in the lowest byte
            for (int j = 0; j < 3; ++j) dst[j] = (Byte)c[j];
        }
    }
}

static bool hatch_rows(void *arg, int job, int slot)
{
    (void)slot;
    const Hatching *l = arg;
    Box c = l->clip;
    int end = job * HATCH_ROWS + HATCH_ROWS < l->im->h ? job * HATCH_ROWS + HATCH_ROWS : l->im->h;
    int x0 = (int)c.x0, x1 = (int)ceil(c.x1), from = (int)ceil(c.x0), to = (int)c.x1;
    for (int row = job * HATCH_ROWS; row < end; ++row) {
        double y = fmax(c.y0, row), h = fmin(c.y1, row + 1) - y;
        Byte *dst = l->im->data + (size_t)row * l->im->w * 3;
        // A full span is initialized by hatch itself. Leave white
        // paper also outside the clip and on rows the clip misses.
        if (l->paper && (h <= 0 || x0 > 0 || x1 < l->im->w)) memset(dst, 255, (size_t)l->im->w * 3);
        if (h <= 0) continue;
        if (from > to) {
            hatch(l, c.x0, c.x1 - c.x0, 1, y, h, dst + 3 * x0);
            continue;
        }
        if (x0 < from) hatch(l, c.x0, from - c.x0, 1, y, h, dst + 3 * x0);
        if (from < to) hatch(l, from, 1, to - from, y, h, dst + 3 * from);
        if (to < x1) hatch(l, to, c.x1 - to, 1, y, h, dst + 3 * to);
    }
    return true;
}

// Do all lines begin and end outside the page, as in a hatching?
static bool crossing(const Frame *im, const Placed *ops, int count)
{
    for (int i = 0; i < count; ++i) {
        Path path = ops[i].draw->path;
        Box b = intersect(ops[i].bounds, (Box){0, 0, im->w, im->h});
        for (int k = 0; k < path.n; ++k) {
            Point p = map(ops[i].ctm, path.v[k].p.x, path.v[k].p.y);
            if (path.v[k].verb == CONTROL || (p.x > b.x0 && p.x < b.x1 && p.y > b.y0 && p.y < b.y1)) return false;
        }
    }
    return true;
}

static bool strip_layer(Pool *pool, Frame *im, const Placed *ops, int count, bool hatching, bool *done, bool paper)
{
    Work w = {.im = im};
    Hatching h = {.im = im, .paper = paper};
    bool ok = true;
    for (int i = 0; ok && i < count; ++i) ok = add_path(&w, ops + i);
    if (hatching) {
        *done = ok && find_families(&w, &h);
        if (*done) ok = parallel(pool, (im->h + HATCH_ROWS - 1) / HATCH_ROWS, hatch_rows, &h);
        else ok = true;
    } else {
        if (ok) w.rows = mem_new((size_t)pool_threads(pool) * im->w, sizeof *w.rows);
        if (ok) w.near = mem_new((size_t)pool_threads(pool) * w.count + 1, sizeof *w.near);
        ok = ok && w.rows && w.near && parallel(pool, (im->h + ROWS - 1) / ROWS, scan_rows, &w);
    }
    reset(&w.arena);
    mem_free(w.near);
    mem_free(w.rows);
    mem_free(w.strips);
    return ok;
}

// Dashes of one length and direction which lie over each other share their
// phase, as with a line drawn in two colors by turns. Then the gaps of one can
// be just what the other fills, and the mean shares say nothing.
typedef struct {
    uint64_t key[3];
    double low, high, from, to;
    int op;
} Track;

static inline uint64_t rounded(double x) { return fabs(x) < 0x1p30 ? (uint64_t)llrint(x * 0x1p32) : 0; }

static int track_cmp(const void *p, const void *q)
{
    const Track *a = p, *b = q;
    for (int i = 0; i < 3; ++i)
        if (a->key[i] != b->key[i]) return a->key[i] < b->key[i] ? -1 : 1;
    return (a->low > b->low) - (a->low < b->low);
}

typedef struct {
    uint64_t key;  // the same for the same line with the same dashes and ink
    int again;     // the last one before this that is just the same, or -1
    int mate;      // the last mark that shares its phase with this one, or -1
} Line;

static uint64_t hash(uint64_t key, const void *data, size_t n)
{
    for (const Byte *p = data; n >= 8; p += 8, n -= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        key = (key ^ key >> 32 ^ v) * UINT64_C(0x9e3779b97f4a7c15);
    }
    return key;
}

static int line_cmp(const void *p, const void *q)
{
    const Line *a = *(Line *const *)p, *b = *(Line *const *)q;
    return a->key != b->key ? (a->key < b->key ? -1 : 1) : (a > b) - (a < b);
}

static bool find_repeats(const Placed *ops, int count, Line *line)
{
    Line **by = mem_new((size_t)count, sizeof *by);
    if (!by) return false;
    for (int i = 0; i < count; ++i) {
        const Draw *d = ops[i].draw;
        const Dash *dash = own_dashes(ops + i);
        uint64_t key = hash(hash((uint64_t)d->path.n, &ops[i].ctm, sizeof(Matrix)), &ops[i].bounds, sizeof(Box));
        key = hash(hash(hash(key, &d->pen.width, 8), &d->ink.alpha, 8), &d->ink.color, sizeof(Color));
        key = hash(hash(key, &dash->phase, 8), dash->lengths, (size_t)dash->n * 8);
        for (int k = 0; k < d->path.n; ++k) key = hash(key ^ d->path.v[k].verb, &d->path.v[k].p, sizeof(Point));
        line[i] = (Line){key, -1, -1};
        by[i] = line + i;
    }
    qsort(by, (size_t)count, sizeof *by, line_cmp);
    for (int i = 1; i < count; ++i)
        if (by[i]->key == by[i - 1]->key) by[i]->again = (int)(by[i - 1] - line);
    mem_free(by);
    return true;
}

static bool find_mates(const Placed *ops, int count, Line *line)
{
    size_t n = 0, cap = 0;
    for (int i = 0; i < count; ++i) cap += (size_t)ops[i].draw->path.n;
    Track *track = mem_new(cap, sizeof *track);
    if (!track) return false;
    for (int i = 0; i < count; ++i) {
        const Draw *d = ops[i].draw;
        Matrix m = ops[i].ctm, inv;
        if (!dash_unseen(ops + i) || !invert(m, &inv)) continue;
        double r = d->pen.width ? .5 * d->pen.width * hypot(hypot(m.a, m.b), hypot(m.c, m.d)) : .5;
        for (int k = 1, legs; k < d->path.n; k += legs) {
            const Vertex *v = d->path.v + k;
            legs = v->verb == CONTROL ? 3 : 1;
            if (v->verb == MOVE) continue;
            Point p = v[-1].p, q = v->p, u = sub(q, p), f;
            double len = hypot(u.x, u.y);
            if (!(len > 0)) continue;
            u = scale(u, 1 / len);
            p = map(m, p.x, p.y);
            q = map(m, q.x, q.y);
            // As for a strip.
            if (d->pen.width) f = (Point){u.x * inv.a + u.y * inv.b, u.x * inv.c + u.y * inv.d};
            else {
                Point t = sub(q, p);
                f = scale(t, len / dot(t, t));
            }
            double size = hypot(f.x, f.y);
            if (!(size > 1e-30 && size < 1e30)) continue;
            f = scale(f, (f.x < 0 || (f.x == 0 && f.y < 0) ? -1 : 1) / size);
            double a = cross(f, p), b = cross(f, q), s = dot(f, p), t = dot(f, q);
            Track *z = track + n++;
            *z = (Track){{rounded(f.x), rounded(f.y), rounded(log2(size / d->pen.dash->period))},
                         least(a, b) - r,
                         most(a, b) + r,
                         least(s, t),
                         most(s, t),
                         i};
            // Curves only stay together if they are the same.
            for (int j = 1; j < legs; ++j) {
                p = map(m, v[j].p.x, v[j].p.y);
                z->key[0] = z->key[0] * 31 + rounded((p.x - q.x) * 0x1p-12);
                z->key[1] = z->key[1] * 31 + rounded((p.y - q.y) * 0x1p-12);
                q = p;
            }
        }
    }
    qsort(track, n, sizeof *track, track_cmp);
    size_t budget = 32 * n;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n && budget; ++j, --budget) {
            const Track *a = track + i, *b = track + j;
            if (memcmp(a->key, b->key, sizeof a->key) || b->low >= a->high) break;
            if (!(least(a->to, b->to) - most(a->from, b->from) > 1e-6)) continue;
            // A line that is painted again gets darker, like any other.
            if (a->op != b->op && line[a->op].key == line[b->op].key) continue;
            int first = a->op < b->op ? a->op : b->op, last = a->op + b->op - first;
            if (last > line[first].mate) line[first].mate = last;
        }
    mem_free(track);
    return true;
}

// Do most pixels meet more strips than can be told apart, and is that a lot of work?
static bool heaped(const Placed *ops, int count)
{
    double sum = 0;
    Box all = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < count; ++i) {
        const Draw *d = ops[i].draw;
        const Matrix m = ops[i].ctm;
        const Box b = ops[i].bounds;
        const double r = d->pen.width ? .5 * d->pen.width * hypot(hypot(m.a, m.b), hypot(m.c, m.d)) : .5;
        for (int k = 1; k < d->path.n; ++k) {
            if (d->path.v[k].verb == MOVE) continue;
            const Point p = map(m, d->path.v[k - 1].p.x, d->path.v[k - 1].p.y),
                        q = map(m, d->path.v[k].p.x, d->path.v[k].p.y);
            const Box c = intersect(
                b, (Box){least(p.x, q.x) - r, least(p.y, q.y) - r, most(p.x, q.x) + r, most(p.y, q.y) + r});
            if (nonempty(c))
                sum += least((c.x1 - c.x0 + 1) * (c.y1 - c.y0 + 1), (hypot(p.x - q.x, p.y - q.y) + 1) * (2 * r + 1));
        }
        all = (Box){least(all.x0, b.x0), least(all.y0, b.y0), most(all.x1, b.x1), most(all.y1, b.y1)};
    }
    return sum > 0x1p26 && sum > OVERLAPS * (all.x1 - all.x0) * (all.y1 - all.y0);
}

// In a heap of lines nobody sees where each dash lies. Paint an even share of ink, as for finer ones.
static bool paint_heap(Pool *pool, Frame *im, const Placed *ops, int count)
{
    Arena a = {0};
    Placed *v = take(&a, (size_t)count, sizeof *v);
    Draw *d = take(&a, (size_t)count, sizeof *d);
    bool ok = v && d;
    for (int i = 0; ok && i < count; ++i) {
        v[i] = ops[i];
        if (dash_unseen(ops + i)) continue;
        const Dash *old = own_dashes(ops + i);
        Dash *dash = take(&a, 1, sizeof *dash + (size_t)old->n * sizeof *dash->lengths);
        if (!(ok = dash != NULL)) break;
        // Even the longest period of a fine dash is half a pixel.
        *dash = (Dash){.n = old->n,
                       .phase = old->phase / 16,
                       .period = old->period / 16,
                       .duty = old->duty,
                       .lengths = (double *)(dash + 1)};
        for (int k = 0; k < old->n; ++k) dash->lengths[k] = old->lengths[k] / 16;
        d[i] = *ops[i].draw;
        d[i].pen.dash = dash;
        v[i].draw = d + i;
    }
    ok = ok && paint(pool, im, v, count, false);
    reset(&a);
    return ok;
}

bool dash_paint(Pool *pool, Frame *im, const Placed *ops, int count, bool paper)
{
    if (count < 1) return false;
    bool ok = true, done = false;
    if (crossing(im, ops, count)) ok = strip_layer(pool, im, ops, count, true, &done, paper);
    if (!ok || done) return ok;
    if (paper && !paint(pool, im, NULL, 0, true)) return false;
    if (heaped(ops, count)) return paint_heap(pool, im, ops, count);
    enum { LAYERS = 32 };
    int layers = 0;
    Line *line = mem_new((size_t)count, sizeof *line);
    ok = line && find_repeats(ops, count, line) && find_mates(ops, count, line);
    for (int i = 0, n; ok && i < count; i += n) {
        for (n = 0; i + n < count && line[i + n].mate < 0 && dash_unseen(ops + i + n);) ++n;
        if (n) {
            ok = paint(pool, im, ops + i, n, false);
            continue;
        }
        int last = i;
        for (; i + n < count && (i + n <= last || line[i + n].mate >= 0 || !dash_unseen(ops + i + n)); ++n) {
            if (line[i + n].again >= i && layers < LAYERS) break;
            if (line[i + n].mate > last) last = line[i + n].mate;
        }
        ok = strip_layer(pool, im, ops + i, n, false, &done, false);
        ++layers;
    }
    mem_free(line);
    return ok;
}
