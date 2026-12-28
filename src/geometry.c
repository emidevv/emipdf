// SPDX-License-Identifier: AGPL-3.0-or-later
#include "path.h"
#include <string.h>

#define MAX_VERTICES (1 << 24)

static bool grow(Builder *b, int n)
{
    if (b->n > MAX_VERTICES - n) return false;
    int cap = b->cap ? b->cap : 32;
    while (cap < b->n + n) cap *= 2;
    Vertex *v = mem_resize(b->v, (size_t)cap, sizeof *v);
    if (!v) return false;
    b->v = v;
    b->cap = cap;
    return true;
}

bool vertex(Builder *b, Verb verb, double x, double y)
{
    if (!(fabs(x) < 1e40 && fabs(y) < 1e40) || (!b->n && verb != MOVE)) return false;
    if (b->n == b->cap && !grow(b, 1)) return false;
    if (verb == MOVE) b->first = b->n;
    b->v[b->n++] = (Vertex){{x, y}, verb};
    return true;
}

bool line_on(Builder *b, double x, double y)
{
    const Vertex *last = b->n ? b->v + b->n - 1 : NULL;
    return (last && last->verb == LINE && last->p.x == x && last->p.y == y) || vertex(b, LINE, x, y);
}

static bool equal(Point a, Point b) { return a.x == b.x && a.y == b.y; }

bool cubic(Builder *b, Point a, Point c, Point end)
{
    if (!b->n) return false;
    Point start = b->v[b->n - 1].p;
    if ((equal(a, start) && (equal(c, end) || equal(c, start))) || (equal(a, end) && equal(c, end)))
        return vertex(b, LINE, end.x, end.y);
    return vertex(b, CONTROL, a.x, a.y) && vertex(b, CONTROL, c.x, c.y) && vertex(b, CURVE, end.x, end.y);
}

bool close_path(Builder *b)
{
    if (!b->n) return false;
    Point p = b->v[b->first].p;
    return b->v[b->n - 1].verb == CLOSE || vertex(b, CLOSE, p.x, p.y);
}

bool rectangle(Builder *b, double x, double y, double w, double h)
{
    return vertex(b, MOVE, x, y) && vertex(b, LINE, x + w, y) && vertex(b, LINE, x + w, y + h) &&
           vertex(b, LINE, x, y + h) && close_path(b);
}

bool freeze(Builder *b, Arena *a, Path *path)
{
    if (!b->n) {
        *path = (Path){0};
        return true;
    }
    if (b->n >= LONG_PATH) {
        // The arena takes over the memory itself.
        Vertex *all = mem_resize(b->v, (size_t)b->n, sizeof *all);
        if (all) {
            b->v = all;
            b->cap = b->n;
        }
        if (!adopt(a, b->v)) return false;
        *path = (Path){b->v, b->n};
        *b = (Builder){0};
        return true;
    }
    Vertex *v = take(a, (size_t)b->n, sizeof *v);
    if (!v) return false;
    memcpy(v, b->v, (size_t)b->n * sizeof *v);
    *path = (Path){v, b->n};
    return true;
}

void clear_path(Builder *b)
{
    mem_free(b->v);
    *b = (Builder){0};
}

Path without_points(Path p)
{
    while (p.n > 1 && (p.v[p.n - 1].verb == MOVE || (p.v[p.n - 1].verb == CLOSE && p.v[p.n - 2].verb == MOVE))) --p.n;
    return p;
}

bool path_box(Path p, Box *box)
{
    p = without_points(p);
    if (p.n < 4 || p.n > 6 || p.v[0].verb != MOVE) return false;
    for (int i = 1; i < 4; ++i)
        if (p.v[i].verb != LINE) return false;
    Point a = p.v[0].p, b = p.v[1].p, c = p.v[2].p, d = p.v[3].p;
    for (int i = 4; i < p.n; ++i)
        if ((p.v[i].verb != LINE && p.v[i].verb != CLOSE) || !equal(p.v[i].p, a)) return false;
    if (!((a.x == b.x && b.y == c.y && c.x == d.x && d.y == a.y) ||
          (a.y == b.y && b.x == c.x && c.y == d.y && d.x == a.x)))
        return false;
    *box = (Box){fmin(a.x, c.x), fmin(a.y, c.y), fmax(a.x, c.x), fmax(a.y, c.y)};
    return nonempty(*box);
}

Box outline_box(Path path, Matrix m)
{
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < path.n; ++i) {
        const Point p = map(m, path.v[i].p.x, path.v[i].p.y);
        b.x0 = p.x < b.x0 ? p.x : b.x0;
        b.x1 = p.x > b.x1 ? p.x : b.x1;
        b.y0 = p.y < b.y0 ? p.y : b.y0;
        b.y1 = p.y > b.y1 ? p.y : b.y1;
    }
    return b;
}

// Whether a side of an outline stays out of the box. Counts how often the sides
// go around its middle.
static bool passes(Point a, Point c, Box b, int *winding)
{
    if (!((a.x <= b.x0 && c.x <= b.x0) || (a.x >= b.x1 && c.x >= b.x1) || (a.y <= b.y0 && c.y <= b.y0) ||
          (a.y >= b.y1 && c.y >= b.y1))) {
        double dx = c.x - a.x, dy = c.y - a.y;
        double s[] = {dx * (b.y0 - a.y) - dy * (b.x0 - a.x), dx * (b.y0 - a.y) - dy * (b.x1 - a.x),
                      dx * (b.y1 - a.y) - dy * (b.x0 - a.x), dx * (b.y1 - a.y) - dy * (b.x1 - a.x)};
        if (!((s[0] >= 0 && s[1] >= 0 && s[2] >= 0 && s[3] >= 0) || (s[0] <= 0 && s[1] <= 0 && s[2] <= 0 && s[3] <= 0)))
            return false;
    }
    double x = .5 * (b.x0 + b.x1), y = .5 * (b.y0 + b.y1);
    if ((a.y > y) != (c.y > y) && a.x + (y - a.y) / (c.y - a.y) * (c.x - a.x) > x) *winding += c.y > y ? 1 : -1;
    return true;
}

static Point halfway(Point a, Point b) { return (Point){.5 * (a.x + b.x), .5 * (a.y + b.y)}; }

// A curve lies between its four points. Where that is too much its halves are looked at.
static bool curve_passes(Point a, Point p, Point q, Point d, Box b, int *winding, int halvings)
{
    Box h = {fmin(fmin(a.x, p.x), fmin(q.x, d.x)), fmin(fmin(a.y, p.y), fmin(q.y, d.y)),
             fmax(fmax(a.x, p.x), fmax(q.x, d.x)), fmax(fmax(a.y, p.y), fmax(q.y, d.y))};
    if (h.x1 <= b.x0 || h.x0 >= b.x1 || h.y1 <= b.y0 || h.y0 >= b.y1) return passes(a, d, b, winding);
    if (!halvings--) return false;
    Point l = halfway(a, p), m = halfway(p, q), r = halfway(q, d), s = halfway(l, m), t = halfway(m, r), c = halfway(s, t);
    if (c.x > b.x0 && c.x < b.x1 && c.y > b.y0 && c.y < b.y1) return false;
    return curve_passes(a, l, s, c, b, winding, halvings) && curve_passes(c, t, r, d, b, winding, halvings);
}

bool surrounds(Path path, Matrix m, bool even, Box b)
{
    enum { HALVINGS = 8 };
    Point first = {0}, last = {0};
    int winding = 0;
    if (!matrix_ok(m)) return false;
    for (int i = 0; i < path.n; ++i) {
        Point p = map(m, path.v[i].p.x, path.v[i].p.y);
        if (path.v[i].verb == MOVE) {
            if (i && !passes(last, first, b, &winding)) return false;
            first = p;
        } else if (path.v[i].verb == CONTROL) {
            if (i + 2 >= path.n) return false;
            Point q = map(m, path.v[i + 1].p.x, path.v[i + 1].p.y);
            i += 2;
            Point to = map(m, path.v[i].p.x, path.v[i].p.y);
            if (!curve_passes(last, p, q, to, b, &winding, HALVINGS)) return false;
            p = to;
        } else if (!passes(last, p, b, &winding)) return false;
        last = p;
    }
    return path.n && passes(last, first, b, &winding) && (even ? winding & 1 : winding != 0);
}
