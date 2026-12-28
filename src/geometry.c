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
    // Of several beginnings only the last one counts (ISO 32000-1, 8.5.2.1). The first point can be that of the
    // text before.
    if (verb == MOVE && b->n > 1 && b->v[b->n - 1].verb == MOVE) --b->n;
    if (b->n == b->cap && !grow(b, 1)) return false;
    if (verb == MOVE) b->first = b->n;
    b->v[b->n++] = (Vertex){{x, y}, verb};
    return true;
}

// What comes after a closed subpath begins another one, where that one began.
static bool begun(Builder *b)
{
    if (!b->n || b->v[b->n - 1].verb != CLOSE) return true;
    const Point p = b->v[b->n - 1].p;
    return vertex(b, MOVE, p.x, p.y);
}

bool line_on(Builder *b, double x, double y)
{
    const Vertex *last = b->n ? b->v + b->n - 1 : NULL;
    return (last && last->verb == LINE && last->p.x == x && last->p.y == y) || (begun(b) && vertex(b, LINE, x, y));
}

static bool equal(Point a, Point b) { return a.x == b.x && a.y == b.y; }

bool cubic(Builder *b, Point a, Point c, Point end)
{
    if (!b->n || !begun(b)) return false;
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

// Whether b lies on the straight way from a to c, as exactly as these numbers can say.
static bool on_the_way(Point a, Point b, Point c)
{
    const Point u = {b.x - a.x, b.y - a.y}, v = {c.x - b.x, c.y - b.y};
    const double wide = fmax(fabs(a.x), fabs(c.x)), high = fmax(fabs(a.y), fabs(c.y));
    return u.x * v.x + u.y * v.y >= 0 && fabs(u.x * v.y - u.y * v.x) <=
                                             4e-16 * (wide * (fabs(u.y) + fabs(v.y)) + high * (fabs(u.x) + fabs(v.x)));
}

// Whether the point between two lines is no corner.
static bool idle_point(const Vertex *a, const Vertex *b, Point c)
{ return b->verb == LINE && !equal(a->p, b->p) && !equal(b->p, c) && on_the_way(a->p, b->p, c); }

void tidy_outline(Builder *b, bool filled)
{
    Vertex *v = b->v;
    int n = 0, moves = 0;
    for (int i = 0; i < b->n; ++i) {
        Vertex next = v[i];
        moves += next.verb == MOVE;
        if (next.verb == CONTROL) {
            const Point c = v[i + 1].p, end = v[i + 2].p;
            i += 2;
            if (!on_the_way(v[n - 1].p, next.p, end) || !on_the_way(next.p, c, end)) {
                v[n++] = next;
                v[n++] = (Vertex){c, CONTROL};
                v[n++] = (Vertex){end, CURVE};
                continue;
            }
            next = (Vertex){end, LINE};
        }
        if (n > 1 && next.verb != MOVE && idle_point(v + n - 2, v + n - 1, next.p)) --n;
        v[n++] = next;
    }
    b->n = n;
    if (!filled || moves != 1) return;
    // Where it begins does not matter for a fill, so that this can be a corner.
    while (n > 1 && (v[n - 1].verb == CLOSE || (v[n - 1].verb == LINE && equal(v[n - 1].p, v->p)))) --n;
    while (n > 3 && idle_point(v + n - 2, v + n - 1, v->p)) --n;
    if (n > 3 && v[n - 1].verb == LINE && v[1].verb == LINE && on_the_way(v[n - 1].p, v->p, v[1].p)) {
        memmove(v, v + 1, (size_t)--n * sizeof *v);
        v->verb = MOVE;
    }
    if (n < b->n) v[n++] = (Vertex){v->p, CLOSE};
    b->n = n;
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

static bool same_part(const Vertex *a, const Vertex *b, int n)
{
    for (int i = 0; i < n; ++i)
        if (a[i].verb != b[i].verb || !equal(a[i].p, b[i].p)) return false;
    return true;
}

Path path_once(Path path, Arena *a)
{
    int parts = 0, bits = 4, n = 0;
    for (int i = 0; i < path.n; ++i) parts += path.v[i].verb == MOVE;
    while (bits < 30 && 1 << bits < 2 * parts) ++bits;
    int *slot = parts < 2 ? NULL : mem_zero((size_t)1 << bits, sizeof *slot);  // where a part begins, plus 1
    Vertex *kept = NULL;
    for (int i = 0, next; slot && i < path.n; i = next) {
        uint64_t key = 0;
        next = i;
        do {
            uint64_t part[2];
            memcpy(part, &path.v[next].p, sizeof part);
            key = (key ^ part[0]) * UINT64_C(0x9e3779b97f4a7c15);
            key = (key ^ key >> 32 ^ part[1]) * UINT64_C(0x9e3779b97f4a7c15);
        } while (++next < path.n && path.v[next].verb != MOVE);
        const int len = next - i;
        size_t k = (size_t)(key >> (64 - bits));
        for (; slot[k]; k = (k + 1) & (((size_t)1 << bits) - 1)) {
            const Vertex *v = path.v + slot[k] - 1;
            if (v + len <= path.v + i && v[len].verb == MOVE && same_part(v, path.v + i, len)) break;
        }
        if (!slot[k]) {
            slot[k] = i + 1;
            if (kept) memcpy(kept + n, path.v + i, (size_t)len * sizeof *kept);
            n += len;
        } else if (!kept) {
            if (!(kept = take(a, (size_t)path.n, sizeof *kept))) break;
            memcpy(kept, path.v, (size_t)n * sizeof *kept);
        }
    }
    mem_free(slot);
    return kept ? (Path){kept, n} : path;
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
