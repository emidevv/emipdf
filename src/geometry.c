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

bool path_box(Path p, Box *box)
{
    while (p.n > 4 && p.v[p.n - 1].verb == MOVE) --p.n;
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
