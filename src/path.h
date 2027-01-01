// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "geom.h"
#include "memory.h"
#include "pool.h"
#include "tokens.h"

// Points are in path space. Curves are CONTROL CONTROL CURVE. CLOSE
// includes the initial point, including for a zero-length segment.
typedef enum { MOVE, LINE, CONTROL, CURVE, CLOSE } Verb;
typedef struct {
    Point p;
    Verb verb;
} Vertex;
typedef struct {
    const Vertex *v;
    int n;
} Path;
typedef struct {
    Vertex *v;
    int n, cap, first;
} Builder;
bool vertex(Builder *b, Verb verb, double x, double y);
bool line_on(Builder *b, double x, double y);  // leaves out a second line to the same place
bool cubic(Builder *b, Point a, Point c, Point end);
bool close_path(Builder *b);
bool rectangle(Builder *b, double x, double y, double w, double h);
// Leaves out points between lines that go on in the same direction, and makes a straight curve a line.
// If it is only filled, a single outline begins at a corner. It is meant for short outlines: in a long
// one the fill can use that the same points come back.
enum { SHORT_PATH = 64 };
void tidy_outline(Builder *b, bool filled);
bool freeze(Builder *b, Arena *a, Path *path);
Path path_once(Path path, Arena *a);  // without the parts that are equal to one before
void clear_path(Builder *b);
Path without_points(Path path);  // that lie behind it and have no area, also if they are closed
bool path_box(Path path, Box *box);  // exactly one closed or implicitly closed rectangle
Box outline_box(Path path, Matrix m);  // around all its points
bool surrounds(Path path, Matrix m, bool even, Box b);  // all of the box is surely inside
// The same with a budget of points to look at, beyond which the answer is no.
static inline bool surrounds_within(Path path, Matrix m, bool even, Box b, int *points)
{ return (*points -= path.n) >= 0 && surrounds(path, m, even, b); }
bool flatten(Builder *out, Path path, Matrix m, double tolerance);
// For a pen: turns of a curve much smaller than `leg` become corners, unless its
// joins are round. A vertex very close to an end of a curve gives the direction
// there. If it is dashed, points keep their distance from the beginning.
bool flatten_pen(Builder *out, Path path, Matrix m, double tolerance, double leg, bool round, bool dashed);

// Read on in the text of a path which has become this long. Stops before
// anything but plain path construction, always between two operations.
enum { LONG_PATH = 1 << 14 };
void path_ahead(Pool *pool, Lexer *s, Builder *b);
// The same alone, for paths of any length, until there are so many vertices.
void path_read(Lexer *s, Builder *b, int most);
static inline Path view_path(const Builder *b) { return (Path){b->v, b->n}; }
// The box around all points, also those that a curve only bends to.
static inline Box path_hull(Path path)
{
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < path.n; ++i) {
        Point p = path.v[i].p;
        if (p.x < b.x0) b.x0 = p.x;
        if (p.x > b.x1) b.x1 = p.x;
        if (p.y < b.y0) b.y0 = p.y;
        if (p.y > b.y1) b.y1 = p.y;
    }
    return b;
}
static inline bool same_path(Path a, Path b)
{
    if (a.n != b.n) return false;
    for (int i = 0; a.v != b.v && i < a.n; ++i)
        if (a.v[i].verb != b.v[i].verb || a.v[i].p.x != b.v[i].p.x || a.v[i].p.y != b.v[i].p.y) return false;
    return true;
}
static inline double path_extent(Path path)
{
    Box b = path_hull(path);
    return fmax(b.x1 - b.x0, b.y1 - b.y0);
}
// The box around lines and the length of all together, for a curve that of the lines between its points
typedef struct {
    Box box;
    double length;
} Linework;
#define NO_LINES (Linework){{INFINITY, INFINITY, -INFINITY, -INFINITY}, 0}
static inline void add_line(Linework *l, Point a, Point b)
{
    const bool right = a.x < b.x, up = a.y < b.y;
    const Box c = {right ? a.x : b.x, up ? a.y : b.y, right ? b.x : a.x, up ? b.y : a.y};
    if (c.x0 < l->box.x0) l->box.x0 = c.x0;
    if (c.y0 < l->box.y0) l->box.y0 = c.y0;
    if (c.x1 > l->box.x1) l->box.x1 = c.x1;
    if (c.y1 > l->box.y1) l->box.y1 = c.y1;
    l->length += sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y));
}
static inline Linework lines_of(Path path)
{
    Linework l = NO_LINES;
    for (int i = 1; i < path.n; ++i)
        if (path.v[i].verb != MOVE) add_line(&l, path.v[i - 1].p, path.v[i].p);
    return l;
}
static inline Linework joined(Linework a, Linework b) { return (Linework){hull(a.box, b.box), a.length + b.length}; }
Linework lines_ahead(Lexer s);  // of the path that begins there in a text
// Whether the lines are to be seen one by one: if there is a strip of APART for each in the box around
// them. This has a margin with which the outline of a single shape always is.
static inline bool lines_have_space(Linework l, double scale)
{
    const double w = (l.box.x1 - l.box.x0) * scale + 2 * APART, h = (l.box.y1 - l.box.y0) * scale + 2 * APART;
    return w * h >= APART * l.length * scale;
}
static inline bool fine_lines(Linework l, double width, double scale)
{ return too_fine(width, scale) && lines_have_space(l, scale); }
