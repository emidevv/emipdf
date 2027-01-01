// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "common.h"

typedef struct {
    double x, y;
} Point;
typedef struct {
    double x0, y0, x1, y1;
} Box;
typedef struct {
    double a, b, c, d, e, f;
} Matrix;

#define IDENTITY ((Matrix){1, 0, 0, 1, 0, 0})

static inline Point map(Matrix m, double x, double y)
{ return (Point){m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f}; }

// concat(outer, inner) maps a point through inner first.
static inline Matrix concat(Matrix o, Matrix i)
{
    return (Matrix){o.a * i.a + o.c * i.b, o.b * i.a + o.d * i.b,       o.a * i.c + o.c * i.d,
                    o.b * i.c + o.d * i.d, o.a * i.e + o.c * i.f + o.e, o.b * i.e + o.d * i.f + o.f};
}

static inline bool matrix_ok(Matrix m)
{
    return fabs(m.a) < 1e50 && fabs(m.b) < 1e50 && fabs(m.c) < 1e50 && fabs(m.d) < 1e50 && fabs(m.e) < 1e50 &&
           fabs(m.f) < 1e50;
}

static inline double determinant(Matrix m) { return m.a * m.d - m.b * m.c; }
// By how much a matrix makes a line longer at most.
static inline double longest(Matrix m) { return .5 * (hypot(m.a + m.d, m.b - m.c) + hypot(m.a - m.d, m.b + m.c)); }
// Lines are drawn at least this many pixels wide. In proportion to their width
// the finest lines of maps and technical drawings would leave no trace. Those
// that are finer yet are not made to be seen at this scale: thousands of them
// may lie in one pixel. Nor does a line get wider than it is long, which is
// given in pixels: dots and other specks that lie close together have to take
// the area that they have. So do lines that lie closer than APART on the average:
// nobody sees one of them, only how dark all of them are, and as wide as this they
// would take a third of the page and more. See fine_lines().
#define THINNEST .2
#define ROUND_TRACE .5
#define APART .65
#define UNSEEN .01
// A thin, solid round pen draws connected strands even at a change of
// direction. Give these marks a little more contrast at screen resolution.
// Dots, dashes, zero-width hairlines and crowded paths keep their coverage.
static inline double trace_limit(int cap, int join, bool dashed)
{ return cap == 1 && join == 1 && !dashed ? ROUND_TRACE : THINNEST; }
static inline bool finer_than(double width, double scale, double limit)
{ return width * scale < limit && width * scale >= UNSEEN; }
static inline bool too_fine(double width, double scale) { return finer_than(width, scale, THINNEST); }
static inline double trace_floor(double length, double limit)
{
    // Additional contrast grows gradually and stops at a quarter of the span.
    if (limit > THINNEST && length > 4 * THINNEST) return fmin(limit, length * .25);
    return length < THINNEST ? length : THINNEST;
}
static inline double trace_width(double width, double scale, double length, double limit)
{
    const double wide = width * scale, least = trace_floor(length, limit);
    return wide < least && wide >= UNSEEN ? least / scale : width;
}
static inline double visible_width(double width, double scale, double length)
{ return trace_width(width, scale, length, THINNEST); }

static inline bool invert(Matrix m, Matrix *result)
{
    double det = determinant(m);
    if (!matrix_ok(m) || fabs(det) < 1e-100) return false;
    *result = (Matrix){
        m.d / det, -m.b / det, -m.c / det, m.a / det, (m.c * m.f - m.d * m.e) / det, (m.b * m.e - m.a * m.f) / det};
    return matrix_ok(*result);
}

static inline Box intersect(Box a, Box b)
{ return (Box){fmax(a.x0, b.x0), fmax(a.y0, b.y0), fmin(a.x1, b.x1), fmin(a.y1, b.y1)}; }
// The box around both
static inline Box hull(Box a, Box b)
{ return (Box){fmin(a.x0, b.x0), fmin(a.y0, b.y0), fmax(a.x1, b.x1), fmax(a.y1, b.y1)}; }
static inline bool nonempty(Box b) { return b.x0 < b.x1 && b.y0 < b.y1; }
static inline bool contains(Box b, Box c) { return b.x0 <= c.x0 && c.x1 <= b.x1 && b.y0 <= c.y0 && c.y1 <= b.y1; }
static inline Box mapped_box(Matrix m, Box b)
{
    Point lo = map(m, b.x0, b.y0);
    double x = b.x1 - b.x0, y = b.y1 - b.y0;
    return (Box){lo.x + fmin(0, x * m.a) + fmin(0, y * m.c), lo.y + fmin(0, x * m.b) + fmin(0, y * m.d),
                 lo.x + fmax(0, x * m.a) + fmax(0, y * m.c), lo.y + fmax(0, x * m.b) + fmax(0, y * m.d)};
}
