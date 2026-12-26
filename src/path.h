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
bool freeze(Builder *b, Arena *a, Path *path);
void clear_path(Builder *b);
bool path_box(Path path, Box *box);  // exactly one closed or implicitly closed rectangle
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
