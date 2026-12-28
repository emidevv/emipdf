// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "tint.h"
#include "func.h"

// The part of the page a paint may touch: a box, and any number of outlines
// that must all contain a point. Rows can be asked for in any order.
typedef struct {
    double x, y, slope, end;
    short id, sign;
    int at;
} Side;  // at: its place in the region
typedef struct {
    Box box;
    int x0, y0, x1, y1;  // the pixels of the box
    int outlines, n;
    bool even[128];
    Buffer sides, level;  // level ones go from x to `slope`
} Region;
typedef struct {
    Side *live, *row;  // sides that cross the current height, and by group
    double *delta;
    float *cover;  // one share for each pixel of the box
    int *link, *group;
    int n, next, level, y;  // y: the row that comes next
    int from, to;           // the pixels of the box that can have a share in this row
    double height;          // what the rows of a mere box have in it that `cover` holds for
} Sweep;
bool region_outline(Region *r, Path path, Matrix m, bool even);
bool region_close(Region *r, const Frame *im);
void region_drop(Region *r);
bool sweep_begin(const Region *r, Sweep *w, int y);
bool sweep_row(const Region *r, Sweep *w, int y);
void sweep_drop(Sweep *w);

// A shading of type 1, 2 or 3 placed on the page. A row of it is the mean
// colour of each pixel, premultiplied by the share that the shading paints.
typedef struct {
    int type;
    Matrix ctm, inverse;
    Matrix grid, local;  // type 1, pixel to user space and shading to user space
    int pixels;
    bool extend[2], closed;  // closed: the region has the ends already
    Curve curve;
    Point start, delta;
    double radius, dr;
    double domain[4];
    Tint tint;
    Function *fast;
    Registers **bank;
    int threads;
    struct Neighborhood *nearby;  // of a shading with /AntiAlias
    float (*ahead)[4];            // colours of the columns from `left` on, or along the axis
    int entries, left;
    double first, step;  // the parameter of the first one, and from one to the next
    bool alike;          // the former
} Field;
bool field_load(Field *f, Arena *arena, File *file, Obj shading, Matrix ctm);
// The same shading at another place, which shares all that was loaded for the first one. Not dropped.
bool field_again(Field *f, const Field *first, File *file, Matrix ctm);
void field_drop(Field *f);
bool field_ends(Field *f, Region *r);
bool field_row(const Field *f, int slot, int y, int x0, int x1, const float *cover, float (*rgba)[4]);
void field_ahead(Field *f, Arena *arena, Pool *pool, const Region *r);
