// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "blend.h"
#include "dash.h"
#include "func.h"
#include "image.h"
#include "mesh.h"
#include "mix.h"

// Marks and groups with their soft masks, in device coordinates and ready for threads that
// cannot read the file any more. transparency.c makes them out of the marks of a page.
typedef struct {
    int x, y, w, h;
} Window;
// How much there is to do for some marks: pixels, pixels at their edges, samples of pictures.
typedef struct {
    size_t visits, edges, samples;
    bool fixed_grid, image_edges, masked;
} Load;
typedef struct Node Node;
typedef struct Mask Mask;
typedef struct Transfer Transfer;
typedef struct {
    Node *first, *last;
    int n;
    Box bounds;
    bool dependent;     // on what lies below
    const Node **list;  // those that touch each strip, one strip after the other, if there are many
    int *begin;
} Sequence;
struct Mask {
    Mask *next;
    const Program *group;
    Obj options;
    Matrix ctm;
    Box within, seen;  // it is only known there, and only asked for here
    Sequence marks;
    Window active;  // where there is something in it
    BlendPixel background;
    float outside;  // what it lets through elsewhere
    int users;
    bool alpha, gray, isolated, ready, zoomed;
    Transfer *transfer;
    Function *calculator;
    int bank;
};
struct Node {
    Node *next, *drop_next;
    const Draw *draw;
    const Placed *tile;
    Matrix *pattern;
    Matrix ctm;
    Ink ink;
    Box bounds;
    Window win;
    const Clip *clips;  // absolute transforms, only non-axial or non-rectangular
    int zoom;           // samples of each pixel, in a row and in a column
    bool rectangle, image_alpha, stencil, plane_opaque, group_rgb;
    int outline;  // its number, from 1 on, or that of the first one of its clips
    // Of a line within clips, laid out once for all strips, if it has dashes or is long
    const Dashes *dashes;
    Path border;
    Sequence children;  // which can have more samples
    Load load;          // that of all of them
    Mask *mask;
    const ImagePlane *plane;
    ShadeStrip *shade;
    BlendPixel *whole;  // painted before, if no strip can paint its part
    // For the sweep over a few polygons
    Point *vertices;
    int count;
    float opacity;
};
// The clips of a mark, those around its program, and both with absolute transforms, without the boxes
typedef struct {
    const Clip *of, *around, *clips;
    Matrix base;
    Box box;
} InForce;
typedef struct {
    File *file;
    Box page;
    Arena arena;
    Mask *masks;
    int calls, transfers, calculators, outlines, finest;  // finest: the most samples of a pixel in a row
    size_t vertices, borders, whole, entries, cost;
    Load load;
    bool knockout;
    PlaneCache *images, *others;  // those that strips read stay where they are
    Node *drops;
    const ShadeStrip *shades[LAST_SHADES];
    InForce last;
} Plan;

static inline size_t area(Window w) { return (size_t)w.w * (size_t)w.h; }
static inline Box frame_box(Window w) { return (Box){w.x, w.y, w.x + w.w, w.y + w.h}; }
static inline Window finer(Window w, int zoom) { return (Window){w.x * zoom, w.y * zoom, w.w * zoom, w.h * zoom}; }
static inline Window window(Box b)
{
    const int x = (int)floor(b.x0), y = (int)floor(b.y0);
    return (Window){x, y, (int)ceil(b.x1) - x, (int)ceil(b.y1) - y};
}
static inline Window common(Window a, Window b)
{
    const int x0 = a.x > b.x ? a.x : b.x, y0 = a.y > b.y ? a.y : b.y,
              x1 = a.x + a.w < b.x + b.w ? a.x + a.w : b.x + b.w, y1 = a.y + a.h < b.y + b.h ? a.y + a.h : b.y + b.h;
    return x1 <= x0 || y1 <= y0 ? (Window){0, 0, 0, 0} : (Window){x0, y0, x1 - x0, y1 - y0};
}
static inline Matrix local(Matrix m, Window w)
{
    m.e -= w.x;
    m.f -= w.y;
    return m;
}
static inline float luminance(BlendPixel p) { return .3f * p.r + .59f * p.g + .11f * p.b; }

double transfer_value(const Transfer *t, double x);  // but not of a calculator
Obj transfer_calculator(const Transfer *t);          // or no object

// Compose the marks in all pixels of a window: on the picture that is there, or on nothing, and then white paper
// lies under it. Beyond the marks a page is white, too. With zoom each pixel of the picture has so many
// of the marks' in a row and in a column. A second picture is the same on black paper.
// If it fails the picture is as it was, but for a page.
bool strips_compose(Plan *plan, Frame *im, Frame *black, Sequence *seq, Window marks, Window out, int zoom, bool page);
void strips_drop(Plan *plan);
