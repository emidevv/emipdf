// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "draw.h"
#include "blend.h"

// Directed polygon segment in cell or device coordinates.
typedef struct {
    Point a, b;
} CellEdge;

// A clip contour (used both inside a pattern cell and for outer non-rectangular clips).
typedef struct {
    bool even;
    const CellEdge *edges;
    int count;
} CellClip;

// Paint layer in cell coordinates. Optional clips are referenced via clip_ids
// [clip_start .. clip_start + clip_count). Alpha and blend mode apply in order.
typedef struct {
    Color color;
    double alpha;
    Blend mode;
    bool even;
    const CellEdge *edges;
    int count;
    int clip_start;
    int clip_count;
    bool knocks_out_fill;  // stroke replaces the immediately preceding fill
} CellPaint;

typedef struct PeriodicCell PeriodicCell;
typedef struct {
    PeriodicCell *cell;
    size_t bytes;
    int work;
} StoredCell;

// An optional device-space mask returns 0 outside, the number of
// covering paths inside (1 for a single mark), or -1
// for a boundary crossing. At a terminal leaf test the center only.
// The directed device contour and optional outer clips let the flat-cell
// integrator clip boundary pixels analytically.
typedef struct {
    int (*test)(const void *context, Box area, bool leaf);
    const void *context;
    int depth;
    double outline;
    const CellEdge *edges;
    int count;
    bool even;
    const CellClip *clips;
    int nclips;
    const CellPaint *paths;  // optional union of independently clipped paths
    int uses;
    const int *clip_ids;
    BlendPixel *layer;  // optional transparent output instead of the RGB frame
    const PeriodicCell *ready;
    const Color *tint;
    const void *phases;
    void (*span)(const void *phases, int y, int x, int end);
    StoredCell *save;  // packed copy for the caller, who frees it with mem_free
} CellMask;

// Pre-partitioned flat periodic cell for exact Green's-theorem integration
// over arbitrary affine parallelograms (reused inside nested pattern trees).
typedef struct PeriodicTable PeriodicTable;

// Visible winding intervals of a complex device-space mask. Query one
// pixel or a subrectangle of it, or a point represented by a zero box.
typedef struct CellStencil CellStencil;
CellStencil *periodic_stencil(Arena *arena, Box clip, const CellEdge *edges, int count, bool even);
int periodic_coverage(const CellStencil *s, Box box);

// Visible portions of paints in a unit repeat. The label is either the
// winning paint or a bit set of covering layers, including zero for gaps.
typedef struct {
    double lo, hi, l0, l1, r0, r1;
    int paint;
} CellPiece;

bool periodic_layout(Arena *arena, Box cell, double dx, double dy, CellPaint *layers, int count, const CellClip *clips,
                     int nclips, const int *clip_ids, CellPiece **pieces, int *length, int limit, bool stacks);

// Area of each child paint in the indicated visible aperture of a parent.
// The matrix maps unit parent coordinates to unit child coordinates.
bool periodic_weights(const CellPiece *parent, int np, int id, Matrix m, const CellPiece *child, int nc,
                      double *weights);

PeriodicCell *periodic_build(Arena *arena, Box cell, double dx, double dy, const CellPaint *layers, int count,
                             const CellClip *clips, int nclips, const int *clip_ids, bool swap, int space);

void periodic_mean(const PeriodicCell *pc, double *r, double *g, double *b, double *a);

// Integrate a pre-partitioned cell over an affine parallelogram in cell space:
// center (u, v), half-edges (ba, bb) and (bc, bd). Writes area-normalized
// premultiplied RGBA in [0, 1]. Returns false if the footprint spans too many
// non-analytic periods or is degenerate.
bool periodic_sample(const PeriodicCell *pc, double u, double v, double ba, double bb, double bc, double bd, double *r,
                     double *g, double *b, double *a);

// Exact point lookup in a pre-partitioned cell (~15 ns via binary search).
void periodic_point(const PeriodicCell *pc, double u, double v, double *r, double *g, double *b, double *a);

// Pre-convolve a PeriodicCell with a fixed affine parallelogram footprint on
// a periodic NxN grid when the footprint is wide enough for smooth bilinear lookup.
PeriodicTable *periodic_table_build(Pool *pool, Arena *arena, const PeriodicCell *pc, double ba, double bb, double bc,
                                    double bd);

void periodic_table_sample(const PeriodicTable *pt, double u, double v, double *r, double *g, double *b, double *a);

// Smallest integer pixel step returning to the same phase, or the extent.
int periodic_cycle(Matrix m, double u, double v, int extent);

// Integrate the periodic cell over a masked device rectangle with outer opacity.
// The transform maps device to cell. Zero means unsupported without touching the
// output. Negative means the page must be discarded. Positive is done.
int periodic_fill(Pool *pool, Frame *im, Box clip, Matrix local, Box cell, double dx, double dy,
                  const CellPaint *layers, int count, const CellClip *clips, int nclips, const int *clip_ids,
                  double outer_alpha, CellMask mask);
