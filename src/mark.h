// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "draw.h"
#include "func.h"

// Shared between vector groups and single blended marks. The control
// polygon contains the curve. Allow the transformed pen radius times
// the larger of the miter limit and a square cap, also for hairlines.
// The caller applies any additional clip before allocating a surface.
static inline bool mark_bounds(Placed op, Box *result)
{
    const Draw *d = op.draw;
    if (!matrix_ok(op.ctm) || (d->kind != FILL && d->kind != STROKE)) return false;
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < d->path.n; ++i) {
        Point q = d->path.v[i].p, p = map(op.ctm, q.x, q.y);
        if (!isfinite(p.x) || !isfinite(p.y)) return false;
        b.x0 = fmin(b.x0, p.x);
        b.x1 = fmax(b.x1, p.x);
        b.y0 = fmin(b.y0, p.y);
        b.y1 = fmax(b.y1, p.y);
    }
    if (d->kind == STROKE) {
        double r = fmax(2, d->pen.miter) * .5;
        double dx = r * fmax(1, d->pen.width * hypot(op.ctm.a, op.ctm.c));
        double dy = r * fmax(1, d->pen.width * hypot(op.ctm.b, op.ctm.d));
        b.x0 -= dx;
        b.x1 += dx;
        b.y0 -= dy;
        b.y1 += dy;
    }
    *result = intersect(op.bounds, b);
    return true;
}

// One word per pixel. The caller zeroes the words before scan conversion.
// Intersect the actual footprints of nonrectangular clips before filtering.
bool mark_coverage(uint64_t *bits, int w, int h, Path p, Matrix m, bool even);

// Tint transforms and soft masks share the same PDF function formats.
// The decoded table is immutable and lives as long as its arena.
double *mark_samples(File *file, Obj fn, Arena *arena, size_t count, int channels, const double *range);
Function *mark_calculator(File *file, Obj stream, int inputs);

// Keep glyph outlines shared when their brush can be evaluated directly
// in device coordinates. The renderer can retry the original joined paths
// if a later resource, clip or occurrence rules out this representation.
static inline bool mark_pattern_glyph(const Scene *s, const Program *target, Ink ink)
{
    const Program *p = ink.pattern;
    if (!p || ink.mode != NORMAL || ink.mask || s->plain_paths || target != &s->page || !p->complete) return false;
    const Draw *last = target->last;
    if (last && last->pattern_glyph && last->ink.pattern == p) return true;
    if (p->shading.kind) {
        double type = get(s->file, p->shading, "ShadingType").num;
        return type == 2 || type == 3;
    }
    return !p->rich && axial(concat(target->matrix, p->matrix));
}

// The image-run painter composites one filtered source per destination
// pixel. Keep these sources, never the result over a particular backdrop.
// A single entry belongs to the run and costs at most 128 KiB.
typedef struct {
    float r, g, b, a;
} MarkSample;
typedef struct {
    Bytes source;
    Matrix m;
    int x, y, w, h;
    size_t work;
    MarkSample *samples;
    bool filling;
} MarkStamp;

static inline bool mark_stamp(MarkStamp *s, Arena *arena, Bytes source, Matrix m, int w, int h, bool more,
                              size_t *budget)
{
    s->filling = false;
    Box b = mapped_box(m, (Box){0, 0, 1, 1});
    if (!(b.x0 >= 0 && b.y0 >= 0 && b.x1 <= w && b.y1 <= h && nonempty(b))) return false;
    int x = (int)b.x0, y = (int)b.y0;
    int dx = (int)ceil(b.x1) - x, dy = (int)ceil(b.y1) - y;
    m.e -= x;
    m.f -= y;
    if (s->samples) {
        if (s->source.data != source.data || s->source.len != source.len || s->w != dx || s->h != dy || m.a != s->m.a ||
            m.b != s->m.b || m.c != s->m.c || m.d != s->m.d || m.e != s->m.e || m.f != s->m.f || *budget < s->work)
            return false;
        s->x = x;
        s->y = y;
        *budget -= s->work;
        return true;
    }
    size_t count = (size_t)dx * dy;
    if (more && count && count <= 8192) {
        MarkSample *samples = take(arena, count, sizeof *samples);
        if (samples) {
            for (size_t i = 0; i < count; ++i) samples[i] = (MarkSample){0};
            *s = (MarkStamp){source, m, x, y, dx, dy, 0, samples, true};
        }
    }
    return false;
}

static inline void mark_record(MarkStamp *s, int x, int y, double a, Color color)
{
    if (!s->filling) return;
    x -= s->x;
    y -= s->y;
    if ((unsigned)x < (unsigned)s->w && (unsigned)y < (unsigned)s->h)
        s->samples[y * s->w + x] = (MarkSample){color.r, color.g, color.b, a};
}
