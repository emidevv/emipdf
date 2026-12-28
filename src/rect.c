// SPDX-License-Identifier: AGPL-3.0-or-later
#include "rect.h"
#include <string.h>

typedef RectSample Sample;
typedef struct {
    double lo, hi, left, right;
    Color ink;
} Strip;
typedef struct {
    Frame *im;
    const Byte *initial;
    const Sample *line;
    double left, right;
    bool horizontal, clear;
} Stack;

static bool rectangle_at(const Placed *op, bool horizontal, Strip *r)
{
    const Draw *d = op->draw;
    Box box;
    if (d->kind != FILL || d->clip || !plain(d->ink) || d->ink.mask_options || !axial(op->ctm) ||
        !path_box(d->path, &box))
        return false;
    box = intersect(mapped_box(op->ctm, box), op->bounds);
    if (!nonempty(box)) return false;
    *r = horizontal ? (Strip){box.y0, box.y1, box.x0, box.x1, d->ink.color}
                    : (Strip){box.x0, box.x1, box.y0, box.y1, d->ink.color};
    return true;
}

static void accumulate(Sample *line, Strip r, Color origin)
{
    if (r.hi <= r.lo) return;
    for (int i = (int)r.lo; i < r.hi; ++i) {
        double w = fmin(r.hi, i + 1) - fmax(r.lo, i);
        line[i].coverage += w;
        line[i].r += (r.ink.r - origin.r) * w;
        line[i].g += (r.ink.g - origin.g) * w;
        line[i].b += (r.ink.b - origin.b) * w;
    }
}

#ifdef EMIPDF_NO_RECT_STACK
static int compare_coordinate(const void *pa, const void *pb)
{
    double a = *(const double *)pa, b = *(const double *)pb;
    return (a > b) - (a < b);
}

// Independent check of the one-pass visibility algorithm. Divide at
// every endpoint and find the last owner of each resulting open slab.
static bool partition(Sample *line, const Placed *ops, int n, bool horizontal, int direction, Color origin)
{
    Strip *strips = mem_new((size_t)n, sizeof *strips);
    double *cut = mem_new((size_t)n * 2, sizeof *cut);
    if (!strips || !cut) {
        mem_free(strips);
        mem_free(cut);
        return false;
    }
    for (int i = 0; i < n; ++i) {
        rectangle_at(ops + i, horizontal, strips + i);
        cut[2 * i] = strips[i].lo;
        cut[2 * i + 1] = strips[i].hi;
    }
    qsort(cut, (size_t)n * 2, sizeof *cut, compare_coordinate);
    for (int i = 1; i < 2 * n; ++i) {
        double a = cut[i - 1], b = cut[i];
        if (b == a) continue;
        int lo = 0, hi = n;
        while (lo < hi) {
            int j = (lo + hi) / 2;
            if (direction < 0 ? strips[j].hi >= b : strips[j].lo <= a) lo = j + 1;
            else hi = j;
        }
        if (lo && strips[lo - 1].lo <= a && b <= strips[lo - 1].hi) {
            Strip part = strips[lo - 1];
            part.lo = a;
            part.hi = b;
            accumulate(line, part, origin);
        }
    }
    mem_free(cut);
    mem_free(strips);
    return true;
}
#endif

static bool rows(void *arg, int y, int slot)
{
    (void)slot;
    const Stack *s = arg;
    Frame *im = s->im;
    size_t off = (size_t)y * im->w * 3;
    Byte *d = im->data + off;
    if (s->initial) memcpy(d, s->initial + off, (size_t)im->w * 3);
    else if (s->clear) memset(d, 255, (size_t)im->w * 3);
    for (int x = 0; x < im->w; ++x, d += 3) {
        int i = s->horizontal ? x : y;
        const Sample *c = s->line + (s->horizontal ? y : x);
        if (!c->coverage || i + 1 <= s->left || i >= s->right) continue;
        double w = fmin(s->right, i + 1) - fmax(s->left, i);
        double bg = (1 - w * c->coverage) / 255;
        d[0] = channel(c->r * w + bg * d[0]);
        d[1] = channel(c->g * w + bg * d[1]);
        d[2] = channel(c->b * w + bg * d[2]);
    }
    return true;
}

static bool broken(double x) { return x != floor(x); }

static bool integrate(Pool *pool, Stack s, const Placed *ops, int count, Sample *line)
{
    int length = s.horizontal ? s.im->h : s.im->w;
    Strip previous;
    if (!rectangle_at(ops, s.horizontal, &previous) || previous.lo < 0 || previous.hi > length) return false;
    // Integrate differences from a common color. Constant channels
    // then stay exact even at a rounding boundary such as 0.3 * 255.
    Color origin = previous.ink;
    s.left = previous.left;
    s.right = previous.right;
    s.line = line;
    memset(line, 0, (size_t)length * sizeof *line);
    int direction = 0;
    for (int i = 1; i < count; ++i) {
        Strip next;
        if (!rectangle_at(ops + i, s.horizontal, &next) || next.left != s.left || next.right != s.right ||
            next.lo < 0 || next.hi > length)
            return false;
        // Both interval ends must move in the same direction. If the
        // next strip covers part of this one, no later strip can hide
        // any more of it. Equal intervals replace the old ink, unless
        // pixels that they cover in part get darker with each.
        if (next.lo > previous.lo || next.hi > previous.hi) {
            if (direction < 0 || next.lo < previous.lo || next.hi < previous.hi) return false;
            direction = 1;
            previous.hi = fmin(previous.hi, next.lo);
#ifndef EMIPDF_NO_RECT_STACK
            accumulate(line, previous, origin);
#endif
        } else if (next.lo < previous.lo || next.hi < previous.hi) {
            if (direction > 0) return false;
            direction = -1;
            previous.lo = fmax(previous.lo, next.hi);
#ifndef EMIPDF_NO_RECT_STACK
            accumulate(line, previous, origin);
#endif
        } else if (!memcmp(&next.ink, &previous.ink, sizeof next.ink) &&
                   (broken(next.lo) || broken(next.hi) || broken(s.left) || broken(s.right)))
            return false;
        previous = next;
    }
#ifdef EMIPDF_NO_RECT_STACK
    if (!partition(line, ops, count, s.horizontal, direction, origin)) return false;
#else
    accumulate(line, previous, origin);
#endif
    for (int i = 0; i < length; ++i) {
        double w = line[i].coverage;
        line[i].r += origin.r * w;
        line[i].g += origin.g * w;
        line[i].b += origin.b * w;
    }
    return parallel(pool, s.im->h, rows, &s);
}

bool rect_stack(Pool *pool, Frame *im, const Placed *ops, int count, bool clear, const Byte *initial)
{
    if (count < 2) return false;
    Sample *line = mem_new(im->w > im->h ? im->w : im->h, sizeof *line);
    if (!line) return false;
    Stack s = {im, initial, line, 0, 0, true, clear};
    bool ok = integrate(pool, s, ops, count, line);
    if (!ok) {
        s.horizontal = false;
        ok = integrate(pool, s, ops, count, line);
    }
    mem_free(line);
    return ok;
}

typedef struct {
    double pos;
    int id;
    bool enter;
} Event;

static int compare_event(const void *p, const void *q)
{
    double a = ((const Event *)p)->pos, b = ((const Event *)q)->pos;
    return (a > b) - (a < b);
}

// The root of the tree is the source-over composition at the current
// position. Toggling a range costs log(count), independently of overlap.
// Integrate the resulting constant colour up to the next endpoint.
bool rect_profile(Sample *line, int offset, int end, const RectRange *ranges, int count)
{
    if (count < 1 || count > 32768 || offset < 0 || end <= offset) return false;
    int base = 1;
    while (base < count) base *= 2;
    Event *events = mem_new(count * 2, sizeof *events);
    Sample *tree = mem_zero(base * 2, sizeof *tree);
    if (!tree || !events) {
        mem_free(tree);
        mem_free(events);
        return false;
    }
    for (int i = 0; i < count; ++i) {
        events[2 * i] = (Event){ranges[i].lo, i, true};
        events[2 * i + 1] = (Event){ranges[i].hi, i, false};
    }
    qsort(events, count * 2, sizeof *events, compare_event);
    memset(line, 0, (size_t)(end - offset) * sizeof *line);
    double a = offset;
    for (int i = 0; i < count * 2; ++i) {
        Event e = events[i];
        double b = fmax(offset, fmin(e.pos, end));
        Sample s = tree[1];
        if (s.coverage && b > a)
            for (int j = (int)a; j < b; ++j) {
                double w = fmin(b, j + 1) - fmax(a, j);
                Sample *t = line + (j - offset);
                t->r += w * s.r;
                t->g += w * s.g;
                t->b += w * s.b;
                t->coverage += w * s.coverage;
            }
        a = b;
        const Ink *ink = ranges[e.id].ink;
        double alpha = e.enter ? ink->alpha : 0;
        int k = base + e.id;
        tree[k] = (Sample){ink->color.r * alpha, ink->color.g * alpha, ink->color.b * alpha, alpha};
        while ((k /= 2) != 0) {
            Sample bottom = tree[2 * k], top = tree[2 * k + 1];
            double t = 1 - top.coverage;
            tree[k] = (Sample){top.r + t * bottom.r, top.g + t * bottom.g, top.b + t * bottom.b,
                               top.coverage + t * bottom.coverage};
        }
    }
    mem_free(events);
    mem_free(tree);
    return true;
}

static bool same_range(const RectRange *a, const RectRange *b)
{
    return same_place(a->lo, b->lo) && same_place(a->hi, b->hi) &&
           !memcmp(&a->ink->color, &b->ink->color, sizeof(Color));
}

int rect_passes(const RectRange *r, int count, bool whole, int *ends)
{
    int size = 4, passes = 0, start = 0;
    while (size < 2 * count) size *= 2;
    int *last = mem_new(size, sizeof *last);
    if (!last) return 0;
    memset(last, 0xff, size * sizeof *last);
    for (int i = 0; i < count; ++i) {
        if (whole && !broken(r[i].lo) && !broken(r[i].hi)) continue;
        // Places are rounded, so that a small error does not tell them apart.
        const double key[5] = {floor(r[i].lo * 4096 + .5), floor(r[i].hi * 4096 + .5), r[i].ink->color.r,
                               r[i].ink->color.g, r[i].ink->color.b};
        uint64_t h = 0;
        for (int k = 0; k < 5; ++k) {
            uint64_t bits;
            memcpy(&bits, key + k, sizeof bits);
            h = (h ^ bits) * UINT64_C(0x9e3779b97f4a7c15);
            h ^= h >> 32;
        }
        int at = (int)(h & (size - 1));
        for (; last[at] >= 0; at = (at + 1) & (size - 1)) {
            const RectRange *q = r + last[at];
            if (same_range(q, r + i)) break;
        }
        if (last[at] >= start) {
            ends[passes++] = i;
            start = i;
        }
        last[at] = i;
    }
    mem_free(last);
    ends[passes++] = count;
    return passes;
}

// How many passes from this one on paint the same.
static int equal_passes(const RectRange *r, const int *ends, int pass, int passes)
{
    const int start = pass ? ends[pass - 1] : 0, n = ends[pass] - start;
    int times = 1;
    for (; pass + times < passes && ends[pass + times] - ends[pass + times - 1] == n; ++times)
        for (int i = 0; i < n; ++i)
            if (!same_range(r + start + i, r + ends[pass + times - 1] + i)) return times;
    return times;
}

bool rect_overlay(Sample *lines, int offset, int end, const RectRange *ranges, const int *ends, int passes,
                  const RectSide side[2], double lo, double hi)
{
    const size_t size = (size_t)(end - offset);
    Sample *pass = mem_new(size, sizeof *pass);
    if (!pass) return false;
    memset(lines, 0, 3 * size * sizeof *lines);
    bool ok = true;
    for (int k = 0, times; ok && k < passes; k += times) {
        const int start = k ? ends[k - 1] : 0;
        double a = end, b = offset;
        for (int i = start; i < ends[k]; ++i) {
            a = fmin(a, ranges[i].lo);
            b = fmax(b, ranges[i].hi);
        }
        times = equal_passes(ranges, ends, k, passes);
        const int from = (int)fmax(floor(a), offset), to = (int)fmin(ceil(b), end);
        if (from >= to) continue;
        ok = rect_profile(pass, from, to, ranges + start, ends[k] - start);
        for (int x = from; ok && x < to; ++x) {
            const Sample p = pass[x - from];
            if (!p.coverage) continue;
            const double open = fmin(x + 1, hi) - fmax(x, lo);
            for (int part = 0; part < 3; ++part) {
                const RectSide s = part ? side[part - 1] : (RectSide){1, 1};
                Sample *q = lines + part * size + (x - offset);
                const double share = fmin(1, s.covered * p.coverage / (open * s.open)), rest = pow(1 - share, times);
                if (!share) continue;
                const double w = s.covered * (1 - rest) / share;
                *q = (Sample){w * p.r + rest * q->r, w * p.g + rest * q->g, w * p.b + rest * q->b,
                              w * p.coverage + rest * q->coverage};
            }
        }
    }
    mem_free(pass);
    return ok;
}

// A nonlinear blend applied to a partially painted pixel doesn't in
// general give the average of the blended colours. For short rectangle
// programs on an opaque background, resolve the stack on its true cells
// first. Then adjacent pixels between integer cuts are all identical
// and can be represented as disjoint opaque rectangles.
enum { STACK_LIMIT = 128, CUT_LIMIT = STACK_LIMIT * 6, REGION_LIMIT = 16384 };
typedef struct {
    int lo, hi;
    Box box;
} CellBox;
typedef struct {
    int x0, y0, x1, y1;
    Byte rgb[3];
} Region;
typedef struct {
    Draw draw;
    Vertex v[4];
} RegionPath;

static double blend_component(double a, double b, Blend mode)
{
    switch (mode) {
    case MULTIPLY: return a * b;
    case SCREEN: return a + b - a * b;
    case DIFFERENCE: return fabs(a - b);
    case DARKEN: return fmin(a, b);
    case LIGHTEN: return fmax(a, b);
    case EXCLUSION: return a + b - 2 * a * b;
    default: return b;
    }
}

static void add_cuts(double *cuts, double x)
{
    cuts[0] = floor(x);
    cuts[1] = x;
    cuts[2] = ceil(x);
}

static int cmp_cut(const void *p, const void *q)
{
    double x = *(const double *)p, y = *(const double *)q;
    return (x > y) - (x < y);
}

static int unique_cuts(double *cuts, int count)
{
    qsort(cuts, count, sizeof *cuts, cmp_cut);
    int n = 0;
    for (int i = 0; i < count; ++i)
        if (!n || cuts[i] != cuts[n - 1]) cuts[n++] = cuts[i];
    return n;
}

static int resolve_regions(const List *l, CellBox *box, double *xs, double *ys, Region *r)
{
    int nx = unique_cuts(xs, 6 * l->n), ny = unique_cuts(ys, 6 * l->n);
    if ((int64_t)nx * ny * l->n > (1 << 24)) return 0;
    for (int i = 0; i < l->n; ++i) {
        box[i].lo = box[i].hi = 0;
        while (xs[box[i].lo] < box[i].box.x0) ++box[i].lo;
        while (xs[box[i].hi] < box[i].box.x1) ++box[i].hi;
    }
    Color sum[CUT_LIMIT] = {{0}}, line[CUT_LIMIT];
    Color paper = l->v[0].draw->ink.color;
    int n = 0, top = (int)ys[0];
    for (int j = 1; j < ny; ++j) {
        double dy = fmin(1, ys[j] - ys[j - 1]);
        for (int x = 0; x < nx - 1; ++x) line[x] = paper;
        for (int i = 1; i < l->n; ++i) {
            if (box[i].box.y0 >= ys[j] || box[i].box.y1 <= ys[j - 1]) continue;
            const Ink *ink = &l->v[i].draw->ink;
            Color b = ink->color;
            for (int x = box[i].lo; x < box[i].hi; ++x) {
                Color *a = line + x;
                a->r += ink->alpha * (blend_component(a->r, b.r, ink->mode) - a->r);
                a->g += ink->alpha * (blend_component(a->g, b.g, ink->mode) - a->g);
                a->b += ink->alpha * (blend_component(a->b, b.b, ink->mode) - a->b);
            }
        }
        int left = 0;
        for (int x = 0; x < nx - 1; ++x) {
            double k = dy * fmin(1, xs[x + 1] - xs[x]);
            sum[left].r += k * line[x].r;
            sum[left].g += k * line[x].g;
            sum[left].b += k * line[x].b;
            if (floor(xs[x + 1]) != xs[x + 1]) continue;
            if (floor(ys[j]) == ys[j]) {
                Color c = sum[left];
                Byte rgb[3] = {channel(c.r), channel(c.g), channel(c.b)};
                if (n && r[n - 1].y0 == top && !memcmp(r[n - 1].rgb, rgb, 3)) r[n - 1].x1 = (int)xs[x + 1];
                else {
                    if (n == REGION_LIMIT) return 0;
                    r[n++] = (Region){(int)xs[left], top, (int)xs[x + 1], (int)ys[j], {rgb[0], rgb[1], rgb[2]}};
                }
                sum[left] = (Color){0};
            }
            left = x + 1;
        }
        if (floor(ys[j]) == ys[j]) top = (int)ys[j];
    }
    return n;
}

void rect_resolve(List *l, Box viewport)
{
    if (l->prefix || l->n < 2 || l->n > STACK_LIMIT || !plain(l->v[0].draw->ink) || !nonempty(viewport) ||
        viewport.x0 < 0 || viewport.y0 < 0 || viewport.x1 > 16384 || viewport.y1 > 16384 ||
        floor(viewport.x0) != viewport.x0 || floor(viewport.y0) != viewport.y0 || ceil(viewport.x1) != viewport.x1 ||
        ceil(viewport.y1) != viewport.y1)
        return;
    CellBox boxes[STACK_LIMIT];
    double xs[CUT_LIMIT], ys[CUT_LIMIT];
    bool blends = false;
    for (int i = 0; i < l->n; ++i) {
        const Placed *op = l->v + i;
        const Draw *d = op->draw;
        Box b, clip;
        if (d->kind != FILL || d->ink.mask || d->ink.pattern || !axial(op->ctm) || !path_box(d->path, &b) ||
            !rectangular_clip(op, &clip))
            return;
        Blend mode = d->ink.mode;
        if (mode != NORMAL && mode != DIFFERENCE && mode != MULTIPLY && mode != SCREEN && mode != DARKEN &&
            mode != LIGHTEN && mode != EXCLUSION)
            return;
        blends |= mode != NORMAL;
        b = intersect(intersect(mapped_box(op->ctm, b), clip), viewport);
        if (!nonempty(b) || (!i && !contains(b, viewport))) return;
        boxes[i].box = b;
        add_cuts(xs + 6 * i, b.x0);
        add_cuts(xs + 6 * i + 3, b.x1);
        add_cuts(ys + 6 * i, b.y0);
        add_cuts(ys + 6 * i + 3, b.y1);
    }
    if (!blends) return;
    Region *r = mem_new(REGION_LIMIT, sizeof *r);
    if (!r) return;
    int n = resolve_regions(l, boxes, xs, ys, r);
    // Keep ownership with the placement list, which is freed in one call.
    _Static_assert(_Alignof(Placed) >= _Alignof(RegionPath), "path alignment");
    Placed *v = n ? mem_new(n, sizeof *v + sizeof(RegionPath)) : NULL;
    if (v) {
        RegionPath *shapes = (RegionPath *)(v + n);
        for (int i = 0; i < n; ++i) {
            const Region *b = r + i;
            RegionPath *s = shapes + i;
            Color color = {b->rgb[0] / 255., b->rgb[1] / 255., b->rgb[2] / 255.};
            s->v[0] = (Vertex){{b->x0, b->y0}, MOVE};
            s->v[1] = (Vertex){{b->x1, b->y0}, LINE};
            s->v[2] = (Vertex){{b->x1, b->y1}, LINE};
            s->v[3] = (Vertex){{b->x0, b->y1}, LINE};
            s->draw = (Draw){.kind = FILL, .ctm = IDENTITY, .ink = {.alpha = 1, .color = color}, .path = {s->v, 4}};
            v[i] = (Placed){&s->draw, IDENTITY, IDENTITY, viewport};
        }
        mem_free(l->v);
        *l = (List){v, n, n, 0};
    }
    mem_free(r);
}

// ---- Counting on scan lines ----
void comb_empty(Comb *c)
{
    typedef int16_t Half __attribute__((vector_size(TEETH)));
    for (int x = c->low; c->wide && x <= c->high; ++x) {
        Half v[2];
        memcpy(v, c->cells + x, sizeof v);
        c->cells[x] = (Lines){0};
        for (int k = 0; k < 2; ++k) c->wide[x][k] += __builtin_convertvector(v[k], Broad);
    }
}

void comb_refill(Comb *c)
{
    typedef uint16_t Half __attribute__((vector_size(TEETH)));
    comb_empty(c);
    Broad winding[2] = {{0}, {0}};
    Lines before = {0}, now;
    for (int x = c->low; c->wide && x <= c->high; ++x, before = now) {
        Half v[2];
        for (int k = 0; k < 2; ++k) {
            Broad w = winding[k] += c->wide[x][k], high = (w > CELL_MAX) | (w < -CELL_MAX);
            v[k] = __builtin_convertvector((w & ~high) | ((2 + (w & 1)) & high), Half);
            c->wide[x][k] = (Broad){0};
        }
        memcpy(&now, v, sizeof now);
        c->cells[x] = now - before;
    }
}
