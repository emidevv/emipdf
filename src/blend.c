// SPDX-License-Identifier: AGPL-3.0-or-later
#include "blend.h"
#include "clip.h"
#include "mark.h"
#include "rect.h"
#include "shade.h"
#include "gradient.h"
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#include <arm_neon.h>
#elif defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#include <immintrin.h>
#endif
#include <limits.h>
#include <string.h>

// The temporary buffer stores premultiplied components in the group's blend
// space. Applying constant alpha or a soft mask scales all four channels.
typedef BlendPixel Pixel;

static inline Pixel times(Pixel p, float k) { return (Pixel){p.r * k, p.g * k, p.b * k, p.a * k}; }

static inline Pixel add(Pixel p, Pixel q) { return (Pixel){p.r + q.r, p.g + q.g, p.b + q.b, p.a + q.a}; }

static inline float luminance(Pixel p) { return .3f * p.r + .59f * p.g + .11f * p.b; }

static inline float lesser(float a, float b) { return a < b ? a : b; }
static inline float greater(float a, float b) { return a > b ? a : b; }

static Pixel set_lum(Pixel p, float l)
{
    float delta = l - luminance(p);
    p.r += delta;
    p.g += delta;
    p.b += delta;
    float low = lesser(p.r, lesser(p.g, p.b)), high = greater(p.r, greater(p.g, p.b));
    float k = 1;
    if (low < 0 && l > low) k *= l / (l - low);
    if (high > 1 && high > l) k *= (1 - l) / (high - l);
    return (Pixel){l + (p.r - l) * k, l + (p.g - l) * k, l + (p.b - l) * k, 1};
}

static inline float soft_light(float b, float s)
{
    if (s <= .5f) return b - (1 - 2 * s) * b * (1 - b);
    float curve = b <= .25f ? ((16 * b - 12) * b + 4) * b : sqrtf(b);
    return b + (2 * s - 1) * (curve - b);
}

static inline Pixel straight(Pixel p)
{
    if (p.a == 1) return p;
    return (Pixel){p.r / p.a, p.g / p.a, p.b / p.a, 1};
}

static inline float sat(Pixel p) { return greater(p.r, greater(p.g, p.b)) - lesser(p.r, lesser(p.g, p.b)); }

static Pixel set_sat(Pixel p, float target)
{
    float span = sat(p), lo = lesser(p.r, lesser(p.g, p.b));
    float k = span > 0 ? target / span : 0;
    return (Pixel){(p.r - lo) * k, (p.g - lo) * k, (p.b - lo) * k, 1};
}

static inline Pixel over(Pixel d, Pixel s, Blend mode)
{
    if (s.a <= 0) return d;
    if (d.a <= 0) return s;
    if (mode == NORMAL) return add(s, times(d, 1 - s.a));
    if (mode == SCREEN)
        return (Pixel){s.r + d.r - s.r * d.r, s.g + d.g - s.g * d.g, s.b + d.b - s.b * d.b, s.a + d.a - d.a * s.a};
    if (mode == EXCLUSION)
        return (Pixel){s.r + d.r - 2 * s.r * d.r, s.g + d.g - 2 * s.g * d.g, s.b + d.b - 2 * s.b * d.b,
                       s.a + d.a - d.a * s.a};
    float a = d.a * s.a;
    Pixel p = add(times(s, 1 - d.a), times(d, 1 - s.a));
    Pixel m;
    if (mode == MULTIPLY) m = (Pixel){s.r * d.r, s.g * d.g, s.b * d.b, a};
    else if (mode == DIFFERENCE)
        m = (Pixel){fabsf(s.r * d.a - d.r * s.a), fabsf(s.g * d.a - d.g * s.a), fabsf(s.b * d.a - d.b * s.a), a};
    else if (mode == DARKEN)
        m = (Pixel){lesser(s.r * d.a, d.r * s.a), lesser(s.g * d.a, d.g * s.a), lesser(s.b * d.a, d.b * s.a), a};
    else if (mode == LIGHTEN)
        m = (Pixel){greater(s.r * d.a, d.r * s.a), greater(s.g * d.a, d.g * s.a), greater(s.b * d.a, d.b * s.a), a};
    else if (mode == OVERLAY || mode == HARD_LIGHT) {
        Pixel test = mode == OVERLAY ? d : s;
        m.r = 2 * test.r <= test.a ? 2 * s.r * d.r : a - 2 * (s.a - s.r) * (d.a - d.r);
        m.g = 2 * test.g <= test.a ? 2 * s.g * d.g : a - 2 * (s.a - s.g) * (d.a - d.g);
        m.b = 2 * test.b <= test.a ? 2 * s.b * d.b : a - 2 * (s.a - s.b) * (d.a - d.b);
        m.a = a;
    } else if (mode == DODGE || mode == BURN) {
        // Test the endpoints before dividing premultiplied components. As in
        // most viewers a white source makes white of black, and a black one
        // black of white.
        float r, g, b;
        if (mode == DODGE) {
            r = s.r >= s.a ? a : lesser(a, d.r * s.a * s.a / (s.a - s.r));
            g = s.g >= s.a ? a : lesser(a, d.g * s.a * s.a / (s.a - s.g));
            b = s.b >= s.a ? a : lesser(a, d.b * s.a * s.a / (s.a - s.b));
        } else {
            r = s.r <= 0 ? 0 : greater(0, a - (d.a - d.r) * s.a * s.a / s.r);
            g = s.g <= 0 ? 0 : greater(0, a - (d.a - d.g) * s.a * s.a / s.g);
            b = s.b <= 0 ? 0 : greater(0, a - (d.a - d.b) * s.a * s.a / s.b);
        }
        m = (Pixel){r, g, b, a};
    } else {
        Pixel cb = straight(d), cs = straight(s);
        if (mode == LUMINOSITY) m = times(set_lum(cb, luminance(cs)), a);
        else if (mode == HUE) m = times(set_lum(set_sat(cs, sat(cb)), luminance(cb)), a);
        else if (mode == SATURATION) m = times(set_lum(set_sat(cb, sat(cs)), luminance(cb)), a);
        else if (mode == COLOR) m = times(set_lum(cs, luminance(cb)), a);
        else m = (Pixel){soft_light(cb.r, cs.r) * a, soft_light(cb.g, cs.g) * a, soft_light(cb.b, cs.b) * a, a};
    }
    return add(p, m);
}

typedef struct {
    Matrix inverse, space;
    Box box, rect;
    Gradient gradient;
    Ramp transfer;
    double background, opacity, value;
    double bias, gain;
    unsigned half_power;
    bool enabled, alpha, solid, mapped;
} Soft;

// Concentric, fully extended ramps starting at a point have no root
// ambiguity. For an unclipped unit ramp, luminosity and opacity commute
// with interpolation. Fold both into the endpoints and evaluate just
// one scalar per lookup. Keep the two coordinate systems distinct:
// the mask's box need not be centred on the gradient.
static void radial_mask(Soft *s)
{
    const Gradient *g = &s->gradient;
    const Ramp *r = &g->ramp;
    if (!g->radial || g->delta.x || g->delta.y || g->radius || !g->extend[0] || !g->extend[1] || g->pieces ||
        s->mapped || s->alpha || g->domain[0] || g->domain[1] != 1 || r->input[0] > 0 || r->input[1] < 1 ||
        r->power * 2 != trunc(r->power * 2))
        return;
    for (int i = 0; i < 3; ++i) {
        double lo = fmax(0, r->range[2 * i]), hi = fmin(1, r->range[2 * i + 1]);
        if (r->from[i] < lo || r->from[i] > hi || r->to[i] < lo || r->to[i] > hi) return;
    }
    double from = .3 * r->from[0] + .59 * r->from[1] + .11 * r->from[2];
    double to = .3 * r->to[0] + .59 * r->to[1] + .11 * r->to[2];
    s->bias = s->background + s->opacity * (from - s->background);
    s->gain = s->opacity * (to - from);
    s->half_power = (unsigned)(2 * r->power);
}

static inline float radial_value(const Soft *s, Point p)
{
    const Gradient *g = &s->gradient;
    double x = p.x - g->start.x, y = p.y - g->start.y;
    double u = sqrt(x * x + y * y) / g->dr;
    if (u >= 1) return (float)(s->bias + s->gain);
    if (s->half_power == 3) return (float)(s->bias + s->gain * (sqrt(u) * u));
    double f = s->half_power & 1 ? sqrt(u) : 1;
    for (unsigned n = s->half_power >> 1; n; n >>= 1) {
        if (n & 1) f *= u;
        u *= u;
    }
    return (float)(s->bias + s->gain * f);
}

bool mask_paper(File *file, Ink ink, double paper[3])
{
    Obj cs = get(file, get(file, ink.mask->object, "Group"), "CS"), type = cs, beneath = {0};
    if (cs.kind == ARRAY) type = resolve(file, item(cs, 0));
    int n = !type.kind || name(type, "DeviceGray") || name(type, "CalGray") ? 1 : name(type, "DeviceCMYK") ? 4 : 3;
    if (name(type, "ICCBased")) n = (int)get(file, resolve(file, item(cs, 1)), "N").num;
    double v[4] = {0};
    if (ink.mask_options) beneath = get(file, *ink.mask_options, "BC");
    for (int j = 0; j < 4 && j < n; ++j) v[j] = fmin(1, fmax(0, resolve(file, item(beneath, j)).num));
    if (n == 4 && !beneath.kind) v[3] = 1;
    for (int j = 0; j < 3; ++j) paper[j] = n == 1 ? v[0] : n == 4 ? (1 - v[j]) * (1 - v[3]) : v[j];
    return n == 1;
}

static bool soft_load(Soft *s, File *file, Ink ink, Matrix base)
{
    *s = (Soft){0};
    const Program *p = ink.mask;
    if (!p) return true;
    if (ink.mask_options) {
        Obj opt = *ink.mask_options;
        s->alpha = name(get(file, opt, "S"), "Alpha");
        Obj tr = get(file, opt, "TR");
        double v[3];
        mask_paper(file, ink, v);
        if (!s->alpha) s->background = .3 * v[0] + .59 * v[1] + .11 * v[2];
        s->mapped = tr.kind && !name(tr, "Identity");
        if (s->mapped && !ramp_load(&s->transfer, file, tr, 1)) return false;
    }
    const Draw *d = p->first;
    if (!p->group || !d || d->next || d->clip || d->ink.pattern || d->ink.mask ||
        (!s->alpha && !p->isolated && d->ink.mode != NORMAL))
        return false;
    Matrix m = concat(base, concat(ink.mask_ctm, p->matrix));
    if (!invert(m, &s->space) || !invert(concat(m, d->ctm), &s->inverse)) return false;
    s->box = p->box;
    s->opacity = d->ink.alpha;
    if (d->kind == FILL) {
        Color c = d->ink.color;
        s->value = .3 * c.r + .59 * c.g + .11 * c.b;
        s->enabled = s->solid = path_box(d->path, &s->rect);
    } else if (d->kind == SHADING) {
        s->enabled = gradient_load(&s->gradient, file, d->resource);
        if (s->enabled) radial_mask(s);
    }
    return s->enabled;
}

#if defined(__aarch64__) && defined(__clang__)
// Keep the disabled and radial mask cases in the sampling loops.
__attribute__((always_inline))
#endif
static inline float opacity(const Soft *s, double x, double y)
{
    if (!s->enabled) return 1;
    Point p = map(s->space, x, y);
    double v = s->background;
    if (p.x >= s->box.x0 && p.y >= s->box.y0 && p.x < s->box.x1 && p.y < s->box.y1) {
        Point q = map(s->inverse, x, y);
        if (s->half_power) return radial_value(s, q);
        Color c;
        if (s->solid) {
            if (q.x >= s->rect.x0 && q.y >= s->rect.y0 && q.x < s->rect.x1 && q.y < s->rect.y1)
                v += s->opacity * ((s->alpha ? 1 : s->value) - v);
        } else if (gradient_sample(&s->gradient, q, &c)) {
            v += s->opacity * ((s->alpha ? 1 : .3 * c.r + .59 * c.g + .11 * c.b) - v);
        }
    }
    return (float)(s->mapped ? ramp_sample(&s->transfer, v).r : v);
}

// A constant-opacity source covering the entire caller can be folded
// into the invocation even if the transfer is not linear. In an Alpha
// mask the color of a fully extended axial shading never matters.
static bool covers(Box box, Matrix m, Box bounds)
{
    double x = 1e-12 * (box.x1 - box.x0), y = 1e-12 * (box.y1 - box.y0);
    Box padded = {box.x0 - x, box.y0 - y, box.x1 + x, box.y1 + y};
    return matrix_ok(m) && contains(padded, mapped_box(m, bounds));
}

static bool constant_mask(const Soft *s, Matrix base, Box bounds, float *k)
{
    if (!covers(s->box, concat(s->space, base), bounds)) return false;
    const Gradient *g = &s->gradient;
    bool extended = s->alpha && !g->radial && g->extend[0] && g->extend[1];
    if (s->solid) {
        if (!covers(s->rect, concat(s->inverse, base), bounds)) return false;
    } else if (!extended) return false;
    double v = s->background + s->opacity * ((s->alpha ? 1 : s->value) - s->background);
    *k = (float)(s->mapped ? ramp_sample(&s->transfer, v).r : v);
    return true;
}

// A coverage word records which samples of an 8 by 8 grid are painted.
// This lets us evaluate clipped functions only at points that survive.
static void span(uint64_t *bits, int row, int start, int end)
{
    if (start >= end) return;
    // Only the two endpoints can have partially covered bytes.
    // Keep the interior a contiguous run of identical ORs.
    int lo = start >> 3, hi = (end - 1) >> 3, shift = 8 * row;
    uint64_t first = (255u << (start & 7)) & 255u;
    uint64_t last = 255u >> (7 - ((end - 1) & 7));
    if (lo == hi) bits[lo] |= (first & last) << shift;
    else {
        bits[lo] |= first << shift;
        uint64_t full = UINT64_C(255) << shift;
        for (int i = lo + 1; i < hi; ++i) bits[i] |= full;
        bits[hi] |= last << shift;
    }
}

// The eight lines of a row of pixels, with one span in each. What lies within all of them is filled at once.
static void spans(uint64_t *bits, const int from[8], const int to[8])
{
    int a = 0, b = INT_MAX;
    for (int k = 0; k < 8; ++k) {
        if (a < (from[k] + 7) >> 3) a = (from[k] + 7) >> 3;
        if (b > to[k] >> 3) b = to[k] >> 3;
    }
    for (int i = a; i < b; ++i) bits[i] = ~UINT64_C(0);
    for (int k = 0; k < 8; ++k) {
        span(bits, k, from[k], a < b ? 8 * a : to[k]);
        if (a < b) span(bits, k, 8 * b, to[k]);
    }
}

typedef struct {
    double x, y, slope;
    int sign, end, next;
} MaskEdge;

// Bucket edges by the first mask row they touch. Charge only actual
// intersections, including for heavily subdivided curved outlines.
static bool window_coverage(uint64_t *mask, int x0, int y0, int w, int h, Path p, Matrix m, bool even)
{
    Builder b = {0};
    if (!matrix_ok(m) || !flatten_seen(&b, p, m, .001, (Box){x0, y0, x0 + (double)w, y0 + (double)h})) {
        clear_path(&b);
        return false;
    }
    if (!b.n) {
        clear_path(&b);
        return true;
    }
    // Only the first sample to the right of a crossing matters.
    // Accumulate winding changes at these integer positions. A bitmap
    // enumerates the occupied positions in order, even when many edges
    // meet in a single cell. One scanline of scratch suffices.
    if (w <= 0 || h <= 0 || w > INT_MAX / 8 || h > INT_MAX / 8) {
        clear_path(&b);
        return false;
    }
    int limit = w * 8;
    int *delta = mem_zero((size_t)limit + 1, sizeof *delta);
    uint64_t *busy = mem_zero((size_t)(limit >> 6) + 1, sizeof *busy);
    MaskEdge *edges = mem_new((size_t)b.n, sizeof *edges);
    int *starts = mem_new((size_t)h * 8, sizeof *starts);
    bool ok = delta && busy && edges && starts;
    int active = -1, left[8], right[8];
    int64_t budget = 1 << 27;
    if (ok)
        for (int i = 0; i < h * 8; ++i) starts[i] = -1;
    for (int i = 0, first = 0; ok && i < b.n; ++i) {
        if (b.v[i].verb == MOVE) first = i;
        Point a = b.v[i].p, c = b.v[(i + 1 == b.n || b.v[i + 1].verb == MOVE) ? first : i + 1].p;
        if (a.y == c.y) continue;
        int from = (int)fmax(0, fmin(h * 8, ceil(fmin(a.y, c.y) * 8 - .5) - 8 * y0));
        int to = (int)fmax(0, fmin(h * 8, ceil(fmax(a.y, c.y) * 8 - .5) - 8 * y0));
        if (from >= to) continue;
        if ((budget -= to - from) < 0) {
            ok = false;
            break;
        }
        double slope = (c.x - a.x) / (c.y - a.y);
        if (!isfinite(slope)) {
            ok = false;
            break;
        }
        edges[i] = (MaskEdge){a.x, a.y, slope, a.y < c.y ? 1 : -1, to, starts[from]};
        starts[from] = i;
    }
    for (int y = 0; ok && y < h * 8; ++y) {
        int n = 0, lo = limit, hi = 0;
        for (int i = starts[y]; i >= 0;) {
            int next = edges[i].next;
            edges[i].next = active;
            active = i;
            i = next;
        }
        double scan = y0 + (y + .5) * .125;
        for (int *j = &active; *j >= 0;) {
            MaskEdge *e = edges + *j;
            double v = (e->x + (scan - e->y) * e->slope) * 8 - .5 - 8 * x0;
            int x = v <= 0 ? 0 : v < limit ? (int)ceil(v) : limit;
            if (x < lo) lo = x;
            if (x > hi) hi = x;
            delta[x] += e->sign;
            busy[x >> 6] |= UINT64_C(1) << (x & 63);
            ++n;
            if (e->end == y + 1) *j = e->next;
            else j = &e->next;
        }
        uint64_t *out = mask + (size_t)(y >> 3) * w;
        left[y & 7] = right[y & 7] = 0;
        if (n == 2) {
            left[y & 7] = lo;
            right[y & 7] = hi;
            delta[lo] = 0;
            delta[hi] = 0;
            busy[lo >> 6] = 0;
            busy[hi >> 6] = 0;
        }
        for (int i = lo >> 6, start = 0, sum = 0; n != 2 && i <= hi >> 6; ++i) {
            uint64_t bits = busy[i];
            busy[i] = 0;
            for (; bits; bits &= bits - 1) {
                int x = i * 64 + __builtin_ctzll(bits);
                if (even ? sum & 1 : sum != 0) span(out, y & 7, start, x);
                start = x;
                sum += delta[x];
                delta[x] = 0;
            }
        }
        if ((y & 7) == 7) spans(out, left, right);
    }
    mem_free(starts);
    mem_free(edges);
    mem_free(busy);
    mem_free(delta);
    clear_path(&b);
    return ok;
}

bool mark_coverage(uint64_t *mask, int w, int h, Path p, Matrix m, bool even)
{ return window_coverage(mask, 0, 0, w, h, p, m, even); }

typedef struct {
    Pixel *out;
    int w, h, x0, y0, stride;
    const uint64_t *bits;
    Matrix inverse;
    Shader shader;
    Gradient gradient;
    Matrix local;
    Box interior;
    bool one_input, smooth;
    Registers **banks;
} Stencil;

// Bound pure x and y derivatives of a smooth calculator shading in
// device pixels. d[k] bounds |f^(k)| / k! in either direction. Products
// use convolution. For sin and cos, differentiate once, then use the
// same bound for the other trigonometric function. This analysis only
// chooses a quadrature rule. The shader still computes every colour.
typedef struct {
    double lo, hi, d[7];
    bool literal;
} Variation;

static bool program_variation(Bytes code, int n, int outputs, Variation v[32])
{
    Lexer l = lexer(code);
    if (token(&l).kind != PROC) return false;
    for (;;) {
        Obj op = token(&l);
        if (op.kind == RPROC) break;
        if (op.kind == NUMBER) {
            if (n == 32 || !(fabs(op.num) <= 1e8)) return false;
            v[n++] = (Variation){op.num, op.num, {fabs(op.num)}, true};
            continue;
        }
        if (!n || op.kind != KEYWORD) return false;
        Variation b = v[--n], r = {0};
        if (word(op, "dup")) {
            if (n >= 31) return false;
            v[n++] = b;
            v[n++] = b;
            continue;
        }
        if (word(op, "exch")) {
            if (!n) return false;
            v[n] = v[n - 1];
            v[n - 1] = b;
            ++n;
            continue;
        }
        if (word(op, "pop")) continue;
        if (word(op, "index")) {
            if (!b.literal || b.lo < 0 || b.lo >= n || b.lo != trunc(b.lo)) return false;
            v[n] = v[n - 1 - (int)b.lo];
            ++n;
            continue;
        }
        if (word(op, "copy")) {
            if (!b.literal || b.lo < 0 || b.lo > n || b.lo != trunc(b.lo) || b.lo > 32 - n) return false;
            int k = (int)b.lo;
            memcpy(v + n, v + n - k, (size_t)k * sizeof *v);
            n += k;
            continue;
        }
        if (word(op, "roll")) {
            if (!n || !b.literal || b.lo != trunc(b.lo)) return false;
            Variation a = v[--n];
            if (!a.literal || a.lo < 1 || a.lo > n || a.lo != trunc(a.lo)) return false;
            int k = (int)a.lo, step = ((int)b.lo % k + k) % k;
            Variation tmp[32];
            memcpy(tmp, v + n - k, (size_t)k * sizeof *v);
            for (int i = 0; i < k; ++i) v[n - k + (i + step) % k] = tmp[i];
            continue;
        }
        if (word(op, "sin") || word(op, "cos")) {
            r.lo = -1;
            r.hi = r.d[0] = 1;
            for (int k = 1; k <= 6; ++k)
                for (int j = 1; j <= k; ++j) r.d[k] += (.017454 * j / k) * b.d[j] * r.d[k - j];
        } else if (word(op, "neg")) {
            r = b;
            r.lo = -b.hi;
            r.hi = -b.lo;
        } else {
            if (!n) return false;
            Variation a = v[--n];
            if (word(op, "sub") || word(op, "add")) {
                bool plus = word(op, "add");
                r.lo = a.lo + (plus ? b.lo : -b.hi);
                r.hi = a.hi + (plus ? b.hi : -b.lo);
                for (int k = 1; k <= 6; ++k) r.d[k] = a.d[k] + b.d[k];
            } else if (word(op, "mul") || word(op, "div")) {
                if (word(op, "div")) {
                    if (!b.literal || fabs(b.lo) < 1e-8) return false;
                    b.lo = b.hi = 1 / b.lo;
                    b.d[0] = fabs(b.lo);
                }
                r.lo = fmin(fmin(a.lo * b.lo, a.lo * b.hi), fmin(a.hi * b.lo, a.hi * b.hi));
                r.hi = fmax(fmax(a.lo * b.lo, a.lo * b.hi), fmax(a.hi * b.lo, a.hi * b.hi));
                for (int k = 1; k <= 6; ++k)
                    for (int j = 0; j <= k; ++j) r.d[k] += a.d[j] * b.d[k - j];
            } else return false;
            r.d[0] = fmax(fabs(r.lo), fabs(r.hi));
        }
        r.literal = false;
        for (int k = 0; k <= 6; ++k)
            if (!(r.d[k] <= 1e8)) return false;
        v[n++] = r;
    }
    return n == outputs && token(&l).kind == END;
}

static bool in_ranges(File *file, Obj ranges, int n, const Variation *v)
{
    double r[6];
    if (number_list(file, ranges, r, 2 * n) != 2 * n) return false;
    for (int i = 0; i < n; ++i)
        if (v[i].lo < r[2 * i] || v[i].hi > r[2 * i + 1]) return false;
    return true;
}

// From up to three inputs to as many outputs, none of which is cut to a range. There can be a function for each.
static bool function_variation(File *file, Obj fn, int inputs, int outputs, Variation v[32])
{
    Variation in[3], out[3];
    if (fn.kind == ARRAY && outputs > 1) {
        memcpy(in, v, sizeof in);
        for (int i = 0; i < outputs; ++i) {
            Obj part = resolve(file, item(fn, i));
            memcpy(v, in, sizeof in);
            if (!function_variation(file, part, inputs, 1, v)) return false;
            out[i] = v[0];
        }
        memcpy(v, out, sizeof out);
        return !item(fn, outputs).kind;
    }
    Buffer code = {0};
    bool ok = get(file, fn, "FunctionType").num == 4 && in_ranges(file, get(file, fn, "Domain"), inputs, v) &&
              decode_stream(file, fn, &code, 4096) && program_variation(bytes(&code), inputs, outputs, v) &&
              in_ranges(file, get(file, fn, "Range"), outputs, v);
    discard(&code);
    return ok;
}

// How the colours of a shading vary in a direction in which its inputs change by du and dv.
static bool color_variation(File *file, Obj shading, const double *domain, double du, double dv, double *slope)
{
    Variation v[32] = {
        {.lo = domain[0], .hi = domain[1], .d = {fmax(fabs(domain[0]), fabs(domain[1])), fabs(du)}},
        {.lo = domain[2], .hi = domain[3], .d = {fmax(fabs(domain[2]), fabs(domain[3])), fabs(dv)}},
    };
    const Obj space = get(file, shading, "ColorSpace");
    if (!function_variation(file, get(file, shading, "Function"), 2, 3, v)) return false;
    // Three inks go through a function of their own.
    if (space.kind == ARRAY ? !name(resolve(file, item(space, 0)), "DeviceN") ||
                                  !name(resolve(file, item(space, 2)), "DeviceRGB") ||
                                  !function_variation(file, resolve(file, item(space, 3)), 3, 3, v)
                            : !name(space, "DeviceRGB"))
        return false;
    *slope = fmax(v[0].d[1], fmax(v[1].d[1], v[2].d[1]));
    // The three-point Gauss remainder on a unit interval is bounded
    // by max |f^(6)| / 2016000. Positive weights add the two axis
    // errors. A bound of 1/16 here costs < 0.012 of an 8-bit step.
    return fmax(v[0].d[6], fmax(v[1].d[6], v[2].d[6])) <= 1. / 16;
}

static bool smooth_shader(File *file, Obj resource, Stencil *s, double *slope)
{
    const double *d = s->shader.domain;
    if (s->shader.boxed) return false;
    for (int i = 0; i < 4; ++i)
        if (!(fabs(d[i]) <= 1e8)) return false;
    Matrix m = concat(s->shader.inverse, s->inverse);
    if (!matrix_ok(m)) return false;
    double u = .5 * (fabs(m.a) + fabs(m.c)), v = .5 * (fabs(m.b) + fabs(m.d));
    s->interior = (Box){d[0] + u, d[2] + v, d[1] - u, d[3] - v};
    s->local = m;
    // Bound the two pure partial derivatives independently. Combining
    // both coordinate changes in every product would also include
    // mixed derivatives, which the tensor-product rule does not need.
    double x = 0, y = 0;
    bool ok = nonempty(s->interior) && color_variation(file, resource, d, m.a, m.b, &x) &&
              color_variation(file, resource, d, m.c, m.d, &y);
    if (ok && slope) *slope = fmax(x, y);
    return ok;
}

static bool shade_bits(void *arg, int y, int slot)
{
    Stencil *s = arg;
    Point points[FUNC_LANES];
    double color[FUNC_LANES][3];
    int index[FUNC_LANES], n = 0;
    float weight[FUNC_LANES];
    bool inside[FUNC_LANES];
    Pixel *dst = s->out + (size_t)y * s->w;
    for (int x = 0; x < s->w; ++x) {
        uint64_t word = s->bits ? s->bits[(size_t)y * s->stride + x] : UINT64_MAX;
        int px = s->x0 + x, py = s->y0 + y;
        bool gauss = false;
        if (s->smooth && word == UINT64_MAX) {
            Point p = map(s->local, px + .5, py + .5);
            gauss = contains(s->interior, (Box){p.x, p.y, p.x, p.y});
            if (gauss) word = (1u << 9) - 1;
        }
        do {
            if (word) {
                int bit = __builtin_ctzll(word);
                word &= word - 1;
                if (gauss) {
                    static const double shift[] = {.112701665379258, .5, .887298334620742};
                    int i = bit % 3, j = bit / 3;
                    points[n] = map(s->inverse, px + shift[i], py + shift[j]);
                    weight[n] = ((i == 1 ? 8 : 5) * (j == 1 ? 8 : 5)) / 324.f;
                } else {
                    points[n] = map(s->inverse, px + ((bit & 7) + .5) / 8, py + ((bit >> 3) + .5) / 8);
                    weight[n] = 1.f / 64;
                }
                index[n++] = x;
            }
            if (n && (n == FUNC_LANES || (x + 1 == s->w && !word))) {
                if (s->one_input) {
                    for (int j = 0; j < n; ++j) {
                        Color c;
                        inside[j] = gradient_sample(&s->gradient, points[j], &c);
                        if (inside[j]) {
                            color[j][0] = c.r;
                            color[j][1] = c.g;
                            color[j][2] = c.b;
                        }
                    }
                } else if (!shader_sample(&s->shader, s->banks[slot], points, n, color, inside)) return false;
                for (int j = 0; j < n; ++j)
                    if (inside[j]) {
                        Pixel src = {color[j][0], color[j][1], color[j][2], 1};
                        dst[index[j]] = add(dst[index[j]], times(src, weight[j]));
                    }
                n = 0;
            }
        } while (word);
    }
    return true;
}

// For strokes substantially narrower than a pixel, integrate width times
// arc length inside each pixel. Subdivide only at pixel boundaries.
static bool clip_axis(double a, double c, double min, double max, double *lo, double *hi)
{
    if (a >= min && a <= max && c >= min && c <= max) return true;
    if (a == c) return false;
    double t0 = (min - a) / (c - a), t1 = (max - a) / (c - a);
    *lo = fmax(*lo, fmin(t0, t1));
    *hi = fmin(*hi, fmax(t0, t1));
    return *lo < *hi;
}

static bool thin_stroke(Pixel *dst, int x0, int y0, int w, int h, Path path, Matrix m, double width, Pixel color,
                        Matrix local, Box box)
{
    Builder b = {0};
    // We integrate length along the traced path.
    // In the normal-error test both controls project inside the chord,
    // so the cubic's projection is monotone. Even the reversed extreme
    // pair (1,0) has derivative 3*(1-2t)^2.
    bool ok = flatten_fill(&b, path, m, .0008);
    int budget = 10000000;
    for (int i = 1; ok && i < b.n; ++i) {
        if (b.v[i].verb == MOVE) continue;
        Point a = b.v[i - 1].p, c = b.v[i].p;
        Point u = map(local, a.x, a.y), v = map(local, c.x, c.y);
        double lo = 0, hi = 1;
        if (!clip_axis(u.x, v.x, box.x0, box.x1, &lo, &hi) || !clip_axis(u.y, v.y, box.y0, box.y1, &lo, &hi)) continue;
        double dx = c.x - a.x, dy = c.y - a.y;
        a.x += lo * dx;
        a.y += lo * dy;
        dx *= hi - lo;
        dy *= hi - lo;
        if (fabs(dx) + fabs(dy) > budget || fabs(a.x) > 1e8 || fabs(a.y) > 1e8) {
            ok = false;
            break;
        }
        double length = width * sqrt(dx * dx + dy * dy);
        int x = dx >= 0 ? (int)floor(a.x) : (int)ceil(a.x) - 1;
        int y = dy >= 0 ? (int)floor(a.y) : (int)ceil(a.y) - 1;
        double t = 0;
        while (t < 1) {
            if (--budget < 0) {
                ok = false;
                break;
            }
            double tx = dx ? (x + (dx > 0) - a.x) / dx : 2;
            double ty = dy ? (y + (dy > 0) - a.y) / dy : 2;
            double end = fmin(1, fmin(tx, ty));
            if ((unsigned)(x - x0) < (unsigned)w && (unsigned)(y - y0) < (unsigned)h && end > t) {
                Pixel *q = dst + (size_t)(y - y0) * w + (x - x0);
                *q = times(color, fmin(1, q->a + length * (end - t)));
            }
            if (tx <= ty) x += dx >= 0 ? 1 : -1;
            if (ty <= tx) y += dy >= 0 ? 1 : -1;
            t = end;
        }
    }
    clear_path(&b);
    return ok;
}

// One scratch raster per invocation of a form. All paths, including the
// clip, use the same subpixel grid even when the storage origin changes.
typedef struct {
    int x, y, w, h, stride;
    Pixel color, *pixels;
    uint64_t *bits, *clip;
    const uint64_t *cut;
    const Clip *key;
    Box cached;
} Raster;

static void raster_drop(Raster *r)
{
    mem_free(r->bits);
    mem_free(r->pixels);
    mem_free(r->clip);
}

static bool footprint(const Draw *d, Matrix base, Box bounds, Box *b)
{
    if (d->kind == SHADING) {
        *b = bounds;
        return true;
    }
    return mark_bounds((Placed){d, concat(base, d->ctm), base, bounds}, b);
}

// Where a line folds back or crosses itself, length times width counts
// the overlap twice. Integrate the union of the strips, joins and caps
// (ISO 32000-1, 8.5.3.2) with the ordinary vector rasterizer.
static bool stroke_area(Raster *r, const Draw *d, Matrix m, Matrix base, const Box *cut)
{
    size_t count = (size_t)r->w * r->h;
    if (count > (1u << 20) || d->path.n >= LONG_PATH) return false;
    Frame mask = {.w = r->w, .h = r->h, .data = mem_zero(count, 3)};
    if (!mask.data) return false;
    m.e -= r->x;
    m.f -= r->y;
    Draw line = {.kind = STROKE, .path = d->path, .pen = d->pen, .ink = {.color = {1, 1, 1}, .alpha = 1}};
    Placed white = {&line, m, IDENTITY, {0, 0, r->w, r->h}};
    bool ok;
    if (cut) {
        // A turned form can cut the stroke even when its centreline
        // lies inside. Intersect the outline with the box in one sweep.
        Builder path = {0};
        base.e -= r->x;
        base.f -= r->y;
        ok = rectangle(&path, cut->x0, cut->y0, cut->x1 - cut->x0, cut->y1 - cut->y0);
        if (ok) {
            Clip clip = clip_within(NULL, view_path(&path), base, false);
            line.clip = &clip;
            int64_t spare = SOME_WORK;
            ok = clip_sequence(NULL, &mask, &white, 1, &spare, SOME_WORK) == 1;
        }
        clear_path(&path);
    } else ok = paint(NULL, &mask, &white, 1, false);
    if (ok)
        for (size_t i = 0; i < count; ++i) r->pixels[i] = times(r->color, mask.data[3 * i] / 255.f);
    mem_free(mask.data);
    return ok;
}

// Combine the form box and the explicit clip chain once for nearby marks
// sharing the clip. Bound lookahead and avoid allocating the empty space
// between distant marks.
static bool raster_clip(Raster *r, const Draw *d, Matrix base, Box box, Box bounds)
{
    Box b = {r->x, r->y, r->x + r->w, r->y + r->h};
    Matrix local;
    if (!d->clip && invert(base, &local) && contains(box, mapped_box(local, b))) return true;
    if (!r->clip || r->key != d->clip || !contains(r->cached, b)) {
        double area = (double)r->w * r->h;
        int left = 32;
        for (const Draw *q = d->next; q && q->clip == d->clip && left--; q = q->next) {
            Box a;
            if (!footprint(q, base, bounds, &a)) break;
            if (!nonempty(a)) continue;
            Box u = {fmin(b.x0, floor(a.x0)), fmin(b.y0, floor(a.y0)), fmax(b.x1, ceil(a.x1)), fmax(b.y1, ceil(a.y1))};
            area += (ceil(a.x1) - floor(a.x0)) * (ceil(a.y1) - floor(a.y0));
            if ((u.x1 - u.x0) * (u.y1 - u.y0) > 2 * area) break;
            b = u;
        }
        int x = (int)b.x0, y = (int)b.y0;
        int w = (int)b.x1 - x, h = (int)b.y1 - y;
        size_t count = (size_t)w * h;
        r->key = d->clip;
        r->cached = b;
        r->stride = w;
        mem_free(r->clip);
        r->clip = mem_zero(count, sizeof *r->clip);
        if (!r->clip) return false;
        bool full = invert(base, &local) && contains(box, mapped_box(local, b));
        if (!full) {
            Builder path = {0};
            bool ok = rectangle(&path, box.x0, box.y0, box.x1 - box.x0, box.y1 - box.y0) &&
                      window_coverage(r->clip, x, y, w, h, view_path(&path), base, false);
            clear_path(&path);
            if (!ok) return false;
        }
        for (const Clip *c = d->clip; c; c = c->parent) {
            Matrix m = concat(base, c->ctm);
            Box rect;
            if (axial(m) && path_box(c->path, &rect) && contains(mapped_box(m, rect), b)) continue;
            uint64_t *v = full ? r->clip : mem_zero(count, sizeof *v);
            bool ok = v && window_coverage(v, x, y, w, h, c->path, m, c->even);
            if (!full) {
                if (ok)
                    for (size_t j = 0; j < count; ++j) r->clip[j] &= v[j];
                mem_free(v);
            }
            if (!ok) return false;
            full = false;
        }
        if (full) memset(r->clip, 255, count * sizeof *r->clip);
    }
    r->cut = r->clip + (size_t)(r->y - (int)r->cached.y0) * r->stride + (r->x - (int)r->cached.x0);
    return true;
}

static bool component(File *file, const Draw *d, Raster *r, int columns, int rows, Matrix base, Box box,
                      int64_t *budget)
{
    Matrix ctm = concat(base, d->ctm);
    if (!matrix_ok(ctm)) return false;
    double scale = sqrt(fabs(determinant(ctm)));
    double width = d->pen.width * scale;
    bool thin = d->kind == STROKE && width > 0 && width <= .35 && !d->pen.dash && !d->clip &&
                fabs(hypot(ctm.a, ctm.b) - scale) <= scale * .0001 &&
                fabs(hypot(ctm.c, ctm.d) - scale) <= scale * .0001;
    Box b, bounds = {0, 0, columns, rows};
    // Thin strokes clip their centerlines, including segments on the
    // far boundary. Keep the adjacent pixel in their allocation.
    if (!thin) bounds = intersect(mapped_box(base, box), bounds);
    int clips = 0;
    for (const Clip *c = d->clip; c; c = c->parent) {
        Draw shape = {.kind = FILL, .path = c->path, .ctm = c->ctm};
        if (++clips > 128 || !footprint(&shape, base, bounds, &bounds)) return false;
    }
    if (!footprint(d, base, bounds, &b)) return false;
    r->w = 0;
    if (!nonempty(b)) return true;
    int x = r->x = (int)floor(b.x0), y = r->y = (int)floor(b.y0);
    int w = r->w = (int)ceil(b.x1) - x, h = r->h = (int)ceil(b.y1) - y;
    size_t count = (size_t)w * h;
    if (budget && (*budget -= (int64_t)count) < 0) return false;
    mem_free(r->pixels);
    mem_free(r->bits);
    r->pixels = NULL;
    r->bits = NULL;
    r->cut = NULL;
    r->color = (Pixel){d->ink.color.r, d->ink.color.g, d->ink.color.b, 1};
    if (thin) {
        Matrix local;
        r->pixels = mem_zero(count, sizeof *r->pixels);
        if (!r->pixels || !invert(base, &local)) return false;
        // Keep the length integral for a single segment and for lines
        // so fine that a byte of coverage gives fewer than eight steps.
        if (d->path.n > 2 && width * 255 >= 8 && stroke_area(r, d, ctm, base, covers(box, local, b) ? NULL : &box))
            return true;
        return thin_stroke(r->pixels, x, y, w, h, d->path, ctm, width, r->color, local, box);
    }
    if (!raster_clip(r, d, base, box, bounds)) return false;
    if (d->kind == SHADING) {
        r->pixels = mem_zero(count, sizeof *r->pixels);
        if (!r->pixels) return false;
        Pool *pool = file_pool(file);
        int threads = pool_threads(pool);
        Stencil s = {.out = r->pixels, .w = w, .h = h, .x0 = x, .y0 = y, .bits = r->cut, .stride = r->stride};
        s.one_input = get(file, d->resource, "ShadingType").num != 1;
        bool ok = invert(ctm, &s.inverse);
        if (s.one_input) ok = ok && gradient_load(&s.gradient, file, d->resource);
        else {
            s.banks = mem_zero((size_t)threads, sizeof *s.banks);
            ok = ok && s.banks && shader_load(&s.shader, file, d->resource);
            if (ok) s.smooth = smooth_shader(file, d->resource, &s, NULL);
            for (int i = 0; ok && i < threads; ++i) {
                s.banks[i] = shader_bank(&s.shader);
                ok = s.banks[i] != NULL;
            }
        }
        if (ok) ok = parallel(pool, h, shade_bits, &s);
        if (s.banks)
            for (int i = 0; i < threads; ++i) registers_drop(s.banks[i]);
        mem_free(s.banks);
        shader_drop(&s.shader);
        return ok;
    }
    r->bits = mem_zero(count, sizeof *r->bits);
    if (!r->bits) return false;
    if (d->kind == FILL) return window_coverage(r->bits, x, y, w, h, d->path, ctm, d->even);
    Builder path = {0};
    bool ok = stroke_outline(&path, d->path, ctm, d->pen, .01) &&
              window_coverage(r->bits, x, y, w, h, view_path(&path), IDENTITY, false);
    clear_path(&path);
    return ok;
}

typedef struct Level {
    struct Level *lower, *next;
    Pixel *data;
    Pixel *initial;  // borrowed only while rendering a nonisolated level
    float *shape, *alpha;
    bool knockout;
    Byte *active;
    int side;
} Level;
typedef struct Layer {
    struct Layer *next;
    bool stroke;
    Level *level;
} Layer;
typedef struct Texture {
    struct Texture *next;
    const Program *source;
    Layer *layers;
    double demand, projection;
    int side, instances, expanded;
    bool complete, backdrop, shape;
} Texture;
typedef struct {
    File *file;
    Arena arena;
    Texture *cache;
    Level *large;
    int64_t budget;
    double density;
    int nodes;
    bool shared, reduce, resolved, joint_edges, projected, halves, probe;
    int aligned;
} Atlas;

static void release_levels(Atlas *a)
{
    for (Level *l = a->large; l; l = l->next) mem_free(l->data);
    reset(&a->arena);
}

static Level *level_alloc(Atlas *a, int side, bool clear, bool shape)
{
    Level *l = take(&a->arena, 1, sizeof *l);
    size_t n = (size_t)side * side;
    if (!l || (a->budget -= (int64_t)n) < 0) return NULL;
    *l = (Level){.side = side};
    // The large premultiplied planes are written densely. Keep their
    // allocation headers separate so the allocator can hint huge pages
    // before the first write. The atlas budget covers both storage kinds.
    if (n * sizeof(Pixel) >= (4u << 20)) {
        l->data = mem_new(n, sizeof(Pixel));
        if (!l->data) return NULL;
        mem_dense(l->data);
        l->next = a->large;
        a->large = l;
    } else l->data = take(&a->arena, n, sizeof(Pixel));
    if (!l->data) return NULL;
    if (clear) memset(l->data, 0, n * sizeof(Pixel));
    if (shape) {
        l->shape = take(&a->arena, n, sizeof(float));
        if (!l->shape) return NULL;
        memset(l->shape, 0, n * sizeof(float));
    }
    return l;
}

static Level *choose(Atlas *a, Level *l, double pixels)
{
    // Let the bilinear filter reconstruct across up to 1.25 output
    // cells. This keeps rotated, minified textures away from the much
    // larger footprints where a single lookup would alias.
    double minimum = a->resolved ? pixels : .8 * pixels;
    while (l->side > 1 && !(l->side & 1) && l->side / 2 >= minimum) {
        if (!l->lower) {
            int m = l->side, r = m / 2;
            Level *small = level_alloc(a, r, true, l->shape != NULL);
            if (!small) return NULL;
            for (int y = 0; y < r; ++y) {
                const Pixel *src = l->data + 2 * y * m;
                Pixel *out = small->data + y * r;
                for (int x = 0; x < r; ++x, src += 2)
                    out[x] = times(add(add(src[0], src[1]), add(src[m], src[m + 1])), .25f);
            }
            if (l->shape) {
                if (!small->shape) return NULL;
                for (int y = 0; y < r; ++y)
                    for (int x = 0; x < r; ++x) {
                        const float *p = l->shape + 2 * (y * m + x);
                        small->shape[y * r + x] = .25f * (p[0] + p[1] + p[m] + p[m + 1]);
                    }
            }
            l->lower = small;
        }
        l = l->lower;
    }
    return l;
}

// Integrate the four-point Lagrange interpolant against a symmetric
// filter centered at u. The result only depends on the variance b/3.
// The odd central moments vanish, so repeated rotations don't shift
// cubic ramps. Vary the width slightly with phase, retaining 1/8 of
// the variation of the linear filter's variance u*(1-u). Its average
// over the interval is 1/6, so the mean filter width stays the same.
static inline void cubic_weights(float w[4], float u, float b)
{
    float v = 1 - u;
    w[0] = v * (v * v + b - 1) * (1.f / 6);
    w[3] = u * (u * u + b - 1) * (1.f / 6);
    w[1] = v + w[3] - 2 * w[0];
    w[2] = u + w[0] - 2 * w[3];
}

static inline void weights(float w[4], float u, float b) { cubic_weights(w, u, b + (3 * u * (1 - u) - .5f) * .125f); }

static inline Pixel bilinear(const Pixel *p, int n, float u, float v)
{
    Pixel row = add(times(p[0], 1 - u), times(p[1], u));
    Pixel next = add(times(p[n], 1 - u), times(p[n + 1], u));
    return add(times(row, 1 - v), times(next, v));
}

#if defined(__GNUC__) && !defined(EMIPDF_SCALAR)
// Each source texel supplies the four lanes of one SIMD operation.
typedef float RGBA __attribute__((vector_size(16)));

static inline RGBA vec(const Pixel *p)
{
    _Static_assert(sizeof(Pixel) == sizeof(RGBA), "packed RGBA pixels");
    RGBA v;
    memcpy(&v, p, sizeof v);
    return v;
}

#endif

static inline Pixel gather(const Pixel *p, int n, const float x[4], const float y[4])
{
#if defined(__GNUC__) && !defined(EMIPDF_SCALAR)
    RGBA acc = {0};
    for (int j = 0; j < 4; ++j) {
        const Pixel *q = p + (j - 1) * n;
        RGBA t = (vec(q - 1) * x[0] + vec(q) * x[1]) + (vec(q + 1) * x[2] + vec(q + 2) * x[3]);
        acc += t * y[j];
    }
    Pixel sum;
    memcpy(&sum, &acc, sizeof sum);
#else
    Pixel sum = {0};
    for (int j = 0; j < 4; ++j) {
        const Pixel *q = p + (j - 1) * n;
        Pixel t = add(add(times(q[-1], x[0]), times(q[0], x[1])), add(times(q[1], x[2]), times(q[2], x[3])));
        sum = add(sum, times(t, y[j]));
    }
#endif
    return sum;
}

static inline Pixel sample_cubic(const Pixel *p, int n, float u, float v, float b)
{
    float x[4], y[4];
    weights(x, u, b);
    weights(y, v, b);
    Pixel sum = gather(p, n, x, y);
    // Do not extend coverage through a transparent edge. Limit opacity
    // to the range of the enclosing cell, preserving unassociated color
    // when the reconstructed sample has positive alpha.
    float lo = lesser(lesser(p[0].a, p[1].a), lesser(p[n].a, p[n + 1].a));
    float hi = greater(greater(p[0].a, p[1].a), greater(p[n].a, p[n + 1].a));
    if (sum.a < lo || sum.a > hi) {
        float a = lesser(hi, greater(lo, sum.a));
        if (a <= 0) return (Pixel){0};
        if (sum.a <= 1e-12f) return bilinear(p, n, u, v);
        sum = times(sum, a / sum.a);
        sum.a = a;
    }
    sum.r = lesser(sum.a, greater(0, sum.r));
    sum.g = lesser(sum.a, greater(0, sum.g));
    sum.b = lesser(sum.a, greater(0, sum.b));
    return sum;
}

static inline Pixel sample(const Level *l, double x, double y, float b)
{
    int n = l->side;
    x -= .5;
    y -= .5;
    if (!(x > -1 && x < n && y > -1 && y < n)) return (Pixel){0};
    int i = (int)floor(x), j = (int)floor(y);
    float u = (float)(x - i), v = (float)(y - j);
    if ((unsigned)i < (unsigned)n - 1 && (unsigned)j < (unsigned)n - 1) {
        const Pixel *p = l->data + j * n + i;
        // A knockout uses the same nonnegative weights for alpha and
        // shape. Stay bilinear there and at boundaries.
        if (b >= 0 && !l->shape && i >= 1 && j >= 1 && i < n - 2 && j < n - 2) return sample_cubic(p, n, u, v, b);
        return bilinear(p, n, u, v);
    }
    Pixel p = {0};
    for (int dy = 0; dy <= 1; ++dy)
        for (int dx = 0; dx <= 1; ++dx)
            if ((unsigned)(i + dx) < (unsigned)n && (unsigned)(j + dy) < (unsigned)n)
                p = add(p, times(l->data[(j + dy) * n + i + dx], (dy ? v : 1 - v) * (dx ? u : 1 - u)));
    return p;
}

static float sample_shape(const Level *l, Point q)
{
    int n = l->side;
    double x = q.x - .5, y = q.y - .5;
    if (!(x > -1 && x < n && y > -1 && y < n)) return 0;
    int i = (int)floor(x), j = (int)floor(y);
    float u = (float)(x - i), v = (float)(y - j);
    float shape = 0;
    for (int dy = 0; dy <= 1; ++dy)
        for (int dx = 0; dx <= 1; ++dx)
            if ((unsigned)(i + dx) < (unsigned)n && (unsigned)(j + dy) < (unsigned)n)
                shape += l->shape[(j + dy) * n + i + dx] * (dy ? v : 1 - v) * (dx ? u : 1 - u);
    return shape;
}

static inline void place_sample(Level *l, int i, Pixel src, float shape, Blend mode)
{
    Pixel prev = l->data[i];
    if (l->knockout) {
        Pixel base = l->initial ? l->initial[i] : (Pixel){0};
        l->data[i] = add(over(base, src, mode), times(add(prev, times(base, -1)), 1 - shape));
    } else l->data[i] = over(prev, src, mode);
    if (l->shape) l->shape[i] += (1 - l->shape[i]) * shape;
    if (l->alpha) l->alpha[i] = src.a + (1 - (l->knockout ? shape : src.a)) * l->alpha[i];
}

static Matrix to_level(Box b, double side)
{
    double x = side / (b.x1 - b.x0), y = side / (b.y1 - b.y0);
    return (Matrix){x, 0, 0, -y, -x * b.x0, y * b.y1};
}

static double resolution(Matrix m, Box b)
{ return fmax(hypot(m.a, m.b) * (b.x1 - b.x0), hypot(m.c, m.d) * (b.y1 - b.y0)); }

typedef struct {
    Frame *im;
    Level *target;
    const Level *src;
    Soft mask;
    Matrix sample;
    Box clip;
    int x0, x1, y0, y1;
    float alpha, filter;
    Blend mode;
    double width;
    Box interior;
    enum { CUBIC_FILTER, TENT_FILTER, SPLINE_FILTER } kernel;
} Composite;

static inline Pixel at(const Composite *c, double x, double y)
{
    Point uv = map(c->sample, x, y);
    Pixel p = sample(c->src, uv.x, uv.y, c->filter);
    if (!p.a) return p;
    return times(p, c->alpha * opacity(&c->mask, x, y));
}

static bool axial_filter(const Composite *c)
{
    Matrix m = c->sample;
    return !c->target && !c->mask.enabled && c->mode == NORMAL && axial(m) && resolution(m, (Box){0, 0, 1, 1}) <= 12 &&
           fabs(determinant(m)) >= 1;
}

// Five-point Gauss-Legendre rule mapped to a unit interval.
static const double node[] = {.046910077030668, .230765344947158, .5, .769234655052842, .953089922969332};
static const float wt[] = {.118463442528095f, .239314335249683f, .284444444444444f, .239314335249683f,
                           .118463442528095f};

// Normal blending is affine in the premultiplied source. With constant
// opacity and an axial footprint integrate the cached cell areas exactly.
static bool box_filter(const Composite *c, int y)
{
    Matrix m = c->sample;
    const Level *src = c->src;
    if (!axial_filter(c)) return false;
    double area = fabs(determinant(m));
    Byte *q = c->im->data + 3 * ((size_t)y * c->im->w + c->x0);
    for (int x = c->x0; x < c->x1; ++x, q += 3) {
        Box b =
            intersect(mapped_box(m, intersect(c->clip, (Box){x, y, x + 1, y + 1})), (Box){0, 0, src->side, src->side});
        if (!nonempty(b)) continue;
        Pixel p = {0};
        for (int j = (int)b.y0; j < b.y1; ++j) {
            const Pixel *in = src->data + j * src->side;
            Pixel r = {0};
            for (int i = (int)b.x0; i < b.x1; ++i) r = add(r, times(in[i], (float)(fmin(i + 1, b.x1) - fmax(i, b.x0))));
            p = add(p, times(r, (float)(fmin(j + 1, b.y1) - fmax(j, b.y0))));
        }
        p = times(p, c->alpha / area);
        float k = (1 - p.a) / 255;
        q[0] = channel(p.r + k * q[0]);
        q[1] = channel(p.g + k * q[1]);
        q[2] = channel(p.b + k * q[2]);
    }
    return true;
}

// For a reduction of already filtered groups use a positive quadratic
// B-spline at the last scale change. Its second central moment is 1/4
// of a texel squared, independent of phase. On the preceding, nearly
// one-to-one pass a tent contributes 1/6 on average. Neither kernel
// rings or needs unpremultiplication and clamping around an edge.
static inline Pixel spline(const Pixel *p, int n, float u, float v, float extra)
{
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    // Compute the outer weights for both axes together. Subtract
    // them in order to preserve the scalar rounding of both centers.
    float32x2_t uv = {u, v};
    float32x2_t one = vdup_n_f32(1);
    float32x4_t d = vcombine_f32(vsub_f32(one, uv), uv);
    float32x4_t weight = vmulq_n_f32(vaddq_f32(vmulq_f32(d, d), vdupq_n_f32(extra)), .5f);
    float32x2_t center = vsub_f32(vsub_f32(one, vget_low_f32(weight)), vget_high_f32(weight));
    float l = weight[0], t = weight[1], r = weight[2], b = weight[3];
    float m = center[0], mid_y = center[1];
#else
    float l = .5f * ((1 - u) * (1 - u) + extra), r = .5f * (u * u + extra);
    float t = .5f * ((1 - v) * (1 - v) + extra), b = .5f * (v * v + extra);
    float m = 1 - l - r, mid_y = 1 - t - b;
#endif
#if defined(__GNUC__) && !defined(EMIPDF_SCALAR)
    RGBA first = vec(p - n - 1) * l + vec(p - n) * m + vec(p - n + 1) * r;
    RGBA mid = vec(p - 1) * l + vec(p) * m + vec(p + 1) * r;
    RGBA last = vec(p + n - 1) * l + vec(p + n) * m + vec(p + n + 1) * r;
    RGBA q = first * t + mid * mid_y + last * b;
    Pixel result;
    memcpy(&result, &q, sizeof result);
    return result;
#else
    Pixel row[3];
    for (int j = 0; j < 3; ++j) {
        const Pixel *s = p + (j - 1) * n;
        row[j] = add(add(times(s[-1], l), times(s[0], m)), times(s[1], r));
    }
    return add(add(times(row[0], t), times(row[1], mid_y)), times(row[2], b));
#endif
}

// In the separable premultiplied modes a transparent argument already
// gives the right result in every lane. In Difference the cross term
// for alpha is the product of the alphas, not their difference.
static inline Pixel filtered_over(Pixel d, Pixel s, Blend mode)
{
#if defined(__GNUC__) && !defined(EMIPDF_SCALAR)
    if (mode == NORMAL || mode == MULTIPLY || mode == SCREEN || mode == DIFFERENCE || mode == DARKEN ||
        mode == LIGHTEN || mode == OVERLAY || mode == HARD_LIGHT) {
        RGBA a = vec(&d), b = vec(&s), out;
        if (mode == NORMAL) out = b + a * (1 - s.a);
        else if (mode == SCREEN) out = b + a - b * a;
        else {
            RGBA cross;
            if (mode == MULTIPLY) cross = b * a;
            else if (mode == DARKEN || mode == LIGHTEN) {
                typedef int Mask __attribute__((vector_size(16)));
                RGBA left = b * d.a, right = a * s.a;
                Mask m = mode == DARKEN ? left < right : left > right;
                cross = (RGBA)((m & (Mask)left) | (~m & (Mask)right));
            } else if (mode == OVERLAY || mode == HARD_LIGHT) {
                typedef int Mask __attribute__((vector_size(16)));
                RGBA test = mode == OVERLAY ? a : b;
                Mask m = 2 * test <= test[3];
                RGBA low = 2 * b * a, high = s.a * d.a - 2 * (s.a - b) * (d.a - a);
                cross = (RGBA)((m & (Mask)low) | (~m & (Mask)high));
            } else {
                RGBA delta = b * d.a - a * s.a;
                typedef unsigned Bits __attribute__((vector_size(16)));
                cross = (RGBA)((Bits)delta & 0x7fffffffu);
                cross[3] = d.a * s.a;
            }
            out = b * (1 - d.a) + a * (1 - s.a) + cross;
        }
        Pixel result;
        memcpy(&result, &out, sizeof result);
        return result;
    }
#endif
    return d.a ? over(d, s, mode) : s;
}

// Affine walks in signed 32.32. Rounding the step accumulates no more
// than 1/2^20 texel over 8192 pixels. Use unsigned arithmetic for the
// walk, so a coordinate below zero fails the same test as an overflow
// past the last texel. Boundary samples retain the full transform.
static inline uint64_t fixed(double x) { return (uint64_t)(int64_t)round(x * 0x1p32); }

static inline float fraction(uint64_t x) { return (int)((uint32_t)x >> 1) * 0x1p-31f; }

// Clip the parametric line down a scanline against one texture axis.
// Round the interval outwards. A nearly horizontal line can retain the
// entire span since individual sample lookups still check the boundary.
static inline bool cut_axis(double slope, double value, double h, int *l, int *r)
{
    if (fabs(slope) < 1e-14) return true;
    double x = -value / slope, dx = h / fabs(slope);
    if (x + dx < *l || x - dx >= *r) return false;
    if (x - dx > *l) *l = (int)floor(x - dx);
    if (x + dx < *r) *r = (int)floor(x + dx) + 1;
    return *l < *r;
}

static inline bool row_interval(Matrix m, int y, double side, double extra, int *lo, int *hi)
{
    Point p = map(m, .5, y + .5);
    double h = .5 * side;
    return cut_axis(m.a, p.x - h, h + extra, lo, hi) && cut_axis(m.b, p.y - h, h + extra, lo, hi);
}

static inline void filtered_row(const Composite *c, Pixel *dst, int y, bool quadratic)
{
    int n = c->src->side;
    Matrix mat = c->sample;
    double offset = quadratic ? 0 : .5;
    int lo = c->x0, hi = c->x1;
    if (!row_interval(mat, y, n, .5, &lo, &hi)) return;
    Point start = map(mat, lo + .5, y + .5);
    uint64_t u = fixed(start.x - offset), v = fixed(start.y - offset);
    uint64_t du = fixed(mat.a), dv = fixed(mat.b);
    unsigned margin = quadratic, span = (unsigned)n - 1 - margin;
    for (int x = lo; x < hi; ++x, u += du, v += dv) {
        unsigned i = u >> 32, j = v >> 32;
        Pixel s;
        if (i - margin < span && j - margin < span) {
            const Pixel *p = c->src->data + j * n + i;
            float a = fraction(u), b = fraction(v);
            s = quadratic ? spline(p, n, a, b, 0) : bilinear(p, n, a, b);
        } else {
            Point q = map(mat, x + .5, y + .5);
            if (q.x <= -.5 || q.y <= -.5 || q.x >= n + .5 || q.y >= n + .5) continue;
            s = sample(c->src, q.x, q.y, c->filter);
        }
        if (!s.a) continue;
        float k = c->alpha;
        if (c->mask.enabled) k *= opacity(&c->mask, x + .5, y + .5);
        s = times(s, k);
        dst[x] = dst[x].a ? filtered_over(dst[x], s, c->mode) : s;
    }
}

static bool transfer(void *data, int row, int slot)
{
    (void)slot;
    Composite *c = data;
    int y = row + c->y0;
    if (c->target) {
        Level *l = c->target;
        int offset = y * l->side;
        if (!l->shape && !l->alpha && contains(c->clip, (Box){c->x0, y, c->x1, y + 1})) {
            Pixel *dst = l->data + offset;
            if (c->kernel != CUBIC_FILTER) {
                if (c->kernel == SPLINE_FILTER) filtered_row(c, dst, y, true);
                else filtered_row(c, dst, y, false);
                return true;
            }
            for (int x = c->x0; x < c->x1; ++x) dst[x] = over(dst[x], at(c, x + .5, y + .5), c->mode);
            return true;
        }
        for (int x = c->x0; x < c->x1; ++x) {
            double ax = fmin(c->clip.x1, x + 1.) - fmax(x, c->clip.x0);
            double ay = fmin(c->clip.y1, y + 1.) - fmax(y, c->clip.y0);
            float area = (float)(ax * ay);
            float shape = l->shape ? sample_shape(c->src, map(c->sample, x + .5, y + .5)) : 0;
            place_sample(l, offset + x, times(at(c, x + .5, y + .5), area), shape * area, c->mode);
        }
    } else {
        if (box_filter(c, y)) return true;
        Byte *dst = c->im->data + (size_t)y * c->im->w * 3;
        for (int x = c->x0; x < c->x1; ++x) {
            Byte *q = dst + x * 3;
            Pixel bg = {q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1}, p = {0};
            // Integrate over the intersection with the caller's clip,
            // using a five-point Gauss rule in each axis. Weights include
            // the change of variables to a unit interval.
            double ax = fmax(x, c->clip.x0), ay = fmax(y, c->clip.y0);
            double dx = fmin(x + 1, c->clip.x1) - ax, dy = fmin(y + 1, c->clip.y1) - ay;
            if (dx <= 0 || dy <= 0) continue;
            for (int j = 0; j < 5; ++j)
                for (int i = 0; i < 5; ++i) {
                    double sx = ax + node[i] * dx, sy = ay + node[j] * dy;
                    p = add(p, times(over(bg, at(c, sx, sy), c->mode), wt[i] * wt[j]));
                }
            p = add(times(p, (float)(dx * dy)), times(bg, (float)(1 - dx * dy)));
            q[0] = channel(p.r);
            q[1] = channel(p.g);
            q[2] = channel(p.b);
        }
    }
    return true;
}

// Test the actual premultiplied samples, including opacity.
static bool steep(const Level *l, float limit)
{
    int n = l->side;
    for (int y = 1; y < n; ++y) {
        const Pixel *src = l->data + y * n;
#if defined(__GNUC__) && !defined(EMIPDF_SCALAR)
        typedef int Signs __attribute__((vector_size(16)));
        Signs sharp = {0};
        RGBA left = vec(src);
        for (int x = 1; x < n; ++x) {
            RGBA p = vec(src + x), dx = p - left, dy = p - vec(src + x - n);
            sharp |= (dx < -limit) | (dx > limit) | (dy < -limit) | (dy > limit);
            left = p;
        }
        if (sharp[0] | sharp[1] | sharp[2] | sharp[3]) return true;
#else
        for (int x = 1; x < n; ++x) {
            Pixel a = src[x], b = src[x - n], c = src[x - 1];
            if (fabsf(a.a - b.a) > limit || fabsf(a.a - c.a) > limit || fabsf(a.r - b.r) > limit ||
                fabsf(a.r - c.r) > limit || fabsf(a.g - b.g) > limit || fabsf(a.g - c.g) > limit ||
                fabsf(a.b - b.b) > limit || fabsf(a.b - c.b) > limit)
                return true;
        }
#endif
    }
    return false;
}

static bool high_contrast(const Level *l) { return steep(l, .25f); }

// When every child is independent of the backdrop, prepare all its
// inputs first. One worker owns a complete destination row, including
// the clear, and evaluates its marks in PDF order. Thus the group
// needs one barrier rather than one per placement and paint layer.
typedef struct {
    Level *dst;
    Composite *cmd;
    int count, capacity;
} Batch;

static Texture *texture(Atlas *, const Program *);

static int batch_size(Atlas *a, const Texture *t)
{
    const Program *p = t->source;
#ifdef EMIPDF_NO_MIP_CACHE
    (void)p;
    (void)a;
    return 0;  // the temporary mip would not survive until replay
#else
    if (t->backdrop || t->shape || !p->first || !p->first->next) return 0;
    int n = 0;
    for (const Draw *d = p->first; d; d = d->next) {
        if (d->kind != FORM) return 0;
        const Program *child = d->child;
        if (child->group) {
            if (texture(a, child)->backdrop || ++n > 32) return 0;
        } else {
            for (const Draw *mark = child->first; mark; mark = mark->next)
                if (++n > 32) return 0;
        }
    }
    return n;
#endif
}

static bool batch_row(void *ctx, int y, int slot)
{
    Batch *b = ctx;
    int n = b->dst->side;
    memset(b->dst->data + y * n, 0, (size_t)n * sizeof(Pixel));
    for (int i = 0; i < b->count; ++i) {
        Composite *c = b->cmd + i;
        if (y >= c->y0 && y < c->y1 && !transfer(c, y - c->y0, slot)) return false;
    }
    return true;
}

static Texture *texture(Atlas *a, const Program *p)
{
    for (Texture *t = a->cache; t; t = t->next)
        if (t->source == p) return t;
    return NULL;
}

// Whether only boxes clip a form. compose() refuses all others, and so late that all pictures before are made in vain.
static bool in_boxes(const Clip *c)
{
    Box b;
    for (int left = 128; c; c = c->parent)
        if (--left < 0 || !path_box(c->path, &b)) return false;
    return true;
}

// Reverse postorder of the Form DAG puts every caller before its
// callees. Propagate the maximum projected size over all incoming
// transforms first. This avoids creating different rasters of one
// program on each route through a diamond-shaped graph.
static bool order(Atlas *a, const Program *p, int depth)
{
    if (!p || !p->complete || !nonempty(p->box) || depth > 64 || (p->knockout && p->shaped) ||
        (!p->group && p->sets_paint) ||
        ++a->nodes > (a->probe ? 256 : 16384))
        return false;
    if (texture(a, p)) {
        a->shared = true;
        return true;
    }
    // With only Normal source-over paints the contribution of the
    // initial backdrop cancels on removal. This also holds for a
    // knockout, whose removal tracks shape independently of opacity.
    bool dependent = false;
    int expanded = 1;
    if (p->group)
        for (const Draw *d = p->first; d; d = d->next) {
            if (a->probe && --a->budget < 0) return false;
            if (d->ink.mode != NORMAL) dependent = true;
            if (d->kind == FORM) {
                if ((!a->probe && !in_boxes(d->clip)) || !order(a, d->child, depth + 1)) return false;
                const Texture *child = texture(a, d->child);
                if (child->backdrop) dependent = true;
                if (expanded < 65536) expanded += child->expanded;
            } else {
                if (d->kind != FILL && d->kind != STROKE && d->kind != SHADING) return false;
                if (expanded < 65536) ++expanded;
            }
        }
    Texture *t = take(&a->arena, 1, sizeof *t);
    if (!t) return false;
    *t = (Texture){.source = p,
                   .next = a->cache,
                   .shape = p->knockout,
                   .expanded = expanded,
                   .backdrop = !p->isolated && dependent};
    a->cache = t;
    return true;
}

// Dense repeated blends need sampling before reduction. A function-based shading also needs filtering
// before reduction. Count its placements in graph order, saturating
// the count instead of opening the same form through every caller.
bool repeated_field(File *file, const Placed *op)
{
    enum { MANY = 64 };
    const Draw *d = op->draw;
    Box clip;
    if (d->kind != FORM || !d->child->group || !d->child->isolated || d->child->knockout || d->ink.mode != NORMAL ||
        d->ink.pattern || !rectangular_clip(op, &clip))
        return false;
    Atlas a = {.file = file, .probe = true, .budget = 4096};
    bool found = false;
    if (order(&a, d->child, 0) && a.shared && a.cache->expanded >= MANY) {
        // Preserve the individual colours for densely repeated blends even
        // when the flattened display list would fit in a small window.
        const Program *p = d->child;
        if (p->mixes && !d->ink.mask && p->drawn > 4. * p->draws) {
            const Box b = mapped_box(concat(op->ctm, p->matrix), p->box);
            found = nonempty(b) && 2 * p->drawn >= (b.x1 - b.x0) * (b.y1 - b.y0);
        }
        a.cache->instances = 1;
        for (Texture *t = a.cache; t && !found; t = t->next) {
            for (const Draw *m = t->source->first; m && a.budget > 0; m = m->next) {
                --a.budget;
                if (m->kind == FORM && t->source->group) {
                    Texture *child = texture(&a, m->child);
                    int n = child->instances + t->instances;
                    child->instances = n < MANY ? n : MANY;
                } else if (t->instances >= MANY && m->kind == SHADING &&
                           get(file, m->resource, "ShadingType").num == 1) {
                    found = true;
                    break;
                }
            }
        }
    }
    release_levels(&a);
    return found;
}

// Keep a streamed group's half-width source within one 64 MiB plane.
// The usual whole-graph and work limits apply independently of this cap.
enum { PROJECTION_SIDE = 4096 };

static bool fit_atlas(Atlas *a, double root_size)
{
    for (Texture *t = a->cache; t; t = t->next) {
        t->demand = t->projection * a->density;
        t->instances = t->projection > 0;
    }
    if (root_size > 0) {
        a->cache->demand = a->density * root_size;
        a->cache->instances = 1;
    }
    int64_t storage = 0, visits = 0;
    for (Texture *t = a->cache; t; t = t->next) {
        const Program *p = t->source;
        if (!(t->demand > 0 && t->demand <= 8192)) return false;
        // A 16-texel stride permits four exact 2:1 low-pass reductions.
        // Keep a full mip chain for fine vector motifs. Groups combine
        // already filtered inputs and can use a smaller minimum size.
        double floor_size = a->resolved ? (p->group ? 48 : 192) : (p->group ? 80 : 128);
        double extent = fmax(t->demand, floor_size);
        if (a->halves) {
            // Round a projected length to a whole texel before padding.
            // A small error in a rotation must not add a stride to each
            // level, or select a different mip at a half-size placement.
            for (extent = t->demand; extent + .5 < floor_size;) extent *= 2;
            extent = round(extent);
        }
        t->side = 16 * (int)ceil(extent / 16 - 1e-7);
        // Isolated forms are rendered once, nonisolated groups once
        // per distinct backdrop. Count retained planes and mark passes
        // for the whole graph before allocating any of its bitmaps.
        int64_t cells = (int64_t)t->instances * t->side * t->side;
        if (p->group) {
            storage += cells * (int64_t)(sizeof(Pixel) + (t->shape ? sizeof(float) : 0));
            if (t->backdrop) storage += cells * (int64_t)(sizeof(Pixel) + sizeof(float));
            visits += cells;
        }
        // Padding the allocation must not inflate the requested scale
        // at every level of a deep graph. Carry the projected extent
        // before rounding, retaining the minimum for magnified children.
        // A visible motif has to service the full, rounded grid of
        // its caller too. Propagate that actual footprint in this case.
        Matrix base = to_level(p->box, a->resolved ? t->side : extent);
        for (const Draw *d = p->first; d; d = d->next) {
            if (!p->group) storage += cells * (int64_t)(sizeof(Pixel) + (t->shape ? sizeof(float) : 0));
            if (d->kind != FORM) {
                if ((visits += cells) > a->budget) return false;
                continue;
            }
            Texture *child = texture(a, d->child);
            if (!child) return false;
            if (t->shape) child->shape = true;
            if (child->backdrop) {
                if ((child->instances += t->instances) > 10000) return false;
            } else child->instances = 1;
            Matrix local = concat(concat(base, d->ctm), d->child->matrix);
            double pixels = resolution(local, d->child->box);
            if (!(pixels > 0 && isfinite(pixels))) return false;
            child->demand = fmax(child->demand, pixels);
        }
        // Leave space for the document, reduction levels and scratch
        // images in the process allocator.
        if (storage > (INT64_C(768) << 20) || visits > a->budget) return false;
    }
    a->nodes = 0;
    return true;
}

static bool atlas_sizes(Atlas *a, const Program *root, Matrix m)
{
    if (!order(a, root, 0)) return false;
    double size = resolution(m, root->box);
    if (!(size > 0 && size <= 32768)) return false;
    // Supersample only reusable sources. Start with about eighteen
    // intermediate texels per output pixel. At large zoom reduce the
    // oversampling before allocating anything, retaining at least
    // device resolution for every incoming transform.
    a->density = a->shared ? fmax(1, fmin(4.25, 5120 / size)) : 1;
    while (!fit_atlas(a, size)) {
        if (a->density == 1) {
            // A streamed projection does not materialize the root.
            // Retain a plan for it even if a full-size root plane
            // would exceed the storage limit.
            if (!a->shared || size <= PROJECTION_SIDE) return false;
            a->density = PROJECTION_SIDE / size;
            return fit_atlas(a, size);
        }
        a->density = fmax(1, .75 * a->density);
    }
    return true;
}

static Texture *build_texture(Atlas *, const Program *, int, Matrix, const Level *);

// A non-group keeps each constituent paint separate, so that inherited
// stroke and fill parameters are applied before compositing.
static bool compose(Atlas *a, Frame *im, Level *dst, const Draw *d, Matrix base, Box clip, int depth,
                    Composite *deferred, Batch *batch)
{
    if (d->kind != FORM || d->ink.pattern || !d->child || ++a->nodes > 10000) return false;
    Placed call = {d, concat(base, d->ctm), base, clip};
    if (!rectangular_clip(&call, &clip)) return false;
    Program *p = d->child;
    Matrix m = concat(concat(base, d->ctm), p->matrix), inverse;
    if (!invert(m, &inverse) || !nonempty(p->box)) return false;
    Box b = intersect(mapped_box(m, p->box), clip);
    if (!nonempty(b)) return true;
    double desired = resolution(m, p->box) * (dst ? 1 : a->density);
    if (!(desired > 0 && desired <= 8192)) return false;
    if (a->halves) desired = round(desired);
    Texture *t = build_texture(a, p, depth + 1, m, dst);
    if (!t) return false;
    // At final projection use positive, bilinear weights within each
    // quadrature footprint. Negative lobes would be clipped independently
    // at each tap before applying the nonlinear group blend.
    Composite c = {.im = im, .target = dst, .clip = clip, .mode = d->ink.mode, .filter = dst ? .55f : -1};
    if (!soft_load(&c.mask, a->file, d->ink, base)) return false;
    c.x0 = (int)floor(b.x0);
    c.x1 = (int)ceil(b.x1);
    c.y0 = (int)floor(b.y0);
    int h = (int)ceil(b.y1) - c.y0;
    for (Layer *l = t->layers; l; l = l->next) {
        if (deferred) {
            // Only backdrop-independent groups can be deferred, producing
            // exactly one layer that lives until the end of replay.
            if (l->next || t->backdrop || !p->group) return false;
            c.src = choose(a, l->level, desired);
            if (!c.src) return false;
            c.sample = concat(to_level(p->box, c.src->side), inverse);
            c.alpha = (float)d->ink.alpha;
            c.clip = b;
            *deferred = c;
            return matrix_ok(c.sample);
        }
#ifdef EMIPDF_NO_MIP_CACHE
        Level root = *l->level;
        // Discard the cached storage while keeping the same filter width.
        Atlas scratch = {.file = a->file, .budget = a->budget, .resolved = a->resolved};
        c.src = choose(&scratch, &root, desired);
#else
        c.src = choose(a, l->level, desired);
#endif
        c.alpha = l->stroke ? d->stroke_alpha : d->ink.alpha;
        if (c.src) {
            c.sample = concat(to_level(p->box, c.src->side), inverse);
            // The first reduction of a vector mark has only the texel's
            // box filter. Adjust cubic smoothing with the mapped pixel
            // area between mip levels. Subsequent groups are already
            // filtered, so avoid a cumulative scale-dependent blur.
            if (a->resolved) c.filter = -1;
            else if (dst && !p->group) c.filter = (float)fmin(1, .55 + (fabs(determinant(c.sample)) - 1) / 6);
            if (dst && (a->reduce || a->resolved) && p->group && !t->backdrop && !dst->alpha && !dst->shape &&
                (a->resolved || depth <= 3 || depth <= a->aligned)) {
                double area = fabs(determinant(c.sample));
                double major = resolution(c.sample, (Box){0, 0, 1, 1});
                if (area >= .8 && area <= 1.6 && major * major <= area * 1.00001 && c.src->side >= 4 &&
                    fabs(c.sample.e) < 1e8 && fabs(c.sample.f) < 1e8) {
                    // Small groups can afford a cubic before each fold.
                    // Subtract the texel's own variance, 1/12, from that
                    // of the footprint, area/12. The cubic adds b/3.
                    if (a->halves && c.src->side <= 256) c.filter = (float)fmax(0, .25 * (area - 1));
                    else c.kernel = !a->resolved && depth == 2 ? SPLINE_FILTER : TENT_FILTER;
                }
            }
        }
        int cost = dst ? 1 : 25;
        if (c.src && axial_filter(&c)) {
            int side = 1 + (int)ceil(resolution(c.sample, (Box){0, 0, 1, 1}));
            cost = side * side;
        }
        a->budget -= (int64_t)(c.x1 - c.x0) * h * cost;
        bool ok = c.src && a->budget >= 0 && matrix_ok(c.sample);
        if (ok && batch) {
            if (batch->count == batch->capacity) return false;
            c.y1 = c.y0 + h;
            batch->cmd[batch->count++] = c;
        } else if (ok) ok = parallel(file_pool(a->file), h, transfer, &c);
#ifdef EMIPDF_NO_MIP_CACHE
        release_levels(&scratch);
#endif
        if (!ok) return false;
    }
    return true;
}

// Convert coverage and blend in the same pass, sharing rows of large
// marks among the workers. Keep shape independent of opacity in groups.
typedef struct {
    Raster raster;
    Frame *im;
    int x0, y0;
    Box clip;
    Level *dst;
    const Draw *draw;
    Soft mask;
    bool group;
} MarkJob;

static bool mark_row(void *arg, int row, int slot)
{
    (void)slot;
    MarkJob *job = arg;
    const Raster *r = &job->raster;
    const Draw *d = job->draw;
    int y = r->y + row;
    const uint64_t *cut = r->cut ? r->cut + (size_t)row * r->stride : NULL;
    for (int col = 0; col < r->w; ++col) {
        size_t k = (size_t)row * r->w + col;
        Pixel s;
        if (r->pixels) {
            s = r->pixels[k];
            if (!s.a) continue;
        } else {
            uint64_t word = r->bits[k];
            if (cut) word &= cut[col];
            if (!word) continue;
            s = times(r->color, __builtin_popcountll(word) / 64.f);
        }
        int x = r->x + col;
        if (job->im) {
            int u = x + job->x0, v = y + job->y0;
            Byte *q = job->im->data + ((size_t)v * job->im->w + u) * 3;
            double ax = fmin(job->clip.x1, u + 1) - fmax(job->clip.x0, u);
            double ay = fmin(job->clip.y1, v + 1) - fmax(job->clip.y0, v);
            s = times(s, (float)(ax * ay));
            q[0] = channel(s.r + q[0] / 255.f * (1 - s.a));
            q[1] = channel(s.g + q[1] / 255.f * (1 - s.a));
            q[2] = channel(s.b + q[2] / 255.f * (1 - s.a));
        } else {
            Level *l = job->dst;
            int i = (y - job->y0) * l->side + (x - job->x0);
            if (job->group) {
                float q = (float)d->ink.alpha * opacity(&job->mask, x + .5, y + .5);
                place_sample(l, i, times(s, q), s.a, d->ink.mode);
            } else {
                l->data[i] = s;
                if (l->shape) l->shape[i] = s.a;
            }
        }
    }
    return true;
}

static bool paint_rows(MarkJob *job, File *file)
{
    Raster *r = &job->raster;
    if (!r->w) return true;
    if ((int64_t)r->w * r->h >= 16384) return parallel(file_pool(file), r->h, mark_row, job);
    for (int y = 0; y < r->h; ++y) mark_row(job, y, 0);
    return true;
}

static bool paint_mark(MarkJob *job, File *file, const Draw *d, Matrix base, Box box, int w, int h, int64_t *budget)
{
    job->draw = d;
    if (job->group) {
        if (d->ink.pattern || !soft_load(&job->mask, file, d->ink, base)) return false;
    } else if (!plain(d->ink)) return false;
    Raster *r = &job->raster;
    if (!component(file, d, r, w, h, base, box, budget)) return false;
    return paint_rows(job, file);
}

// A nonisolated child depends on the actual parent pixels. Sample the
// backdrop into child coordinates, track the accumulated object alpha
// separately, then remove the backdrop. Such an instance is never cached
// by program identity. Its isolated descendants can still be reused.
static bool backdrop_start(Atlas *a, Level *dst, const Level *parent, Matrix m, Matrix base)
{
    if (!parent || !invert(base, &base)) return false;
    Matrix to_parent = concat(m, base);
    if (!matrix_ok(to_parent)) return false;
    int side = dst->side;
    size_t cells = (size_t)side * side;
    if ((a->budget -= (int64_t)cells) < 0) return false;
    dst->initial = take(&a->arena, cells, sizeof(Pixel));
    dst->alpha = take(&a->arena, cells, sizeof(float));
    if (!dst->initial || !dst->alpha) return false;
    memset(dst->alpha, 0, cells * sizeof(float));
    Level bg = *parent;
    if (bg.knockout) bg.data = bg.initial;
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            Point q = map(to_parent, x + .5, y + .5);
            Pixel p = bg.data ? sample(&bg, q.x, q.y, .55f) : (Pixel){0};
            dst->data[y * side + x] = dst->initial[y * side + x] = p;
        }
    return true;
}

static void backdrop_remove(Level *l)
{
    for (int i = 0; i < l->side * l->side; ++i) {
        l->data[i] = add(l->data[i], times(l->initial[i], l->alpha[i] - 1));
        l->data[i].a = l->alpha[i];
    }
}

static Texture *build_texture(Atlas *a, const Program *p, int depth, Matrix to_parent, const Level *parent)
{
    Texture *t = texture(a, p);
    if (!t || depth > 64) return NULL;
    if (t->complete) return t;
    if (t->backdrop) {
        Texture *instance = take(&a->arena, 1, sizeof *instance);
        if (!instance) return NULL;
        *instance = *t;
        t = instance;
    }
    int side = t->side;
    Matrix m = to_level(p->box, side);
    if (!matrix_ok(m)) return NULL;
    Layer **tail = &t->layers;
    if (p->group) {
        Layer *l = take(&a->arena, 1, sizeof *l);
        if (!l) return NULL;
        Batch batch = {0};
        // Independence depends on the layers and their backdrop, not on
        // the reconstruction kernel. A cubic pass can share rows too.
        batch.capacity = batch_size(a, t);
        if (batch.capacity) batch.cmd = take(&a->arena, batch.capacity, sizeof *batch.cmd);
        *l = (Layer){.level = level_alloc(a, side, !batch.cmd, t->shape)};
        if (!l->level) return NULL;
        batch.dst = l->level;
        t->layers = l;
        l->level->knockout = p->knockout;
        if (t->backdrop && !backdrop_start(a, l->level, parent, to_parent, m)) return NULL;
        MarkJob job = {.dst = l->level, .group = true};
        bool ok = true;
        for (const Draw *d = p->first; ok && d; d = d->next) {
            if (d->kind == FORM)
                ok = compose(a, NULL, l->level, d, m, (Box){0, 0, side, side}, depth, NULL, batch.cmd ? &batch : NULL);
            else ok = paint_mark(&job, a->file, d, m, p->box, side, side, &a->budget);
        }
        raster_drop(&job.raster);
        if (!ok) return NULL;
        if (batch.cmd && !parallel(file_pool(a->file), side, batch_row, &batch)) return NULL;
        if (t->backdrop) backdrop_remove(l->level);
    } else {
        MarkJob job = {0};
        bool ok = true;
        for (const Draw *d = p->first; ok && d; d = d->next) {
            Layer *l = take(&a->arena, 1, sizeof *l);
            if (!l) {
                ok = false;
                break;
            }
            *l = (Layer){.stroke = d->kind == STROKE, .level = level_alloc(a, side, true, t->shape)};
            job.dst = l->level;
            ok = l->level && paint_mark(&job, a->file, d, m, p->box, side, side, NULL);
            *tail = l;
            tail = &l->next;
        }
        raster_drop(&job.raster);
        if (!ok) return NULL;
    }
    t->complete = true;
    return t;
}

// Paint an ungrouped form in device space when no cache is needed. This
// avoids interpolating a second time for a large rotated object on the page.
static bool direct(File *file, Frame *im, const Placed *op)
{
    const Draw *call = op->draw;
    const Program *p = call->child;
    Matrix m = concat(op->ctm, p->matrix);
    Box clip;
    if (!matrix_ok(m) || !plain(call->ink) || call->stroke_alpha != 1 || !rectangular_clip(op, &clip)) return false;
    Box b = intersect(mapped_box(m, p->box), clip);
    if (!nonempty(b)) return true;
    int x0 = (int)floor(b.x0), y0 = (int)floor(b.y0);
    int w = (int)ceil(b.x1) - x0, h = (int)ceil(b.y1) - y0;
    m.e -= x0;
    m.f -= y0;
    MarkJob job = {.im = im, .x0 = x0, .y0 = y0, .clip = clip};
    bool ok = true;
    int64_t budget = 16000000;
    for (const Draw *d = p->first; ok && d; d = d->next) ok = paint_mark(&job, file, d, m, p->box, w, h, &budget);
    raster_drop(&job.raster);
    return ok;
}

// Knockout removes earlier objects with the full shape of the new one,
// irrespective of its opacity. Walk backwards, retaining an exact bit
// per sample already claimed. Every surviving sample sees the original
// backdrop, or transparent black for an isolated group.
static bool knockout(Frame *im, const Placed *op)
{
    const Draw *call = op->draw;
    const Program *p = call->child;
    Matrix m = concat(op->ctm, p->matrix);
    if (!matrix_ok(m) || !axial(m) || call->ink.pattern || call->ink.mask || call->clip ||
        (!p->isolated && call->ink.mode != NORMAL))
        return false;
    Box b = intersect(mapped_box(m, p->box), op->bounds);
    if (!nonempty(b)) return true;
    int x0 = (int)floor(b.x0), y0 = (int)floor(b.y0);
    int w = (int)ceil(b.x1) - x0, h = (int)ceil(b.y1) - y0;
    size_t area = (size_t)w * h;
    m.e -= x0;
    m.f -= y0;
    int n = 0;
    const Draw *stack[256];
    for (const Draw *d = p->first; d; d = d->next) {
        if (d->clip || d->ink.mask || d->ink.pattern || (d->kind != FILL && d->kind != STROKE) || n == 256 ||
            (n + 1) * area > 32000000)
            return false;
        stack[n++] = d;
    }
    if (!n) return true;
    uint64_t *bits = mem_zero(area, sizeof *bits);
    uint64_t *seen = mem_zero(area, sizeof *seen);
    Pixel *sum = mem_zero(area, sizeof *sum);
    bool ok = bits && seen && sum;
    Builder outline = {0};
    if (ok && !contains(b, (Box){x0, y0, x0 + w, y0 + h})) {
        ok = rectangle(&outline, b.x0 - x0, b.y0 - y0, b.x1 - b.x0, b.y1 - b.y0) &&
             mark_coverage(seen, w, h, view_path(&outline), IDENTITY, false);
        for (size_t i = 0; i < area; ++i) seen[i] = ~seen[i];
    }
    while (ok && n) {
        const Draw *d = stack[--n];
        Matrix ctm = concat(m, d->ctm);
        if (!matrix_ok(ctm)) {
            ok = false;
            break;
        }
        memset(bits, 0, area * sizeof *bits);
        outline.n = 0;
        if (d->kind == STROKE)
            ok = stroke_outline(&outline, d->path, ctm, d->pen, .01) &&
                 mark_coverage(bits, w, h, view_path(&outline), IDENTITY, false);
        else ok = mark_coverage(bits, w, h, d->path, ctm, d->even);
        Color c = d->ink.color;
        Pixel src = times((Pixel){c.r, c.g, c.b, 1}, call->ink.alpha * d->ink.alpha);
        Blend mode = p->isolated ? call->ink.mode : d->ink.mode;
        for (int y = 0; ok && y < h; ++y) {
            const Byte *q = im->data + ((size_t)(y + y0) * im->w + x0) * 3;
            for (int x = 0; x < w; ++x, q += 3) {
                size_t i = (size_t)y * w + x;
                uint64_t visible = bits[i] & ~seen[i];
                if (!visible) continue;
                seen[i] |= visible;
                Pixel bg = {q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1};
                sum[i] = add(sum[i], times(over(bg, src, mode), __builtin_popcountll(visible) / 64.f));
            }
        }
    }
    for (int y = 0; ok && y < h; ++y) {
        Byte *q = im->data + ((size_t)(y + y0) * im->w + x0) * 3;
        for (int x = 0; x < w; ++x, q += 3) {
            Pixel s = sum[(size_t)y * w + x];
            q[0] = channel(s.r + q[0] / 255.f * (1 - s.a));
            q[1] = channel(s.g + q[1] / 255.f * (1 - s.a));
            q[2] = channel(s.b + q[2] / 255.f * (1 - s.a));
        }
    }
    clear_path(&outline);
    mem_free(sum);
    mem_free(bits);
    mem_free(seen);
    return ok;
}

typedef struct {
    double x, y;
    float weight;
} Tap;
enum { MAX_ACROSS = 6, MAX_TAPS = MAX_ACROSS * MAX_ACROSS };
typedef struct {
    Composite *layers;
    Frame *im;
    Byte *second;
    Box bounds;
    Soft mask;
    float alpha;
    Blend mode;
    int count, x0, x1, y0, samples;
    bool reduce, rotated, joint;
    Matrix to_group;
    Point radius;
    Tap taps[MAX_TAPS];
} Replay;

// A normal, isolated source is independent of both backdrops.
static inline void project_pixel(const Replay *r, Byte *q, Pixel p)
{
    float w = (1 - p.a) / 255;
    q[0] = channel(p.r + w * q[0]);
    q[1] = channel(p.g + w * q[1]);
    q[2] = channel(p.b + w * q[2]);
    if (r->second) {
        Byte *b = r->second + (q - r->im->data);
        b[0] = channel(p.r + w * b[0]);
        b[1] = channel(p.g + w * b[1]);
        b[2] = channel(p.b + w * b[2]);
    }
}

// A stack of transformed copies of one filtered group. The top level
// has no other consumers, so we can size its raster for area reduction
// without changing the resolution demanded of the smaller motifs.
// Conformal placements give a square footprint in each instance.
static bool reduction_size(Atlas *a, const Program *p, Matrix m, bool *joint)
{
    const Program *source = p->first->child;
    if (p->knockout || !p->first->next || !source->first) return false;
    for (const Draw *d = source->first; d; d = d->next)
        if (d->kind != FORM || !d->child->group || texture(a, d->child)->backdrop) return false;
    double min_side = INFINITY, max_side = 0;
    bool smooth = true;
    for (const Draw *d = p->first; d; d = d->next) {
        if (d->child != source || d->ink.pattern) return false;
        Matrix placement = concat(concat(m, d->ctm), source->matrix), inverse;
        if (!invert(placement, &inverse)) return false;
        Matrix t = concat(to_level(source->box, 1), inverse);
        double u = hypot(t.a, t.b), v = hypot(t.c, t.d);
        if (!(u > 0 && fabs(u - v) <= 1e-8 * u && fabs(t.a * t.c + t.b * t.d) <= 1e-8 * u * u)) return false;
        min_side = fmin(min_side, 1 / u);
        max_side = fmax(max_side, 1 / u);
        if (d->ink.mask) {
            Soft s;
            float k;
            if (!soft_load(&s, a->file, d->ink, m)) return false;
            if (constant_mask(&s, m, p->box, &k)) continue;
            if (s.half_power < 2) return false;
            // The norm of the gradient of r^n on the unit disc is
            // bounded by n. Only smooth interiors may use one opacity.
            double change = resolution(s.inverse, (Box){0, 0, 1, 1}) * (.5 * s.half_power) * fabs(s.gain);
            if (!(change <= s.gradient.dr / 64)) return false;
            if (change > s.gradient.dr / 128) smooth = false;
        }
    }
    Texture *t = texture(a, source);
    if (!t || !(min_side >= 32)) return false;
    if (a->projected) return true;
    if (max_side > 2048) return false;
    int side = 16 * (int)floor(min_side / 4);
    if (side > t->side) return false;
    if (!smooth || side < 3.5 * max_side) {
        // The range of sizes or opacity variation is too large to
        // collapse the layers independently. Keep the original texture
        // density and evaluate the stack jointly across the pixel.
        *joint = t->side >= 3.5 * max_side && t->side <= 5.5 * min_side;
        return false;
    }
    t->side = side;
    return true;
}

// Integrate a linearly reconstructed signal over a span of 3 to 4
// texels. Only the two end intervals have fractional lengths. The six
// weights are integrals of unit tents and sum to the span width.
static inline void tent_weights(float *w, float u, float width)
{
    float v = u + width - 3;
    w[0] = .5f * (1 - u) * (1 - u);
    w[1] = 1 - .5f * u * u;
    w[2] = 1;
    if (v < 1) {
        w[3] = 1 - .5f * (1 - v) * (1 - v);
        w[4] = .5f * v * v;
        w[5] = 0;
    } else {
        w[3] = 1;
        w[4] = 1 - .5f * (2 - v) * (2 - v);
        w[5] = .5f * (v - 1) * (v - 1);
    }
}

#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#include <immintrin.h>
#define MIN_PIXEL _mm_min_ps
#define MAX_PIXEL _mm_max_ps
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#include <arm_neon.h>
#define MIN_PIXEL vminq_f32
#define MAX_PIXEL vmaxq_f32
#endif

#ifndef MIN_PIXEL
static inline Pixel low_pixel(Pixel a, Pixel b)
{ return (Pixel){lesser(a.r, b.r), lesser(a.g, b.g), lesser(a.b, b.b), lesser(a.a, b.a)}; }

static inline Pixel high_pixel(Pixel a, Pixel b)
{ return (Pixel){greater(a.r, b.r), greater(a.g, b.g), greater(a.b, b.b), greater(a.a, b.a)}; }
#endif

static inline bool integrate_tents(const Pixel *src, int n, const float *wx, const float *wy, Pixel *pixel)
{
#ifdef MIN_PIXEL
    RGBA lo = vec(src), hi = lo, sum = {0};
    for (int j = 0; j < 6; ++j) {
        const Pixel *s = src + j * n;
        RGBA a = vec(s), b = vec(s + 1), c = vec(s + 2);
        RGBA d = vec(s + 3), e = vec(s + 4), f = vec(s + 5);
        lo = MIN_PIXEL(MIN_PIXEL(lo, MIN_PIXEL(a, b)), MIN_PIXEL(MIN_PIXEL(c, d), MIN_PIXEL(e, f)));
        hi = MAX_PIXEL(MAX_PIXEL(hi, MAX_PIXEL(a, b)), MAX_PIXEL(MAX_PIXEL(c, d), MAX_PIXEL(e, f)));
        RGBA row = ((((a * wx[0] + b * wx[1]) + c * wx[2]) + d * wx[3]) + e * wx[4]) + f * wx[5];
        sum += row * wy[j];
    }
    memcpy(pixel, &sum, sizeof sum);
    RGBA range = hi - lo;
    return range[0] <= .25f && range[1] <= .25f && range[2] <= .25f && range[3] <= .25f;
#else
    Pixel lo = *src, hi = *src, sum = {0};
    for (int j = 0; j < 6; ++j) {
        const Pixel *s = src + j * n;
        Pixel row = {0};
        for (int i = 0; i < 6; ++i) {
            lo = low_pixel(lo, s[i]);
            hi = high_pixel(hi, s[i]);
            row = add(row, times(s[i], wx[i]));
        }
        sum = add(sum, times(row, wy[j]));
    }
    *pixel = sum;
    return hi.a - lo.a <= .25f && hi.r - lo.r <= .25f && hi.g - lo.g <= .25f && hi.b - lo.b <= .25f;
#endif
}

// A square with the same centre and side in texture axes has the
// same moments through degree three as the rotated pixel. Use this
// separable approximation only on low-contrast, prefiltered interiors.
// Retain the joint subpixel evaluation for boundaries, steep changes
// and clipped pixels, where independently filtering can lose overlap.
static inline bool reduce_pixel(const Replay *r, int x, int y, Pixel *result)
{
    Pixel p = {0};
    for (int k = 0; k < r->count; ++k) {
        const Composite *c = r->layers + k;
        if (x < c->x0 || x >= c->x1 || y < c->y0 || y >= c->clip.y1) continue;
        Point q = map(c->sample, x + .5, y + .5);
        int n = c->src->side;
        if (q.x < -4 || q.y < -4 || q.x > n + 4 || q.y > n + 4) continue;
        if (!(q.x >= 4 && q.y >= 4 && q.x <= n - 4 && q.y <= n - 4) ||
            !contains(c->interior, (Box){x, y, x + 1, y + 1}))
            return false;
        if (c->mask.enabled && !axial(c->mask.space) &&
            !contains(c->mask.box, mapped_box(c->mask.space, (Box){x, y, x + 1, y + 1})))
            return false;
        double left = q.x - .5 * (1 + c->width), top = q.y - .5 * (1 + c->width);
        int i = (int)left, j = (int)top;
        const Pixel *src = c->src->data + j * n + i;
        float wx[6], wy[6];
        tent_weights(wx, (float)(left - i), (float)c->width);
        tent_weights(wy, (float)(top - j), (float)c->width);
        Pixel sum;
        if (!integrate_tents(src, n, wx, wy, &sum)) return false;
        float alpha = c->alpha * opacity(&c->mask, x + .5, y + .5);
        p = filtered_over(p, times(sum, alpha / (c->width * c->width)), c->mode);
    }
    *result = p;
    return true;
}

static void quadrature(Replay *r, bool compact)
{
    if (!compact) {
        // A degree-eleven Gauss rule resolves the extra high-frequency
        // content of several overlapping sources in one footprint.
        static const double abscissa[] = {.033765242898424, .169395306766868, .380690406958402,
                                          .619309593041598, .830604693233132, .966234757101576};
        static const double weight[] = {.085662246189585, .180380786524069, .233956967286346,
                                        .233956967286346, .180380786524069, .085662246189585};
        for (int j = 0; j < 6; ++j)
            for (int i = 0; i < 6; ++i)
                r->taps[r->samples++] = (Tap){abscissa[i], abscissa[j], (float)(weight[i] * weight[j])};
        return;
    }
    // Positive symmetric square rule of degree seven. Each orbit is
    // specified by one point on [-1,1]^2 and the total orbit weight.
    // Matching the six even moments through degree six determines the
    // three radii and weights. Quarter turns supply the other points.
    static const double orbit[][3] = {{.9258200997725514, 0, .2419753086419755},
                                      {.3805544332083153, .3805544332083153, .5205929166673942},
                                      {.8059797829185986, .8059797829185986, .2374317746906305}};
    for (int k = 0; k < 3; ++k) {
        double x = orbit[k][0], y = orbit[k][1];
        for (int i = 0; i < 4; ++i) {
            r->taps[r->samples++] = (Tap){.5 + .5 * x, .5 + .5 * y, (float)(.25 * orbit[k][2])};
            double tmp = x;
            x = -y;
            y = tmp;
        }
    }
}

// The final tent has phase-averaged second central moment 1/6. A
// quadratic with this moment at every phase subtracts 1/12 from the
// variance of the positive spline. It has small negative lobes, so
// use the positive tent at borders or outside the colour cone.
static inline Pixel prefiltered_at(const Composite *c, double x, double y)
{
    Point uv = map(c->sample, x, y);
    int n = c->src->side;
    if (!(uv.x >= 1 && uv.x < n - 1 && uv.y >= 1 && uv.y < n - 1)) return at(c, x, y);
    int i = (int)uv.x, j = (int)uv.y;
    Pixel p = spline(c->src->data + j * n + i, n, (float)(uv.x - i), (float)(uv.y - j), -1.f / 12);
    if (p.a < 0 || p.a > 1 || p.r < 0 || p.r > p.a || p.g < 0 || p.g > p.a || p.b < 0 || p.b > p.a) return at(c, x, y);
    return times(p, c->alpha * opacity(&c->mask, x, y));
}

// An isolated stack of independent subgroups need never be stored as
// another full-resolution image. Keep the samples for one output pixel
// live through the last blend, then integrate them against the paper or
// previously painted backdrop. This avoids an extra reconstruction step.
static bool replay_row(void *ctx, int job, int slot)
{
    (void)slot;
    const Replay *r = ctx;
    int y = job + r->y0;
    Byte *q = r->im->data + 3 * ((size_t)y * r->im->w + r->x0);
    double top = fmax(r->bounds.y0, y), dy = fmin(r->bounds.y1, y + 1.) - top;
    for (int x = r->x0; x < r->x1; ++x, q += 3) {
        bool edge = false;
        if (r->rotated) {
            Point uv = map(r->to_group, x + .5, y + .5);
            double u = fabs(uv.x - .5), v = fabs(uv.y - .5);
            if (u > .5 + r->radius.x || v > .5 + r->radius.y) continue;
            edge = u > .5 - r->radius.x || v > .5 - r->radius.y;
        }
        double left = fmax(r->bounds.x0, x), dx = fmin(r->bounds.x1, x + 1.) - left;
        Pixel reduced;
        if (r->reduce && !edge && dx == 1 && dy == 1 && reduce_pixel(r, x, y, &reduced)) {
            Pixel s = times(reduced, r->alpha);
            project_pixel(r, q, s);
            continue;
        }
        Pixel tile[MAX_TAPS] = {0};
        for (int k = 0; k < r->count; ++k) {
            const Composite *c = r->layers + k;
            if (x < c->x0 || x >= c->x1 || y < c->y0 || y >= c->clip.y1) continue;
            // The transformed source box can cover many pixels
            // outside a rotated stamp. Bound the complete pixel in
            // texel coordinates before evaluating the quadrature.
            // At a texture boundary sampling uses a tent, whose last
            // texel center has support half a texel beyond the box.
            // Enlarge by one millionth of a pixel for map rounding.
            Matrix m = c->sample;
            Point center = map(m, x + .5, y + .5);
            double ex = .500001 * (fabs(m.a) + fabs(m.c)) + 1;
            double ey = .500001 * (fabs(m.b) + fabs(m.d)) + 1;
            if (center.x < -ex || center.x > c->src->side + ex || center.y < -ey || center.y > c->src->side + ey)
                continue;
            for (int i = 0; i < r->samples; ++i) {
                double u = left + dx * r->taps[i].x, v = top + dy * r->taps[i].y;
                if (u >= c->clip.x0 && u < c->clip.x1 && v >= c->clip.y0 && v < c->clip.y1) {
                    if (r->joint) tile[i] = filtered_over(tile[i], prefiltered_at(c, u, v), c->mode);
                    else tile[i] = over(tile[i], at(c, u, v), c->mode);
                }
            }
        }
        // The invocation's opacity and mask act on the composite,
        // never on its constituent layers. Nonlinear outer modes must
        // see the sample colors before area averaging.
        if (r->mask.enabled || r->mode != NORMAL) {
            Pixel bg = {q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1};
            for (int i = 0; i < r->samples; ++i) {
                double u = left + dx * r->taps[i].x, v = top + dy * r->taps[i].y;
                Pixel s = times(tile[i], opacity(&r->mask, u, v));
                tile[i] = r->mode == NORMAL ? s : over(bg, s, r->mode);
            }
        }
        Pixel p = {0};
        for (int i = 0; i < r->samples; ++i) {
            if (edge) {
                Point uv = map(r->to_group, left + dx * r->taps[i].x, top + dy * r->taps[i].y);
                if (uv.x < 0 || uv.x >= 1 || uv.y < 0 || uv.y >= 1) continue;
            }
            p = add(p, times(tile[i], r->taps[i].weight));
        }
        p = times(p, r->alpha * (float)(dx * dy));
        project_pixel(r, q, p);
    }
    return true;
}

// In a hierarchy of shrinking copies, the smallest motifs can already
// fit inside one pixel before applying the outer placements. Carry an
// upper bound on the longest projected side down the shared chain.
// The row sums of M^T M bound its largest eigenvalue even with shear.
// This check never discards descendants or assumes their alpha is zero.
static bool motif_extent(const Program *p, double *size)
{
    while (p->group) {
        if (!p->first || p->first->kind != FORM) return false;
        const Program *child = p->first->child;
        Matrix cell;
        if (!invert(to_level(child->box, 1), &cell)) return false;
        double scale = 0;
        for (const Draw *d = p->first; d; d = d->next) {
            if (d->kind != FORM || d->child != child) return false;
            Matrix t = concat(concat(to_level(p->box, 1), d->ctm), concat(child->matrix, cell));
            if (!matrix_ok(t)) return false;
            double dot = fabs(t.a * t.c + t.b * t.d);
            scale = fmax(scale, fmax(t.a * t.a + t.b * t.b, t.c * t.c + t.d * t.d) + dot);
        }
        *size *= sqrt(scale);
        p = child;
    }
    return isfinite(*size);
}

static bool folds(Blend mode)
{
    return mode != NORMAL && mode != SCREEN && mode != MULTIPLY && mode != EXCLUSION;
}

// A two-level projection only stores the shared grandchild. The first
// filter integrates the smallest caller footprint over linear tents.
// A later quadratic reconstruction adds the variance difference for
// each actual size and keeps the fractional position of every copy.
enum { HALO = 5, ROWS = 48, RUN = 512, CALLS = 128 };
typedef struct {
    Matrix sample;
    Box bounds;
    Soft *mask;
    float alpha, variance;
    Blend mode;
    int first, end;
    bool tent;
} Instance;
typedef struct {
    Replay *replay;
    const Level *src;
    Level *blur;
    Level source;
    Batch batch;
    float weight[4];
    int count, used;
    bool fine;
    Instance parents[32], calls[CALLS];
} Projection;

static bool filter_rows(void *ctx, int job, int slot)
{
    (void)slot;
    Projection *f = ctx;
    int n = f->src->side, stride = f->blur->side;
    int start = job * ROWS, end = start + ROWS;
    if (end > stride) end = stride;
    Pixel *ring = mem_new((size_t)stride * (f->batch.cmd ? 8 : 7), sizeof *ring);
    if (!ring) return false;
    const float *w = f->weight;
    for (int y = start; y < end + 6; ++y) {
        int row = y - 3 - HALO;
        Pixel *line = ring + (y % 7) * stride;
        if ((unsigned)row >= (unsigned)n) memset(line, 0, (size_t)stride * sizeof *line);
        else {
            const Pixel *src;
            if (f->batch.cmd) {
                Pixel *line_src = ring + 7 * stride;
                memset(line_src, 0, (size_t)n * sizeof *line_src);
                for (int i = 0; i < f->batch.count; ++i) {
                    const Composite *c = f->batch.cmd + i;
                    if (row >= c->y0 && row < c->y1) filtered_row(c, line_src, row, false);
                }
                src = line_src;
            } else {
                src = f->src->data + row * n;
            }
            for (int x = 0; x < stride; ++x) {
                int i = x - HALO;
                Pixel p;
                if (i >= 3 && i < n - 3) {
                    p = times(src[i], w[0]);
                    for (int j = 1; j <= 3; ++j) p = add(p, times(add(src[i - j], src[i + j]), w[j]));
                } else {
                    p = (Pixel){0};
                    for (int j = -3; j <= 3; ++j)
                        if ((unsigned)(i + j) < (unsigned)n) p = add(p, times(src[i + j], w[abs(j)]));
                }
                line[x] = p;
            }
        }
        if (y < start + 6) continue;
        const Pixel *rows[7];
        for (int j = 0; j < 7; ++j) rows[j] = ring + ((y - 6 + j) % 7) * stride;
        Pixel *dst = f->blur->data + (y - 6) * stride;
        for (int x = 0; x < stride; ++x) {
            Pixel p = times(rows[3][x], w[0]);
            for (int j = 1; j <= 3; ++j) p = add(p, times(add(rows[3 - j][x], rows[3 + j][x]), w[j]));
            dst[x] = p;
        }
    }
    mem_free(ring);
    return true;
}

// The coverage of a half plane is the integral of a trapezoid, the
// projection of a unit square on the edge normal.
static inline double edge_share(double z, double dx, double dy)
{
    double a = fabs(dx), b = fabs(dy);
    if (a < b) {
        double t = a;
        a = b;
        b = t;
    }
    double v = z + .5 * (a + b);
    if (v <= 0) return 0;
    if (v >= a + b) return 1;
    if (v < b) return .5 * v * v / (a * b);
    if (v > a) return 1 - .5 * (a + b - v) * (a + b - v) / (a * b);
    return (v - .5 * b) / a;
}

static void stamp_row(const Level *l, const Instance *c, Pixel *dst, int start, int end, int y)
{
    if (y + 1 <= c->bounds.y0 || y >= c->bounds.y1) return;
    int begin = start;
    if (start < c->bounds.x0) start = (int)floor(c->bounds.x0);
    if (end > c->bounds.x1) end = (int)ceil(c->bounds.x1);
    if (start >= end) return;
    int n = l->side;
    Matrix m = c->sample;
    if (!row_interval(m, y, n - 2 * HALO, HALO, &start, &end)) return;
    Point p = map(m, start + .5, y + .5);
    double origin = c->tent ? HALO - .5 : HALO;
    uint64_t u = fixed(p.x + origin), v = fixed(p.y + origin);
    uint64_t du = fixed(m.a), dv = fixed(m.b);
    for (int x = start; x < end; ++x, u += du, v += dv) {
        unsigned i = u >> 32, j = v >> 32;
        if (i - 1 >= (unsigned)n - 2 || j - 1 >= (unsigned)n - 2) continue;
#if !defined(__aarch64__)
        // On Apple cores the extra coordinate walk and bounds tests
        // cost more than the three lookahead loads save.
        const int distance = 10;
        unsigned a = (u + du * distance) >> 32, b = (v + dv * distance) >> 32;
        if (a - 1 < (unsigned)n - 2 && b - 1 < (unsigned)n - 2) {
            const Pixel *q = l->data + b * n + a;
            __builtin_prefetch(q - n, 0, 1);
            __builtin_prefetch(q, 0, 1);
            __builtin_prefetch(q + n, 0, 1);
        }
#endif
        const Pixel *texel = l->data + j * n + i;
        Pixel s = c->tent ? bilinear(texel, n, fraction(u), fraction(v))
                          : spline(texel, n, fraction(u), fraction(v), c->variance);
        float k = c->alpha;
        if (c->mask) k *= opacity(c->mask, x + .5, y + .5);
        Pixel *pout = dst + (x - begin);
        *pout = pout->a ? filtered_over(*pout, times(s, k), c->mode) : times(s, k);
    }
}

// Scanline interval whose entire pixel squares lie inside one edge
// pair. Rounding inwards leaves the two boundary pixels for edge_share.
static inline void inner_axis(double slope, double value, double h, int *l, int *r)
{
    if (fabs(slope) < 1e-14 || h <= 0) {
        if (h <= 0 || fabs(value) + fabs(slope) * (*r) >= h) *r = *l;
        return;
    }
    double x = -value / slope, dx = h / fabs(slope);
    if (x - dx >= *r || x + dx <= *l) {
        *r = *l;
        return;
    }
    if (x - dx >= *l) *l = (int)floor(x - dx) + 1;
    if (x + dx < *r) *r = (int)floor(x + dx);
}

static void project_strip(const Projection *f, Pixel *result, int x0, int x1, int y)
{
    Pixel group[RUN];
    memset(result, 0, (size_t)(x1 - x0) * sizeof *result);
    for (int k = 0; k < f->count; ++k) {
        const Instance *parent = &f->parents[k];
        Box b = parent->bounds;
        if (y + 1 <= b.y0 || y >= b.y1 || x1 <= b.x0 || x0 >= b.x1) continue;
        int left = x0 < b.x0 ? (int)floor(b.x0) : x0;
        int end = x1 > b.x1 ? (int)ceil(b.x1) : x1;
        Matrix m = parent->sample;
        double rx = .5 * (fabs(m.a) + fabs(m.c)), ry = .5 * (fabs(m.b) + fabs(m.d));
        if (!row_interval(m, y, 1, fmax(rx, ry), &left, &end)) continue;
        memset(group, 0, (size_t)(end - left) * sizeof *group);
        for (int j = parent->first; j < parent->end; ++j) stamp_row(f->blur, f->calls + j, group, left, end, y);
        int il = left, ir = end;
        Point z = map(m, .5, y + .5);
        inner_axis(m.a, z.x - .5, .5 - rx, &il, &ir);
        inner_axis(m.b, z.y - .5, .5 - ry, &il, &ir);
        for (int x = left; x < end; ++x) {
            Pixel s = group[x - left];
            if (!s.a) continue;
            float alpha = parent->alpha;
            if (x < il || x >= ir) {
                Point p = map(m, x + .5, y + .5);
                double ax = .5 - fabs(p.x - .5), ay = .5 - fabs(p.y - .5);
                if (ax <= -rx || ay <= -ry) continue;
                if (ax < rx) alpha *= edge_share(ax, m.a, m.c);
                if (ay < ry) alpha *= edge_share(ay, m.b, m.d);
            }
            if (parent->mask) alpha *= opacity(parent->mask, x + .5, y + .5);
            Pixel *pout = result + (x - x0);
            *pout = pout->a ? filtered_over(*pout, times(s, alpha), parent->mode) : times(s, alpha);
        }
    }
}

static bool project_rows(void *ctx, int job, int slot)
{
    (void)slot;
    const Projection *f = ctx;
    const Replay *r = f->replay;
    int y = job + r->y0, step = f->fine ? 2 : 1;
    for (int x0 = r->x0; x0 < r->x1; x0 += RUN / step) {
        int x1 = x0 + RUN / step < r->x1 ? x0 + RUN / step : r->x1;
        Pixel row[2][RUN];
        for (int k = 0; k < step; ++k) project_strip(f, row[k], step * x0, step * x1, step * y + k);
        Byte *q = r->im->data + 3 * ((size_t)y * r->im->w + x0);
        for (int x = x0; x < x1; ++x, q += 3) {
            int i = step * (x - x0);
            Pixel s = row[0][i];
            if (f->fine) s = times(add(add(s, row[0][i + 1]), add(row[1][i], row[1][i + 1])), .25f);
            project_pixel(r, q, times(s, r->alpha));
        }
    }
    return true;
}

static bool instance(Atlas *a, Instance *c, const Draw *d, Matrix base, Box bounds, Box enclosing, int side)
{
    const Program *p = d->child;
    Matrix m = concat(concat(base, d->ctm), p->matrix), inverse;
    if (d->clip || d->ink.pattern || !invert(m, &inverse)) return false;
    *c = (Instance){.sample = concat(to_level(p->box, side), inverse), .alpha = d->ink.alpha, .mode = d->ink.mode};
    Matrix t = c->sample;
    if (!matrix_ok(t) || fabs(t.e) > 1e8 || fabs(t.f) > 1e8) return false;
    Box b = mapped_box(m, p->box);
    double pad = side > 1 ? 2 : 0;
    c->bounds = intersect(bounds, (Box){b.x0 - pad, b.y0 - pad, b.x1 + pad, b.y1 + pad});
    if (d->ink.mask) {
        Soft *s = take(&a->arena, 1, sizeof *s);
        float k;
        if (!s || !soft_load(s, a->file, d->ink, base)) return false;
        if (constant_mask(s, base, enclosing, &k)) {
            c->alpha *= k;
            return true;
        }
        if (s->half_power < 2) return false;
        double change = resolution(s->inverse, (Box){0, 0, 1, 1}) * s->half_power * fabs(s->gain);
        if (!(change <= s->gradient.dr / 64)) return false;
        // A mask BBox cutting the interior would introduce a step.
        // Compare in unit mask coordinates, allowing roundoff when the
        // mask and parent have coincident edges.
        Matrix unit = concat(to_level(s->box, 1), concat(s->space, base));
        if (!matrix_ok(unit) || !contains((Box){-1e-12, -1e-12, 1 + 1e-12, 1 + 1e-12}, mapped_box(unit, enclosing)))
            return false;
        c->mask = s;
    }
    return true;
}

// A single-use group whose marks all use the tent kernel can feed
// the horizontal filter directly. Its rows have no cross-row state.
static bool filter_batch(Atlas *a, Projection *f, const Texture *t)
{
    const Program *p = t->source;
    int n = t->side;
    int capacity = batch_size(a, t);
    if (!capacity) return false;
    f->source = (Level){.side = n};
    Batch b = {.dst = &f->source, .capacity = capacity};
    b.cmd = take(&a->arena, capacity, sizeof *b.cmd);
    if (!b.cmd) return false;
    Matrix m = to_level(p->box, n);
    if (!matrix_ok(m)) return false;
    for (const Draw *d = p->first; d; d = d->next)
        if (d->clip || !compose(a, NULL, &f->source, d, m, (Box){0, 0, n, n}, 3, NULL, &b)) return false;
    for (int i = 0; i < b.count; ++i)
        if (b.cmd[i].kernel != TENT_FILTER) return false;
    f->batch = b;
    f->src = &f->source;
    return true;
}

// Move a caller, its clip and mask together to a half-pixel grid.
static void half_grid(Instance *c)
{
    const Matrix unit = {.5, 0, 0, .5, 0, 0};
    c->sample = concat(c->sample, unit);
    // Halving both footprints quarters their variance difference.
    // The tent contributes 1/6 on average. Only switch to a quadratic
    // spline once it can supply the full 1/4 with positive weights.
    c->variance = .25f * c->variance - 1.f / 12;
    c->tent = c->variance <= 0;
    c->bounds = mapped_box((Matrix){2, 0, 0, 2, 0, 0}, c->bounds);
    if (c->mask) {
        c->mask->space = concat(c->mask->space, unit);
        c->mask->inverse = concat(c->mask->inverse, unit);
    }
}

static bool two_levels(Atlas *a, Projection *f, const Program *p, Matrix m, Box clip)
{
    const Program *child = p->first->child;
    const Program *source = child->first->child;
    Texture *t = texture(a, source);
    if (!t || child->knockout || !child->first->next || t->backdrop || !source->group) return false;
    int n = t->side;
    if (n > 3072 || n < 32) return false;
    double small = INFINITY, large = 0;
    int64_t work = 0;
    for (const Draw *d = p->first; d; d = d->next) {
        Instance *parent = f->parents + f->count++;
        if (!instance(a, parent, d, m, clip, p->box, 1)) return false;
        if (!nonempty(parent->bounds)) {
            --f->count;
            continue;
        }
        parent->first = f->used;
        Matrix base = concat(concat(m, d->ctm), child->matrix);
        for (const Draw *e = child->first; e; e = e->next) {
            if (e->child != source || f->used >= CALLS) return false;
            Instance *c = f->calls + f->used++;
            if (!instance(a, c, e, base, parent->bounds, child->box, n)) return false;
            if (!nonempty(c->bounds)) {
                --f->used;
                continue;
            }
            work += (int64_t)(ceil(c->bounds.x1) - floor(c->bounds.x0)) *
                    (int64_t)(ceil(c->bounds.y1) - floor(c->bounds.y0));
            Matrix z = c->sample;
            double width = hypot(z.a, z.b);
            if (!(width >= (a->projected ? .25 : 3.5) && width <= 5.5 && fabs(hypot(z.c, z.d) - width) < 1e-7 &&
                  fabs(z.a * z.c + z.b * z.d) < 1e-6))
                return false;
            small = fmin(small, width);
            large = fmax(large, width);
        }
        parent->end = f->used;
    }
    double motif = n / small;
    // The projected pass visits each covered pixel once. Admit the
    // same tiny motifs at larger zoom only while the shared image
    // still has at most four texels across a motif.
    if (!f->used || work > (a->projected ? a->budget : a->budget / 12) || small > 5 ||
        large * large - small * small > 6 || !motif_extent(source, &motif) ||
        (a->projected ? motif * small > 4 : motif > 1))
        return false;
    // Four texels per projected pixel suffice for this low-pass filter.
    // Round up to a multiple of eight strides, so three dyadic steps
    // need no extra resampling for stride padding. Only shrink existing
    // allocations, and stop at a scale mismatch of half a texel.
    int side = 128 * (int)ceil((n / small) / 32);
    if (a->projected && side > n && n >= 128) side = n & ~127;
    if (side <= n) {
        double ratio = side / t->demand;
        int depth = 2;
        for (Texture *g = t; g && g->source->group && side >= 80 && !(side & 15); g = g->next, side /= 2) {
            if (side > g->side || fabs(g->demand * ratio - side) > .5) break;
            g->side = side;
            a->aligned = depth++;
        }
        small *= (double)t->side / n;
    }
    for (int i = 0; i < f->used; ++i) {
        Instance *c = f->calls + i;
        if (t->side != n) {
            double k = (double)t->side / n;
            Matrix m1 = {k, 0, 0, k, 0, 0};
            c->sample = concat(m1, c->sample);
        }
        double w = hypot(c->sample.a, c->sample.b);
        c->variance = (float)((w * w - small * small) / 12);
    }
    if (!filter_batch(a, f, t)) {
        Texture *tex = build_texture(a, source, 3, IDENTITY, NULL);
        if (!tex || !tex->layers) return false;
        f->src = tex->layers->level;
    }
    f->blur = level_alloc(a, t->side + 2 * HALO, false, false);
    if (!f->blur) return false;
    // Strong edges need less additional smoothing. Two tent filters
    // contribute 1/6 each in source coordinates, and the final spline
    // contributes 1/4. Subtract their combined variance (7/12) from
    // the box variance, retaining a positive kernel. Smooth textures
    // can keep the full antialiasing support.
    bool sharp = !f->batch.cmd && high_contrast(f->src);
    for (int i = 0; !sharp && i < f->batch.count; ++i) {
        const Level *src = f->batch.cmd[i].src;
        int j = 0;
        while (j < i && f->batch.cmd[j].src != src) ++j;
        if (i == j) sharp = high_contrast(src);
    }
    // Two smooth fields may cross inside a pixel. If their blend
    // folds at the crossing, filter and blend the four quarters
    // separately. Only two short scanlines survive until averaging.
    bool fold = false;
    for (int i = 0; i < f->count; ++i) fold |= folds(f->parents[i].mode);
    for (int i = 0; i < f->used; ++i) fold |= folds(f->calls[i].mode);
    if (fold && !sharp && !a->projected && small >= 4 - 1e-7 && work <= a->budget / 32 &&
        f->replay->im->w < INT_MAX / 2 && f->replay->im->h < INT_MAX / 2) {
        f->fine = true;
        for (int i = 0; i < f->count; ++i) half_grid(f->parents + i);
        for (int i = 0; i < f->used; ++i) half_grid(f->calls + i);
        small *= .5;
    }
    if (sharp && small > 2) small = sqrt(fmax(4, small * small - 7));
    // Integrated tent weights over spans of two to five texels.
    double edge = fmax(0, .5 * small - 2);
    f->weight[0] = f->weight[1] = (float)(1 / small);
    f->weight[3] = (float)(.5 * edge * edge / small);
    f->weight[2] = (float)(.5 - 1.5 / small) - f->weight[3];
    if (small < 2) {
        // The entire interval lies in the central tent. Each
        // neighbouring tent covers a triangle of area width^2/8.
        f->weight[0] = (float)(1 - small * .25);
        f->weight[1] = (float)(small * .125);
        f->weight[2] = 0;
    } else if (small < 4) {
        double d = 2 - .5 * small;
        f->weight[1] -= (float)(.5 * d * d / small);
        f->weight[2] += (float)(.5 * d * d / small);
    }
    return parallel(file_pool(a->file), (f->blur->side + ROWS - 1) / ROWS, filter_rows, f);
}

// A block is marked whenever it or a neighbour has coverage.
// One whole block of padding covers the rotated pixel and
// the tent support. Test the actual footprint before using the index.
enum { BLOCK = 4 };
static void index_coverage(Atlas *a, Level *l)
{
    int n = l->side, stride = (n + BLOCK - 1) / BLOCK;
    // Near step edges the mean of a product is not the product of
    // the means. Preserve the relative phase of overlapping callers
    // through the last blend when a single texel can change a channel
    // by more than half its range. Include the transparent exterior.
    if (!a->joint_edges) a->joint_edges = steep(l, .5f);
    for (int x = 0; x < n && !a->joint_edges; ++x)
        if (l->data[x].a > .5f || l->data[n * (n - 1) + x].a > .5f || l->data[x * n].a > .5f ||
            l->data[x * n + n - 1].a > .5f)
            a->joint_edges = true;
    Byte *active = take(&a->arena, (size_t)stride * stride, 1);
    if (!active) return;
    memset(active, 0, (size_t)stride * stride);
    for (int j = 0; j < stride; ++j)
        for (int i = 0; i < stride; ++i) {
            bool hit = false;
            for (int y = j * BLOCK; !hit && y < (j + 1) * BLOCK && y < n; ++y) {
                const Pixel *p = l->data + y * n;
                for (int x = i * BLOCK; x < (i + 1) * BLOCK && x < n; ++x)
                    if (p[x].a) {
                        hit = true;
                        break;
                    }
            }
            if (!hit) continue;
            for (int y = j - 1; y <= j + 1; ++y)
                for (int x = i - 1; x <= i + 1; ++x)
                    if ((unsigned)x < (unsigned)stride && (unsigned)y < (unsigned)stride) active[y * stride + x] = 1;
        }
    l->active = active;
}

// A rotated stack of resolved, isolated copies needs joint integration
// through the last blend. The finest shared image already carries all the
// detail. Project each of its callers onto the same footprint and retain
// only one short row of samples. This avoids a full-size, one-use raster
// and a further bilinear interpolation before the page reduction.
enum { JOINT_TAPS = 12, GRID = 2, ACROSS = 4, STRIP = 48 * ACROSS * ACROSS };
typedef struct {
    Instance call;
    uint64_t du[MAX_TAPS], dv[MAX_TAPS];
    const Level *src;
    float moment;
} Placement;
typedef struct {
    Placement layers[32];
    int count;
    Replay replay;
} Resolved;

// A box of width w in texels has variance w*w/12 on either axis.
// The preceding reconstruction has already supplied 1/6 on average.
// Approximate the residual with a separable cubic integral.
// Clamping its variance b/3 to [1/3,1] keeps all weights
// nonnegative, so even translucent edges stay premultiplied.
static inline Pixel footprint_color(const Level *src, uint64_t tx, uint64_t ty, float b)
{
    int n = src->side;
    unsigned i = tx >> 32, j = ty >> 32;
    float x[4], y[4];
    cubic_weights(x, fraction(tx), b);
    cubic_weights(y, fraction(ty), b);
    if (n >= 4 && i - 1 < (unsigned)n - 3 && j - 1 < (unsigned)n - 3) return gather(src->data + j * n + i, n, x, y);
    // The part of the footprint beyond the form is transparent.
    Pixel z = {0};
    for (unsigned r = 0; r < 4; ++r)
        if (j + r - 1 < (unsigned)n)
            for (unsigned c = 0; c < 4; ++c)
                if (i + c - 1 < (unsigned)n) z = add(z, times(src->data[(j + r - 1) * n + (i + c - 1)], y[r] * x[c]));
    return z;
}

static void place_strip(const Placement *b, Pixel *out, int x0, int x1, int y, int taps)
{
    const Level *src = b->src;
    if (!src) return;
    const Instance *c = &b->call;
    int start = x0, end = x1, n = src->side;
    Matrix m = c->sample;
    // Include the furthest rotated corner and a half-texel tent border.
    double extra = taps == 1 ? 2 : .5 * (1 + fmax(fabs(m.a) + fabs(m.c), fabs(m.b) + fabs(m.d)));
    if (!row_interval(m, y, n, extra, &start, &end)) return;
    Point p = map(m, start + .5, y + .5);
    uint64_t u = fixed(p.x), v = fixed(p.y), du = fixed(m.a), dv = fixed(m.b);
    const Byte *active = extra < BLOCK ? src->active : NULL;
    int stride = (n + BLOCK - 1) / BLOCK;
    Pixel *dst = out + taps * (start - x0);
    for (int x = start; x < end; ++x, u += du, v += dv, dst += taps) {
        if (active) {
            unsigned i = u >> 32, j = v >> 32;
            if (i < (unsigned)n && j < (unsigned)n && !active[(j / BLOCK) * stride + i / BLOCK]) continue;
        }
        float k = c->alpha;
        if (c->mask) k *= opacity(c->mask, x + .5, y + .5);
        if (taps == 1 && b->moment > 0) {
            Pixel z = footprint_color(src, u - 0x80000000u, v - 0x80000000u, b->moment);
            if (z.a) {
                z = times(z, k);
                *dst = dst->a ? filtered_over(*dst, z, c->mode) : z;
            }
            continue;
        }
        for (int i = 0; i < taps; ++i) {
            uint64_t tx = u + b->du[i], ty = v + b->dv[i];
            unsigned ix = tx >> 32, iy = ty >> 32;
            Pixel s;
            if (ix < (unsigned)n - 1 && iy < (unsigned)n - 1) {
                const Pixel *q = src->data + n * iy + ix;
                s = bilinear(q, n, fraction(tx), fraction(ty));
            } else {
                if (ix + 1 > (unsigned)n || iy + 1 > (unsigned)n) continue;
                s = sample(src, .5 + (int64_t)tx * 0x1p-32, .5 + (int64_t)ty * 0x1p-32, -1);
            }
            if (s.a) dst[i] = filtered_over(dst[i], times(s, k), c->mode);
        }
    }
}

// An independent group can be cached on its own. Its overlay with
// another placement cannot. Keep the samples of overlapping placements
// together through source-over, before averaging into an opaque frame.
typedef struct {
    Resolved *items;
    int count, x0, x1, y0, y1;
} Stack;

static bool stack_row(void *ctx, int job, int slot)
{
    (void)slot;
    const Stack *s = ctx;
    int y = job + s->y0;
    const Replay *first = &s->items->replay;
    Frame *im = first->im;
    Pixel dst[STRIP], tmp[STRIP];
    int taps = first->samples;
    bool single = s->count == 1;
    // The sample storage is shared by all kernel sizes. With fewer
    // taps, span more pixels before restarting the projected walks.
    int width = STRIP / taps;
    for (int left = s->x0; left < s->x1; left += width) {
        int end = left + width < s->x1 ? left + width : s->x1;
        memset(dst, 0, (size_t)(end - left) * taps * sizeof(Pixel));
        for (int i = 0; i < s->count; ++i) {
            const Resolved *f = s->items + i;
            const Replay *r = &f->replay;
            if (y < r->y0 || y >= r->bounds.y1 || r->x0 >= end || r->x1 <= left) continue;
            int lo = r->x0 > left ? r->x0 : left, hi = r->x1 < end ? r->x1 : end;
            Matrix m = r->to_group;
            double rx = r->radius.x, ry = r->radius.y;
            if (!row_interval(m, y, 1, fmax(rx, ry), &lo, &hi)) continue;
            Pixel *buf = single ? dst + taps * (lo - left) : tmp;
            if (!single) memset(buf, 0, (size_t)(hi - lo) * taps * sizeof(Pixel));
            for (int k = 0; k < f->count; ++k) place_strip(f->layers + k, buf, lo, hi, y, taps);
            int il = lo, ir = hi;
            Point z = map(m, .5, y + .5);
            inner_axis(m.a, z.x - .5, .5 - rx, &il, &ir);
            inner_axis(m.b, z.y - .5, .5 - ry, &il, &ir);
            for (int x = lo; x < hi; ++x) {
                Pixel *q = dst + taps * (x - left);
                Pixel *src = buf + taps * (x - lo);
                if ((x < il || x >= ir) && taps == 1) {
                    Point uv = map(m, x + .5, y + .5);
                    float k = (float)(edge_share(.5 - fabs(uv.x - .5), m.a, m.c) *
                                      edge_share(.5 - fabs(uv.y - .5), m.b, m.d));
                    *src = times(*src, k);
                } else if (x < il || x >= ir) {
                    for (int j = 0; j < taps; ++j) {
                        Point uv = map(m, x + r->taps[j].x, y + r->taps[j].y);
                        if (uv.x < 0 || uv.x >= 1 || uv.y < 0 || uv.y >= 1) src[j] = (Pixel){0};
                    }
                }
                if (single) continue;
                for (int k = 0; k < taps; ++k) {
                    Pixel t = times(src[k], r->alpha);
                    q[k] = add(t, times(q[k], 1 - t.a));
                }
            }
        }
        Byte *q = im->data + 3 * ((size_t)y * im->w + left);
        for (int k = 0; k < end - left; ++k, q += 3) {
            Pixel t = {0};
            for (int j = 0; j < taps; ++j) t = add(t, times(dst[k * taps + j], first->taps[j].weight));
            if (single) t = times(t, first->alpha);
            if (!t.a) continue;
            project_pixel(first, q, t);
        }
    }
    return true;
}

static void tap_grid(Replay *r, int n)
{
    r->samples = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) r->taps[r->samples++] = (Tap){(i + .5) / n, (j + .5) / n, 1.f / (n * n)};
}

static bool resolved_stack(Atlas *a, Resolved *f, const Placed *op, Matrix m, Box clip, bool many)
{
    const Program *p = op->draw->child;
    Matrix uv;
    if (p->knockout || texture(a, p)->backdrop || op->draw->ink.mode != NORMAL || op->draw->ink.mask ||
        op->draw->ink.pattern || !invert(m, &uv) || clip.x0 != floor(clip.x0) || clip.y0 != floor(clip.y0) ||
        clip.x1 != floor(clip.x1) || clip.y1 != floor(clip.y1))
        return false;
    uv = concat(to_level(p->box, 1), uv);
    if (!matrix_ok(uv)) return false;
    clip = intersect(clip, mapped_box(m, p->box));
    if (!nonempty(clip)) return false;
    Replay *r = &f->replay;
    r->to_group = uv;
    r->radius = (Point){.5 * (fabs(uv.a) + fabs(uv.c)), .5 * (fabs(uv.b) + fabs(uv.d))};
    r->x0 = (int)floor(clip.x0);
    r->x1 = (int)ceil(clip.x1);
    r->y0 = (int)floor(clip.y0);
    r->bounds = clip;
    r->alpha = op->draw->ink.alpha;
    if (many) tap_grid(r, GRID);
    else if (a->projected) {
        // With magnification the surface covers more pixels, but a
        // pixel contains fewer source texels. Integrate with at most
        // two source spacings per subdivision.
        int n = a->density <= 1.5 ? 1 : a->density <= 3 ? 2 : ACROSS;
        tap_grid(r, n);
    } else {
        quadrature(r, true);
        if (r->samples != JOINT_TAPS) return false;
    }
    bool groups = false;
    int64_t work = 0;
    for (const Draw *e = p->first; e; e = e->next) {
        if (f->count == 32) return false;
        Placement *b = f->layers + f->count++;
        if (e->kind != FORM) {
            if (many || e->ink.pattern || e->ink.mask) return false;
            // A local mark still uses its clipped raster on the projected
            // grid. Bound its replay by the group clip until we know the
            // exact raster window in local_placement.
            work += (int64_t)(r->x1 - r->x0) * ((int)ceil(clip.y1) - r->y0);
            continue;
        }
        Texture *t = texture(a, e->child);
        if (!t || !e->child->group || t->backdrop || !instance(a, &b->call, e, m, clip, p->box, t->side)) return false;
        groups = true;
        Matrix z = b->call.sample;
        double w = hypot(z.a, z.b);
        Box area = b->call.bounds;
        if (nonempty(area))
            work += (int64_t)(ceil(area.x1) - floor(area.x0)) * (int64_t)(ceil(area.y1) - floor(area.y0));
        // A source used at several scales may have a finer grid than
        // this placement needs. Keep at most two texels per sample.
        if (!many && a->halves && w > 2 * sqrt(r->samples) && w <= 2 * MAX_ACROSS)
            tap_grid(r, (int)ceil(.5 * w));
        if (!(w >= (many           ? 2
                    : a->projected ? .25
                                   : 4) &&
              w <= (many           ? 64
                    : a->projected ? 2 * sqrt(r->samples)
                                   : 6.5) &&
              fabs(hypot(z.c, z.d) - w) < 1e-7 && fabs(z.a * z.c + z.b * z.d) < 1e-6))
            return false;
    }
    if (a->projected) return groups && work * r->samples <= a->budget;
    return groups && (int64_t)(r->x1 - r->x0) * ((int)ceil(clip.y1) - r->y0) * f->count * r->samples <= a->budget / 2;
}

// Local marks and reusable groups can share the same integration grid.
// Keep each mark in its own clipped window, limiting total storage to
// the single root plane replaced by the streaming projection.
static bool local_placement(Atlas *a, Placement *b, const Draw *d, Matrix m, int64_t *space)
{
    const Program *p = a->cache->source;
    int side = a->cache->side;
    Matrix base = to_level(p->box, side);
    MarkJob job = {.draw = d};
    Raster *r = &job.raster;
    bool ok = component(a->file, d, r, side, side, base, p->box, &a->budget);
    if (ok && r->w) {
        int n = r->w > r->h ? r->w : r->h;
        job.x0 = r->x;
        job.y0 = r->y;
        Matrix inverse;
        ok = (*space -= (int64_t)n * n) >= 0 && invert(m, &inverse);
        if (ok) {
            base.e -= r->x;
            base.f -= r->y;
            b->call = (Instance){.sample = concat(base, inverse), .mode = d->ink.mode, .alpha = d->ink.alpha};
            Matrix z = b->call.sample;
            job.dst = level_alloc(a, n, true, false);
            b->src = job.dst;
            ok = job.dst && matrix_ok(z) && fabs(z.e) < 1e8 && fabs(z.f) < 1e8 &&
                 fabs(z.a) + fabs(z.b) + fabs(z.c) + fabs(z.d) < 32 && paint_rows(&job, a->file);
        }
    }
    raster_drop(r);
    return ok;
}

// After several tent reconstructions a sharp detail carries extra
// variance. Compensate with a five-point stencil. A weight of 1/12
// removes one tent's variance of 1/6 texel squared per axis. Restrict
// the result to the premultiplied color cone.
static void restore_detail(Level *l, float k)
{
    int n = l->side;
    Pixel *rows = mem_new((size_t)n * 2, sizeof *rows);
    if (!rows) return;
    memcpy(rows, l->data, (size_t)n * sizeof *rows);
    for (int j = 1; j < n - 1; ++j) {
        Pixel *row = l->data + j * n, *p = rows + (j & 1) * n, *q = rows + (!(j & 1)) * n;
        memcpy(p, row, (size_t)n * sizeof *row);
        for (int i = 1; i < n - 1; ++i) {
            Pixel t = add(add(p[i - 1], p[i + 1]), add(q[i], row[i + n]));
            Pixel z = add(times(p[i], 1 + 4 * k), times(t, -k));
            z.a = lesser(1, greater(0, z.a));
            z.r = lesser(z.a, greater(0, z.r));
            z.g = lesser(z.a, greater(0, z.g));
            z.b = lesser(z.a, greater(0, z.b));
            row[i] = z;
        }
    }
    mem_free(rows);
}

static bool prepare_resolved(Atlas *a, Resolved *f, const Program *p, Matrix m, bool many)
{
    // When every vector leaf can already supply a full mip reduction
    // with room for both endpoints of a tent, its input has been box
    // filtered. Halve the area budget of the intermediate images, leaving
    // the vector coverage resolution and the final footprint unchanged.
    bool filtered = !many && !a->projected, tiny = false;
    for (Texture *t = a->cache; t; t = t->next) {
        if (!t->source->group && t->demand + 1 > t->side * .5) filtered = false;
        if (!t->source->group && t->demand + 1 <= t->side * .25) tiny = true;
    }
    if (filtered) {
        a->density = tiny ? (10. / 3) : a->density * sqrt(.5);
        if (!fit_atlas(a, resolution(m, p->box))) return false;
    }
    int64_t space = (int64_t)a->cache->side * a->cache->side;
    Replay *r = &f->replay;
    const Draw *e = p->first;
    for (int k = 0; k < f->count; ++k, e = e->next) {
        Placement *b = f->layers + k;
        if (e->kind == FORM) {
            Texture *t = build_texture(a, e->child, 2, IDENTITY, NULL);
            if (!t || !t->layers || t->layers->next) return false;
            b->src = t->layers->level;
            if (many) {
                // Pick the coarsest level with at least two samples
                // across the projected pixel. One table is shared
                // even if callers disagree about the desired level.
                Matrix z = b->call.sample;
                double w = hypot(z.a, z.b);
                Level *l = choose(a, t->layers->level, 2 * t->side / w);
                if (!l || l->side < 2 || w * l->side / t->side > 4) return false;
                double ratio = (double)l->side / t->side;
                w *= ratio;
                b->moment = (float)fmin(3, fmax(1, (w * w - 2) * .25));
                b->src = l;
                b->call.sample = concat((Matrix){ratio, 0, 0, ratio, 0, 0}, z);
                if (!l->active) index_coverage(a, l);
            }
            if (filtered) {
                Matrix inverse;
                if (!invert(concat(concat(m, e->ctm), e->child->matrix), &inverse)) return false;
                b->call.sample = concat(to_level(e->child->box, t->side), inverse);
            }
        } else if (!local_placement(a, b, e, m, &space)) return false;
        if (!b->src) continue;
        Matrix z = b->call.sample;
        if (!matrix_ok(z) || fabs(z.e) > 1e8 || fabs(z.f) > 1e8) return false;
        // One 32.32 walk per row, with the same offsets at every pixel.
        for (int i = 0; i < r->samples; ++i) {
            double x = r->taps[i].x - .5, y = r->taps[i].y - .5;
            b->du[i] = fixed(z.a * x + z.c * y - .5);
            b->dv[i] = fixed(z.b * x + z.d * y - .5);
        }
    }
    if (filtered && tiny) {
        // Only adjust the last, fully built shared image. A projection
        // does not mutate any input while a sibling is being rendered.
        Texture *t = a->cache->next;
        if (t && t->complete && t->source->group && !t->shape && t->layers && high_contrast(t->layers->level))
            restore_detail(t->layers->level, .25f);
    }
    return true;
}

// Share each inner group at the finest required resolution. Keep
// transforms of the outer groups separate, including their clip boxes.
// A sharp stack shares a subpixel grid among all the callers. Smooth
// stacks can integrate a projected pixel in a single lookup.
static bool paint_stack(Atlas *a, Frame *im, const Placed *ops, int count)
{
    const Placed *visible[64];
    if (count > 64) return false;
    Stack s = {.x0 = im->w, .y0 = im->h};
    s.items = take(&a->arena, count, sizeof *s.items);
    if (!s.items) return false;
    int64_t work = 0;
    for (int i = 0; i < count; ++i) {
        const Placed *op = ops + i;
        const Program *p = op->draw->child;
        Matrix m = concat(op->ctm, p->matrix);
        Box b = intersect(op->bounds, (Box){0, 0, im->w, im->h});
        if (!nonempty(intersect(mapped_box(m, p->box), b))) continue;
        visible[s.count] = op;
        Resolved *f = s.items + s.count++;
        *f = (Resolved){.replay = {.im = im}};
        if (!resolved_stack(a, f, op, m, b, true)) return false;
        Replay *r = &f->replay;
        if (r->x0 < s.x0) s.x0 = r->x0;
        if (r->x1 > s.x1) s.x1 = r->x1;
        if (r->y0 < s.y0) s.y0 = r->y0;
        if (r->bounds.y1 > s.y1) s.y1 = (int)ceil(r->bounds.y1);
        for (int k = 0; k < f->count; ++k) {
            Box area = f->layers[k].call.bounds;
            if (!nonempty(area)) continue;
            work += (int64_t)(ceil(area.x1) - floor(area.x0)) * (int64_t)(ceil(area.y1) - floor(area.y0)) * r->samples;
            if (work > a->budget / 2) return false;
        }
    }
    if (!s.count) return true;
    if ((int64_t)(s.x1 - s.x0) * (s.y1 - s.y0) * s.count > (1 << 26)) return false;
    // A late unsupported mask or mode should cost no raster allocations.
    for (int i = 0; i < s.count; ++i) {
        const Placed *op = visible[i];
        const Program *p = op->draw->child;
        if (!prepare_resolved(a, s.items + i, p, concat(op->ctm, p->matrix), true)) return false;
    }
    if (!a->joint_edges) {
        for (int i = 0; i < s.count; ++i) {
            Replay *r = &s.items[i].replay;
            r->samples = 1;
            r->taps[0] = (Tap){.5, .5, 1};
        }
    }
    return parallel(file_pool(a->file), s.y1 - s.y0, stack_row, &s);
}

// Taking an average through a fold such as Difference loses contrast.
// Test the actual shading in its local coordinate system and keep a
// separate grid for the nonlinear blends when the leaf is unresolved.
static bool folded_field(Atlas *a)
{
    bool fold = false;
    for (Texture *t = a->cache; t; t = t->next) {
        if (t->shape) return false;
        for (const Draw *e = t->source->first; e; e = e->next)
            if (folds(e->ink.mode)) fold = true;
    }
    if (!fold) return false;
    for (Texture *t = a->cache; t; t = t->next) {
        const Program *p = t->source;
        if (p->group) continue;
        for (const Draw *d = p->first; d; d = d->next) {
            if (d->kind != SHADING || get(a->file, d->resource, "ShadingType").num != 1) continue;
            Stencil s = {0};
            Matrix m = concat(to_level(p->box, t->side), d->ctm);
            double slope = 0;
            bool known = invert(m, &s.inverse) && shader_load(&s.shader, a->file, d->resource) &&
                         smooth_shader(a->file, d->resource, &s, &slope);
            shader_drop(&s.shader);
            if (known && slope >= .125 && t->demand + 1 > t->side * .25) return true;
        }
    }
    return false;
}

// The root has a single reader. Blend the projected commands at common
// subpixel positions and integrate just once. A failed low-pass attempt
// may have populated the old cache at a different resolution.
static bool joint_projection(Atlas *a, Frame *im, Byte *second, const Placed *op, Matrix m)
{
    const Program *p = op->draw->child;
    Box clip;
    if (!a->shared || a->cache->backdrop || p->knockout || !rectangular_clip(op, &clip)) return false;
    double size = resolution(m, p->box);
    Atlas stack = {.file = a->file, .budget = a->budget, .resolved = true, .density = 5};
    if (size * stack.density > PROJECTION_SIDE) {
        stack.density = PROJECTION_SIDE / size;
        stack.projected = true;
    }
    Resolved f = {.replay = {.im = im, .second = second}};
    bool ok = order(&stack, p, 0) && fit_atlas(&stack, size);
    if (ok && folded_field(&stack)) {
        // At least four samples across where the blend depends on the
        // grid, on surfaces reduced by exact halves to their placed size.
        stack.projected = stack.halves = true;
        stack.density = fmin(exp2(ceil(log2(ACROSS * size))), PROJECTION_SIDE) / size;
        ok = fit_atlas(&stack, size);
    }
    ok = ok && resolved_stack(&stack, &f, op, m, clip, false) && prepare_resolved(&stack, &f, p, m, false);
    if (ok) {
        Stack s = {.items = &f,
                   .count = 1,
                   .x0 = f.replay.x0,
                   .x1 = f.replay.x1,
                   .y0 = f.replay.y0,
                   .y1 = (int)ceil(f.replay.bounds.y1)};
        ok = parallel(file_pool(a->file), s.y1 - s.y0, stack_row, &s);
    }
    release_levels(&stack);
    return ok;
}

// A placement and a page transform can map a shared edge to opposite
// sides of the same integer after rounding. Keep fractional clips, but
// let an error below one billionth of a pixel use the aligned filter.
static Box align_edges(Box b)
{
    Box grid = {round(b.x0), round(b.y0), round(b.x1), round(b.y1)};
    if (fabs(grid.x0 - b.x0) < 1e-9 && fabs(grid.x1 - b.x1) < 1e-9 && fabs(grid.y0 - b.y0) < 1e-9 &&
        fabs(grid.y1 - b.y1) < 1e-9)
        return grid;
    return b;
}

static bool project(Atlas *a, Frame *im, Byte *second, const Placed *op, Matrix m)
{
    const Program *p = op->draw->child;
    Box clip;
    bool stream = a->shared && !a->cache->backdrop && !p->knockout && !op->draw->ink.pattern &&
                  rectangular_clip(op, &clip);
    int count = 0;
    for (const Draw *d = p->first; stream && d; d = d->next)
        stream = ++count <= 32 && d->kind == FORM && d->child->group && !texture(a, d->child)->backdrop;
    size_t work = 0;
    if (stream) {
        clip = align_edges(intersect(clip, mapped_box(m, p->box)));
        if (!nonempty(clip) || !count) return true;
        work = (size_t)(ceil(clip.x1) - floor(clip.x0)) * (size_t)(ceil(clip.y1) - floor(clip.y0)) * count;
        // Test a shared projection before falling back to a full root
        // plane. An enlarged output must not incur another 25 lookups
        // per pixel after all internal groups have been evaluated.
        if (work * 12 > (size_t)a->budget / 2) {
            double size = resolution(m, p->box);
            if (axial(m) && op->draw->ink.mode == NORMAL && !op->draw->ink.mask && clip.x0 == floor(clip.x0) &&
                clip.y0 == floor(clip.y0) && clip.x1 == ceil(clip.x1) && clip.y1 == ceil(clip.y1)) {
                Atlas zoom = {.file = a->file,
                              .budget = a->budget,
                              .projected = true,
                              .reduce = true,
                              .density = fmin(4.25, PROJECTION_SIDE / size)};
                Replay r = {.im = im,
                            .second = second,
                            .bounds = clip,
                            .alpha = op->draw->ink.alpha,
                            .x0 = (int)clip.x0,
                            .x1 = (int)clip.x1,
                            .y0 = (int)clip.y0};
                Projection f = {.replay = &r};
                bool joint = false;
                bool ok = order(&zoom, p, 0) && fit_atlas(&zoom, size) && reduction_size(&zoom, p, m, &joint) &&
                          two_levels(&zoom, &f, p, m, clip);
                if (ok) ok = parallel(file_pool(a->file), (int)clip.y1 - r.y0, project_rows, &f);
                release_levels(&zoom);
                if (ok) return true;
            }
            stream = false;
        }
    }
    // Inside a rotated form the child transforms are still absolute.
    // Clip only the root boundary samples in form space, once for all
    // layers. Keep the raster path for general non-axial callers.
    Matrix uv = IDENTITY;
    bool rotated = !axial(m);
    if (stream && rotated) {
        stream = invert(m, &uv);
        uv = concat(to_level(p->box, 1), uv);
        stream = stream && matrix_ok(uv);
    }
    bool joint = false;
    a->reduce = stream && op->draw->ink.mode == NORMAL && !op->draw->ink.mask && reduction_size(a, p, m, &joint);
    if (!stream || (rotated && !a->reduce)) {
        if (joint_projection(a, im, second, op, m)) return true;
        if (a->density < 1 || !compose(a, im, NULL, op->draw, op->base, op->bounds, 0, NULL, NULL)) return false;
        Frame other = *im;
        other.data = second;
        return !second || compose(a, &other, NULL, op->draw, op->base, op->bounds, 0, NULL, NULL);
    }
    Replay r = {.im = im,
                .second = second,
                .bounds = clip,
                .alpha = op->draw->ink.alpha,
                .mode = op->draw->ink.mode,
                .reduce = a->reduce,
                .rotated = rotated,
                .to_group = uv,
                .joint = joint,
                .radius = {.5 * (fabs(uv.a) + fabs(uv.c)), .5 * (fabs(uv.b) + fabs(uv.d))},
                .x0 = (int)floor(clip.x0),
                .x1 = (int)ceil(clip.x1),
                .y0 = (int)floor(clip.y0),
                .layers = take(&a->arena, count, sizeof(Composite))};
    if (!r.layers || !soft_load(&r.mask, a->file, op->draw->ink, op->base)) return false;
    if (r.reduce && !rotated && clip.x0 == floor(clip.x0) && clip.y0 == floor(clip.y0) && clip.x1 == ceil(clip.x1) &&
        clip.y1 == ceil(clip.y1)) {
        Projection f = {.replay = &r};
        if (two_levels(a, &f, p, m, clip)) return parallel(file_pool(a->file), (int)clip.y1 - r.y0, project_rows, &f);
    }
    if (joint_projection(a, im, second, op, m)) return true;
    quadrature(&r, joint || work * 36 > (size_t)a->budget / 4);
    for (const Draw *d = p->first; d; d = d->next) {
        Composite *c = r.layers + r.count;
        *c = (Composite){0};
        if (!compose(a, im, NULL, d, m, clip, 1, c, NULL)) return false;
        if (c->src) {
            if (r.reduce) {
                c->width = hypot(c->sample.a, c->sample.b);
                c->interior = c->clip;
                if (!(c->width >= 3 && c->width <= 4.0000001)) r.reduce = false;
                if (c->mask.enabled && axial(c->mask.space)) {
                    Matrix inv;
                    if (!invert(c->mask.space, &inv)) r.reduce = false;
                    else c->interior = intersect(c->interior, mapped_box(inv, c->mask.box));
                }
            }
            int height = (int)ceil(c->clip.y1) - c->y0;
            a->budget -= (int64_t)(c->x1 - c->x0) * height * r.samples;
            if (a->budget < 0) return false;
            ++r.count;
        }
    }
    return !r.count || parallel(file_pool(a->file), (int)ceil(clip.y1) - r.y0, replay_row, &r);
}

// A run of independent placements shares the same texture graph. The
// transformed sample position, filter width, soft mask and blend mode
// remain properties of the individual placement.
typedef struct {
    const Level *src;
    Matrix sample;
    int x0, x1, y0, y1;
    Blend mode;
    float alpha, gain;
    double dx, dy, offset;
} Stamp;

typedef struct {
    Stamp *v;
    Pixel *rows;
    Frame *im;
    int count, x0, x1, y0, y1;
} Stamps;

// Collapse an affine, fully extended luminosity ramp to one scalar
// plane. A mask boundary crossing the form or a nonlinear transfer
// requires the usual independent surface.
static bool stamp_opacity(Stamp *c, File *file, const Placed *op, Matrix m)
{
    Ink ink = op->draw->ink;
    c->alpha = ink.alpha;
    if (!ink.mask) return true;
    Soft s;
    Box box = op->draw->child->box;
    if (!soft_load(&s, file, ink, op->base)) return false;
    float k;
    if (constant_mask(&s, m, box, &k)) {
        c->alpha *= k;
        return true;
    }
    const Gradient *g = &s.gradient;
    const Ramp *r = &g->ramp;
    if (s.solid || s.alpha || s.mapped || g->pieces || g->radial || !g->extend[0] || !g->extend[1] ||
        !covers(s.box, concat(s.space, m), box) || r->power != 1 || g->domain[0] != 0 || g->domain[1] != 1 ||
        r->input[0] > 0 || r->input[1] < 1 || !(g->divisor > 0))
        return false;
    for (int i = 0; i < 3; ++i) {
        double lo = fmax(0, r->range[2 * i]), hi = fmin(1, r->range[2 * i + 1]);
        if (r->from[i] < lo || r->from[i] > hi || r->to[i] < lo || r->to[i] > hi) return false;
    }
    double v = .3 * r->from[0] + .59 * r->from[1] + .11 * r->from[2];
    double t = .3 * r->to[0] + .59 * r->to[1] + .11 * r->to[2];
    c->alpha *= s.background + s.opacity * (v - s.background);
    c->gain = ink.alpha * s.opacity * (t - v);
    double x = g->delta.x / g->divisor, y = g->delta.y / g->divisor;
    c->dx = x * s.inverse.a + y * s.inverse.b;
    c->dy = x * s.inverse.c + y * s.inverse.d;
    c->offset = x * (s.inverse.e - g->start.x) + y * (s.inverse.f - g->start.y);
    // A steep ramp crossing a pixel needs integration along the edge.
    return fabs(c->gain) * (fabs(c->dx) + fabs(c->dy)) <= 1. / 8 && isfinite(c->offset);
}

static void stamp_line(const Stamp *c, Pixel *dst, int y)
{
    int left = c->x0, end = c->x1, n = c->src->side;
    Matrix m = c->sample;
    double rx = .5 * (fabs(m.a) + fabs(m.c)), ry = .5 * (fabs(m.b) + fabs(m.d));
    if (!row_interval(m, y, n, fmax(rx, ry), &left, &end)) return;
    Point z = map(m, .5, y + .5);
    int il = left, ir = end;
    inner_axis(m.a, z.x - .5 * n, .5 * n - fmax(rx, .5), &il, &ir);
    inner_axis(m.b, z.y - .5 * n, .5 * n - fmax(ry, .5), &il, &ir);
    Point p = map(m, left + .5, y + .5);
    uint64_t u = fixed(p.x - .5), v = fixed(p.y - .5), du = fixed(m.a), dv = fixed(m.b);
    double t = c->offset + c->dy * (y + .5) + c->dx * .5;
    for (int x = left; x < end; ++x, u += du, v += dv) {
        unsigned i = u >> 32, j = v >> 32;
        float alpha = c->alpha;
        if (c->gain) alpha += c->gain * lesser(1, greater(0, (float)(t + c->dx * x)));
        Pixel ink;
        if (x >= il && x < ir && i < (unsigned)n - 1 && j < (unsigned)n - 1) {
            ink = bilinear(c->src->data + j * n + i, n, fraction(u), fraction(v));
        } else {
            Point pos = map(m, x + .5, y + .5);
            double ax = .5 * n - fabs(pos.x - .5 * n), ay = .5 * n - fabs(pos.y - .5 * n);
            if (ax <= -rx || ay <= -ry) continue;
            if (ax < rx) alpha *= edge_share(ax, m.a, m.c);
            if (ay < ry) alpha *= edge_share(ay, m.b, m.d);
            ink = sample(c->src, fmin(n - .5, fmax(.5, pos.x)), fmin(n - .5, fmax(.5, pos.y)), -1);
        }
        if (ink.a) dst[x] = filtered_over(dst[x], times(ink, alpha), c->mode);
    }
}

// Visit short bands in display-list order. Consecutive rows of each
// transformed copy access many of the same cache lines of the source.
enum { STAMP_ROWS = 8 };
static bool stamps_band(void *ctx, int job, int slot)
{
    const Stamps *s = ctx;
    int first = s->y0 + job * STAMP_ROWS;
    int last = first + STAMP_ROWS < s->y1 ? first + STAMP_ROWS : s->y1;
    size_t stride = s->im->w;
    Pixel *band = s->rows + (size_t)slot * stride * STAMP_ROWS;
    // Keep a floating-point backdrop across all contributions. Round
    // only once even if thousands of placements overlap.
    for (int y = first; y < last; ++y) {
        const Byte *row = s->im->data + 3 * stride * y;
        Pixel *dst = band + (y - first) * stride;
        for (int x = s->x0; x < s->x1; ++x) {
            const Byte *q = row + 3 * (size_t)x;
            dst[x] = (Pixel){q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1};
        }
    }
    for (int k = 0; k < s->count; ++k) {
        const Stamp *c = s->v + k;
        int y0 = first > c->y0 ? first : c->y0, y1 = last < c->y1 ? last : c->y1;
        for (int y = y0; y < y1; ++y) stamp_line(c, band + (y - first) * stride, y);
    }
    for (int y = first; y < last; ++y) {
        Byte *row = s->im->data + 3 * stride * y;
        const Pixel *src = band + (y - first) * stride;
        for (int x = s->x0; x < s->x1; ++x) {
            Byte *q = row + 3 * (size_t)x;
            q[0] = channel(src[x].r);
            q[1] = channel(src[x].g);
            q[2] = channel(src[x].b);
        }
    }
    return true;
}

static bool paint_stamps(Atlas *a, Frame *im, const Placed *ops, int n)
{
    Stamps s = {.im = im, .x0 = im->w, .y0 = im->h};
    s.v = take(&a->arena, n, sizeof *s.v);
    if (!s.v) return false;
    for (int i = 0; i < n; ++i) {
        const Placed *op = ops + i;
        const Draw *d = op->draw;
        const Program *p = d->child;
        Matrix m = concat(op->ctm, p->matrix), inverse;
        Box b = intersect(intersect(mapped_box(m, p->box), op->bounds), (Box){0, 0, im->w, im->h});
        if (!nonempty(b)) continue;
        Stamp *c = s.v + s.count++;
        *c = (Stamp){.x0 = (int)floor(b.x0),
                     .x1 = (int)ceil(b.x1),
                     .y0 = (int)floor(b.y0),
                     .y1 = (int)ceil(b.y1),
                     .mode = d->ink.mode};
        if (!stamp_opacity(c, a->file, op, m) || !invert(m, &inverse)) return false;
        Texture *t = build_texture(a, p, 0, IDENTITY, NULL);
        if (!t || !t->layers || t->layers->next) return false;
        double pixels = resolution(m, p->box);
        c->src = choose(a, t->layers->level, pixels);
        if (!c->src || c->src->side > 2 * pixels) return false;
        c->sample = concat(to_level(p->box, c->src->side), inverse);
        if (!matrix_ok(c->sample) || fabs(c->sample.e) > 1e8 || fabs(c->sample.f) > 1e8) return false;
        if (c->x0 < s.x0) s.x0 = c->x0;
        if (c->x1 > s.x1) s.x1 = c->x1;
        if (c->y0 < s.y0) s.y0 = c->y0;
        if (c->y1 > s.y1) s.y1 = c->y1;
    }
    if (!s.count) return true;
    Pool *pool = file_pool(a->file);
    if ((int64_t)im->w * pool_threads(pool) * STAMP_ROWS > (1 << 20) ||
        (int64_t)(s.y1 - s.y0) * (s.x1 - s.x0 + (int64_t)s.count) > (1 << 26))
        return false;
    s.rows = take(&a->arena, (size_t)im->w * pool_threads(pool) * STAMP_ROWS, sizeof *s.rows);
    return s.rows && parallel(pool, (s.y1 - s.y0 + STAMP_ROWS - 1) / STAMP_ROWS, stamps_band, &s);
}

// Plan an entire run before writing any pixels. On rejection the
// caller replays the inspected prefix normally, so a failed allocation
// or an unsupported last mask cannot trigger quadratic preparation.
static bool prepare_run(Atlas *a, Frame *im, const Placed *ops, int *length, int count)
{
    int roots = 0;
    int64_t work = 0, expanded = 0;
    bool repeated = false, rotated = false, nested = false;
    Box frame = {0, 0, im->w, im->h};
    for (int n = 0; n < count && n < 8192; ++n) {
        const Placed *op = ops + n;
        const Draw *d = op->draw;
        if (d->kind != FORM || d->ink.pattern || d->clip || !d->child->group || !d->child->isolated ||
            !nonempty(d->child->box))
            break;
        Box b = intersect(frame, op->bounds);
        if (b.x0 != floor(b.x0) || b.y0 != floor(b.y0) || b.x1 != floor(b.x1) || b.y1 != floor(b.y1)) break;
        const Program *p = d->child;
        Matrix m = concat(op->ctm, p->matrix), inverse;
        if (!invert(m, &inverse)) break;
        double pixels = resolution(m, p->box);
        double area = fabs(determinant(m)) * (p->box.x1 - p->box.x0) * (p->box.y1 - p->box.y0);
        if (!(pixels >= 1 && pixels < 4096 && pixels * pixels <= 4 * area)) break;
        Texture *t = texture(a, p);
        if (!t) {
            if (++roots > 64) break;
            for (const Draw *e = p->first; e; e = e->next)
                if (e->kind == FORM) nested = true;
            if (!order(a, p, 0)) return false;
            t = texture(a, p);
        } else if (t->projection > 0) repeated = true;
        t->projection = fmax(t->projection, pixels);
        rotated |= !axial(m) || d->ink.mask != NULL;
        *length = n + 1;
        b = intersect(mapped_box(m, p->box), b);
        if (nonempty(b)) {
            work += (int64_t)(ceil(b.x1) - floor(b.x0)) * (int64_t)(ceil(b.y1) - floor(b.y0));
            expanded += t->expanded;
        }
        if (work > (1 << 26)) return false;
    }
    if (!repeated || (!rotated && !nested) || work < (1 << 18)) return false;
    // A small number of large shapes is cheaper to replay directly.
    // Charge the extra subpixel grid to the group and mark dispatches
    // it saves. The estimate saturates in order(), without expansion.
    if (nested && expanded * 128 < work) return false;
    // Keep at least two texels per projected pixel for integration
    // and a little headroom for rotations and mip rounding.
    a->density = nested ? 2.25 : 1.25;
    if (!fit_atlas(a, 0)) return false;
    return nested ? paint_stack(a, im, ops, *length) : paint_stamps(a, im, ops, *length);
}

int blend_run(File *file, Frame *im, const Placed *ops, int count)
{
    if (count < 2 || !ops[0].draw->child->group || ops[1].draw->kind != FORM) return 0;
    Atlas a = {.file = file, .budget = 300000000, .resolved = true};
    int n = 0;
    bool ok = prepare_run(&a, im, ops, &n, count);
    release_levels(&a);
    return ok ? n : -n;
}

// Groups in groups that come again and again. Blend modes are not linear: what comes of blending means is not the mean
// of what is blended. So such a tree is blended at single points, and only finished points of the page are averaged.
// Each group has a grid of points of its own, so that a point of the page reads one of them for each placement and is
// not followed down to the marks. Groups that are large on the page have none and are followed where they are seen.
enum { GRID_TILE = 256, STEPS = 40, PATCH = 8, ALONG = 384, SMALLEST = 512, LARGEST = 4096, MARKS = 1024, DENSEST = 40960 };
enum { LEAST = 8, READS = 10240 };

// Colours at points of a line
typedef struct {
    float r[ALONG], g[ALONG], b[ALONG], a[ALONG];
} Row;

// Coarse 16x16 block summary with 2D prefix sums for O(1) per-patch region queries:
// empty pruning, uniform constant collapse, and exact opaque occlusion culling.
typedef struct {
    int blocks;           // side >> 4
    uint32_t *val;        // blocks * blocks: first texel in each 16x16 block
    uint32_t *non_zero;   // (blocks + 1) * (blocks + 1) 2D prefix sum
    uint32_t *non_unif;   // (blocks + 1) * (blocks + 1) 2D prefix sum
    uint32_t *non_opaque; // (blocks + 1) * (blocks + 1) 2D prefix sum
    uint32_t *h_diff;     // (blocks + 1) * (blocks + 1) 2D prefix sum
    uint32_t *v_diff;     // (blocks + 1) * (blocks + 1) 2D prefix sum
} GridSummary;

// Premultiplied colours at the points of a square, in 4 x 4 cache-line blocks
typedef struct {
    int side;
    uint32_t *points;
    int nx, ny;    // repeats of this grid across the unit square
    GridSummary *summary;
} Grid;
typedef struct Member Member;
typedef struct Placing {
    struct Placing *next;
    const Draw *draw;
    Member *child;  // NULL for a mark
    Grid grid;      // of a mark
    bool clipped;
    Matrix local;   // from the form to the one that is placed in it
    Box clip;
    Soft mask;
} Placing;
struct Member {
    Member *next, *cell;  // cell points directly to the single repeated motif, if any
    const Program *form;
    Placing *first, **last;
    Matrix unit, back;  // to a square of side 1 and from there
    double size;        // on the page at most, in pixels
    double reads;       // for one point of it
    double sides;       // of all marks in it, each time they come
    int side;           // of its grids
    int uses;           // remaining consumers of this member's cached grid/marks
    bool will_cache;    // whether this member builds a cached fine grid
    Grid grid;          // cached grid (side == 0 if traversed live)
};

// All equal-sized patches use the same lines of samples and pixel boundaries.
typedef struct {
    double x, y;
    int length, count;
    struct { uint8_t x, y; uint16_t end; } pixel[2 * PATCH];
} SampleLine;

typedef struct {
    SampleLine *lines;
    int count, samples;
    Point step, delta;
} SampleBucket;

typedef struct {
    const Member *form;
    Grid grid;
    SampleBucket bucket;
    const Pixel *pixels;  // of a mark
    Frame *im;
    Byte *second;
    Matrix to_form;
    Box clip;
    double alpha;
    int steps, x0, y0, across;
} Pointwise;

// Which of the points x + k * d lie in a range
static void within(double x, double d, double lo, double hi, int *from, int *to)
{
    if (d) {
        const double first = x + *from * d, last = x + (*to - 1) * d;
        const double low = d < 0 ? last : first, high = d < 0 ? first : last;
        if (low >= lo && high < hi) return;
        if (low >= hi || high < lo) {
            *to = *from;
            return;
        }
        const double a = (lo - x) / d, b = (hi - x) / d, start = fmin(a, b), end = fmax(a, b);
        if (start > *from) *from = start < *to ? (int)start : *to;
        if (end < *to) *to = end > *from ? (int)end + 1 : *from;
    } else if (!(x >= lo && x < hi)) *to = *from;
    while (*from < *to && !(x + *from * d >= lo && x + *from * d < hi)) ++*from;
    while (*from < *to && !(x + (*to - 1) * d >= lo && x + (*to - 1) * d < hi)) --*to;
}

static void within_box(Point p, Point d, Box b, int *from, int *to)
{
    if (*from < *to) within(p.x, d.x, b.x0, b.x1, from, to);
    if (*from < *to) within(p.y, d.y, b.y0, b.y1, from, to);
}

// Only the last 32 bits count. A tiny form can have very large steps.
static inline uint32_t turns(double v)
{
    // At 2^84 and above every finite double is a multiple of 2^32.
    // Below that, reduction by whole periods uses exact power-of-two scaling.
    if (!(fabs(v) < 0x1p84)) return 0;
    return (uint32_t)(int64_t)(fabs(v) < 0x1p62 ? v : v - trunc(v * 0x1p-32) * 0x1p32);
}

// A row of samples shares a stride. Repeated cells wrap at a full turn.
typedef struct {
    uint32_t dx, dy;
    double kx, ky;
    int bits;
} GridStep;

static inline GridStep grid_step(const Grid *g, Matrix u, Point d)
{
    const double k = (1 - 0x1p-16) * 0x1p32;
    const double kx = g->nx == 1 ? k : 0x1p32 * g->nx, ky = g->ny == 1 ? k : 0x1p32 * g->ny;
    return (GridStep){turns((u.a * d.x + u.c * d.y) * kx), turns((u.b * d.x + u.d * d.y) * ky),
                      kx, ky, __builtin_ctz((unsigned)g->side)};
}

// For a single cell, leave a small margin on both sides to keep rounding inside the grid.
static void read_grid(const Grid *g, Matrix unit, Point p, Point d, int from, int to, Row *out, const GridStep *step)
{
    const Point q = map(unit, p.x + from * d.x, p.y + from * d.y);
    const uint32_t x0 = turns(q.x * step->kx + (g->nx == 1 ? 0x1p15 : 0)), dx = step->dx;
    const uint32_t y0 = turns(q.y * step->ky + (g->ny == 1 ? 0x1p15 : 0)), dy = step->dy;
    const int n = to - from, bits = step->bits, down = 32 - bits;
    uint32_t v[ALONG];
    for (int i = 0; i < n; ++i) {
        const uint32_t x = (x0 + (uint32_t)i * dx) >> down, y = (y0 + (uint32_t)i * dy) >> down;
        v[i] = (((y >> 2) << (bits - 2) | (x >> 2)) << 4) | ((y & 3) << 2) | (x & 3);
    }
    for (int i = 0; i < n; ++i) v[i] = g->points[v[i]];
    float *restrict r = out->r + from, *restrict gr = out->g + from, *restrict b = out->b + from, *restrict a = out->a + from;
    for (int i = 0; i < n; ++i) {
        r[i] = (float)(int)(v[i] & 255) * (1 / 255.f);
        gr[i] = (float)(int)(v[i] >> 8 & 255) * (1 / 255.f);
        b[i] = (float)(int)(v[i] >> 16 & 255) * (1 / 255.f);
        a[i] = (float)(int)(v[i] >> 24) * (1 / 255.f);
    }
}

static inline void look_up(const Grid *g, Matrix unit, Point p, Point d, int from, int to, Row *out)
{
    GridStep step = grid_step(g, unit, d);
    read_grid(g, unit, p, d, from, to, out, &step);
}

// Blends points onto others like over(), after they are made more transparent.
static void lay(Row *restrict d, Row *restrict s, int from, int to, float k, const float *restrict veil, Blend mode)
{
    float *restrict sr = s->r, *restrict sg = s->g, *restrict sb = s->b, *restrict sa = s->a;
    float *restrict dr = d->r, *restrict dg = d->g, *restrict db = d->b, *restrict da = d->a;
    if (mode == DIFFERENCE && veil) {
        for (int i = from; i < to; ++i) {
            const float m = k * veil[i], S = sa[i] * m, D = da[i], p = 1 - S, q = 1 - D;
            const float r = sr[i] * m, g = sg[i] * m, b = sb[i] * m;
            dr[i] = r * q + dr[i] * p + fabsf(r * D - dr[i] * S);
            dg[i] = g * q + dg[i] * p + fabsf(g * D - dg[i] * S);
            db[i] = b * q + db[i] * p + fabsf(b * D - db[i] * S);
            da[i] = S + D * p;
        }
        return;
    }
    if (veil) for (int i = from; i < to; ++i) {
        const float q = k * veil[i];
        sr[i] *= q, sg[i] *= q, sb[i] *= q, sa[i] *= q;
    } else if (k != 1) for (int i = from; i < to; ++i) sr[i] *= k, sg[i] *= k, sb[i] *= k, sa[i] *= k;
    if (mode == SCREEN) {
        for (int i = from; i < to; ++i) {
            dr[i] += sr[i] - sr[i] * dr[i];
            dg[i] += sg[i] - sg[i] * dg[i];
            db[i] += sb[i] - sb[i] * db[i];
            da[i] += sa[i] - sa[i] * da[i];
        }
    } else if (mode == NORMAL || mode == MULTIPLY) {
        const float both = mode == MULTIPLY;
        for (int i = from; i < to; ++i) {
            const float p = 1 - sa[i], q = 1 - both * da[i];
            dr[i] = sr[i] * (q + both * dr[i]) + dr[i] * p;
            dg[i] = sg[i] * (q + both * dg[i]) + dg[i] * p;
            db[i] = sb[i] * (q + both * db[i]) + db[i] * p;
            da[i] = sa[i] + da[i] * p;
        }
    } else if (mode == DIFFERENCE) {
        for (int i = from; i < to; ++i) {
            const float S = sa[i], D = da[i], p = 1 - S, q = 1 - D;
            dr[i] = sr[i] * q + dr[i] * p + fabsf(sr[i] * D - dr[i] * S);
            dg[i] = sg[i] * q + dg[i] * p + fabsf(sg[i] * D - dg[i] * S);
            db[i] = sb[i] * q + db[i] * p + fabsf(sb[i] * D - db[i] * S);
            da[i] = S + D * p;
        }
    } else if (mode == LUMINOSITY) {
        for (int i = from; i < to; ++i) {
            const float S = sa[i], D = da[i], p = 1 - S, q = 1 - D, most = S * D;
            const float light = (.3f * sr[i] + .59f * sg[i] + .11f * sb[i]) * D;
            const float more = light - (.3f * dr[i] + .59f * dg[i] + .11f * db[i]) * S;
            const float r = dr[i] * S + more, g = dg[i] * S + more, b = db[i] * S + more;
            const float low = lesser(lesser(r, g), b), high = greater(greater(r, g), b);
            const float up = low < 0 ? light / (light - low + 1e-20f) : 1;
            const float both = up * (high > most ? (most - light) / (high - light + 1e-20f) : 1);
            dr[i] = sr[i] * q + dr[i] * p + light + (r - light) * both;
            dg[i] = sg[i] * q + dg[i] * p + light + (g - light) * both;
            db[i] = sb[i] * q + db[i] * p + light + (b - light) * both;
            da[i] = S + D * p;
        }
    } else for (int i = from; i < to; ++i) {
        const Pixel p = over((Pixel){dr[i], dg[i], db[i], da[i]}, (Pixel){sr[i], sg[i], sb[i], sa[i]}, mode);
        dr[i] = p.r, dg[i] = p.g, db[i] = p.b, da[i] = p.a;
    }
}

// The opacity of a mask at points of a line, as opacity() has it for one
static void opacities(const Soft *s, Point p, Point d, int from, int to, float *out)
{
    const Point a = map(s->space, p.x + from * d.x, p.y + from * d.y), c = map(s->inverse, p.x, p.y);
    const Point b = map(s->space, p.x + (to - 1) * d.x, p.y + (to - 1) * d.y);
    const Box line = {fmin(a.x, b.x), fmin(a.y, b.y), fmax(a.x, b.x), fmax(a.y, b.y)};
    if (!s->half_power || line.x0 < s->box.x0 || line.y0 < s->box.y0 || line.x1 >= s->box.x1 || line.y1 >= s->box.y1) {
        for (int i = from; i < to; ++i) out[i] = opacity(s, p.x + i * d.x, p.y + i * d.y);
        return;
    }
    const float k = (float)(1 / s->gradient.dr), bias = (float)s->bias, gain = (float)s->gain;
    const float x = (float)(c.x - s->gradient.start.x) * k, dx = (float)(s->inverse.a * d.x + s->inverse.c * d.y) * k;
    const float y = (float)(c.y - s->gradient.start.y) * k, dy = (float)(s->inverse.b * d.x + s->inverse.d * d.y) * k;
    if (s->half_power == 3) {
        for (int i = from; i < to; ++i) {
            const float px = x + (float)i * dx, py = y + (float)i * dy, r = px * px + py * py;
            const float f = sqrtf(r < 1 ? r : 1);
            out[i] = bias + gain * (sqrtf(f) * f);
        }
        return;
    }
    float u[ALONG];
    for (int i = from; i < to; ++i) {
        const float px = x + (float)i * dx, py = y + (float)i * dy, r = px * px + py * py;
        u[i] = sqrtf(r < 1 ? r : 1);
        out[i] = s->half_power & 1 ? sqrtf(u[i]) : 1;
    }
    for (unsigned n = s->half_power >> 1; n; n >>= 1) {
        if (n & 1) for (int i = from; i < to; ++i) out[i] *= u[i];
        for (int i = from; i < to; ++i) u[i] *= u[i];
    }
    for (int i = from; i < to; ++i) out[i] = bias + gain * out[i];
}

// On a transparent backdrop all blend modes give the source scaled by its opacity.
static void attenuate(Row *row, int from, int to, float k, const float *veil)
{
    if (!veil && k == 1) return;
    for (int i = from; i < to; ++i) {
        const float q = veil ? k * veil[i] : k;
        row->r[i] *= q;
        row->g[i] *= q;
        row->b[i] *= q;
        row->a[i] *= q;
    }
}

static inline void clear_row_range(Row *row, int from, int to)
{
    if (from >= to) return;
    const size_t bytes = (size_t)(to - from) * sizeof(float);
    memset(row->r + from, 0, bytes);
    memset(row->g + from, 0, bytes);
    memset(row->b + from, 0, bytes);
    memset(row->a + from, 0, bytes);
}

static void clear_row(Row *row, int n)
{
    clear_row_range(row, 0, n);
}

// The colours of a form at n points of a line
static void follow(const Member *form, Point p, Point d, int n, Row *out)
{
    Row own;
    float veil[ALONG];
    int left = n, right = 0;
    for (const Placing *e = form->first; e; e = e->next) {
        const Member *child = e->child;
        const Ink *ink = &e->draw->ink;
        const Matrix m = e->local;
        const Point q = map(m, p.x, p.y), s = {m.a * d.x + m.c * d.y, m.b * d.x + m.d * d.y};
        int from = 0, to = n;
        // Our caller has already intersected the line with the form's box.
        if (e->clipped) within_box(p, d, e->clip, &from, &to);
        if (child) within_box(q, s, child->form->box, &from, &to);
        if (from >= to) continue;
        if (e->mask.enabled) opacities(&e->mask, p, d, from, to, veil);
        const float *thin = e->mask.enabled ? veil : NULL;
        const bool bare = (from >= right || to <= left) && (!child || child->form->group);
        if (!right && (!bare || from || to != n)) clear_row(out, n);
        if (left > from) left = from;
        if (right < to) right = to;
        if (child && !child->form->group) {
            // Its marks are painted on this form one by one, with what is set where it is placed.
            for (const Placing *k = child->first; k; k = k->next) {
                look_up(&k->grid, child->unit, q, s, from, to, &own);
                lay(out, &own, from, to, (float)(k->draw->kind == STROKE ? e->draw->stroke_alpha : ink->alpha), thin, ink->mode);
            }
            continue;
        }
        if (bare && (!from || !child || child->grid.side)) {
            if (child && !child->grid.side) follow(child, q, s, to, out);
            else look_up(child ? &child->grid : &e->grid, child ? child->unit : form->unit, q, s, from, to, out);
            attenuate(out, from, to, (float)ink->alpha, thin);
            continue;
        }
        if (child && !child->grid.side) {
            if (!from) {
                follow(child, q, s, to, &own);
                lay(out, &own, from, to, (float)ink->alpha, thin, ink->mode);
                continue;
            }
            Row part;
            const size_t some = (size_t)(to - from) * sizeof(float);
            follow(child, (Point){q.x + from * s.x, q.y + from * s.y}, s, to - from, &part);
            memcpy(own.r + from, part.r, some);
            memcpy(own.g + from, part.g, some);
            memcpy(own.b + from, part.b, some);
            memcpy(own.a + from, part.a, some);
        } else look_up(child ? &child->grid : &e->grid, child ? child->unit : form->unit, q, s, from, to, &own);
        lay(out, &own, from, to, (float)ink->alpha, thin, ink->mode);
    }
    if (!right) clear_row(out, n);
}

static inline uint32_t to_byte(float v, float f) { return (uint32_t)lesser(255, v * 255 + f); }

static inline void put(Byte *q, Pixel p)
{
    const float w = (1 - p.a) / 255;
    q[0] = channel(p.r + w * q[0]);
    q[1] = channel(p.g + w * q[1]);
    q[2] = channel(p.b + w * q[2]);
}

static inline Pixel segment(const Row *v, int from, int n)
{
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    // Keep eight independent sums per channel. Match the scalar order,
    // including the partial block before the eight final additions.
    int i = from;
    float32x4_t r[2] = {0}, g[2] = {0}, b[2] = {0}, a[2] = {0};
    for (; i + 8 <= from + n; i += 8)
        for (int k = 0; k < 2; ++k) {
            const int j = i + k * 4;
            r[k] = vaddq_f32(r[k], vld1q_f32(v->r + j));
            g[k] = vaddq_f32(g[k], vld1q_f32(v->g + j));
            b[k] = vaddq_f32(b[k], vld1q_f32(v->b + j));
            a[k] = vaddq_f32(a[k], vld1q_f32(v->a + j));
        }
    float32x4_t sum = vdupq_n_f32(0);
    for (; i < from + n; ++i)
        sum = vaddq_f32(sum, (float32x4_t){v->r[i], v->g[i], v->b[i], v->a[i]});
    for (int k = 0; k < 2; ++k) {
        float32x4_t x = vzip1q_f32(r[k], g[k]), y = vzip1q_f32(b[k], a[k]);
        float32x4_t z = vzip2q_f32(r[k], g[k]), w = vzip2q_f32(b[k], a[k]);
        sum = vaddq_f32(sum, vcombine_f32(vget_low_f32(x), vget_low_f32(y)));
        sum = vaddq_f32(sum, vcombine_f32(vget_high_f32(x), vget_high_f32(y)));
        sum = vaddq_f32(sum, vcombine_f32(vget_low_f32(z), vget_low_f32(w)));
        sum = vaddq_f32(sum, vcombine_f32(vget_high_f32(z), vget_high_f32(w)));
    }
    return (Pixel){sum[0], sum[1], sum[2], sum[3]};
#elif defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    __m256 sr = _mm256_setzero_ps(), sg = _mm256_setzero_ps();
    __m256 sb = _mm256_setzero_ps(), sa = _mm256_setzero_ps();
    int i = from;
    const int end = from + n;
    for (; i + 8 <= end; i += 8) {
        sr = _mm256_add_ps(sr, _mm256_loadu_ps(v->r + i));
        sg = _mm256_add_ps(sg, _mm256_loadu_ps(v->g + i));
        sb = _mm256_add_ps(sb, _mm256_loadu_ps(v->b + i));
        sa = _mm256_add_ps(sa, _mm256_loadu_ps(v->a + i));
    }
    const __m128 hr = _mm_add_ps(_mm256_castps256_ps128(sr), _mm256_extractf128_ps(sr, 1));
    const __m128 hg = _mm_add_ps(_mm256_castps256_ps128(sg), _mm256_extractf128_ps(sg, 1));
    const __m128 hb = _mm_add_ps(_mm256_castps256_ps128(sb), _mm256_extractf128_ps(sb, 1));
    const __m128 ha = _mm_add_ps(_mm256_castps256_ps128(sa), _mm256_extractf128_ps(sa, 1));
    const __m128 t0 = _mm_unpacklo_ps(hr, hg), t1 = _mm_unpacklo_ps(hb, ha);
    const __m128 t2 = _mm_unpackhi_ps(hr, hg), t3 = _mm_unpackhi_ps(hb, ha);
    const __m128 c0 = _mm_movelh_ps(t0, t1), c1 = _mm_movehl_ps(t1, t0);
    const __m128 c2 = _mm_movelh_ps(t2, t3), c3 = _mm_movehl_ps(t3, t2);
    const __m128 tot = _mm_add_ps(_mm_add_ps(c0, c1), _mm_add_ps(c2, c3));
    float res[4];
    _mm_storeu_ps(res, tot);
    Pixel sum = {res[0], res[1], res[2], res[3]};
    for (; i < end; ++i) sum = add(sum, (Pixel){v->r[i], v->g[i], v->b[i], v->a[i]});
    return sum;
#else
    Pixel s[8] = {{0}}, sum = {0};
    int i = from;
    for (; i + 8 <= from + n; i += 8)
        for (int k = 0; k < 8; ++k) {
            const int j = i + k;
            s[k] = add(s[k], (Pixel){v->r[j], v->g[j], v->b[j], v->a[j]});
        }
    for (; i < from + n; ++i) sum = add(sum, (Pixel){v->r[i], v->g[i], v->b[i], v->a[i]});
    for (int k = 0; k < 8; ++k) sum = add(sum, s[k]);
    return sum;
#endif
}

static inline int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
static inline int ceil_div(int a, int b) { return a >= 0 ? (a + b - 1) / b : -((-a) / b); }

static void lattice_pq(int steps, int *p, int *q)
{
    if (steps >= 48) { *p = 41; *q = 25; }
    else if (steps >= 40) { *p = 34; *q = 21; }
    else if (steps >= 34) { *p = 29; *q = 18; }
    else if (steps >= 30) { *p = 25; *q = 16; }
    else if (steps >= 27) { *p = 23; *q = 14; }
    else if (steps >= 24) { *p = 21; *q = 13; }
    else if (steps >= 20) { *p = 17; *q = 10; }
    else if (steps >= 16) { *p = 14; *q = 9; }
    else if (steps >= 12) { *p = 11; *q = 5; }
    else if (steps >= 10) { *p = 8; *q = 5; }
    else { *p = 7; *q = 4; }
}

static bool sample_lines(Atlas *a, Pointwise *t)
{
    int lp, lq;
    lattice_pq(t->steps, &lp, &lq);
    SampleBucket *b = &t->bucket;
    const int parts = lp * lp + lq * lq, all = PATCH * parts;
    const int low = -lq * PATCH, high = lp * PATCH;
    b->lines = take(&a->arena, (size_t)(high - low + 1), sizeof *b->lines);
    if (!b->lines) return false;
    b->count = 0;
    b->samples = parts;
    const double part = 1. / parts;
    const Point step = {lp * part, lq * part};
    const Matrix m = t->to_form;
    b->step = step;
    b->delta = (Point){m.a * step.x + m.c * step.y, m.b * step.x + m.d * step.y};
    for (int line = low; line <= high; ++line) {
        const int s1 = ceil_div(lq * line, lp), s2 = ceil_div(-lp * line, lq);
        const int start = s1 > s2 ? s1 : s2;
        const int e1 = floor_div(all - 1 + lq * line, lp), e2 = floor_div(all - 1 - lp * line, lq);
        const int end = (e1 < e2 ? e1 : e2) + 1;
        if (start >= end) continue;
        SampleLine *r = b->lines + b->count++;
        if (end - start > ALONG) return false;
        r->x = (lp * start - lq * line + .5) * part;
        r->y = (lq * start + lp * line + .5) * part;
        r->length = end - start;
        r->count = 0;
        for (int i = start; i < end;) {
            const int x = lp * i - lq * line, y = lq * i + lp * line;
            const int column = x / parts, down = y / parts;
            const int nx = i + (parts * (column + 1) - x + lp - 1) / lp;
            const int ny = i + (parts * (down + 1) - y + lq - 1) / lq;
            if (r->count >= 2 * PATCH || (unsigned)column >= PATCH || (unsigned)down >= PATCH) return false;
            const int next = nx < ny ? nx : ny;
            const int seg_end = next < end ? next : end;
            i = next;
            r->pixel[r->count].x = (uint8_t)column;
            r->pixel[r->count].y = (uint8_t)down;
            r->pixel[r->count++].end = (uint16_t)(seg_end - start);
        }
    }
    return true;
}

// Check whole patches against transformed boxes once, simplify single-child
// chains, prune guaranteed empty/occluded regions, fold consecutive constant
// siblings, and precompute per-patch mask/grid transforms for fused SIMD lines.
enum { TILE_OPS = 32, TILE_DEPTH = 8 };
enum { OP_GROUP = 0, OP_GRID = 1, OP_CONST = 2 };
enum { MASK_NONE = 0, MASK_RADIAL_QUAD = 1, MASK_RADIAL_EXACT = 2, MASK_GENERAL = 3 };

typedef struct {
    const Placing *e;
    const Member *child;
    const Grid *grid;
    const Soft *mask_src;
    Matrix from_root;       // root-form -> child's form (for edge clip)
    Matrix clip_from_root;  // root-form -> parent's form (for cut clip)
    Matrix mask_from_root;  // root-form -> mask owner's form (for MASK_GENERAL)
    Matrix to_unit;         // root-form -> child's unit square (for OP_GRID)
    Matrix to_grad;         // root-form -> normalized radial gradient (px, py)
    Point step;             // root_d mapped by from_root
    Point clip_step;        // root_d mapped by clip_from_root
    Point mask_step;        // root_d mapped by mask_from_root
    GridStep stride;
    float gdx, gdy;
    float gbias, ggain;
    unsigned ghalf_power;
    int quad_chunk;
    float alpha;
    Blend mode;
    Pixel const_rgba;       // premultiplied float RGBA for OP_CONST (unscaled by alpha)
    int next;
    uint8_t kind;
    uint8_t mask_kind;
    bool cut, edge, opaque;
    bool sparse;            // enough empty blocks under this patch to test runs of a line
} TileOp;

typedef struct {
    TileOp op[TILE_OPS];
    int count, visits;
} TilePlan;

static inline bool safe_box(Box b)
{
    return nonempty(b) && fabs(b.x0) < 1e30 && fabs(b.y0) < 1e30 && fabs(b.x1) < 1e30 && fabs(b.y1) < 1e30;
}

static Box sample_bounds(Matrix m, Box b)
{
    Box v = mapped_box(m, b);
    // Expand by more than the rounding error of mapping the four corners.
    const double x = fmax(fabs(b.x0), fabs(b.x1)), y = fmax(fabs(b.y0), fabs(b.y1));
    const double dx = 1e-10 * (1 + fabs(m.a) * x + fabs(m.c) * y + fabs(m.e));
    const double dy = 1e-10 * (1 + fabs(m.b) * x + fabs(m.d) * y + fabs(m.f));
    return (Box){v.x0 - dx, v.y0 - dy, v.x1 + dx, v.y1 + dy};
}

static inline uint32_t prefix_rect(const uint32_t *p, int S, int x0, int y0, int x1, int y1)
{
    return p[(size_t)(y1 + 1) * (size_t)S + (size_t)(x1 + 1)]
         - p[(size_t)y0 * (size_t)S + (size_t)(x1 + 1)]
         - p[(size_t)(y1 + 1) * (size_t)S + (size_t)x0]
         + p[(size_t)y0 * (size_t)S + (size_t)x0];
}

// A line of samples is tested in runs of so many. A multiple of the widest vector keeps
// every sample in the same vector or scalar step as without the test.
enum { LINE_RUN = 16, SPARSE_NUM = 5, SPARSE_DEN = 8 };

// Returns 0 = mixed, 1 = guaranteed all transparent, 2 = guaranteed uniform color *val.
// Sets *opaque = true iff every texel in the queried region has alpha == 255.
static int grid_region_info(const Grid *g, Matrix unit, Box below, Box child_box, uint32_t *val, bool *opaque,
                            bool *sparse)
{
    *opaque = false;
    *sparse = false;
    const GridSummary *sm = g->summary;
    if (!sm) return 0;
    const Box clipped = intersect(below, child_box);
    if (!nonempty(clipped)) return 1;
    const Box ub = sample_bounds(unit, clipped);
    const int B = sm->blocks, S = B + 1;
    const double pad = 2.0 / g->side;
    int bx0, bx1, by0, by1;
    if (g->nx == 1) {
        bx0 = (int)floor((ub.x0 - pad) * B);
        bx1 = (int)floor((ub.x1 + pad) * B);
        if (bx0 < 0) bx0 = 0;
        if (bx0 >= B) bx0 = B - 1;
        if (bx1 < 0) bx1 = 0;
        if (bx1 >= B) bx1 = B - 1;
    } else {
        const double sx0 = ub.x0 * g->nx - pad, sx1 = ub.x1 * g->nx + pad;
        if (sx1 - sx0 < 1.0 && floor(sx0) == floor(sx1)) {
            const double f0 = floor(sx0);
            bx0 = (int)floor((sx0 - f0) * B);
            bx1 = (int)floor((sx1 - f0) * B);
            if (bx0 < 0) bx0 = 0;
            if (bx0 >= B) bx0 = B - 1;
            if (bx1 < 0) bx1 = 0;
            if (bx1 >= B) bx1 = B - 1;
        } else { bx0 = 0; bx1 = B - 1; }
    }
    if (g->ny == 1) {
        by0 = (int)floor((ub.y0 - pad) * B);
        by1 = (int)floor((ub.y1 + pad) * B);
        if (by0 < 0) by0 = 0;
        if (by0 >= B) by0 = B - 1;
        if (by1 < 0) by1 = 0;
        if (by1 >= B) by1 = B - 1;
    } else {
        const double sy0 = ub.y0 * g->ny - pad, sy1 = ub.y1 * g->ny + pad;
        if (sy1 - sy0 < 1.0 && floor(sy0) == floor(sy1)) {
            const double f0 = floor(sy0);
            by0 = (int)floor((sy0 - f0) * B);
            by1 = (int)floor((sy1 - f0) * B);
            if (by0 < 0) by0 = 0;
            if (by0 >= B) by0 = B - 1;
            if (by1 < 0) by1 = 0;
            if (by1 >= B) by1 = B - 1;
        } else { by0 = 0; by1 = B - 1; }
    }
    const uint32_t inked = prefix_rect(sm->non_zero, S, bx0, by0, bx1, by1);
    if (inked == 0) return 1;
    // The share of blocks with nothing in them says whether a line is worth testing run by run.
    *sparse = B > 1 && (uint64_t)inked * SPARSE_DEN <=
                           (uint64_t)(bx1 - bx0 + 1) * (uint64_t)(by1 - by0 + 1) * SPARSE_NUM;
    *opaque = (prefix_rect(sm->non_opaque, S, bx0, by0, bx1, by1) == 0);
    if (prefix_rect(sm->non_unif, S, bx0, by0, bx1, by1) == 0 &&
        (bx0 == bx1 || prefix_rect(sm->h_diff, S, bx0 + 1, by0, bx1, by1) == 0) &&
        (by0 == by1 || prefix_rect(sm->v_diff, S, bx0, by0 + 1, bx1, by1) == 0)) {
        *val = sm->val[(size_t)by0 * (size_t)B + (size_t)bx0];
        return 2;
    }
    return 0;
}

static inline Pixel unpack_px(uint32_t px)
{
    return (Pixel){(float)(int)(px & 255) * (1.f / 255.f),
                   (float)(int)((px >> 8) & 255) * (1.f / 255.f),
                   (float)(int)((px >> 16) & 255) * (1.f / 255.f),
                   (float)(int)(px >> 24) * (1.f / 255.f)};
}

static inline float eval_radial_r(float r, float bias, float gain, unsigned hp)
{
    float f = sqrtf(r < 1.f ? r : 1.f);
    if (hp == 3) return bias + gain * (sqrtf(f) * f);
    float res = (hp & 1u) ? sqrtf(f) : 1.f;
    for (unsigned n = hp >> 1; n; n >>= 1) {
        if (n & 1u) res *= f;
        f *= f;
    }
    return bias + gain * res;
}

static inline float eval_radial_norm(float px, float py, float bias, float gain, unsigned hp)
{
    return eval_radial_r(px * px + py * py, bias, gain, hp);
}

static bool classify_tile(TilePlan *out, const Member *form, Matrix from_root, Box root_bounds, Box b, Point root_d,
                          Point d, int depth)
{
    if (depth >= TILE_DEPTH) return false;
    const int group_start = out->count;
    int prev_sib = -1;
    for (const Placing *e = form->first; e; e = e->next) {
        if (++out->visits > 128) return false;
        const bool cut = e->clipped && !contains(e->clip, b);
        if (cut && !nonempty(intersect(e->clip, b))) continue;
        const Member *child = e->child;
        if (!child || !child->form->group) return false;
        const Matrix m = e->local;
        const Box below = sample_bounds(m, b);
        if (!safe_box(below)) return false;
        const bool edge = !contains(child->form->box, below);
        if (edge && !nonempty(intersect(child->form->box, below))) continue;

        float alpha = (float)e->draw->ink.alpha;
        uint8_t mask_kind = MASK_NONE;
        Matrix to_grad = IDENTITY;
        float gdx = 0, gdy = 0, gbias = 0, ggain = 0;
        unsigned ghalf_power = 0;
        int quad_chunk = 0;
        if (e->mask.enabled) {
            const Soft *s = &e->mask;
            const Box mbox = sample_bounds(s->space, b);
            if (s->half_power && safe_box(mbox) && contains(s->box, mbox)) {
                const double inv_dr = 1.0 / s->gradient.dr;
                const Matrix gm = concat(s->inverse, from_root);
                to_grad = (Matrix){
                    gm.a * inv_dr, gm.b * inv_dr, gm.c * inv_dr, gm.d * inv_dr,
                    (gm.e - s->gradient.start.x) * inv_dr, (gm.f - s->gradient.start.y) * inv_dr
                };
                if (!matrix_ok(to_grad)) {
                    mask_kind = MASK_GENERAL;
                } else {
                    const Box gb = sample_bounds(to_grad, root_bounds);
                    const double mx = (gb.x0 <= 0 && gb.x1 >= 0) ? 0 : fmin(fabs(gb.x0), fabs(gb.x1));
                    const double my = (gb.y0 <= 0 && gb.y1 >= 0) ? 0 : fmin(fabs(gb.y0), fabs(gb.y1));
                    const double r_min = mx * mx + my * my;
                    const double hx = fmax(fabs(gb.x0), fabs(gb.x1)), hy = fmax(fabs(gb.y0), fabs(gb.y1));
                    const double r_max = hx * hx + hy * hy;
                    if (r_min >= 1.0) {
                        alpha *= (float)(s->bias + s->gain);
                        mask_kind = MASK_NONE;
                    } else {
                        const float v_lo = eval_radial_r((float)r_min, (float)s->bias, (float)s->gain, s->half_power);
                        const float v_hi = eval_radial_r((float)r_max, (float)s->bias, (float)s->gain, s->half_power);
                        if (fabsf(v_hi - v_lo) <= 2e-4f) {
                            alpha *= 0.5f * (v_lo + v_hi);
                            mask_kind = MASK_NONE;
                        } else {
                            gdx = (float)(to_grad.a * root_d.x + to_grad.c * root_d.y);
                            gdy = (float)(to_grad.b * root_d.x + to_grad.d * root_d.y);
                            gbias = (float)s->bias;
                            ggain = (float)s->gain;
                            ghalf_power = s->half_power;
                            mask_kind = MASK_RADIAL_EXACT;
                            if (r_max <= 1.0) {
                                if (ghalf_power == 4) {
                                    mask_kind = MASK_RADIAL_QUAD;
                                    quad_chunk = ALONG;
                                } else if (r_min > 0.0) {
                                    const double p = 0.5 * ghalf_power;
                                    const double u_min = sqrt(r_min);
                                    const double ds = hypot((double)gdx, (double)gdy);
                                    const double c3 = 0.00802 * fabs(p * (p - 2.0)) * (3.0 + fabs(p - 4.0)) * fabs(s->gain);
                                    const double s3 = (p < 3.0) ? pow(u_min, p - 3.0) : 1.0;
                                    const double k3 = c3 * s3 * ds * ds * ds;
                                    static const int chunks[] = {ALONG, 128, 64, 32, 16};
                                    for (size_t ci = 0; ci < sizeof chunks / sizeof *chunks; ++ci) {
                                        const double len = chunks[ci];
                                        if (k3 * len * len * len <= 2e-5) {
                                            mask_kind = MASK_RADIAL_QUAD;
                                            quad_chunk = chunks[ci];
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                mask_kind = MASK_GENERAL;
            }
        }
        if (alpha == 0.f && mask_kind == MASK_NONE) continue;

        uint8_t op_kind = OP_GROUP;
        uint32_t const_px = 0;
        bool is_opaque = false, is_sparse = false;
        const Grid *use_g = child->grid.side ? &child->grid : NULL;
        if (use_g) {
            const int rk = grid_region_info(use_g, child->unit, below, child->form->box, &const_px, &is_opaque, &is_sparse);
            if (rk == 1) continue;
            op_kind = (rk == 2) ? OP_CONST : OP_GRID;
        }

        const Blend mode = e->draw->ink.mode;
        const bool unclipped = !cut && !edge && mask_kind == MASK_NONE;

        // Exact opaque occlusion culling: an unclipped Normal opaque layer completely hides
        // every earlier sibling in this group.
        if (op_kind != OP_GROUP && is_opaque && unclipped && mode == NORMAL && alpha == 1.f) {
            out->count = group_start;
            prev_sib = -1;
        }

        // Exact constant folding: merge consecutive unclipped constant siblings once per patch.
        if (op_kind == OP_CONST && unclipped && prev_sib >= group_start &&
            out->op[prev_sib].kind == OP_CONST && !out->op[prev_sib].cut && !out->op[prev_sib].edge &&
            out->op[prev_sib].mask_kind == MASK_NONE) {
            TileOp *prev = out->op + prev_sib;
            const Pixel dst = times(prev->const_rgba, prev->alpha);
            const Pixel src = times(unpack_px(const_px), alpha);
            prev->const_rgba = over(dst, src, mode);
            prev->alpha = 1.f;
            prev->opaque = (prev->const_rgba.a >= 1.f - 1e-6f);
            continue;
        }

        if (out->count >= TILE_OPS) return false;
        const int self_idx = out->count++;
        const Matrix child_from_root = concat(m, from_root);
        const Point child_step = {child_from_root.a * root_d.x + child_from_root.c * root_d.y,
                                  child_from_root.b * root_d.x + child_from_root.d * root_d.y};
        TileOp *op = out->op + self_idx;
        *op = (TileOp){
            .e = e,
            .child = child,
            .grid = use_g,
            .mask_src = &e->mask,
            .from_root = child_from_root,
            .clip_from_root = from_root,
            .mask_from_root = from_root,
            .to_grad = to_grad,
            .step = child_step,
            .clip_step = d,
            .mask_step = d,
            .gdx = gdx,
            .gdy = gdy,
            .gbias = gbias,
            .ggain = ggain,
            .ghalf_power = ghalf_power,
            .quad_chunk = quad_chunk,
            .alpha = alpha,
            .mode = mode,
            .const_rgba = op_kind == OP_CONST ? unpack_px(const_px) : (Pixel){0},
            .kind = op_kind,
            .mask_kind = mask_kind,
            .cut = cut,
            .edge = edge,
            .opaque = is_opaque && unclipped && alpha == 1.f,
            .sparse = op_kind == OP_GRID && is_sparse,
        };
        if (op_kind == OP_GRID) {
            op->to_unit = concat(child->unit, child_from_root);
            op->stride = grid_step(use_g, op->to_unit, root_d);
        } else if (op_kind == OP_GROUP) {
            if (!classify_tile(out, child, child_from_root, root_bounds, below, root_d, child_step, depth + 1))
                return false;
            const int end_idx = out->count;
            if (end_idx == self_idx + 1) {
                out->count = self_idx;
                continue;
            }
            TileOp *first_ch = out->op + self_idx + 1;
            if (first_ch->next == end_idx && !cut && !edge &&
                (mask_kind == MASK_NONE || first_ch->mask_kind == MASK_NONE)) {
                first_ch->alpha *= alpha;
                first_ch->mode = mode;
                first_ch->opaque = first_ch->opaque && (mask_kind == MASK_NONE) && alpha == 1.f;
                if (mask_kind != MASK_NONE) {
                    first_ch->mask_kind = mask_kind;
                    first_ch->mask_src = &e->mask;
                    first_ch->mask_from_root = from_root;
                    first_ch->mask_step = d;
                    first_ch->to_grad = to_grad;
                    first_ch->gdx = gdx;
                    first_ch->gdy = gdy;
                    first_ch->gbias = gbias;
                    first_ch->ggain = ggain;
                    first_ch->ghalf_power = ghalf_power;
                    first_ch->quad_chunk = quad_chunk;
                }
                const int shifted = end_idx - (self_idx + 1);
                memmove(out->op + self_idx, out->op + self_idx + 1, (size_t)shifted * sizeof *op);
                out->count = end_idx - 1;
                for (int j = self_idx; j < out->count; ++j) out->op[j].next -= 1;

                // Post-collapse occlusion or constant-fold into previous sibling!
                TileOp *cur = out->op + self_idx;
                const bool cur_unclipped = !cur->cut && !cur->edge && cur->mask_kind == MASK_NONE;
                if (cur->kind != OP_GROUP && cur->opaque && cur_unclipped && cur->mode == NORMAL &&
                    self_idx > group_start) {
                    out->op[group_start] = *cur;
                    out->op[group_start].next = group_start + 1;
                    out->count = group_start + 1;
                    prev_sib = group_start;
                    continue;
                }
                if (cur->kind == OP_CONST && cur_unclipped && prev_sib >= group_start &&
                    out->op[prev_sib].kind == OP_CONST && !out->op[prev_sib].cut && !out->op[prev_sib].edge &&
                    out->op[prev_sib].mask_kind == MASK_NONE) {
                    TileOp *prev = out->op + prev_sib;
                    const Pixel dst = times(prev->const_rgba, prev->alpha);
                    const Pixel src = times(cur->const_rgba, cur->alpha);
                    prev->const_rgba = over(dst, src, cur->mode);
                    prev->alpha = 1.f;
                    prev->opaque = (prev->const_rgba.a >= 1.f - 1e-6f);
                    out->count = self_idx;
                    continue;
                }
                prev_sib = self_idx;
                continue;
            }
        }
        out->op[self_idx].next = out->count;
        prev_sib = self_idx;
    }
    return true;
}

static void fill_radial_mask(const TileOp *op, Point root_p, int from, int to, float scale, float *restrict out)
{
    const Point c = map(op->to_grad, root_p.x, root_p.y);
    const float x = (float)c.x, y = (float)c.y, dx = op->gdx, dy = op->gdy;
    const float bias = op->gbias * scale, gain = op->ggain * scale;
    const unsigned hp = op->ghalf_power;
    if (op->mask_kind == MASK_RADIAL_QUAD) {
        const int chunk = op->quad_chunk;
        for (int i0 = from; i0 < to; i0 += chunk) {
            const int i1 = i0 + chunk < to ? i0 + chunk : to;
            const int len = i1 - i0;
            if (len <= 3) {
                for (int i = i0; i < i1; ++i)
                    out[i] = eval_radial_norm(x + (float)i * dx, y + (float)i * dy, bias, gain, hp);
                continue;
            }
            const int im = i0 + (len >> 1), i2 = i1 - 1;
            const float f0 = eval_radial_norm(x + (float)i0 * dx, y + (float)i0 * dy, bias, gain, hp);
            const float f1 = eval_radial_norm(x + (float)im * dx, y + (float)im * dy, bias, gain, hp);
            const float f2 = eval_radial_norm(x + (float)i2 * dx, y + (float)i2 * dy, bias, gain, hp);
            const float h1 = (float)(im - i0), h2 = (float)(i2 - im), h12 = (float)(i2 - i0);
            const float d01 = (f1 - f0) / h1, d12 = (f2 - f1) / h2;
            const float c2 = (d12 - d01) / h12, c1 = d01 - c2 * h1, c0 = f0;
            int j = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
            const __m256 vc0 = _mm256_set1_ps(c0), vc1 = _mm256_set1_ps(c1), vc2 = _mm256_set1_ps(c2);
            const __m256 v8 = _mm256_set1_ps(8.f);
            __m256 vj = _mm256_setr_ps(0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f);
            for (; j + 8 <= len; j += 8) {
                const __m256 vm = _mm256_add_ps(vc0, _mm256_mul_ps(vj, _mm256_add_ps(vc1, _mm256_mul_ps(vj, vc2))));
                _mm256_storeu_ps(out + i0 + j, vm);
                vj = _mm256_add_ps(vj, v8);
            }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
            const float32x4_t vc0 = vdupq_n_f32(c0), vc1 = vdupq_n_f32(c1), vc2 = vdupq_n_f32(c2);
            const float32x4_t v4 = vdupq_n_f32(4.f);
            float32x4_t vj = {0.f, 1.f, 2.f, 3.f};
            for (; j + 4 <= len; j += 4) {
                const float32x4_t vm = vaddq_f32(vc0, vmulq_f32(vj, vaddq_f32(vc1, vmulq_f32(vj, vc2))));
                vst1q_f32(out + i0 + j, vm);
                vj = vaddq_f32(vj, v4);
            }
#endif
            for (; j < len; ++j) {
                const float fj = (float)j;
                out[i0 + j] = c0 + fj * (c1 + fj * c2);
            }
        }
        return;
    }
    int i = from;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    if (hp == 3) {
        const __m256 vx = _mm256_set1_ps(x), vy = _mm256_set1_ps(y);
        const __m256 vdx = _mm256_set1_ps(dx), vdy = _mm256_set1_ps(dy);
        const __m256 vbias = _mm256_set1_ps(bias), vgain = _mm256_set1_ps(gain);
        const __m256 vone = _mm256_set1_ps(1.f), v8 = _mm256_set1_ps(8.f);
        __m256 vi = _mm256_add_ps(_mm256_set1_ps((float)i), _mm256_setr_ps(0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f));
        for (; i + 8 <= to; i += 8) {
            const __m256 px = _mm256_add_ps(vx, _mm256_mul_ps(vi, vdx));
            const __m256 py = _mm256_add_ps(vy, _mm256_mul_ps(vi, vdy));
            const __m256 r = _mm256_add_ps(_mm256_mul_ps(px, px), _mm256_mul_ps(py, py));
            const __m256 f = _mm256_sqrt_ps(_mm256_min_ps(r, vone));
            const __m256 vm = _mm256_add_ps(vbias, _mm256_mul_ps(vgain, _mm256_mul_ps(_mm256_sqrt_ps(f), f)));
            _mm256_storeu_ps(out + i, vm);
            vi = _mm256_add_ps(vi, v8);
        }
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    if (hp == 3) {
        const float32x4_t vx = vdupq_n_f32(x), vy = vdupq_n_f32(y);
        const float32x4_t vdx = vdupq_n_f32(dx), vdy = vdupq_n_f32(dy);
        const float32x4_t vbias = vdupq_n_f32(bias), vgain = vdupq_n_f32(gain);
        const float32x4_t vone = vdupq_n_f32(1.f), v4 = vdupq_n_f32(4.f);
        float32x4_t vi = vaddq_f32(vdupq_n_f32((float)i), (float32x4_t){0.f, 1.f, 2.f, 3.f});
        for (; i + 4 <= to; i += 4) {
            const float32x4_t px = vaddq_f32(vx, vmulq_f32(vi, vdx));
            const float32x4_t py = vaddq_f32(vy, vmulq_f32(vi, vdy));
            const float32x4_t r = vaddq_f32(vmulq_f32(px, px), vmulq_f32(py, py));
            const float32x4_t f = vsqrtq_f32(vminq_f32(r, vone));
            const float32x4_t vm = vaddq_f32(vbias, vmulq_f32(vgain, vmulq_f32(vsqrtq_f32(f), f)));
            vst1q_f32(out + i, vm);
            vi = vaddq_f32(vi, v4);
        }
    }
#endif
    for (; i < to; ++i) out[i] = eval_radial_norm(x + (float)i * dx, y + (float)i * dy, bias, gain, hp);
}

#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
static inline void blend_avx2(__m256 sr, __m256 sg, __m256 sb, __m256 sa,
                              float *restrict drp, float *restrict dgp, float *restrict dbp, float *restrict dap,
                              int i, Blend mode)
{
    const __m256 vone = _mm256_set1_ps(1.f);
    __m256 dr = _mm256_loadu_ps(drp + i), dg = _mm256_loadu_ps(dgp + i);
    __m256 db = _mm256_loadu_ps(dbp + i), da = _mm256_loadu_ps(dap + i);
    if (mode == DIFFERENCE) {
        const __m256 vp = _mm256_sub_ps(vone, sa), vq = _mm256_sub_ps(vone, da);
        const __m256 vsign = _mm256_set1_ps(-0.f);
        dr = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(sr, vq), _mm256_mul_ps(dr, vp)),
                           _mm256_andnot_ps(vsign, _mm256_sub_ps(_mm256_mul_ps(sr, da), _mm256_mul_ps(dr, sa))));
        dg = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(sg, vq), _mm256_mul_ps(dg, vp)),
                           _mm256_andnot_ps(vsign, _mm256_sub_ps(_mm256_mul_ps(sg, da), _mm256_mul_ps(dg, sa))));
        db = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(sb, vq), _mm256_mul_ps(db, vp)),
                           _mm256_andnot_ps(vsign, _mm256_sub_ps(_mm256_mul_ps(sb, da), _mm256_mul_ps(db, sa))));
        da = _mm256_add_ps(sa, _mm256_mul_ps(da, vp));
    } else if (mode == MULTIPLY) {
        const __m256 vp = _mm256_sub_ps(vone, sa), vq = _mm256_sub_ps(vone, da);
        dr = _mm256_add_ps(_mm256_mul_ps(sr, _mm256_add_ps(vq, dr)), _mm256_mul_ps(dr, vp));
        dg = _mm256_add_ps(_mm256_mul_ps(sg, _mm256_add_ps(vq, dg)), _mm256_mul_ps(dg, vp));
        db = _mm256_add_ps(_mm256_mul_ps(sb, _mm256_add_ps(vq, db)), _mm256_mul_ps(db, vp));
        da = _mm256_add_ps(sa, _mm256_mul_ps(da, vp));
    } else if (mode == SCREEN) {
        dr = _mm256_add_ps(dr, _mm256_sub_ps(sr, _mm256_mul_ps(sr, dr)));
        dg = _mm256_add_ps(dg, _mm256_sub_ps(sg, _mm256_mul_ps(sg, dg)));
        db = _mm256_add_ps(db, _mm256_sub_ps(sb, _mm256_mul_ps(sb, db)));
        da = _mm256_add_ps(da, _mm256_sub_ps(sa, _mm256_mul_ps(sa, da)));
    } else if (mode == NORMAL) {
        const __m256 vp = _mm256_sub_ps(vone, sa);
        dr = _mm256_add_ps(sr, _mm256_mul_ps(dr, vp));
        dg = _mm256_add_ps(sg, _mm256_mul_ps(dg, vp));
        db = _mm256_add_ps(sb, _mm256_mul_ps(db, vp));
        da = _mm256_add_ps(sa, _mm256_mul_ps(da, vp));
    } else {
        const __m256 vp = _mm256_sub_ps(vone, sa), vq = _mm256_sub_ps(vone, da);
        const __m256 vmost = _mm256_mul_ps(sa, da);
        const __m256 vc30 = _mm256_set1_ps(.3f), vc59 = _mm256_set1_ps(.59f), vc11 = _mm256_set1_ps(.11f);
        const __m256 vlight = _mm256_mul_ps(
            _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vc30, sr), _mm256_mul_ps(vc59, sg)), _mm256_mul_ps(vc11, sb)), da);
        const __m256 vmore = _mm256_sub_ps(vlight, _mm256_mul_ps(
            _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(vc30, dr), _mm256_mul_ps(vc59, dg)), _mm256_mul_ps(vc11, db)), sa));
        const __m256 vr = _mm256_add_ps(_mm256_mul_ps(dr, sa), vmore);
        const __m256 vg = _mm256_add_ps(_mm256_mul_ps(dg, sa), vmore);
        const __m256 vb = _mm256_add_ps(_mm256_mul_ps(db, sa), vmore);
        const __m256 vlow = _mm256_min_ps(_mm256_min_ps(vr, vg), vb);
        const __m256 vhigh = _mm256_max_ps(_mm256_max_ps(vr, vg), vb);
        const __m256 vzero = _mm256_setzero_ps(), veps = _mm256_set1_ps(1e-20f);
        const __m256 vup = _mm256_blendv_ps(vone,
            _mm256_div_ps(vlight, _mm256_add_ps(_mm256_sub_ps(vlight, vlow), veps)),
            _mm256_cmp_ps(vlow, vzero, _CMP_LT_OQ));
        const __m256 vdn = _mm256_blendv_ps(vone,
            _mm256_div_ps(_mm256_sub_ps(vmost, vlight), _mm256_add_ps(_mm256_sub_ps(vhigh, vlight), veps)),
            _mm256_cmp_ps(vhigh, vmost, _CMP_GT_OQ));
        const __m256 vboth = _mm256_mul_ps(vup, vdn);
        dr = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(sr, vq), _mm256_mul_ps(dr, vp)),
                           _mm256_add_ps(vlight, _mm256_mul_ps(_mm256_sub_ps(vr, vlight), vboth)));
        dg = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(sg, vq), _mm256_mul_ps(dg, vp)),
                           _mm256_add_ps(vlight, _mm256_mul_ps(_mm256_sub_ps(vg, vlight), vboth)));
        db = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(sb, vq), _mm256_mul_ps(db, vp)),
                           _mm256_add_ps(vlight, _mm256_mul_ps(_mm256_sub_ps(vb, vlight), vboth)));
        da = _mm256_add_ps(sa, _mm256_mul_ps(da, vp));
    }
    _mm256_storeu_ps(drp + i, dr);
    _mm256_storeu_ps(dgp + i, dg);
    _mm256_storeu_ps(dbp + i, db);
    _mm256_storeu_ps(dap + i, da);
}
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
static inline void blend_neon(float32x4_t sr, float32x4_t sg, float32x4_t sb, float32x4_t sa,
                              float *restrict drp, float *restrict dgp, float *restrict dbp, float *restrict dap,
                              int i, Blend mode)
{
    const float32x4_t vone = vdupq_n_f32(1.f);
    float32x4_t dr = vld1q_f32(drp + i), dg = vld1q_f32(dgp + i);
    float32x4_t db = vld1q_f32(dbp + i), da = vld1q_f32(dap + i);
    if (mode == DIFFERENCE) {
        const float32x4_t vp = vsubq_f32(vone, sa), vq = vsubq_f32(vone, da);
        dr = vaddq_f32(vaddq_f32(vmulq_f32(sr, vq), vmulq_f32(dr, vp)),
                       vabsq_f32(vsubq_f32(vmulq_f32(sr, da), vmulq_f32(dr, sa))));
        dg = vaddq_f32(vaddq_f32(vmulq_f32(sg, vq), vmulq_f32(dg, vp)),
                       vabsq_f32(vsubq_f32(vmulq_f32(sg, da), vmulq_f32(dg, sa))));
        db = vaddq_f32(vaddq_f32(vmulq_f32(sb, vq), vmulq_f32(db, vp)),
                       vabsq_f32(vsubq_f32(vmulq_f32(sb, da), vmulq_f32(db, sa))));
        da = vaddq_f32(sa, vmulq_f32(da, vp));
    } else if (mode == MULTIPLY) {
        const float32x4_t vp = vsubq_f32(vone, sa), vq = vsubq_f32(vone, da);
        dr = vaddq_f32(vmulq_f32(sr, vaddq_f32(vq, dr)), vmulq_f32(dr, vp));
        dg = vaddq_f32(vmulq_f32(sg, vaddq_f32(vq, dg)), vmulq_f32(dg, vp));
        db = vaddq_f32(vmulq_f32(sb, vaddq_f32(vq, db)), vmulq_f32(db, vp));
        da = vaddq_f32(sa, vmulq_f32(da, vp));
    } else if (mode == SCREEN) {
        dr = vaddq_f32(dr, vsubq_f32(sr, vmulq_f32(sr, dr)));
        dg = vaddq_f32(dg, vsubq_f32(sg, vmulq_f32(sg, dg)));
        db = vaddq_f32(db, vsubq_f32(sb, vmulq_f32(sb, db)));
        da = vaddq_f32(da, vsubq_f32(sa, vmulq_f32(sa, da)));
    } else if (mode == NORMAL) {
        const float32x4_t vp = vsubq_f32(vone, sa);
        dr = vaddq_f32(sr, vmulq_f32(dr, vp));
        dg = vaddq_f32(sg, vmulq_f32(dg, vp));
        db = vaddq_f32(sb, vmulq_f32(db, vp));
        da = vaddq_f32(sa, vmulq_f32(da, vp));
    } else {
        const float32x4_t vp = vsubq_f32(vone, sa), vq = vsubq_f32(vone, da);
        const float32x4_t vmost = vmulq_f32(sa, da);
        const float32x4_t vc30 = vdupq_n_f32(.3f), vc59 = vdupq_n_f32(.59f), vc11 = vdupq_n_f32(.11f);
        const float32x4_t vlight = vmulq_f32(
            vaddq_f32(vaddq_f32(vmulq_f32(vc30, sr), vmulq_f32(vc59, sg)), vmulq_f32(vc11, sb)), da);
        const float32x4_t vmore = vsubq_f32(vlight, vmulq_f32(
            vaddq_f32(vaddq_f32(vmulq_f32(vc30, dr), vmulq_f32(vc59, dg)), vmulq_f32(vc11, db)), sa));
        const float32x4_t vr = vaddq_f32(vmulq_f32(dr, sa), vmore);
        const float32x4_t vg = vaddq_f32(vmulq_f32(dg, sa), vmore);
        const float32x4_t vb = vaddq_f32(vmulq_f32(db, sa), vmore);
        const float32x4_t vlow = vminq_f32(vminq_f32(vr, vg), vb);
        const float32x4_t vhigh = vmaxq_f32(vmaxq_f32(vr, vg), vb);
        const float32x4_t vzero = vdupq_n_f32(0.f), veps = vdupq_n_f32(1e-20f);
        const float32x4_t vup = vbslq_f32(vcltq_f32(vlow, vzero),
            vdivq_f32(vlight, vaddq_f32(vsubq_f32(vlight, vlow), veps)), vone);
        const float32x4_t vdn = vbslq_f32(vcgtq_f32(vhigh, vmost),
            vdivq_f32(vsubq_f32(vmost, vlight), vaddq_f32(vsubq_f32(vhigh, vlight), veps)), vone);
        const float32x4_t vboth = vmulq_f32(vup, vdn);
        dr = vaddq_f32(vaddq_f32(vmulq_f32(sr, vq), vmulq_f32(dr, vp)),
                       vaddq_f32(vlight, vmulq_f32(vsubq_f32(vr, vlight), vboth)));
        dg = vaddq_f32(vaddq_f32(vmulq_f32(sg, vq), vmulq_f32(dg, vp)),
                       vaddq_f32(vlight, vmulq_f32(vsubq_f32(vg, vlight), vboth)));
        db = vaddq_f32(vaddq_f32(vmulq_f32(sb, vq), vmulq_f32(db, vp)),
                       vaddq_f32(vlight, vmulq_f32(vsubq_f32(vb, vlight), vboth)));
        da = vaddq_f32(sa, vmulq_f32(da, vp));
    }
    vst1q_f32(drp + i, dr);
    vst1q_f32(dgp + i, dg);
    vst1q_f32(dbp + i, db);
    vst1q_f32(dap + i, da);
}
#endif

static inline void blend_scalar_one(float sr, float sg, float sb, float sa,
                                    float *restrict drp, float *restrict dgp, float *restrict dbp, float *restrict dap,
                                    int i, Blend mode)
{
    const float dr = drp[i], dg = dgp[i], db = dbp[i], da = dap[i];
    if (mode == DIFFERENCE) {
        const float p = 1 - sa, q = 1 - da;
        drp[i] = sr * q + dr * p + fabsf(sr * da - dr * sa);
        dgp[i] = sg * q + dg * p + fabsf(sg * da - dg * sa);
        dbp[i] = sb * q + db * p + fabsf(sb * da - db * sa);
        dap[i] = sa + da * p;
    } else if (mode == MULTIPLY) {
        const float p = 1 - sa, q = 1 - da;
        drp[i] = sr * (q + dr) + dr * p;
        dgp[i] = sg * (q + dg) + dg * p;
        dbp[i] = sb * (q + db) + db * p;
        dap[i] = sa + da * p;
    } else if (mode == SCREEN) {
        drp[i] = dr + sr - sr * dr;
        dgp[i] = dg + sg - sg * dg;
        dbp[i] = db + sb - sb * db;
        dap[i] = da + sa - sa * da;
    } else if (mode == NORMAL) {
        const float p = 1 - sa;
        drp[i] = sr + dr * p;
        dgp[i] = sg + dg * p;
        dbp[i] = sb + db * p;
        dap[i] = sa + da * p;
    } else if (mode == LUMINOSITY) {
        const float p = 1 - sa, q = 1 - da, most = sa * da;
        const float light = (.3f * sr + .59f * sg + .11f * sb) * da;
        const float more = light - (.3f * dr + .59f * dg + .11f * db) * sa;
        const float r = dr * sa + more, g = dg * sa + more, b = db * sa + more;
        const float low = lesser(lesser(r, g), b), high = greater(greater(r, g), b);
        const float up = low < 0 ? light / (light - low + 1e-20f) : 1;
        const float both = up * (high > most ? (most - light) / (high - light + 1e-20f) : 1);
        drp[i] = sr * q + dr * p + light + (r - light) * both;
        dgp[i] = sg * q + dg * p + light + (g - light) * both;
        dbp[i] = sb * q + db * p + light + (b - light) * both;
        dap[i] = sa + da * p;
    } else {
        const Pixel p = over((Pixel){dr, dg, db, da}, (Pixel){sr, sg, sb, sa}, mode);
        drp[i] = p.r, dgp[i] = p.g, dbp[i] = p.b, dap[i] = p.a;
    }
}

static inline bool fast_mode(Blend mode)
{
    return mode == NORMAL || mode == MULTIPLY || mode == SCREEN || mode == DIFFERENCE || mode == LUMINOSITY;
}

// Where the first of a line's samples falls in a grid, in turns
static inline void grid_origin(const TileOp *op, Point root_p, Point root_d, int from, uint32_t *x0, uint32_t *y0)
{
    const Grid *g = op->grid;
    const GridStep *step = &op->stride;
    const Point q = map(op->to_unit, root_p.x + from * root_d.x, root_p.y + from * root_d.y);
    *x0 = turns(q.x * step->kx + (g->nx == 1 ? 0x1p15 : 0));
    *y0 = turns(q.y * step->ky + (g->ny == 1 ? 0x1p15 : 0));
}

// The points of a grid under n samples from there on
static inline void gather_at(const TileOp *op, uint32_t x0, uint32_t y0, int n, uint32_t *restrict v)
{
    const Grid *g = op->grid;
    const GridStep *step = &op->stride;
    const uint32_t dx = step->dx, dy = step->dy;
    const int bits = step->bits, down = 32 - bits;
    const uint32_t *restrict pts = g->points;
    int k = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    {
        const __m256i v07 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i vx = _mm256_add_epi32(_mm256_set1_epi32((int)x0), _mm256_mullo_epi32(v07, _mm256_set1_epi32((int)dx)));
        __m256i vy = _mm256_add_epi32(_mm256_set1_epi32((int)y0), _mm256_mullo_epi32(v07, _mm256_set1_epi32((int)dy)));
        const __m256i vdx8 = _mm256_set1_epi32((int)(dx << 3));
        const __m256i vdy8 = _mm256_set1_epi32((int)(dy << 3));
        const __m256i vmask3 = _mm256_set1_epi32(3);
        const int shift_row = bits - 2;
        for (; k + 8 <= n; k += 8) {
            const __m256i ix = _mm256_srli_epi32(vx, down);
            const __m256i iy = _mm256_srli_epi32(vy, down);
            const __m256i blk = _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(iy, 2), shift_row),
                                                _mm256_srli_epi32(ix, 2));
            const __m256i loc = _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(iy, vmask3), 2),
                                                _mm256_and_si256(ix, vmask3));
            _mm256_storeu_si256((__m256i *)(v + k), _mm256_or_si256(_mm256_slli_epi32(blk, 4), loc));
            vx = _mm256_add_epi32(vx, vdx8);
            vy = _mm256_add_epi32(vy, vdy8);
        }
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    {
        const uint32x4_t v03 = {0u, 1u, 2u, 3u};
        uint32x4_t vx = vaddq_u32(vdupq_n_u32(x0), vmulq_u32(v03, vdupq_n_u32(dx)));
        uint32x4_t vy = vaddq_u32(vdupq_n_u32(y0), vmulq_u32(v03, vdupq_n_u32(dy)));
        const uint32x4_t vdx4 = vdupq_n_u32(dx << 2);
        const uint32x4_t vdy4 = vdupq_n_u32(dy << 2);
        const uint32x4_t vmask3 = vdupq_n_u32(3u);
        const int32x4_t vdown = vdupq_n_s32(-down);
        const int32x4_t vrow = vdupq_n_s32(bits - 2);
        for (; k + 4 <= n; k += 4) {
            const uint32x4_t ix = vshlq_u32(vx, vdown);
            const uint32x4_t iy = vshlq_u32(vy, vdown);
            const uint32x4_t blk = vorrq_u32(vshlq_u32(vshrq_n_u32(iy, 2), vrow), vshrq_n_u32(ix, 2));
            const uint32x4_t loc = vorrq_u32(vshlq_n_u32(vandq_u32(iy, vmask3), 2), vandq_u32(ix, vmask3));
            vst1q_u32(v + k, vorrq_u32(vshlq_n_u32(blk, 4), loc));
            vx = vaddq_u32(vx, vdx4);
            vy = vaddq_u32(vy, vdy4);
        }
    }
#endif
    for (; k < n; ++k) {
        const uint32_t x = (x0 + (uint32_t)k * dx) >> down, y = (y0 + (uint32_t)k * dy) >> down;
        v[k] = (((y >> 2) << (bits - 2) | (x >> 2)) << 4) | ((y & 3) << 2) | (x & 3);
    }
    int g_i = 0;
    for (; g_i + 16 < n; ++g_i) {
        __builtin_prefetch(pts + v[g_i + 16], 0, 1);
        v[g_i] = pts[v[g_i]];
    }
    for (; g_i < n; ++g_i) v[g_i] = pts[v[g_i]];
}

static inline void gather_grid_texels(const TileOp *op, Point root_p, Point root_d, int from, int n, uint32_t *restrict v)
{
    uint32_t x0, y0;
    grid_origin(op, root_p, root_d, from, &x0, &y0);
    gather_at(op, x0, y0, n, v);
}

// Whether n samples from a place, a step apart, all fall in blocks with nothing in them.
// The samples lie between the first and the last unless the turn wraps on the way.
static inline bool run_empty(const GridSummary *sm, int shift, uint32_t xa, uint32_t ya, uint32_t dx, uint32_t dy, int n)
{
    const int64_t xb = (int64_t)xa + (int64_t)(int32_t)dx * (n - 1), yb = (int64_t)ya + (int64_t)(int32_t)dy * (n - 1);
    if ((uint64_t)xb >> 32 || (uint64_t)yb >> 32) return false;
    const uint32_t xl = (uint32_t)xb, yl = (uint32_t)yb;
    const int bx0 = (int)((xa < xl ? xa : xl) >> shift), bx1 = (int)((xa < xl ? xl : xa) >> shift);
    const int by0 = (int)((ya < yl ? ya : yl) >> shift), by1 = (int)((ya < yl ? yl : ya) >> shift);
    return prefix_rect(sm->non_zero, sm->blocks + 1, bx0, by0, bx1, by1) == 0;
}

static __attribute__((noinline)) void apply_grid_leaf_masked(const TileOp *op, Point root_p, Point root_d,
                                                             int from, int to, bool bare, Row *restrict out)
{
    const float base_scale = op->alpha * (1.f / 255.f);
    float veil_buf[ALONG];
    if (op->mask_kind == MASK_RADIAL_QUAD || op->mask_kind == MASK_RADIAL_EXACT) {
        fill_radial_mask(op, root_p, from, to, base_scale, veil_buf);
    } else {
        const Point mp = map(op->mask_from_root, root_p.x, root_p.y);
        opacities(op->mask_src, mp, op->mask_step, from, to, veil_buf);
        for (int i = from; i < to; ++i) veil_buf[i] *= base_scale;
    }
    uint32_t v[ALONG];
    gather_grid_texels(op, root_p, root_d, from, to - from, v);
    float *restrict dr = out->r, *restrict dg = out->g, *restrict db = out->b, *restrict da = out->a;
    const Blend mode = op->mode;
    int i = from;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    if (bare || fast_mode(mode)) {
        const __m256i vmask255 = _mm256_set1_epi32(255);
        for (; i + 8 <= to; i += 8) {
            const __m256i vpx = _mm256_loadu_si256((const __m256i *)(v + (i - from)));
            const __m256 vm = _mm256_loadu_ps(veil_buf + i);
            const __m256 sr = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(vpx, vmask255)), vm);
            const __m256 sg = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(vpx, 8), vmask255)), vm);
            const __m256 sb = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(vpx, 16), vmask255)), vm);
            const __m256 sa = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(vpx, 24)), vm);
            if (bare) {
                _mm256_storeu_ps(dr + i, sr); _mm256_storeu_ps(dg + i, sg);
                _mm256_storeu_ps(db + i, sb); _mm256_storeu_ps(da + i, sa);
            } else blend_avx2(sr, sg, sb, sa, dr, dg, db, da, i, mode);
        }
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    if (bare || fast_mode(mode)) {
        const uint32x4_t vmask255 = vdupq_n_u32(255u);
        for (; i + 4 <= to; i += 4) {
            const uint32x4_t vpx = vld1q_u32(v + (i - from));
            const float32x4_t vm = vld1q_f32(veil_buf + i);
            const float32x4_t sr = vmulq_f32(vcvtq_f32_u32(vandq_u32(vpx, vmask255)), vm);
            const float32x4_t sg = vmulq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32(vpx, 8), vmask255)), vm);
            const float32x4_t sb = vmulq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32(vpx, 16), vmask255)), vm);
            const float32x4_t sa = vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(vpx, 24)), vm);
            if (bare) {
                vst1q_f32(dr + i, sr); vst1q_f32(dg + i, sg);
                vst1q_f32(db + i, sb); vst1q_f32(da + i, sa);
            } else blend_neon(sr, sg, sb, sa, dr, dg, db, da, i, mode);
        }
    }
#endif
    for (; i < to; ++i) {
        const uint32_t px = v[i - from];
        const float m = veil_buf[i];
        const float sr = (float)(int)(px & 255) * m;
        const float sg = (float)(int)((px >> 8) & 255) * m;
        const float sb = (float)(int)((px >> 16) & 255) * m;
        const float sa = (float)(int)(px >> 24) * m;
        if (bare) { dr[i] = sr; dg[i] = sg; db[i] = sb; da[i] = sa; }
        else blend_scalar_one(sr, sg, sb, sa, dr, dg, db, da, i, mode);
    }
}

// The points v of a grid at samples from..to of a line, laid on the row or, if bare, put there
static inline void lay_grid_points(const uint32_t *restrict v, int from, int to, bool bare, Blend mode, float base_scale,
                                   Row *restrict out)
{
    float *restrict dr = out->r, *restrict dg = out->g, *restrict db = out->b, *restrict da = out->a;
    int i = from;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    if (bare || fast_mode(mode)) {
        const __m256i vmask255 = _mm256_set1_epi32(255);
        const __m256 vscale = _mm256_set1_ps(base_scale);
        if (bare) {
            for (; i + 8 <= to; i += 8) {
                const __m256i vpx = _mm256_loadu_si256((const __m256i *)(v + (i - from)));
                _mm256_storeu_ps(dr + i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(vpx, vmask255)), vscale));
                _mm256_storeu_ps(dg + i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(vpx, 8), vmask255)), vscale));
                _mm256_storeu_ps(db + i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(vpx, 16), vmask255)), vscale));
                _mm256_storeu_ps(da + i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(vpx, 24)), vscale));
            }
        } else {
            for (; i + 8 <= to; i += 8) {
                const __m256i vpx = _mm256_loadu_si256((const __m256i *)(v + (i - from)));
                const __m256 sr = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(vpx, vmask255)), vscale);
                const __m256 sg = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(vpx, 8), vmask255)), vscale);
                const __m256 sb = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(vpx, 16), vmask255)), vscale);
                const __m256 sa = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(vpx, 24)), vscale);
                blend_avx2(sr, sg, sb, sa, dr, dg, db, da, i, mode);
            }
        }
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    if (bare || fast_mode(mode)) {
        const uint32x4_t vmask255 = vdupq_n_u32(255u);
        const float32x4_t vscale = vdupq_n_f32(base_scale);
        if (bare) {
            for (; i + 4 <= to; i += 4) {
                const uint32x4_t vpx = vld1q_u32(v + (i - from));
                vst1q_f32(dr + i, vmulq_f32(vcvtq_f32_u32(vandq_u32(vpx, vmask255)), vscale));
                vst1q_f32(dg + i, vmulq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32(vpx, 8), vmask255)), vscale));
                vst1q_f32(db + i, vmulq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32(vpx, 16), vmask255)), vscale));
                vst1q_f32(da + i, vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(vpx, 24)), vscale));
            }
        } else {
            for (; i + 4 <= to; i += 4) {
                const uint32x4_t vpx = vld1q_u32(v + (i - from));
                const float32x4_t sr = vmulq_f32(vcvtq_f32_u32(vandq_u32(vpx, vmask255)), vscale);
                const float32x4_t sg = vmulq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32(vpx, 8), vmask255)), vscale);
                const float32x4_t sb = vmulq_f32(vcvtq_f32_u32(vandq_u32(vshrq_n_u32(vpx, 16), vmask255)), vscale);
                const float32x4_t sa = vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(vpx, 24)), vscale);
                blend_neon(sr, sg, sb, sa, dr, dg, db, da, i, mode);
            }
        }
    }
#endif
    for (; i < to; ++i) {
        const uint32_t px = v[i - from];
        const float sr = (float)(int)(px & 255) * base_scale;
        const float sg = (float)(int)((px >> 8) & 255) * base_scale;
        const float sb = (float)(int)((px >> 16) & 255) * base_scale;
        const float sa = (float)(int)(px >> 24) * base_scale;
        if (bare) { dr[i] = sr; dg[i] = sg; db[i] = sb; da[i] = sa; }
        else blend_scalar_one(sr, sg, sb, sa, dr, dg, db, da, i, mode);
    }
}

// A zero point leaves what is under it as it was in every blend mode, and bare it is zero.
// So runs of samples over blocks with nothing in them need neither the points nor the blend.
static __attribute__((noinline)) void apply_grid_leaf_sparse(const TileOp *op, Point root_p, Point root_d,
                                                             int from, int to, bool bare, Row *restrict out)
{
    const GridStep *step = &op->stride;
    const GridSummary *sm = op->grid->summary;
    const uint32_t dx = step->dx, dy = step->dy;
    const int shift = 36 - step->bits;
    const float base_scale = op->alpha * (1.f / 255.f);
    uint32_t x0, y0, v[ALONG];
    grid_origin(op, root_p, root_d, from, &x0, &y0);
    int begin = from;  // of the samples not yet laid
    for (int i = from; i < to; i += LINE_RUN) {
        const int n = to - i < LINE_RUN ? to - i : LINE_RUN;
        const uint32_t k = (uint32_t)(i - from);
        if (!run_empty(sm, shift, x0 + k * dx, y0 + k * dy, dx, dy, n)) continue;
        if (begin < i) {
            const uint32_t b = (uint32_t)(begin - from);
            gather_at(op, x0 + b * dx, y0 + b * dy, i - begin, v);
            lay_grid_points(v, begin, i, bare, op->mode, base_scale, out);
        }
        if (bare) clear_row_range(out, i, i + n);
        begin = i + n;
    }
    if (begin < to) {
        const uint32_t b = (uint32_t)(begin - from);
        gather_at(op, x0 + b * dx, y0 + b * dy, to - begin, v);
        lay_grid_points(v, begin, to, bare, op->mode, base_scale, out);
    }
}

// Fast unmasked leaf path: avoids 2 KB veil_buf stack allocation and per-vector mask branch.
static void apply_grid_leaf(const TileOp *op, Point root_p, Point root_d, int from, int to, bool bare, Row *restrict out)
{
    if (op->mask_kind != MASK_NONE) {
        apply_grid_leaf_masked(op, root_p, root_d, from, to, bare, out);
        return;
    }
    if (op->sparse) {
        apply_grid_leaf_sparse(op, root_p, root_d, from, to, bare, out);
        return;
    }
    uint32_t v[ALONG];
    gather_grid_texels(op, root_p, root_d, from, to - from, v);
    lay_grid_points(v, from, to, bare, op->mode, op->alpha * (1.f / 255.f), out);
}

static void apply_const_leaf(const TileOp *op, Point root_p, int from, int to, bool bare, Row *restrict out)
{
    const float cr = op->const_rgba.r, cg = op->const_rgba.g;
    const float cb = op->const_rgba.b, ca = op->const_rgba.a;
    const float base_scale = op->alpha;
    float *restrict dr = out->r, *restrict dg = out->g, *restrict db = out->b, *restrict da = out->a;
    const Blend mode = op->mode;

    float veil_buf[ALONG];
    const float *restrict mvec = NULL;
    if (op->mask_kind == MASK_RADIAL_QUAD || op->mask_kind == MASK_RADIAL_EXACT) {
        fill_radial_mask(op, root_p, from, to, base_scale, veil_buf);
        mvec = veil_buf;
    } else if (op->mask_kind == MASK_GENERAL) {
        const Point mp = map(op->mask_from_root, root_p.x, root_p.y);
        opacities(op->mask_src, mp, op->mask_step, from, to, veil_buf);
        for (int i = from; i < to; ++i) veil_buf[i] *= base_scale;
        mvec = veil_buf;
    }

    int i = from;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    if (bare || fast_mode(mode)) {
        const __m256 vcr = _mm256_set1_ps(cr), vcg = _mm256_set1_ps(cg);
        const __m256 vcb = _mm256_set1_ps(cb), vca = _mm256_set1_ps(ca);
        const __m256 vscale = _mm256_set1_ps(base_scale);
        for (; i + 8 <= to; i += 8) {
            const __m256 vm = mvec ? _mm256_loadu_ps(mvec + i) : vscale;
            const __m256 sr = _mm256_mul_ps(vcr, vm), sg = _mm256_mul_ps(vcg, vm);
            const __m256 sb = _mm256_mul_ps(vcb, vm), sa = _mm256_mul_ps(vca, vm);
            if (bare) {
                _mm256_storeu_ps(dr + i, sr);
                _mm256_storeu_ps(dg + i, sg);
                _mm256_storeu_ps(db + i, sb);
                _mm256_storeu_ps(da + i, sa);
            } else {
                blend_avx2(sr, sg, sb, sa, dr, dg, db, da, i, mode);
            }
        }
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    if (bare || fast_mode(mode)) {
        const float32x4_t vcr = vdupq_n_f32(cr), vcg = vdupq_n_f32(cg);
        const float32x4_t vcb = vdupq_n_f32(cb), vca = vdupq_n_f32(ca);
        const float32x4_t vscale = vdupq_n_f32(base_scale);
        for (; i + 4 <= to; i += 4) {
            const float32x4_t vm = mvec ? vld1q_f32(mvec + i) : vscale;
            const float32x4_t sr = vmulq_f32(vcr, vm), sg = vmulq_f32(vcg, vm);
            const float32x4_t sb = vmulq_f32(vcb, vm), sa = vmulq_f32(vca, vm);
            if (bare) {
                vst1q_f32(dr + i, sr);
                vst1q_f32(dg + i, sg);
                vst1q_f32(db + i, sb);
                vst1q_f32(da + i, sa);
            } else {
                blend_neon(sr, sg, sb, sa, dr, dg, db, da, i, mode);
            }
        }
    }
#endif
    for (; i < to; ++i) {
        const float m = mvec ? mvec[i] : base_scale;
        const float sr = cr * m, sg = cg * m, sb = cb * m, sa = ca * m;
        if (bare) {
            dr[i] = sr; dg[i] = sg; db[i] = sb; da[i] = sa;
        } else {
            blend_scalar_one(sr, sg, sb, sa, dr, dg, db, da, i, mode);
        }
    }
}

static void tile_line(const TileOp *v, int first, int last, Point root_p, Point root_d, int from_in, int to_in, Row *out);

static __attribute__((noinline)) void tile_group_op(const TileOp *v, int i, Point root_p, Point root_d,
                                                    int from, int to, bool bare, Row *out)
{
    const TileOp *op = v + i;
    Row own;
    Row *row = bare ? out : &own;
    tile_line(v, i + 1, op->next, root_p, root_d, from, to, row);
    float veil_buf[ALONG];
    const float *thin = NULL;
    float k = op->alpha;
    if (op->mask_kind == MASK_RADIAL_QUAD || op->mask_kind == MASK_RADIAL_EXACT) {
        fill_radial_mask(op, root_p, from, to, k, veil_buf);
        thin = veil_buf;
        k = 1.f;
    } else if (op->mask_kind == MASK_GENERAL) {
        const Point mp = map(op->mask_from_root, root_p.x, root_p.y);
        opacities(op->mask_src, mp, op->mask_step, from, to, veil_buf);
        thin = veil_buf;
    }
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    if (bare) {
        if (thin || k != 1.f) {
            int j = from;
            const __m256 vk = _mm256_set1_ps(k);
            for (; j + 8 <= to; j += 8) {
                const __m256 vm = thin ? _mm256_mul_ps(vk, _mm256_loadu_ps(thin + j)) : vk;
                _mm256_storeu_ps(row->r + j, _mm256_mul_ps(_mm256_loadu_ps(row->r + j), vm));
                _mm256_storeu_ps(row->g + j, _mm256_mul_ps(_mm256_loadu_ps(row->g + j), vm));
                _mm256_storeu_ps(row->b + j, _mm256_mul_ps(_mm256_loadu_ps(row->b + j), vm));
                _mm256_storeu_ps(row->a + j, _mm256_mul_ps(_mm256_loadu_ps(row->a + j), vm));
            }
            if (j < to) attenuate(row, j, to, k, thin);
        }
    } else if (fast_mode(op->mode)) {
        int j = from;
        const __m256 vk = _mm256_set1_ps(k);
        for (; j + 8 <= to; j += 8) {
            const __m256 vm = thin ? _mm256_mul_ps(vk, _mm256_loadu_ps(thin + j)) : vk;
            const __m256 sr = _mm256_mul_ps(_mm256_loadu_ps(row->r + j), vm);
            const __m256 sg = _mm256_mul_ps(_mm256_loadu_ps(row->g + j), vm);
            const __m256 sb = _mm256_mul_ps(_mm256_loadu_ps(row->b + j), vm);
            const __m256 sa = _mm256_mul_ps(_mm256_loadu_ps(row->a + j), vm);
            blend_avx2(sr, sg, sb, sa, out->r, out->g, out->b, out->a, j, op->mode);
        }
        if (j < to) lay(out, row, j, to, k, thin, op->mode);
    } else lay(out, row, from, to, k, thin, op->mode);
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    if (bare) {
        if (thin || k != 1.f) {
            int j = from;
            const float32x4_t vk = vdupq_n_f32(k);
            for (; j + 4 <= to; j += 4) {
                const float32x4_t vm = thin ? vmulq_f32(vk, vld1q_f32(thin + j)) : vk;
                vst1q_f32(row->r + j, vmulq_f32(vld1q_f32(row->r + j), vm));
                vst1q_f32(row->g + j, vmulq_f32(vld1q_f32(row->g + j), vm));
                vst1q_f32(row->b + j, vmulq_f32(vld1q_f32(row->b + j), vm));
                vst1q_f32(row->a + j, vmulq_f32(vld1q_f32(row->a + j), vm));
            }
            if (j < to) attenuate(row, j, to, k, thin);
        }
    } else if (fast_mode(op->mode)) {
        int j = from;
        const float32x4_t vk = vdupq_n_f32(k);
        for (; j + 4 <= to; j += 4) {
            const float32x4_t vm = thin ? vmulq_f32(vk, vld1q_f32(thin + j)) : vk;
            const float32x4_t sr = vmulq_f32(vld1q_f32(row->r + j), vm);
            const float32x4_t sg = vmulq_f32(vld1q_f32(row->g + j), vm);
            const float32x4_t sb = vmulq_f32(vld1q_f32(row->b + j), vm);
            const float32x4_t sa = vmulq_f32(vld1q_f32(row->a + j), vm);
            blend_neon(sr, sg, sb, sa, out->r, out->g, out->b, out->a, j, op->mode);
        }
        if (j < to) lay(out, row, j, to, k, thin, op->mode);
    } else lay(out, row, from, to, k, thin, op->mode);
#else
    if (bare) attenuate(row, from, to, k, thin);
    else lay(out, row, from, to, k, thin, op->mode);
#endif
}

static void tile_line(const TileOp *v, int first, int last, Point root_p, Point root_d, int from_in, int to_in, Row *out)
{
    int left = to_in, right = from_in;
    for (int i = first; i < last; i = v[i].next) {
        const TileOp *op = v + i;
        int from = from_in, to = to_in;
        if (op->cut) {
            const Point cp = map(op->clip_from_root, root_p.x, root_p.y);
            within_box(cp, op->clip_step, op->e->clip, &from, &to);
        }
        if (op->edge && from < to) {
            const Point qp = map(op->from_root, root_p.x, root_p.y);
            within_box(qp, op->step, op->child->form->box, &from, &to);
        }
        if (from >= to) continue;
        const bool bare = (from >= right || to <= left);
        if (right == from_in) {
            if (from > from_in) clear_row_range(out, from_in, from);
            if (to < to_in) clear_row_range(out, to, to_in);
        }
        if (left > from) left = from;
        if (right < to) right = to;
        if (op->kind == OP_GRID) apply_grid_leaf(op, root_p, root_d, from, to, bare, out);
        else if (op->kind == OP_CONST) apply_const_leaf(op, root_p, from, to, bare, out);
        else tile_group_op(v, i, root_p, root_d, from, to, bare, out);
    }
    if (right == from_in) clear_row_range(out, from_in, to_in);
}

static bool grid_cell(void *ctx, int job, int slot)
{
    (void)slot;
    const Pointwise *t = ctx;
    const int side = t->grid.side, x0 = job % t->across * GRID_TILE, y0 = job / t->across * GRID_TILE;
    const int n = side - x0 < GRID_TILE ? side - x0 : GRID_TILE;
    const int h = side - y0 < GRID_TILE ? side - y0 : GRID_TILE;
    const int bits = __builtin_ctz((unsigned)side);
    Row row;
    if (t->pixels) {
        for (int y = y0; y < y0 + h; ++y) {
            for (int i = 0; i < n; ++i) {
                const Pixel p = t->pixels[(size_t)y * side + x0 + i];
                row.r[i] = p.r, row.g[i] = p.g, row.b[i] = p.b, row.a[i] = p.a;
            }
            double u = x0 * .7548776662466927 + y * .5698402909980532;
            u -= floor(u);
            const uint32_t y_hi = ((uint32_t)y >> 2) << (bits - 2);
            const uint32_t y_lo = ((uint32_t)y & 3u) << 2;
            for (int i = 0; i < n; ++i) {
                const float f = (float)u;
                const uint32_t x = (uint32_t)(x0 + i);
                const size_t pos = ((size_t)(y_hi | (x >> 2)) << 4) | y_lo | (x & 3u);
                t->grid.points[pos] = to_byte(row.r[i], f) | to_byte(row.g[i], f) << 8 |
                                      to_byte(row.b[i], f) << 16 | to_byte(row.a[i], f) << 24;
                u += .7548776662466927;
                u -= u >= 1;
            }
        }
    } else {
        const Matrix m = t->form->back;
        const Point d = {m.a / side, m.b / side};
        for (int y = y0; y < y0 + h; ++y) {
            follow(t->form, map(m, (x0 + .5) / side, (y + .5) / side), d, n, &row);
            double u = x0 * .7548776662466927 + y * .5698402909980532;
            u -= floor(u);
            const uint32_t y_hi = ((uint32_t)y >> 2) << (bits - 2);
            const uint32_t y_lo = ((uint32_t)y & 3u) << 2;
            for (int i = 0; i < n; ++i) {
                const float f = (float)u;
                const uint32_t x = (uint32_t)(x0 + i);
                const size_t pos = ((size_t)(y_hi | (x >> 2)) << 4) | y_lo | (x & 3u);
                t->grid.points[pos] = to_byte(row.r[i], f) | to_byte(row.g[i], f) << 8 |
                                      to_byte(row.b[i], f) << 16 | to_byte(row.a[i], f) << 24;
                u += .7548776662466927;
                u -= u >= 1;
            }
        }
    }
    if (t->grid.summary) {
        GridSummary *sm = t->grid.summary;
        const int B = sm->blocks, S = B + 1;
        for (int by = y0 >> 4; by < (y0 + h) >> 4; ++by) {
            for (int bx = x0 >> 4; bx < (x0 + n) >> 4; ++bx) {
                const uint32_t bx4 = (uint32_t)(bx << 2), by4 = (uint32_t)(by << 2);
                const uint32_t first = t->grid.points[(size_t)((by4 << (bits - 2)) | bx4) << 4];
                uint32_t diff = 0, and_a = 0xff000000u;
                for (int ty = 0; ty < 4; ++ty) {
                    const uint32_t *p = t->grid.points + ((size_t)(((by4 + (uint32_t)ty) << (bits - 2)) | bx4) << 4);
                    for (int q = 0; q < 64; ++q) {
                        const uint32_t w = p[q];
                        diff |= w ^ first;
                        and_a &= w;
                    }
                }
                sm->val[(size_t)by * (size_t)B + (size_t)bx] = first;
                const size_t pidx = (size_t)(by + 1) * (size_t)S + (size_t)(bx + 1);
                sm->non_unif[pidx] = diff != 0;
                sm->non_zero[pidx] = (diff != 0) || (first != 0);
                sm->non_opaque[pidx] = (and_a & 0xff000000u) != 0xff000000u;
            }
        }
    }
    return true;
}

static bool page_cell(void *ctx, int job, int slot)
{
    (void)slot;
    const Pointwise *t = ctx;
    const int x0 = t->x0 + job % t->across * PATCH, y0 = t->y0 + job / t->across * PATCH;
    const Box patch = {x0, y0, x0 + PATCH, y0 + PATCH};
    const bool clip_in = contains(t->clip, patch);
    const Box sub_patch = clip_in ? patch : intersect(patch, t->clip);
    if (!nonempty(sub_patch)) return true;
    const Box bounds = sample_bounds(t->to_form, sub_patch);
    const bool box_in = safe_box(bounds) && contains(t->form->form->box, bounds);
    const Box sub_bounds = box_in ? bounds : intersect(bounds, t->form->form->box);
    if (!nonempty(sub_bounds)) return true;
    const int pw = t->im->w - x0 < PATCH ? t->im->w - x0 : PATCH;
    const int ph = t->im->h - y0 < PATCH ? t->im->h - y0 : PATCH;

    const SampleBucket *b = &t->bucket;
    TilePlan plan = {0};
    const bool tiled = safe_box(sub_bounds) &&
                       classify_tile(&plan, t->form, IDENTITY, sub_bounds, sub_bounds, b->delta, b->delta, 0);
    if (tiled && !plan.count) return true;
    int first_op = 0;
    double patch_alpha = t->alpha;
    if (tiled && plan.op[0].next == plan.count && !plan.op[0].cut && !plan.op[0].edge &&
        plan.op[0].mask_kind == MASK_NONE) {
        patch_alpha *= plan.op[0].alpha;
        plan.op[0].alpha = 1.f;
        if (plan.op[0].kind == OP_CONST && clip_in && box_in) {
            const Pixel p = times(plan.op[0].const_rgba, (float)patch_alpha);
            if (p.a > 0) {
                for (int y = 0; y < ph; ++y)
                    for (int x = 0; x < pw; ++x) {
                        const size_t place = ((size_t)(y0 + y) * t->im->w + (x0 + x)) * 3;
                        put(t->im->data + place, p);
                        if (t->second) put(t->second + place, p);
                    }
            }
            return true;
        }
        if (plan.op[0].kind == OP_GROUP) first_op = 1;
    }

    Pixel sum[PATCH][PATCH] = {{{0}}};
    const Point step = b->step, d = b->delta;
    for (int line = 0; line < b->count; ++line) {
        const SampleLine *r = b->lines + line;
        const Point p = {x0 + r->x, y0 + r->y};
        const Point q = map(t->to_form, p.x, p.y);
        int from = 0, to = r->length;
        if (!clip_in) within_box(p, step, t->clip, &from, &to);
        if (!box_in && from < to) within_box(q, d, t->form->form->box, &from, &to);
        if (from >= to) continue;
        Row row;
        if (tiled) tile_line(plan.op, first_op, plan.count, q, d, from, to, &row);
        else follow(t->form, (Point){q.x + from * d.x, q.y + from * d.y}, d, to - from, &row);
        const int base_off = tiled ? 0 : from;
        for (int k = 0, i = from; k < r->count && i < to; ++k) {
            int next = r->pixel[k].end;
            if (next <= i) continue;
            if (next > to) next = to;
            Pixel *s_px = &sum[r->pixel[k].y][r->pixel[k].x];
            *s_px = add(*s_px, segment(&row, i - base_off, next - i));
            i = next;
        }
    }
    const float final_scale = (float)(patch_alpha / b->samples);
    for (int y = 0; y < ph; ++y)
        for (int x = 0; x < pw; ++x) {
            const Pixel p = times(sum[y][x], final_scale);
            const size_t place = ((size_t)(y0 + y) * t->im->w + (x0 + x)) * 3;
            if (p.a > 0) put(t->im->data + place, p);
            if (p.a > 0 && t->second) put(t->second + place, p);
        }
    return true;
}

static bool grid_fill(Atlas *a, Pointwise *t, Grid *g, int side, bool with_summary)
{
    uint32_t *points = mem_new((size_t)side * side, sizeof *points);
    if (!points) return false;
    GridSummary *sm = NULL;
    if (with_summary && side >= 16) {
        const int B = side >> 4, S = B + 1;
        const size_t b2 = (size_t)B * (size_t)B, s2 = (size_t)S * (size_t)S;
        sm = take(&a->arena, 1, sizeof *sm);
        if (sm) {
            sm->blocks = B;
            sm->val = take(&a->arena, b2, sizeof *sm->val);
            sm->non_zero = take(&a->arena, s2, sizeof *sm->non_zero);
            sm->non_unif = take(&a->arena, s2, sizeof *sm->non_unif);
            sm->non_opaque = take(&a->arena, s2, sizeof *sm->non_opaque);
            sm->h_diff = take(&a->arena, s2, sizeof *sm->h_diff);
            sm->v_diff = take(&a->arena, s2, sizeof *sm->v_diff);
            if (!sm->val || !sm->non_zero || !sm->non_unif || !sm->non_opaque || !sm->h_diff || !sm->v_diff) sm = NULL;
        }
    }
    *g = t->grid = (Grid){side, points, 1, 1, sm};
    t->across = (side + GRID_TILE - 1) / GRID_TILE;
    if (!parallel(file_pool(a->file), t->across * t->across, grid_cell, t)) {
        mem_free(points);
        g->points = NULL;
        g->side = 0;
        return false;
    }
    if (sm) {
        const int B = sm->blocks, S = B + 1;
        for (int y = 0; y < B; ++y) {
            for (int x = 0; x < B; ++x) {
                const uint32_t v = sm->val[(size_t)y * (size_t)B + (size_t)x];
                const size_t p = (size_t)(y + 1) * (size_t)S + (size_t)(x + 1);
                const size_t up = (size_t)y * (size_t)S + (size_t)(x + 1);
                const size_t lf = (size_t)(y + 1) * (size_t)S + (size_t)x;
                const size_t ul = (size_t)y * (size_t)S + (size_t)x;
                const uint32_t hd = x > 0 ? (v != sm->val[(size_t)y * (size_t)B + (size_t)(x - 1)]) : 0u;
                const uint32_t vd = y > 0 ? (v != sm->val[(size_t)(y - 1) * (size_t)B + (size_t)x]) : 0u;
                sm->non_zero[p] += sm->non_zero[up] + sm->non_zero[lf] - sm->non_zero[ul];
                sm->non_unif[p] += sm->non_unif[up] + sm->non_unif[lf] - sm->non_unif[ul];
                sm->non_opaque[p] += sm->non_opaque[up] + sm->non_opaque[lf] - sm->non_opaque[ul];
                sm->h_diff[p] = hd + sm->h_diff[up] + sm->h_diff[lf] - sm->h_diff[ul];
                sm->v_diff[p] = vd + sm->v_diff[up] + sm->v_diff[lf] - sm->v_diff[ul];
            }
        }
    }
    return true;
}

static bool grid_of_mark(Atlas *a, const Member *form, Placing *e, int side)
{
    Draw mark = *e->draw;
    mark.ink.alpha = 1;
    mark.ink.mode = NORMAL;
    mark.ink.mask = NULL;
    Level l = {.side = side, .data = mem_zero((size_t)side * side, sizeof(Pixel))};
    MarkJob job = {.dst = &l};
    const Box box = form->form->box;
    Pointwise t = {.pixels = l.data};
    const bool ok = l.data && paint_mark(&job, a->file, &mark, to_level(box, side), box, side, side, &a->budget) &&
                    grid_fill(a, &t, &e->grid, side, false);
    raster_drop(&job.raster);
    mem_free(l.data);
    return ok;
}

static double area_of(Box b) { return (b.x1 - b.x0) * (b.y1 - b.y0); }

// Chooses the sides of the grids for so many points across the page, and says how many points are read altogether.
static double plan(Member *const *v, int count, double pixels, int steps, double density)
{
    const double across = sqrt(pixels) * steps;
    double work = 0, points = 0;
    for (int k = count - 1; k >= 0; --k) {  // each after those that are placed in it
        Member *form = v[k];
        if (form->cell) {
            if (form->cell->size * density > LARGEST) return INFINITY;
            form->reads = 1;
            continue;
        }
        const double wide = form->size * density, own = area_of(form->form->box);
        // A grid is never much smaller than the page: else the same few points would come again and again.
        const double least = fmax(wide, fmin(SMALLEST, across / 16));
        for (form->side = 16; form->side < LARGEST && form->side < least;) form->side *= 2;
        form->reads = 0;
        for (const Placing *e = form->first; e; e = e->next) {
            const Member *child = e->child;
            const double side = fmin(form->side, MARKS);
            form->reads += .03;
            if (!child) {
                if (wide > 2 * side) return INFINITY;
                points += side * side;
                work += 8 * side * side;
                form->reads += 1;
            } else {
                const double part = area_of(child->form->box) / (fabs(determinant(e->local)) * own);
                const bool seen = child->cell || (child->form->group && child->size * density <= LARGEST);
                form->reads += fmin(1, part) * (seen ? 1 : child->reads + 0.1 * child->form->group);
            }
        }
        if (k && form->form->group && wide <= LARGEST) {
            points += (double)form->side * form->side;
            work += form->reads * form->side * form->side;
        }
    }
    if (points > (32u << 20)) return INFINITY;
    int x, y;
    lattice_pq(steps, &x, &y);
    return work + pixels * (x * x + y * y) * v[0]->reads;
}

// Compute live grid consumer counts and simulate exact peak live grid points
// when intermediate grids are freed as soon as all their consumers finish.
static double live_peak_points(Member *const *v, int count, double density)
{
    for (int k = 0; k < count; ++k) {
        v[k]->uses = 0;
        v[k]->will_cache = !v[k]->cell && k && v[k]->form->group && v[k]->size * density <= LARGEST;
    }
    for (int k = 0; k < count; ++k) {
        if (v[k]->cell) continue;
        for (const Placing *e = v[k]->first; e; e = e->next) {
            if (!e->child) continue;
            Member *c = e->child->cell ? e->child->cell : e->child;
            if (v[k]->will_cache) c->uses += 1;
            else c->uses += 1000000;  // needed during page_cell
        }
    }
    double live = 0, peak = 0;
    for (int k = count - 1; k >= 0; --k) {
        if (v[k]->cell) continue;
        for (const Placing *e = v[k]->first; e; e = e->next)
            if (!e->child) {
                const double s = fmin(v[k]->side, MARKS);
                live += s * s;
            }
        if (v[k]->will_cache) live += (double)v[k]->side * v[k]->side;
        if (live > peak) peak = live;
        if (v[k]->will_cache) {
            for (const Placing *e = v[k]->first; e; e = e->next) {
                if (!e->child) {
                    const double s = fmin(v[k]->side, MARKS);
                    live -= s * s;
                } else {
                    Member *c = e->child->cell ? e->child->cell : e->child;
                    if (--c->uses == 0) {
                        if (c->will_cache) live -= (double)c->side * c->side;
                        else {
                            for (const Placing *m = c->first; m; m = m->next)
                                if (!m->child) {
                                    const double s = fmin(c->side, MARKS);
                                    live -= s * s;
                                }
                        }
                    }
                }
            }
        }
    }
    return peak;
}

// Spend up to 16M live points on finer grids. If the original plan
// already needs more, reuse that space at other times in the build
// without raising its high-water mark.
static void refine_deep_grids(Member *const *v, int count, double density)
{
    const double cap = fmax((double)(16u << 20), live_peak_points(v, count, density));
    for (int pass = 0; pass < 2; ++pass) {
        for (int k = count - 1; k > 0; --k) {
            Member *form = v[k];
            if (form->cell) continue;
            const bool cached = form->form->group && form->size * density <= LARGEST;
            int nmarks = 0;
            for (const Placing *e = form->first; e; e = e->next)
                if (!e->child) ++nmarks;
            if (!cached && !nmarks) continue;
            const int cur = form->side;
            const int limit = cached ? 2048 : MARKS;
            if (cur >= limit) continue;
            if (pass == 1 && cached && form->size * density * 4.0 <= cur) continue;
            form->side = cur * 2;
            if (live_peak_points(v, count, density) > cap) form->side = cur;
        }
    }
    // Recompute final consumer counts for live freeing during build.
    (void)live_peak_points(v, count, density);
}

static void release_member_grids(Member *form)
{
    if (!form->cell && form->grid.points) {
        mem_free(form->grid.points);
        form->grid.points = NULL;
    }
    for (Placing *e = form->first; e; e = e->next) {
        if (!e->child && e->grid.points) {
            mem_free(e->grid.points);
            e->grid.points = NULL;
        }
    }
}

static Member *member(Member *list, const Program *p)
{
    while (list && list->form != p) list = list->next;
    return list;
}

// A group may consist entirely of adjacent copies of one isolated child.
// Keep the child's grid in this case. Resampling the whole group to a
// power of two can place every copy on the same side of a fine edge.
static void repeat_grid(Member *form)
{
    const Placing *first = form->first;
    Member *c = first ? first->child : NULL;
    if (!form->form->group || !c || !c->form->group || !c->form->isolated) return;
    int nx = 0, ny = 0, count = 0;
    uint64_t used = 0;
    for (const Placing *e = first; e; e = e->next) {
        const Ink *ink = &e->draw->ink;
        if (e->child != c || e->clipped || e->mask.enabled || ink->mode != NORMAL || ink->alpha != 1) return;
        // Require every grid position exactly once.
        const Matrix m = concat(c->unit, concat(e->local, form->back));
        if (m.b != 0 || m.c != 0) return;
        // A decimal cell width (for instance 1/5) can accumulate a few
        // ulps when its transform is inverted. Check the whole placement
        // in cell units. The bound never grows with the page dimensions.
        const double eps = 0x1p-42;
        if (!count) {
            if (!(m.a >= 1 - eps && m.a <= 64 + eps && m.d >= 1 - eps && m.d <= 64 + eps)) return;
            nx = (int)(m.a + .5);
            ny = (int)(m.d + .5);
            if (nx * ny < 2 || nx * ny > 64) return;
        }
        if (!(fabs(m.a - nx) <= eps && fabs(m.d - ny) <= eps &&
              m.e <= eps && m.e >= 1 - nx - eps && m.f <= eps && m.f >= 1 - ny - eps)) return;
        const int x = (int)(.5 - m.e), y = (int)(.5 - m.f);
        if (!(fabs(m.e + x) <= eps && fabs(m.f + y) <= eps)) return;
        const uint64_t bit = UINT64_C(1) << (y * nx + x);
        if (used & bit) return;
        used |= bit;
        ++count;
    }
    if (count != nx * ny) return;
    if (c->cell) {
        nx *= c->grid.nx;
        ny *= c->grid.ny;
        if (nx > 65536 || ny > 65536) return;
    }
    form->cell = c->cell ? c->cell : c;
    form->grid.nx = nx;
    form->grid.ny = ny;
}

// What is placed in the forms of a tree
static bool placings(Atlas *a, Member *list)
{
    for (Member *form = list; form; form = form->next) {
        const Program *p = form->form;
        form->last = &form->first;
        form->unit = to_level(p->box, 1);
        if (!invert(form->unit, &form->back)) return false;
        for (const Draw *d = p->first; d; d = d->next) {
            Placing *e = take(&a->arena, 1, sizeof *e);
            if (!e) return false;
            *e = (Placing){.draw = d, .clip = p->box, .local = IDENTITY};
            *form->last = e;
            form->last = &e->next;
            if (p->group ? d->ink.pattern || !soft_load(&e->mask, a->file, d->ink, IDENTITY) : !plain(d->ink) || d->kind == FORM)
                return false;
            if (d->kind != FORM) {
                if (d->kind != FILL && d->kind != STROKE && d->kind != SHADING) return false;
                continue;
            }
            for (const Clip *c = d->clip; c; c = c->parent) {
                Box b;
                if (!axial(c->ctm) || !path_box(c->path, &b)) return false;
                e->clip = intersect(e->clip, mapped_box(c->ctm, b));
            }
            const Matrix m = concat(d->ctm, d->child->matrix);
            e->clipped = e->clip.x0 > p->box.x0 || e->clip.y0 > p->box.y0 ||
                         e->clip.x1 < p->box.x1 || e->clip.y1 < p->box.y1;
            e->child = member(list, d->child);
            if (!e->child || !invert(m, &e->local)) return false;
        }
    }
    return true;
}

// Whether a group is one for this way. Then ok says whether it was painted.
static bool pointwise(Atlas *a, Frame *im, Byte *second, const Placed *op, Matrix m, bool *ok)
{
    const Draw *call = op->draw;
    const Program *root = call->child;
    Pointwise t = {.im = im, .second = second, .alpha = call->ink.alpha};
    if (!a->shared || !root->mixes || call->ink.mode != NORMAL || call->ink.mask || call->ink.pattern || !rectangular_clip(op, &t.clip) ||
        !invert(m, &t.to_form))
        return false;
    t.clip = intersect(intersect(t.clip, mapped_box(m, root->box)), (Box){0, 0, im->w, im->h});
    if (!nonempty(t.clip)) {
        *ok = true;
        return true;
    }
    int count = 0;
    Member *list = NULL, **end = &list;
    for (const Texture *f = a->cache; f; f = f->next, ++count) {
        if (f->backdrop || f->shape || !(*end = take(&a->arena, 1, sizeof **end))) return false;
        **end = (Member){.form = f->source};
        end = &(*end)->next;
    }
    list->size = resolution(m, root->box);
    if (!(list->size > 0 && list->size <= 32768)) return false;
    Member **v = take(&a->arena, (size_t)count, sizeof *v);
    if (!v || !placings(a, list)) return false;
    int k = 0;
    for (Member *form = list; form; form = form->next) v[k++] = form;
    for (int i = count; --i >= 0;)
        for (const Placing *e = v[i]->first; e; e = e->next)
            v[i]->sides += e->child ? e->child->sides : fmax(4, e->draw->path.n);
    // Fold from the leaves up, then propagate the on-page sizes down.
    // Alternating narrow columns and short rows shrink both dimensions,
    // even if the longest axis stays unchanged at each individual step.
    for (int i = count - 1; i > 0; --i) repeat_grid(v[i]);
    for (Member *form = list; form; form = form->next) {
        if (form->cell) {
            const int n = form->grid.nx < form->grid.ny ? form->grid.nx : form->grid.ny;
            form->cell->size = fmax(form->cell->size, form->size / n);
            continue;
        }
        const Matrix level = to_level(form->form->box, form->size);
        for (const Placing *e = form->first; e; e = e->next) {
            if (!e->child) continue;
            const Program *p = e->child->form;
            const Matrix place = concat(e->draw->ctm, p->matrix);
            e->child->size = fmax(e->child->size, resolution(concat(level, place), p->box));
        }
    }
    Pool *pool = file_pool(a->file);
    const double pixels = area_of(t.clip), across = sqrt(pixels);
    // Means are as good if there are few sides in a pixel.
    if (pixels < 16 || list->sides < pixels) return false;
    const double most = fmin((double)READS * pixels, (double)a->budget * 10);
    t.steps = (int)fmin(STEPS, DENSEST / across);
    static const struct { int steps; double density; } tiers[] = {
        {34, 34.0}, {30, 34.0},
        {40, 24.0}, {34, 24.0}, {30, 24.0}, {27, 24.0}, {24, 24.0},
        {20, 20.0}, {16, 18.0}, {12, 15.0}, {LEAST, 10.0},
    };
    double density = 0;
    bool found = false;
    for (size_t j = 0; j < sizeof tiers / sizeof *tiers; ++j) {
        if (tiers[j].steps <= t.steps && plan(v, count, pixels, tiers[j].steps, tiers[j].density) <= most) {
            t.steps = tiers[j].steps;
            density = tiers[j].density;
            found = true;
            break;
        }
    }
    if (!found || !sample_lines(a, &t)) return false;
    refine_deep_grids(v, count, density);
    // Reset uses counts for actual live-freeing during build.
    for (int i = 0; i < count; ++i) v[i]->uses = 0;
    for (int i = 0; i < count; ++i) {
        if (v[i]->cell) continue;
        for (const Placing *e = v[i]->first; e; e = e->next) {
            if (!e->child) continue;
            Member *c = e->child->cell ? e->child->cell : e->child;
            c->uses += v[i]->will_cache ? 1 : 1000000;
        }
    }
    *ok = true;
    while (*ok && --k >= 0) {
        if (v[k]->cell) {
            const Grid *g = &v[k]->cell->grid;
            v[k]->grid.side = g->side;
            v[k]->grid.points = g->points;
            v[k]->grid.summary = g->summary;
            continue;
        }
        for (Placing *e = v[k]->first; *ok && e; e = e->next)
            if (!e->child) *ok = grid_of_mark(a, v[k], e, v[k]->side < MARKS ? v[k]->side : MARKS);
        Pointwise g = {.form = v[k]};
        if (*ok && v[k]->will_cache) {
            *ok = grid_fill(a, &g, &v[k]->grid, v[k]->side, v[k]->uses >= 1000000);
            if (*ok) {
                for (Placing *e = v[k]->first; e; e = e->next) {
                    if (!e->child) {
                        if (e->grid.points) {
                            mem_free(e->grid.points);
                            e->grid.points = NULL;
                        }
                    } else {
                        Member *c = e->child->cell ? e->child->cell : e->child;
                        if (--c->uses == 0) release_member_grids(c);
                    }
                }
            }
        }
    }
    t.form = list;
    t.x0 = (int)floor(t.clip.x0) / PATCH * PATCH;
    t.y0 = (int)floor(t.clip.y0) / PATCH * PATCH;
    t.across = ((int)ceil(t.clip.x1) - t.x0 + PATCH - 1) / PATCH;
    const int down = ((int)ceil(t.clip.y1) - t.y0 + PATCH - 1) / PATCH;
    // Until page_cell runs the only writes have been to private grids.
    // If a mark could not be cached, leave it to the original compositor.
    if (!*ok) {
        for (int i = 0; i < count; ++i) release_member_grids(v[i]);
        return false;
    }
    *ok = parallel(pool, t.across * down, page_cell, &t);
    for (int i = 0; i < count; ++i) release_member_grids(v[i]);
    return true;
}

static bool paint_group(File *file, Frame *im, Byte *second, const Placed *op)
{
    Atlas a = {.file = file, .budget = 300000000};
    Matrix m = concat(op->ctm, op->draw->child->matrix);
    // Use sample-domain compositing only when repeated marks are denser
    // than display pixels. Ordinary forms retain the existing projection.
    bool ok = false;
    if (op->draw->child->mixes) {
        Atlas tree = {.file = file, .budget = a.budget};
        bool done = order(&tree, op->draw->child, 0) && pointwise(&tree, im, second, op, m, &ok);
        release_levels(&tree);
        if (done) return ok;
    }
    ok = atlas_sizes(&a, op->draw->child, m) && project(&a, im, second, op, m);
    release_levels(&a);
    return ok;
}

bool blend_form(File *file, Frame *im, const Placed *op)
{
    if (op->draw->child->knockout && !op->draw->child->shaped && knockout(im, op)) return true;
    if (!op->draw->child->group) return direct(file, im, op);
    return paint_group(file, im, NULL, op);
}

bool blend_pair(File *file, Frame *im, Frame *second, const Placed *op)
{
    const Draw *d = op->draw;
    if (im->w != second->w || im->h != second->h || d->kind != FORM || !d->child->group || !d->child->isolated ||
        d->child->knockout || d->ink.mode != NORMAL || d->ink.pattern)
        return false;
    return paint_group(file, im, second->data, op);
}

// A soft mask based on alpha has a transparent backdrop, regardless
// of /BC. For a solid source it is enough to render both opacities
// separately. The vector rasterizer outputs a byte of coverage, so a
// 256-entry table evaluates the transfer exactly at every possible input.
typedef struct {
    Frame *target;
    int x0, y0;
    Frame shape, mask;
    int mx0, my0, mx1, my1;
    bool has_mask, has_full_lut, has_oob_lut;
    float oob_q;
    float lut[256];
    Byte full_lut[3][256];
    Byte oob_lut[3][256];
    Pixel color;
    Blend mode;
    Box rect;
    int x_in0, x_in1;
    Placed white_op;
    int strip_h;
    Byte **strip_bufs;
} Masked;

static inline bool separable_mode(Blend mode)
{ return mode != HUE && mode != SATURATION && mode != COLOR && mode != LUMINOSITY; }

static void build_blend_lut(Byte lut[3][256], Pixel src_a, Blend mode)
{
    for (int i = 0; i < 256; ++i) {
        float v = i / 255.f;
        Pixel out = over((Pixel){v, v, v, 1.f}, src_a, mode);
        lut[0][i] = channel(out.r);
        lut[1][i] = channel(out.g);
        lut[2][i] = channel(out.b);
    }
}

static bool transfer_table(File *f, Obj fn, float *lut)
{
    double domain[2], range[2] = {0, 1}, low = 0, high = 1, n = 1;
    if (fn.kind && !name(fn, "Identity")) {
        if (fn.kind != DICT || get(f, fn, "FunctionType").num != 2 || !numbers(get(f, fn, "Domain"), domain, 2) ||
            domain[0] != 0 || domain[1] != 1 || (field(fn, "Range").kind && !numbers(get(f, fn, "Range"), range, 2)) ||
            (field(fn, "C0").kind && !numbers(get(f, fn, "C0"), &low, 1)) ||
            (field(fn, "C1").kind && !numbers(get(f, fn, "C1"), &high, 1)))
            return false;
        n = get(f, fn, "N").num;
        if (!(range[0] >= 0 && range[0] <= range[1] && range[1] <= 1 && fabs(low) <= 1e6 && fabs(high) <= 1e6 &&
              n > 0 && n <= 1024))
            return false;
    }
    for (int i = 0; i < 256; ++i) {
        double t = low + (high - low) * pow(i / 255., n);
        lut[i] = (float)fmin(range[1], fmax(range[0], t));
    }
    return true;
}

static bool group_mask(File *f, Frame *dest, Ink ink, Matrix base, Obj options)
{
    const Program *p = ink.mask;
    Matrix m = concat(base, concat(ink.mask_ctm, p->matrix));
    if (!axial(m) || !matrix_ok(m) || p->knockout) return false;
    bool alpha = name(get(f, options, "S"), "Alpha");
    bool gray = false;
    if (!alpha) {
        double v[3];
        gray = mask_paper(f, ink, v);
        size_t pixels = (size_t)dest->w * dest->h;
        if (gray) memset(dest->data, channel(v[0]), pixels * 3);
        else
            for (size_t i = 0; i < pixels; ++i) {
                for (int j = 0; j < 3; ++j) dest->data[3 * i + j] = channel(v[j]);
            }
    }
    Box b = intersect(mapped_box(m, p->box), (Box){0, 0, dest->w, dest->h});
    if (!nonempty(b)) return true;
    List list = {0};
    bool ok = place(&list, p, m, b) && list.n <= 32768;
    Draw *copies = ok ? mem_new((size_t)list.n + 1, sizeof *copies) : NULL;
    if (!copies) ok = false;
    for (int i = 0; ok && i < list.n; ++i) {
        const Draw *d = list.v[i].draw;
        if ((d->kind != FILL && d->kind != STROKE) || d->ink.mask || d->ink.pattern) {
            ok = false;
            break;
        }
        copies[i] = *d;
        if (alpha) {
            copies[i].ink.color = (Color){1, 1, 1};
            copies[i].ink.mode = NORMAL;  // the alpha union is independent of blend mode
        } else {
            Color c = d->ink.color;
            if (d->ink.mode != NORMAL || (gray && (c.r != c.g || c.g != c.b))) ok = false;
        }
        list.v[i].draw = copies + i;
    }
    if (ok) ok = paint(file_pool(f), dest, list.v, list.n, false);
    mem_free(copies);
    mem_free(list.v);
    return ok;
}

static void blend_scanline(const Masked *m, int y, const Byte *srow)
{
    int width = m->shape.w;
    Byte *q = m->target->data + 3 * ((size_t)(y + m->y0) * m->target->w + m->x0);
    bool in_mask_y = m->has_mask && m->mask.data && y >= m->my0 && y < m->my1;
    const Byte *mrow = in_mask_y ? m->mask.data + 3 * (size_t)(y - m->my0) * m->mask.w : NULL;
    if (!m->has_mask) {
        for (int x = 0; x < width; ++x, q += 3, srow += 3) {
            Byte sb = srow[0];
            if (!sb) continue;
            if (sb == 255 && m->has_full_lut) {
                q[0] = m->full_lut[0][q[0]];
                q[1] = m->full_lut[1][q[1]];
                q[2] = m->full_lut[2][q[2]];
            } else {
                float a = sb / 255.f;
                Pixel bg = {q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1};
                Pixel v = over(bg, times(m->color, a), m->mode);
                q[0] = channel(v.r);
                q[1] = channel(v.g);
                q[2] = channel(v.b);
            }
        }
        return;
    }
    for (int x = 0; x < width; ++x, q += 3, srow += 3) {
        Byte sb = srow[0];
        if (!sb) continue;
        bool in_m = mrow && x >= m->mx0 && x < m->mx1;
        if (!in_m) {
            if (m->oob_q <= 0.f) continue;
            if (sb == 255 && m->has_oob_lut) {
                q[0] = m->oob_lut[0][q[0]];
                q[1] = m->oob_lut[1][q[1]];
                q[2] = m->oob_lut[2][q[2]];
                continue;
            }
        }
        float mq = m->oob_q;
        if (in_m) {
            const Byte *v = mrow + 3 * (x - m->mx0);
            unsigned l = (30u * v[0] + 59u * v[1] + 11u * v[2] + 50u) / 100u;
            mq = m->lut[l];
            if (mq <= 0.f) continue;
        }
        if (sb == 255 && mq >= 1.f - 1e-6f && m->has_full_lut) {
            q[0] = m->full_lut[0][q[0]];
            q[1] = m->full_lut[1][q[1]];
            q[2] = m->full_lut[2][q[2]];
        } else {
            float a = (sb / 255.f) * mq;
            Pixel bg = {q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1};
            Pixel v = over(bg, times(m->color, a), m->mode);
            q[0] = channel(v.r);
            q[1] = channel(v.g);
            q[2] = channel(v.b);
        }
    }
}

static bool blend_row(void *ctx, int y, int slot)
{
    (void)slot;
    const Masked *m = ctx;
    blend_scanline(m, y, m->shape.data + (size_t)y * m->shape.w * 3);
    return true;
}

static bool blend_strip_worker(void *ctx, int idx, int slot)
{
    const Masked *m = ctx;
    int w = m->shape.w, h = m->shape.h;
    int sy0 = idx * m->strip_h;
    int sh = sy0 + m->strip_h < h ? m->strip_h : h - sy0;
    if (sh <= 0) return true;
    Byte *buf = m->strip_bufs[slot];
    if (!buf) {
        buf = mem_new((size_t)m->strip_h * (size_t)w, 3);
        if (!buf) return false;
        m->strip_bufs[slot] = buf;
    }
    memset(buf, 0, (size_t)sh * (size_t)w * 3);
    Placed ws = m->white_op;
    ws.ctm.f -= sy0;
    ws.base.f -= sy0;
    ws.bounds =
        intersect((Box){0, 0, w, sh}, (Box){ws.bounds.x0, ws.bounds.y0 - sy0, ws.bounds.x1, ws.bounds.y1 - sy0});
    Frame sf = {.w = w, .h = sh, .data = buf};
    if (nonempty(ws.bounds) && !paint(NULL, &sf, &ws, 1, false)) return false;
    for (int j = 0; j < sh; ++j) blend_scanline(m, sy0 + j, buf + (size_t)j * (size_t)w * 3);
    return true;
}

static inline void blend_lut_span(Byte *q, int n, const Byte lut[3][256])
{
    const Byte *l0 = lut[0], *l1 = lut[1], *l2 = lut[2];
    for (int i = 0; i < n; ++i, q += 3) {
        q[0] = l0[q[0]];
        q[1] = l1[q[1]];
        q[2] = l2[q[2]];
    }
}

static inline void blend_rect_pixel(Byte *q, const Masked *m, float cov, float mq)
{
    float a = cov * mq;
    if (a <= 0.f) return;
    if (cov >= 1.f - 1e-6f && mq >= 1.f - 1e-6f && m->has_full_lut) {
        q[0] = m->full_lut[0][q[0]];
        q[1] = m->full_lut[1][q[1]];
        q[2] = m->full_lut[2][q[2]];
        return;
    }
    Pixel bg = {q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1};
    Pixel v = over(bg, times(m->color, a), m->mode);
    q[0] = channel(v.r);
    q[1] = channel(v.g);
    q[2] = channel(v.b);
}

static bool blend_rect_band(void *ctx, int band, int slot)
{
    (void)slot;
    const Masked *m = ctx;
    int w = m->shape.w, h = m->shape.h;
    int y0 = band * 32, y1 = y0 + 32 < h ? y0 + 32 : h;
    for (int y = y0; y < y1; ++y) {
        int py = y + m->y0;
        double hy = fmin(m->rect.y1, py + 1.) - fmax(m->rect.y0, py);
        if (hy <= 0.) continue;
        bool full_h = hy >= 1. - 1e-6;
        Byte *row_q = m->target->data + 3 * ((size_t)py * m->target->w + m->x0);
        bool in_mask_y = m->has_mask && m->mask.data && y >= m->my0 && y < m->my1;
        const Byte *mrow = in_mask_y ? m->mask.data + 3 * (size_t)(y - m->my0) * m->mask.w : NULL;
        int x_in0 = m->x_in0, x_in1 = m->x_in1;
        if (full_h && x_in0 < x_in1) {
            if (!m->has_mask) {
                if (m->has_full_lut) blend_lut_span(row_q + 3 * x_in0, x_in1 - x_in0, m->full_lut);
                else
                    for (int x = x_in0; x < x_in1; ++x) blend_rect_pixel(row_q + 3 * x, m, 1.f, 1.f);
            } else if (!mrow) {
                if (m->oob_q > 0.f) {
                    if (m->has_oob_lut) blend_lut_span(row_q + 3 * x_in0, x_in1 - x_in0, m->oob_lut);
                    else
                        for (int x = x_in0; x < x_in1; ++x) blend_rect_pixel(row_q + 3 * x, m, 1.f, m->oob_q);
                }
            } else {
                int a0 = x_in0 > m->mx0 ? x_in0 : m->mx0;
                int a1 = x_in1 < m->mx1 ? x_in1 : m->mx1;
                if (a0 >= a1) {
                    if (m->oob_q > 0.f) {
                        if (m->has_oob_lut) blend_lut_span(row_q + 3 * x_in0, x_in1 - x_in0, m->oob_lut);
                        else
                            for (int x = x_in0; x < x_in1; ++x) blend_rect_pixel(row_q + 3 * x, m, 1.f, m->oob_q);
                    }
                } else {
                    if (m->oob_q > 0.f) {
                        if (x_in0 < a0) {
                            if (m->has_oob_lut) blend_lut_span(row_q + 3 * x_in0, a0 - x_in0, m->oob_lut);
                            else
                                for (int x = x_in0; x < a0; ++x) blend_rect_pixel(row_q + 3 * x, m, 1.f, m->oob_q);
                        }
                        if (a1 < x_in1) {
                            if (m->has_oob_lut) blend_lut_span(row_q + 3 * a1, x_in1 - a1, m->oob_lut);
                            else
                                for (int x = a1; x < x_in1; ++x) blend_rect_pixel(row_q + 3 * x, m, 1.f, m->oob_q);
                        }
                    }
                    const Byte *mv = mrow + 3 * (a0 - m->mx0);
                    Byte *q = row_q + 3 * a0;
                    for (int x = a0; x < a1; ++x, mv += 3, q += 3) {
                        unsigned l = (30u * mv[0] + 59u * mv[1] + 11u * mv[2] + 50u) / 100u;
                        float mq = m->lut[l];
                        if (mq > 0.f) blend_rect_pixel(q, m, 1.f, mq);
                    }
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                int lo = pass == 0 ? 0 : x_in1;
                int hi = pass == 0 ? x_in0 : w;
                for (int x = lo; x < hi; ++x) {
                    int px = x + m->x0;
                    double hx = fmin(m->rect.x1, px + 1.) - fmax(m->rect.x0, px);
                    if (hx <= 0.) continue;
                    float mq = m->oob_q;
                    if (m->has_mask && mrow && x >= m->mx0 && x < m->mx1) {
                        const Byte *mv = mrow + 3 * (x - m->mx0);
                        mq = m->lut[(30u * mv[0] + 59u * mv[1] + 11u * mv[2] + 50u) / 100u];
                    } else if (!m->has_mask) mq = 1.f;
                    blend_rect_pixel(row_q + 3 * x, m, (float)hx, mq);
                }
            }
        } else {
            for (int x = 0; x < w; ++x) {
                int px = x + m->x0;
                double hx = (x >= x_in0 && x < x_in1) ? 1. : fmin(m->rect.x1, px + 1.) - fmax(m->rect.x0, px);
                if (hx <= 0.) continue;
                float mq = m->oob_q;
                if (m->has_mask && mrow && x >= m->mx0 && x < m->mx1) {
                    const Byte *mv = mrow + 3 * (x - m->mx0);
                    mq = m->lut[(30u * mv[0] + 59u * mv[1] + 11u * mv[2] + 50u) / 100u];
                } else if (!m->has_mask) mq = 1.f;
                blend_rect_pixel(row_q + 3 * x, m, (float)(hy * hx), mq);
            }
        }
    }
    return true;
}

static Box whole_pixels(Box b) { return (Box){floor(b.x0), floor(b.y0), ceil(b.x1), ceil(b.y1)}; }

bool blend_shape(File *f, Frame *im, const Placed *op)
{
    Ink ink = op->draw->ink;
    if (ink.pattern) return false;
    Box window = {0, 0, im->w, im->h};
#ifndef EMIPDF_NO_GROUP_CROP
    Box b, clip;
    if (!mark_bounds(*op, &b) || !rectangular_clip(op, &clip)) return false;
    window = intersect(window, intersect(b, clip));
    if (!nonempty(window)) return true;
#endif
    Box pb, rclip, rect = window;
    bool rect_shape = op->draw->kind == FILL && axial(op->ctm) && path_box(op->draw->path, &pb) &&
                      rectangular_clip(op, &rclip);
    if (rect_shape) {
        rect = intersect(window, intersect(mapped_box(op->ctm, pb), rclip));
        if (!nonempty(rect)) return true;
        window = rect;
    }

    Masked m = {.target = im, .mode = ink.mode, .oob_q = 1.f, .color = {ink.color.r, ink.color.g, ink.color.b, 1}};
    m.color = times(m.color, (float)ink.alpha);

    bool has_mask = ink.mask != NULL;
    bool mask_alpha = false, mask_gray = false;
    double mask_v[3] = {0, 0, 0};
    Box mask_box = {0};
    List mask_list = {0};
    Draw *mask_copies = NULL;
    if (has_mask) {
        Obj options = ink.mask_options ? *ink.mask_options : (Obj){0};
        if (!transfer_table(f, get(f, options, "TR"), m.lut)) return false;
        const Program *mp = ink.mask;
        Matrix mm = concat(op->base, concat(ink.mask_ctm, mp->matrix));
        if (!axial(mm) || !matrix_ok(mm) || mp->knockout) return false;
        mask_alpha = name(get(f, options, "S"), "Alpha");
        unsigned oob_lum = 0;
        if (!mask_alpha) {
            mask_gray = mask_paper(f, ink, mask_v);
            Byte pr = channel(mask_v[0]), pg = channel(mask_v[1]), pb_c = channel(mask_v[2]);
            oob_lum = (30u * pr + 59u * pg + 11u * pb_c + 50u) / 100u;
        }
        m.has_mask = true;
        m.oob_q = m.lut[oob_lum];
        // The mask fills all pixels that the mark touches, however little of them it covers.
        mask_box = intersect(clip_area(mm, mp->box), whole_pixels(window));
        if (nonempty(mask_box)) {
            bool mok = place(&mask_list, mp, mm, mask_box) && mask_list.n <= 32768;
            mask_copies = mok ? mem_new((size_t)mask_list.n + 1, sizeof *mask_copies) : NULL;
            if (!mask_copies) mok = false;
            Box tight = {INFINITY, INFINITY, -INFINITY, -INFINITY};
            bool tight_ok = true;
            for (int i = 0; mok && i < mask_list.n; ++i) {
                const Draw *md = mask_list.v[i].draw;
                if ((md->kind != FILL && md->kind != STROKE) || md->ink.mask || md->ink.pattern) {
                    mok = false;
                    break;
                }
                mask_copies[i] = *md;
                if (mask_alpha) {
                    mask_copies[i].ink.color = (Color){1, 1, 1};
                    mask_copies[i].ink.mode = NORMAL;
                } else {
                    Color c = md->ink.color;
                    if (md->ink.mode != NORMAL || (mask_gray && (c.r != c.g || c.g != c.b))) {
                        mok = false;
                        break;
                    }
                }
                mask_list.v[i].draw = mask_copies + i;
                if (tight_ok) {
                    Box mb;
                    if (mark_bounds(mask_list.v[i], &mb)) tight = hull(tight, mb);
                    else tight_ok = false;
                }
            }
            if (!mok) {
                mem_free(mask_copies);
                mem_free(mask_list.v);
                return false;
            }
            if (tight_ok) mask_box = mask_list.n ? intersect(mask_box, tight) : (Box){0};
        }
        if (m.oob_q == 0.f) {
            window = nonempty(mask_box) ? intersect(window, whole_pixels(mask_box)) : (Box){0};
            if (!nonempty(window)) {
                mem_free(mask_copies);
                mem_free(mask_list.v);
                return true;
            }
            if (rect_shape) rect = window;
        }
    }

    int x0 = (int)floor(window.x0), y0 = (int)floor(window.y0);
    int w = (int)ceil(window.x1) - x0, h = (int)ceil(window.y1) - y0;
    size_t area = (size_t)w * h;
    if (area > (1u << 25)) {
        mem_free(mask_copies);
        mem_free(mask_list.v);
        return false;
    }
    m.x0 = x0;
    m.y0 = y0;
    m.shape = (Frame){.w = w, .h = h};
    Pool *pool = area < 16384 ? NULL : file_pool(f);
    bool ok = true;

    if (has_mask && nonempty(mask_box) && mask_list.n > 0) {
        int mx0 = (int)floor(mask_box.x0), my0 = (int)floor(mask_box.y0);
        int mx1 = (int)ceil(mask_box.x1), my1 = (int)ceil(mask_box.y1);
        if (mx0 < x0) mx0 = x0;
        if (my0 < y0) my0 = y0;
        if (mx1 > x0 + w) mx1 = x0 + w;
        if (my1 > y0 + h) my1 = y0 + h;
        int mw = mx1 - mx0, mh = my1 - my0;
        if (mw > 0 && mh > 0) {
            size_t marea = (size_t)mw * mh;
            m.mask = (Frame){.w = mw, .h = mh, .data = mem_zero(marea, 3)};
            ok = m.mask.data != NULL;
            if (ok && !mask_alpha) {
                if (mask_gray) {
                    Byte gv = channel(mask_v[0]);
                    if (gv) memset(m.mask.data, gv, marea * 3);
                } else {
                    Byte r0 = channel(mask_v[0]), g0 = channel(mask_v[1]), b0 = channel(mask_v[2]);
                    for (size_t i = 0; i < marea; ++i) {
                        m.mask.data[3 * i] = r0;
                        m.mask.data[3 * i + 1] = g0;
                        m.mask.data[3 * i + 2] = b0;
                    }
                }
            }
            for (int i = 0; ok && i < mask_list.n; ++i) {
                mask_list.v[i].ctm.e -= mx0;
                mask_list.v[i].ctm.f -= my0;
                mask_list.v[i].base.e -= mx0;
                mask_list.v[i].base.f -= my0;
                Box lb = mask_list.v[i].bounds;
                mask_list.v[i].bounds =
                    intersect((Box){0, 0, mw, mh}, (Box){lb.x0 - mx0, lb.y0 - my0, lb.x1 - mx0, lb.y1 - my0});
            }
            if (ok) ok = paint(marea < 16384 ? NULL : file_pool(f), &m.mask, mask_list.v, mask_list.n, false);
            m.mx0 = mx0 - x0;
            m.my0 = my0 - y0;
            m.mx1 = m.mx0 + mw;
            m.my1 = m.my0 + mh;
        }
    }
    mem_free(mask_copies);
    mem_free(mask_list.v);
    if (!ok) {
        mem_free(m.mask.data);
        return false;
    }

    if (separable_mode(m.mode)) {
        build_blend_lut(m.full_lut, m.color, m.mode);
        m.has_full_lut = true;
        if (has_mask) {
            build_blend_lut(m.oob_lut, times(m.color, m.oob_q), m.mode);
            m.has_oob_lut = true;
        }
    }

    if (rect_shape) {
        m.rect = rect;
        int lo = (int)ceil(rect.x0) - x0, hi = (int)floor(rect.x1) - x0;
        if (lo < 0) lo = 0;
        if (lo > w) lo = w;
        if (hi < lo) hi = lo;
        if (hi > w) hi = w;
        m.x_in0 = lo;
        m.x_in1 = hi;
        ok = parallel(pool, (h + 31) / 32, blend_rect_band, &m);
        mem_free(m.mask.data);
        return ok;
    }

    Draw shape = *op->draw;
    shape.ink = (Ink){.alpha = 1, .color = {1, 1, 1}};
    Placed white = *op;
    white.draw = &shape;
    // Shift both the base (mask and clip space) and the shape. The
    // integer window is only storage, so keep the true fractional clip.
    white.ctm.e -= x0;
    white.ctm.f -= y0;
    white.base.e -= x0;
    white.base.f -= y0;
    white.bounds = intersect((Box){0, 0, w, h},
                             (Box){op->bounds.x0 - x0, op->bounds.y0 - y0, op->bounds.x1 - x0, op->bounds.y1 - y0});

    if (area >= (1u << 16) && (op->draw->kind == FILL || op->draw->kind == STROKE) && op->draw->path.n <= 1024) {
        int strip_h = 32;
        if (w > 4096) {
            strip_h = 131072 / w;
            if (strip_h < 8) strip_h = 8;
        }
        int threads = pool ? pool_threads(pool) : 1;
        if (threads < 1) threads = 1;
        Byte **bufs = mem_zero((size_t)threads, sizeof *bufs);
        if (bufs) {
            m.white_op = white;
            m.strip_h = strip_h;
            m.strip_bufs = bufs;
            ok = parallel(pool, (h + strip_h - 1) / strip_h, blend_strip_worker, &m);
            for (int s = 0; s < threads; ++s) mem_free(bufs[s]);
            mem_free(bufs);
            mem_free(m.mask.data);
            return ok;
        }
    }

    m.shape.data = mem_zero(area, 3);
    ok = m.shape.data && paint(pool, &m.shape, &white, 1, false);
    if (ok) ok = parallel(pool, h, blend_row, &m);
    mem_free(m.shape.data);
    mem_free(m.mask.data);
    return ok;
}

Color blend_rgb(Color backdrop, Color source, double alpha, Blend mode)
{
    Pixel s = {source.r, source.g, source.b, 1};
    Pixel d = {backdrop.r, backdrop.g, backdrop.b, 1};
    Pixel result = over(d, times(s, (float)alpha), mode);
    return (Color){result.r, result.g, result.b};
}

BlendPixel blend_over(BlendPixel d, BlendPixel s, Blend mode) { return over(d, s, mode); }

bool blend_mask(File *file, Frame *dest, Ink ink, Matrix base, float lut[256])
{
    Obj options = ink.mask_options ? *ink.mask_options : (Obj){0};
    return transfer_table(file, get(file, options, "TR"), lut) && group_mask(file, dest, ink, base, options);
}

// Translated outlines can occur both in a pattern fill and in a compound
// clip. Only independent contours can contribute coverage separately.
// Join intersecting control boxes first, including counters, compound
// letters and intersections, and scan their winding numbers together.
enum { PHASES = 16, BIN = 16, PATTERNS = 256 };
typedef struct Part {
    Path path;
    Box box;
    int parent;
    struct Part *next;
} Part;
typedef struct Neighbor {
    struct Neighbor *next;
    int index;
} Neighbor;
typedef struct Cutout {
    struct Cutout *next;
    Path path;
    bool even;
    int w, h, step;
    uint16_t *area;
} Cutout;
typedef struct {
    Arena bank;
    Cutout *set[PATTERNS];
    int budget, visits;
} Cutouts;

static int parent_of(Part *v, int i)
{
    while (v[i].parent != i) {
        v[i].parent = v[v[i].parent].parent;
        i = v[i].parent;
    }
    return i;
}

static Box surround(Box a, Box b)
{
    return (Box){a.x0 < b.x0 ? a.x0 : b.x0, a.y0 < b.y0 ? a.y0 : b.y0, a.x1 > b.x1 ? a.x1 : b.x1,
                 a.y1 > b.y1 ? a.y1 : b.y1};
}

// Partition in device space. A component can meet several bins and
// the contour that connects two components may come last.
static bool separate_parts(Arena *a, Arena *bins, Path path, Matrix m, Box clip, Part **out, int *count)
{
    int w = ((int)(clip.x1 - clip.x0) + BIN - 1) / BIN;
    int h = ((int)(clip.y1 - clip.y0) + BIN - 1) / BIN;
    int total = 0;
    for (int i = 0; i < path.n; ++i) total += path.v[i].verb == MOVE;
    if (total < 2 || total > 100000 || path.v[0].verb != MOVE) return false;
    Part *v = take(a, total, sizeof *v);
    Neighbor **grid = take(bins, (size_t)w * h, sizeof *grid);
    if (!v || !grid) return false;
    memset(grid, 0, (size_t)w * h * sizeof *grid);
    int seen = 0, budget = 32 * total + 1024;
    for (int j = 0; j < path.n;) {
        int start = j;
        Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
        do {
            Point p = path.v[j++].p;
            Point z = map(m, p.x, p.y);
            if (!(fabs(z.x) < 1e8 && fabs(z.y) < 1e8)) return false;
            b = surround(b, (Box){z.x, z.y, z.x, z.y});
        } while (j < path.n && path.v[j].verb != MOVE);
        Box r = intersect(clip, b);
        if (!nonempty(r)) continue;
        int i = seen++;
        v[i] = (Part){.box = b, .path = {path.v + start, j - start}, .parent = i};
        if (b.x1 - b.x0 > 128 || b.y1 - b.y0 > 128) return false;
        int x0 = (int)(r.x0 - clip.x0) / BIN, x1 = ((int)ceil(r.x1 - clip.x0) - 1) / BIN;
        int y0 = (int)(r.y0 - clip.y0) / BIN, y1 = ((int)ceil(r.y1 - clip.y0) - 1) / BIN;
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                Neighbor **bucket = &grid[y * w + x];
                if (--budget < 0) return false;
                for (Neighbor *q = *bucket; q; q = q->next) {
                    if (--budget < 0) return false;
                    Box z = v[q->index].box;
                    if (b.x0 >= z.x1 || z.x0 >= b.x1 || b.y0 >= z.y1 || z.y0 >= b.y1) continue;
                    int u = parent_of(v, i), k = parent_of(v, q->index);
                    if (u != k) v[u > k ? u : k].parent = u < k ? u : k;
                }
                Neighbor *q = take(bins, 1, sizeof *q);
                if (!q) return false;
                *q = (Neighbor){*bucket, i};
                *bucket = q;
            }
    }
    for (int i = seen - 1; i >= 0; --i) {
        int k = parent_of(v, i);
        if (k == i) continue;
        v[k].box = surround(v[k].box, v[i].box);
        v[i].next = v[k].next;
        v[k].next = v + i;
    }
    *out = v;
    *count = seen;
    return true;
}

// The box integral of a translated glyph is a table in continuous
// origin coordinates. Slide the one-pixel window horizontally, then
// vertically. Border cells outside the shape contribute zero.
static bool integrals(Cutout *c)
{
    int w = c->w, h = c->h, step = c->step;
    uint64_t *bits = mem_zero((size_t)w * h, sizeof *bits);
    if (!bits) return false;
    Matrix m = {step, 0, 0, step, 0, 0};
    Builder flat = {0};
    bool ok = flatten(&flat, c->path, m, step * .03) &&
              window_coverage(bits, 0, 0, w, h, view_path(&flat), IDENTITY, c->even);
    clear_path(&flat);
    if (ok) {
        for (int y = 0; y < h; ++y) {
            unsigned sum = 0;
            uint64_t *p = bits + y * w;
            for (int x = 0; x < w; ++x) {
                c->area[y * w + x] = (uint16_t)sum;
                sum += __builtin_popcountll(p[x]);
                if (x >= step) sum -= __builtin_popcountll(p[x - step]);
            }
        }
        for (int x = 0; x < w; ++x) {
            unsigned sum = 0;
            for (int y = 0; y < h; ++y) {
                int i = y * w + x;
                bits[i] = sum;
                sum += c->area[i];
                if (y >= step) sum -= c->area[i - step * w];
            }
        }
        for (int i = 0; i < w * h; ++i) c->area[i] = (uint16_t)bits[i];
    }
    mem_free(bits);
    return ok;
}

// Hashes only select candidates. Check every transformed control
// point and verb, including all subpaths and the fill rule.
static bool same_cutout(const Cutout *p, const Part *v, Matrix m)
{
    int j = 0;
    for (const Part *r = v; r; r = r->next)
        for (int i = 0; i < r->path.n; ++i) {
            Vertex a = r->path.v[i], b = p->path.v[j++];
            Point q = map(m, a.p.x, a.p.y);
            if (a.verb != b.verb || fabs(q.x - b.p.x) > 1e-8 || fabs(q.y - b.p.y) > 1e-8) return false;
        }
    return true;
}

static Cutout *cutout_for(Cutouts *pool, Part *v, Matrix m, bool even)
{
    double width = v->box.x1 - v->box.x0, height = v->box.y1 - v->box.y0;
    if (width > 128 || height > 128) return NULL;
    // Cap the working set per outline. A larger glyph has more
    // positions within it and needs fewer phases per device pixel.
    int step = (int)fmin(PHASES, fmax(4, 160 / sqrt((width + 1) * (height + 1))));
    int w = (int)ceil(width * step + 1e-8) + step + 2;
    int h = (int)ceil(height * step + 1e-8) + step + 2;
    int n = 0;
    for (Part *r = v; r; r = r->next) n += r->path.n;
    unsigned slot = (31u * n + 7u * w + h) & (PATTERNS - 1);
    m.e -= v->box.x0;
    m.f -= v->box.y0;
    int depth = 0;
    for (Cutout *p = pool->set[slot]; p; p = p->next) {
        if (++depth > 16) return NULL;
        if (p->w != w || p->h != h || p->step != step || p->path.n != n || p->even != even) continue;
        if (same_cutout(p, v, m)) return p;
    }
    if (n > 4096 || w * h + 12 * n > pool->budget) return NULL;
    pool->budget -= w * h + 12 * n;
    Cutout *p = take(&pool->bank, 1, sizeof *p);
    Vertex *path = take(&pool->bank, n, sizeof *path);
    uint16_t *area = take(&pool->bank, (size_t)w * h, sizeof *area);
    if (!p || !path || !area) return NULL;
    int j = 0;
    for (Part *r = v; r; r = r->next)
        for (int i = 0; i < r->path.n; ++i) {
            Vertex a = r->path.v[i];
            path[j++] = (Vertex){map(m, a.p.x, a.p.y), a.verb};
        }
    *p = (Cutout){pool->set[slot], {path, n}, even, w, h, step, area};
    if (!integrals(p)) return NULL;
    pool->set[slot] = p;
    return p;
}

enum { INK_LEVELS = 1024 };
typedef struct {
    Gradient g;
    Matrix inverse;
    Point x, y, start;
    double dx, dy, base;
    Pixel colors[INK_LEVELS + 1];
    int levels;
    bool white;
    double extent;
    Byte rgb[4096 * 3];
    int w, h;
} Dye;

// Integrals are at consecutive origins in each direction. All pixels
// touched by this component have the same phase between four integrals.
typedef struct CutoutRow {
    struct CutoutRow *next;
    const uint16_t *src;
    int x0, x1, y1, w, step;
    float a, b, c, d;
} CutoutRow;

static bool locate(CutoutRow *s, Box box, Box clip, const Cutout *p, CutoutRow **rows)
{
    Box r = intersect(clip, box);
    int left = (int)floor(r.x0), top = (int)floor(r.y0);
    int right = (int)ceil(r.x1), end = (int)ceil(r.y1);
    int step = p->step;
    double u = (left + 1 - box.x0) * step, v = (top + 1 - box.y0) * step;
    int ix = (int)u, iy = (int)v, w = p->w;
    if (ix < 0 || iy < 0 || ix + (right - left - 1) * step + 1 >= w || iy + (end - top - 1) * step + 1 >= p->h)
        return false;
    float dx = (float)(u - ix), dy = (float)(v - iy);
    float k = 1.f / (64 * step * step);
    *s = (CutoutRow){
        rows ? rows[top] : NULL, p->area + iy * w + ix, left,       right, end, w, step, k * (1 - dy) * (1 - dx),
        k * (1 - dy) * dx,       k * dy * (1 - dx),     k * dy * dx};
    if (rows) rows[top] = s;
    return true;
}

static void accumulate_stencil(float *mask, const CutoutRow *s)
{
    int w = s->w;
    for (int x = s->x0; x < s->x1; ++x) {
        const uint16_t *t = s->src + (x - s->x0) * s->step;
        mask[x] += s->a * t[0] + s->b * t[1] + s->c * t[w] + s->d * t[w + 1];
    }
}

// A linear ramp needs only its two endpoints when neither the input
// nor the output clamp cuts through the visible parameter interval.
static bool linear_ramp(const Gradient *g)
{
    const Ramp *r = &g->ramp;
    if (g->pieces || r->power != 1) return false;
    for (int j = 0; j < 2; ++j) {
        double u = g->domain[j];
        if (u < r->input[0] || u > r->input[1]) return false;
        for (int i = 0; i < 3; ++i) {
            double v = r->from[i] + u * (r->to[i] - r->from[i]);
            if (!(v >= 0 && v <= 1 && v >= r->range[2 * i] && v <= r->range[2 * i + 1])) return false;
        }
    }
    return true;
}

// The extent of a pixel along the parameter keeps a smooth lookup
// away from steep or discontinuous ramps. The range of either axis
// bounds the radial change even when the centre moves.
static bool prepare_dye(Dye *d, Matrix world, bool tabulate)
{
    if (!invert(world, &d->inverse)) return false;
    const Gradient *g = &d->g;
    Matrix m = d->inverse;
    double span = hypot(m.a, m.b) + hypot(m.c, m.d);
    if (fabs(m.e) > 1e12 || fabs(m.f) > 1e12) return false;
    double width = hypot(g->delta.x, g->delta.y);
    double length = g->radial ? fabs(g->dr) - width : width;
    if (!(length > 0 && span <= length / 64 && span > 0)) return false;
    for (int j = 0; j < g->pieces; ++j) {
        if (g->spans[j].input[0] < 0 ||
            g->edge[j + 1] - g->edge[j] < 2 * fabs(g->domain[1] - g->domain[0]) / INK_LEVELS)
            return false;
    }
    if (!g->pieces && g->ramp.input[0] < 0) return false;
    d->extent = .5 * span / length;
    if (g->radial && ((!g->extend[0] && g->radius && g->radius < span) ||
                      (!g->extend[1] && g->radius + g->dr && g->radius + g->dr < span)))
        return false;
    d->x = (Point){m.a, m.b};
    d->y = (Point){m.c, m.d};
    d->start = (Point){m.e - g->start.x, m.f - g->start.y};
    if (!g->radial) {
        d->dx = (m.a * g->delta.x + m.b * g->delta.y) / g->divisor;
        d->dy = (m.c * g->delta.x + m.d * g->delta.y) / g->divisor;
        d->base = (d->start.x * g->delta.x + d->start.y * g->delta.y) / g->divisor;
        if (!(fabs(d->base) < 1e8)) return false;
    }
    if (!tabulate) return true;
    // Tabulate the colour function in its own parameter, independent
    // of the geometry. A table step must not skip a colour level.
    Gradient unit = *g;
    unit.radial = false;
    unit.start = (Point){0, 0};
    unit.delta = (Point){1, 0};
    unit.divisor = 1;
    d->levels = linear_ramp(g) ? 1 : INK_LEVELS;
    for (int i = 0; i <= d->levels; ++i) {
        Color rgb;
        if (!gradient_sample(&unit, (Point){(double)i / d->levels, 0}, &rgb)) return false;
        d->colors[i] = (Pixel){255 * rgb.r, 255 * rgb.g, 255 * rgb.b, 1};
        if (i && d->levels > 1) {
            Pixel a = d->colors[i - 1], b = d->colors[i];
            if (fabsf(a.r - b.r) > 1 || fabsf(a.g - b.g) > 1 || fabsf(a.b - b.b) > 1) return false;
        }
    }
    return true;
}

// Near a non-extended end, integrate the half-plane cut through the
// pixel. For a circle use its tangent at the closest point on the edge.
static double end_share(const Dye *d, int end, double x, double y, double t)
{
    const Gradient *g = &d->g;
    if (!g->radial) return edge_share(end ? 1 - t : t, d->dx, d->dy);
    double r = g->radius + end * g->dr;
    if (!r) return 1;
    double u = d->start.x + d->x.x * x + d->y.x * y - end * g->delta.x;
    double v = d->start.y + d->x.y * x + d->y.y * y - end * g->delta.y;
    double length = hypot(u, v);
    double z = (end == (g->dr > 0)) ? r - length : length - r;
    if (!length) return z > 0;
    return edge_share(z, (u * d->x.x + v * d->x.y) / length, (u * d->y.x + v * d->y.y) / length);
}

static inline Pixel dye_sample(const Dye *d, double x, double y)
{
    const Gradient *g = &d->g;
    double t;
    if (!g->radial) t = d->base + d->dx * x + d->dy * y;
    else {
        double u = d->start.x + d->x.x * x + d->y.x * y;
        double v = d->start.y + d->x.y * x + d->y.y * y;
        double b = u * g->delta.x + v * g->delta.y + g->radius * g->dr;
        double c = u * u + v * v - g->radius * g->radius;
        double z = b * b + g->divisor * c;
        double r = copysign(sqrt(z > 0 ? z : 0), g->dr);
        t = b * r > 0 ? c / (b + r) : (r - b) / g->divisor;
    }
    float share = 1;
    if (!g->extend[0] && t < d->extent) share = end_share(d, 0, x, y, t);
    if (!g->extend[1] && t > 1 - d->extent) share = end_share(d, 1, x, y, t);
    Pixel z;
    if (!(t > 0)) z = d->colors[0];
    else if (t >= 1) z = d->colors[d->levels];
    else {
        t *= d->levels;
        int i = (int)t;
        float f = t - i;
        z = add(times(d->colors[i], 1 - f), times(d->colors[i + 1], f));
    }
    z.a = share;
    return z;
}

// The page translation between equal samples of the cell must be a
// whole number of pixels. An opaque covering fill makes one period
// independent of the backdrop.
static bool flat_period(Dye *d, File *file, const Placed *op, BlendTile tile_paint)
{
    Program *p = op->draw->ink.pattern;
    Matrix m = concat(op->base, p->matrix);
    Box b;
    const Draw *a = p->first;
    if (!p->complete || p->rich || !a || a->kind != FILL || a->clip || !plain(a->ink) || !path_box(a->path, &b) ||
        !axial(a->ctm) || !contains(mapped_box(a->ctm, b), p->box) || p->box.x1 - p->box.x0 != p->dx ||
        p->box.y1 - p->box.y0 != p->dy || !axial(m))
        return false;
    for (; a; a = a->next)
        if ((a->kind != FILL && a->kind != STROKE) || !plain(a->ink)) return false;
    double w = fabs(m.a) * p->dx + fabs(m.c) * p->dy, h = fabs(m.b) * p->dx + fabs(m.d) * p->dy;
    if (!(w >= 1 && h >= 1 && w * h <= 4096 && w == floor(w) && h == floor(h))) return false;
    Builder path = {0};
    Frame tile = {.w = (int)w, .h = (int)h, .data = d->rgb};
    Draw fill = {.kind = FILL, .ink = {.pattern = p, .alpha = 1}};
    Placed cell = {&fill, IDENTITY, op->base, {0, 0, w, h}};
    bool ok = rectangle(&path, 0, 0, w, h);
    fill.path = view_path(&path);
    memset(d->rgb, 255, 3 * (size_t)w * (size_t)h);
    ok = ok && tile_paint(file_pool(file), &tile, &cell);
    clear_path(&path);
    if (ok) {
        d->w = tile.w;
        d->h = tile.h;
    }
    return ok;
}

static inline void pigment(Byte *q, const Dye *d, int x, int y, float t)
{
    if (!(t > 0)) return;
    Pixel c;
    if (d->w) {
        const Byte *rgb = d->rgb + 3 * ((y % d->h) * d->w + x % d->w);
        c = (Pixel){rgb[0], rgb[1], rgb[2], 1};
    } else c = d->white ? (Pixel){255, 255, 255, 1} : dye_sample(d, x + .5, y + .5);
    t *= c.a;
    q[0] = (Byte)(q[0] + t * (c.r - q[0]) + .5f);
    q[1] = (Byte)(q[1] + t * (c.g - q[1]) + .5f);
    q[2] = (Byte)(q[2] + t * (c.b - q[2]) + .5f);
}

// A path used directly already has its subpaths grouped together.
static bool direct_cutout(Cutouts *pool, const Dye *d, Frame *im, Path path, Matrix m, Box clip, bool even, float alpha)
{
    Part v = {.path = path, .box = {INFINITY, INFINITY, -INFINITY, -INFINITY}};
    for (int j = 0; j < v.path.n; ++j) {
        Point p = v.path.v[j].p;
        Point z = map(m, p.x, p.y);
        if (!(fabs(z.x) < 1e8 && fabs(z.y) < 1e8)) return false;
        v.box = surround(v.box, (Box){z.x, z.y, z.x, z.y});
    }
    Box r = intersect(clip, v.box);
    if (!nonempty(r)) return true;
    Cutout *p = cutout_for(pool, &v, m, even);
    CutoutRow s;
    if (!p || !locate(&s, v.box, clip, p, NULL)) return false;
    int w = p->w, top = (int)floor(r.y0);
    if ((pool->visits -= (s.y1 - top) * (s.x1 - s.x0)) < 0) return false;
    for (int y = top; y < s.y1; ++y) {
        Byte *dst = im->data + 3 * ((size_t)y * (size_t)im->w + (size_t)s.x0);
        for (int x = s.x0; x < s.x1; ++x, dst += 3) {
            const uint16_t *f = s.src + (x - s.x0) * s.step;
            float t = s.a * f[0] + s.b * f[1] + s.c * f[w] + s.d * f[w + 1];
            pigment(dst, d, x, y, t * alpha);
        }
        if (y + 1 < s.y1) s.src += s.step * w;
    }
    return true;
}

// An overlapping component or a bank of distinct shapes can exceed
// the table budget. Scan it once in the clipped box at its true origin.
static bool broad_outline(Cutouts *pool, const Dye *d, Frame *im, Path path, Matrix m, Box clip, bool even, float alpha)
{
    if (path.n > (1 << 17)) return false;
    Draw fill = {.kind = FILL, .ink = {.alpha = 1, .color = {1, 1, 1}}, .path = path, .even = even};
    Placed white = {&fill, m, IDENTITY, clip};
    Box b;
    if (!mark_bounds(white, &b)) return false;
    if (!nonempty(b)) return true;
    int x0 = (int)floor(b.x0), y0 = (int)floor(b.y0);
    int w = (int)ceil(b.x1) - x0, h = (int)ceil(b.y1) - y0;
    if ((size_t)w * h > (1 << 20) || (pool->visits -= w * h) < 0) return false;
    Frame mask = {.w = w, .h = h, .data = mem_zero((size_t)w * h, 3)};
    white.ctm.e -= x0;
    white.ctm.f -= y0;
    white.bounds = (Box){0, 0, w, h};
    bool ok = mask.data && paint(NULL, &mask, &white, 1, false);
    for (int y = 0; ok && y < h; ++y) {
        Byte *q = im->data + 3 * ((size_t)(y0 + y) * im->w + x0);
        for (int x = 0; x < w; ++x, q += 3) {
            Byte ink = mask.data[3 * (y * w + x)];
            if (ink) pigment(q, d, x + x0, y + y0, alpha * (ink / 255.f));
        }
    }
    mem_free(mask.data);
    return ok;
}

// All allocations and geometric checks precede any update to the
// destination. Stream one row, preserving subpixel contributions from
// disjoint components which happen to lie in the same pixel.
static void paint_cutouts(Frame *im, const Dye *d, float alpha, float *mask, CutoutRow **rows, int y0, int y1)
{
    CutoutRow *active = NULL;
    memset(mask, 0, (size_t)im->w * sizeof *mask);
    for (int y = y0; y < y1; ++y) {
        for (CutoutRow *s = rows[y]; s;) {
            CutoutRow *next = s->next;
            s->next = active;
            active = s;
            s = next;
        }
        int lo = im->w, hi = 0;
        for (CutoutRow **link = &active; *link;) {
            CutoutRow *s = *link;
            if (s->x0 < lo) lo = s->x0;
            if (s->x1 > hi) hi = s->x1;
            accumulate_stencil(mask, s);
            if (y + 1 == s->y1) *link = s->next;
            else {
                s->src += s->step * s->w;
                link = &s->next;
            }
        }
        Byte *q = im->data + 3 * ((size_t)y * (size_t)im->w + (size_t)lo);
        for (int x = lo; x < hi; ++x, q += 3) {
            float t = mask[x];
            if (!(t > 0)) continue;
            mask[x] = 0;
            t = lesser(t, 1) * alpha;
            pigment(q, d, x, y, t);
        }
    }
}

static bool apply_cutouts(Cutouts *pool, Arena *a, const Dye *d, Frame *im, const Placed *op)
{
    const Draw *draw = op->draw;
    const Clip *c = draw->clip;
    Matrix m = op->ctm;
    Box clip = intersect(op->bounds, (Box){0, 0, im->w, im->h});
    Path path = draw->path;
    bool even = draw->even;
    if (draw->kind == SHADING) {
        if (!c || d->white) return false;
        path = c->path;
        m = concat(op->base, c->ctm);
        even = c->even;
        c = c->parent;
    } else if (draw->kind != FILL) return false;
    int depth = 0;
    for (; c; c = c->parent) {
        Matrix world = concat(op->base, c->ctm);
        Box b;
        if (++depth > 128 || !matrix_ok(world) || !axial(world) || !path_box(c->path, &b)) return false;
        clip = intersect(clip, clip_area(world, b));
    }
    if (!matrix_ok(m) || !nonempty(clip) || clip.x0 != floor(clip.x0) || clip.y0 != floor(clip.y0) ||
        clip.x1 != floor(clip.x1) || clip.y1 != floor(clip.y1))
        return false;
    // A compact clip can be integrated directly with all its counters.
    if (path.n <= 4096 && direct_cutout(pool, d, im, path, m, clip, even, draw->ink.alpha)) return true;
    if (draw->pattern_glyph || path.n < 32 || pool->visits < 0) return false;
    Part *parts = NULL;
    int n = 0;
    // Only the component list is needed while building the integral
    // tables. Release the spatial index before allocating row records.
    Arena bins = {0};
    bool split = separate_parts(a, &bins, path, m, clip, &parts, &n);
    reset(&bins);
    if (!split) return broad_outline(pool, d, im, path, m, clip, even, draw->ink.alpha);
    if (!n) return true;
    CutoutRow **rows = take(a, im->h, sizeof *rows);
    float *mask = take(a, im->w, sizeof *mask);
    if (!rows || !mask) return false;
    memset(rows, 0, (size_t)im->h * sizeof *rows);
    int top = im->h, end = 0;
    for (int i = 0; i < n; ++i)
        if (parts[i].parent == i) {
            Cutout *p = cutout_for(pool, parts + i, m, even);
            if (!p) return broad_outline(pool, d, im, path, m, clip, even, draw->ink.alpha);
            if ((pool->visits -= p->w * p->h / p->step / p->step) < 0) return false;
            CutoutRow *s = take(a, 1, sizeof *s);
            if (!s || !locate(s, parts[i].box, clip, p, rows)) return false;
            int y = (int)floor(parts[i].box.y0);
            if (y < top) top = y;
            if (s->y1 > end) end = s->y1;
        }
    paint_cutouts(im, d, draw->ink.alpha, mask, rows, top < 0 ? 0 : top, end);
    return true;
}

// The colour function depends on the parameter domain, the segment
// bounds and each ramp. Its table is independent of the shading's
// position, extension flags and choice of axial or radial coordinates.
static bool same_ramp(const Gradient *a, const Gradient *b)
{
    if (a->pieces != b->pieces || memcmp(a->domain, b->domain, sizeof a->domain)) return false;
    int n = a->pieces;
    if (!n) return !memcmp(&a->ramp, &b->ramp, sizeof a->ramp);
    return !memcmp(a->spans, b->spans, n * sizeof *a->spans) && !memcmp(a->edge, b->edge, (n + 1) * sizeof *a->edge) &&
           !memcmp(a->encode, b->encode, 2 * n * sizeof *a->encode);
}

static bool compatible_brush(const Placed *a, const Placed *b)
{
    const Draw *p = a->draw, *q = b->draw;
    if (p->kind != q->kind || q->ink.mode != NORMAL || q->ink.mask) return false;
    if (p->kind == SHADING) return q->clip != NULL;
    if (p->ink.pattern && p->ink.pattern->shading.kind) return q->ink.pattern && q->ink.pattern->shading.kind;
    return p->ink.pattern == q->ink.pattern && !memcmp(&a->base, &b->base, sizeof(Matrix));
}

int blend_stencils(File *file, Frame *im, const Placed *ops, int count, BlendTile tile_paint)
{
    const Draw *d = ops[0].draw;
    if ((int64_t)im->w * im->h > (1 << 24) || d->ink.mode != NORMAL || d->ink.mask) return 0;
    Program *pattern = d->ink.pattern;
    bool direct = d->kind == SHADING && d->clip;
    if (!direct && (d->kind != FILL || (file && !pattern))) return 0;
    if (!d->pattern_glyph && (direct ? d->clip->path.n : d->path.n) < 32 &&
        (!file || count < 2 || !compatible_brush(ops, ops + 1)))
        return 0;
    Dye color;
    color.w = color.h = 0;
    color.white = !file;
    if (file && !direct && !pattern->shading.kind) {
        if (!d->pattern_glyph || !tile_paint || !flat_period(&color, file, ops, tile_paint)) return 0;
    }
    // The persistent bank can hold at most 4 MiB of integral images
    // and outline coordinates. Release the spatial index after each mark.
    Cutouts pool = {.budget = 1 << 21, .visits = 1 << 24};
    Bytes previous = {0};
    Matrix world = IDENTITY;
    int i = 0;
    for (; i < count; ++i) {
        if (i && !compatible_brush(ops, ops + i)) break;
        if (file && !color.w) {
            const Draw *p = ops[i].draw;
            Obj source = direct ? p->resource : p->ink.pattern->shading;
            Matrix m = direct ? ops[i].ctm : concat(ops[i].base, p->ink.pattern->matrix);
            bool changed = !i || source.raw.data != previous.data || source.raw.len != previous.len;
            bool rebuild = false;
            if (changed) {
                Gradient g;
                if (field(source, "Background").kind || !gradient_load(&g, file, source)) break;
                rebuild = !i || !same_ramp(&color.g, &g);
                color.g = g;
                previous = source.raw;
            }
            if (changed || memcmp(&m, &world, sizeof m)) {
                if (!prepare_dye(&color, m, rebuild)) break;
                world = m;
            }
        }
        Arena a = {0};
        bool ok = apply_cutouts(&pool, &a, &color, im, ops + i);
        reset(&a);
        if (!ok) break;
    }
    reset(&pool.bank);
    return i;
}
