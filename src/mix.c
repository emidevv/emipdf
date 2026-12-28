// SPDX-License-Identifier: AGPL-3.0-or-later
// The blend functions of ISO 32000-1, 11.3.5, for many pixels at a time. With colours that are
// multiplied with their opacity the general formula (11.3.6) is
//     r = (1 - as) b + (1 - ab) s + ab as B(b / ab, s / as)
// and its last term can mostly be had without a division.
#include "mix.h"
#include <math.h>
#include <string.h>

typedef float V __attribute__((vector_size(4 * LANES)));
typedef int32_t M __attribute__((vector_size(4 * LANES)));

static inline V load(const float *p)
{
    V v;
    memcpy(&v, p, sizeof v);
    return v;
}
static inline void store(float *p, V v) { memcpy(p, &v, sizeof v); }
static inline V all(float v) { return (V){v, v, v, v, v, v, v, v}; }
static inline V pick(M m, V a, V b) { return (V)(((M)a & m) | ((M)b & ~m)); }
static inline V least(V a, V b) { return pick(a < b, a, b); }
static inline V most(V a, V b) { return pick(a > b, a, b); }
static inline V size(V a) { return (V)((M)a & 0x7fffffff); }
static inline V root(V a)
{
    for (int i = 0; i < LANES; ++i) a[i] = sqrtf(a[i]);
    return a;
}

typedef struct {
    V r, g, b;
} Three;

static inline V lum(Three c) { return .3f * c.r + .59f * c.g + .11f * c.b; }
static inline V low(Three c) { return least(c.r, least(c.g, c.b)); }
static inline V high(Three c) { return most(c.r, most(c.g, c.b)); }

static inline Three with_lum(Three c, V l)
{
    const V one = all(1), d = l - lum(c);
    c = (Three){c.r + d, c.g + d, c.b + d};
    const V lo = low(c), hi = high(c);
    V k = one;
    k = pick((lo < 0) & (l > lo), l / (l - lo), k);
    k = pick((hi > 1) & (hi > l), k * ((1 - l) / (hi - l)), k);
    return (Three){l + (c.r - l) * k, l + (c.g - l) * k, l + (c.b - l) * k};
}

static inline Three with_sat(Three c, V s)
{
    const V lo = low(c), span = high(c) - lo, k = pick(span > 0, s / span, all(0));
    return (Three){(c.r - lo) * k, (c.g - lo) * k, (c.b - lo) * k};
}

static inline V soft_light(V b, V s)
{
    const V dark = b - (1 - 2 * s) * b * (1 - b);
    const V curve = pick(b <= .25f, ((16 * b - 12) * b + 4) * b, root(b));
    return pick(s <= .5f, dark, b + (2 * s - 1) * (curve - b));
}

// ab as B(b / ab, s / as) for one channel, where a = ab as
static inline V channel_term(Blend mode, V b, V ab, V s, V as)
{
    const V a = ab * as, none = all(0);
    switch (mode) {
    case MULTIPLY: return s * b;
    case SCREEN: return b * as + s * ab - s * b;
    case EXCLUSION: return b * as + s * ab - 2 * s * b;
    case DIFFERENCE: return size(s * ab - b * as);
    case DARKEN: return least(s * ab, b * as);
    case LIGHTEN: return most(s * ab, b * as);
    case OVERLAY: return pick(2 * b <= ab, 2 * s * b, a - 2 * (as - s) * (ab - b));
    case HARD_LIGHT: return pick(2 * s <= as, 2 * s * b, a - 2 * (as - s) * (ab - b));
    // As in most viewers a white source makes white of black, and a black one black of white.
    case DODGE: return pick(s >= as, a, least(a, b * as * as / (as - s)));
    case BURN: return pick(s <= 0, none, most(none, a - (ab - b) * as * as / s));
    default: return b * as;
    }
}

static inline Three colors_term(Blend mode, Three b, V ab, Three s, V as)
{
    const V a = ab * as, kb = pick(ab > 0, 1 / ab, all(0)), ks = pick(as > 0, 1 / as, all(0));
    b = (Three){b.r * kb, b.g * kb, b.b * kb};
    s = (Three){s.r * ks, s.g * ks, s.b * ks};
    Three c;
    if (mode == LUMINOSITY) c = with_lum(b, lum(s));
    else if (mode == HUE) c = with_lum(with_sat(s, high(b) - low(b)), lum(b));
    else if (mode == SATURATION) c = with_lum(with_sat(b, high(s) - low(s)), lum(b));
    else if (mode == COLOR) c = with_lum(s, lum(b));
    else c = (Three){soft_light(b.r, s.r), soft_light(b.g, s.g), soft_light(b.b, s.b)};
    return (Three){c.r * a, c.g * a, c.b * a};
}

typedef struct {
    Planes rows;  // or the same everywhere
    V same[CHANNELS];
    bool plain;
    const float *part;
    V alpha;
} Over;

// What lies below is opaque if it has no plane for the opacity.
static inline __attribute__((always_inline)) void mix(Blend mode, bool apart, bool opaque, Planes under, const Over o,
                                                      int n)
{
    float *const r = under.v[0], *const g = under.v[1], *const b = under.v[2], *const a = under.v[3];
    for (int i = 0; i < n; i += LANES) {
        const V k = o.part ? o.alpha * load(o.part + i) : o.alpha;
        const V as = k * (o.plain ? o.same[3] : load(o.rows.v[3] + i));
        const V rs = 1 - as, ab = opaque ? all(1) : load(a + i);
        const Three d = {load(r + i), load(g + i), load(b + i)};
        Three s = {o.same[0], o.same[1], o.same[2]};
        if (!o.plain) s = (Three){load(o.rows.v[0] + i), load(o.rows.v[1] + i), load(o.rows.v[2] + i)};
        s = (Three){k * s.r, k * s.g, k * s.b};
        Three c = {rs * d.r + s.r, rs * d.g + s.g, rs * d.b + s.b};
        if (mode != NORMAL) {
            const Three t = apart ? (Three){channel_term(mode, d.r, ab, s.r, as), channel_term(mode, d.g, ab, s.g, as),
                                            channel_term(mode, d.b, ab, s.b, as)}
                                  : colors_term(mode, d, ab, s, as);
            if (opaque) c = (Three){rs * d.r + t.r, rs * d.g + t.g, rs * d.b + t.b};
            else c = (Three){c.r - ab * s.r + t.r, c.g - ab * s.g + t.g, c.b - ab * s.b + t.b};
        }
        store(r + i, c.r);
        store(g + i, c.g);
        store(b + i, c.b);
        if (!opaque) store(a + i, as + rs * ab);
    }
}

static inline __attribute__((always_inline)) void mix_any(Blend mode, bool opaque, Planes under, const Over over, int n)
{
    switch (mode) {
    case NORMAL: mix(NORMAL, true, opaque, under, over, n); break;
    case MULTIPLY: mix(MULTIPLY, true, opaque, under, over, n); break;
    case SCREEN: mix(SCREEN, true, opaque, under, over, n); break;
    case OVERLAY: mix(OVERLAY, true, opaque, under, over, n); break;
    case DARKEN: mix(DARKEN, true, opaque, under, over, n); break;
    case LIGHTEN: mix(LIGHTEN, true, opaque, under, over, n); break;
    case DODGE: mix(DODGE, true, opaque, under, over, n); break;
    case BURN: mix(BURN, true, opaque, under, over, n); break;
    case HARD_LIGHT: mix(HARD_LIGHT, true, opaque, under, over, n); break;
    case DIFFERENCE: mix(DIFFERENCE, true, opaque, under, over, n); break;
    case EXCLUSION: mix(EXCLUSION, true, opaque, under, over, n); break;
    case LUMINOSITY: mix(LUMINOSITY, false, opaque, under, over, n); break;
    case HUE: mix(HUE, false, opaque, under, over, n); break;
    case SATURATION: mix(SATURATION, false, opaque, under, over, n); break;
    case COLOR: mix(COLOR, false, opaque, under, over, n); break;
    default: mix(SOFT_LIGHT, false, opaque, under, over, n);
    }
}

void mix_rows(Blend mode, Planes under, Planes over, const float *part, float alpha, int n)
{
    const Over o = {.rows = over, .part = part, .alpha = all(alpha)};
    if (under.v[3]) mix_any(mode, false, under, o, n);
    else mix_any(mode, true, under, o, n);
}

void mix_color(Blend mode, Planes under, BlendPixel over, const float *part, float alpha, int n)
{
    const Over o = {.same = {all(over.r), all(over.g), all(over.b), all(over.a)},
                    .plain = true,
                    .part = part,
                    .alpha = all(alpha)};
    if (under.v[3]) mix_any(mode, false, under, o, n);
    else mix_any(mode, true, under, o, n);
}

void mix_swap(Planes under, BlendPixel p, const float *part, int n)
{
    const float c[CHANNELS] = {p.r, p.g, p.b, p.a};
    for (int k = 0; k < CHANNELS; ++k) {
        float *restrict to = under.v[k];
        const float v = c[k];
        if (part)
            for (int i = 0; i < n; ++i) to[i] += part[i] * (v - to[i]);
        else
            for (int i = 0; i < n; ++i) to[i] = v;
    }
}

void mix_load(Planes out, const Byte *white, const Byte *black, int n)
{
    float *restrict r = out.v[0], *restrict g = out.v[1], *restrict b = out.v[2], *restrict a = out.v[3];
    const float part = 1 / 255.f;
    const Byte *k = black ? black : white;
    for (int i = 0; i < n; ++i) {
        r[i] = k[3 * i] * part;
        g[i] = k[3 * i + 1] * part;
        b[i] = k[3 * i + 2] * part;
    }
    for (int i = 0; a && i < n; ++i) a[i] = 1;
    for (int i = 0; a && black && i < n; ++i) {
        const int open = white[3 * i] + white[3 * i + 1] + white[3 * i + 2] - k[3 * i] - k[3 * i + 1] - k[3 * i + 2];
        const float v = 1 - (float)open * (part / 3);
        a[i] = v > 1 ? 1 : v;
        r[i] = r[i] > a[i] ? a[i] : r[i];
        g[i] = g[i] > a[i] ? a[i] : g[i];
        b[i] = b[i] > a[i] ? a[i] : b[i];
    }
}

static inline Byte level(float v)
{
    v = v * 255 + .5f;
    v = v > 0 ? v : 0;  // also if it is no number
    return (Byte)(int)(v < 255 ? v : 255);
}

void mix_store(Planes in, Byte *white, Byte *black, int n)
{
    const float *restrict r = in.v[0], *restrict g = in.v[1], *restrict b = in.v[2], *restrict a = in.v[3];
    for (int i = 0; i < n; ++i) {
        const float rest = a ? 1 - a[i] : 0;
        white[3 * i] = level(r[i] + rest);
        white[3 * i + 1] = level(g[i] + rest);
        white[3 * i + 2] = level(b[i] + rest);
    }
    for (int i = 0; black && i < n; ++i) {
        black[3 * i] = level(r[i]);
        black[3 * i + 1] = level(g[i]);
        black[3 * i + 2] = level(b[i]);
    }
}
