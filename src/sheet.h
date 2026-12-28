// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"
#include <string.h>

// Exact areas under the edges of outlines, row by row: a row holds the difference of each
// pixel from the one before it. All colours are multiplied by their opacity.
typedef struct {
    double r, g, b, a;
} Pixel;

typedef double Channels __attribute__((vector_size(32), aligned(8)));
// A first difference is the difference of two neighboring premultiplied
// colors, hence in [-1,1] after all sectors have contributed. Accumulate
// modulo 4 with thirty fractional bits. The partial sums need no bound.
typedef uint32_t Delta __attribute__((vector_size(16), aligned(4)));
typedef int32_t SignedDelta __attribute__((vector_size(16), aligned(4)));

static inline Delta pack_delta(Channels c)
{
    // The ink is already scaled by 2^30. Each tent's area
    // and each difference of input colors has magnitude at most one.
    Channels rounded = c + 0x1.8p52;
    typedef uint64_t Bits __attribute__((vector_size(32)));
    Bits bits;
    memcpy(&bits, &rounded, sizeof bits);
    return __builtin_convertvector(bits, Delta);
}

// The two coordinates have already been ordered and bounded by
// the caller. The element after the last column holds its remainder.
static inline void span(Delta *p, double lo, double hi, double h, const Channels *color)
{
    int i = (int)lo, j = (int)hi;
    if (i == j) {
        double f = .5 * (lo + hi) - i;
        // Preserve the sum across the two columns, even near a tie.
        Delta right = pack_delta(*color * (h * f));
        p[0] += pack_delta(*color * h) - right;
        p[1] += right;
    } else {
        double t = i + 1. - lo, u = hi - j;
        double l = .5 * t * t, r = .5 * u * u;
        Channels c = *color * (h / (hi - lo));
        p[0] += pack_delta(c * l);
        if (j == i + 1) {
            p[1] += pack_delta(c * ((hi - lo) - l - r));
        } else {
            p[1] += pack_delta(c * (.5 + t - l));
            Delta whole = pack_delta(c);
            for (int x = 2; x < j - i; ++x) p[x] += whole;
            p[j - i] += pack_delta(c * (.5 + u - r));
        }
        p[j - i + 1] += pack_delta(c * r);
    }
}

// Quantize once after compositing. Round nearest with ties to even.
// Storing normalized intensities in float before the last rounding
// avoids breaking half-level ties on double summation noise.
static inline Byte quantize(double x) { return x <= 0 ? 0 : x < 1 ? (Byte)lrint(255. * (float)x) : 255; }

static inline void apply_pixel(Byte *dst, Pixel p)
{
    // One colour can also take the place of another.
    if (p.a <= 0 && p.r == 0 && p.g == 0 && p.b == 0) return;
    double bg = (1 - p.a) / 255.;
    dst[0] = quantize(p.r + bg * dst[0]);
    dst[1] = quantize(p.g + bg * dst[1]);
    dst[2] = quantize(p.b + bg * dst[2]);
}

static inline void apply_deltas(Byte *dst, const Delta *line, int w)
{
    Delta sum = {0};
    for (int x = 0; x < w; ++x, dst += 3) {
        sum += line[x];
        Channels value = __builtin_convertvector((SignedDelta)sum, Channels) * 0x1p-30;
        Pixel c;
        memcpy(&c, &value, sizeof c);
        apply_pixel(dst, c);
    }
}
