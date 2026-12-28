// SPDX-License-Identifier: AGPL-3.0-or-later
// The rows of mix.c against the formulas as ISO 32000-1 writes them (11.3.5 and 11.3.6), one pixel after the other.
#include "mix.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MOST = 40, ROOM = MOST + LANES };
typedef struct {
    double v[3];
} Rgb;

static double chance(void) { return rand() % 8 ? rand() / (double)RAND_MAX : rand() % 3 / 2.; }
static double lum(Rgb c) { return .3 * c.v[0] + .59 * c.v[1] + .11 * c.v[2]; }
static double low(Rgb c) { return fmin(c.v[0], fmin(c.v[1], c.v[2])); }
static double high(Rgb c) { return fmax(c.v[0], fmax(c.v[1], c.v[2])); }

static Rgb set_lum(Rgb c, double l)
{
    const double d = l - lum(c);
    for (int k = 0; k < 3; ++k) c.v[k] += d;
    const double lo = low(c), hi = high(c);
    for (int k = 0; k < 3 && lo < 0; ++k) c.v[k] = l + (c.v[k] - l) * l / (l - lo);
    for (int k = 0; k < 3 && hi > 1; ++k) c.v[k] = l + (c.v[k] - l) * (1 - l) / (hi - l);
    return c;
}
static Rgb set_sat(Rgb c, double s)
{
    const double lo = low(c), hi = high(c);
    for (int k = 0; k < 3; ++k) c.v[k] = hi > lo ? (c.v[k] - lo) * s / (hi - lo) : 0;
    return c;
}
static double sat(Rgb c) { return high(c) - low(c); }

static double separate(Blend mode, double b, double s)
{
    const double d = b <= .25 ? ((16 * b - 12) * b + 4) * b : sqrt(b);
    switch (mode) {
    case MULTIPLY: return b * s;
    case SCREEN: return b + s - b * s;
    case OVERLAY: return b <= .5 ? 2 * b * s : 2 * b - 1 + s - (2 * b - 1) * s;
    case HARD_LIGHT: return s <= .5 ? 2 * b * s : 2 * s - 1 + b - (2 * s - 1) * b;
    case DARKEN: return fmin(b, s);
    case LIGHTEN: return fmax(b, s);
    case DODGE: return s < 1 ? fmin(1, b / (1 - s)) : 1;
    case BURN: return s > 0 ? 1 - fmin(1, (1 - b) / s) : 0;
    case SOFT_LIGHT: return s <= .5 ? b - (1 - 2 * s) * b * (1 - b) : b + (2 * s - 1) * (d - b);
    case DIFFERENCE: return fabs(b - s);
    case EXCLUSION: return b + s - 2 * b * s;
    default: return s;
    }
}
static Rgb blended(Blend mode, Rgb b, Rgb s)
{
    if (mode == HUE) return set_lum(set_sat(s, sat(b)), lum(b));
    if (mode == SATURATION) return set_lum(set_sat(b, sat(s)), lum(b));
    if (mode == COLOR) return set_lum(s, lum(b));
    if (mode == LUMINOSITY) return set_lum(b, lum(s));
    for (int k = 0; k < 3; ++k) s.v[k] = separate(mode, b.v[k], s.v[k]);
    return s;
}

static bool near(float got, double wanted) { return fabs(got - wanted) < 3e-5; }

// Colours that are not multiplied with their opacity, and what should come out multiplied.
static bool row(Blend mode, int n, bool opaque, bool flat, bool parts)
{
    static float room[3][CHANNELS][ROOM];
    float part[ROOM] = {0};
    Rgb below[MOST], over[MOST];
    double ab[MOST], as[MOST];
    const double alpha = chance();
    Planes under = {{room[0][0], room[0][1], room[0][2], opaque ? NULL : room[0][3]}},
           source = {{room[1][0], room[1][1], room[1][2], room[1][3]}};
    memset(room, 0, sizeof room);
    for (int i = 0; i < n; ++i) {
        ab[i] = opaque ? 1 : chance();
        as[i] = flat && i ? as[0] : chance();
        part[i] = (float)chance();
        for (int k = 0; k < 3; ++k) {
            below[i].v[k] = chance();
            over[i].v[k] = flat && i ? over[0].v[k] : chance();
            room[0][k][i] = (float)(below[i].v[k] * ab[i]);
            room[1][k][i] = (float)(over[i].v[k] * as[i]);
        }
        room[0][3][i] = (float)ab[i];
        room[1][3][i] = (float)as[i];
    }
    const float *seen = parts ? part : NULL;
    const BlendPixel first = {room[1][0][0], room[1][1][0], room[1][2][0], room[1][3][0]};
    if (flat) mix_color(mode, under, first, seen, (float)alpha, lanes(n));
    else mix_rows(mode, under, source, seen, (float)alpha, lanes(n));
    for (int i = 0; i < n; ++i) {
        const double a = as[i] * (parts ? part[i] : 1) * alpha;
        const Rgb b = blended(mode, below[i], over[i]);
        for (int k = 0; k < 3; ++k) {
            const double c = (1 - a) * ab[i] * below[i].v[k] + a * ((1 - ab[i]) * over[i].v[k] + ab[i] * b.v[k]);
            if (near(room[0][k][i], c)) continue;
            fprintf(stderr, "mode %d: %g for %g\n", mode, room[0][k][i], c);
            return false;
        }
        if (!opaque && !near(room[0][3][i], a + ab[i] - a * ab[i])) return false;
    }
    return true;
}

// A picture on white and on black paper comes out as it went in.
static bool stored(int n)
{
    Byte white[3 * MOST], black[3 * MOST], again[2][3 * MOST];
    float v[CHANNELS][ROOM];
    const Planes p = {{v[0], v[1], v[2], v[3]}};
    for (int i = 0; i < n; ++i) {
        const int open = rand() % 256;
        for (int k = 0; k < 3; ++k) {
            black[3 * i + k] = (Byte)(rand() % (256 - open));
            white[3 * i + k] = (Byte)(black[3 * i + k] + open);
        }
    }
    mix_load(p, white, black, n);
    mix_store(p, again[0], again[1], n);
    return !memcmp(white, again[0], 3 * (size_t)n) && !memcmp(black, again[1], 3 * (size_t)n);
}

static bool swapped(int n)
{
    float v[CHANNELS][ROOM] = {{0}}, old[CHANNELS][ROOM], part[ROOM] = {0};
    const BlendPixel p = {.1f, .2f, .3f, .4f};
    const float c[] = {p.r, p.g, p.b, p.a};
    for (int i = 0; i < n * CHANNELS; ++i) v[i % CHANNELS][i / CHANNELS] = (float)chance();
    for (int i = 0; i < n; ++i) part[i] = (float)chance();
    memcpy(old, v, sizeof v);
    mix_swap((Planes){{v[0], v[1], v[2], v[3]}}, p, part, n);
    for (int k = 0; k < CHANNELS; ++k)
        for (int i = 0; i < n; ++i)
            if (!near(v[k][i], part[i] * c[k] + (1 - part[i]) * old[k][i])) return false;
    mix_swap((Planes){{v[0], v[1], v[2], v[3]}}, p, NULL, n);
    return v[0][0] == p.r && v[3][n - 1] == p.a;
}

int main(void)
{
    srand(1);
    for (int i = 0; i < 40000; ++i)
        if (!row((Blend)(i % (LUMINOSITY + 1)), 1 + rand() % MOST, rand() & 1, rand() & 1, rand() & 1)) return 1;
    for (int n = 1; n <= MOST; ++n)
        if (!stored(n) || !swapped(n)) return 1;
    puts("Rows of colours are mixed as the standard says");
    return 0;
}
