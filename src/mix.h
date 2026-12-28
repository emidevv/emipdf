// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "blend.h"

// Rows of pixels that are to be mixed: their colours times their opacity, and the opacity, each
// in an array of its own.
enum { LANES = 8, CHANNELS = 4 };
static inline int lanes(int n) { return (n + LANES - 1) & -LANES; }
typedef struct {
    float *v[CHANNELS];  // the last one can be missing below others: all is opaque there
} Planes;

// Put a row on another one, or one pixel on all of it, for a multiple of LANES. Of each pixel a part is seen, or all
// of it without one, times alpha.
void mix_rows(Blend mode, Planes under, Planes over, const float *part, float alpha, int n);
void mix_color(Blend mode, Planes under, BlendPixel over, const float *part, float alpha, int n);
// A colour takes the place of all that is there, or of a part of it.
void mix_swap(Planes under, BlendPixel p, const float *part, int n);
// Between a picture and planes. A second picture has the same marks on black paper. Without it the
// planes are opaque, or white paper lies below them.
void mix_load(Planes out, const Byte *white, const Byte *black, int n);
void mix_store(Planes in, Byte *white, Byte *black, int n);
