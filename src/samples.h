// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "paint.h"

// Bounded packed grayscale, RGB and stencil samples. Coordinates follow
// PDF image order, first row at the top. Inline data belongs to the scene.
typedef struct Samples {
    Bytes raw;
    size_t stride;
    int w, h, n, bits;
    bool stencil, keyed;
    double decode[6];
    int key[6];
} Samples;

// Start after BI. Decode only unambiguous raw inline images and leave
// the lexer immediately after EI. Any filter or unknown parameter fails.
Samples *inline_samples(Arena *arena, Lexer *s);
