// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "file.h"
#include "paint.h"

// Bounded packed grayscale, RGB and stencil samples. Coordinates follow
// PDF image order, first row at the top. Inline data belongs to the scene.
typedef struct Samples {
    Bytes raw;
    size_t stride;
    int w, h, n, bits;
    bool stencil, interpolate;
    bool keyed;  // premultiplied RGBA, keyed on the original samples before colour conversion
    double decode[6];
} Samples;

// What the parameters of CCITTFaxDecode say (ISO 32000-1, table 11), as the library takes it.
typedef struct {
    int k, eol, align, cols, rows, end, black;
} Fax;
bool fax_open(File *file, Obj params, Fax *fax);
// The /ColorTransform of a JPEG picture, or -1.
bool jpeg_transform(File *file, Obj params, int *transform);

// What an inline picture in one of these two codes has in front of its data. It is decoded when
// it is painted, and then n is one of the first two numbers.
enum { FAX_LATER = -1, JPEG_LATER = -2 };
typedef struct {
    int n;  // components
    int transform;
    Fax fax;
    double decode[8];
} CodecHeader;

// Start after BI and leave the lexer immediately after EI. An unknown parameter
// or a named colour space fails. The picture can lie in no file.
Samples *inline_samples(File *file, Arena *arena, Lexer *s);
