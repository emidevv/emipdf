// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

typedef unsigned char Byte;
typedef struct {
    const Byte *data;
    size_t len;
} Bytes;

// Memory for the finished page belongs to the caller. Rows are packed RGB8.
typedef struct {
    Byte *data;
    int w, h;
    double width, height;  // points, after UserUnit and rotation
    bool lacking;          // something of the page is left out
} Frame;

static inline bool dimensions(Frame *im, double w, double h, int side)
{
    if (!(w > 0 && h > 0 && w < 1e16 && h < 1e16 && side > 0 && side <= 16384)) return false;
    im->width = w;
    im->height = h;
    double k = side / fmax(w, h);
    if (!isfinite(k) || k > 1e16) return false;
    im->w = (int)fmax(1, w * k + 0.5);
    im->h = (int)fmax(1, h * k + 0.5);
    return true;
}
