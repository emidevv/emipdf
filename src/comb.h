// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "jpx.h"
#include <stddef.h>

// Rows of samples that are laid onto the pixels of a page as they come. Colours have 16 steps for
// each of 8 bits, weights and opacities 32768 steps up to one, or as many as there is room for.
// All rows have room behind them for 32 more, which are read and written.

// What each pixel takes of a row: taps samples from first on. taps is 4 or a multiple of 8, and
// the pixels are filled up to a multiple of 4. cover is how much of a pixel there is at all.
typedef struct {
    int n, taps, lo, hi, *first;
    int16_t *weight, *cover;
} Comb;

typedef struct {
    Jpx *jpx;
    int parts;  // 1 for gray, 3 for RGB, any with a function that makes RGB of
                // the samples from column a to b, in the same steps
    void (*colors)(const void *space, const int16_t *const in[], int16_t *const out[3], int a, int b);
    const void *space;
    bool twice;  // pixels beneath each other can take the same two rows
    Comb x, y;
    struct {
        const Byte *data;  // rows of a mask, or NULL
        size_t stride;
        const int16_t *opacity;  // for each value of a byte, NULL for single bits
        bool off;                // which bits are transparent
        Comb x, y;
    } mask;
    const uint64_t *inside;  // points of each pixel within the clip, or NULL
    Byte *page[2];           // the first pixel, and that of another page that gets the same, or NULL
    ptrdiff_t across, down;  // from one pixel to the next one of a row and of a column
} RowPicture;

bool lay_rows(Pool *pool, const RowPicture *p);
