// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "memory.h"
#include "pool.h"

enum { JPX_PARTS = 32 };  // more components are not read
typedef enum { JPX_PLAIN, JPX_YCC, JPX_CMYK, JPX_FOREIGN } JpxColors;

// Rows of n samples of 8 bits for each place. The colours come first, then what the file
// calls opacity or does not explain.
typedef struct {
    int w, h, n, inks;      // inks: how many of the n are colours
    int level;              // the picture is so many times halved
    double x0, y0, x1, y1;  // where all of it lies, measured in these samples
    bool uneven;            // the second channel has fewer or more samples than the first
    JpxColors colors;
    Buffer samples;
} JpxPicture;

// ISO/IEC 15444-1 (ITU-T T.800), a code stream by itself or in a JP2 file. The finest
// wavelets are left out up to level times. raw gives the values as they are coded, whatever
// palette and order of channels the file has. Files that are cut off or damaged are shown as
// far as they go. False for what is not understood.
bool jpx_decode(Pool *pool, Bytes file, int level, bool raw, JpxPicture *out);

// The same in two steps. The first decodes all code blocks, says what the picture is, and has
// no more need of the file. Then it is there as a whole, or row by row.
typedef struct Jpx Jpx;
Jpx *jpx_open(Pool *pool, Bytes file, int level, bool raw, JpxPicture *out);
bool jpx_samples(Jpx *j, Buffer *out);
void jpx_close(Jpx *j);

// The rows from y on. Each thread can have one such reader at a time, in the memory of its slot.
// jpx_next() gives a pointer for each of the n samples of a place, good until the next call:
// 16 steps for each of 8 bits, w of them and room for 32 behind.
typedef struct JpxRows JpxRows;
JpxRows *jpx_rows(Jpx *j, int slot, int y);
void jpx_next(JpxRows *r, const int16_t *row[]);
// How many tasks to make of so many rows, if more numbers are to be made of them.
int jpx_strips(const Jpx *j, int rows, double more);
