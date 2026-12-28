// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "memory.h"
#include "pool.h"

enum { JPX_PARTS = 32 };  // more components are not read

// n samples of 8 bits for each place. The colours come first, then what the file calls opacity,
// and then what it does not explain. YCC is RGB already.
typedef struct {
    int w, h, n, inks;      // inks: how many of the n may be colours
    int own;                // and how many the colour space of the file has, 0 if it does not say
    int level;              // the picture is so many times halved
    double x0, y0, x1, y1;  // where all of it lies, measured in these samples
    bool foreign;           // the space of the file is neither gray nor RGB nor CMYK
} JpxPicture;

// ISO/IEC 15444-1 (ITU-T T.800), a code stream by itself or in a JP2 file. The finest
// wavelets are left out up to level times. raw gives the values as they are coded, whatever
// palette and order of channels the file has. Files that are cut off or damaged are shown as
// far as they go. NULL for what is not understood. All code blocks are decoded then, and there
// is no more need of the file.
typedef struct Jpx Jpx;
Jpx *jpx_open(Pool *pool, Bytes file, int level, bool raw, JpxPicture *out);
void jpx_close(Jpx *j);

// How many of the samples are the colours of a picture whose space has so many parts, or (0) none
// but that of the file. 0 if they do not go together.
int jpx_inks(const JpxPicture *q, int parts);

// The whole picture, with the first n samples of each place
bool jpx_samples(Jpx *j, int n, Buffer *out);

// The rows from y on. Each thread can have one such reader at a time, in the memory of its slot.
// jpx_next() gives a pointer for each of the n samples of a place, good until the next call:
// 16 steps for each of 8 bits, w of them and room for 32 behind.
typedef struct JpxRows JpxRows;
JpxRows *jpx_rows(Jpx *j, int slot, int y);
void jpx_next(JpxRows *r, const int16_t *row[]);
// How many tasks to make of so many rows, if more numbers are to be made of them.
int jpx_strips(const Jpx *j, int rows, double more);
