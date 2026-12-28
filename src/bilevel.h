// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "file.h"

typedef enum { JBIG2_FAIL = 0, JBIG2_OK = 1, JBIG2_EMPTY = 2 } Jbig2Status;

// Decode an embedded JBIG2 stream (optionally with JBIG2Globals among its parameters)
// into 1-bit top-down packed rows (stride = (width+7)/8, height*stride bytes).
// A standalone JBIG2 file header is invalid in PDF and returns JBIG2_EMPTY
// (no mark painted, backdrop preserved).
Jbig2Status jbig2_decode(File *f, Obj params, Bytes raw, int width, int height, Buffer *out);
