// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "memory.h"
#include "pool.h"

// Decode one complete non-Flate lossless filter into an empty buffer.
// A missing end marker, invalid code or expansion beyond limit fails.
// Long data are divided among the threads of the pool, if there is one.
typedef enum { HEX_FILTER, A85_FILTER, RUN_FILTER, LZW_FILTER } Encoding;
bool filter_decode(Encoding kind, Bytes data, Buffer *out, size_t limit, bool early_change, Pool *pool);
// The bytes of a text in one of the first two codes that is cut anywhere, without its last group.
bool filter_peek(Encoding kind, Bytes data, Buffer *out);

// Undo one TIFF predictor stage on packed, big-endian PDF samples.
// Each row has its own byte-aligned start and independent padding bits.
bool tiff_rows(Buffer *data, size_t columns, size_t colors, unsigned bits);
