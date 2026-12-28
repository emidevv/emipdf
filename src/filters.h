// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "memory.h"
#include "pool.h"

// Decode one complete non-Flate lossless filter into an empty buffer.
// A missing end marker, invalid code or expansion beyond limit fails.
// Only run lengths can do without a marker and have anything behind it.
// Long data are divided among the threads of the pool, if there is one.
typedef enum { HEX_FILTER, A85_FILTER, RUN_FILTER, LZW_FILTER } Encoding;
bool filter_decode(Encoding kind, Bytes data, Buffer *out, size_t limit, bool early_change, Pool *pool);
// The bytes of a text in one of the first two codes that is cut anywhere, without its last group.
bool filter_peek(Encoding kind, Bytes data, Buffer *out);

// The text of the last two codes in pieces, for one that may be too long to be kept. Threads work ahead if there is
// a pool. Its owner makes all calls and has begun a stream, in which there may be other work, too. After the end a
// chunk is empty. The memory in which one lies belongs to the caller, who may give it back for the next.
typedef struct FilterFlow FilterFlow;
FilterFlow *filter_flow(Encoding kind, Bytes data, size_t limit, bool early_change, Pool *pool);
bool filter_next(FilterFlow *flow, Bytes *chunk, Buffer *memory);
void filter_recycle(FilterFlow *flow, Buffer *memory);
void filter_end(FilterFlow *flow);

// Undo one TIFF predictor stage on packed, big-endian PDF samples.
// Each row has its own byte-aligned start and independent padding bits,
// and the last one can end early.
bool tiff_rows(Buffer *data, size_t columns, size_t colors, unsigned bits);
