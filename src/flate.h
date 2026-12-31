// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "memory.h"
#include "pool.h"

// Decode one RFC 1950 stream. The output buffer starts empty. If a sink is
// supplied the decoder retains only the history window. Input and output must
// be disjoint. A failing sink or an invalid checksum rejects the stream.
typedef bool (*Sink)(void *ctx, Bytes chunk);
bool flate(Bytes in, Buffer *out, size_t limit, Pool *pool);
// Decode one complete zlib stream and return its length including the
// checksum, or zero on failure. More data may follow in the input.
size_t flate_member(Bytes in, Buffer *out, size_t limit);
bool flate_append(Bytes in, Buffer *out, size_t limit, Pool *pool);
// Inspect up to cap bytes to choose a decoding strategy. This prefix
// is unverified. Only a subsequent full decode can establish validity.
size_t flate_peek(Bytes in, Byte *scratch, size_t cap);
bool flate_send(Bytes in, Sink sink, void *ctx, size_t limit);
// The same for a receiver who keeps the memory in which a chunk lies and leaves other memory,
// or none, in its place. The last call has an empty chunk, also after a failure.
typedef bool (*Keeper)(void *ctx, Bytes chunk, Buffer *memory);
bool flate_give(Bytes in, Keeper keep, void *ctx, size_t limit);

// For readers of RFC 1951 that go on in steps: the tables for the codes of one
// block, given by the lengths of nl codes for literals and lengths and of nd for distances.
// False if there are none, on this processor or for these codes.
typedef struct {
    uint32_t tokens[8192], lit[4608], dist[2560];
} FlateBlock;
bool flate_block(FlateBlock *block, const Byte *len, unsigned nl, unsigned nd);
// Reads the block until in passes safe or out reaches limit, and stops in front
// of its end and of a token that is wrong or reaches beyond base. It may read
// 32 bytes behind safe and write 320 symbols behind limit. With unit 2 the output is
// symbols of 16 bits. hold has the next have < 64 bits in front of in, and in
// the end less than 8.
typedef struct {
    const FlateBlock *block;
    const Byte *in, *safe;
    uint64_t hold;
    unsigned have;
    Byte *out;
    const Byte *limit, *base;
} FlateStep;
void flate_steps(FlateStep *s, unsigned unit);

// In-place reconstruction of a PNG row, with so many bytes for a pixel. prior may be NULL for row 0.
bool predict_row(Byte *row, const Byte *prior, size_t len, int stride, int kind);
// The same for many rows, step bytes apart. Each lies behind its kind, which becomes 0.
bool predict_rows(Byte *rows, size_t step, size_t count, const Byte *prior, size_t len, int stride);
// And for all rows of a picture. Then they follow each other without their kinds. The last one may end early.
bool predict_all(Buffer *b, size_t len, int stride);

// A long text can lie in any number of passages, each packed or plain.
typedef struct {
    Bytes data;
    bool packed;
} Passage;
// Start speculative parallel decoding of a long text and receive ordered
// fragments, and an empty one behind the last. A fragment can have many short
// passages, with blanks between them, or a part of a long one.
// The stream owns its pool until flate_end, and reads the passages until then.
// The caller owns every returned buffer even on failure. No pixels may
// be published until flate_end verifies every checksum. first tells that
// a fragment begins with a passage. NULL if there are no threads for that.
typedef struct FlateFlow FlateFlow;
FlateFlow *flate_start(const Passage *input, int passages, size_t limit, Pool *pool);
// The same in many small fragments, for a caller who hands most of them back
// before the next.
FlateFlow *flate_fine(const Passage *input, int passages, size_t limit, Pool *pool);
// Fine fragments with a short queue for callers using the same workers
// to paint while the next fragments are decoded.
FlateFlow *flate_lend(const Passage *input, int passages, size_t limit, Pool *pool);
// Binary streams return any number of fragments, by flate_borrow. Hand
// each one back early to bound memory independently of size.
FlateFlow *flate_window(Bytes in, size_t limit, Pool *pool);
bool flate_next(FlateFlow *flow, Buffer *dst, bool *first);
// The same for a binary stream, without a copy. The bytes lie somewhere inside
// the memory lent with them, which is the caller's until flate_recycle takes it back.
bool flate_borrow(FlateFlow *flow, Bytes *part, Buffer *memory);
// Hand back the memory of a fragment which nothing refers to any more. It is
// warm and serves one of the next. Leaves the buffer empty. Any thread may
// call it until flate_end.
void flate_recycle(FlateFlow *flow, Buffer *memory);
bool flate_end(FlateFlow *flow);
