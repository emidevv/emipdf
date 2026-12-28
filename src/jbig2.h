// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "common.h"
#include "flate.h"
#include "pool.h"

// ITU-T T.88, embedded organization. The caller supplies height rows of
// ceil(width / 8) bytes. On success a set bit denotes white (PDF polarity).
// Decoded globals can be kept for the next pages, and other threads can help.
// keep and pool can be NULL.
bool jbig2_shared(Bytes data, Bytes globals, int width, int height, Byte *out, Keepsake *keep, Pool *pool);
// The same in pieces of whole rows, for a page of any size. It can have nothing but generic regions as wide as itself,
// one below the other: jbig2_flows() tells.
bool jbig2_flows(Bytes data, int width, int height);
bool jbig2_give(Bytes data, int width, int height, Keeper keep, void *ctx);
// ITU-T T.6, fax of group 4, which JBIG2 calls MMR. False if a row is damaged or
// missing. aligned: each row begins with a new byte. A set bit denotes black or, as usual, white.
bool t6_bitmap(Bytes data, int width, int height, bool aligned, bool black, Byte *out);
// The same in pieces of whole rows, for a picture of any size.
bool t6_give(Bytes data, int width, int height, bool aligned, bool black, Keeper keep, void *ctx);
