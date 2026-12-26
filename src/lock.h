// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "lex.h"

// Protected files that anybody may read, because the empty password opens them
// (ISO 32000-2, 7.6, the standard security handler).
typedef enum { OPEN_DATA, ARC4_DATA, AES_DATA, AES_LONG_DATA } Cipher;
typedef struct {
    Byte key[32];
    int size;
    Cipher strings, streams;
} Lock;

// Look for the key with the /Encrypt dictionary and the trailer that names it.
// see() resolves references. False if this is not such a file.
bool lock_open(Lock *lock, Obj dict, Obj trailer, Obj (*see)(void *from, Obj v), void *from);
// How the data of a stream with this /Filter are kept.
Cipher lock_stream(const Lock *lock, Obj filter);
// Append what a string or a stream of this object says.
bool lock_undo(const Lock *lock, Cipher how, int id, int generation, Bytes in, Buffer *out, size_t limit);
// Append the text of a value of this object with its strings in clear, as hexadecimal ones.
bool lock_value(const Lock *lock, int id, int generation, Obj v, Buffer *out, size_t limit);
// Are there any strings in it?
bool lock_strings(Obj v);
