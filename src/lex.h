// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "tokens.h"

// Streaming content compactor. Start at the beginning of a program.
// The first string, comment or possible inline image ends compaction.
typedef struct {
    Buffer *out;
    size_t limit;
    bool verbatim;
} Compact;
bool compact_code(void *state, Bytes chunk);

// Looking at a value means reading it from its start, which nothing beats for
// the usual few hundred bytes. Large ones can be remembered by the owner of
// the document. That works for the thread that sets it, and for bytes that
// stay where they are.
enum { LARGE = 1024 };
typedef struct {
    void *owner;
    // The value of a name in a dictionary. False if it has to be looked for.
    bool (*find)(void *owner, Obj dict, const char *key, Obj other, Obj *value);
    // Where a dictionary or an array ends, NULL if that is not known, or was told now.
    const Byte *(*extent)(void *owner, const Byte *start, const Byte *end);
} Recall;
extern _Thread_local Recall recall_large;

Obj token(Lexer *s);
Obj object(Lexer *s);  // consumes all of a dictionary, array, or indirect reference
Lexer elements(Obj v);
Obj next_key(Lexer *s);  // of a dictionary: a name, or no kind at its end
bool word(Obj v, const char *literal);
bool name(Obj v, const char *literal);
bool same_name(Obj v, Obj key);
// Equal for equal names after decoding. Zero if it cannot be decoded.
uint64_t name_hash(Obj v, uint64_t seed);
uint64_t text_hash(const char *literal, uint64_t seed);
bool unquote(Obj v, Buffer *out, size_t limit);
// A name without its slash, with its escapes resolved. NULL if it is empty or too long.
const char *plain_name(Bytes raw, char text[128]);
bool natural(Obj v, size_t maximum, size_t *n);
// Optional for this thread. Returning false asks for a sequential lookup.
typedef struct {
    bool (*lookup)(void *, Obj, const char *, Obj *);
    void *context;
} FieldIndex;
extern _Thread_local FieldIndex active_fields;
Obj field(Obj dict, const char *key);
Obj named_field(Obj dict, Obj key);
Obj item(Obj array, int index);
bool numbers(Obj array, double *out, int count);
