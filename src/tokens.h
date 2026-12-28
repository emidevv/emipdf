// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "memory.h"
#include <string.h>

// PDF lexical values borrow the source bytes. String and name comparison
// decodes escapes. Scalar and compound object readers share the same cursor.
typedef struct {
    const Byte *p, *end;
} Lexer;
typedef enum { END, INVALID, NUMBER, NAME, STRING, ARRAY, DICT, REF, KEYWORD, RBRACKET, RDICT, PROC, RPROC } Kind;
typedef struct {
    Bytes raw;
    double num;
    int id;
    uint16_t generation;
    uint8_t kind;
    bool integer;
} Obj;

static inline Lexer lexer(Bytes data) { return (Lexer){data.data, data.len ? data.data + data.len : data.data}; }
static inline bool white(Byte c) { return c == 0 || c == 9 || c == 10 || c == 12 || c == 13 || c == 32; }
static inline bool digit(Byte c) { return (unsigned)(c - '0') < 10; }
static inline bool delim(Byte c)
{
    return white(c) || c == '/' || c == '(' || c == ')' || c == '<' || c == '>' || c == '[' || c == ']' || c == '{' ||
           c == '}' || c == '%';
}

// To the first byte that is no blank, however many there are.
static inline const Byte *pass_white(const Byte *p, const Byte *end)
{
    for (; p != end && white(*p); ++p) {
        const uint64_t same = UINT64_C(0x0101010101010101) * *p;
        for (uint64_t next; end - p > (ptrdiff_t)sizeof next && p[1] == p[0]; p += sizeof next) {
            memcpy(&next, p + 1, sizeof next);
            if (next != same) break;
        }
    }
    return p;
}

// A comment may end at EOF, but a speculative chunk must never cut
// one in two. Return false when the last comment has no line ending.
static inline bool spaces(Lexer *s)
{
    for (;;) {
        while (s->p != s->end && white(*s->p)) ++s->p;
        if (s->p == s->end || *s->p != '%') return true;
        do ++s->p;
        while (s->p != s->end && *s->p != '\r' && *s->p != '\n');
        if (s->p == s->end) return false;
    }
}
