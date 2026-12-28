// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "lex.h"
#include <string.h>

// Restricted lexical reader for long, homogeneous runs. The caller retains
// its checkpoint until the entire sequence, including delimiters, is valid.
// Unusual spellings and long mantissas go to the regular PDF lexer.
static inline bool quick_number(Lexer *s, double *out)
{
    const Byte *p = s->p, *end = s->end;
    while (p < end && white(*p)) ++p;
    if (p == end) return false;
    bool neg = *p == '-';
    if (neg || *p == '+') ++p;
    const Byte *a = p;
    uint64_t n = 0;
    while (p < end && digit(*p)) n = 10 * n + (*p++ - '0');
    int k = 0;
    if (p < end && *p == '.') {
        const Byte *b = ++p;
        while (p < end && digit(*p)) n = 10 * n + (*p++ - '0');
        if (p - b > 9 || (p == b && p == a + 1)) return false;
        k = (int)(p - b);
    }
    if (p == a || p - a > 15 || (p < end && !delim(*p))) return false;
    static const double scale[] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000};
    *out = (neg ? -(double)n : (double)n) / scale[k];
    s->p = p;
    return true;
}

static inline bool quick_op(Lexer *s, Byte letter)
{
    const Byte *p = s->p;
    while (p < s->end && white(*p)) ++p;
    if (p == s->end || *p++ != letter || (p < s->end && !delim(*p))) return false;
    s->p = p;
    return true;
}

// The usual short number of up to seven digits, sign and point aside, with
// white space behind it. At least 16 bytes must be readable from there on.
static inline bool brief_number(const Byte **at, double *out)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    static const double scale[] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000};
    const Byte *p = *at;
    uint64_t t, minus = *p == '-';
    p += *p == '-' || *p == '+';
    memcpy(&t, p, 8);
    // Digits become their values. All other bytes get their highest bit set.
    t ^= UINT64_C(0x3030303030303030);
    uint64_t other = ((t + UINT64_C(0x7676767676767676)) | t) & UINT64_C(0x8080808080808080);
    if (!other) return false;
    unsigned a = (unsigned)__builtin_ctzll(other) / 8, n = a, stop = a, after = 0;
    if (p[a] == '.') {
        other &= other - 1;
        if (!other) return false;
        stop = (unsigned)__builtin_ctzll(other) / 8;
        after = stop - a - 1;
        n = stop - 1;
        uint64_t whole = (UINT64_C(1) << 8 * a) - 1;
        t = (t & whole) | (t >> 8 & ~whole);
    }
    if (!n || !white(p[stop])) return false;
    // Join neighbours, first digits, then pairs, then fours.
    t <<= 64 - 8 * n;
    t = (t * 10 + (t >> 8)) & UINT64_C(0x00ff00ff00ff00ff);
    t = (t * 100 + (t >> 16)) & UINT64_C(0x0000ffff0000ffff);
    t = (t * 10000 + (t >> 32)) & UINT64_C(0xffffffff);
    double v = (double)(int64_t)t;
    if (after) v /= scale[after];
    memcpy(&t, &v, 8);
    t ^= minus << 63;
    memcpy(out, &t, 8);
    *at = p + stop;
    return true;
#else
    (void)at;
    (void)out;
    return false;
#endif
}
