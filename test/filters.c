// SPDX-License-Identifier: AGPL-3.0-or-later
#include "filters.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                    \
    do {                                                            \
        if (!(x)) {                                                 \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            return 1;                                               \
        }                                                           \
    } while (0)
#define STRING(x) (Bytes){(const Byte *)(x), sizeof(x) - 1}

static int cases;
static bool match(Encoding kind, Bytes data, Bytes expected, bool early)
{
    size_t max = expected.data ? expected.len : 4096;
    for (int i = 0; i < (expected.len ? 2 : 1); ++i) {
        Buffer b = {0};
        bool valid = filter_decode(kind, data, &b, max - i, early, NULL);
        bool ok = valid == (expected.data != NULL && !i) &&
                  (!valid || (b.len == expected.len && (!b.len || !memcmp(b.data, expected.data, b.len))));
        discard(&b);
        if (!ok) return false;
        ++cases;
    }
    return true;
}

typedef struct {
    Byte data[16384];
    size_t bits;
} Codes;
static void emit(Codes *p, unsigned code, int width)
{
    for (int j = width - 1; j >= 0; --j, ++p->bits) p->data[p->bits / 8] |= ((code >> j) & 1) << (7 - p->bits % 8);
}

static Bytes packed(Codes *c) { return (Bytes){c->data, (c->bits + 7) / 8}; }

// The same two codes read byte by byte, to compare with.
static bool plain(Encoding kind, Bytes in, Buffer *out)
{
    const unsigned size = kind == HEX_FILTER ? 2 : 5;
    uint64_t v = 0;
    unsigned n = 0;
    for (size_t i = 0; i < in.len; ++i) {
        const int c = in.data[i];
        if (!c || c == 9 || c == 10 || c == 12 || c == 13 || c == 32) continue;
        const char *digits = "0123456789ABCDEF0123456789abcdef", *at = strchr(digits, c);
        const bool end = c == (size == 2 ? '>' : '~');
        if (end && size == 5 && (i + 1 == in.len || in.data[i + 1] != '>' || n == 1)) return false;
        if (end && !n) return true;
        if (c == 'z' && size == 5 && !n) {
            if (!append(out, "\0\0\0\0", 4, SIZE_MAX)) return false;
            continue;
        }
        if (!end && (size == 2 ? !at : c < '!' || c > 'u')) return false;
        const unsigned count = end ? n : ++n;
        v = size == 2 ? v * 16 + (end ? 0 : (unsigned)(at - digits) % 16) : v * 85 + (end ? 84 : (unsigned)c - '!');
        for (unsigned j = n + 1; end && size == 5 && j < 5; ++j) v = v * 85 + 84;
        if (!end && n < size) continue;
        if (v > UINT32_MAX) return false;
        const Byte raw[] = {(Byte)(v >> 24), (Byte)(v >> 16), (Byte)(v >> 8), (Byte)v};
        if (!append(out, size == 2 ? raw + 3 : raw, size == 2 ? 1 : count - 1, SIZE_MAX)) return false;
        if (end) return true;
        v = n = 0;
    }
    return false;
}

static uint32_t seed = 1;
static unsigned below(unsigned n) { return (unsigned)((uint64_t)(seed = seed * 1664525 + 1013904223) * n >> 32); }

// Long texts are read by several threads. Where they are cut and what is damaged must not matter.
static bool alike(Encoding kind, size_t len, Pool *pool)
{
    static const char other[] = "\0\t\n\f\r z~>gu!";
    Buffer text = {0}, one = {0}, two = {0};
    if (!reserve(&text, len + 2, len + 2)) return false;
    const unsigned width = 40 + below(100), zeros = 2 + below(50);
    while (text.len < len) {
        unsigned v = below(zeros) ? below(UINT32_MAX) : 0;
        Byte group[5];
        for (int i = 4; i >= 0; --i, v /= 85) group[i] = (Byte)('!' + v % 85);
        const int n = memcmp(group, "!!!!!", 5) ? 5 : 1;
        if (n == 1) *group = 'z';
        for (int i = 0; i < n && text.len < len; ++i) {
            text.data[text.len++] = kind == HEX_FILTER ? (Byte)"0123456789abcdefABCDEF"[below(22)] : group[i];
            if (text.len < len && !(text.len % width)) text.data[text.len++] = '\n';
        }
    }
    for (unsigned i = below(4); i--;) text.data[below((unsigned)len)] = (Byte)other[below(sizeof other - 1)];
    memcpy(text.data + len, kind == HEX_FILTER ? "> " : "~>", 2);
    text.len += 2;
    const bool valid = plain(kind, bytes(&text), &one);
    bool ok = filter_decode(kind, bytes(&text), &two, SIZE_MAX, false, pool) == valid &&
              (!valid || (one.len == two.len && (!one.len || !memcmp(one.data, two.data, one.len))));
    discard(&text);
    discard(&one);
    discard(&two);
    ++cases;
    return ok;
}

int main(void)
{
    Bytes invalid = {0};
    CHECK(match(HEX_FILTER, STRING("0A3\r\nf A> "), STRING("\x0a\x3f\xa0"), false));
    CHECK(match(HEX_FILTER, STRING(" >"), STRING(""), false));
    CHECK(match(HEX_FILTER, STRING("AEG>"), invalid, false));
    CHECK(match(HEX_FILTER, STRING("12"), invalid, false));
    CHECK(match(A85_FILTER, STRING("87cURD_*#TDfTZ)+T~>"), STRING("Hello, world!"), false));
    CHECK(match(A85_FILTER, STRING("z \r\n z~>"), STRING("\0\0\0\0\0\0\0\0"), false));
    CHECK(match(A85_FILTER, STRING("!!!!~>"), STRING("\0\0\0"), false));
    CHECK(match(A85_FILTER, STRING("!!z~>"), invalid, false));
    CHECK(match(A85_FILTER, STRING("uuuuu~>"), invalid, false));
    CHECK(match(A85_FILTER, STRING("!~>"), invalid, false));
    CHECK(match(A85_FILTER, STRING("!z"), invalid, false));
    CHECK(match(RUN_FILTER, STRING("\2abc\376Z\377A\200"), STRING("abcZZZAA"), false));
    CHECK(match(RUN_FILTER, STRING("\377"), invalid, false));
    CHECK(match(RUN_FILTER, STRING("\015ab\200"), invalid, false));
    CHECK(match(RUN_FILTER, STRING("\200\0\015"), STRING(""), false));
    Codes c = {0};
    const int codes[] = {256, 65, 66, 258, 260, 257};
    for (size_t j = 0; j < sizeof codes / sizeof *codes; ++j) emit(&c, codes[j], 9);
    CHECK(match(LZW_FILTER, packed(&c), STRING("ABABABA"), true));
    c = (Codes){0};
    emit(&c, 256, 9);
    emit(&c, 258, 9);
    emit(&c, 257, 9);
    CHECK(match(LZW_FILTER, packed(&c), invalid, true));
    Byte raw[6000];
    for (int early = 0; early < 2; ++early) {
        c = (Codes){0};
        emit(&c, 256, 9);
        for (int chunk = 0; chunk < 2; ++chunk) {
            for (int i = 0; i < 3000; ++i) {
                unsigned v = (unsigned)(i * 75 + chunk) & 255;
                raw[chunk * 3000 + i] = (Byte)v;
                int width = 9 + (i >= 255 - early) + (i >= 767 - early) + (i >= 1791 - early);
                emit(&c, v, width);
            }
            emit(&c, chunk ? 257 : 256, 12);
        }
        CHECK(match(LZW_FILTER, packed(&c), ((Bytes){raw, sizeof raw}), early));
        Bytes b = packed(&c);
        b.len -= 2;
        CHECK(match(LZW_FILTER, b, invalid, early));
    }
    Pool *pool = pool_create();
    for (int i = 0; i < 4000; ++i) CHECK(alike(i % 2 ? HEX_FILTER : A85_FILTER, 1 + below(400), NULL));
    for (int i = 0; i < 60; ++i) CHECK(alike(i % 2 ? HEX_FILTER : A85_FILTER, 500000 + below(3000000), pool));
    pool_drop(pool);
    CHECK(!mem_used());
    printf("%d lossless filter checks passed\n", cases);
    return 0;
}
