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
        bool valid = filter_decode(kind, data, &b, max - i, early);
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
    CHECK(!mem_used());
    printf("%d lossless filter checks passed\n", cases);
    return 0;
}
