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

// The same for the other two: random runs, or random codes with the words that they mean.
static bool random_text(bool runs, size_t len, bool early, Buffer *data, Buffer *text)
{
    static uint16_t before[4096], size[4096];
    static Byte last[4096];
    const unsigned often = 1 + below(12), clears = below(3) ? 0 : 1 + below(6000), near = 1 + below(3000);
    unsigned next = 258, width = 9, old = 0;
    uint64_t hold = 0;
    int have = 0;
    bool ok = true;
    for (unsigned i = 0; i < 256; ++i) {
        last[i] = (Byte)i;
        size[i] = 1;
    }
    while (ok && runs && data->len < len) {
        const unsigned c = below(256), n = c < 128 ? c + 1 : 257 - c, v = below(256);
        Byte raw[130] = {(Byte)c};
        memset(raw + 1, (int)v, n);
        for (unsigned i = 1; c < 128 && i < n; ++i) raw[1 + i] = (Byte)(v + i * i);
        ok = append(data, raw, c < 128 ? n + 1 : 2, SIZE_MAX) && (c == 128 || append(text, raw + 1, n, SIZE_MAX));
        if (c == 128) data->len -= 2;
    }
    if (runs) return ok && append(data, "\200", 1, SIZE_MAX);
    for (bool end = false; ok && !end;) {
        end = data->len >= len;
        unsigned code = below(often) && next > 258 ? next - 1 - below(next - 258 < near ? next - 258 : near) : below(256);
        if (old && next < 4096 && !below(50)) code = next;
        if ((clears && !below(clears)) || (next == 4096 && !below(clears ? 2 : 40000))) code = 256;
        if (end) code = 257;
        hold = hold << width | code;
        for (have += (int)width; have >= 8; have -= 8) ok = append(data, &(Byte){(Byte)(hold >> (have - 8))}, 1, SIZE_MAX) && ok;
        if (code == 256) {
            next = 258;
            width = 9;
            old = 0;
        }
        if (code == 256 || code == 257) continue;
        // The first byte of a new word that is used at once is the one of the word before.
        unsigned first = code == next ? old - 1 : code;
        while (first > 255) first = before[first];
        if (old && next < 4096) {
            before[next] = (uint16_t)(old - 1);
            size[next] = (uint16_t)(size[old - 1] + 1);
            last[next++] = (Byte)first;
            if (width < 12 && next + early == 1u << width) ++width;
        }
        ok = ok && reserve(text, text->len + size[code], SIZE_MAX);
        if (!ok) return false;
        for (unsigned at = size[code], k = code; at; k = before[k]) text->data[text->len + --at] = last[k];
        text->len += size[code];
        old = code + 1;
    }
    return ok && append(data, &(Byte){(Byte)(hold << (8 - have))}, have > 0, SIZE_MAX);
}

// Whether the data are right to their end. The pieces have to be the text, or as much of it as they are.
static bool read_pieces(Encoding kind, Bytes data, bool early, Pool *pool, const Buffer *text, size_t *size, bool *same)
{
    FilterFlow *f = filter_flow(kind, data, SIZE_MAX, early, pool);
    Bytes chunk = {.len = 1};
    Buffer memory = {0};
    bool good = f != NULL;
    *size = 0;
    *same = true;
    while (good && chunk.len) {
        good = filter_next(f, &chunk, &memory);
        *same = *same && (!good || !chunk.len ||
                          (chunk.len <= text->len - *size && !memcmp(text->data + *size, chunk.data, chunk.len)));
        *size += chunk.len;
        filter_recycle(f, &memory);
    }
    filter_end(f);
    ++cases;
    return good;
}

// Read as a whole and in pieces, by one thread and by many, right, without the end and with a wrong byte.
static bool in_pieces(bool runs, size_t len, Pool *pool)
{
    const Encoding kind = runs ? RUN_FILTER : LZW_FILTER;
    const bool early = below(2);
    Buffer data = {0}, text = {0};
    const bool stream = begin_stream(pool);
    bool ok = random_text(runs, len, early, &data, &text);
    size_t size;
    bool same;
    for (int threads = 0; ok && threads < 2; ++threads) {
        const Bytes most = {data.data, data.len - (runs ? 1 : 2)};
        ok = read_pieces(kind, most, early, threads && stream ? pool : NULL, &text, &size, &same) == runs && same &&
             (runs ? size == text.len : size + 8192 > text.len);
    }
    for (int damaged = 0; ok && damaged < 3; ++damaged) {
        Buffer whole = {0};
        if (damaged) data.data[below((unsigned)data.len)] ^= (Byte)(1 + below(255));
        const bool valid = filter_decode(kind, bytes(&data), &whole, SIZE_MAX, early, NULL);
        if (!damaged) ok = valid && whole.len == text.len && !memcmp(whole.data, text.data, text.len);
        for (int threads = 0; ok && threads < 2; ++threads)
            ok = read_pieces(kind, bytes(&data), early, threads && stream ? pool : NULL, &whole, &size, &same) == valid &&
                 (!valid || (same && size == whole.len));
        discard(&whole);
    }
    if (stream) (void)finish_stream(pool);
    discard(&data);
    discard(&text);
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
    CHECK(match(RUN_FILTER, STRING("\2abc"), STRING("abc"), false));
    CHECK(match(RUN_FILTER, STRING("\2abc\200\5x"), STRING("abc"), false));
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
    for (int i = 0; i < 40; ++i) CHECK(in_pieces(i % 4 == 0, 1000 + below(i % 3 ? 3000000 : 60000), pool));
    pool_drop(pool);
    CHECK(!mem_used());
    printf("%d lossless filter checks passed\n", cases);
    return 0;
}
