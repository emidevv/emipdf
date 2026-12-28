// SPDX-License-Identifier: AGPL-3.0-or-later
// Deflate streams with blocks of all kinds in a random order, whole and damaged, alone and as the
// passages of a text, read in every way that flate.h has and compared: test-blocks FIRST LAST
// are two seeds.
#include "flate.h"
#include <stdio.h>
#include <string.h>

enum { KEPT = 32768, ALL = 1 << 30 };
static uint64_t state;
static uint32_t any(void)
{
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (uint32_t)(state >> 32);
}
static uint32_t below(uint32_t n) { return any() % n; }
static uint32_t between(uint32_t a, uint32_t b) { return a + below(b - a + 1); }

// ----------------------------------------------------------------- writer
typedef struct {
    uint16_t len, dist;  // a literal if the distance is 0
} Token;
static Buffer plain, coded, tokens;
static uint64_t hold;
static unsigned held;

static void need(bool ok)
{
    if (ok) return;
    puts("no memory");
    exit(3);
}

static void put(uint32_t v, unsigned bits)
{
    hold |= (uint64_t)v << held;
    for (held += bits; held >= 8; held -= 8, hold >>= 8) {
        const Byte b = (Byte)hold;
        need(append(&coded, &b, 1, ALL));
    }
}

static void align(uint32_t with)
{
    const unsigned rest = -held & 7;
    put(with & ((1u << rest) - 1), rest);
}

static void token(unsigned len, unsigned dist)
{
    const Token t = {(uint16_t)len, (uint16_t)dist};
    need(append(&tokens, &t, sizeof t, ALL) && reserve(&plain, plain.len + len, ALL));
    if (!dist) plain.data[plain.len++] = (Byte)len;
    else
        for (unsigned i = 0; i < len; ++i, ++plain.len) plain.data[plain.len] = plain.data[plain.len - dist];
}

// RFC 1951, 3.2.5: the symbol for a length or distance, its extra bits and their value.
typedef struct {
    unsigned symbol, bits, extra;
} Spelling;

static Spelling spell(unsigned v, unsigned first, unsigned per)
{
    // The first symbols stand for one value each, then the bits grow by one for every few symbols.
    if (v < 2 * per) return (Spelling){first + v, 0, 0};
    const unsigned bits = 31 - (unsigned)__builtin_clz(v / per);
    return (Spelling){first + per * bits + (v >> bits), bits, v & ((1u << bits) - 1)};
}
static Spelling spell_length(unsigned len) { return len == 258 ? (Spelling){285, 0, 0} : spell(len - 3, 257, 4); }
static Spelling spell_distance(unsigned dist) { return spell(dist - 1, 0, 2); }

// A complete code for the symbols that are used, of any shape: leaves of a tree part in two.
static void shape(const bool *used, int n, int longest, Byte *len)
{
    int symbol[288], count = 0;
    Byte leaf[288] = {0};
    memset(len, 0, (size_t)n);
    for (int i = 0; i < n; ++i)
        if (used[i]) symbol[count++] = i;
    const bool even = below(2);
    for (int leaves = 1; leaves < count; ++leaves) {
        int k = (int)below((uint32_t)leaves);
        if (even)
            for (int i = 0; i < leaves; ++i) k = leaf[i] < leaf[k] ? i : k;
        while (leaf[k] == longest) k = (k + 1) % leaves;
        leaf[leaves] = ++leaf[k];
    }
    for (int i = count - 1; i >= 0; --i) {
        const int k = (int)below((uint32_t)i + 1);
        len[symbol[i]] = count == 1 ? 1 : leaf[k];
        leaf[k] = leaf[i];
    }
}

static void number(const Byte *len, int n, uint16_t *code)
{
    unsigned next = 0;
    for (int l = 1; l < 16; ++l, next <<= 1)
        for (int i = 0; i < n; ++i)
            if (len[i] == l) {
                code[i] = 0;
                for (int b = 0; b < l; ++b) code[i] |= (uint16_t)((next >> b & 1) << (l - 1 - b));
                ++next;
            }
}

static void write_lengths(const Byte *len, int literals, int distances)
{
    static const Byte order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    Byte symbol[320], extra[320], size[19];
    uint16_t code[19];
    bool used[19] = {false};
    int n = 0;
    for (int i = 0, all = literals + distances, run; i < all; i += run) {
        for (run = 1; i + run < all && len[i + run] == len[i]; ++run) {}
        const bool again = i && len[i] == len[i - 1];
        if (run > (len[i] ? 6 : 138)) run = len[i] ? 6 : 138;
        if (run < 3 || (len[i] && !again)) run = 1;
        symbol[n] = run == 1 ? len[i] : len[i] ? 16 : run < 11 ? 17 : 18;
        extra[n] = (Byte)(run - (symbol[n] == 18 ? 11 : 3));
        used[symbol[n++]] = true;
    }
    used[used[0] ? 18 : 0] = true;  // at least two
    shape(used, 19, 7, size);
    number(size, 19, code);
    int last = 19;
    while (last > 4 && !size[order[last - 1]]) --last;
    put((uint32_t)literals - 257, 5);
    put((uint32_t)distances - 1, 5);
    put((uint32_t)last - 4, 4);
    for (int i = 0; i < last; ++i) put(size[order[i]], 3);
    for (int i = 0; i < n; ++i) {
        put(code[symbol[i]], size[symbol[i]]);
        if (symbol[i] > 15) put(extra[i], symbol[i] == 16 ? 2 : symbol[i] == 17 ? 3 : 7);
    }
}

static void write_codes(bool fixed)
{
    const Token *t = (const Token *)(const void *)tokens.data, *end = t + tokens.len / sizeof *t;
    Byte len[320] = {0}, *dist = len + 288;
    uint16_t code[288] = {0}, dcode[32] = {0};
    if (fixed) {
        for (int i = 0; i < 288; ++i) len[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
        for (int i = 0; i < 32; ++i) dist[i] = 5;
    } else {
        bool used[286] = {false}, dused[30] = {false};
        used[256] = used[below(256)] = true;
        for (const Token *p = t; p < end; ++p) {
            used[p->dist ? spell_length(p->len).symbol : p->len] = true;
            if (p->dist) dused[spell_distance(p->dist).symbol] = true;
        }
        shape(used, 286, 15, len);
        shape(dused, 30, 15, dist);
        int literals = 286, distances = 30;
        while (literals > 257 && !len[literals - 1]) --literals;
        while (distances > 1 && !dist[distances - 1]) --distances;
        Byte row[320];
        memcpy(row, len, (size_t)literals);
        memcpy(row + literals, dist, (size_t)distances);
        write_lengths(row, literals, distances);
    }
    number(len, 288, code);
    number(dist, 32, dcode);
    for (; t < end; ++t) {
        if (!t->dist) {
            put(code[t->len], len[t->len]);
            continue;
        }
        const Spelling l = spell_length(t->len), d = spell_distance(t->dist);
        put(code[l.symbol], len[l.symbol]);
        put(l.extra, l.bits);
        put(dcode[d.symbol], dist[d.symbol]);
        put(d.extra, d.bits);
    }
    put(code[256], len[256]);
}

static void write_stored(size_t from, bool final)
{
    size_t left = plain.len - from;
    do {
        size_t n = left < 65535 ? left : 65535;
        if (n > 1 && !below(4)) n = between(1, (uint32_t)n);
        put(final && n == left, 3);
        align(below(50) ? 0 : any());
        put((uint32_t)n, 16);
        put(~(uint32_t)n & 65535, 16);
        need(append(&coded, plain.data + from, n, ALL));
        from += n;
        left -= n;
    } while (left);
}

typedef enum { NOISE, FLAT, SHORT, WORDS, LONG, FAR, FEW, NESTED, STYLES } Style;
static void contents(Style style, size_t length)
{
    const size_t end = plain.len + length;
    Byte few[64];
    const uint32_t colors = between(2, 63);
    for (int i = 0; i < 64; ++i) few[i] = (Byte)(below(3) ? below(6) - 3 : any());
    if (style == NESTED) {
        // Deflate data as they are: they hold headers that look right.
        for (size_t at = below((uint32_t)coded.len); plain.len < end && at < coded.len; ++at) token(coded.data[at], 0);
        return;
    }
    while (plain.len < end) {
        const uint32_t reach = plain.len < KEPT ? (uint32_t)plain.len : KEPT, r = any();
        const uint32_t near = reach < 200 ? reach : 200;
        const uint32_t literals = style == FLAT ? 5000 : style == LONG ? 9 : 0;  // one among so many tokens
        if (style == NOISE || !reach || (literals && !(r % literals))) token(r >> 24, 0);
        else if (style == FLAT) token(258, r % 700 ? 1 : between(1, reach < 4 ? reach : 4));
        else if (style == SHORT && r % 3) token(between(3, 11), between(1, near));
        else if (style == WORDS && !(r % 4)) token(between(3, 27), between(1, reach));
        else if (style == WORDS) token(between(32, 121), 0);
        else if (style == LONG) token(between(3, 258), between(1, reach));
        else if (style == FAR) token(r % 8 ? between(3, 22) : 258, reach - below(reach < 16 ? 1 : 16));
        else token(few[below(colors)], 0);
    }
}

static void flush(void)
{
    put(0, 3);
    align(0);
    put(0, 16);
    put(65535, 16);
}

// A stream of about this length, for a text that is not shorter. If it is flushed, it has neither a last
// block nor a checksum.
static void write_stream(size_t want, size_t text, int only, bool flushed)
{
    plain.len = coded.len = 0;
    put(0x78, 8);
    put(0x01, 8);
    while (coded.len < want || plain.len < text) {
        const Style style = only < 0 ? (Style)below(STYLES) : (Style)only;
        const uint32_t size = !below(3)    ? between(1, 3000)
                              : !below(10) ? between(200000, 1700000)
                                           : between(5000, 125000);
        const size_t from = plain.len;
        tokens.len = 0;
        contents(style, size * (style == FLAT && !below(3) ? 20 : 1));
        if (style == NESTED || !below(6)) write_stored(from, false);
        else {
            const bool fixed = !below(5);
            put(fixed ? 2 : 4, 3);
            write_codes(fixed);
        }
        if (!below(12)) flush();
    }
    if (flushed) {
        flush();
        return;
    }
    const size_t from = plain.len;
    tokens.len = 0;
    contents(NOISE, below(3) ? below(5000) : 0);
    const uint32_t kind = below(3);
    if (!kind) write_stored(from, true);
    else {
        put(1 | kind << 1, 3);
        write_codes(kind == 1);
    }
    align(0);
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < plain.len; ++i) {
        a = (a + plain.data[i]) % 65521;
        b = (b + a) % 65521;
    }
    put(b >> 8, 8);
    put(b & 255, 8);
    put(a >> 8, 8);
    put(a & 255, 8);
}

static void damage(void)
{
    if (!below(4)) coded.len = between(1000, (uint32_t)coded.len - 1);
    for (int i = between(1, 3); i > 0; --i) {
        const size_t at = below(5) ? between(2, (uint32_t)coded.len - 1) : coded.len - 1 - below(8);
        coded.data[at] ^= (Byte)(below(3) ? 1u << below(8) : between(1, 255));
    }
}

// ---------------------------------------------------------------- readers
static bool gather(void *ctx, Bytes part) { return append(ctx, part.data, part.len, ALL); }

typedef enum { START, FINE, LEND, WINDOW, FLOWS, WHOLE = FLOWS, APPEND, WAYS } Way;
static const char *const ways[WAYS] = {"flate_start",  "flate_fine", "flate_lend",
                                       "flate_window", "flate",      "flate_append"};

static bool read_flow(const Passage *in, int passages, size_t limit, Pool *pool, Way way, Buffer *out)
{
    FlateFlow *f = way == START  ? flate_start(in, passages, limit, pool)
                   : way == FINE ? flate_fine(in, passages, limit, pool)
                   : way == LEND ? flate_lend(in, passages, limit, pool)
                                 : flate_window(in->data, limit, pool);
    if (!f) return false;
    // Some memory is given back late.
    Buffer kept[6] = {{0}};
    bool ok = true;
    for (Bytes part = {.len = 1}; ok && part.len;) {
        Buffer *b = kept + below(6);
        bool first = false;
        flate_recycle(f, b);
        if (way == WINDOW) ok = flate_borrow(f, &part, b);
        else {
            ok = flate_next(f, b, &first);
            part = bytes(b);
        }
        if (ok && first && out->len) need(append(out, " ", 1, ALL));
        if (ok) need(append(out, part.data, part.len, ALL));
    }
    for (int i = 0; i < 6; ++i) flate_recycle(f, kept + i);
    return flate_end(f) && ok;
}

static bool read_way(Bytes in, size_t limit, Pool *pool, Way way, Buffer *out)
{
    if (way < FLOWS) return read_flow(&(Passage){in, true}, 1, limit, pool, way, out);
    if (way == WHOLE) return flate(in, out, limit, pool);
    need(append(out, "front", 5, ALL));
    if (!flate_append(in, out, limit + 5, pool) || memcmp(out->data, "front", 5)) return false;
    memmove(out->data, out->data + 5, out->len -= 5);
    return true;
}

static int compare(Bytes in, const Buffer *want, bool right, Pool *pool, uint64_t seed)
{
    int wrong = 0;
    // The flows may leave short streams to the others.
    const bool split = in.len >= (512u << 10) && want->len >= 65536 && pool_threads(pool) > 1;
    for (int way = 0; way < WAYS; ++way)
        for (int tight = 0; tight < 2; ++tight) {
            Buffer out = {0};
            const size_t limit = tight ? want->len - 1 : want->len + below(2) * below(1 << 20);
            const bool ok = read_way(in, limit, pool, way, &out), good = right && !tight;
            const bool same = out.len == want->len && !memcmp(out.data, want->data, out.len);
            if (ok ? !good || !same : good && (split || way >= FLOWS)) {
                printf("seed %llu: %s %s\n", (unsigned long long)seed, ways[way],
                       good ? ok ? "gives other bytes" : "fails" : "takes what is wrong");
                ++wrong;
            }
            discard(&out);
        }
    return wrong;
}

// Many passages, long and short, packed and plain, are one text with a blank between each two.
static int run_text(uint64_t seed, Pool *pool)
{
    enum { MANY = 48 };
    Passage in[MANY];
    size_t at[MANY];
    Buffer all = {0}, want = {0};
    const int n = between(2, MANY), style = below(2) ? -1 : (int)below(NESTED);
    for (int i = 0; i < n; ++i) {
        const size_t length = !below(8) ? between(900, 3000) << 10 : below(3) ? between(1, 3000) : between(1, 300) << 10;
        const bool packed = in[i].packed = below(4) > 0;
        write_stream(packed ? length : 0, packed ? 1 : 2 * length, style, packed && !below(6));
        const Bytes data = in[i].data = packed ? bytes(&coded) : bytes(&plain);
        at[i] = all.len;
        need(append(&all, data.data, data.len, ALL) && (!i || append(&want, " ", 1, ALL)) &&
             append(&want, plain.data, plain.len, ALL));
    }
    for (int i = 0; i < n; ++i) in[i].data.data = all.data + at[i];
    int wrong = 0;
    for (int round = 0; round < 3; ++round) {
        size_t limit = want.len;
        bool right = pool_threads(pool) > 1;
        if (round == 1) limit -= (size_t)n;
        if (round == 2) {
            // Something in a packed one is wrong.
            const Passage *hurt = in + below((uint32_t)n);
            if (!hurt->packed) break;
            all.data[(size_t)(hurt->data.data - all.data) + below((uint32_t)hurt->data.len)] ^= (Byte)(1u << below(8));
            Buffer out = {0};
            right &= flate_send(hurt->data, gather, &out, ALL) && want.len >= out.len;
            discard(&out);
            if (right) break;  // it does not matter
        }
        for (int way = START; way < WINDOW; ++way) {
            Buffer out = {0};
            const bool ok = read_flow(in, n, limit, pool, way, &out), good = right && round != 1;
            if (ok != good || (ok && (out.len != want.len || memcmp(out.data, want.data, out.len)))) {
                printf("seed %llu: %s, %d passages, round %d: %s\n", (unsigned long long)seed, ways[way], n, round,
                       ok ? good ? "other bytes" : "takes what is wrong" : "fails");
                ++wrong;
            }
            discard(&out);
        }
    }
    discard(&all);
    discard(&want);
    return wrong;
}

static int run(uint64_t seed, Pool *pool)
{
    state = seed * UINT64_C(0x9e3779b97f4a7c15) + 1;
    for (int i = 0; i < 5; ++i) any();
    const bool flushed = !below(6);
    write_stream((size_t)between(600, below(4) ? 2500 : 9000) << 10, 40000, below(3) ? -1 : (int)below(NESTED), flushed);
    if (!flushed && !below(3))
        for (int i = below(40); i > 0; --i) put(below(2) ? '\n' : between(1, 254), 8);  // something behind the end
    int wrong = 0;
    for (int spoiled = 0; spoiled < 2; ++spoiled) {
        if (spoiled) damage();
        // The simple reader is the measure for damaged streams.
        Buffer out = {0};
        const bool right = flate_send(bytes(&coded), gather, &out, ALL);
        if (!spoiled && (!right || out.len != plain.len || memcmp(out.data, plain.data, out.len))) {
            printf("seed %llu: flate_send is wrong\n", (unsigned long long)seed);
            ++wrong;
        }
        if (out.len) wrong += compare(bytes(&coded), &out, right, pool, seed);
        discard(&out);
    }
    return wrong;
}

int main(int argc, char **argv)
{
    const uint64_t first = argc > 1 ? strtoull(argv[1], NULL, 10) : 1;
    const uint64_t last = argc > 2 ? strtoull(argv[2], NULL, 10) : first;
    Pool *pool = pool_create();
    int wrong = 0;
    for (uint64_t seed = first; seed <= last; ++seed) wrong += run(seed, pool) + run_text(seed, pool);
    pool_drop(pool);
    discard(&plain);
    discard(&coded);
    discard(&tokens);
    if (mem_used()) {
        puts("memory is left");
        ++wrong;
    }
    if (!wrong) printf("%d streams of mixed blocks are read the same in all ways\n", (int)(last - first + 1));
    return wrong != 0;
}
