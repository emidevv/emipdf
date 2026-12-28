// SPDX-License-Identifier: AGPL-3.0-or-later
#include "file.h"
#include "flate.h"
#include "filters.h"
#include <pthread.h>
#include <stddef.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define MAX_XREF (1u << 24)
#define MAX_OBJECT (64u << 20)
#define MAX_NODES (1u << 22)
#define MAX_SECTIONS 1024
#define MAX_CLEAR ((size_t)768 << 20)  // of strings and of streams, for protected files
#define MAX_FRONT ((size_t)1 << 30)    // of a stream behind some of its filters

// An explicit free entry shadows all earlier versions of this object.
// Only an absent slot may be supplied by a previous section. A broken one
// cannot be right in any file.
enum { ABSENT, OFFSET, PACKED, FREE, BROKEN };
typedef struct {
    size_t off;  // byte position, or the number of the object stream
    uint32_t index;
    uint16_t gen;
    uint8_t kind;
} Entry;

// The document is a mapping of its file. Parts that are read for good need
// not stay in memory: if they are wanted after all, the system brings them
// back. Ranges close to each other go together.
typedef struct {
    uintptr_t from, to;
} Worn;
static void give_back(Worn *w)
{
    if (w->to > w->from) mem_past((const Byte *)w->from, w->to - w->from);
    *w = (Worn){0};
}

static void wear(Worn *w, const Byte *p, size_t n)
{
    enum { NEAR = 1 << 16, MANY = 1 << 20 };
    uintptr_t at = (uintptr_t)p;
    if (at < w->to || at - w->to > NEAR) {
        give_back(w);
        w->from = at;
    }
    w->to = at + n;
    if (w->to - w->from >= MANY) give_back(w);
}

// ---------------------------------------------------------------- inflate
// A resumable decoder for RFC 1951. It extends a buffer as far as its
// caller wants, so that the front of a table or of an object stream does
// not cost the rest. Wide registers, tables of literal pairs and unchecked
// copies away from both ends make it several times faster than reading
// symbol by symbol. The stream's own order of checks is kept: whatever
// flate() rejects is rejected here.
//
// Table entries, from the low bits up:
//   0..5   bits to drop, with the extra bits of a length or distance
//   6..9   bits of the code alone, or the width of a second table
//   10..11 literals, base, second table, or end of block and invalid
//   12..13 number of literals
//   16..31 one or two literals, base, or place of the second table
enum { LIT_BITS = 11, DIST_BITS = 9, SLACK = 320 };
enum { E_LITERAL = 0, E_BASE = 1 << 10, E_TABLE = 2 << 10, E_END = 3 << 10, E_KIND = 3 << 10 };
typedef enum { Z_HEAD, Z_CODES, Z_STORED, Z_DONE, Z_BAD } Phase;
typedef struct {
    const Byte *in, *end;
    uint64_t hold;
    unsigned have, stored;
    size_t start;  // of its output in the buffer
    Phase phase;
    bool final, halt;  // stop in front of every block
    bool by_token;     // block is filled for this one
    bool folded;       // without its tables, see fold()
    uint16_t nl, nd;   // of the block at hand: how many codes
    Byte lens[320];    // and how long they are
    // A second table has two codes at least, and a complete set of n codes
    // has at most n/2 of them.
    uint32_t lit[(1 << LIT_BITS) + (144 << (15 - LIT_BITS))];
    uint32_t dist[(1 << DIST_BITS) + (16 << (15 - DIST_BITS))];
#ifdef __aarch64__
    FlateBlock block;  // see flate.h
#endif
} Inflater;

static inline uint64_t load64(const Byte *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap64(v);
#endif
    return v;
}

static inline void feed(Inflater *z)
{
    while (z->have < 56 && z->in < z->end) {
        z->hold |= (uint64_t)*z->in++ << z->have;
        z->have += 8;
    }
}

static inline void drop(Inflater *z, unsigned n)
{
    z->hold >>= n;
    z->have -= n;
}

static unsigned flip(unsigned v, unsigned n)
{
    v = (v & 0x5555u) << 1 | (v >> 1 & 0x5555u);
    v = (v & 0x3333u) << 2 | (v >> 2 & 0x3333u);
    v = (v & 0x0f0fu) << 4 | (v >> 4 & 0x0f0fu);
    v = (v & 0x00ffu) << 8 | (v >> 8 & 0x00ffu);
    return v >> (16 - n);
}

typedef enum { SIZES, LITERALS, DISTANCES } Alphabet;
static uint32_t meaning(Alphabet a, unsigned s, unsigned bits)
{
    static const uint16_t base[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const Byte extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                   2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    if (a == SIZES) return s << 16 | bits;
    if (a == LITERALS) {
        if (s < 256) return s << 16 | 1u << 12 | E_LITERAL | bits;
        if (s == 256 || s > 285) return s << 16 | E_END | bits;
        return (uint32_t)base[s - 257] << 16 | E_BASE | bits << 6 | (bits + extra[s - 257]);
    }
    if (s > 29) return E_END | bits;
    unsigned x = s > 3 ? (s >> 1) - 1 : 0;
    return (uint32_t)(s < 4 ? s + 1 : 1 + ((2 + (s & 1)) << x)) << 16 | E_BASE | bits << 6 | (bits + x);
}

// Only complete sets, apart from a single code of one bit and an empty set
// of distances.
static bool plant(uint32_t *t, unsigned root, Alphabet a, const Byte *len, unsigned n)
{
    unsigned count[16] = {0}, code[16], at[16], longest = 0;
    for (unsigned i = 0; i < n; ++i) ++count[len[i]];
    for (unsigned i = 1; i < 16; ++i)
        if (count[i]) longest = i;
    count[0] = 0;
    if (!longest) {
        for (unsigned i = 0; i < 1u << root; ++i) t[i] = E_END;
        return a == DISTANCES;
    }
    code[0] = at[0] = 0;
    for (unsigned i = 1; i < 16; ++i) {
        code[i] = (code[i - 1] + count[i - 1]) * 2;
        at[i] = at[i - 1] + count[i - 1];
        if (code[i] + count[i] > 1u << i) return false;
    }
    uint16_t sorted[288];
    unsigned to[16];
    memcpy(to, at, sizeof to);
    for (unsigned i = 0; i < n; ++i)
        if (len[i]) sorted[to[len[i]]++] = (uint16_t)i;
    if (code[longest] + count[longest] != 1u << longest) {
        if (longest != 1) return false;
        uint32_t only = meaning(a, sorted[0], 1);
        for (unsigned i = 0; i < 1u << root; ++i) t[i] = i & 1 ? (uint32_t)E_END : only;
        return true;
    }
    // The table doubles with every length. Codes longer than the root lead
    // to second tables of one size. Zero marks a place not yet taken.
    unsigned size = 1;
    t[0] = 0;
    for (unsigned i = 1; i <= root; ++i) {
        memcpy(t + size, t, size * sizeof *t);
        size *= 2;
        if (i <= longest)
            for (unsigned j = 0; j < count[i]; ++j) t[flip(code[i] + j, i)] = meaning(a, sorted[at[i] + j], i);
    }
    for (unsigned i = root + 1; i <= longest; ++i) {
        unsigned rest = i - root, width = longest - root;
        for (unsigned j = 0; j < count[i]; ++j) {
            uint32_t *link = t + flip((code[i] + j) >> rest, root);
            if (!*link) {
                *link = size << 16 | E_TABLE | width << 6 | root;
                size += 1u << width;
            }
            uint32_t e = meaning(a, sorted[at[i] + j], rest);
            for (unsigned k = flip((code[i] + j) & ((1u << rest) - 1), rest); k < 1u << width; k += 1u << rest)
                t[(*link >> 16) + k] = e;
        }
    }
    return true;
}

// Join two literals whose codes fit into one look. From the top down, the
// second look still meets single symbols.
static void join_literals(uint32_t *t)
{
    for (unsigned w = 1u << LIT_BITS; w-- > 1;) {
        uint32_t e = t[w];
        if (e & E_KIND) continue;
        uint32_t s = t[w >> (e & 63)];
        unsigned k = (e & 63) + (s & 63);
        if ((s & E_KIND) || (s >> 12 & 3) != 1 || k > LIT_BITS) continue;
        t[w] = (e & 0xff0000) | (s & 0xff0000) << 8 | 2u << 12 | k;
    }
}

static bool block_tables(Inflater *z)
{
    if (!plant(z->lit, LIT_BITS, LITERALS, z->lens, z->nl) ||
        !plant(z->dist, DIST_BITS, DISTANCES, z->lens + z->nl, z->nd))
        return false;
#ifdef __aarch64__
    // Its tables cost as much as reading some 2 KB.
    z->by_token = z->end - z->in >= 8192 && flate_block(&z->block, z->lens, z->nl, z->nd);
#else
    z->by_token = false;
#endif
    if (!z->by_token) join_literals(z->lit);
    return true;
}

// Nearly all of a decoder are its tables. One of thousands that wait, perhaps for
// ever, keeps only what they are made from.
static void fold(Inflater **z)
{
    if ((*z)->folded) return;
    (*z)->folded = true;
    Inflater *small = mem_resize(*z, 1, offsetof(Inflater, lit));
    if (small) *z = small;
}

static bool unfold(Inflater **z)
{
    if (!(*z)->folded) return true;
    Inflater *whole = mem_resize(*z, 1, sizeof **z);
    if (!whole) return false;
    *z = whole;
    whole->folded = false;
    return whole->phase != Z_CODES || block_tables(whole);
}

static bool block_head(Inflater *z)
{
    feed(z);
    if (z->have < 3) return false;
    z->final = z->hold & 1;
    unsigned kind = z->hold >> 1 & 3;
    drop(z, 3);
    if (!kind) {
        drop(z, z->have & 7);
        feed(z);
        if (z->have < 32) return false;
        unsigned n = z->hold & 65535, check = z->hold >> 16 & 65535;
        drop(z, 32);
        z->stored = n;
        z->phase = Z_STORED;
        return (n ^ check) == 65535;
    }
    if (kind == 3) return false;
    Byte *lens = z->lens;
    memset(lens, 0, sizeof z->lens);
    unsigned nl = 288, nd = 32;
    if (kind == 1) {
        memset(lens, 8, 144);
        memset(lens + 144, 9, 112);
        memset(lens + 256, 7, 24);
        memset(lens + 280, 8, 8);
        memset(lens + 288, 5, 32);
    } else {
        static const Byte order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
        if (z->have < 14) return false;
        nl = (z->hold & 31) + 257;
        nd = (z->hold >> 5 & 31) + 1;
        unsigned nc = (z->hold >> 10 & 15) + 4;
        drop(z, 14);
        if (nl > 286) return false;
        Byte sizes[19] = {0};
        for (unsigned i = 0; i < nc; ++i) {
            feed(z);
            if (z->have < 3) return false;
            sizes[order[i]] = z->hold & 7;
            drop(z, 3);
        }
        uint32_t t[128];
        if (!plant(t, 7, SIZES, sizes, 19)) return false;
        for (unsigned i = 0; i < nl + nd;) {
            feed(z);
            uint32_t e = t[z->hold & 127];
            unsigned k = e & 63, s = e >> 16;
            if ((e & E_KIND) || k > z->have) return false;
            drop(z, k);
            if (s < 16) {
                lens[i++] = (Byte)s;
                continue;
            }
            if (s == 16 && !i) return false;
            unsigned x = s == 16 ? 2 : s == 17 ? 3 : 7;
            unsigned repeat = (s == 18 ? 11 : 3) + (unsigned)(z->hold & ((1u << x) - 1));
            if (x > z->have || repeat > nl + nd - i) return false;
            drop(z, x);
            memset(lens + i, s == 16 ? lens[i - 1] : 0, repeat);
            i += repeat;
        }
        if (!lens[256]) return false;
    }
    z->nl = (uint16_t)nl;
    z->nd = (uint16_t)nd;
    if (!block_tables(z)) return false;
    z->phase = Z_CODES;
    return true;
}

static inline unsigned with_extra(uint32_t e, uint64_t hold)
{ return (e >> 16) + (unsigned)((hold & (((uint64_t)1 << (e & 63)) - 1)) >> (e >> 6 & 15)); }

// The fast lane. It needs a word of input beyond the current one and room
// for a match of any length, and leaves the ends to its caller. Output is
// in units of one byte, or of two for symbols, see survey() below.
#define INLINE static inline __attribute__((always_inline))
INLINE Byte *run_codes(Inflater *z, Byte *base, Byte *out, const Byte *limit, const unsigned unit)
{
    const uint32_t *lit = z->lit, *dist = z->dist;
    const Byte *in = z->in, *safe = z->end - 16;
    uint64_t hold = z->hold;
    unsigned have = z->have;
    const unsigned lm = (1u << LIT_BITS) - 1, dm = (1u << DIST_BITS) - 1;
#define REFILL (hold |= load64(in) << have, in += (63 - have) >> 3, have |= 56)
#define SPEND(e) (hold >>= (e) & 63, have -= (e) & 63)
#define PUT(e)                                                                  \
    do {                                                                        \
        uint16_t two[2] = {(uint16_t)((e) >> 16 & 255), (uint16_t)((e) >> 24)}; \
        if (unit == 1) {                                                        \
            out[0] = (Byte)two[0];                                              \
            out[1] = (Byte)two[1];                                              \
        } else memcpy(out, two, 4);                                             \
        out += ((e) >> 12 & 3) * unit;                                          \
        SPEND(e);                                                               \
    } while (0)
    while (in <= safe && out < limit) {
        REFILL;
        uint32_t e = lit[hold & lm];
        if (!(e & E_KIND)) {
            PUT(e);
            e = lit[hold & lm];
            if (!(e & E_KIND)) {
                PUT(e);
                e = lit[hold & lm];
                if (!(e & E_KIND)) {
                    PUT(e);
                    continue;
                }
            }
            REFILL;
        }
        if (__builtin_expect(e & E_TABLE, 0)) {
            if ((e & E_KIND) == E_TABLE) {
                hold >>= LIT_BITS;
                have -= LIT_BITS;
                e = lit[(e >> 16) + (hold & ((1u << (e >> 6 & 15)) - 1))];
                if (!(e & E_KIND)) {
                    PUT(e);
                    continue;
                }
            }
            if ((e & E_KIND) == E_END) {
                SPEND(e);
                z->phase = e >> 16 != 256 ? Z_BAD : z->final ? Z_DONE : Z_HEAD;
                break;
            }
        }
        unsigned n = with_extra(e, hold) * unit;
        SPEND(e);
        e = dist[hold & dm];
        if (__builtin_expect(e & E_TABLE, 0)) {
            if ((e & E_KIND) == E_TABLE) {
                hold >>= DIST_BITS;
                have -= DIST_BITS;
                e = dist[(e >> 16) + (hold & ((1u << (e >> 6 & 15)) - 1))];
            }
            if ((e & E_KIND) == E_END) {
                z->phase = Z_BAD;
                break;
            }
        }
        size_t back = (size_t)with_extra(e, hold) * unit;
        SPEND(e);
        if (__builtin_expect(back > (size_t)(out - base), 0)) {
            z->phase = Z_BAD;
            break;
        }
        const Byte *src = out - back;
        Byte *to = out;
        out += n;
        if (back >= 8) {
            for (;;) {
                memcpy(to, src, 8);
                memcpy(to + 8, src + 8, 8);
                if (n <= 16) break;
                n -= 16;
                to += 16;
                src += 16;
            }
        } else do
                *to++ = *src++;
            while (--n);
    }
#undef PUT
#undef SPEND
#undef REFILL
    // Whole bytes go back to the input.
    z->in = in - (have >> 3);
    z->have = have & 7;
    z->hold = hold & ((1u << (have & 7)) - 1);
    return out;
}

// One code, or a joined pair, with every bound checked. False if there is
// no room for it, or the stream is bad.
INLINE bool one_code(Inflater *z, const Byte *base, Byte **out, const Byte *top, const unsigned unit)
{
    feed(z);
    uint64_t hold = z->hold;
    uint32_t e = z->lit[hold & ((1u << LIT_BITS) - 1)];
    unsigned used = 0, n = 1;
    size_t back = 0;
    if ((e & E_KIND) == E_TABLE) {
        used = LIT_BITS;
        hold >>= LIT_BITS;
        e = z->lit[(e >> 16) + (hold & ((1u << (e >> 6 & 15)) - 1))];
    }
    used += e & 63;
    if ((e & E_KIND) == E_END) {
        z->phase = e >> 16 != 256 || used > z->have ? Z_BAD : z->final ? Z_DONE : Z_HEAD;
        drop(z, used > z->have ? 0 : used);
        return z->phase != Z_BAD;
    }
    if (!(e & E_KIND)) n = e >> 12 & 3;
    else {
        n = with_extra(e, hold);
        hold >>= e & 63;
        uint32_t d = z->dist[hold & ((1u << DIST_BITS) - 1)];
        if ((d & E_KIND) == E_TABLE) {
            used += DIST_BITS;
            hold >>= DIST_BITS;
            d = z->dist[(d >> 16) + (hold & ((1u << (d >> 6 & 15)) - 1))];
        }
        if ((d & E_KIND) == E_END) {
            z->phase = Z_BAD;
            return false;
        }
        used += d & 63;
        back = (size_t)with_extra(d, hold) * unit;
    }
    if (used > z->have || back > (size_t)(*out - base)) {
        z->phase = Z_BAD;
        return false;
    }
    if (n > (size_t)(top - *out) / unit) return false;
    for (; n; --n, e >>= 8, *out += unit) {
        uint16_t v = e >> 16 & 255;
        if (back) memcpy(*out, *out - back, unit);
        else if (unit == 1) **out = (Byte)v;
        else memcpy(*out, &v, 2);
    }
    drop(z, used);
    return true;
}

// Extend b until it holds want bytes, the stream ends or its room is used up.
INLINE bool extend(Inflater *z, Buffer *b, size_t want, const unsigned unit)
{
    Byte *base = b->data + z->start, *out = b->data + b->len, *top = b->data + b->cap;
    while ((size_t)(out - b->data) < want && z->phase < Z_DONE) {
        if (z->phase == Z_HEAD) {
            if (z->halt) break;
            if (!block_head(z)) z->phase = Z_BAD;
        } else if (z->phase == Z_STORED) {
            for (; z->stored && (size_t)(top - out) >= unit; --z->stored, out += unit) {
                uint16_t v = 0;
                if (z->have) {
                    v = z->hold & 255;
                    drop(z, 8);
                } else if (unit == 1 || z->in == z->end) break;
                else v = *z->in++;
                if (unit == 1) *out = (Byte)v;
                else memcpy(out, &v, 2);
            }
            size_t n = z->have || unit > 1 ? 0 : z->stored;
            if (n > (size_t)(z->end - z->in)) {
                z->phase = Z_BAD;
                break;
            }
            if (n > (size_t)(top - out)) n = (size_t)(top - out);
            if (n) memcpy(out, z->in, n);
            out += n;
            z->in += n;
            z->stored -= (unsigned)n;
            if (z->stored) {
                if (z->in == z->end) z->phase = Z_BAD;
                break;
            }
            z->phase = z->final ? Z_DONE : Z_HEAD;
        } else {
            if (z->end - z->in >= (z->by_token ? 40 : 24) && top - out > (ptrdiff_t)(SLACK * unit)) {
                const Byte *limit = top - SLACK * unit;
                if ((size_t)(limit - b->data) > want) limit = b->data + want;
#ifdef __aarch64__
                if (z->by_token) {
                    FlateStep s = {&z->block, z->in, z->end - 32, z->hold, z->have, out, limit, base};
                    flate_steps(&s, unit);
                    z->in = s.in;
                    z->hold = s.hold;
                    z->have = s.have;
                    out = s.out;
                } else
#endif
                    out = run_codes(z, base, out, limit, unit);
                if (z->phase != Z_CODES || (size_t)(out - b->data) >= want) continue;
            }
            if (!one_code(z, base, &out, top, unit)) break;
        }
    }
    b->len = (size_t)(out - b->data);
    return z->phase != Z_BAD;
}

static bool inflate_more(Inflater *z, Buffer *b, size_t want) { return extend(z, b, want, 1); }
static bool inflate_symbols(Inflater *z, Buffer *b) { return extend(z, b, b->cap - 2 * SLACK, 2); }

static bool inflate_start(Inflater *z, Bytes in)
{
    if (in.len < 6 || (in.data[0] & 15) != 8 || in.data[0] > 0x78 || (in.data[1] & 32) ||
        (in.data[0] * 256 + in.data[1]) % 31)
        return false;
    z->in = in.data + 2;
    z->end = in.data + in.len - 4;
    z->hold = 0;
    z->have = z->stored = 0;
    z->start = 0;
    z->halt = z->folded = false;
    z->phase = Z_HEAD;
    z->final = false;
    return true;
}

static uint32_t adler32(uint32_t before, const Byte *p, size_t n)
{
    // Columns of 32 and at most 16 rows keep the sums and the sums of the
    // sums below 65536.
    typedef Byte Row __attribute__((vector_size(16)));
    typedef uint16_t Sum __attribute__((vector_size(32)));
    uint32_t a = before & 65535, b = before >> 16;
    while (n >= 32) {
        unsigned rows = n >= 512 ? 16 : (unsigned)(n / 32);
        Sum lo = {0}, hi = {0}, plo = {0}, phi = {0};
        for (unsigned i = 0; i < rows; ++i, p += 32) {
            Row x, y;
            memcpy(&x, p, 16);
            memcpy(&y, p + 16, 16);
            plo += lo;
            phi += hi;
            lo += __builtin_convertvector(x, Sum);
            hi += __builtin_convertvector(y, Sum);
        }
        uint16_t s[32], q[32];
        memcpy(s, &lo, 32);
        memcpy(s + 16, &hi, 32);
        memcpy(q, &plo, 32);
        memcpy(q + 16, &phi, 32);
        b += a * 32 * rows;
        for (unsigned j = 0; j < 32; ++j) {
            a += s[j];
            b += 32 * q[j] + (32 - j) * s[j];
        }
        a %= 65521;
        b %= 65521;
        n -= 32 * (size_t)rows;
    }
    while (n--) {
        a += *p++;
        b += a;
    }
    return (b % 65521) << 16 | a % 65521;
}

static bool inflate_ended(const Inflater *z, const Buffer *b)
{
    if (z->phase != Z_DONE) return false;
    const Byte *p = z->in - (z->have >> 3);
    return adler32(1, b->data + z->start, b->len - z->start) ==
           ((uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]);
}

struct Pieces {
    Inflater z;
    Worn worn;
    const Byte *seen;
    uint32_t sum;
    bool begun;
};

Pieces *pieces_open(Bytes raw)
{
    Pieces *p = mem_new(1, sizeof *p);
    if (!p) return NULL;
    p->worn = (Worn){0};
    p->seen = raw.data;
    p->sum = 1;
    p->begun = false;
    if (inflate_start(&p->z, raw)) return p;
    mem_free(p);
    return NULL;
}

bool pieces_next(Pieces *p, Buffer *text, size_t *used, size_t size, bool *more)
{
    enum { HISTORY = 32768 };
    Inflater *z = &p->z;
    if (!p->begun) z->start = text->len;
    p->begun = true;
    size_t history = text->len - z->start;
    size_t drop = text->len - (history < HISTORY ? history : HISTORY);
    if (drop > *used) drop = *used;
    if (drop) {
        memmove(text->data, text->data + drop, text->len - drop);
        text->len -= drop;
        *used -= drop;
        z->start = z->start > drop ? z->start - drop : 0;
    }
    size_t at = text->len;
    if (!reserve(text, at + size + 2 * SLACK, SIZE_MAX / 2) || !inflate_more(z, text, at + size)) return false;
    p->sum = adler32(p->sum, text->data + at, text->len - at);
    wear(&p->worn, p->seen, (size_t)(z->in - p->seen));
    p->seen = z->in;
    *more = z->phase != Z_DONE;
    if (*more) return text->len > at;
    give_back(&p->worn);
    const Byte *end = z->in - (z->have >> 3);
    return p->sum == ((uint32_t)end[0] << 24 | (uint32_t)end[1] << 16 | (uint32_t)end[2] << 8 | end[3]);
}

void pieces_close(Pieces *p)
{
    if (p) give_back(&p->worn);
    mem_free(p);
}

// ------------------------------------------ random access to a long stream
// The first round decodes parts of the stream on all threads. Each begins at
// a guessed block, with symbols for the 32 KB before it that nobody knows
// yet, as in pugz (Kerbiriou and Chikhi, 2019) and rapidgzip (Knespel and
// Brunst, 2023). A guess was right if the part before ends exactly there.
// Of all output only the last 32 KB in front of some blocks are kept, and
// from these marks each stretch between two of them can be decoded alone.
enum { WINDOW = 32768, STRETCH_BYTES = 131072 };
typedef struct {
    size_t bit, at;          // places in the input and in the output
    const uint16_t *before;  // window of symbols: a byte, or 256 and
    const Byte *base;        // the place of one in the window before
} Mark;
typedef struct {
    size_t from, to, count, total;
    bool ok;
    Buffer marks, windows;  // Mark, and WINDOW symbols for each. One
    Buffer out;             // more at the end of the part
    Inflater z;
} Leg;
typedef struct {
    const Byte *in;
    size_t len, limit;
    int legs;
    Leg *leg;
} Survey;

static void inflate_seek(Inflater *z, const Byte *in, size_t len, size_t bit)
{
    z->in = in + bit / 8;
    z->end = in + len;
    z->hold = 0;
    z->have = z->stored = 0;
    z->start = 0;
    z->phase = Z_HEAD;
    z->final = z->halt = z->folded = false;
    feed(z);
    drop(z, bit % 8);
}

// The next bit where a block with its own codes can begin. Nearly all other
// places fail one of the cheap tests in front.
static bool guess_block(void *context, int task, int slot)
{
    (void)slot;
    Survey *s = context;
    Leg *leg = s->leg + task;
    leg->ok = !task;
    if (!task) return true;
    // What three sizes take of the space of codes, in 128ths.
    Byte take[512];
    for (unsigned i = 0; i < 512; ++i)
        take[i] = (Byte)((128 >> (i & 7) & 127) + (128 >> (i >> 3 & 7) & 127) + (128 >> (i >> 6) & 127));
    const size_t stop = 8 * s->len < leg->to + 320 ? 8 * s->len - 320 : leg->to;
    // Of 48 places at a time those with a 0 for not the last, and 2 for the kind.
    for (size_t byte = leg->from / 8; 8 * byte < stop; byte += 6) {
        const uint64_t all = load64(s->in + byte);
        for (uint64_t c = ~all & ~(all >> 1) & (all >> 2) & ((UINT64_C(1) << 48) - 1); c; c &= c - 1) {
            const size_t bit = 8 * byte + (size_t)__builtin_ctzll(c);
            const uint64_t w = all >> (bit - 8 * byte);
            if ((w >> 3 & 31) > 29 || (w >> 8 & 31) > 29 || bit < leg->from) continue;
            if (bit >= stop) return true;
            const unsigned n = 3 * ((unsigned)(w >> 13 & 15) + 4);
            const uint64_t sizes = load64(s->in + (bit + 17) / 8) >> ((bit + 17) % 8) & ((UINT64_C(1) << n) - 1);
            if (take[sizes & 511] + take[sizes >> 9 & 511] + take[sizes >> 18 & 511] + take[sizes >> 27 & 511] +
                    take[sizes >> 36 & 511] + take[sizes >> 45 & 511] + take[sizes >> 54 & 511] !=
                128)
                continue;
            inflate_seek(&leg->z, s->in, s->len, bit);
            if (!block_head(&leg->z)) continue;
            leg->from = bit;
            leg->ok = true;
            return true;
        }
    }
    return true;
}

static bool keep_mark(Leg *leg, const Buffer *out, size_t bit)
{
    Mark m = {.bit = bit, .at = leg->total};
    if (!append(&leg->marks, &m, sizeof m, SIZE_MAX) ||
        !append(&leg->windows, out->data + out->len - 2 * WINDOW, 2 * WINDOW, SIZE_MAX))
        return false;
    ++leg->count;
    return true;
}

static bool walk_leg(void *context, int task, int slot)
{
    enum { ROOM = 2 * (5 * WINDOW) };
    (void)slot;
    Survey *s = context;
    Leg *leg = s->leg + task;
    Inflater *z = &leg->z;
    Buffer *out = &leg->out;
    leg->ok = false;
    if (!reserve(out, ROOM, ROOM)) return true;
    for (unsigned i = 0; i < WINDOW; ++i) {
        uint16_t v = (uint16_t)(256 + i);
        memcpy(out->data + 2 * i, &v, 2);
    }
    out->len = 2 * WINDOW;
    inflate_seek(z, s->in, s->len, leg->from);
    z->halt = true;
    if (!task) z->start = out->len;  // nothing is before the first one
    Worn worn = {0};
    for (size_t last = 0, done = leg->from / 8;;) {
        if (z->phase == Z_HEAD) {
            size_t bit = 8 * (size_t)(z->in - s->in) - z->have;
            wear(&worn, s->in + done, bit / 8 - done);
            done = bit / 8;
            leg->ok = bit == leg->to;
            if (bit >= leg->to) break;
            if (!leg->count || leg->total - last >= STRETCH_BYTES) {
                last = leg->total;
                if (!keep_mark(leg, out, bit)) break;
            }
            if (!block_head(z)) break;
        }
        if (z->phase >= Z_DONE) {
            leg->ok = z->phase == Z_DONE && task == s->legs - 1;
            break;
        }
        if (out->len >= out->cap - 2 * SLACK) {
            memcpy(out->data, out->data + out->len - 2 * WINDOW, 2 * WINDOW);
            out->len = 2 * WINDOW;
            z->start = 0;
        }
        size_t was = out->len;
        if (!inflate_symbols(z, out)) break;
        leg->total += (out->len - was) / 2;
        if (leg->total > s->limit) break;
    }
    give_back(&worn);
    leg->ok = leg->ok && keep_mark(leg, out, 0);
    discard(out);
    return true;
}

static void plain_window(Byte *out, const uint16_t *symbols, const Byte *base)
{
    for (unsigned i = 0; i < WINDOW; ++i) out[i] = symbols[i] < 256 ? (Byte)symbols[i] : base[symbols[i] - 256];
}

typedef struct {
    Bytes in;
    Leg *leg;
    int legs;
    Byte *bases, *all;
    Mark *mark;   // one more than there are stretches
    bool *ready;  // which of them are decoded
    size_t count;
} Marks;
static void marks_drop(Marks *m)
{
    for (int i = 0; i < m->legs; ++i) {
        discard(&m->leg[i].marks);
        discard(&m->leg[i].windows);
        discard(&m->leg[i].out);
    }
    mem_free(m->leg);
    mem_free(m->bases);
    mem_free(m->mark);
    mem_free(m->ready);
    *m = (Marks){0};
}

// Find marks in a stream of exactly size bytes, which are to go to all.
// False if it is not suited.
static bool marks_find(Marks *m, Bytes raw, Byte *all, size_t size, Pool *pool)
{
    Inflater *z = mem_new(1, sizeof *z);
    bool ok = z && inflate_start(z, raw);
    mem_free(z);
    int legs = pool_threads(pool);
    if (!ok || legs < 2 || raw.len / (unsigned)legs < 65536) return false;
    // More parts than threads: some processors have slow cores, for which
    // all others would wait in the end.
    if (raw.len / (unsigned)(2 * legs) >= 131072) legs *= 2;
    Survey s = {.in = raw.data + 2, .len = raw.len - 6, .limit = size, .legs = legs};
    if (!(s.leg = mem_new((size_t)legs, sizeof *s.leg))) return false;
    for (int i = 0; i < legs; ++i) {
        // All but the tables of the decoder, which every block fills.
        Leg *leg = s.leg + i;
        leg->count = leg->total = 0;
        leg->ok = false;
        leg->marks = leg->windows = leg->out = (Buffer){0};
    }
    *m = (Marks){.in = {s.in, s.len}, .leg = s.leg, .legs = legs, .all = all};
    size_t share = 8 * (s.len / (unsigned)legs);
    for (int i = 0; i < legs; ++i) {
        s.leg[i].from = (size_t)i * share;
        s.leg[i].to = s.leg[i].from + share;
    }
    ok = parallel(pool, legs, guess_block, &s);
    // A part without a block of its own belongs to the one before.
    s.legs = 0;
    for (int i = 0; i < legs; ++i)
        if (s.leg[i].ok) s.leg[s.legs++].from = s.leg[i].from;
    for (int i = 0; i < s.legs; ++i) s.leg[i].to = i + 1 < s.legs ? s.leg[i + 1].from : SIZE_MAX;
    ok = ok && s.legs > 1 && parallel(pool, s.legs, walk_leg, &s);
    m->bases = ok ? mem_new((size_t)s.legs, WINDOW) : NULL;
    ok = m->bases != NULL;
    size_t total = 0;
    for (int i = 0; ok && i < s.legs; ++i) {
        const Leg *leg = s.leg + i;
        ok = leg->ok;
        m->count += leg->count - 1;
        total += leg->total;
    }
    ok = ok && total == size && (m->mark = mem_new(m->count + 1, sizeof *m->mark)) &&
         (m->ready = mem_zero(m->count, sizeof *m->ready));
    size_t n = 0, at = 0;
    for (int i = 0; ok && i < s.legs; ++i) {
        Leg *leg = s.leg + i;
        Byte *base = m->bases + (size_t)i * WINDOW;
        const uint16_t *windows = (const uint16_t *)(const void *)leg->windows.data;
        if (!i) memset(base, 0, WINDOW);
        for (size_t j = 0; j + 1 < leg->count; ++j) {
            Mark v = ((const Mark *)(const void *)leg->marks.data)[j];
            m->mark[n++] = (Mark){.bit = v.bit, .at = at + v.at, .before = windows + j * WINDOW, .base = base};
        }
        at += leg->total;
        if (i + 1 < s.legs) plain_window(base + WINDOW, windows + (leg->count - 1) * WINDOW, base);
    }
    if (ok) m->mark[n] = (Mark){.at = at};
    else marks_drop(m);
    return ok;
}

// Decode one stretch alone, to its place. One that is ready stays as it is.
static bool stretch_read(void *context, int task, int slot)
{
    const Marks *m = context;
    if (m->ready[task]) return true;
    const Mark *a = m->mark + task;
    Leg *own = m->leg + slot;
    Buffer *out = &own->out;
    size_t size = a[1].at - a->at;
    if (!reserve(out, WINDOW + size + 2 * SLACK, SIZE_MAX)) return false;
    plain_window(out->data, a->before, a->base);
    out->len = WINDOW;
    inflate_seek(&own->z, m->in.data, m->in.len, a->bit);
    if (a->at < WINDOW) own->z.start = WINDOW - a->at;
    if (!inflate_more(&own->z, out, WINDOW + size) || out->len < WINDOW + size) return false;
    memcpy(m->all + a->at, out->data + WINDOW, size);
    return m->ready[task] = true;
}

// Decode what is needed for the bytes from..to.
static bool marks_reach(Marks *m, size_t from, size_t to)
{
    size_t low = 0, high = m->count;
    while (high - low > 1) {
        size_t mid = (low + high) / 2;
        if (m->mark[mid].at <= from) low = mid;
        else high = mid;
    }
    for (; low < m->count && m->mark[low].at < to; ++low)
        if (!stretch_read(m, (int)low, 0)) return false;
    return true;
}

// ------------------------------------------------------------ the document
// Cross-reference rows have a fixed length, in a classic table as in a
// stream. They stay where they are, in the file or in the decoded bytes,
// and are read and checked one by one when an object is asked for.
typedef struct Rows {
    struct Rows *next;
    Bytes raw;
    Inflater *z;  // while there is more to decode
    Marks marks;  // or while it is decoded here and there
    Buffer own;   // its room is final: rows never move
    const Byte *data;
    size_t len, need;  // decoded bytes, bytes of all rows
    unsigned stride, width[3], at[3];
} Rows;
typedef struct {
    size_t first, count, skip;
    const Byte *text;  // classic rows in the file
    Rows *rows;        // or those of a stream, from skip bytes on
} Span;

// An object stream. The text grows as far as somebody asked. Full room is
// never moved but followed by a larger copy, so that every object keeps
// the address it was given first.
enum { PARTS = 24 };
typedef struct Blob {
    struct Blob *next;
    int number;
    bool ready;
    Inflater *z;
    Buffer part[PARTS];
    int parts;
    size_t *held;  // by the streams of the file together: HELD_TEXT and HELD_ROOM
    Bytes text;    // the last part, or bytes of the file
    uint32_t *at;  // starts of the objects, in the text
    uint32_t *id;
    size_t count;
} Blob;

// A table from numbers to whatever we know of them. Zero is no key.
typedef struct {
    uint64_t key;
    union {
        void *at;
        uint64_t number;
    } is;
} Place;
typedef struct {
    Place *place;
    size_t mask, count;
} Places;
// A large object, and a large dictionary by its names. Links are one-based and
// built backwards, so that the first of equal names is found.
typedef struct {
    Obj value;
    size_t used;
    bool loose;
} Known;
typedef struct {
    Obj key, value;
    uint64_t hash;
    uint32_t next;
} NameEntry;
typedef struct {
    uint32_t *buckets, mask;
    NameEntry *entries;
    bool broken;  // something behind the last entry is no entry
} Names;
typedef struct Spine Spine;
typedef struct Scouts Scouts;
typedef struct {
    Obj type, count, kids, media, crop, rotate, resources;
} Node;
struct File {
    Bytes data;
    Pool *pool;
    Obj root, pages;
    struct {
        int number;
        Obj page;
        Node keys;
        size_t left;
        Matrix ctm;
        Box box;
        int side;
    } found;       // last page
    size_t table;  // where a long table begins, until somebody looked there
    size_t size;
    int count, depth;
    // Either spans, newest first, or a table of all entries for files
    // with many sections or rows out of the ordinary.
    Span *spans;
    int span_count;
    Rows *rows;
    Entry *xref;
    bool broken;
    const Anew *anew;  // if it was put together by ourselves
    // A protected file, its /Encrypt with the trailer that names it, and what
    // has been read of it: streams by their address in the file, and objects
    // with strings, for which the end of the original is kept.
    Lock *lock;
    Obj sealed, trailer;
    Places opened, ends;
    size_t streams;  // bytes of them
    Arena clear;
    Buffer scratch;
    Blob **blobs;  // open addressing by the number of the stream
    size_t blob_mask, blob_count, blob_held[2];
    Spine *spine;
    Scouts *scouts;
    int harvests;
    Places known, names, extents;  // by reference, and by address
    Places direct_fonts, notes, profiles;
    void *inks;
    Kept spaces;
    uint64_t seed;
    atomic_bool damaged;   // something that the file points to is not there
    pthread_mutex_t gate;  // to all of this while other threads read the file
    bool shared;           // as well: whoever holds it may enter again
};

static const Obj bad = {.kind = INVALID};

static inline bool gate_in(File *f)
{
    const bool shared = f->shared;
    if (shared) pthread_mutex_lock(&f->gate);
    return shared;
}
static inline void gate_out(File *f, bool entered)
{
    if (entered) pthread_mutex_unlock(&f->gate);
}

// How many of eight characters are digits before the first other one? A
// carry can only reach bytes above that. Leave the values of the digits.
static inline unsigned digits(uint64_t *w)
{
    *w ^= UINT64_C(0x3030303030303030);
    uint64_t other = ((*w + UINT64_C(0x7676767676767676)) | *w) & UINT64_C(0x8080808080808080);
    return other ? (unsigned)__builtin_ctzll(other) >> 3 : 8;
}

// The number made by the first n of them. Join pairs, then fours, then all.
static inline uint32_t decimal8(uint64_t w, unsigned n)
{
    // Two shifts, because one by all 64 bits is undefined.
    w = (w & UINT64_C(0x0f0f0f0f0f0f0f0f)) << (32 - 4 * n) << (32 - 4 * n);
    w = (w * 2561 >> 8) & UINT64_C(0x00ff00ff00ff00ff);
    w = (w * 6553601 >> 16) & UINT64_C(0x0000ffff0000ffff);
    return (uint32_t)(w * UINT64_C(42949672960001) >> 32);
}

static bool object_header(Lexer *s, int *id, int *gen)
{
    size_t n, g;
    if (!natural(token(s), MAX_XREF - 1, &n) || !n || !natural(token(s), 65535, &g) || !word(token(s), "obj"))
        return false;
    *id = (int)n;
    *gen = (int)g;
    return true;
}

// Up to eight bytes, the most significant first. The caller provides for
// eight readable bytes.
static inline uint64_t big(const Byte *p, unsigned width)
{ return width ? __builtin_bswap64(load64(p)) >> (64 - 8 * width) : 0; }

static void rows_worn(const Rows *r)
{
    Worn w = {0};
    wear(&w, r->raw.data, r->raw.len);
    give_back(&w);
}

static bool rows_reach(Rows *r, size_t from, size_t need)
{
    if (need <= r->len) return true;
    if (need > r->need) return false;
    if (r->marks.count) return marks_reach(&r->marks, from, need);
    if (!r->z) return false;
    // Some more at once, but no more than there is.
    size_t want = need + 65536 < r->need ? need + 65536 : r->need;
    bool ok = inflate_more(r->z, &r->own, want);
    r->len = r->own.len;
    if (!ok || r->len >= r->need || r->z->phase >= Z_DONE) {
        mem_free(r->z);
        r->z = NULL;
        rows_worn(r);
    }
    return need <= r->len;
}

#ifndef EMIPDF_NO_SPINE
// Like parallel(), but the threads may have other tasks. These go first.
static bool at_once(Pool *pool, int count, Job job, void *context)
{
    Ticket *t = mem_new((size_t)count, sizeof *t);
    if (!t) return false;
    bool ok = true;
    for (int i = 0; i < count; ++i) submit(pool, t + i, job, context, i, true);
    for (int i = 0; i < count; ++i) ok = receive_ticket(pool, t + i) && ok;
    mem_free(t);
    return ok;
}

// Complete rows are only read from then on, also by other threads.
static bool rows_complete(Rows *r, Pool *pool, bool busy)
{
    if (r->marks.count) {
        mem_dense(r->own.data);
        if (!(busy ? at_once : parallel)(pool, (int)r->marks.count, stretch_read, &r->marks)) return false;
        rows_worn(r);
        marks_drop(&r->marks);
        r->len = r->need;
    }
    return rows_reach(r, 0, r->need) && !r->z;
}
#endif

// What is not checked when the file is opened is checked here.
static Entry stream_row(const File *f, const Span *s, size_t k)
{
    Rows *r = s->rows;
    size_t at = s->skip + k * r->stride;
    if (at + r->stride > r->len && !rows_reach(r, at, at + r->stride)) return (Entry){.kind = BROKEN};
    const Byte *p = r->data + at;
    uint64_t type = r->width[0] ? big(p, r->width[0]) : 1;
    uint64_t off = big(p + r->at[1], r->width[1]), gen = big(p + r->at[2], r->width[2]);
    if (type == OFFSET && off < f->data.len && gen <= 65535)
        return (Entry){.off = (size_t)off, .gen = (uint16_t)gen, .kind = OFFSET};
    if (type == PACKED && off < f->size && gen <= 1000000)
        return (Entry){.off = (size_t)off, .index = (uint32_t)gen, .kind = PACKED};
    return (Entry){.kind = type ? BROKEN : FREE};
}

// nnnnnnnnnn ggggg n and two bytes of line end. The very last byte can be
// missing at the end of a subsection.
static bool text_row(const Byte *p, size_t *off, size_t *gen)
{
    uint64_t a = load64(p), b = load64(p + 11);
    unsigned c = p[8] - '0', d = p[9] - '0';
    if (digits(&a) != 8 || c > 9 || d > 9 || digits(&b) != 5) return false;
    *off = (size_t)decimal8(a, 8) * 100 + 10 * c + d;
    *gen = decimal8(b, 5);
    return p[10] == ' ' && p[16] == ' ' && (p[17] == 'n' || p[17] == 'f') && white(p[18]);
}

static Entry entry(const File *f, size_t id)
{
    if (f->xref) return f->xref[id];
    for (int i = 0; i < f->span_count; ++i) {
        const Span *s = f->spans + i;
        size_t k = id - s->first;
        if (k >= s->count) continue;
        if (s->rows) return stream_row(f, s, k);
        const Byte *p = s->text + 20 * k;
        size_t off, gen;
        if (!text_row(p, &off, &gen)) return (Entry){.kind = BROKEN};
        if (p[17] == 'f') return (Entry){.kind = FREE};
        if (off >= f->data.len || gen > 65535) return (Entry){.kind = BROKEN};
        return (Entry){.off = off, .gen = (uint16_t)gen, .kind = OFFSET};
    }
    return (Entry){0};
}

// Nothing from a table with a broken row can be trusted. All that is left to
// do then goes to the fallback, as if the file had been rejected at once.
static Entry used_entry(File *f, size_t id)
{
    Entry e = entry(f, id);
    if (e.kind == BROKEN) f->broken = true;
    return e;
}

static bool packed(File *f, Entry e, int id, Bytes *text);

// Return the start of the lookup, including the indirect object header.
// An object stream holds its objects without one.
static const Byte *source(File *f, Obj ref, Lexer *s)
{
    if (ref.id <= 0 || (size_t)ref.id >= f->size || f->broken) return NULL;
    Entry e = used_entry(f, (size_t)ref.id);
    if (e.gen != ref.generation) return NULL;
    if (e.kind == PACKED) {
        Bytes text;
        if (f->depth >= 8) return NULL;
        ++f->depth;
        bool ok = packed(f, e, ref.id, &text);
        --f->depth;
        if (!ok) {
            f->damaged = true;
            return NULL;
        }
        *s = lexer(text);
        return s->p;
    }
    if (e.kind != OFFSET || e.off >= f->data.len) return NULL;
    size_t n = f->data.len - e.off;
    *s = lexer((Bytes){f->data.data + e.off, n > MAX_OBJECT ? MAX_OBJECT : n});
    int id, gen;
    const Byte *start = s->p;
    if (n >= 16) {
        // Most headers are "123 0 obj" and the end of the line.
        uint64_t w = load64(start);
        unsigned k = digits(&w);
        const Byte *p = start + k;
        if (k && k < 8 && decimal8(w, k) == (uint32_t)ref.id && !ref.generation && !memcmp(p, " 0 obj", 6) &&
            (p[6] == '\n' || p[6] == '\r')) {
            s->p = p + 6;
            return start;
        }
    }
    if (object_header(s, &id, &gen) && id == ref.id && gen == ref.generation) return start;
    f->damaged = true;
    return NULL;
}

// A reference to an object that the file does not have means null. The table
// is complete when the root is known.
static bool gone(const File *f, int id)
{
    if (!f->root.kind || id <= 0 || f->broken) return false;
    unsigned kind = (size_t)id < f->size ? entry(f, (size_t)id).kind : ABSENT;
    return kind == ABSENT || kind == FREE;
}

// The place for a key, a new one with nothing in it. NULL if there is no memory
// for it, or if it is missing and shall not be added.
static Place *place(Places *t, uint64_t key, bool add)
{
    if (add && 2 * t->count >= t->mask) {
        Places next = {.mask = t->mask ? 2 * t->mask + 1 : 63, .count = t->count};
        next.place = mem_zero(next.mask + 1, sizeof *next.place);
        if (!next.place) return NULL;
        for (size_t i = 0; t->place && i <= t->mask; ++i) {
            if (!t->place[i].key) continue;
            size_t k = (size_t)(t->place[i].key * UINT64_C(0x9e3779b97f4a7c15) >> 32) & next.mask;
            while (next.place[k].key) k = (k + 1) & next.mask;
            next.place[k] = t->place[i];
        }
        mem_free(t->place);
        *t = next;
    }
    if (!t->place) return NULL;
    size_t k = (size_t)(key * UINT64_C(0x9e3779b97f4a7c15) >> 32) & t->mask;
    while (t->place[k].key && t->place[k].key != key) k = (k + 1) & t->mask;
    if (t->place[k].key) return t->place + k;
    if (!add) return NULL;
    ++t->count;
    t->place[k].key = key;
    return t->place + k;
}

// An object of a protected file with its strings in clear.
static Obj cleared(File *f, Obj ref, Obj v)
{
    static const Byte behind[16] = {0};
    Buffer *b = &f->scratch;
    b->len = 0;
    if (f->clear.held > MAX_CLEAR || !lock_value(f->lock, ref.id, ref.generation, v, b, 2 * (size_t)MAX_OBJECT))
        return bad;
    size_t n = b->len;
    Byte *p = append(b, behind, sizeof behind, SIZE_MAX) ? take(&f->clear, b->len, 1) : NULL;
    Place *end = p ? place(&f->ends, (uintptr_t)p, true) : NULL;
    if (!end) return bad;
    memcpy(p, b->data, b->len);
    end->is.at = (void *)(v.raw.data + v.raw.len);
    if (b->cap > (1u << 20)) discard(b);
    return object(&(Lexer){p, p + n});
}

// A small value can follow megabytes of padding. Account for the bytes
// traversed at every hop, including comments and integer lookahead. Whatever
// takes long to read is read once.
static Obj follow_refs(File *f, Obj v, size_t *left)
{
    bool owner = recall_large.owner == f;
    for (int i = 0; v.kind == REF; ++i) {
        if (i == 16) return bad;
        Known now = {0};
        uint64_t key = (uint64_t)(uint32_t)v.id << 16 | v.generation;
        const Place *before = owner || f->lock ? place(&f->known, key, false) : NULL;
        if (before && before->is.at) now = *(const Known *)before->is.at;
        else {
            Lexer s;
            const Byte *start = source(f, v, &s);
            if (!start) return gone(f, v.id) ? (Obj){.raw = {(const Byte *)"null", 4}, .kind = KEYWORD} : bad;
            now.value = object(&s);
            // object() looks past a positive integer for a generation.
            // A standalone scalar cannot be followed by another number.
            if (now.value.kind == NUMBER && now.value.integer && now.value.num >= 1) {
                spaces(&s);
                now.loose = s.p < s.end && digit(*s.p);
            }
            now.used = (size_t)(s.p - start);
            // Object streams are locked as a whole.
            bool seal = f->lock && f->lock->strings != OPEN_DATA && lock_strings(now.value) &&
                        entry(f, (size_t)v.id).kind == OFFSET;
            if (seal) now.value = cleared(f, v, now.value);
            Place *p = (seal || (owner && now.used >= LARGE)) && now.value.kind > INVALID ? place(&f->known, key, true)
                                                                                          : NULL;
            if (p && (p->is.at = mem_new(1, sizeof now))) *(Known *)p->is.at = now;
        }
        if (left) {
            if (now.used > *left) *left = 0;
            if (now.value.kind <= INVALID || now.loose || !*left) return bad;
            *left -= now.used;
        }
        if (now.value.kind != REF) {
            now.value.id = v.id;
            now.value.generation = v.generation;
        }
        v = now.value;
    }
    return v;
}

static Obj lookup(File *f, Obj v, size_t *left)
{
    if (v.kind != REF) return v;
    const bool shared = gate_in(f);
    v = follow_refs(f, v, left);
    gate_out(f, shared);
    return v;
}

Obj resolve(File *f, Obj v) { return lookup(f, v, NULL); }
Obj resolve_within(File *f, Obj v, size_t *left) { return lookup(f, v, left); }
Obj get(File *f, Obj dict, const char *key) { return resolve(f, field(dict, key)); }

// Whether these bytes stay in place until file_close().
static bool stays(const File *f, const Byte *p)
{
    uintptr_t at = (uintptr_t)p;
    if (at - (uintptr_t)f->data.data < f->data.len) return true;
    for (size_t i = 0; f->blobs && i <= f->blob_mask; ++i) {
        const Blob *b = f->blobs[i];
        for (int j = 0; b && j < b->parts; ++j)
            if (at - (uintptr_t)b->part[j].data < b->part[j].len) return true;
    }
    return owns(&f->clear, p);
}

static const Byte *large_extent(void *owner, const Byte *start, const Byte *end)
{
    File *f = owner;
    Place *p = place(&f->extents, (uintptr_t)start, false);
    if (p) return (const Byte *)p->is.at;
    const bool shared = gate_in(f);
    if (end && stays(f, start) && (p = place(&f->extents, (uintptr_t)start, true))) p->is.at = (void *)end;
    gate_out(f, shared);
    return NULL;
}

static void names_drop(Names *n)
{
    if (!n) return;
    mem_free(n->entries);
    mem_free(n->buckets);
    mem_free(n);
}

static Names *index_names(const File *f, Obj dict)
{
    Names *n = mem_zero(1, sizeof *n);
    if (!n) return NULL;
    Lexer s = elements(dict);
    uint32_t count = 0, cap = 32;
    for (Obj key; (key = next_key(&s)).kind != END;) {
        Obj value = key.kind == NAME ? object(&s) : bad;
        n->broken = value.kind <= INVALID;
        if (n->broken) break;
        uint64_t hash = name_hash(key, f->seed);
        if (!hash) continue;
        if (!n->entries || count == cap) {
            if (n->entries) cap *= 2;
            NameEntry *e = cap ? mem_resize(n->entries, cap, sizeof *e) : NULL;
            if (!e) {
                names_drop(n);
                return NULL;
            }
            n->entries = e;
        }
        n->entries[count++] = (NameEntry){key, value, hash, 0};
    }
    n->mask = cap - 1;
    n->buckets = mem_zero(cap, sizeof *n->buckets);
    if (!n->buckets) {
        names_drop(n);
        return NULL;
    }
    for (uint32_t i = count; i; --i) {
        NameEntry *e = n->entries + i - 1;
        uint32_t *bucket = n->buckets + (e->hash & n->mask);
        e->next = *bucket;
        *bucket = i;
    }
    return n;
}

static bool large_find(void *owner, Obj dict, const char *key, Obj other, Obj *value)
{
    File *f = owner;
    Place *p = place(&f->names, (uintptr_t)dict.raw.data, false);
    if (!p) {
        const bool shared = gate_in(f), good = stays(f, dict.raw.data);
        gate_out(f, shared);
        if (!good) return false;
        Names *made = index_names(f, dict);
        if (!made) return false;
        p = place(&f->names, (uintptr_t)dict.raw.data, true);
        if (!p) {
            names_drop(made);
            return false;
        }
        p->is.at = made;
    }
    const Names *n = p->is.at;
    uint64_t hash = key ? text_hash(key, f->seed) : name_hash(other, f->seed);
    *value = n->broken ? bad : (Obj){0};
    for (uint32_t i = hash ? n->buckets[hash & n->mask] : 0; i;) {
        const NameEntry *e = n->entries + i - 1;
        if (hash == e->hash && (key ? name(e->key, key) : same_name(e->key, other))) {
            *value = e->value;
            break;
        }
        i = e->next;
    }
    return true;
}

Obj resource(File *f, Obj res, const char *kind, Obj key)
{
    Obj v = resolve(f, named_field(get(f, res, kind), key));
    if (v.kind != DICT || v.id || strcmp(kind, "Font")) return v;
    // Direct font dictionaries have no object number. Their source spans
    // are stable until file_close, including in expanded object streams.
    // Negative cache keys cannot collide with indirect objects or pass
    // source() as references. Without memory the dictionary is not cached.
    Place *p = place(&f->direct_fonts, (uintptr_t)v.raw.data, true);
    if (!p) return v;
    if (!p->is.number) p->is.number = f->direct_fonts.count;
    v.id = -(int)p->is.number;
    return v;
}

Obj catalog(File *f) { return f->root; }
bool file_damaged(const File *f) { return f->damaged; }
bool file_packed(const File *f, Obj v)
{ return v.id > 0 && (size_t)v.id < f->size && entry(f, (size_t)v.id).kind == PACKED; }
Pool *file_pool(File *f) { return pool_mine(f->pool) ? f->pool : NULL; }
void file_share(File *f, bool shared) { f->shared = shared; }
bool file_enter(File *f) { return gate_in(f); }
void file_leave(File *f, bool entered) { gate_out(f, entered); }

static bool start_stream(File *f, Obj v, Lexer *result)
{
    if (v.kind != DICT || !v.id || field(v, "F").kind) return false;
    // Only indirect, unpacked objects from the mapped file can be streams.
    const bool shared = gate_in(f),
               here = !f->size || ((size_t)v.id < f->size && entry(f, (size_t)v.id).kind == OFFSET);
    const Place *own = f->lock ? place(&f->ends, (uintptr_t)v.raw.data, false) : NULL;
    Lexer s = {own ? own->is.at : v.raw.data + v.raw.len, f->data.data + f->data.len};
    gate_out(f, shared);
    if (!here) return false;
    if (!word(token(&s), "stream") || s.p >= s.end) return false;
    if (*s.p == '\r') ++s.p;
    if (s.p == s.end || *s.p++ != '\n') return false;
    *result = s;
    return true;
}

// What a stream of a protected file says. Like the bytes of others it stays
// until the file is closed, and something is behind it.
static bool unlock(File *f, Obj v, Bytes *raw)
{
    static const char behind[] = "\nendstream\nendobj\n";
    Cipher how = lock_stream(f->lock, get(f, v, "Filter"));
    if (how == OPEN_DATA || !raw->len) return true;
    Place *p = place(&f->opened, (uintptr_t)raw->data, true);
    if (!p) return false;
    Buffer *b = p->is.at;
    if (!b) {
        if (f->streams > MAX_CLEAR || !(b = mem_zero(1, sizeof *b))) return false;
        if (!reserve(b, raw->len + sizeof behind, MAX_CLEAR) ||
            !lock_undo(f->lock, how, v.id, v.generation, *raw, b, MAX_CLEAR) ||
            !append(b, behind, sizeof behind, MAX_CLEAR)) {
            discard(b);
            mem_free(b);
            return false;
        }
        f->streams += b->cap;
        p->is.at = b;
    }
    *raw = (Bytes){b->data, b->len - sizeof behind};
    return true;
}

static bool unlocked(File *f, Obj v, Bytes *raw)
{
    if (!f->lock) return true;
    const bool shared = gate_in(f), ok = unlock(f, v, raw);
    gate_out(f, shared);
    return ok;
}

static const Byte *payload(File *f, Obj v, Bytes *raw)
{
    Lexer s;
    size_t n;
    if (f->anew) {
        uint32_t which;
        if (!start_stream(f, v, &s) || (size_t)(s.end - s.p) < sizeof which) return NULL;
        memcpy(&which, s.p, sizeof which);
        if (which >= f->anew->extents) return NULL;
        *raw = f->anew->extent[which].data;
        return f->anew->extent[which].clear || unlocked(f, v, raw) ? s.p + sizeof which : NULL;
    }
    if (start_stream(f, v, &s) && natural(get(f, v, "Length"), (size_t)(s.end - s.p), &n)) {
        *raw = (Bytes){s.p, n};
        s.p += n;
        if (word(token(&s), "endstream")) return unlocked(f, v, raw) ? s.p : NULL;
    }
    f->damaged = true;
    return NULL;
}

bool stream_payload(File *f, Obj v, Bytes *raw) { return payload(f, resolve(f, v), raw) != NULL; }

// A zero /Length sometimes precedes a real Flate member. Bound the
// search by the following object, require both end markers and a line
// break, then insist on a structurally valid stream including its Adler.
// No xref offset or underlying PDF byte is changed during recovery.
bool inflate_payload(File *f, Obj v, Buffer *out, size_t limit)
{
    Bytes raw;
    v = resolve(f, v);
    if (stream_payload(f, v, &raw)) return flate(raw, out, limit, file_pool(f));
    Lexer s;
    size_t n;
    if (!start_stream(f, v, &s) || !natural(get(f, v, "Length"), 0, &n) || f->size > 65536) return false;
    size_t start = (size_t)(s.p - f->data.data);
    size_t end = f->data.len < start + MAX_OBJECT ? f->data.len : start + MAX_OBJECT;
    if (f->shared) return false;
    for (size_t i = 0; i < f->size; ++i) {
        Entry e = entry(f, i);
        if (e.kind == OFFSET && e.off > start && e.off < end) end = e.off;
    }
    s.end = f->data.data + end;
    const Byte *p = s.p;
    while (s.end - p > 9) {
        const Byte *mark = memchr(p, 'e', (size_t)(s.end - p) - 8);
        if (!mark) break;
        p = mark + 1;
        if (mark == s.p || (mark[-1] != '\r' && mark[-1] != '\n') || memcmp(mark, "endstream", 9)) continue;
        Lexer tail = {mark, s.end};
        if (!word(token(&tail), "endstream") || !word(token(&tail), "endobj")) return false;
        size_t len = (size_t)(mark - s.p) - 1;
        if (len && mark[-1] == '\n' && mark[-2] == '\r') --len;
        raw = (Bytes){s.p, len};
        return unlocked(f, v, &raw) && flate(raw, out, limit, file_pool(f));
    }
    return false;
}

static bool param(File *f, Obj dict, const char *key, size_t def, size_t max, size_t *v)
{
    Obj a = get(f, dict, key);
    if (a.kind == END) {
        *v = def;
        return true;
    }
    return natural(a, max, v);
}

static bool predictor(File *f, Obj parms, Buffer *out)
{
    if (!parms.kind) return true;
    size_t pred, colors, cols, bpc;
    if (!param(f, parms, "Predictor", 1, 15, &pred)) return false;
    if (pred == 1) return true;
    if ((pred != 2 && pred < 10) || !param(f, parms, "Colors", 1, 32, &colors) || !colors ||
        !param(f, parms, "Columns", 1, 1u << 28, &cols) || !cols || !param(f, parms, "BitsPerComponent", 8, 16, &bpc) ||
        !bpc || (bpc & (bpc - 1)))
        return false;
    size_t row = (colors * cols * bpc + 7) / 8, step = (colors * bpc + 7) / 8;
    // The last row can end early. What there is of it counts for all viewers.
    if (pred == 2) {
        if (bpc < 8) return false;
        for (size_t i = 0; i < out->len; i += row) {
            Byte *p = out->data + i;
            size_t n = out->len - i < row ? out->len - i : row;
            if (bpc == 8)
                for (size_t j = step; j < n; ++j) p[j] += p[j - step];
            else
                for (size_t j = step; j + 1 < n; j += 2) {
                    unsigned v = 256u * p[j] + p[j + 1] + 256u * p[j - step] + p[j - step + 1];
                    p[j] = (Byte)(v >> 8);
                    p[j + 1] = (Byte)v;
                }
        }
        return true;
    }
    size_t dst = 0;
    for (size_t i = 0; i < out->len; i += row + 1) {
        int kind = out->data[i];
        size_t n = out->len - i - 1 < row ? out->len - i - 1 : row;
        if (n < step) break;
        memmove(out->data + dst, out->data + i + 1, n);
        if (!predict_row(out->data + dst, dst ? out->data + dst - row : NULL, n, (int)step, kind)) return false;
        dst += n;
    }
    out->len = dst;
    return true;
}

// The result is that of flate_append(), which has several threads for large
// streams.
bool inflate_append(File *f, Bytes in, Buffer *out, size_t limit)
{
    if (in.len >= (512u << 10)) return flate_append(in, out, limit, file_pool(f));
    Inflater z;
    size_t start = out->len, room = 4 * in.len + SLACK;
    if (out->cap > limit || !inflate_start(&z, in)) return false;
    z.start = start;
    while (z.phase != Z_DONE) {
        if (room > limit - start) room = limit - start;
        if (!reserve(out, start + room, limit) || !inflate_more(&z, out, SIZE_MAX)) break;
        // Only the end of the last block needs no room.
        if (z.phase != Z_DONE && out->cap >= limit) break;
        room = 2 * (out->cap - start);
    }
    if (inflate_ended(&z, out)) return true;
    // Bytes that fail here can have another proof. Leave those of a single
    // stream to the caller, as flate() does.
    if (start) out->len = start;
    return false;
}

static bool undo(File *f, const Wrap *w, Bytes raw, Buffer *out, size_t limit)
{
    static const Encoding other[] = {[BY_ASCII85] = A85_FILTER, [BY_HEX] = HEX_FILTER, [BY_RUNS] = RUN_FILTER};
    size_t early;
    if (w->kind == BY_FLATE) return !out->len && inflate_append(f, raw, out, limit) && predictor(f, w->params, out);
    if (w->kind == BY_LZW)
        return param(f, w->params, "EarlyChange", 1, 1, &early) &&
               filter_decode(LZW_FILTER, raw, out, limit, early, NULL) && predictor(f, w->params, out);
    return w->kind <= BY_RUNS && filter_decode(other[w->kind], raw, out, limit, false, file_pool(f));
}

static int wrap_kind(Obj filter)
{
    static const char *const names[][2] = {
        [BY_FLATE] = {"FlateDecode", "Fl"},      [BY_LZW] = {"LZWDecode", "LZW"},
        [BY_ASCII85] = {"ASCII85Decode", "A85"}, [BY_HEX] = {"ASCIIHexDecode", "AHx"},
        [BY_RUNS] = {"RunLengthDecode", "RL"},   [BY_DCT] = {"DCTDecode", "DCT"},
        [BY_FAX] = {"CCITTFaxDecode", "CCF"},    [BY_JPX] = {"JPXDecode", "JPXDecode"},
        [BY_JBIG2] = {"JBIG2Decode", "JBIG2Decode"},
    };
    int i = sizeof names / sizeof *names;
    while (i-- && !name(filter, names[i][0]) && !name(filter, names[i][1])) {}
    return i;
}

bool apply_filter(File *f, Obj filter, Obj params, Bytes raw, Buffer *out, size_t limit)
{
    if (word(params, "null")) params = (Obj){0};
    const int kind = wrap_kind(filter);
    return kind >= 0 && (!params.kind || params.kind == DICT) && undo(f, &(Wrap){kind, params}, raw, out, limit);
}

// One more filter around the data. The one named Crypt is nothing if it stands for no encryption.
// In a protected file that has to be known before: lock_stream() looks for the name in the array.
static bool wrap(File *f, Payload *s, Obj filter, Obj params)
{
    const bool here = filter.kind == NAME || !f->lock;
    filter = resolve(f, filter);
    if (word(params, "null")) params = (Obj){0};
    if (params.kind && params.kind != DICT) return false;
    const int kind = wrap_kind(filter);
    if (kind < 0) {
        const Obj which = get(f, params, "Name");
        return here && name(filter, "Crypt") && (!which.kind || name(which, "Identity"));
    }
    if (s->count == FILTERS) return false;
    s->filter[s->count++] = (Wrap){kind, params};
    return true;
}

// Parameters belong to the filter in the same place of the array. One filter can have them
// in an array of one, and one in an array can do without.
static bool wraps(File *f, Obj v, Payload *s)
{
    const Obj filter = get(f, v, "Filter");
    Obj params = get(f, v, "DecodeParms");
    s->count = 0;
    if (!filter.kind || word(filter, "null")) return true;
    Lexer names = elements(filter), args = elements(params);
    if (filter.kind != ARRAY) {
        if (params.kind == ARRAY) {
            params = resolve(f, object(&args));
            if (token(&args).kind) return false;
        }
        return wrap(f, s, filter, params);
    }
    Obj next = object(&names);
    while (next.kind) {
        const Obj one = next;
        next = object(&names);
        if (params.kind == ARRAY) {
            if (!wrap(f, s, one, resolve(f, object(&args)))) return false;
        } else if (!wrap(f, s, one, s->count || next.kind ? (Obj){0} : params)) return false;
    }
    return true;
}

bool stream_open(File *f, Obj v, Payload *s)
{
    *s = (Payload){0};
    v = resolve(f, v);
    return stream_payload(f, v, &s->data) && wraps(f, v, s);
}

void stream_close(Payload *s)
{
    discard(&s->own);
    s->data = (Bytes){0};
}

bool stream_strip(File *f, Payload *s, int left, size_t limit)
{
    while (s->count > left) {
        Buffer next = {0};
        const bool ok = undo(f, s->filter, s->data, &next, limit);
        if (ok) mem_past(s->data.data, s->data.len);
        discard(&s->own);
        s->own = next;
        s->data = bytes(&next);
        memmove(s->filter, s->filter + 1, (size_t)--s->count * sizeof *s->filter);
        if (!ok) return false;
    }
    return true;
}

bool stream_front(File *f, Payload *s)
{
    const Packing last = s->count ? s->filter[s->count - 1].kind : BY_RUNS;
    return stream_strip(f, s, last == BY_FLATE || last > BY_RUNS, MAX_FRONT);
}

size_t stream_peek(const Payload *s, Byte *text, size_t cap)
{
    Bytes in = s->data;
    Buffer own = {0};
    int i = 0;
    for (; i < s->count && (s->filter[i].kind == BY_ASCII85 || s->filter[i].kind == BY_HEX); ++i) {
        Buffer next = {0};
        if (in.len > 2 * cap + cap / 4) in.len = 2 * cap + cap / 4;
        (void)filter_peek(s->filter[i].kind == BY_HEX ? HEX_FILTER : A85_FILTER, in, &next);
        discard(&own);
        own = next;
        in = bytes(&own);
    }
    size_t n = 0;
    if (i == s->count) {
        n = in.len < cap ? in.len : cap;
        if (n) memcpy(text, in.data, n);
    } else if (i + 1 == s->count && s->filter[i].kind == BY_FLATE) n = flate_peek(in, text, cap);
    discard(&own);
    return n;
}

static bool decode_payload(File *f, Obj v, Bytes raw, Buffer *out, size_t limit, size_t *left)
{
    Payload s = {.data = raw};
    bool ok = wraps(f, v, &s);
    if (ok && !s.count) return append(out, raw.data, raw.len, limit);
    // Intermediate data can be larger than the final stream. Bound
    // it independently and keep at most two decoded stages alive.
    while (ok && s.count > 1) {
        size_t cap = limit < MAX_OBJECT ? MAX_OBJECT : limit;
        if (left && cap > *left) cap = *left;
        ok = stream_strip(f, &s, s.count - 1, cap);
        if (!ok || !left) continue;
        *left -= s.data.len;
        if (limit > *left) limit = *left;
    }
    ok = ok && undo(f, s.filter, s.data, out, limit);
    stream_close(&s);
    return ok;
}

bool decode_stream(File *f, Obj v, Buffer *out, size_t limit)
{
    Bytes raw;
    v = resolve(f, v);
    return !out->len && payload(f, v, &raw) && decode_payload(f, v, raw, out, limit, NULL);
}

static void *noted(File *f, Places *among, Obj v, void *note)
{
    v = resolve(f, v);
    if (v.kind != DICT || !v.raw.data) return NULL;
    const bool shared = gate_in(f);
    Place *p = place(among, (uintptr_t)v.raw.data, note);
    if (p && note) p->is.at = note;
    void *is = p ? p->is.at : NULL;
    gate_out(f, shared);
    return is;
}

void *file_note(File *f, Obj v, void *note) { return noted(f, &f->notes, v, note); }
void *file_profile(File *f, Obj v, void *note) { return noted(f, &f->profiles, v, note); }

void **file_inks(File *f) { return &f->inks; }
Kept *file_spaces(File *f) { return &f->spaces; }

// ---------------------------------------------------------- object streams
enum { WHOLE = 32768 };     // decode up to this much input at once,
enum { COMMON = 1 << 20 };  // unless it gets larger than this
// What all streams together may hold: text that has been read, and room kept for
// it, of which little is used where a page needs an object out of each of a thousand.
enum { HELD_TEXT, HELD_ROOM };
static const size_t held_most[] = {[HELD_TEXT] = 1u << 28, [HELD_ROOM] = 1u << 30};
#define LAST UINT32_MAX  // the last object reaches to the end

static bool blob_reach(Blob *b, size_t need)
{
    while (b->text.len < need && b->z) {
        Buffer *p = b->part + b->parts - 1;
        if (p->cap - p->len <= SLACK) {
            Buffer q = {0};
            if (b->parts == PARTS || p->cap >= MAX_OBJECT || b->held[HELD_ROOM] > held_most[HELD_ROOM] ||
                !reserve(&q, 2 * p->cap, 2 * (size_t)MAX_OBJECT))
                return false;
            b->held[HELD_ROOM] += q.cap;
            memcpy(q.data, p->data, p->len);
            b->held[HELD_TEXT] += q.len = p->len;
            *++p = q;
            ++b->parts;
        }
        if (b->held[HELD_TEXT] > held_most[HELD_TEXT]) return false;
        // Objects are small and come in groups.
        size_t before = p->len;
        bool ok = unfold(&b->z) && inflate_more(b->z, p, need < MAX_OBJECT ? need + 16384 : need);
        b->held[HELD_TEXT] += p->len - before;
        b->text = bytes(p);
        if (!ok || b->z->phase == Z_DONE) {
            mem_free(b->z);
            b->z = NULL;
        } else fold(&b->z);
    }
    return need <= b->text.len;
}

// The numbers and places of n objects at the front of an object stream.
// Eight bytes beyond the text can be read. Plain spelling has a quick way.
static bool blob_index(Bytes text, size_t first, size_t n, size_t size, uint32_t *id, uint32_t *at)
{
    if (first > text.len) return false;
    const Byte *p = text.data, *end = p + first;
    size_t last = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t v[2];
        for (int j = 0; j < 2; ++j) {
            while (p < end && (*p == ' ' || *p == '\n')) ++p;
            uint64_t w = end - p >= 8 ? load64(p) : 0;
            unsigned k = digits(&w);
            if (k && k < 8) {
                v[j] = decimal8(w, k);
                p += k;
                if (*p == ' ' || *p == '\n') continue;
                p -= k;
            }
            Lexer s = {p, end};
            if (!natural(token(&s), MAX_OBJECT, v + j)) return false;
            p = s.p;
        }
        if (!v[0] || v[0] >= size || (i && v[1] <= last)) return false;
        id[i] = (uint32_t)v[0];
        at[i] = (uint32_t)(first + v[1]);
        last = v[1];
    }
    at[n] = LAST;
    return true;
}

static bool payload_flate(File *f, Obj dict)
{
    Payload s;
    return wraps(f, dict, &s) && stream_flate(&s);
}

static bool blob_open(File *f, Blob *b)
{
    Entry e = used_entry(f, (size_t)b->number);
    if (e.kind != OFFSET) return false;
    Obj dict = resolve(f, (Obj){.kind = REF, .id = b->number, .generation = e.gen});
    // Extends groups streams into a collection. The cross-reference
    // entry still selects a single container and a local object index.
    size_t n, first;
    Bytes raw;
    if (dict.kind != DICT || !name(field(dict, "Type"), "ObjStm") || !natural(field(dict, "N"), 1000000, &n) || !n ||
        !natural(field(dict, "First"), MAX_OBJECT, &first))
        return false;
    // Resolving /Length may load another, independent object stream.
    if (!payload(f, dict, &raw)) return false;
    bool flate = payload_flate(f, dict);
    if (!get(f, dict, "Filter").kind && !get(f, dict, "DecodeParms").kind) b->text = raw;
    else if ((!flate || raw.len <= WHOLE) && decode_payload(f, dict, raw, b->part, flate ? COMMON : MAX_OBJECT, NULL)) {
        b->parts = 1;
        b->text = bytes(b->part);
        b->held[HELD_TEXT] += b->part->len;
    } else if (!flate || (raw.len <= WHOLE && b->part->cap < COMMON)) return false;
    else {
        size_t room = 4 * raw.len + first + SLACK;
        discard(b->part);
        *b->part = (Buffer){0};
        b->z = mem_new(1, sizeof *b->z);
        if (!b->z || !inflate_start(b->z, raw) || !reserve(b->part, room < MAX_OBJECT ? room : MAX_OBJECT, MAX_OBJECT))
            return false;
        b->parts = 1;
    }
    // Two digits and two separators are the least for an object.
    if (n > first / 4 + 1 || !blob_reach(b, first + 1)) return false;
    b->id = mem_new(n, sizeof *b->id);
    b->at = mem_new(n + 1, sizeof *b->at);
    b->count = n;
    return b->id && b->at && blob_index(b->text, first, n, f->size, b->id, b->at);
}

static Blob *blob_find(File *f, int number)
{
    if (2 * f->blob_count >= f->blob_mask) {
        size_t mask = f->blob_mask ? 2 * f->blob_mask + 1 : 63;
        Blob **t = mem_zero(mask + 1, sizeof *t);
        if (!t) return NULL;
        for (size_t i = 0; f->blobs && i <= f->blob_mask; ++i) {
            if (!f->blobs[i]) continue;
            size_t k = (unsigned)f->blobs[i]->number * 2654435761u & mask;
            while (t[k]) k = (k + 1) & mask;
            t[k] = f->blobs[i];
        }
        mem_free(f->blobs);
        f->blobs = t;
        f->blob_mask = mask;
    }
    size_t k = (unsigned)number * 2654435761u & f->blob_mask;
    while (f->blobs[k] && f->blobs[k]->number != number) k = (k + 1) & f->blob_mask;
    if (f->blobs[k]) return f->blobs[k];
    // It is entered before it is read, and not ready until then. So one
    // that needs itself, or cannot be read, fails now and later.
    Blob *b = mem_zero(1, sizeof *b);
    if (!b) return NULL;
    b->number = number;
    f->blobs[k] = b;
    ++f->blob_count;
    b->held = f->blob_held;
    b->ready = b->held[HELD_TEXT] <= held_most[HELD_TEXT] && b->held[HELD_ROOM] <= held_most[HELD_ROOM] &&
               blob_open(f, b);
    b->held[HELD_ROOM] += b->part->cap;
    return b;
}

static bool packed(File *f, Entry e, int id, Bytes *text)
{
    Blob *b = blob_find(f, (int)e.off);
    if (!b || !b->ready || e.index >= b->count || b->id[e.index] != (uint32_t)id) return false;
    size_t from = b->at[e.index], to = b->at[e.index + 1];
    // The last object needs no more than its closing bracket. There can be
    // megabytes of nothing behind it, in each of a hundred streams.
    for (size_t room = 4096; to == LAST; room *= 4) {
        if (!blob_reach(b, from + room) || !b->z) {
            if (b->z) return false;
            to = b->text.len;
        } else {
            Lexer s = {b->text.data + from, b->text.data + from + room};
            Obj v = object(&s);
            if (v.kind == DICT || v.kind == ARRAY) to = (size_t)(s.p - b->text.data);
        }
    }
    if (from >= to || !blob_reach(b, to)) return false;
    const Byte *base = b->text.data;
    for (int i = b->parts; i-- > 0;)
        if (to <= b->part[i].len) base = b->part[i].data;
    *text = (Bytes){base + from, to - from};
    return true;
}

static void blob_drop(Blob *b)
{
    mem_free(b->z);
    for (int i = 0; i < b->parts; ++i) discard(b->part + i);
    if (!b->parts) discard(b->part);
    mem_free(b->id);
    mem_free(b->at);
    mem_free(b);
}

// --------------------------------------------------- cross-reference tables
typedef struct {
    size_t input, rows, decoded;
    size_t offsets[MAX_SECTIONS];
    int count;
    bool dense;
} XRefs;

static bool grow_table(File *f, size_t size, bool complete)
{
    if (!size || size > MAX_XREF || size > f->data.len) return false;
    if (size <= f->size) return true;
    Entry *e = mem_resize(f->xref, size, sizeof *e);
    if (!e) return false;
    // The first stream with an implicit index writes every slot once.
    // Avoid a separate zeroing pass over a potentially large table.
    if (complete) mem_dense(e);
    else memset(e + f->size, 0, (size - f->size) * sizeof *e);
    f->size = size;
    f->xref = e;
    return true;
}

static bool add_span(File *f, Span s)
{
    enum { MANY = 64 };
    if (s.first > MAX_XREF - s.count || s.first + s.count > f->data.len || f->span_count == MANY) return false;
    if (!f->spans && !(f->spans = mem_new(MANY, sizeof *f->spans))) return false;
    f->spans[f->span_count++] = s;
    if (f->size < s.first + s.count) f->size = s.first + s.count;
    return true;
}

// Pass over a subsection with regular rows. Both ends are looked at now,
// the others when they are used.
static bool regular_rows(File *f, Lexer *s, size_t start, size_t count)
{
    while (s->p < s->end && white(*s->p)) ++s->p;
    size_t off, gen;
    const Byte *text = s->p;
    if ((size_t)(s->end - text) / 20 < count || !text_row(text, &off, &gen) ||
        !text_row(text + 20 * (count - 1), &off, &gen) ||
        !add_span(f, (Span){.first = start, .count = count, .text = text}))
        return false;
    s->p = text + 20 * count - 1;
    return true;
}

static Obj classic(File *f, Lexer s, XRefs *walk)
{
    size_t total = 0;
    for (;;) {
        Obj v = token(&s);
        if (word(v, "trailer")) break;
        size_t start, count;
        if (!natural(v, SIZE_MAX, &start) || !natural(token(&s), MAX_XREF, &count) || !count || count > walk->rows ||
            (total += count) > MAX_XREF)
            return bad;
        walk->rows -= count;
        if (!walk->dense) {
            if (!regular_rows(f, &s, start, count)) return bad;
            continue;
        }
        // A broken subsection number can dwarf the whole file. In that
        // case accept only a consecutive run of real object headers, each
        // verified at its own byte offset. Never allocate using that number.
        bool repair = start > MAX_XREF - count || start + count > f->data.len;
        if (!repair && !grow_table(f, start + count, false)) return bad;
        for (size_t j = 0; j < count; ++j) {
            size_t pos, gen;
            if (!natural(token(&s), UINT64_C(9999999999), &pos) || !natural(token(&s), SIZE_MAX, &gen)) return bad;
            Obj mark = token(&s);
            if (!repair && word(mark, "f")) {
                Entry *slot = &f->xref[start + j];
                if (!slot->kind) slot->kind = FREE;
                continue;
            }
            if (!word(mark, "n") || pos >= f->data.len || gen > 65535) return bad;
            if (repair) {
                size_t left = f->data.len - pos;
                Lexer h = lexer((Bytes){f->data.data + pos, left > 128 ? 128 : left});
                int id, g;
                if (!object_header(&h, &id, &g) || (size_t)g != gen) return bad;
                if (!j) {
                    start = (size_t)id;
                    if (start > MAX_XREF - count || !grow_table(f, start + count, false)) return bad;
                }
                if ((size_t)id != start + j || f->xref[id].kind != ABSENT) return bad;
            }
            Entry *slot = &f->xref[start + j];
            if (!slot->kind) *slot = (Entry){.off = pos, .gen = (uint16_t)gen, .kind = OFFSET};
        }
    }
    Obj t = object(&s);
    size_t size;
    // Some writers emit the number of objects for /Size in sparse
    // tables. The entries actually read bound every subsequent lookup.
    if (t.kind != DICT || !natural(field(t, "Size"), MAX_XREF, &size) || !size || !f->size) return bad;
    return t;
}

// The next pair of /Index. Without the key there is one, of all objects.
static bool next_range(Obj index, Lexer *ranges, size_t size, size_t *start, size_t *count)
{
    *start = 0;
    *count = size;
    return !index.kind || (natural(token(ranges), size, start) && natural(token(ranges), size - *start, count));
}

// Spans of rows that are decoded when they are asked for. Short tables,
// other filters and predictors are decoded at once.
static bool spread_rows(File *f, File *input, Obj dict, Bytes raw, const size_t w[3], size_t size, size_t limit,
                        XRefs *walk)
{
    Rows *r = mem_zero(1, sizeof *r);
    if (!r) return false;
    r->next = f->rows;
    f->rows = r;
    for (int i = 0; i < 3; ++i) {
        r->width[i] = (unsigned)w[i];
        r->at[i] = r->stride;
        r->stride += r->width[i];
    }
    Obj index = field(dict, "Index");
    if (index.kind && index.kind != ARRAY) return false;
    Lexer ranges = elements(index);
    do {
        size_t start, count;
        if (!next_range(index, &ranges, size, &start, &count) || !count || count > walk->rows ||
            !add_span(f, (Span){.first = start, .count = count, .skip = r->need, .rows = r}))
            return false;
        walk->rows -= count;
        r->need += count * r->stride;
        spaces(&ranges);
    } while (ranges.p != ranges.end);
    if (f->size < size) f->size = size;
    if (raw.len > WHOLE && payload_flate(input, dict)) {
        if (r->need > limit || !reserve(&r->own, r->need + SLACK, SIZE_MAX)) return false;
        if (!f->table) f->table = walk->offsets[walk->count - 1];
        if (!marks_find(&r->marks, raw, r->own.data, r->need, f->pool)) {
            if (!(r->z = mem_new(1, sizeof *r->z)) || !inflate_start(r->z, raw)) return false;
            mem_dense(r->own.data);
        }
        r->raw = raw;
        r->data = r->own.data;
        walk->decoded -= r->need;
        return true;
    }
    if (!get(input, dict, "Filter").kind && !get(input, dict, "DecodeParms").kind) {
        r->data = raw.data;
        r->len = raw.len;
        return r->len == r->need;
    }
    if (!decode_payload(input, dict, raw, &r->own, limit, &walk->decoded) || r->own.len > walk->decoded ||
        r->own.len != r->need || !reserve(&r->own, r->own.len + 8, SIZE_MAX))
        return false;
    walk->decoded -= r->own.len;
    r->data = r->own.data;
    r->len = r->own.len;
    return true;
}

static bool index_table(File *f, Lexer *s, Obj dict, XRefs *walk)
{
    size_t size;
    if (!name(field(dict, "Type"), "XRef") || !natural(field(dict, "Size"), MAX_XREF, &size) || size > f->data.len ||
        (size_t)dict.id >= size)
        return false;
    Lexer widths = elements(field(dict, "W"));
    size_t w[3];
    for (int i = 0; i < 3; ++i)
        if (!natural(token(&widths), 8, w + i)) return false;
    size_t stride = w[0] + w[1] + w[2];
    if (!stride || token(&widths).kind != END) return false;
    // Cross-reference streams are self-contained. Their decoding must
    // neither depend on nor mutate a partially assembled object table.
    File input = {.data = {f->data.data, (size_t)(s->end - f->data.data)}, .pool = f->pool};
    Bytes raw;
    const Byte *end = payload(&input, dict, &raw);
    size_t limit = (stride + 1) * size;  // allow one PNG predictor byte per record
    if (limit > walk->decoded) limit = walk->decoded;
    if (!end || !limit) return false;
    s->p = end;
    if (!walk->dense) return spread_rows(f, &input, dict, raw, w, size, limit, walk);
    Buffer data = {0};
    bool ok = decode_payload(&input, dict, raw, &data, limit, &walk->decoded) && data.len <= walk->decoded;
    if (ok) walk->decoded -= data.len;
    Obj index = field(dict, "Index");
    if (index.kind && index.kind != ARRAY) ok = false;
    bool complete = !index.kind && !f->size;
    ok = ok && grow_table(f, size, complete) && reserve(&data, data.len + 8, SIZE_MAX);
    Lexer ranges = elements(index);
    Rows r = {.data = data.data,
              .len = data.len,
              .need = data.len,
              .stride = (unsigned)stride,
              .width = {(unsigned)w[0], (unsigned)w[1], (unsigned)w[2]},
              .at = {0, (unsigned)w[0], (unsigned)(w[0] + w[1])}};
    Span all = {.rows = &r};
    size_t pos = 0;
    while (ok) {
        size_t start, count;
        ok = next_range(index, &ranges, size, &start, &count) && count && count <= walk->rows &&
             count * stride <= data.len - pos;
        if (!ok) break;
        walk->rows -= count;
        for (size_t i = start; ok && i < start + count; ++i, pos += stride) {
            if (!complete && f->xref[i].kind) continue;
            Entry e = stream_row(f, &all, pos / stride);
            ok = e.kind != BROKEN;
            f->xref[i] = e;
        }
        spaces(&ranges);
        if (ranges.p == ranges.end) break;
    }
    ok = ok && pos == data.len;
    discard(&data);
    return ok;
}

// In a linearized document the first-page section points forward to
// the main section. Actual revisits, not offset order, detect cycles.
static Obj section(File *f, size_t offset, XRefs *walk, bool supplement)
{
    if (!offset || offset >= f->data.len || walk->count == MAX_SECTIONS) return bad;
    for (int i = 0; i < walk->count; ++i)
        if (walk->offsets[i] == offset) return bad;
    walk->offsets[walk->count++] = offset;
    const Byte *start = f->data.data + offset;
    size_t len = f->data.len - offset;
    if (len > walk->input) len = walk->input;
    Lexer s = {start, start + len};
    Lexer head = s;
    Obj dict;
    if (word(token(&s), "xref")) {
        if (supplement) return bad;
        dict = classic(f, s, walk);
        if (dict.kind != DICT) return bad;
        s.p = dict.raw.data + dict.raw.len;
    } else {
        int id, gen;
        if (!object_header(&head, &id, &gen)) return bad;
        dict = object(&head);
        if (dict.kind != DICT || field(dict, "XRefStm").kind) return bad;
        dict.id = id;
        dict.generation = (uint16_t)gen;
        if (!index_table(f, &s, dict, walk)) return bad;
    }
    walk->input -= (size_t)(s.p - start);
    // The newest one counts. Its trailer can leave out the ID in a linearized file.
    Obj seal = field(dict, "Encrypt");
    if (!f->sealed.kind) f->sealed = seal;
    if (seal.kind && !field(f->trailer, "ID").kind) f->trailer = dict;
    return dict;
}

static Obj catalog_ref(File *f, bool dense)
{
    const Byte *p = f->data.data;
    size_t n = f->data.len;
    if (n < 20 || memcmp(p, "%PDF-", 5)) return bad;
    // One that is further from the end belongs to an older revision, and the
    // file breaks off in the middle of a newer one.
    size_t left = n > 1024 ? n - 1024 : 0;
    size_t i = n - 9;
    while (i > left && memcmp(p + i, "startxref", 9)) --i;
    if (i == left) return bad;
    Lexer s = {p + i + 9, p + n};
    size_t offset;
    if (!natural(token(&s), n - 1, &offset)) return bad;
    // Newest first. In a hybrid revision consult the table, then its
    // companion stream, before following the table trailer's Prev.
    XRefs walk = {.input = 1u << 30, .rows = 2 * MAX_XREF, .decoded = 512u << 20, .dense = dense};
    Obj root = {0};
    for (;;) {
        Obj t = section(f, offset, &walk, false);
        if (t.kind != DICT) return bad;
        if (!root.kind) root = field(t, "Root");
        Obj extra = field(t, "XRefStm");
        if (extra.kind) {
            size_t companion;
            if (!natural(extra, n - 1, &companion)) return bad;
            Obj stream = section(f, companion, &walk, true);
            if (stream.kind != DICT) return bad;
            if (!root.kind) root = field(stream, "Root");
        }
        Obj prev = field(t, "Prev");
        if (!prev.kind) return root;
        if (!natural(prev, n - 1, &offset)) return bad;
    }
}

static Obj seen(void *file, Obj v) { return resolve(file, v); }

// False if it takes a password to read this file.
static bool open_file_lock(File *f)
{
    if (!f->sealed.kind || word(f->sealed, "null")) return true;
    Lock lock = {0};
    if (!lock_open(&lock, f->sealed, f->trailer, seen, f) || !(f->lock = mem_new(1, sizeof lock))) return false;
    *f->lock = lock;
    return true;
}

static File *open_tables(Bytes data, Pool *pool, bool dense, const Anew *anew, bool *hopeless)
{
    File *f = mem_zero(1, sizeof *f);
    if (!f) return NULL;
    pthread_mutexattr_t kind;
    bool ok = !pthread_mutexattr_init(&kind);
    if (ok) {
        ok = !pthread_mutexattr_settype(&kind, PTHREAD_MUTEX_RECURSIVE) && !pthread_mutex_init(&f->gate, &kind);
        pthread_mutexattr_destroy(&kind);
    }
    if (!ok) {
        mem_free(f);
        return NULL;
    }
    f->data = data;
    f->pool = pool;
    f->anew = anew;
    if (anew && anew->lock.streams != OPEN_DATA) {
        if (!(f->lock = mem_new(1, sizeof *f->lock))) {
            mem_free(f);
            return NULL;
        }
        *f->lock = anew->lock;
    }
#ifndef EMIPDF_NO_RESOURCE_INDEX
    // Nobody can choose names that meet in one place without knowing where
    // the file lies in memory.
    f->seed = ((uintptr_t)f ^ (uintptr_t)data.data << 20) * UINT64_C(0x9e3779b97f4a7c15);
    recall_large = (Recall){f, large_find, large_extent};
#else
    (void)large_find;
    (void)large_extent;
#endif
    Obj root = catalog_ref(f, dense);
    *hopeless = root.kind > INVALID && !open_file_lock(f);
    if (!*hopeless) f->root = resolve(f, root);
    size_t n;
    if (name(field(f->root, "Type"), "Catalog")) {
        f->pages = get(f, f->root, "Pages");
        if (name(field(f->pages, "Type"), "Page")) f->count = 1;
        else if (name(field(f->pages, "Type"), "Pages") && natural(get(f, f->pages, "Count"), MAX_XREF, &n))
            f->count = (int)n;
    }
    if (f->count) return f;
    file_close(f);
    return NULL;
}

static bool box_from_coordinates(const double p[4], Box *box)
{
    for (int i = 0; i < 4; ++i)
        if (!(fabs(p[i]) <= 1e40)) return false;
    *box = (Box){fmin(p[0], p[2]), fmin(p[1], p[3]), fmax(p[0], p[2]), fmax(p[1], p[3])};
    return nonempty(*box);
}

bool read_box(Obj v, Box *box)
{
    double p[4];
    return numbers(v, p, 4) && box_from_coordinates(p, box);
}

// Each member of a page boundary array may itself be indirect. Charge
// all of its references to the same budget as the inherited page keys.
// Whether the value is a box, or -1 if that cannot be told.
static int page_box(File *f, Obj value, size_t *left, Box *box)
{
    Obj array = lookup(f, value, left);
    if (array.kind != ARRAY) return array.kind == INVALID ? -1 : 0;
    Lexer s = elements(array);
    double p[4];
    for (int i = 0; i < 4; ++i) {
        Obj v = lookup(f, object(&s), left);
        if (v.kind != NUMBER) return v.kind == INVALID ? -1 : 0;
        p[i] = v.num;
    }
    return token(&s).kind == END && box_from_coordinates(p, box);
}

bool read_matrix(Obj v, Matrix *m)
{
    if (v.kind == END) {
        *m = IDENTITY;
        return true;
    }
    double p[6];
    if (!numbers(v, p, 6)) return false;
    *m = (Matrix){p[0], p[1], p[2], p[3], p[4], p[5]};
    return matrix_ok(*m);
}

// --------------------------------------------------------------- page tree
static bool inspect(Obj dict, Node *node)
{
    if (dict.kind != DICT) return false;
    Lexer s = elements(dict);
    *node = (Node){0};
    for (;;) {
        Obj key = next_key(&s);
        if (key.kind == END) return true;
        Obj v = object(&s);
        if (key.kind != NAME || v.kind <= INVALID) return false;
        if (name(key, "Type")) node->type = v;
        else if (name(key, "Count")) node->count = v;
        else if (name(key, "Kids")) node->kids = v;
        else if (name(key, "Resources")) node->resources = v;
        else if (name(key, "MediaBox")) node->media = v;
        else if (name(key, "Rotate")) node->rotate = v;
        else if (name(key, "CropBox")) node->crop = v;
    }
}

static void inherit(Node *to, const Node *from)
{
    if (from->media.kind) to->media = from->media;
    if (from->crop.kind) to->crop = from->crop;
    if (from->rotate.kind) to->rotate = from->rotate;
    if (from->resources.kind) to->resources = from->resources;
}

// Most nodes and pages are small and plainly written. Read those at once.
enum { HAS_MEDIA = 1, HAS_CROP = 2, HAS_ROTATE = 4, HAS_RESOURCES = 8, KEYS = 4 };
typedef enum { OTHER, LEAF, FORK, UNSURE } Twig;
typedef struct {
    uint32_t kid[2], count, keys, kids, kids_end, len;
} Fork;
#define TAG(a, b, c, d) ((uint32_t)(a) | (uint32_t)(b) << 8 | (uint32_t)(c) << 16 | (uint32_t)(d) << 24)

static inline const Byte *plain_number(const Byte *p, uint32_t *v)
{
    uint64_t w = load64(p);
    unsigned k = digits(&w);
    if (!k || k == 8 || !delim(p[k])) return NULL;
    *v = decimal8(w, k);
    return p + k;
}

static inline const Byte *plain_ref(const Byte *p, uint32_t *id)
{
    if (!(p = plain_number(p, id)) || !*id || *id >= MAX_XREF) return NULL;
    return p[0] == ' ' && p[1] == '0' && p[2] == ' ' && p[3] == 'R' && delim(p[4]) ? p + 4 : NULL;
}

// Recognize a page, or a node with two children, in plain spelling. The
// object ends before end, and sixteen more bytes must be readable. Any
// other result only means that it needs the ordinary reader.
static Twig read_twig(const Byte *p, const Byte *end, Fork *t)
{
    enum { TYPE = 1, COUNT = 2, KIDS = 4 };
    const Byte *text = p;
    unsigned seen = 0;
    Twig kind = OTHER;
    t->keys = 0;
    while (p < end && white(*p)) ++p;
    if (end - p < 4 || p[0] != '<' || p[1] != '<') return OTHER;
    p += 2;
    for (;;) {
        while (p < end && white(*p)) ++p;
        if (p >= end) return OTHER;
        if (*p == '>') {
            if (p + 1 >= end || p[1] != '>') return OTHER;
            t->len = (uint32_t)(p + 2 - text);
            return kind == FORK && (seen != (TYPE | COUNT | KIDS) || !t->count) ? OTHER : kind;
        }
        if (*p++ != '/') return OTHER;
        unsigned key = 0, inherited = 0;
        uint32_t start;
        memcpy(&start, p, 4);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        start = __builtin_bswap32(start);
#endif
        switch (start) {
        case TAG('T', 'y', 'p', 'e'):
            if (delim(p[4])) key = TYPE;
            break;
        case TAG('K', 'i', 'd', 's'):
            if (delim(p[4])) key = KIDS;
            break;
        case TAG('C', 'o', 'u', 'n'):
            if (p[4] == 't' && delim(p[5])) key = COUNT;
            break;
        case TAG('M', 'e', 'd', 'i'):
            if (!memcmp(p, "MediaBox", 8) && delim(p[8])) inherited = HAS_MEDIA;
            break;
        case TAG('C', 'r', 'o', 'p'):
            if (!memcmp(p, "CropBox", 7) && delim(p[7])) inherited = HAS_CROP;
            break;
        case TAG('R', 'o', 't', 'a'):
            if (!memcmp(p, "Rotate", 6) && delim(p[6])) inherited = HAS_ROTATE;
            break;
        case TAG('R', 'e', 's', 'o'):
            if (!memcmp(p, "Resources", 9) && delim(p[9])) inherited = HAS_RESOURCES;
            break;
        }
        if ((seen & key) || (t->keys & inherited)) return OTHER;
        seen |= key;
        t->keys |= inherited;
        for (; p < end && !delim(*p); ++p)
            if (*p == '#') return OTHER;
        while (p < end && white(*p)) ++p;
        if (key == TYPE) {
            if (memcmp(p, "/Page", 5)) return OTHER;
            kind = p[5] == 's' ? FORK : LEAF;
            p += kind == FORK ? 6 : 5;
            if (!delim(*p)) return OTHER;
        } else if (key == COUNT) {
            if (!(p = plain_number(p, &t->count)) || t->count > MAX_XREF) return OTHER;
            while (p < end && white(*p)) ++p;
            // Another number would make it a reference.
            if (p >= end || (*p != '/' && *p != '>')) return OTHER;
        } else if (key == KIDS) {
            t->kids = (uint32_t)(p - text);
            if (*p++ != '[') return OTHER;
            for (int i = 0; i < 2; ++i) {
                while (p < end && white(*p)) ++p;
                if (p >= end || !(p = plain_ref(p, t->kid + i))) return OTHER;
            }
            while (p < end && white(*p)) ++p;
            if (*p++ != ']') return OTHER;
            t->kids_end = (uint32_t)(p - text);
        } else {
            uint32_t skip;
            const Byte *q = plain_ref(p, &skip);
            if (!q) {
                Lexer s = {p, end};
                if (p >= end || object(&s).kind <= INVALID) return OTHER;
                q = s.p;
            }
            p = q;
        }
    }
}

// The same as lookup() and inspect() for such an object, if it needs no more
// than a look. Bytes are charged as there.
static Twig glance(File *f, Obj ref, size_t *left, Obj *v, Node *node, Fork *t)
{
    enum { SIZE = 512, ROOM = 16 };
    static const Byte type[] = "/Pages";
    Byte copy[SIZE + ROOM];
    Lexer s;
    const Byte *start = source(f, ref, &s);
    if (!start) return OTHER;
    size_t n = s.end - s.p < SIZE ? (size_t)(s.end - s.p) : SIZE;
    memcpy(copy, s.p, n);
    memset(copy + n, 0, ROOM);
    Twig kind = read_twig(copy, copy + n, t);
    size_t used = (size_t)(s.p - start) + t->len;
    if (kind == OTHER || used > *left) return OTHER;
    *left -= used;
    if (kind == FORK) {
        *v = (Obj){.kind = DICT, .id = ref.id, .generation = ref.generation, .raw = {s.p, t->len}};
        *node = (Node){.type = {.kind = NAME, .raw = {type, 6}},
                       .kids = {.kind = ARRAY, .raw = {s.p + t->kids, t->kids_end - t->kids}}};
    }
    return kind;
}

#ifndef EMIPDF_NO_SPINE
// /Count leads straight to a page of a balanced tree. In a degenerate one,
// where every node holds one page and the rest of the tree, page n has n
// ancestors. All of them have to be seen: each can place a page and hand
// down a box, a rotation or resources. When they lie in object streams, in
// any order, following the references means a random access and often
// another decoded stream for each. Instead the streams are decoded once,
// side by side, in the scratch room of each thread, and only this is kept
// of a node with two children: its number, theirs, and which keys it has,
// at a place given by its /Count. If the tree is such a chain, neighbours
// link to each other. That is verified link by link on the way down,
// with the cross-reference entry of every node on it. The other child has
// the one page that is left between two counts. Where a link is missing the
// descent goes on one step at a time, as in any tree.
#define ID_MASK UINT64_C(0xffffff)  // numbers of objects are below MAX_XREF
enum { FAR = 1024, STRETCH = 65536 };
struct Spine {
    // Two words for each count: number and second kid, with the keys
    // above. Number and first kid. Threads write them independently.
    // A word is taken for true only together with its neighbours.
    _Atomic uint64_t *link;
    size_t top, low;
};

#if !defined(__ARM_NEON) || !defined(__aarch64__)
// One bit for each byte that is all ones.
typedef Byte Row32 __attribute__((vector_size(32)));
static inline uint32_t row_bits(Row32 v)
{
#if defined(__AVX2__)
    return (uint32_t)_mm256_movemask_epi8((__m256i)v);
#else
    uint32_t bits = 0;
    for (int i = 0; i < 4; ++i) {
        uint64_t w = load64((const Byte *)&v + 8 * i) & UINT64_C(0x8040201008040201);
        bits |= (uint32_t)(w * UINT64_C(0x0101010101010101) >> 56) << (8 * i);
    }
    return bits;
#endif
}
#endif

// One bit for each of 64 bytes: which are blanks, which are slashes?
static inline void twig_bits(const Byte *p, uint64_t *blank, uint64_t *slash)
{
#if defined(__ARM_NEON) && defined(__aarch64__)
    static const uint8x16_t place = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    static const uint8x16_t control = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0};  // line feed, return
    uint8x16_t b[4], s[4];
    for (int i = 0; i < 4; ++i) {
        const uint8x16_t v = vld1q_u8(p + 16 * i);
        b[i] = vandq_u8(vorrq_u8(vqtbl1q_u8(control, v), vceqq_u8(v, vdupq_n_u8(' '))), place);
        s[i] = vandq_u8(vceqq_u8(v, vdupq_n_u8('/')), place);
    }
    const uint8x16_t x = vpaddq_u8(vpaddq_u8(b[0], b[1]), vpaddq_u8(b[2], b[3]));
    const uint8x16_t y = vpaddq_u8(vpaddq_u8(s[0], s[1]), vpaddq_u8(s[2], s[3]));
    const uint64x2_t both = vreinterpretq_u64_u8(vpaddq_u8(x, y));
    *blank = vgetq_lane_u64(both, 0);
    *slash = vgetq_lane_u64(both, 1);
#else
    Row32 a, b;
    memcpy(&a, p, 32);
    memcpy(&b, p + 32, 32);
    *blank = row_bits((Row32)((a == ' ') | (a == '\n') | (a == '\r'))) |
             (uint64_t)row_bits((Row32)((b == ' ') | (b == '\n') | (b == '\r'))) << 32;
    *slash = row_bits((Row32)(a == '/')) | (uint64_t)row_bits((Row32)(b == '/')) << 32;
#endif
}

// The names in nodes and pages, at places without collisions.
#define SPOT(a, b, c, d) (TAG(a, b, c, d) * UINT32_C(0xde1bf0cd) >> 29)
enum {
    AT_TYPE = SPOT('T', 'y', 'p', 'e'),
    AT_PAGE = SPOT('P', 'a', 'g', 'e'),
    AT_KIDS = SPOT('K', 'i', 'd', 's'),
    AT_COUNT = SPOT('C', 'o', 'u', 'n'),
    AT_PARENT = SPOT('P', 'a', 'r', 'e'),
    AT_CONTENTS = SPOT('C', 'o', 'n', 't'),
    AT_MEDIA = SPOT('M', 'e', 'd', 'i'),
    AT_RESOURCES = SPOT('R', 'e', 's', 'o'),
    NOWHERE = 8
};
static const struct {
    char name[12];
    unsigned len;
} spelling[8] = {[AT_TYPE] = {"Type", 4},      [AT_PAGE] = {"Page", 4},         [AT_KIDS] = {"Kids", 4},
                 [AT_COUNT] = {"Count", 5},    [AT_PARENT] = {"Parent", 6},     [AT_CONTENTS] = {"Contents", 8},
                 [AT_MEDIA] = {"MediaBox", 8}, [AT_RESOURCES] = {"Resource", 8}};

// Take a number, or a reference, after at most one space. Add its bytes
// other than spaces to used.
static inline unsigned take_number(const Byte *p, unsigned at, uint32_t *v, unsigned *used, bool *wrong)
{
    at += p[at] == ' ';
    uint64_t w = load64(p + at);
    unsigned k = digits(&w);
    *wrong |= k - 1 > 6;
    *used += k;
    *v = decimal8(w, k & 7);
    return at + k;
}

static inline unsigned take_ref(const Byte *p, unsigned at, uint32_t *id, unsigned *used, bool *wrong)
{
    at = take_number(p, at, id, used, wrong);
    *wrong |= !*id | (memcmp(p + at, " 0 R", 4) != 0);
    *used += 2;
    return at + 4;
}

// A reference whose number does not matter, as long as it is one.
static inline unsigned pass_ref(const Byte *p, unsigned at, unsigned *used, bool *wrong)
{
    at += p[at] == ' ';
    uint64_t w = load64(p + at);
    const unsigned k = digits(&w);
    *wrong |= k - 1 > 6 || !((w & UINT64_C(0x0f0f0f0f0f0f0f0f)) << (32 - 4 * (k & 7)) << (32 - 4 * (k & 7)));
    at += k;
    *wrong |= memcmp(p + at, " 0 R", 4) != 0;
    *used += k + 2;
    return at + 4;
}

// The same as read_twig() for the plainest objects of up to 128 bytes, but
// in any order of keys and any layout without mispredicted branches: find
// all names at once, then the value behind each. If all bytes other than
// spaces belong to them, there is nothing else in the object. Anything
// out of the ordinary is unsure. But no page or node lacks the name /Page.
static inline Twig quick_twig(const Byte *p, size_t n, Fork *t)
{
    if (n > 128 || n < 16 || p[0] != '<' || p[1] != '<') return UNSURE;
    uint64_t blank[2], slash[2];
    twig_bits(p, blank, slash);
    twig_bits(p + 64, blank + 1, slash + 1);
    uint64_t low = n < 64 ? (UINT64_C(1) << n) - 1 : ~UINT64_C(0);
    uint64_t high = n > 64 ? ~UINT64_C(0) >> (128 - n) : 0;
    uint64_t w0 = slash[0] & low, w1 = slash[1] & high;
    low &= ~blank[0];
    high &= ~blank[1];
    unsigned solid = (unsigned)(__builtin_popcountll(low) + __builtin_popcountll(high));
    unsigned last = high ? 127 - (unsigned)__builtin_clzll(high) : 63 - (unsigned)__builtin_clzll(low);
    unsigned at[NOWHERE + 1] = {0}, used = 4;
    bool wrong = (p[last] != '>') | (p[last - 1] != '>');
    while (w0 | w1) {
        unsigned i = w0 ? (unsigned)__builtin_ctzll(w0) : 64 + (unsigned)__builtin_ctzll(w1);
        w1 = w0 ? w1 : w1 & (w1 - 1);
        w0 &= w0 - 1;
        uint64_t v = load64(p + i + 1);
        unsigned spot = (uint32_t)v * UINT32_C(0xde1bf0cd) >> 29, len = spelling[spot].len;
        bool other = (v ^ load64((const Byte *)spelling[spot].name)) << (64 - 8 * len) != 0;
        wrong |= other;
        at[other ? NOWHERE : spot] = i + 1 + len;
        used += 1 + len;
    }
    unsigned type = at[AT_TYPE], page = at[AT_PAGE];
    type += p[type] == ' ';
    if (!page) return OTHER;
    if (type != page - 5) return UNSURE;
    if (p[page] != 's') return LEAF;  // nobody asks for more
    if (wrong) return UNSURE;
    t->keys = 0;
    // Each name ends where its value begins, with a space or without.
    unsigned count = at[AT_COUNT], kids = at[AT_KIDS], parent = at[AT_PARENT];
    wrong = !count | !kids | !parent;
    take_number(p, count, &t->count, &used, &wrong);
    pass_ref(p, parent, &used, &wrong);
    kids += p[kids] == ' ';
    wrong |= p[kids] != '[';
    kids = take_ref(p, kids + 1, t->kid, &used, &wrong);
    wrong |= p[kids] != ' ';
    kids = take_ref(p, kids, t->kid + 1, &used, &wrong);
    kids += p[kids] == ' ';
    wrong |= (p[kids] != ']') | !t->count;
    return wrong || used + 3 != solid ? UNSURE : FORK;
}

// What the tree needs to know of a node, in two words: the keys that it has,
// the upper part of the count, its place in the stream and its number. Both
// kids and the rest of the count.
static inline uint64_t node_word(const Fork *t, size_t i, uint32_t id)
{ return (uint64_t)t->keys | (uint64_t)(t->count >> 16) << 4 | (uint64_t)i << 13 | (uint64_t)id << 33; }
static inline size_t word_count(uint64_t a, uint64_t b) { return (a >> 4 & 511) << 16 | b >> 48; }

// What a thread adds up while it reads: for leap().
typedef struct {
    size_t nodes;
    uint64_t sum;
    uint32_t id;  // the node with the fewest pages
    struct {
        size_t count;
        uint32_t id;
    } keys[KEYS];
} Course;
typedef struct {
    size_t packed;
    uint64_t places;
    Course way[2];
} Tally;
typedef struct {
    Inflater z;
    Buffer text, clear;
    uint32_t *id, *at;
    size_t room;
    Tally tally;
} Reaper;
typedef struct {
    size_t low, top;     // only nodes with that many pages
    size_t size;         // numbers of objects are below that
    size_t goal[2];      // where a chain that goes on in the first or the second kid is left
    bool all;            // read every stream to its end
    atomic_size_t work;  // bytes left to read
} Crop;

// Numbers without order, one for each x, so that a sum of them stands for a set.
static inline uint64_t stir(uint64_t x)
{
    x *= UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ x >> 32) * UINT64_C(0xd6e8feb86659fd93);
    return x ^ x >> 32;
}
static inline uint64_t node_sign(size_t count, uint32_t id) { return stir((uint64_t)count << 24 | id); }
static inline uint64_t place_sign(uint64_t stream, uint64_t index) { return stir(stream << 20 | index); }

// A node adds itself, and takes away the one that has to follow.
static inline void add_node(Tally *all, const Crop *crop, const Fork *t, uint32_t id)
{
    uint64_t own = node_sign(t->count, id);
    for (int i = 0; i < 2; ++i) {
        Course *c = all->way + i;
        if (t->count < crop->goal[i]) continue;
        ++c->nodes;
        c->sum += own;
        if (t->count > crop->goal[i]) c->sum -= node_sign(t->count - 1, t->kid[i]);
        else c->id = id;
        for (int k = 0; t->keys >> k; ++k)
            if (t->keys >> k & 1 && (!c->keys[k].count || t->count < c->keys[k].count)) {
                c->keys[k].count = t->count;
                c->keys[k].id = id;
            }
    }
}

// Nothing more is read when all is spent.
static bool spend(Crop *crop, size_t n)
{
    if (atomic_fetch_sub_explicit(&crop->work, n, memory_order_relaxed) >= n) return true;
    atomic_store_explicit(&crop->work, 0, memory_order_relaxed);
    return false;
}

// The text from p on, as much as a header and a dictionary mostly take. The
// threads see no more of it: strings and blanks behind each of many headers
// could otherwise make them read the same megabytes again and again. Whoever
// writes at greater length is left to the ordinary way.
enum { GLIMPSE = 1024 };
static Lexer glimpse(Bytes data, const Byte *p, size_t most)
{
    size_t n = (size_t)(data.data + data.len - p);
    return lexer((Bytes){p, n < most ? n : most});
}

// Like payload(), for a direct length and no padding. Return the end.
static const Byte *plain_payload(Bytes data, Obj dict, Bytes *raw)
{
    const Byte *end = data.data + data.len;
    size_t n;
    if (dict.kind != DICT || field(dict, "F").kind) return NULL;
    Lexer s = glimpse(data, dict.raw.data + dict.raw.len, GLIMPSE);
    if (!word(token(&s), "stream") || end - s.p < 2) return NULL;
    s.p += *s.p == '\r';
    if (*s.p++ != '\n' || !natural(field(dict, "Length"), (size_t)(end - s.p), &n)) return NULL;
    *raw = (Bytes){s.p, n};
    s = glimpse(data, s.p + n, GLIMPSE);
    return word(token(&s), "endstream") && (s.p < s.end || s.end == end) ? s.p : NULL;
}

static void reapers_drop(Reaper *r, int slots)
{
    for (int i = 0; r && i < slots; ++i) {
        mem_free(r[i].id);
        discard(&r[i].text);
        discard(&r[i].clear);
    }
    mem_free(r);
}

// Judge objects from..to of a stream. Report which kinds are among them.
static unsigned judge(const Crop *crop, Reaper *r, Bytes text, size_t from, size_t to, size_t count, Buffer *words)
{
    unsigned found = 0;
    if (!reserve(words, words->len + (to - from) * 16, SIZE_MAX)) return 0;
    Byte *w = words->data + words->len;
    for (size_t i = from; i < to; ++i) {
        Fork t = {0};
        const Byte *p = text.data + r->at[i], *end = text.data + (i + 1 < count ? r->at[i + 1] : text.len);
        Twig kind = quick_twig(p, (size_t)(end - p), &t);
        if (kind == UNSURE) kind = read_twig(p, end, &t);
        if (kind == OTHER || (kind == FORK && (t.count < crop->low || t.count > crop->top))) continue;
        found |= kind;
        if (kind == LEAF) continue;
        if (crop->goal[0]) add_node(&r->tally, crop, &t, r->id[i]);
        uint64_t a = node_word(&t, i, r->id[i]);
        memcpy(w, &a, 8);
        w += 8;
        a = t.kid[0] | (uint64_t)t.kid[1] << 24 | (uint64_t)t.count << 48;
        memcpy(w, &a, 8);
        w += 8;
    }
    words->len = (size_t)(w - words->data);
    return found;
}

// Judge the front of an object stream, as far as it has nodes or pages.
// Everything read here is direct and plain. Other streams are left to the
// ordinary way, which belongs to the owner's thread.
static void mow(File *f, size_t number, int gen, Obj dict, Bytes raw, Crop *crop, Reaper *r, Buffer *words)
{
    enum { STEP = 8192, ROOM = 160 };
    Obj filter = field(dict, "Filter");
    bool more = name(filter, "FlateDecode");
    size_t n, first;
    if ((filter.kind && !more) || field(dict, "DecodeParms").kind || !natural(field(dict, "N"), 1000000, &n) || !n ||
        !natural(field(dict, "First"), MAX_OBJECT, &first) || n > first / 4 + 1)
        return;
    if (f->lock && f->lock->streams != OPEN_DATA) {
        r->clear.len = 0;
        if (!more || !spend(crop, raw.len) ||
            !lock_undo(f->lock, f->lock->streams, (int)number, gen, raw, &r->clear, MAX_OBJECT))
            return;
        raw = bytes(&r->clear);
    }
    Bytes text = raw;
    if (more && !inflate_start(&r->z, raw)) return;
    // Room behind the text for reading whole rows.
    if (!more && (f->data.data + f->data.len - (text.data + text.len) < ROOM || !spend(crop, text.len))) return;
    if (r->room < n + 1) {
        mem_free(r->id);
        r->room = 0;
        if (!(r->id = mem_new(2 * (n + 1), sizeof *r->id))) return;
        r->room = n + 1;
        r->at = r->id + r->room;
    }
    r->text.len = 0;
    size_t seen = 0;
    unsigned found = 0;
    for (size_t want = first + STEP;; want += STEP) {
        if (more) {
            size_t before = r->text.len;
            if (want > MAX_OBJECT || !reserve(&r->text, want + SLACK + ROOM, 2 * (size_t)MAX_OBJECT) ||
                !inflate_more(&r->z, &r->text, want))
                break;
            text = bytes(&r->text);
            more = r->z.phase != Z_DONE;
            if (!spend(crop, text.len - before)) break;
        }
        if (want == first + STEP) {
            if (text.len <= first || !blob_index(text, first, n, crop->size, r->id, r->at)) break;
            if (crop->goal[0]) {
                r->tally.packed += n;
                for (size_t i = 0; i < n; ++i) r->tally.places += r->id[i] * place_sign(number, i);
            }
        }
        size_t to = seen;
        while (to < n && r->at[to] <= text.len && (to + 1 < n ? r->at[to + 1] <= text.len : !more)) ++to;
        unsigned now = judge(crop, r, text, seen, to, n, words);
        // Writers keep the objects in some order. When a stretch has no
        // more nodes, or no pages either, the rest waits until it is missed.
        bool dull = now < (found & FORK ? FORK : LEAF) && (to > seen || text.len > first + 16 * STEP);
        found |= now;
        seen = to;
        if (!more || (dull && !crop->all)) break;
    }
}

// Where the entry is, for prefetching.
static inline const Byte *entry_place(const File *f, size_t id)
{
    for (int i = 0; i < f->span_count; ++i) {
        const Span *s = f->spans + i;
        size_t k = id - s->first;
        if (k < s->count) return s->rows ? s->rows->data + s->skip + k * s->rows->stride : s->text + 20 * k;
    }
    return NULL;
}

// Put into the spine what was found in a stream, if the table says that the
// object belongs there. Rows and records are far apart in memory, so they
// are fetched some objects ahead.
static void enter(const File *f, const Spine *s, size_t stream, const Byte *w, const Byte *end)
{
    int wait = 24;
    for (const Byte *ahead = w; w < end;) {
        if (ahead < end) {
            size_t count = word_count(load64(ahead), load64(ahead + 8));
            __builtin_prefetch(entry_place(f, load64(ahead) >> 33));
            if (count <= s->top) __builtin_prefetch((const void *)(s->link + 2 * count), 1);
            ahead += 16;
        }
        if (wait) {
            --wait;
            continue;
        }
        uint64_t a = load64(w), b = load64(w + 8), id = a >> 33;
        w += 16;
        if (id >= f->size) continue;
        Entry own = entry(f, id);
        if (own.kind != PACKED || own.off != stream || own.index != (a >> 13 & 0xfffff)) continue;
        size_t count = word_count(a, b);
        uint64_t left = b & ID_MASK, right = b >> 24 & ID_MASK;
        if (count < s->low || count > s->top || left >= f->size || right >= f->size) continue;
        atomic_store_explicit(s->link + 2 * count, id | right << 24 | (a & 15) << 48, memory_order_relaxed);
        atomic_store_explicit(s->link + 2 * count + 1, id | left << 24, memory_order_relaxed);
    }
}

typedef struct {
    File *f;
    const Spine *s;
    const int *streams;
    int count;
    Reaper *slots;
    Crop crop;
} Harvest;

// Streams next to each other mostly are neighbours in the file as well.
enum { SHEAF = 8 };
static bool harvest(void *context, int task, int slot)
{
    Harvest *h = context;
    File *f = h->f;
    Worn worn = {0};
    Buffer words = {0};
    int from = task * SHEAF, to = h->count - from < SHEAF ? h->count : from + SHEAF;
    for (int i = from; i < to; ++i) {
        int number = h->streams[i];
        Entry e = entry(f, (size_t)number);
        int id, gen;
        if (e.kind != OFFSET || !spend(&h->crop, GLIMPSE)) continue;
        Lexer s = glimpse(f->data, f->data.data + e.off, GLIMPSE);
        if (!object_header(&s, &id, &gen) || id != number || gen != e.gen) continue;
        Obj dict = object(&s);
        Bytes raw;
        if (!plain_payload(f->data, dict, &raw) || !name(field(dict, "Type"), "ObjStm")) continue;
        words.len = 0;
        mow(f, (size_t)number, gen, dict, raw, &h->crop, h->slots + slot, &words);
        wear(&worn, raw.data, raw.len);
        enter(f, h->s, (size_t)number, words.data, words.data + words.len);
    }
    discard(&words);
    give_back(&worn);
    return true;
}

// Which numbers occur as those of object streams, in some part of the rows?
typedef struct {
    File *f;
    const Span *span;
    _Atomic uint8_t *is_stream;
} Roster;
static bool enlist(void *context, int task, int slot)
{
    (void)slot;
    Roster *r = context;
    const Rows *t = r->span->rows;
    size_t k = (size_t)task * STRETCH, stop = k + STRETCH;
    if (stop > r->span->count) stop = r->span->count;
    const Byte *p = t->data + r->span->skip + k * t->stride;
    for (; k < stop; ++k, p += t->stride) {
        if (big(p, t->width[0]) != PACKED) continue;
        uint64_t number = big(p + t->at[1], t->width[1]);
        if (number < r->f->size && !atomic_load_explicit(r->is_stream + number, memory_order_relaxed))
            atomic_store_explicit(r->is_stream + number, 1, memory_order_relaxed);
    }
    return true;
}

static bool reap(File *f, const Spine *s, bool all)
{
    Roster roster = {f, NULL, mem_zero(f->size, 1)};
    int *streams = NULL, count = 0, slots = pool_threads(f->pool);
    Harvest h = {.f = f, .s = s, .crop = {.low = s->low, .top = s->top, .size = f->size, .all = all}};
    atomic_init(&h.crop.work, (size_t)1 << 31);
    bool ok = roster.is_stream != NULL;
    for (int i = 0; ok && i < f->span_count; ++i) {
        roster.span = f->spans + i;
        if (roster.span->rows && roster.span->rows->width[0])
            ok = parallel(f->pool, (int)((roster.span->count + STRETCH - 1) / STRETCH), enlist, &roster);
    }
    if (ok) {
        for (size_t i = 0; i < f->size; ++i) count += roster.is_stream[i];
        h.streams = streams = mem_new((size_t)count + 1, sizeof *streams);
        h.slots = mem_zero((size_t)slots, sizeof *h.slots);
        ok = count && streams && h.slots;
    }
    if (ok) {
        for (size_t i = 0; i < f->size; ++i)
            if (roster.is_stream[i]) streams[h.count++] = (int)i;
        ok = parallel(f->pool, (count + SHEAF - 1) / SHEAF, harvest, &h);
    }
    reapers_drop(h.slots, slots);
    mem_free(streams);
    mem_free((void *)roster.is_stream);
    return ok;
}

// A page deep down in a long chain needs all of these streams, but which
// they are is only known when the whole table is decoded. Nobody need wait
// for that. Object streams are mostly written one after the other in front
// of the table: judge them from there backwards. Nothing that they say
// counts before the table has confirmed it, see enter().
enum { TRACT = 1 << 18, GROUP = 4 };
typedef struct {
    size_t number, place;  // of a stream in the file
    size_t end;            // of its words
} Swath;
typedef struct {
    Ticket ticket;
    Buffer swaths, words;
    atomic_int idle;
} Scout;
struct Scouts {
    File file;  // the bytes only: there are no tables yet
    size_t end;
    Crop crop;
    Reaper *slots;
    int count;
    atomic_size_t room;  // for words
    atomic_int last;     // nothing was found around there, nor is it expected before
    bool back, ok;       // they have finished their work, all of it
    Scout part[];
};

// The next "123 0 obj" that begins before stop: right here, or anywhere.
static bool next_header(Bytes data, const Byte **at, const Byte *stop, Lexer *s, int *id)
{
    const Byte *p = *at, *end = data.data + data.len, *limit = end - stop < 32 ? end : stop + 32;
    while (p < stop && white(*p)) ++p;
    for (int gen; p < stop;) {
        *s = glimpse(data, p, GLIMPSE);
        if (*p >= '1' && *p <= '9' && object_header(s, id, &gen) && !gen) {
            *at = p;
            return true;
        }
        if (limit - p < 7) return false;
        const Byte *j = p + 5, *q;
        do {
            if (limit - j < 2 || !(j = memchr(j + 1, 'j', (size_t)(limit - j) - 1))) return false;
            for (q = j - 5; q > p + 1 && q[-1] >= '0' && q[-1] <= '9'; --q) {}
        } while (memcmp(j - 5, " 0 obj", 6) || q == j - 5);
        p = q;
    }
    return false;
}

static void call_back(Scouts *all)
{
    atomic_store(&all->last, -1);
    atomic_store(&all->crop.work, 0);
}

static bool scout(void *context, int task, int slot)
{
    Scouts *all = context;
    Scout *own = all->part + task;
    int last = atomic_load_explicit(&all->last, memory_order_relaxed);
    if (task > last) return true;
    size_t end = all->end - (size_t)task * TRACT, from = end > TRACT ? end - TRACT : 0;
    const Bytes data = all->file.data;
    const Byte *p = data.data + from, *stop = data.data + end;
    Worn worn = {0};
    int number;
    for (Lexer s; next_header(data, &p, stop, &s, &number) && spend(&all->crop, GLIMPSE); p = s.p) {
        size_t place = (size_t)(p - data.data);
        Obj dict = object(&s);
        Bytes raw;
        const Byte *after = plain_payload(data, dict, &raw);
        if (after) s = glimpse(data, after, GLIMPSE);
        if (after && name(field(dict, "Type"), "ObjStm")) {
            // Large blocks go back to the system when they are done with.
            size_t before = own->words.len;
            if (!reserve(&own->words, TRACT, SIZE_MAX)) break;
            mow(&all->file, (size_t)number, 0, dict, raw, &all->crop, all->slots + slot, &own->words);
            wear(&worn, raw.data, raw.len);
            Swath w = {(size_t)number, place, own->words.len};
            if (!append(&own->swaths, &w, sizeof w, SIZE_MAX)) break;
            before = w.end - before;
            if (atomic_fetch_sub_explicit(&all->room, before, memory_order_relaxed) < before) {
                call_back(all);
                break;
            }
        }
        Lexer t = s;
        if (word(token(&t), "endobj")) s = t;
    }
    give_back(&worn);
    if (!own->swaths.len && atomic_fetch_add(&all->part[task / GROUP * GROUP].idle, 1) == GROUP - 1)
        while (task < last && !atomic_compare_exchange_weak(&all->last, &last, task)) {}
    return true;
}

static void scouts_free(Scouts *all, int slots)
{
    for (int i = 0; i < all->count; ++i) {
        discard(&all->part[i].swaths);
        discard(&all->part[i].words);
    }
    reapers_drop(all->slots, slots);
    mem_free(all);
}

static void scouts_drop(File *f)
{
    if (!f->scouts) return;
    call_back(f->scouts);
    if (!f->scouts->back) (void)finish_stream(f->pool);
    scouts_free(f->scouts, pool_threads(f->pool));
    f->scouts = NULL;
}

// Send them only for a deep page, and if the last streams in front of the
// table show many nodes with two kids and thousands of pages each. Whether
// they do is looked up once.
static bool scouts_send(File *f, size_t wanted)
{
    enum { ENOUGH = 100, DEEP = 4 * FAR };
    int slots = pool_threads(f->pool);
    size_t end = f->table;
    if (wanted <= DEEP || f->scouts || f->spine || f->anew || slots < 2 || end < TRACT) return false;
    f->table = 0;
    int count = (int)(end / TRACT < 4096 ? end / TRACT : 4096);
    Scouts *all = mem_zero(1, sizeof *all + (size_t)count * sizeof *all->part);
    if (!all) return false;
    all->file.data = f->data;
    all->file.lock = f->lock;
    all->end = end;
    all->crop.top = SIZE_MAX;
    all->crop.size = MAX_XREF;
    atomic_init(&all->crop.work, (size_t)1 << 31);
    atomic_init(&all->room, (size_t)64 << 20);
    atomic_init(&all->last, -1);
    all->count = 1;
    size_t most = 0, many = 0;
    if ((all->slots = mem_zero((size_t)slots, sizeof *all->slots))) {
        // Look at the last few of them.
        const Byte *p = f->data.data + end - TRACT, *stop = f->data.data + end;
        Buffer *words = &all->part[0].words;
        int number;
        for (Lexer s; many < ENOUGH && next_header(f->data, &p, stop, &s, &number) && spend(&all->crop, GLIMPSE);
             p = s.p) {
            Obj dict = object(&s);
            Bytes raw;
            const Byte *after = plain_payload(f->data, dict, &raw);
            if (!after) continue;
            s.p = after;
            if (!name(field(dict, "Type"), "ObjStm")) continue;
            words->len = 0;
            mow(&all->file, (size_t)number, 0, dict, raw, &all->crop, all->slots, words);
            for (size_t i = 0; i < words->len; i += 16) {
                size_t pages = word_count(load64(words->data + i), load64(words->data + i + 8));
                if (pages > most) most = pages;
                many += pages > DEEP;
            }
        }
        words->len = 0;
    }
    if (many < ENOUGH || wanted < most / 4 || !begin_stream(f->pool)) {
        scouts_free(all, slots);
        return false;
    }
    // Page n of a chain that goes on in the second kid is below all but n
    // of the nodes, in the first kid below those with more than n pages.
    size_t spare = wanted + most / 64;
    all->crop.low = most > spare ? most - spare : 1;
    if (all->crop.low > wanted) all->crop.low = wanted;
    // The last node of all has no second kid.
    size_t rest = (size_t)f->count - wanted + 1;
    all->crop.goal[0] = wanted > 2 ? wanted : 2;
    all->crop.goal[1] = rest > 2 ? rest : 2;
    if (all->crop.low > all->crop.goal[1]) all->crop.low = all->crop.goal[1];
    all->count = count;
    atomic_store(&all->last, count);
    f->scouts = all;
    for (int i = 0; i < count; ++i) submit(f->pool, &all->part[i].ticket, scout, all, i, false);
    return true;
}

typedef struct {
    const File *f;
    const Spine *s;
    Scouts *all;
} Report;
static bool confirm(void *context, int task, int slot)
{
    (void)slot;
    const Report *r = context;
    Scout *own = r->all->part + task;
    const Byte *w = own->words.data;
    for (size_t i = 0, from = 0; i < own->swaths.len; i += sizeof(Swath)) {
        Swath v;
        memcpy(&v, own->swaths.data + i, sizeof v);
        Entry e = v.number < r->f->size ? entry(r->f, v.number) : (Entry){0};
        if (e.kind == OFFSET && e.off == v.place && !e.gen) enter(r->f, r->s, v.number, w + from, w + v.end);
        from = v.end;
    }
    discard(&own->words);
    return true;
}

static void spine_drop(Spine *s)
{
    if (!s) return;
    mem_free((void *)s->link);
    mem_free(s);
}

// Fresh memory costs time when it is touched first.
enum { SHARES = 32 };
typedef struct {
    Byte *data;
    size_t size;
} Room;
static bool clear(void *context, int task, int slot)
{
    (void)slot;
    const Room *r = context;
    size_t share = r->size / SHARES + 1, from = (size_t)task * share;
    if (from < r->size) memset(r->data + from, 0, r->size - from < share ? r->size - from : share);
    return true;
}

// Gather the nodes with low to top pages from all object streams.
static Spine *spine_grow(File *f, size_t top, size_t low, bool all)
{
    Scouts *early = f->scouts;
    f->scouts = NULL;
    // Threads only read tables that are complete.
    bool ok = true;
    for (Rows *r = f->rows; ok && r; r = r->next) ok = rows_complete(r, f->pool, early && !early->back);
    Spine *s = ok ? mem_zero(1, sizeof *s) : NULL;
    Room room = {NULL, 2 * (top + 1) * sizeof *s->link};
    ok = s && (room.data = mem_new(room.size, 1));
    if (ok) {
        mem_dense(room.data);
        *s = (Spine){.link = (void *)room.data, .top = top, .low = early ? early->crop.low : low};
        ok = (early && !early->back ? at_once : parallel)(f->pool, SHARES, clear, &room);
    }
    if (early) {
        Report report = {f, s, early};
        ok = (early->back ? early->ok : finish_stream(f->pool)) && ok &&
             parallel(f->pool, early->count, confirm, &report);
        // Around every piece that came back some pages were fetched again.
        size_t from = early->end - (size_t)early->count * TRACT;
        Worn worn = {0};
        wear(&worn, f->data.data + from, early->end - from);
        give_back(&worn);
        scouts_free(early, pool_threads(f->pool));
    } else ok = ok && reap(f, s, all);
    if (ok) return s;
    spine_drop(s);
    return NULL;
}

// Mostly all nodes with many pages are one chain, and no object is there twice.
// Then nobody has to put the nodes in order, nor look up each of them in the
// table. Every node knows the one that has to follow it. If the numbers of all
// nodes, each with its count, are those that have to follow a node, and the
// root, then going down from the root meets one after the other. Two sets
// of millions are compared by the sums of random signs of what is in them. In
// the same way the places in the table have to be those that the streams name.
typedef struct {
    const Span *span;
    atomic_size_t packed;
    _Atomic uint64_t places;
} Roll;
static bool call_roll(void *context, int task, int slot)
{
    (void)slot;
    Roll *r = context;
    const Rows *t = r->span->rows;
    size_t k = (size_t)task * STRETCH, stop = k + STRETCH, packed = 0;
    uint64_t places = 0;
    if (stop > r->span->count) stop = r->span->count;
    const Byte *p = t->data + r->span->skip + k * t->stride;
    for (; k < stop; ++k, p += t->stride) {
        if (big(p, t->width[0]) != PACKED) continue;
        ++packed;
        places += (r->span->first + k) * place_sign(big(p + t->at[1], t->width[1]), big(p + t->at[2], t->width[2]));
    }
    atomic_fetch_add_explicit(&r->packed, packed, memory_order_relaxed);
    atomic_fetch_add_explicit(&r->places, places, memory_order_relaxed);
    return true;
}

// Go from node v with count pages down to the page that the scouts were sent
// for, like spine_skip().
static bool leap(File *f, Obj *v, int *number, size_t *count, Node *found)
{
    Scouts *all = f->scouts;
    if (all->back) return false;
    Roll roll = {0};
    bool ok = !f->xref && f->span_count <= 64;
    for (int i = 0; ok && i < f->span_count; ++i) {
        const Span *s = roll.span = f->spans + i;
        for (int j = 0; j < i; ++j)
            ok = ok && (s->first >= f->spans[j].first + f->spans[j].count || f->spans[j].first >= s->first + s->count);
        if (ok && s->rows && s->rows->width[0])
            ok = rows_complete(s->rows, f->pool, true) &&
                 at_once(f->pool, (int)((s->count + STRETCH - 1) / STRETCH), call_roll, &roll);
    }
    all->ok = finish_stream(f->pool);
    all->back = true;
    ok = ok && all->ok;
    for (int i = 0; ok && i < all->count; ++i) {
        const Buffer *b = &all->part[i].swaths;
        for (size_t j = 0; ok && j < b->len; j += sizeof(Swath)) {
            Swath w;
            memcpy(&w, b->data + j, sizeof w);
            Entry e = w.number < f->size ? entry(f, w.number) : (Entry){0};
            ok = e.kind == OFFSET && e.off == w.place && !e.gen;
        }
    }
    Tally sum = {0};
    for (int i = 0; i < pool_threads(f->pool); ++i) {
        const Tally *t = &all->slots[i].tally;
        sum.packed += t->packed;
        sum.places += t->places;
        for (int j = 0; j < 2; ++j) {
            Course *to = sum.way + j;
            const Course *from = t->way + j;
            to->nodes += from->nodes;
            to->sum += from->sum;
            if (from->id) to->id = from->id;
            for (int k = 0; k < KEYS; ++k)
                if (from->keys[k].count && (!to->keys[k].count || from->keys[k].count < to->keys[k].count))
                    to->keys[k] = from->keys[k];
        }
    }
    if (!ok || sum.packed != atomic_load(&roll.packed) || sum.places != atomic_load(&roll.places)) return false;
    const size_t *goal = all->crop.goal;
    uint64_t root = node_sign((size_t)f->count, (uint32_t)f->pages.id);
    int way = 0;
    while (way < 2 &&
           (*count <= goal[way] || sum.way[way].sum != root || sum.way[way].nodes != (size_t)f->count - goal[way] + 1))
        ++way;
    if (way == 2) return false;
    Course *c = sum.way + way;
    Node node = {0};
    const Obj *value[KEYS] = {&node.media, &node.crop, &node.rotate, &node.resources};
    Obj *to[KEYS] = {&found->media, &found->crop, &found->rotate, &found->resources};
    for (int k = 0; k < KEYS; ++k)
        if (c->keys[k].count) {
            if (!inspect(resolve(f, (Obj){.kind = REF, .id = (int)c->keys[k].id}), &node)) return false;
            *to[k] = *value[k];
        }
    *v = resolve(f, (Obj){.kind = REF, .id = (int)c->id});
    if (way) *number -= (int)(*count - goal[1]);
    *count = goal[way];
    return true;
}

static inline uint64_t link_word(const Spine *s, size_t i)
{ return atomic_load_explicit(s->link + i, memory_order_relaxed); }

// From the node with c pages follow verified links, at most down to stop.
// Note the last node that has each of the inherited keys.
typedef struct {
    size_t bottom, keys[KEYS];
} Reach;
static Reach follow(const Spine *s, int way, size_t c, size_t stop)
{
    Reach r = {0};
    for (; c > stop; --c) {
        uint64_t a = link_word(s, 2 * c), b = link_word(s, 2 * c + 1);
        uint64_t next = link_word(s, 2 * c - 2), id = next & ID_MASK;
        if (!(a & ID_MASK) || ((a ^ b) & ID_MASK) || !id || ((next ^ link_word(s, 2 * c - 1)) & ID_MASK) ||
            ((way ? a : b) >> 24 & ID_MASK) != id)
            break;
        uint64_t keys = next >> 48;
        for (int i = 0; keys && i < KEYS; ++i)
            if (keys >> i & 1) r.keys[i] = c - 1;
    }
    r.bottom = c;
    return r;
}

typedef struct {
    const Spine *s;
    Reach *part;
    size_t top, stop;
    int way;
} Descent;
static bool descend(void *context, int task, int slot)
{
    (void)slot;
    Descent *d = context;
    size_t c = d->top - (size_t)task * STRETCH;
    d->part[task] = follow(d->s, d->way, c, c - d->stop > STRETCH ? c - STRETCH : d->stop);
    return true;
}

// From node v with count pages, go down as far as verified links lead
// towards page number. Change them, and add to what the page inherits.
static bool spine_skip(File *f, Obj *v, int *number, size_t *count, Node *found)
{
    const Spine *s = f->spine;
    size_t top = *count;
    if (top < 2 || top > s->top || (link_word(s, 2 * top) & ID_MASK) != (uint64_t)v->id) return false;
    uint64_t next = link_word(s, 2 * top - 2) & ID_MASK;
    int way = next && (link_word(s, 2 * top) >> 24 & ID_MASK) == next;
    // The kid that leads down is the second one, after a page, or the first.
    size_t steps = way ? (size_t)*number - 1 : top - (size_t)*number;
    // A short way first. Only success is worth waking the other threads.
    size_t stop = top - steps, near = steps > FAR ? top - FAR : stop;
    Reach all = follow(s, way, top, near);
    if (all.bottom == near && near > stop) {
        int parts = (int)((near - stop + STRETCH - 1) / STRETCH);
        Descent d = {s, mem_zero((size_t)parts, sizeof *d.part), near, stop, way};
        if (d.part && parallel(f->pool, parts, descend, &d))
            for (int i = 0; i < parts; ++i) {
                const Reach *r = d.part + i;
                for (int k = 0; k < KEYS; ++k)
                    if (r->keys[k]) all.keys[k] = r->keys[k];
                all.bottom = r->bottom;
                if (r->bottom != (i + 1 < parts ? near - (size_t)(i + 1) * STRETCH : stop)) break;
            }
        mem_free(d.part);
    }
    if (all.bottom == top) return false;
    Node node;
    for (int k = 0; k < KEYS; ++k)
        if (all.keys[k]) {
            int id = (int)(link_word(s, 2 * all.keys[k]) & ID_MASK);
            if (!inspect(resolve(f, (Obj){.kind = REF, .id = id}), &node)) return false;
            if (k == 0) found->media = node.media;
            if (k == 1) found->crop = node.crop;
            if (k == 2) found->rotate = node.rotate;
            if (k == 3) found->resources = node.resources;
        }
    *v = resolve(f, (Obj){.kind = REF, .id = (int)(link_word(s, 2 * all.bottom) & ID_MASK)});
    *count = all.bottom;
    if (way) *number -= (int)(top - all.bottom);
    return true;
}
#endif

// The path from the root down, to notice when it comes back to a node.
typedef struct {
    int near[32];
    size_t n;
    uint64_t *seen;    // by number of the object
    uint64_t *passed;  // by count, those in chains passed over
    size_t bottom;     // all with more pages were passed over
    unsigned missed;
} Trail;
static bool first_visit(Trail *t, int id, size_t size)
{
    enum { NEAR = sizeof t->near / sizeof *t->near };
    if (t->n < NEAR) {
        for (size_t i = 0; i < t->n; ++i)
            if (t->near[i] == id) return false;
        t->near[t->n++] = id;
        return true;
    }
    if (!t->seen) {
        if (!(t->seen = mem_zero(size / 64 + 1, sizeof *t->seen))) return false;
        for (size_t i = 0; i < NEAR; ++i) t->seen[t->near[i] / 64] |= UINT64_C(1) << (t->near[i] % 64);
    }
    uint64_t bit = UINT64_C(1) << (id % 64);
    if (t->seen[id / 64] & bit) return false;
    t->seen[id / 64] |= bit;
    return true;
}

#ifndef EMIPDF_NO_SPINE
// All nodes passed over have records, each at its own count.
static bool pass_over(const File *f, Trail *t, size_t top, size_t bottom)
{
    if (!t->passed && !(t->passed = mem_zero(f->spine->top / 64 + 1, sizeof *t->passed))) return false;
    for (size_t c = bottom; c <= top;) {
        if (!(c % 64) && top - c >= 63) t->passed[c / 64] = ~UINT64_C(0), c += 64;
        else t->passed[c / 64] |= UINT64_C(1) << (c % 64), ++c;
    }
    return true;
}

static bool passed_over(const File *f, const Trail *t, int id, size_t count)
{
    return t->passed && count <= f->spine->top && t->passed[count / 64] >> (count % 64) & 1 &&
           (link_word(f->spine, 2 * count) & ID_MASK) == (uint64_t)id;
}
#endif

// Walk down to a page. found collects the keys that it inherits.
static bool walk_down(File *f, int number, Trail *t, size_t *bytes_left, Obj *page, Node *found)
{
    Obj v = f->pages;
    Node node;
    if (!inspect(v, &node)) return false;
    size_t budget = MAX_NODES;
#ifndef EMIPDF_NO_SPINE
    size_t pages = (size_t)f->count, depth = 0;
    bool passed = false;  // a page, in the last step
#endif
    for (;;) {
        if (!v.id || (size_t)v.id >= f->size || !first_visit(t, v.id, f->size)) return false;
        inherit(found, &node);
        if (name(node.type, "Page")) break;
        if (!name(node.type, "Pages")) return false;
#ifndef EMIPDF_NO_SPINE
        if (passed_over(f, t, v.id, pages) || (t->bottom && pages >= t->bottom)) return false;
        // Every level had one page, and there are many more to go.
        size_t far = passed ? (size_t)number - 1 : pages - (size_t)number;
        if (depth >= 4 && far > FAR && depth + pages == (size_t)f->count && f->harvests < 2 && !f->anew &&
            (!f->spine || pages <= f->spine->low || t->missed > FAR / 4) && entry(f, (size_t)v.id).kind == PACKED) {
            if (f->scouts && leap(f, &v, &number, &pages, found)) {
                size_t held;
                if (!inspect(v, &node) || !natural(node.count, MAX_XREF, &held) || held != pages) return false;
                inherit(found, &node);
                depth = (size_t)f->count - pages;
                t->bottom = pages;
                far = 0;
            } else {
                bool early = f->scouts != NULL;
                Spine *s = spine_grow(f, (size_t)f->count, f->harvests ? 1 : pages - far, f->harvests);
                f->harvests = s ? f->harvests + !early : 2;
                if (s) {
                    spine_drop(f->spine);
                    f->spine = s;
                    t->missed = 0;
                }
            }
        }
        if (f->spine && far) {
            size_t top = pages;
            if (spine_skip(f, &v, &number, &pages, found)) {
                if (!inspect(v, &node) || !pass_over(f, t, top, pages)) return false;
                inherit(found, &node);
                depth += top - pages;
            } else ++t->missed;
        }
        passed = false;
        ++depth;
#endif
        Obj kids = lookup(f, node.kids, bytes_left);
        if (kids.kind != ARRAY) return false;
        Lexer s = elements(kids);
        for (;;) {
            if (!budget--) return false;
            Obj ref = object(&s);
            if (ref.kind != REF) return false;
            Fork fork;
            Twig kind = glance(f, ref, bytes_left, &v, &node, &fork);
            size_t count = kind == FORK ? fork.count : 1;
            // Keys to hand down need the ordinary reader, and so does a page
            // that is wanted, not passed over.
            if (kind == OTHER || ((size_t)number <= count && (kind == LEAF || fork.keys))) {
                v = lookup(f, ref, bytes_left);
                if (!inspect(v, &node)) return false;
                if (!name(node.type, "Pages")) {
                    if (!name(node.type, "Page")) return false;
                    count = 1;
                } else if (!natural(lookup(f, node.count, bytes_left), MAX_XREF, &count)) return false;
                else if (!count) {
                    // A branch without pages is passed over if it is empty indeed.
                    Obj none = lookup(f, node.kids, bytes_left);
                    Lexer first = elements(none);
                    if (none.kind != ARRAY || token(&first).kind != END) return false;
                }
            }
#ifndef EMIPDF_NO_SPINE
            pages = count;
            passed |= count && (size_t)number > count;
#endif
            if ((size_t)number <= count) break;
            number -= (int)count;
        }
    }
    *page = v;
    return number == 1;
}

// The last page stays found. So a page can be looked for before it is drawn.
static bool find_page(File *f, int number)
{
    if (number < 1 || number > f->count) return false;
    if (f->found.number == number) return true;
    f->found.number = 0;
    f->found.keys = (Node){0};
    // A wide tree can revisit the same padded child or Count millions
    // of times without exceeding the node limit. Allow a full 512 MiB
    // of indirect reads, including large flat lists of distinct pages.
    f->found.left = MAX_NODES * 128u;
    Trail trail = {0};
#ifndef EMIPDF_NO_SPINE
    if (scouts_send(f, (size_t)number))
        for (Rows *r = f->rows; r; r = r->next) (void)rows_complete(r, f->pool, true);
#endif
    bool ok = walk_down(f, number, &trail, &f->found.left, &f->found.page, &f->found.keys);
#ifndef EMIPDF_NO_SPINE
    scouts_drop(f);
#endif
    mem_free(trail.seen);
    mem_free(trail.passed);
    if (ok) f->found.number = number;
    return ok;
}

// First with the rows left where they are. Whatever is out of the ordinary
// there gets a second, thorough reading of every row.
static File *open_either(Bytes data, const Anew *anew, Pool *pool, int *pages)
{
    bool hopeless = false;
    File *f = NULL;
#ifndef EMIPDF_NO_XREF_VIEW
    f = open_tables(data, pool, false, anew, &hopeless);
#endif
    if (!f && !hopeless) f = open_tables(data, pool, true, anew, &hopeless);
    if (!f) return NULL;
    *pages = f->count;
    return f;
}

File *file_open(Bytes data, Pool *pool, int *pages) { return open_either(data, NULL, pool, pages); }
File *file_open_anew(const Anew *copy, Pool *pool, int *pages)
{ return open_either(bytes(&copy->text), copy, pool, pages); }

void file_close(File *f)
{
    if (!f) return;
    if (recall_large.owner == f) recall_large = (Recall){0};
    if (f->spaces.at) f->spaces.drop(f->spaces.at);
    for (size_t i = 0; f->known.place && i <= f->known.mask; ++i) mem_free(f->known.place[i].is.at);
    for (size_t i = 0; f->names.place && i <= f->names.mask; ++i) names_drop(f->names.place[i].is.at);
    for (size_t i = 0; f->opened.place && i <= f->opened.mask; ++i) {
        Buffer *b = f->opened.place[i].is.at;
        if (b) discard(b);
        mem_free(b);
    }
    mem_free(f->opened.place);
    mem_free(f->ends.place);
    mem_free(f->lock);
    reset(&f->clear);
    discard(&f->scratch);
    mem_free(f->known.place);
    mem_free(f->names.place);
    mem_free(f->extents.place);
    mem_free(f->direct_fonts.place);
    mem_free(f->notes.place);
    mem_free(f->profiles.place);
    for (size_t i = 0; f->blobs && i <= f->blob_mask; ++i)
        if (f->blobs[i]) blob_drop(f->blobs[i]);
    while (f->rows) {
        Rows *r = f->rows;
        f->rows = r->next;
        mem_free(r->z);
        marks_drop(&r->marks);
        discard(&r->own);
        mem_free(r);
    }
#ifndef EMIPDF_NO_SPINE
    scouts_drop(f);
    spine_drop(f->spine);
#endif
    mem_free(f->blobs);
    mem_free(f->spans);
    mem_free(f->xref);
    pthread_mutex_destroy(&f->gate);
    mem_free(f);
}

bool file_page(File *f, int number, int side, Page *page, Frame *im)
{
    if (!find_page(f, number)) return false;
    Obj v = f->found.page;
    Node found = f->found.keys;
    size_t bytes_left = f->found.left;
    Obj group = get(f, v, "Group");
    if (group.kind && (!name(field(group, "S"), "Transparency") || word(get(f, group, "K"), "true"))) return false;
    // What is no box, no angle or no unit counts as missing, as in most viewers;
    // so does a CropBox beside the page. repair_frame() tells the library.
    Box box, clip;
    int media = page_box(f, found.media, &bytes_left, &box), crop = page_box(f, found.crop, &bytes_left, &clip);
    if (media < 0 || crop < 0) return false;
    if (!media) box = (Box){0, 0, 612, 792};
    if (crop && nonempty(intersect(box, clip))) box = intersect(box, clip);
    Obj r = lookup(f, found.rotate, &bytes_left), u = lookup(f, field(v, "UserUnit"), &bytes_left);
    if (r.kind == INVALID || u.kind == INVALID || u.num > 75000) return false;
    double unit = u.kind == NUMBER && u.num > 0 ? u.num : 1;
    bool turned = r.kind == NUMBER && fabs(r.num) <= 1e8 && !fmod(r.num, 90);
    int angle = turned ? ((int)r.num % 360 + 360) % 360 : 0;
    double w = (box.x1 - box.x0) * unit, h = (box.y1 - box.y0) * unit;
    if (angle % 180) {
        double t = w;
        w = h;
        h = t;
    }
    if (!dimensions(im, w, h, side)) return false;
    double x = side * unit / fmax(w, h), y = x;
    Matrix m;
    switch (angle) {
    case 90: m = (Matrix){0, y, x, 0, -x * box.y0, -y * box.x0}; break;
    case 180: m = (Matrix){-x, 0, 0, y, x * box.x1, -y * box.y0}; break;
    case 270: m = (Matrix){0, -y, -x, 0, x * box.y1, y * box.x1}; break;
    default: m = (Matrix){x, 0, 0, -y, -x * box.x0, y * box.y1}; break;
    }
    Obj contents = lookup(f, field(v, "Contents"), &bytes_left);
    f->found.ctm = m;
    f->found.box = box;
    f->found.side = side;
    *page = (Page){v, resolve(f, found.resources), contents, box, m, im->w, im->h};
    if (page->resources.kind && page->resources.kind != DICT) return false;
    // Contents is optional. Only null and a missing key mean no program.
    // lookup() distinguishes both from an unresolved reference (INVALID).
    if (word(page->contents, "null")) page->contents = (Obj){0};
    return matrix_ok(m) && (page->contents.kind == END || page->contents.kind == ARRAY || page->contents.kind == DICT);
}

int file_grid(const File *f, Matrix m, Matrix *user)
{
    Matrix p = f->found.ctm;
    if (!f->found.side || m.a != p.a || m.b != p.b || m.c != p.c || m.d != p.d || m.e != p.e || m.f != p.f) return 0;
    Box b = f->found.box;
    double span = fmax(b.x1 - b.x0, b.y1 - b.y0);
    // The device axes are a signed permutation of the page axes.
    double x = copysign(span, m.a ? m.a : m.b), y = copysign(span, m.d ? m.d : m.c);
    *user = (Matrix){m.a ? x : 0, m.c ? y : 0, m.b ? x : 0, m.d ? y : 0, x < 0 ? b.x1 : b.x0, y < 0 ? b.y1 : b.y0};
    return f->found.side;
}
