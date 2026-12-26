// SPDX-License-Identifier: AGPL-3.0-or-later
#include "flate.h"
#include <pthread.h>
#include <string.h>
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#include <immintrin.h>
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#include <arm_neon.h>
#endif

// Two-level L1d-resident Huffman tables plus a combined 11-bit 64-bit fast table.
// Fast entry (uint64_t v):
//   Bit 63 clear ((int64_t)v >= 0): FUSED match length + distance code (nlit == 0, zero masks!).
//     bits 0..7: total bits (code + extra, <= 24), bits 8..15: match length (3..255),
//     bits 16..31: dist_base (uint16_t), bits 32..39: dist_extra_shift (uint8_t),
//     bits 48..60: dist_extra_mask (v >> 48 directly, zero masking!).
//   Bit 63 set ((int64_t)v < 0):
//     v == F_SLOW: slow path (long code, EOB, invalid, or len >= 256).
//     otherwise:
//       bits 0..7: bits to consume (<= 11), bits 8..15: match length (0 or 3..255),
//       bits 16..17: nlit (0..3), bits 32..39: lit0, bits 40..47: lit1, bits 48..55: lit2.
enum {
    LIT_BITS = 11,
    LIT_SIZE = 1u << LIT_BITS,
    LIT_MASK = LIT_SIZE - 1,
    LIT_ROOM = 2560,
    DIST_BITS = 9,
    DIST_SIZE = 1u << DIST_BITS,
    DIST_MASK = DIST_SIZE - 1,
    DIST_ROOM = 2048,
    E_LIT = 0x80000000u,
    E_SUB = 0x40000000u,
    E_END = 0x20000000u,
    E_BAD = 0x10000000u,
    E_SPEC = E_SUB | E_END | E_BAD,
    D_SPEC = 0x80000000u,
    D_SUB = 0x40000000u,
    HISTORY = 32768,
    OUT_MARGIN = 864,
    LENS_ROOM = 320 + 16  // code lengths are written 16 at a time
};
#define F_NOT_FUSED (1ULL << 63)
#define F_SLOW (1ULL << 63)

// Entry of the wide table (uint32_t), one whole token:
//     bits 0..5: bits to consume (<= WIDE_USED), bits 25..31: length;
//     a match: bits 8..13: bits of the codes alone, bits 16..24: distance symbol;
//     one or two literals: bits 8..15 and 16..23 the literals, bit 24 set.
// 0: any other token.
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#define WIDE
enum { WIDE_BITS = 13, WIDE_SIZE = 1u << WIDE_BITS, WIDE_MASK = WIDE_SIZE - 1, WIDE_USED = 25 };
// Binary data has short matches only, up to 16 bytes, text some more literals and
// matches up to 30.
typedef enum { NARROW, BINARY, TEXT } Width;
#endif

// The symbols of an alphabet by the length of their code, and in each length
// by their number: the order of the codes. rev is the code, first bit lowest.
// Those of length l stand at from[l] up to from[l+1].
typedef struct {
    uint16_t sym[288 + 32], rev[288 + 32], from[17];
} Codes;

typedef struct {
    uint32_t lit[LIT_SIZE + LIT_ROOM];
    uint32_t dist[DIST_SIZE + DIST_ROOM];
    uint64_t fast[LIT_SIZE];
    Byte len_lens[LENS_ROOM];
    unsigned nlit, ndist;
    uint32_t low;
    Codes lit_codes, dist_codes;
#ifdef WIDE
    Width width;
    // Behind the entries is room to copy 32 bytes out of the last one as well.
    _Alignas(64) uint32_t wide[WIDE_SIZE + 8];
#endif
} Decoder;

typedef struct {
    const Byte *data;
    size_t bit, end;
} Bits;

static inline uint64_t load64_le(const Byte *p)
{
    uint64_t word;
    memcpy(&word, p, 8);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    word = __builtin_bswap64(word);
#endif
    return word;
}

static inline uint64_t look(const Bits *b)
{
    size_t i = b->bit >> 3;
    uint64_t word = 0;
    size_t n = (b->end + 7) >> 3;
    if (i + 8 <= n) word = load64_le(b->data + i);
    else
        for (size_t j = i; j < n; ++j) word |= (uint64_t)b->data[j] << (8 * (j - i));
    return word >> (b->bit & 7);
}

static inline unsigned pull(Bits *b, unsigned n)
{
    unsigned v = (unsigned)look(b) & ((1u << n) - 1);
    b->bit += n;
    return v;
}

static inline unsigned reverse(unsigned v)
{
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    unsigned r;
    __asm__("rbit %w0, %w1" : "=r"(r) : "r"(v));
    return r >> 16;
#else
    v = (v & 0x5555u) << 1 | (v >> 1 & 0x5555u);
    v = (v & 0x3333u) << 2 | (v >> 2 & 0x3333u);
    v = (v & 0x0f0fu) << 4 | (v >> 4 & 0x0f0fu);
    return (v << 8 & 0xffffu) | (v >> 8);
#endif
}

static const uint16_t length_base[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                         31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
static const Byte length_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                      2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const uint16_t dist_base[30] = {1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
                                       33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
                                       1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
static const Byte dist_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                    6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

// Sort the symbols of a code. What is left of the code space: 0 for a complete
// code, less if there are too many symbols.
static int sort_codes(Codes *c, const Byte *len, int n)
{
    // Neighbours often have the same length. Counting them in turns does not
    // wait for the count before.
    int count[16], some[4][16] = {{0}}, left = 1, k4 = 0;
    unsigned at[16], code = 0, total = 0;
    for (; k4 + 4 <= n; k4 += 4) {
        ++some[0][len[k4]];
        ++some[1][len[k4 + 1]];
        ++some[2][len[k4 + 2]];
        ++some[3][len[k4 + 3]];
    }
    for (; k4 < n; ++k4) ++some[0][len[k4]];
    for (int l = 0; l < 16; ++l) count[l] = some[0][l] + some[1][l] + some[2][l] + some[3][l];
    for (int l = 1; l <= 15; ++l) {
        left = left * 2 - count[l];
        if (left < 0) return left;
        c->from[l] = (uint16_t)total;
        at[l] = total;
        total += (unsigned)count[l];
    }
    c->from[16] = (uint16_t)total;
    for (int i = 0; i < n; ++i)
        if (len[i]) c->sym[at[len[i]]++] = (uint16_t)i;
    for (int l = 1; l <= 15; ++l) {
        for (unsigned k = c->from[l]; k < c->from[l + 1]; ++k) c->rev[k] = (uint16_t)(reverse(code++) >> (16 - l));
        code <<= 1;
    }
    return left;
}

// A code of l bits stands at every index that ends in it. Entering the codes
// by length and doubling the table in between writes each only once.
static bool build_table(uint32_t *t, unsigned tbits, unsigned room, Codes *c, const Byte *len, int n, bool is_dist)
{
    int left = sort_codes(c, len, n);
    if (left < 0) return false;
    const uint32_t bad = is_dist ? D_SPEC : E_BAD, size = 1u << tbits;
    const unsigned total = c->from[16];
    if (!total && !is_dist) return false;
    // One code of one bit is the only incomplete code allowed.
    if (left > 0 && total && (total != 1 || c->from[2] != 1)) return false;
    unsigned maxlen = 15, used = 0, last = size;
    while (maxlen && c->from[maxlen] == total) --maxlen;
    const unsigned subbits = maxlen > tbits ? maxlen - tbits : 0;
    t[0] = bad;
    for (unsigned l = 1; l <= maxlen || l <= tbits; ++l) {
        if (l <= tbits) memcpy(t + (1u << (l - 1)), t, sizeof *t << (l - 1));
        for (unsigned k = c->from[l]; k < c->from[l + 1]; ++k) {
            const unsigned i = c->sym[k], r = c->rev[k];
            uint32_t e;
            if (is_dist) {
                if (i >= 30) e = bad;
                else e = ((uint32_t)dist_base[i] << 16) | (l << 8) | (l + dist_extra[i]);
            } else if (i < 256) e = E_LIT | ((uint32_t)i << 16) | l;
            else if (i == 256) e = E_END | l;
            else if (i > 285) e = E_BAD;
            else e = ((uint32_t)length_base[i - 257] << 16) | (l << 8) | (l + length_extra[i - 257]);
            if (l <= tbits) {
                t[r] = e;
                continue;
            }
            // Codes with the same first bits follow each other.
            const unsigned p = r & (size - 1);
            if (p != last) {
                if (used + (1u << subbits) > room) return false;
                t[p] = (is_dist ? (D_SPEC | D_SUB) : E_SUB) | (used << 16) | (subbits << 8);
                used += 1u << subbits;
                last = p;
            }
            uint32_t *sub = t + size + used - (1u << subbits);
            for (unsigned j = r >> tbits; j < (1u << subbits); j += 1u << (l - tbits)) sub[j] = e;
        }
    }
    return true;
}

#ifndef EMIPDF_SCALAR
// Build the combined fast table directly from canonical code lengths so
// repeated prefixes are filled with simple stride loops instead of recomputing
// per-slot bitfields across all 2048 entries.
static void combine_fast(Decoder *dec, bool full)
{
    static const uint64_t masks[16] = {0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767};
    uint64_t *const fast = dec->fast;
    const uint32_t *const lit = dec->lit;
    const Byte *const lens = dec->len_lens;
    const unsigned nl = dec->nlit, nd = dec->ndist;
    const uint32_t lim = full ? 256u : 128u;
    for (uint32_t i = 0; i < LIT_SIZE; ++i) fast[i] = F_SLOW;

    // Collect short distance codes (< LIT_BITS) in canonical order.
    typedef struct {
        uint16_t rev;
        uint8_t bits, extra;
        uint16_t base;
    } ShortDist;
    ShortDist sd[30];
    int nsd = 0;
    {
        int count[16] = {0};
        for (unsigned i = 0; i < nd; ++i) ++count[lens[nl + i]];
        uint32_t next[16], code = 0;
        for (int l = 1; l <= 15; ++l) {
            next[l] = code;
            code = (code + (uint32_t)count[l]) << 1;
        }
        unsigned dlim = nd < 30 ? nd : 30;
        for (unsigned i = 0; i < dlim; ++i) {
            unsigned l = lens[nl + i];
            if (!l) continue;
            uint32_t rev = reverse(next[l]++) >> (16 - l);
            if (l < LIT_BITS) sd[nsd++] = (ShortDist){(uint16_t)rev, (uint8_t)l, dist_extra[i], dist_base[i]};
        }
    }

    // Pass 1: emit length codes (257..285) directly, fusing with all fitting distance codes.
    {
        int count[16] = {0};
        for (unsigned i = 0; i < nl; ++i) ++count[lens[i]];
        uint32_t next[16], code = 0;
        for (int l = 1; l <= 15; ++l) {
            next[l] = code;
            code = (code + (uint32_t)count[l]) << 1;
        }
        for (unsigned i = 0; i < 257 && i < nl; ++i)
            if (lens[i]) ++next[lens[i]];
        unsigned llim = nl < 286 ? nl : 286;
        for (unsigned i = 257; i < llim; ++i) {
            unsigned l = lens[i];
            if (!l) continue;
            uint32_t rev = reverse(next[l]++) >> (16 - l);
            unsigned s = i - 257, ex = length_extra[s], all = l + ex;
            if (all > LIT_BITS) continue;
            unsigned base = length_base[s], ne = 1u << ex;
            uint32_t step_all = 1u << all;
            for (unsigned e = 0; e < ne; ++e) {
                unsigned len = base + e;
                if (len >= 256) continue;
                uint32_t pat0 = rev | (e << l);
                uint64_t unfused = F_NOT_FUSED | (uint64_t)all | ((uint64_t)len << 8);
                for (uint32_t k = pat0; k < LIT_SIZE; k += step_all) fast[k] = unfused;
                uint64_t lbits = (uint64_t)len << 8;
                for (int j = 0; j < nsd; ++j) {
                    unsigned dshift = all + sd[j].bits;
                    if (dshift > LIT_BITS) continue;
                    uint64_t fused = lbits | (uint64_t)(dshift + sd[j].extra) | ((uint64_t)sd[j].base << 16) |
                                     ((uint64_t)dshift << 32) | (masks[sd[j].extra] << 48);
                    uint32_t step = 1u << dshift;
                    for (uint32_t k = pat0 | ((uint32_t)sd[j].rev << all); k < LIT_SIZE; k += step) fast[k] = fused;
                }
            }
        }
    }

    // Pass 2: combine 1..3 literals or 1..2 literals + unfused match length.
    for (uint32_t i = LIT_SIZE; i-- > 0;) {
        uint32_t e = lit[i];
        if (!(e & E_LIT)) continue;
        uint32_t c = (e >> 16) & 0x1FF;
        if (c >= lim) continue;
        uint32_t l = e & 0xFF, rest = i >> l, room = LIT_BITS - l, f = lit[rest];
        if ((f & E_LIT) && ((f >> 16) & 0x1FF) < lim && (f & 0xFF) <= room) {
            uint32_t l2 = f & 0xFF, c2 = (f >> 16) & 0xFF;
            uint32_t r2 = rest >> l2, room2 = room - l2, f3 = lit[r2];
            uint64_t two = F_NOT_FUSED | ((uint64_t)c << 32) | ((uint64_t)c2 << 40);
            if ((f3 & E_LIT) && ((f3 >> 16) & 0x1FF) < lim && (f3 & 0xFF) <= room2) {
                uint32_t l3 = f3 & 0xFF, c3 = (f3 >> 16) & 0xFF;
                fast[i] = two | (uint64_t)(l + l2 + l3) | (3ULL << 16) | ((uint64_t)c3 << 48);
            } else if (!(f3 & (E_LIT | E_SPEC))) {
                uint32_t all = f3 & 0xFF, code = (f3 >> 8) & 0xFF;
                if (all <= room2) {
                    uint32_t len = ((f3 >> 16) & 0x1FF) + ((r2 & (uint32_t)masks[all]) >> code);
                    if (len < 256) {
                        fast[i] = two | (uint64_t)(l + l2 + all) | (2ULL << 16) | ((uint64_t)len << 8);
                        continue;
                    }
                }
                fast[i] = two | (uint64_t)(l + l2) | (2ULL << 16);
            } else {
                fast[i] = two | (uint64_t)(l + l2) | (2ULL << 16);
            }
        } else {
            uint64_t g = fast[rest];
            if (g != F_SLOW && (int64_t)g < 0 && l + (g & 0xFF) <= LIT_BITS) {
                fast[i] = F_NOT_FUSED | (uint64_t)(l + (g & 0xFF)) | (1ULL << 16) | (g & 0xFF00ULL) |
                          ((uint64_t)c << 32);
            } else {
                fast[i] = F_NOT_FUSED | (uint64_t)l | (1ULL << 16) | ((uint64_t)c << 32);
            }
        }
    }
}
#endif

// The table for the loops below. If it does not hold enough of the tokens the
// block is better off with the fast table: false.
#ifdef WIDE
static bool enter_tokens(uint32_t *t, const Codes *lc, const Codes *dc, bool full, Width *width)
{
    const unsigned lim = full ? 256 : 128;
    // How often each kind occurs can be told from the lengths of the codes.
    uint16_t last_lit[WIDE_BITS + 1], first_len[WIDE_BITS + 1];
    unsigned literals = 0, middle = 0;
    for (unsigned l = 1; l <= WIDE_BITS; ++l) {
        unsigned k = lc->from[l], end = lc->from[l + 1];
        while (k < end && lc->sym[k] < lim) ++k;
        last_lit[l] = (uint16_t)k;
        literals += (k - lc->from[l]) << (WIDE_BITS - l);
        while (k < end && lc->sym[k] <= 256) ++k;
        first_len[l] = (uint16_t)k;
        while (end > k && lc->sym[end - 1] >= 257 + 15) --end;
        for (; end > k && lc->sym[end - 1] >= 257 + 11; --end) middle += 1u << (WIDE_BITS - l);
    }
    if (*width == NARROW) *width = literals <= WIDE_SIZE / 4 && middle <= WIDE_SIZE / 32 ? BINARY : TEXT;
    const unsigned longest = *width == BINARY ? 11 : 15;  // the first length symbol too long
    // Length codes with every value of their extra bits, by their bits in all.
    struct {
        uint32_t entry;
        uint16_t rev;
    } length[WIDE_BITS][32];
    int lengths[WIDE_BITS] = {0};
    uint32_t entry[32];
    unsigned held = literals;
    for (unsigned l = 1; l < WIDE_BITS; ++l) {
        for (unsigned k = first_len[l]; k < lc->from[l + 1]; ++k) {
            const unsigned s = lc->sym[k] - 257u;
            if (s >= longest) break;
            const unsigned all = l + length_extra[s];
            if (all >= WIDE_BITS) continue;
            for (unsigned e = 0; e < 1u << length_extra[s]; ++e) {
                int at = lengths[all]++;
                length[all][at].rev = (uint16_t)(lc->rev[k] | e << l);
                length[all][at].entry = all | all << 8 | (length_base[s] + e) << 25;
            }
        }
        for (unsigned k = dc->from[l]; k < dc->from[l + 1] && dc->sym[k] < 30; ++k)
            entry[k] = (l + dist_extra[dc->sym[k]]) | l << 8 | (uint32_t)dc->sym[k] << 16;
    }
    t[0] = 0;
    for (unsigned n = 1; n <= WIDE_BITS; ++n) {
        memcpy(t + (1u << (n - 1)), t, sizeof *t << (n - 1));
        for (unsigned k = lc->from[n]; k < last_lit[n]; ++k)
            t[lc->rev[k]] = n | (uint32_t)lc->sym[k] << 8 | 1u << 24 | 1u << 25;
        for (unsigned a = 1; a < n; ++a) {
            const unsigned l = n - a;
            for (unsigned i = lc->from[a]; i < last_lit[a]; ++i) {
                const uint32_t e = n | (uint32_t)lc->sym[i] << 8 | 1u << 24 | 2u << 25, r = lc->rev[i];
                for (unsigned k = lc->from[l]; k < last_lit[l]; ++k)
                    t[r | (uint32_t)lc->rev[k] << a] = e | (uint32_t)lc->sym[k] << 16;
            }
            for (int i = 0; i < lengths[a]; ++i) {
                const uint32_t e = length[a][i].entry, r = length[a][i].rev;
                for (unsigned k = dc->from[l]; k < dc->from[l + 1] && dc->sym[k] < 30; ++k) {
                    if (n + dist_extra[dc->sym[k]] > WIDE_USED) break;
                    t[r | (uint32_t)dc->rev[k] << a] = e + entry[k];
                    held += 1u << (WIDE_BITS - n);
                }
            }
        }
    }
    return held >= WIDE_SIZE - WIDE_SIZE / 16;
}
#endif

#ifndef EMIPDF_SCALAR
static bool widen(Decoder *dec, bool full)
{
#ifdef WIDE
    dec->width = NARROW;  // to be chosen
    return enter_tokens(dec->wide, &dec->lit_codes, &dec->dist_codes, full, &dec->width);
#else
    (void)dec;
    (void)full;
    return false;
#endif
}
#endif

// The table the block will be read with. The wide one can only be used behind
// as much output as a distance can reach back.
static void prepare(Decoder *dec, bool full, bool history)
{
#ifndef EMIPDF_SCALAR
    bool wide = history && widen(dec, full);
    if (!wide) combine_fast(dec, full);
#ifdef WIDE
    if (!wide) dec->width = NARROW;
#endif
#else
    (void)dec;
    (void)full;
    (void)history;
#endif
}

static bool read_dynamic_lens(Bits *b, Byte *lens, unsigned *nl_out, unsigned *nd_out)
{
    static const Byte order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    if (b->bit + 14 > b->end) return false;
    unsigned nl = pull(b, 5) + 257;
    unsigned nd = pull(b, 5) + 1;
    unsigned nc = pull(b, 4) + 4;
    if (nl > 286 || nd > 32) return false;
    Byte cl[19] = {0};
    for (unsigned i = 0; i < nc; ++i) cl[order[i]] = (Byte)pull(b, 3);
    int count[8] = {0}, maxlen = 0;
    for (int i = 0; i < 19; ++i) {
        ++count[cl[i]];
        if (cl[i] > maxlen) maxlen = cl[i];
    }
    if (!maxlen) return false;
    int left = 1;
    for (int l = 1; l < 8; ++l) {
        left = left * 2 - count[l];
        if (left < 0) return false;
    }
    if (left > 0 && !(maxlen == 1 && count[1] == 1)) return false;
    // Every entry is a run: bits 0..3 of the code and its count together, 4..7
    // of the code, 8..15 the mask of the count's bits, 16..23 the count without them, 24..27 the length
    // that is repeated, or bit 28: the one before. 0: no code.
    uint32_t cltab[128] = {0};
    uint32_t next[8], code = 0;
    for (int l = 1; l < 8; ++l) {
        next[l] = code;
        code = (code + (uint32_t)count[l]) << 1;
    }
    for (unsigned i = 0; i < 19; ++i) {
        const uint32_t l = cl[i];
        if (!l) continue;
        const uint32_t c = reverse(next[l]++) >> (16 - l);
        const uint32_t e = i < 16    ? l | l << 4 | 1u << 16 | i << 24
                           : i == 16 ? (l + 2) | l << 4 | 3u << 8 | 3u << 16 | 1u << 28
                           : i == 17 ? (l + 3) | l << 4 | 7u << 8 | 3u << 16
                                     : (l + 7) | l << 4 | 127u << 8 | 11u << 16;
        for (uint32_t k = c; k < 128; k += 1u << l) cltab[k] = e;
    }
    const unsigned total = nl + nd;
    unsigned i = 0;
    uint32_t before = 16;  // no length yet
    uint64_t w = 0;
    size_t bit = b->bit, byte = bit >> 3;
    const size_t bytes = (b->end + 7) >> 3;
    // Four runs of up to 14 bits fit into what is left of a word.
    for (unsigned turn = 0; i < total; ++turn) {
        if (!(turn & 3)) {
            if (bit >= b->end) return false;
            byte = bit >> 3;
            if (byte + 8 <= bytes) w = load64_le(b->data + byte) >> (bit & 7);
            else w = look(&(Bits){b->data, bit, b->end});
        }
        const uint32_t e = cltab[w & 127];
        if (!e) return false;
        const unsigned run = (e >> 16 & 255) + ((unsigned)(w >> (e >> 4 & 15)) & (e >> 8 & 255));
        const uint32_t v = e >> 28 ? before : e >> 24;
        if (v > 15 || run > total - i) return false;
        const uint64_t v8 = v * 0x0101010101010101ull;
        memcpy(lens + i, &v8, 8);
        memcpy(lens + i + 8, &v8, 8);
        if (__builtin_expect(run > 16, 0)) memset(lens + i + 16, 0, run - 16);
        i += run;
        before = v;
        w >>= e & 15;
        bit += e & 15;
    }
    b->bit = bit;
    if (!lens[256] || b->bit > b->end) return false;
    *nl_out = nl;
    *nd_out = nd;
    return true;
}

static bool valid_dynamic(Bits *b)
{
    Byte lens[LENS_ROOM];
    unsigned nl, nd;
    if (!read_dynamic_lens(b, lens, &nl, &nd)) return false;
    int count[16] = {0}, maxlen = 0;
    for (unsigned i = 0; i < nl; ++i) {
        ++count[lens[i]];
        if (lens[i] > maxlen) maxlen = lens[i];
    }
    int left = 1;
    for (int l = 1; l <= 15; ++l) {
        left = left * 2 - count[l];
        if (left < 0) return false;
    }
    if (left > 0 && !(maxlen == 1 && count[1] == 1)) return false;
    memset(count, 0, sizeof count);
    maxlen = 0;
    for (unsigned i = 0; i < nd; ++i) {
        Byte v = lens[nl + i];
        ++count[v];
        if (v > maxlen) maxlen = v;
    }
    if (!maxlen) return true;
    left = 1;
    for (int l = 1; l <= 15; ++l) {
        left = left * 2 - count[l];
        if (left < 0) return false;
    }
    return left == 0 || (maxlen == 1 && count[1] == 1);
}

static Decoder fixed_dec;
static pthread_once_t fixed_dec_once = PTHREAD_ONCE_INIT;

static void init_fixed_dec(void)
{
    Byte *lens = fixed_dec.len_lens;
    memset(lens, 8, 144);
    memset(lens + 144, 9, 112);
    memset(lens + 256, 7, 24);
    memset(lens + 280, 8, 8);
    memset(lens + 288, 5, 32);
    fixed_dec.nlit = 288;
    fixed_dec.ndist = 32;
    fixed_dec.low = 0xFFFFFFFFu;
    build_table(fixed_dec.lit, LIT_BITS, LIT_ROOM, &fixed_dec.lit_codes, lens, 288, false);
    build_table(fixed_dec.dist, DIST_BITS, DIST_ROOM, &fixed_dec.dist_codes, lens + 288, 32, true);
#ifndef EMIPDF_SCALAR
    combine_fast(&fixed_dec, true);
#endif
}

static bool read_tables(Bits *b, unsigned kind, Decoder *dec)
{
    Byte *lens = dec->len_lens;
    unsigned nl = 288, nd = 32;
    if (kind == 1) {
        memset(lens, 8, 144);
        memset(lens + 144, 9, 112);
        memset(lens + 256, 7, 24);
        memset(lens + 280, 8, 8);
        memset(lens + 288, 5, 32);
    } else if (!read_dynamic_lens(b, lens, &nl, &nd)) return false;
    dec->nlit = nl;
    dec->ndist = nd;
    dec->low = 0;
    for (unsigned i = 0; i < 32; ++i)
        if (lens[i]) dec->low |= 1u << i;
    return build_table(dec->lit, LIT_BITS, LIT_ROOM, &dec->lit_codes, lens, (int)nl, false) &&
           build_table(dec->dist, DIST_BITS, DIST_ROOM, &dec->dist_codes, lens + nl, (int)nd, true);
}

// When emitting compacted chunks the same vectors resolve dictionary
// references, store the decoded data and update the Adler sums.
static inline uint32_t sum_bytes(uint32_t initial, const Byte *p, size_t len, Byte *out, const Byte *table)
{
    uint32_t a = initial & 65535, b = initial >> 16;
    while (len) {
        size_t n = len > 4096 ? 4096 : len;
        len -= n;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
        // Each 64-byte row contributes its weighted sum to b, plus the
        // sum of all earlier rows times 64. The largest adjacent weighted
        // pair is 255*(64+63), small enough for a signed halfword.
        if (n >= 128) {
            const __m256i hi = _mm256_setr_epi8(64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47,
                                                46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33);
            const __m256i lo = _mm256_sub_epi8(hi, _mm256_set1_epi8(32));
            const __m256i zero = _mm256_setzero_si256(), ones = _mm256_set1_epi16(1);
            __m256i lut = table ? _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)table)) : zero;
            __m256i sum = zero, weight = zero, prefix = zero;
            b += a * (unsigned)(n & ~(size_t)63);
            do {
                __m256i x = _mm256_loadu_si256((const __m256i *)p);
                __m256i y = _mm256_loadu_si256((const __m256i *)(p + 32));
                if (out) {
                    if (table) {
                        __m256i bias = _mm256_set1_epi8(-128);
                        __m256i u = _mm256_shuffle_epi8(lut, _mm256_xor_si256(bias, x));
                        __m256i v = _mm256_shuffle_epi8(lut, _mm256_xor_si256(bias, y));
                        x = _mm256_blendv_epi8(x, u, x);
                        y = _mm256_blendv_epi8(y, v, y);
                    }
                    _mm256_storeu_si256((__m256i *)out, x);
                    _mm256_storeu_si256((__m256i *)(out + 32), y);
                    out += 64;
                }
                prefix = _mm256_add_epi32(prefix, sum);
                __m256i xy = _mm256_add_epi32(_mm256_sad_epu8(x, zero), _mm256_sad_epu8(y, zero));
                sum = _mm256_add_epi32(sum, xy);
                __m256i u = _mm256_madd_epi16(_mm256_maddubs_epi16(x, hi), ones);
                __m256i v = _mm256_madd_epi16(_mm256_maddubs_epi16(y, lo), ones);
                weight = _mm256_add_epi32(weight, _mm256_add_epi32(u, v));
                p += 64;
                n -= 64;
            } while (n >= 64);
            weight = _mm256_add_epi32(weight, _mm256_slli_epi32(prefix, 6));
            uint32_t av[8], bv[8];
            _mm256_storeu_si256((__m256i *)av, sum);
            _mm256_storeu_si256((__m256i *)bv, weight);
            for (int i = 0; i < 8; ++i) {
                a += av[i];
                b += bv[i];
            }
        }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(EMIPDF_SCALAR)
        // ARM's byte dot products compute both sums directly. Independent
        // accumulators avoid a serial dependency across each group of four.
        if (n >= 128) {
            static const uint8_t high[16] = {64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49};
            uint8x16_t w = vld1q_u8(high), ones = vdupq_n_u8(1);
            uint8x16_t lut = table ? vld1q_u8(table) : vdupq_n_u8(0);
            uint32x4_t sum[4], weight[4], prefix = vdupq_n_u32(0);
            for (int i = 0; i < 4; ++i) sum[i] = weight[i] = prefix;
            b += a * (unsigned)(n & ~(size_t)63);
            do {
                uint32x4_t s = vaddq_u32(vaddq_u32(sum[0], sum[1]), vaddq_u32(sum[2], sum[3]));
                prefix = vaddq_u32(prefix, s);
                for (int i = 0; i < 4; ++i) {
                    uint8x16_t x = vld1q_u8(p + i * 16);
                    if (out) {
                        if (table) x = vqtbx1q_u8(x, lut, vsubq_u8(x, vdupq_n_u8(128)));
                        vst1q_u8(out, x);
                        out += 16;
                    }
                    sum[i] = vdotq_u32(sum[i], x, ones);
                    weight[i] = vdotq_u32(weight[i], x, vsubq_u8(w, vdupq_n_u8(16 * i)));
                }
                n -= 64;
                p += 64;
            } while (n >= 64);
            b += vaddvq_u32(prefix) << 6;
            for (int i = 0; i < 4; ++i) {
                a += vaddvq_u32(sum[i]);
                b += vaddvq_u32(weight[i]);
            }
        }
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(EMIPDF_SCALAR)
        // Sum sixteen independent columns. Each lane holds at most 256
        // bytes, so 16 bits suffice. Accumulating each column's prefixes
        // supplies the coarse multiple of 16 in the second Adler sum.
        typedef Byte U8 __attribute__((vector_size(8)));
        typedef uint16_t U16 __attribute__((vector_size(16)));
        typedef uint32_t U32 __attribute__((vector_size(32)));
        if (!table && n >= 128) {
            U16 lo = {0}, hi = {0};
            U32 prefixes = {0};
            size_t bulk = n & ~(size_t)15;
            if (out) {
                memmove(out, p, bulk);
                out += bulk;
            }  // forward in the same memory: see join
            b += a * (unsigned)bulk;
            while (n >= 16) {
                U8 x, y;
                memcpy(&x, p, 8);
                memcpy(&y, p + 8, 8);
                prefixes += __builtin_convertvector(lo, U32) + __builtin_convertvector(hi, U32);
                lo += __builtin_convertvector(x, U16);
                hi += __builtin_convertvector(y, U16);
                p += 16;
                n -= 16;
            }
            for (unsigned j = 0; j < 8; ++j) {
                a += lo[j] + hi[j];
                b += 16 * prefixes[j] + (16 - j) * lo[j] + (8 - j) * hi[j];
            }
        }
#endif
        while (n--) {
            unsigned v = *p++;
            if (out) {
                if (table && v >= 128) v = table[v - 128];
                *out++ = (Byte)v;
            }
            a += v;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    return a | (b << 16);
}

static uint32_t checksum(uint32_t initial, const Byte *p, size_t len) { return sum_bytes(initial, p, len, NULL, NULL); }

typedef struct {
    Buffer *buf;
    size_t limit, sent;
    Sink sink;
    Keeper keep;  // or this one, who takes the memory too
    void *ctx;
    uint32_t adler;
} Output;

static inline bool in_chunks(const Output *o) { return o->sink || o->keep; }

static bool emit(Output *o, bool last)
{
    Buffer *v = o->buf;
    size_t n = v->len;
    if (!last) {
        if (!in_chunks(o) || n < (1u << 20)) return true;
        n -= HISTORY;
    }
    if (!n) return true;
    o->adler = checksum(o->adler, v->data, n);
    if (o->keep) {
        // Go on in other memory, behind a copy of the window.
        Byte window[HISTORY];
        const size_t rest = v->len - n;
        memcpy(window, v->data + n, rest);
        if (!o->keep(o->ctx, (Bytes){v->data, n}, v)) return false;
        o->sent += n;
        v->len = 0;
        const size_t left = o->limit - o->sent, chunk = (1u << 20) + OUT_MARGIN;
        return last || (reserve(v, left < chunk ? left : chunk, left) && append(v, window, rest, left));
    }
    if (!o->sink) return true;
    if (!o->sink(o->ctx, (Bytes){v->data, n})) return false;
    o->sent += n;
    v->len -= n;
    if (v->len) memmove(v->data, v->data + n, v->len);
    return true;
}

static inline bool room(Output *o, size_t n)
{
    Buffer *v = o->buf;
    if (in_chunks(o) && v->len >= (1u << 20) && !emit(o, false)) return false;
    return n <= o->limit - o->sent - v->len && reserve(v, v->len + n, o->limit - o->sent);
}

static inline void repeat_bytes(Byte *dst, size_t distance, unsigned n)
{
    const Byte *src = dst - distance;
    if (distance >= n) {
        memcpy(dst, src, n);
    } else if (distance == 1) memset(dst, *src, n);
    else {
        size_t done = distance;
        memcpy(dst, src, done);
        while (done < n) {
            size_t k = n - done < done ? n - done : done;
            memcpy(dst + done, dst, k);
            done += k;
        }
    }
}

#ifndef EMIPDF_SCALAR
static __attribute__((noinline)) void copy_overlap8(Byte *at, size_t dist, uint32_t len)
{
    const Byte *src = at - dist;
    if (dist == 1) {
        uint64_t rep = (uint64_t)src[0] * 0x0101010101010101ULL;
        memcpy(at, &rep, 8);
        if (len > 8) {
            Byte *q = at + 8, *stop = at + len;
            do {
                memcpy(q, &rep, 8);
                q += 8;
            } while (q < stop);
        }
    } else if (dist == 3) {
        Byte a0 = src[0], a1 = src[1], a2 = src[2];
        at[0] = a0;
        at[1] = a1;
        at[2] = a2;
        at[3] = a0;
        at[4] = a1;
        at[5] = a2;
        at[6] = a0;
        at[7] = a1;
        at[8] = a2;
        if (len > 9) {
            Byte *q = at + 9, *stop = at + len;
            do {
                memcpy(q, at, 9);
                q += 9;
            } while (q < stop);
        }
    } else if (dist >= 8) {
        memcpy(at, src, 8);
        Byte *q = at + 8, *stop = at + len;
        const Byte *sp = src + 8;
        do {
            memcpy(q, sp, 8);
            q += 8;
            sp += 8;
        } while (q < stop);
    } else {
        repeat_bytes(at, dist, len);
    }
}

static inline __attribute__((always_inline)) void copy_match8(Byte *at, size_t dist, uint32_t len)
{
    if (__builtin_expect(dist >= len, 1)) {
        const Byte *src = at - dist;
        struct {
            Byte v[16];
        } t;
        memcpy(&t, src, 16);
        memcpy(at, &t, 16);
        if (__builtin_expect(len > 16, 0)) {
            Byte *q = at + 16, *stop = at + len;
            const Byte *sp = src + 16;
            do {
                memcpy(q, sp, 16);
                q += 16;
                sp += 16;
            } while (q < stop);
        }
    } else {
        copy_overlap8(at, dist, len);
    }
}
#endif

static __attribute__((noinline)) int inflate_tail8(Bits *bs, const Decoder *dec, Byte *out0, size_t low, Byte *out,
                                                   const Byte *in, uint64_t b, unsigned nb, unsigned over, size_t cap,
                                                   uint32_t lit_lim, bool growable, size_t *pos)
{
    const uint32_t *const lit = dec->lit, *const dtab = dec->dist;
    const size_t end_byte = bs->end >> 3;
    const Byte *const in_end = bs->data + ((bs->end + 7) >> 3);
    const Byte *const in_fast = end_byte > 16 ? bs->data + end_byte - 16 : bs->data;
    Byte *const out_end = out0 + cap;
    Byte *const lim = out0 + (cap > OUT_MARGIN ? cap - OUT_MARGIN : 0);
    int r = -1;
    for (;;) {
        if (growable && out >= lim) {
            r = 0;
            goto done;
        }
        if (in < in_fast) {
            b |= load64_le(in) << nb;
            in += (63 - nb) >> 3;
            nb |= 56;
        } else {
            while (nb <= 56) {
                if (in < in_end) b |= (uint64_t)*in++ << nb;
                else if (++over > 8) {
                    r = -1;
                    goto done;
                }
                nb += 8;
            }
        }
        uint32_t e = lit[b & LIT_MASK];
        if (e & E_SUB) e = lit[LIT_SIZE + ((e >> 16) & 0xFFF) + ((b >> LIT_BITS) & ((1u << ((e >> 8) & 15)) - 1))];
        if (e & E_LIT) {
            uint32_t sym = (e >> 16) & 0x1FF;
            if (sym >= lit_lim || out >= out_end) {
                r = -1;
                goto done;
            }
            b >>= (e & 31);
            nb -= (e & 31);
            if (over * 8 > nb) {
                r = -1;
                goto done;
            }
            *out++ = (Byte)sym;
            continue;
        }
        if (e & E_END) {
            b >>= (e & 31);
            nb -= (e & 31);
            r = over * 8 > nb ? -1 : 1;
            goto done;
        }
        if (e & E_BAD) {
            r = -1;
            goto done;
        }
        uint32_t len = ((e >> 16) & 0x1FF) + (uint32_t)((b & ((1ull << (e & 31)) - 1)) >> ((e >> 8) & 15));
        b >>= (e & 31);
        nb -= (e & 31);
        uint32_t d = dtab[b & DIST_MASK];
        if (d & D_SPEC) {
            if (!(d & D_SUB)) {
                r = -1;
                goto done;
            }
            d = dtab[DIST_SIZE + ((d >> 16) & 0xFFF) + ((b >> DIST_BITS) & ((1u << ((d >> 8) & 15)) - 1))];
            if (d & D_SPEC) {
                r = -1;
                goto done;
            }
        }
        size_t dist = ((d >> 16) & 0x7FFF) + (size_t)((b & ((1ull << (d & 31)) - 1)) >> ((d >> 8) & 15));
        b >>= (d & 31);
        nb -= (d & 31);
        if (over * 8 > nb || dist > (size_t)(out - out0) + low || len > (size_t)(out_end - out)) {
            r = -1;
            goto done;
        }
        repeat_bytes(out, dist, len);
        out += len;
    }
done:
    *pos = (size_t)(out - out0);
    if (r >= 0) {
        size_t bit_pos = (size_t)(in - bs->data) * 8 + (size_t)over * 8;
        if (bit_pos < nb) return -1;
        bs->bit = bit_pos - nb;
        if (bs->bit > bs->end) return -1;
    }
    return r;
}

#ifdef WIDE
// Binary data is made of short matches that follow each other without a
// pattern. What costs there is guessing wrong at a branch. So literals, matches
// and matches that overlap themselves take the same way: one entry holds all of
// a token, a literal is a copy of its own place, and a shuffle repeats the
// bytes in front of a short distance. Only what the table does not hold branches off.
typedef struct {
    uint64_t b, nb;
    const Byte *in;
    Byte *out;
    const uint32_t *wide, *lit, *dist;
    const Byte *in_fast;
    Byte *lim;
    uint32_t lit_lim;
} Lane;

// The base of a distance, the row of the shuffle below as a mask for the
// distance (0 from 16 on, and a distance has 16 bits), and the mask of the extra bits.
typedef struct {
    uint16_t base, unused, row, mask;
} Reach;
#define REACH(b, x) {b, 0, (b) < 16 ? 15 : 0, (1u << (x)) - 1}
static const Reach reach[512] = {REACH(1, 0),      REACH(2, 0),     REACH(3, 0),     REACH(4, 0),
                                 REACH(5, 1),      REACH(7, 1),     REACH(9, 2),     REACH(13, 2),
                                 REACH(17, 3),     REACH(25, 3),    REACH(33, 4),    REACH(49, 4),
                                 REACH(65, 5),     REACH(97, 5),    REACH(129, 6),   REACH(193, 6),
                                 REACH(257, 7),    REACH(385, 7),   REACH(513, 8),   REACH(769, 8),
                                 REACH(1025, 9),   REACH(1537, 9),  REACH(2049, 10), REACH(3073, 10),
                                 REACH(4097, 11),  REACH(6145, 11), REACH(8193, 12), REACH(12289, 12),
                                 REACH(16385, 13), REACH(24577, 13)};  // and distance 0 for all literals

// Row d repeats the first d bytes, row 0 takes them as they are.
static const _Alignas(64) Byte repeats[16][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},       {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0},
    {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},       {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0},
    {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3},       {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1},
    {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7},       {0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5},       {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3},     {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 1},   {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0}};

static inline void copy_far(Byte *out, size_t dist, uint32_t len)
{
    const Byte *src = out - dist;
    Byte *const stop = out + len;
    if (dist >= 16) {
        do {
            vst1q_u8(out, vld1q_u8(src));
            out += 16;
            src += 16;
        } while (out < stop);
    } else {
        const uint8x16_t v = vqtbl1q_u8(vld1q_u8(src), vld1q_u8(repeats[dist]));
        const size_t step = 16 - 16 % dist;
        do {
            vst1q_u8(out, v);
            out += step;
        } while (out < stop);
    }
}

// Fills all 64 bits. nb counts those up to the next whole byte only.
static inline __attribute__((always_inline)) void refill(uint64_t *b, uint64_t *nb, const Byte **in)
{
    // The compiler finds neither the load that steps on nor, below, the
    // subtraction of a byte in one instruction.
    uint64_t next;
    __asm__("ldr %0, [%1], #7" : "=r"(next), "+r"(*in) : "m"(*(const Byte(*)[8]) * in));
    *b |= next << *nb;
    *in -= *nb >> 3;
    *nb |= 56;
}

static inline __attribute__((always_inline)) void take_bits(uint64_t *nb, uint64_t v)
{ __asm__("sub %0, %0, %w1, uxtb" : "+r"(*nb) : "r"(v)); }

// One token of any kind. Returns 0 for a match or a literal (distance 0, and *len
// is its value), 1 at the end of the block, -1 on error.
static inline __attribute__((always_inline)) int odd_token(const Lane *l, uint64_t *bits, uint64_t *nb, const Byte **in,
                                                           size_t *dist, uint32_t *len)
{
    refill(bits, nb, in);
    uint64_t b = *bits;
    uint32_t e = l->lit[b & LIT_MASK], used;
    if (e & E_SUB) e = l->lit[LIT_SIZE + ((e >> 16) & 0xFFF) + ((b >> LIT_BITS) & ((1u << ((e >> 8) & 15)) - 1))];
    used = e & 31;
    int r = 0;
    if (e & E_LIT) {
        *dist = 0;
        *len = (e >> 16) & 0x1FF;
        if (*len >= l->lit_lim) return -1;
    } else if (e & E_END) r = 1;
    else if (e & E_BAD) return -1;
    else {
        *len = ((e >> 16) & 0x1FF) + (uint32_t)((b & ((1ull << used) - 1)) >> ((e >> 8) & 15));
        b >>= used;
        uint32_t d = l->dist[b & DIST_MASK];
        if (d & D_SPEC) {
            if (!(d & D_SUB)) return -1;
            d = l->dist[DIST_SIZE + ((d >> 16) & 0xFFF) + ((b >> DIST_BITS) & ((1u << ((d >> 8) & 15)) - 1))];
            if (d & D_SPEC) return -1;
        }
        *dist = ((d >> 16) & 0x7FFF) + (size_t)((b & ((1ull << (d & 31)) - 1)) >> ((d >> 8) & 15));
        used += d & 31;
    }
    *bits >>= used;
    *nb -= used;
    if (!r) refill(bits, nb, in);
    return r;
}

// Every token looks up the next one. Two tokens use up to 2*WIDE_USED of the 64
// bits, so that enough are left to look up the third before the next refill:
// its load needs not wait for the refill.
#define LOOK(X) v##X = wide##X[b##X & WIDE_MASK]
#define TOKEN(X, l)                                                                                 \
    if (__builtin_expect(!v##X, 0)) {                                                               \
        size_t dist = 0;                                                                            \
        uint32_t len = 0;                                                                           \
        r = odd_token(l, &b##X, &nb##X, &in##X, &dist, &len);                                       \
        if (r) {                                                                                    \
            which = l;                                                                              \
            goto stop;                                                                              \
        }                                                                                           \
        if (!dist) *out##X++ = (Byte)len;                                                           \
        else {                                                                                      \
            copy_far(out##X, dist, len);                                                            \
            out##X += len;                                                                          \
        }                                                                                           \
    } else {                                                                                        \
        uint64_t far, lits = v##X >> 8;                                                             \
        const uint16_t two = (uint16_t)lits;                                                        \
        memcpy(&far, reach + (v##X >> 16 & 511), 8);                                                \
        const uint64_t dist = (uint16_t)far + ((b##X >> (lits & 63)) & far >> 48);                  \
        memcpy(out##X, &two, 2);                                                                    \
        b##X >>= v##X & 63;                                                                         \
        take_bits(&nb##X, v##X);                                                                    \
        vst1q_u8(out##X, vqtbl1q_u8(vld1q_u8(out##X - dist), vld1q_u8(repeats[dist & far >> 32]))); \
        out##X += v##X >> 25;                                                                       \
    }                                                                                               \
    LOOK(X)

// How often two tokens certainly fit: at most 48 bits and 258 bytes each, and
// up to 8 bytes of input stand in the buffer.
static inline ptrdiff_t rounds(const Byte *in, const Byte *out, const Lane *l)
{
    ptrdiff_t n = (l->in_fast - in) / 12, m = (l->lim - out) / 516;
    return m < n ? m : n;
}

// The same for symbols of 16 bits, of which lim and out count two bytes each.
static const _Alignas(64) Byte repeats16[16][32] = {
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31},
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
    {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1},
    {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 0, 1, 2, 3, 4, 5},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 0, 1, 2, 3},
    {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 0,  1}};

static inline void repeat_u16(uint16_t *dst, size_t distance, unsigned n);
static __attribute__((noinline)) int rare_token16(Lane *l)
{
    size_t dist;
    uint32_t len;
    int r = odd_token(l, &l->b, &l->nb, &l->in, &dist, &len);
    if (r) return r;
    uint16_t *out = (uint16_t *)(void *)l->out;
    if (!dist) *out++ = (uint16_t)len;
    else {
        repeat_u16(out, dist, len);
        out += len;
    }
    l->out = (Byte *)out;
    return 0;
}

static __attribute__((noinline)) int run_lane16(Lane *l)
{
    uint64_t b = l->b, nb = l->nb;
    const Byte *in = l->in;
    uint16_t *out = (uint16_t *)(void *)l->out;
    const uint32_t *const wide = l->wide;
    int r = 0;
    for (;;) {
        ptrdiff_t n = (l->in_fast - in) / 12, m = (l->lim - (const Byte *)out) / (2 * 516);
        if (m < n) n = m;
        if (n <= 0) break;
        refill(&b, &nb, &in);
        uint64_t v = wide[b & WIDE_MASK];
        n *= 2;
        do {
            if (!(n & 1)) refill(&b, &nb, &in);
            if (__builtin_expect(!v, 0)) {
                l->b = b;
                l->nb = nb;
                l->in = in;
                l->out = (Byte *)out;
                r = rare_token16(l);
                b = l->b;
                nb = l->nb;
                in = l->in;
                out = (uint16_t *)(void *)l->out;
                if (r) goto stop;
            } else {
                const Reach far = reach[v >> 16 & 511];
                const size_t dist = far.base + ((b >> (v >> 8 & 63)) & far.mask);
                out[0] = (Byte)(v >> 8);
                out[1] = (Byte)(v >> 16);
                b >>= v & 63;
                take_bits(&nb, v);
                const uint8x16x2_t row = vld1q_u8_x2(repeats16[dist & far.row]);
                const uint8x16x2_t old = vld1q_u8_x2((const Byte *)(out - dist));
                const uint8x16x2_t new = {{vqtbl2q_u8(old, row.val[0]), vqtbl2q_u8(old, row.val[1])}};
                vst1q_u8_x2((Byte *)out, new);
                out += v >> 25;
            }
            v = wide[b & WIDE_MASK];
        } while (--n);
    }
stop:
    l->b = b;
    l->nb = nb;
    l->in = in;
    l->out = (Byte *)out;
    return r;
}

static __attribute__((noinline)) int run_text16(Lane *l)
{
    uint64_t b = l->b, nb = l->nb;
    const Byte *in = l->in;
    uint16_t *out = (uint16_t *)(void *)l->out, pair[32] = {0};
    const uint32_t *const wide = l->wide;
    int r = 0;
    for (;;) {
        ptrdiff_t n = (l->in_fast - in) / 12, m = (l->lim - (const Byte *)out) / (2 * 516);
        if (m < n) n = m;
        if (n <= 0) break;
        refill(&b, &nb, &in);
        uint64_t v = wide[b & WIDE_MASK];
        n *= 2;
        do {
            if (!(n & 1)) refill(&b, &nb, &in);
            if (__builtin_expect(!v, 0)) {
                l->b = b;
                l->nb = nb;
                l->in = in;
                l->out = (Byte *)out;
                r = rare_token16(l);
                b = l->b;
                nb = l->nb;
                in = l->in;
                out = (uint16_t *)(void *)l->out;
                if (r) goto stop;
            } else {
                const Reach far = reach[v >> 16 & 511];
                const size_t dist = far.base + ((b >> (v >> 8 & 63)) & far.mask);
                b >>= v & 63;
                take_bits(&nb, v);
                vst1q_u16(pair, vmovl_u8(vcreate_u8(v >> 8)));
                if (__builtin_expect(dist - 1 < (v >> 25) - 1, 0)) repeat_u16(out, dist, (unsigned)(v >> 25));
                else vst1q_u16_x4(out, vld1q_u16_x4(dist ? out - dist : pair));
                out += v >> 25;
            }
            v = wide[b & WIDE_MASK];
        } while (--n);
    }
stop:
    l->b = b;
    l->nb = nb;
    l->in = in;
    l->out = (Byte *)out;
    return r;
}

// Behind the last unknown symbol there are 32 KiB of known ones: where that will be.
static size_t still_unknown(const uint16_t *out, size_t from, size_t to, size_t clean)
{
    size_t i = to;
    while (i - from >= 32) {
        const uint16_t *p = out + i - 32;
        const uint16x8x4_t v = vld1q_u16_x4(p);
        if (vmaxvq_u16(vorrq_u16(vorrq_u16(v.val[0], v.val[1]), vorrq_u16(v.val[2], v.val[3]))) >= 256) break;
        i -= 32;
    }
    while (i > from && out[i - 1] < 256) --i;
    return i > from ? i + HISTORY : clean;
}

// Returns 0 when input or room get short, else as rare_token.
static __attribute__((noinline)) int run_lane(Lane *la)
{
    uint64_t bA = la->b, nbA = la->nb;
    const Byte *inA = la->in;
    Byte *outA = la->out;
    const uint32_t *const wideA = la->wide;
    uint64_t vA;
    const Lane *which;
    int r = 0;
    for (ptrdiff_t n; (n = rounds(inA, outA, la)) > 0;) {
        refill(&bA, &nbA, &inA);
        LOOK(A);
        do {
            refill(&bA, &nbA, &inA);
            TOKEN(A, la);
            TOKEN(A, la);
        } while (--n);
    }
stop:
    (void)which;
    la->b = bA;
    la->nb = nbA;
    la->in = inA;
    la->out = outA;
    return r;
}

// The same for text: more literals and longer matches, which nearly never
// overlap themselves. Literals are copied from their entry in the table.
static const Reach reach_text[512] = {
    REACH(1, 0),     REACH(2, 0),     REACH(3, 0),     REACH(4, 0),      REACH(5, 1),      REACH(7, 1),
    REACH(9, 2),     REACH(13, 2),    REACH(17, 3),    REACH(25, 3),     REACH(33, 4),     REACH(49, 4),
    REACH(65, 5),    REACH(97, 5),    REACH(129, 6),   REACH(193, 6),    REACH(257, 7),    REACH(385, 7),
    REACH(513, 8),   REACH(769, 8),   REACH(1025, 9),  REACH(1537, 9),   REACH(2049, 10),  REACH(3073, 10),
    REACH(4097, 11), REACH(6145, 11), REACH(8193, 12), REACH(12289, 12), REACH(16385, 13), REACH(24577, 13)};

static __attribute__((noinline)) int run_text(Lane *l)
{
    uint64_t b = l->b, nb = l->nb;
    const Byte *in = l->in;
    Byte *out = l->out;
    const uint32_t *const wide = l->wide;
    const Byte *const lits = (const Byte *)wide + 1;
    int r = 0;
    for (ptrdiff_t n; (n = rounds(in, out, l)) > 0;) {
        refill(&b, &nb, &in);
        size_t at = b & WIDE_MASK;
        uint64_t v = wide[at];
        n *= 2;
        do {
            if (!(n & 1)) refill(&b, &nb, &in);
            size_t dist = 0;
            uint32_t len = 0;
            if (__builtin_expect(!v, 0)) {
                r = odd_token(l, &b, &nb, &in, &dist, &len);
                if (r) goto stop;
                if (!dist) *out++ = (Byte)len;
                else {
                    copy_far(out, dist, len);
                    out += len;
                }
            } else {
                uint64_t far;
                memcpy(&far, reach_text + (v >> 16 & 511), 8);
                dist = (uint16_t)far + ((b >> (v >> 8 & 63)) & far >> 48);
                __asm__("" : "+r"(at));  // apart from the address of the look-up
                b >>= v & 63;
                take_bits(&nb, v);
                if (__builtin_expect(dist - 1 < (v >> 25) - 1, 0)) copy_far(out, dist, (uint32_t)(v >> 25));
                else {
                    const Byte *src = dist ? out - dist : lits + 4 * at;
                    const uint8x16_t x = vld1q_u8(src), y = vld1q_u8(src + 16);
                    vst1q_u8(out, x);
                    vst1q_u8(out + 16, y);
                }
                out += v >> 25;
            }
            at = b & WIDE_MASK;
            v = wide[at];
        } while (--n);
    }
stop:
    l->b = b;
    l->nb = nb;
    l->in = in;
    l->out = out;
    return r;
}

#define TOKEN16(X, l)                                                                          \
    if (__builtin_expect(!v##X, 0)) {                                                          \
        size_t dist = 0;                                                                       \
        uint32_t len = 0;                                                                      \
        r = odd_token(l, &b##X, &nb##X, &in##X, &dist, &len);                                  \
        if (r) {                                                                               \
            which = l;                                                                         \
            goto stop;                                                                         \
        }                                                                                      \
        if (!dist) *out##X++ = (uint16_t)len;                                                  \
        else {                                                                                 \
            repeat_u16(out##X, dist, len);                                                     \
            out##X += len;                                                                     \
        }                                                                                      \
    } else {                                                                                   \
        const Reach far = reach[v##X >> 16 & 511];                                             \
        const size_t dist = far.base + ((b##X >> (v##X >> 8 & 63)) & far.mask);                \
        out##X[0] = (Byte)(v##X >> 8);                                                         \
        out##X[1] = (Byte)(v##X >> 16);                                                        \
        b##X >>= v##X & 63;                                                                    \
        take_bits(&nb##X, v##X);                                                               \
        const uint8x16x2_t row = vld1q_u8_x2(repeats16[dist & far.row]);                       \
        const uint8x16x2_t old = vld1q_u8_x2((const Byte *)(out##X - dist));                   \
        const uint8x16x2_t new = {{vqtbl2q_u8(old, row.val[0]), vqtbl2q_u8(old, row.val[1])}}; \
        vst1q_u8_x2((Byte *)out##X, new);                                                      \
        out##X += v##X >> 25;                                                                  \
    }                                                                                          \
    LOOK(X)

static inline ptrdiff_t rounds16(const Byte *in, const uint16_t *out, const Lane *l)
{
    ptrdiff_t n = (l->in_fast - in) / 12, m = (l->lim - (const Byte *)out) / (2 * 516);
    return m < n ? m : n;
}

// Every token waits for the load of the one before. Two streams in turn use
// that time. Stops as soon as one of them does, which *stopped names.
#define TWO_LANES(name, TYPE_A, ROUNDS_A, TOKEN_A, TYPE_B, ROUNDS_B, TOKEN_B)     \
    static __attribute__((noinline)) int name(Lane *la, Lane *lb, Lane **stopped) \
    {                                                                             \
        uint64_t bA = la->b, nbA = la->nb, bB = lb->b, nbB = lb->nb;              \
        const Byte *inA = la->in, *inB = lb->in;                                  \
        TYPE_A *outA = (TYPE_A *)(void *)la->out;                                 \
        TYPE_B *outB = (TYPE_B *)(void *)lb->out;                                 \
        const uint32_t *const wideA = la->wide, *const wideB = lb->wide;          \
        uint64_t vA, vB;                                                          \
        Lane *which;                                                              \
        int r = 0;                                                                \
        for (;;) {                                                                \
            ptrdiff_t n = ROUNDS_A(inA, outA, la), m = ROUNDS_B(inB, outB, lb);   \
            which = m < n ? lb : la;                                              \
            if (m < n) n = m;                                                     \
            if (n <= 0) break;                                                    \
            refill(&bA, &nbA, &inA);                                              \
            refill(&bB, &nbB, &inB);                                              \
            LOOK(A);                                                              \
            LOOK(B);                                                              \
            do {                                                                  \
                refill(&bA, &nbA, &inA);                                          \
                refill(&bB, &nbB, &inB);                                          \
                TOKEN_A(A, la);                                                   \
                TOKEN_B(B, lb);                                                   \
                TOKEN_A(A, la);                                                   \
                TOKEN_B(B, lb);                                                   \
            } while (--n);                                                        \
        }                                                                         \
stop:                                                                             \
        la->b = bA;                                                               \
        la->nb = nbA;                                                             \
        la->in = inA;                                                             \
        la->out = (Byte *)outA;                                                   \
        lb->b = bB;                                                               \
        lb->nb = nbB;                                                             \
        lb->in = inB;                                                             \
        lb->out = (Byte *)outB;                                                   \
        *stopped = which;                                                         \
        return r;                                                                 \
    }
TWO_LANES(run_lanes, Byte, rounds, TOKEN, Byte, rounds, TOKEN)
TWO_LANES(run_lanes_8_16, Byte, rounds, TOKEN, uint16_t, rounds16, TOKEN16)
TWO_LANES(run_lanes_16, uint16_t, rounds16, TOKEN16, uint16_t, rounds16, TOKEN16)
#endif

// Fast 1-byte Huffman block decoder with branchless 64-bit bit buffer,
// fused 1-lookup (literal + length + distance) fast table, and wide copies.
// Returns 1 on EOB, 0 when output room is full (if growable), -1 on error.
static inline __attribute__((always_inline)) int inflate_block8_core(Bits *bs, const Decoder *dec, Byte *out0,
                                                                     bool has_hist, size_t *pos, size_t cap, bool full,
                                                                     bool growable)
{
    const uint32_t lit_lim = full ? 256u : 128u;
    const size_t end_byte = bs->end >> 3;
    const Byte *const in_end = bs->data + ((bs->end + 7) >> 3);
    const Byte *const in_fast = end_byte > 16 ? bs->data + end_byte - 16 : bs->data;
    const Byte *in = bs->data + (bs->bit >> 3);
    uint64_t b = 0;
    unsigned nb = 0, over = 0;
    if (in < in_fast) {
        unsigned skip = (unsigned)(bs->bit & 7);
        b = load64_le(in) >> skip;
        in += 7;
        nb = 56 - skip;
    } else {
        while (nb <= 56) {
            if (in < in_end) b |= (uint64_t)*in++ << nb;
            else ++over;
            nb += 8;
        }
        unsigned skip = (unsigned)(bs->bit & 7);
        b >>= skip;
        nb -= skip;
    }
    Byte *out = out0 + *pos;

#ifndef EMIPDF_SCALAR
    Byte *const lim = out0 + (cap > OUT_MARGIN ? cap - OUT_MARGIN : 0);
    const uint64_t *const fast = dec->fast;
    const uint32_t *const lit = dec->lit, *const dtab = dec->dist;
    int r = -1;
#ifdef WIDE
    if (dec->width != NARROW && over == 0) {
        Lane l = {.b = b,
                  .nb = nb,
                  .in = in,
                  .out = out,
                  .wide = dec->wide,
                  .lit = lit,
                  .dist = dtab,
                  .in_fast = in_fast,
                  .lim = lim,
                  .lit_lim = lit_lim};
        r = dec->width == BINARY ? run_lane(&l) : run_text(&l);
        b = l.b;
        nb = (unsigned)l.nb;
        in = l.in;
        out = l.out;
        if (r) goto done;
        return inflate_tail8(bs, dec, out0, HISTORY, out, in, b, nb, over, cap, lit_lim, growable, pos);
    }
#endif
    while (in < in_fast && out < lim) {
        b |= load64_le(in) << nb;
        in += (63 - nb) >> 3;
        nb |= 56;
        uint64_t v = fast[b & LIT_MASK];
entry:
        if (__builtin_expect((int64_t)v >= 0, 1)) {
            uint32_t used = (Byte)v;
            uint32_t len = (Byte)(v >> 8);
            size_t dist = (uint16_t)(v >> 16) + ((b >> (Byte)(v >> 32)) & (v >> 48));
            if (!has_hist && __builtin_expect(dist > (size_t)(out - out0), 0)) {
                r = -1;
                goto done;
            }
            b >>= used;
            nb -= used;
            copy_match8(out, dist, len);
            out += len;
            // At least 32 bits remain in b unless literals came first:
            // decode match 2 (<= 24) without refilling.
            v = fast[b & LIT_MASK];
            if (__builtin_expect((int64_t)v >= 0 && nb >= 24, 1)) {
                used = (Byte)v;
                len = (Byte)(v >> 8);
                dist = (uint16_t)(v >> 16) + ((b >> (Byte)(v >> 32)) & (v >> 48));
                if (!has_hist && __builtin_expect(dist > (size_t)(out - out0), 0)) {
                    r = -1;
                    goto done;
                }
                b >>= used;
                nb -= used;
                copy_match8(out, dist, len);
                out += len;
                // >90% of the time >= 24 bits still remain: decode match 3 without refilling.
                if (__builtin_expect(nb >= 24, 1)) {
                    v = fast[b & LIT_MASK];
                    if (__builtin_expect((int64_t)v >= 0, 1)) {
                        used = (Byte)v;
                        len = (Byte)(v >> 8);
                        dist = (uint16_t)(v >> 16) + ((b >> (Byte)(v >> 32)) & (v >> 48));
                        if (!has_hist && __builtin_expect(dist > (size_t)(out - out0), 0)) {
                            r = -1;
                            goto done;
                        }
                        b >>= used;
                        nb -= used;
                        copy_match8(out, dist, len);
                        out += len;
                    }
                }
            }
            continue;
        }
        if (__builtin_expect(v != F_SLOW, 1)) {
            uint32_t len = (Byte)(v >> 8);
            if (!len) {
                uint32_t used = (Byte)v;
                b >>= used;
                nb -= used;
                uint32_t lits = (uint32_t)(v >> 32);
                memcpy(out, &lits, 4);
                out += (v >> 16) & 3;
                // Text has many literals. 33 bits do for any entry but F_SLOW.
                v = fast[b & LIT_MASK];
                if (nb >= 33 && v != F_SLOW) goto entry;
                continue;
            }
            uint64_t c = b >> (Byte)v;
            uint32_t d = dtab[c & DIST_MASK];
            if (__builtin_expect(!(d & D_SPEC), 1)) {
                size_t dist = ((d >> 16) & 0x7FFF) + (size_t)((c & ((1ull << (d & 31)) - 1)) >> ((d >> 8) & 15));
                uint32_t nl = (uint32_t)((v >> 16) & 3);
                Byte *at = out + nl;
                if (!has_hist && __builtin_expect(dist > (size_t)(at - out0), 0)) {
                    r = -1;
                    goto done;
                }
                uint32_t used = d & 31;
                b = c >> used;
                nb -= (Byte)v + used;
                uint16_t lits = (uint16_t)(v >> 32);
                memcpy(out, &lits, 2);
                copy_match8(at, dist, len);
                out = at + len;
                continue;
            }
            // A long distance code. Refill if literals came first.
            if (nb < 48) continue;
        }
        uint32_t e = lit[b & LIT_MASK];
        if (e & E_SUB) e = lit[LIT_SIZE + ((e >> 16) & 0xFFF) + ((b >> LIT_BITS) & ((1u << ((e >> 8) & 15)) - 1))];
        if (e & E_LIT) {
            uint32_t sym = (e >> 16) & 0x1FF;
            if (sym >= lit_lim) {
                r = -1;
                goto done;
            }
            b >>= (e & 31);
            nb -= (e & 31);
            *out++ = (Byte)sym;
            continue;
        }
        if (e & E_END) {
            b >>= (e & 31);
            nb -= (e & 31);
            r = 1;
            goto done;
        }
        if (e & E_BAD) {
            r = -1;
            goto done;
        }
        uint32_t len = ((e >> 16) & 0x1FF) + (uint32_t)((b & ((1ull << (e & 31)) - 1)) >> ((e >> 8) & 15));
        b >>= (e & 31);
        nb -= (e & 31);
        uint32_t d = dtab[b & DIST_MASK];
        if (d & D_SPEC) {
            if (!(d & D_SUB)) {
                r = -1;
                goto done;
            }
            d = dtab[DIST_SIZE + ((d >> 16) & 0xFFF) + ((b >> DIST_BITS) & ((1u << ((d >> 8) & 15)) - 1))];
            if (d & D_SPEC) {
                r = -1;
                goto done;
            }
        }
        size_t dist = ((d >> 16) & 0x7FFF) + (size_t)((b & ((1ull << (d & 31)) - 1)) >> ((d >> 8) & 15));
        b >>= (d & 31);
        nb -= (d & 31);
        if (!has_hist && dist > (size_t)(out - out0)) {
            r = -1;
            goto done;
        }
        repeat_bytes(out, dist, len);
        out += len;
    }
    if (growable && out >= lim) {
        r = 0;
        goto done;
    }
    return inflate_tail8(bs, dec, out0, has_hist ? HISTORY : 0, out, in, b, nb, over, cap, lit_lim, growable, pos);
done:
    *pos = (size_t)(out - out0);
    if (r >= 0) {
        size_t bit_pos = (size_t)(in - bs->data) * 8 + (size_t)over * 8;
        if (bit_pos < nb) return -1;
        bs->bit = bit_pos - nb;
        if (bs->bit > bs->end) return -1;
    }
    return r;
#else
    return inflate_tail8(bs, dec, out0, has_hist ? HISTORY : 0, out, in, b, nb, over, cap, lit_lim, growable, pos);
#endif
}

static __attribute__((noinline)) int inflate_block8_hist(Bits *bs, const Decoder *dec, Byte *out0, size_t *pos,
                                                         size_t cap, bool full, bool growable)
{ return inflate_block8_core(bs, dec, out0, true, pos, cap, full, growable); }

static __attribute__((noinline)) int inflate_block8_nohist(Bits *bs, const Decoder *dec, Byte *out0, size_t *pos,
                                                           size_t cap, bool full, bool growable)
{ return inflate_block8_core(bs, dec, out0, false, pos, cap, full, growable); }

static int inflate_block8_simple(Bits *bs, const Decoder *dec, Byte *out0, size_t *pos, size_t cap, bool growable)
{
    const size_t end_byte = bs->end >> 3;
    const Byte *const in_end = bs->data + ((bs->end + 7) >> 3);
    const Byte *const in_fast = end_byte > 16 ? bs->data + end_byte - 16 : bs->data;
    const Byte *in = bs->data + (bs->bit >> 3);
    uint64_t b = 0;
    unsigned nb = 0, over = 0;
    if (in < in_fast) {
        unsigned skip = (unsigned)(bs->bit & 7);
        b = load64_le(in) >> skip;
        in += 7;
        nb = 56 - skip;
    } else {
        while (nb <= 56) {
            if (in < in_end) b |= (uint64_t)*in++ << nb;
            else ++over;
            nb += 8;
        }
        unsigned skip = (unsigned)(bs->bit & 7);
        b >>= skip;
        nb -= skip;
    }
    return inflate_tail8(bs, dec, out0, 0, out0 + *pos, in, b, nb, over, cap, 256u, growable, pos);
}

static bool compressed(Bits *b, Output *o, const Decoder *dec, bool use_fast)
{
    Buffer *v = o->buf;
    for (;;) {
        if (in_chunks(o) && v->len >= (1u << 20) && !emit(o, false)) return false;
        size_t avail = o->limit - o->sent;
        size_t want = in_chunks(o) && avail > (1u << 20) + OUT_MARGIN ? (1u << 20) + OUT_MARGIN : avail;
        if (v->len + OUT_MARGIN > v->cap && v->cap < avail) {
            size_t need = v->len + 4096;
            if (need > avail) need = avail;
            if (!reserve(v, need, avail)) return false;
        }
        size_t cap = v->cap < want ? v->cap : want;
        bool growable = cap < avail || (in_chunks(o) && cap >= (1u << 20));
        int r = use_fast ? inflate_block8_nohist(b, dec, v->data, &v->len, cap, true, growable)
                         : inflate_block8_simple(b, dec, v->data, &v->len, cap, growable);
        if (r == 1) return true;
        if (r < 0) return false;
        if (in_chunks(o) && v->len >= (1u << 20)) {
            if (!emit(o, false)) return false;
        } else {
            size_t need = v->cap ? v->cap * 2 : 4096;
            if (need < v->len + OUT_MARGIN) need = v->len + OUT_MARGIN;
            if (need > avail) need = avail;
            if (need <= v->cap || !reserve(v, need, avail)) return false;
        }
    }
}

static bool decode(Bytes in, Output *o)
{
    if (in.len < 6 || in.len > SIZE_MAX / 8 || (in.data[0] & 15) != 8 || in.data[0] > 0x78 || (in.data[1] & 32) ||
        (in.data[0] * 256 + in.data[1]) % 31)
        return false;
    // Writers that flush without finishing leave an empty stored block at the
    // end, and neither a final block nor a checksum.
    size_t all = in.len * 8;
    bool flushed = !memcmp(in.data + in.len - 4, "\0\0\377\377", 4);
    Bits b = {in.data, 16, flushed ? all : all - 32};
    size_t released = 0;
    Decoder dec;
    unsigned final;
    do {
        if (flushed && b.bit == all) return emit(o, true);
        final = pull(&b, 1);
        unsigned kind = pull(&b, 2);
        if (kind == 3 || b.bit > b.end) return false;
        if (!kind) {
            b.bit = (b.bit + 7) & ~(size_t)7;
            unsigned n = pull(&b, 16);
            if ((n ^ pull(&b, 16)) != 65535 || b.bit + n * 8 > b.end || !room(o, n)) return false;
            if (n) memcpy(o->buf->data + o->buf->len, b.data + (b.bit >> 3), n);
            o->buf->len += n;
            b.bit += n * 8;
        } else if (kind == 1) {
            pthread_once(&fixed_dec_once, init_fixed_dec);
            if (!compressed(&b, o, &fixed_dec, true)) return false;
        } else {
            if (!read_tables(&b, 2, &dec)) return false;
            bool use_fast = false;
#ifndef EMIPDF_SCALAR
            if (b.end - b.bit >= (12u << 10)) {
                prepare(&dec, true, o->buf->len >= HISTORY);
                use_fast = true;
            }
#endif
            if (!compressed(&b, o, &dec, use_fast)) return false;
        }
        // A sink keeps only the dictionary. Let already consumed pages
        // of a mapped input leave with the decoded bytes as well.
        if (in_chunks(o) && (b.bit >> 3) - released >= (1u << 20)) {
            mem_past(in.data + released, (b.bit >> 3) - released);
            released = b.bit >> 3;
        }
        if (!emit(o, false)) return false;
    } while (!final);
    if (b.bit > all - 32) return false;
    const Byte *z = in.data + ((b.bit + 7) >> 3);
    return emit(o, true) && o->adler == ((uint32_t)z[0] << 24 | (uint32_t)z[1] << 16 | (uint32_t)z[2] << 8 | z[3]);
}

// Parallel DEFLATE with symbolic history, as published by Kerbiriou
// and Chikhi (pugz, 2019) and Knespel and Brunst (rapidgzip, 2023).
// Guess candidate *dynamic* block boundaries near equal
// splits of the input. They are hints only. Every decoder must consume
// exactly the distance to the next split and only the last may see BFINAL.
// A stream without suitable boundaries uses the serial reader.
enum { MAX_PARTS = FLATE_FRAGMENTS };
typedef struct Part Part;
struct Part {
    size_t bit, len, cap, cut, compact, checksum_at;
    uint16_t refs[16];
    unsigned nrefs;
    uint16_t expand[256];
    uint32_t reserved;
    uint16_t *raw;
    Byte *dest;
    Byte *translate;
    uint32_t adler, clean_adler;
    bool clean, has_clean_adler;
    // While the second half of a part is read, it lodges at the end of the
    // memory of the first: cap then ends in front of it, and whole is the old one.
    Part *lodger, *host;
    size_t whole;
};
// Memory of parts that were read to the end serves later ones, while it is
// still warm. Any thread puts back or takes, as long as parts are waiting.
typedef struct {
    _Atomic(uint16_t *) block[32];
    _Atomic int waiting;
} Spares;
typedef struct {
    Bytes src;
    size_t limit;
    Part *parts;
    int count;
    Spares *spares;
    size_t share;  // symbols that a part may reserve before it needs them
} Split;
enum { RESERVED = 1 << 29 };  // by all parts together, which is 1 GB

// What three code lengths of three bits take of the code space, in 128ths.
static Byte kraft3[512];
static pthread_once_t kraft3_once = PTHREAD_ONCE_INIT;

static void init_kraft3(void)
{
    static const Byte kraft[8] = {0, 64, 32, 16, 8, 4, 2, 1};
    for (unsigned i = 0; i < 512; ++i) kraft3[i] = (Byte)(kraft[i & 7] + kraft[i >> 3 & 7] + kraft[i >> 6]);
}

// May a dynamic block begin here? word holds its first 64 bits or fewer (57 at least).
static inline bool plausible(Bytes src, size_t bit, size_t end, uint64_t word)
{
    if ((word & 7) != 4 || ((word >> 3) & 31) > 29) return false;
    const unsigned n = 3 * (4 + ((word >> 13) & 15));
    Bits t = {src.data, bit + 17, end};
    const uint64_t w = look(&t) & (((uint64_t)1 << n) - 1);
    const unsigned sum = kraft3[w & 511] + kraft3[w >> 9 & 511] + kraft3[w >> 18 & 511] + kraft3[w >> 27 & 511] +
                         kraft3[w >> 36 & 511] + kraft3[w >> 45 & 511] + kraft3[w >> 54 & 511];
    if (sum != 128) return false;
    t.bit = bit + 3;
    return valid_dynamic(&t);
}

// The first place between start and stop where a dynamic block may begin, or 0.
static size_t find_block(Bytes src, size_t start, size_t stop, size_t end)
{
    pthread_once(&kraft3_once, init_kraft3);
    size_t bit = start;
    const size_t fast_end = src.len > 16 ? (src.len - 16) * 8 : 0;
    // Places are tried 48 at a time.
    for (size_t byte = start >> 3; byte * 8 < stop && byte * 8 < fast_end; byte += 6) {
        const uint64_t w = load64_le(src.data + byte);
        for (uint64_t c = ~w & ~(w >> 1) & (w >> 2) & (((uint64_t)1 << 48) - 1); c; c &= c - 1) {
            const unsigned k = (unsigned)__builtin_ctzll(c);
            bit = byte * 8 + k;
            // Where the word holds the first 16 bits of the header, that is enough.
            if (((w >> k >> 3) & 31) > 29 || bit < start) continue;
            if (bit >= stop) return 0;
            if (plausible(src, bit, end, w >> k)) return bit;
        }
        bit = byte * 8 + 48;
    }
    for (; bit < stop; ++bit) {
        Bits b = {src.data, bit, end};
        if (plausible(src, bit, end, look(&b))) return bit;
    }
    return 0;
}

static bool locate(void *context, int index, int slot)
{
    (void)slot;
    Split *s = context;
    size_t end = (s->src.len - 4) * 8;
    size_t start = (end / s->count) * (index + 1);
    size_t range = end / s->count / 2;
    if (range > (1u << 20)) range = 1u << 20;
    size_t stop = start + range;
    if (stop > end) stop = end;
    return (s->parts[index + 1].bit = find_block(s->src, start, stop, end)) != 0;
}

enum { SLACK = HISTORY + HISTORY / 2 + 16 };
static bool move_out(Part *q);
static bool make_room(Part *p, size_t need, size_t limit)
{
    if (need > limit) return false;
    if (p->lodger || p->host) {
        if (!move_out(p->host ? p : p->lodger)) return false;
        if (need <= p->cap) return true;
    }
    size_t n = p->cap ? p->cap + (p->cap >> 1) : need;
    if (n < need) n = need;
    if (n > limit) n = limit;
    uint16_t *data = mem_resize(p->raw, n + SLACK, sizeof *data);
    if (!data) return false;
    p->raw = data;
    p->cap = n;
    return true;
}

static bool shares(const Part *p) { return p->lodger || p->host; }

// The lodger gives the memory back to its host.
static void leave_host(Part *q)
{
    q->host->cap = q->host->whole;
    q->host->lodger = NULL;
    q->host = NULL;
    q->raw = NULL;
}

// One of the two needs more room than there is: memory of its own for the lodger.
static bool move_out(Part *q)
{
    uint16_t *own = mem_new(q->cap + SLACK, sizeof *own);
    if (!own) return false;
    memcpy(own, q->raw, (q->cap + SLACK) * sizeof *own);
    leave_host(q);
    q->raw = own;
    return true;
}

// Once the trailing 32 KiB window holds only known bytes (< 256), no later
// match in this chunk can inherit an unknown symbol. Switch directly to
// one-byte output over the full 0..255 alphabet with no translation table.
static bool clean_window(Part *p, size_t n)
{
    const uint16_t *src = p->raw + n;
    uint16_t any = 0;
    for (unsigned j = 0; j < HISTORY; ++j) any |= src[j];
    if (any >= 256) return false;
    Byte *history = (Byte *)(p->raw + HISTORY + n);
    for (unsigned j = 0; j < HISTORY; ++j) history[j] = (Byte)src[j];
    p->cut = n;
    p->clean = true;
    return true;
}

// If the live window contains few distinct unknowns, carry them in
// unused byte values instead of using two bytes for every decoded byte.
// The mapping is local to a chunk. We use 128..255 first. If more codes
// are needed, borrow control codes absent from both the live dictionary
// and the literal tree. A later tree using a borrowed code, or any literal
// above 127, restarts the chunk with the full alphabet.
static bool narrow_window(Part *p, size_t n, unsigned used)
{
    Byte map[256 + HISTORY] = {0};
    unsigned id = 128;
    const uint16_t *src = p->raw + n;
    Byte *history = (Byte *)(p->raw + HISTORY + n);
    uint32_t loan = 0, spare = 0;
    for (unsigned j = 0; j < 128; ++j) p->expand[j] = (uint16_t)j;
    for (unsigned j = 0; j < HISTORY; ++j) {
        unsigned v = src[j];
        if (v < 128) history[j] = (Byte)v;
        else {
            if (!map[v]) {
                unsigned code = id;
                if (id < 256) ++id;
                else {
                    if (!loan) {
                        spare = ~(used | 1u);
                        for (unsigned k = 0; k < HISTORY; ++k)
                            if (src[k] < 32) spare &= ~(1u << src[k]);
                    }
                    if (!spare) return false;
                    code = (unsigned)__builtin_ctz(spare);
                    spare &= spare - 1;
                    loan |= 1u << code;
                }
                p->expand[code] = (uint16_t)v;
                map[v] = (Byte)code;
            }
            history[j] = map[v];
        }
    }
    p->reserved = loan;
    p->cut = n;
    return true;
}

static inline Byte *narrow_bytes(Part *p) { return (Byte *)(p->raw + HISTORY + p->cut) + HISTORY; }

// Once most dictionary references have died out, the rest may fit
// one SIMD lookup. Recode the last live window and all future copies.
// Leave the window untouched if we encounter a seventeenth reference.
static bool compact_window(Part *p, size_t n)
{
    Byte *window = narrow_bytes(p) + (n - p->cut) - HISTORY;
    Byte index[256] = {0};
    unsigned count = 0;
    for (unsigned j = 0; j < HISTORY; ++j) {
        unsigned v = window[j];
        if (p->expand[v] >= 128 && !index[v]) {
            if (count == 16) return false;
            p->refs[count] = p->expand[v];
            index[v] = (Byte)(128 + count++);
        }
    }
    if (count) {
        for (unsigned j = 0; j < 128; ++j)
            if (!index[j]) index[j] = (Byte)j;
        for (unsigned j = 0; j < HISTORY; ++j) window[j] = index[window[j]];
    }
    p->compact = n - HISTORY;
    p->nrefs = count;
    return true;
}

static inline void repeat_u16(uint16_t *dst, size_t distance, unsigned n)
{
    const uint16_t *src = dst - distance;
    if (distance >= n) {
        memcpy(dst, src, (size_t)n * sizeof *dst);
    } else if (distance == 1) {
        uint16_t v = *src;
        for (unsigned i = 0; i < n; ++i) dst[i] = v;
    } else {
        size_t done = distance;
        memcpy(dst, src, done * sizeof *dst);
        while (done < n) {
            size_t k = n - done < done ? n - done : done;
            memcpy(dst + done, dst, k * sizeof *dst);
            done += k;
        }
    }
}

// 16-bit symbolic-history block decoder for the unknown-window prefix.
// Tracks the shifted position last_unk of the latest possible unknown symbol;
// returns 2 as soon as the trailing 32 KiB window is guaranteed clean (pos >= last_unk),
// 1 on EOB, 0 when output capacity is reached, -1 on error.
static int inflate_block16(Bits *bs, const Decoder *dec, uint16_t *out0, size_t low, size_t *pos, size_t cap,
                           size_t *last_unk_io, bool check_clean, bool growable)
{
    const uint32_t *const lit = dec->lit, *const dtab = dec->dist;
    const size_t end_byte = bs->end >> 3;
    const Byte *const in_end = bs->data + ((bs->end + 7) >> 3);
    const Byte *const in_fast = end_byte > 16 ? bs->data + end_byte - 16 : bs->data;
    const Byte *in = bs->data + (bs->bit >> 3);
    uint64_t b = 0;
    unsigned nb = 0, over = 0;
    if (in < in_fast) {
        unsigned skip = (unsigned)(bs->bit & 7);
        b = load64_le(in) >> skip;
        in += 7;
        nb = 56 - skip;
    } else {
        while (nb <= 56) {
            if (in < in_end) b |= (uint64_t)*in++ << nb;
            else ++over;
            nb += 8;
        }
        unsigned skip = (unsigned)(bs->bit & 7);
        b >>= skip;
        nb -= skip;
    }
    uint16_t *out = out0 + *pos;
    uint16_t *const out_end = out0 + cap;
    uint16_t *const lim = out0 + (cap > OUT_MARGIN ? cap - OUT_MARGIN : 0);
    size_t last_unk = *last_unk_io;
    int r = -1;

#ifndef EMIPDF_SCALAR
    const uint64_t *const fast = dec->fast;
#ifdef WIDE
    if (dec->width != NARROW) {
        // A few KB at a time without any bookkeeping. Then a look at them tells
        // exactly where the last unknown symbol went.
        Lane l = {.b = b,
                  .nb = nb,
                  .in = in,
                  .out = (Byte *)out,
                  .wide = dec->wide,
                  .lit = lit,
                  .dist = dtab,
                  .in_fast = in_fast,
                  .lit_lim = 256};
        while (!over) {
            const size_t from = (size_t)(out - out0);
            l.lim = (Byte *)(lim - out > 6144 ? out + 6144 : lim);
            r = dec->width == BINARY ? run_lane16(&l) : run_text16(&l);
            out = (uint16_t *)(void *)l.out;
            if (check_clean) last_unk = still_unknown(out0, from, (size_t)(out - out0), last_unk);
            if (r) break;
            if (check_clean && (size_t)(out - out0) >= last_unk) {
                r = 2;
                break;
            }
            if ((size_t)(out - out0) == from) break;
        }
        b = l.b;
        nb = (unsigned)l.nb;
        in = l.in;
        if (r && !over) goto done;
    } else
#endif
        while (in < in_fast && out < lim) {
            if (check_clean && (size_t)(out - out0) >= last_unk) {
                r = 2;
                goto done;
            }
            b |= load64_le(in) << nb;
            in += (63 - nb) >> 3;
            nb |= 56;
            uint64_t v = fast[b & LIT_MASK];
            if (__builtin_expect((int64_t)v >= 0, 1)) {
                uint32_t used = (Byte)v;
                uint32_t len = (Byte)(v >> 8);
                size_t dist = (uint16_t)(v >> 16) + ((b >> (Byte)(v >> 32)) & (v >> 48));
                size_t p_at = (size_t)(out - out0);
                if (__builtin_expect(dist <= p_at + low, 1)) {
                    b >>= used;
                    nb -= used;
                    if (p_at + HISTORY - dist < last_unk) last_unk = p_at + HISTORY + len;
                    const uint16_t *src = out - dist;
                    if (__builtin_expect(dist >= 8, 1)) {
                        memcpy(out, src, 16);
                        if (__builtin_expect(len > 8, 0)) {
                            uint16_t *q = out + 8, *stop = out + len;
                            const uint16_t *sp = src + 8;
                            do {
                                memcpy(q, sp, 16);
                                q += 8;
                                sp += 8;
                            } while (q < stop);
                        }
                    } else repeat_u16(out, dist, len);
                    out += len;
                    continue;
                }
            } else if (__builtin_expect(v != F_SLOW, 1)) {
                uint32_t len = (Byte)(v >> 8);
                if (!len) {
                    uint32_t used = (Byte)v;
                    b >>= used;
                    nb -= used;
                    out[0] = (uint16_t)((v >> 32) & 255);
                    out[1] = (uint16_t)((v >> 40) & 255);
                    out[2] = (uint16_t)((v >> 48) & 255);
                    out += (v >> 16) & 3;
                    continue;
                }
                uint64_t c = b >> (Byte)v;
                uint32_t d = dtab[c & DIST_MASK];
                if (__builtin_expect(!(d & D_SPEC), 1)) {
                    size_t dist = ((d >> 16) & 0x7FFF) + (size_t)((c & ((1ull << (d & 31)) - 1)) >> ((d >> 8) & 15));
                    uint32_t nl = (uint32_t)((v >> 16) & 3);
                    uint16_t *at = out + nl;
                    size_t p_at = (size_t)(at - out0);
                    if (__builtin_expect(dist <= p_at + low, 1)) {
                        uint32_t used = d & 31;
                        b = c >> used;
                        nb -= (Byte)v + used;
                        out[0] = (uint16_t)((v >> 32) & 255);
                        out[1] = (uint16_t)((v >> 40) & 255);
                        if (p_at + HISTORY - dist < last_unk) last_unk = p_at + HISTORY + len;
                        const uint16_t *src = at - dist;
                        if (__builtin_expect(dist >= 8, 1)) {
                            memcpy(at, src, 16);
                            if (__builtin_expect(len > 8, 0)) {
                                uint16_t *q = at + 8, *stop = at + len;
                                const uint16_t *sp = src + 8;
                                do {
                                    memcpy(q, sp, 16);
                                    q += 8;
                                    sp += 8;
                                } while (q < stop);
                            }
                        } else repeat_u16(at, dist, len);
                        out = at + len;
                        continue;
                    }
                }
            }
            uint32_t e = lit[b & LIT_MASK];
            if (e & E_SUB) e = lit[LIT_SIZE + ((e >> 16) & 0xFFF) + ((b >> LIT_BITS) & ((1u << ((e >> 8) & 15)) - 1))];
            if (e & E_LIT) {
                b >>= (e & 31);
                nb -= (e & 31);
                *out++ = (uint16_t)((e >> 16) & 0xFF);
                continue;
            }
            if (e & E_END) {
                b >>= (e & 31);
                nb -= (e & 31);
                r = 1;
                goto done;
            }
            if (e & E_BAD) {
                r = -1;
                goto done;
            }
            uint32_t len = ((e >> 16) & 0x1FF) + (uint32_t)((b & ((1ull << (e & 31)) - 1)) >> ((e >> 8) & 15));
            b >>= (e & 31);
            nb -= (e & 31);
            uint32_t d = dtab[b & DIST_MASK];
            if (d & D_SPEC) {
                if (!(d & D_SUB)) {
                    r = -1;
                    goto done;
                }
                d = dtab[DIST_SIZE + ((d >> 16) & 0xFFF) + ((b >> DIST_BITS) & ((1u << ((d >> 8) & 15)) - 1))];
                if (d & D_SPEC) {
                    r = -1;
                    goto done;
                }
            }
            size_t dist = ((d >> 16) & 0x7FFF) + (size_t)((b & ((1ull << (d & 31)) - 1)) >> ((d >> 8) & 15));
            b >>= (d & 31);
            nb -= (d & 31);
            size_t p_out = (size_t)(out - out0);
            if (dist > p_out + low) {
                r = -1;
                goto done;
            }
            if (p_out + HISTORY - dist < last_unk) last_unk = p_out + HISTORY + len;
            repeat_u16(out, dist, len);
            out += len;
        }
    if (growable && out >= lim) {
        r = 0;
        goto done;
    }
#endif

    for (;;) {
        if (check_clean && (size_t)(out - out0) >= last_unk) {
            r = 2;
            goto done;
        }
        if (growable && out >= lim) {
            r = 0;
            goto done;
        }
        if (in < in_fast) {
            b |= load64_le(in) << nb;
            in += (63 - nb) >> 3;
            nb |= 56;
        } else {
            while (nb <= 56) {
                if (in < in_end) b |= (uint64_t)*in++ << nb;
                else if (++over > 8) {
                    r = -1;
                    goto done;
                }
                nb += 8;
            }
        }
        uint32_t e = lit[b & LIT_MASK];
        if (e & E_SUB) e = lit[LIT_SIZE + ((e >> 16) & 0xFFF) + ((b >> LIT_BITS) & ((1u << ((e >> 8) & 15)) - 1))];
        if (e & E_LIT) {
            if (out >= out_end) {
                r = -1;
                goto done;
            }
            b >>= (e & 31);
            nb -= (e & 31);
            if (over * 8 > nb) {
                r = -1;
                goto done;
            }
            *out++ = (uint16_t)((e >> 16) & 0xFF);
            continue;
        }
        if (e & E_END) {
            b >>= (e & 31);
            nb -= (e & 31);
            r = over * 8 > nb ? -1 : 1;
            goto done;
        }
        if (e & E_BAD) {
            r = -1;
            goto done;
        }
        uint32_t len = ((e >> 16) & 0x1FF) + (uint32_t)((b & ((1ull << (e & 31)) - 1)) >> ((e >> 8) & 15));
        b >>= (e & 31);
        nb -= (e & 31);
        uint32_t d = dtab[b & DIST_MASK];
        if (d & D_SPEC) {
            if (!(d & D_SUB)) {
                r = -1;
                goto done;
            }
            d = dtab[DIST_SIZE + ((d >> 16) & 0xFFF) + ((b >> DIST_BITS) & ((1u << ((d >> 8) & 15)) - 1))];
            if (d & D_SPEC) {
                r = -1;
                goto done;
            }
        }
        size_t dist = ((d >> 16) & 0x7FFF) + (size_t)((b & ((1ull << (d & 31)) - 1)) >> ((d >> 8) & 15));
        b >>= (d & 31);
        nb -= (d & 31);
        size_t p_out = (size_t)(out - out0);
        if (over * 8 > nb || dist > p_out + low || len > (size_t)(out_end - out)) {
            r = -1;
            goto done;
        }
        if (p_out + HISTORY - dist < last_unk) last_unk = p_out + HISTORY + len;
        repeat_u16(out, dist, len);
        out += len;
    }

done:
    *pos = (size_t)(out - out0);
    *last_unk_io = last_unk;
    if (r >= 0) {
        size_t bit_pos = (size_t)(in - bs->data) * 8 + (size_t)over * 8;
        if (bit_pos < nb) return -1;
        bs->bit = bit_pos - nb;
        if (bs->bit > bs->end) return -1;
    }
    return r;
}

static bool part_block8(Bits *b, Part *p, const Decoder *dec, size_t *count, size_t limit, bool inherited, bool full)
{
    size_t n = *count, cut = p->cut;
    for (;;) {
        size_t cap = 2 * p->cap - cut;
        if (cap > limit) cap = limit;
        size_t pos = n - cut;
        size_t local_cap = cap - cut;
        bool growable = cap < limit;
        int r = inherited ? inflate_block8_hist(b, dec, narrow_bytes(p), &pos, local_cap, full, growable)
                          : inflate_block8_nohist(b, dec, narrow_bytes(p), &pos, local_cap, full, growable);
        n = cut + pos;
        if (r == 1) {
            *count = n;
            return true;
        }
        if (r < 0) return false;
        if (shares(p)) {  // there may be room enough without the other half
            if (!move_out(p->host ? p : p->lodger)) return false;
            continue;
        }
        size_t need = (n + OUT_MARGIN + cut + 1) / 2;
        if (need <= p->cap) need = p->cap + 1;
        if (!make_room(p, need, limit)) return false;
    }
}

// A spare block begins with its capacity.
static bool lay_by(Spares *s, uint16_t *raw, size_t cap)
{
    memcpy(raw, &cap, sizeof cap);
    for (int i = 0; i < 32; ++i) {
        uint16_t *none = NULL;
        if (atomic_compare_exchange_strong(&s->block[i], &none, raw)) return true;
    }
    return false;
}

static bool reuse(Spares *s, Part *p)
{
    for (int i = 0; s && i < 32; ++i) {
        uint16_t *raw = atomic_exchange(&s->block[i], NULL);
        if (!raw) continue;
        p->raw = raw;
        memcpy(&p->cap, raw, sizeof p->cap);
        return true;
    }
    return false;
}

// Reads the blocks of a part. It can pause before a block of clean bytes for
// the wide table, which then may be read elsewhere up to its end.
typedef enum { BETWEEN, INSIDE, AFTER } Place;
typedef enum { PART_FAILS = -1, PART_ENDS, PART_PAUSES, PART_MEETS } Progress;
typedef struct {
    Part *p;
    Bits b;
    size_t limit, n, next, last_unk;
    size_t trailer;  // the last place for the checksum, in bytes
    size_t meet;     // where another reader began, or 0
    bool first, last, narrow, final;
    bool symbols;  // paused in the part of 16-bit symbols
    Place place;
    Decoder dec;
} Reader;

// The extra alphabet above 255 represents bytes inherited from the
// unknown 32 KiB dictionary. Matches copy references just like literals,
// even when they overlap or the dependency spans many later blocks.
static bool open_part(Reader *r, const Split *s, Part *p, size_t end, bool first, bool last, bool narrow,
                      Spares *spares)
{
    r->p = p;
    r->b = (Bits){s->src.data, p->bit, end};
    r->limit = s->limit;
    r->trailer = s->src.len - 4;
    r->first = first;
    r->last = last;
    r->narrow = narrow;
    r->n = r->meet = 0;
    r->symbols = false;
    r->place = BETWEEN;
    if (r->b.bit >= end) return false;
    if (!p->raw && !reuse(spares, p)) {
        // Reserve headroom for compressible text, reducing costly moves
        // during parallel expansion. Keep speculative space bounded on
        // large members and for samples, whose window is short.
        bool dense = narrow && s->src.len <= (256u << 20);
        // Two halves in one block leave a gap, which costs addresses but no memory.
        size_t bits = end - r->b.bit, initial = bits / 16 * (narrow ? 4 : 5);
        if (dense && initial < s->share) initial = bits < s->share ? bits : s->share;
        if (initial < HISTORY) initial = HISTORY;
        if (!make_room(p, initial < s->limit ? initial : s->limit, s->limit)) return false;
        if (dense) mem_dense(p->raw);
    }
    p->compact = p->cut = SIZE_MAX;
    p->clean = false;
    p->has_clean_adler = false;
    r->last_unk = HISTORY;
    if (first) {
        p->cut = 0;
        p->clean = true;
        r->next = SIZE_MAX;
    } else {
        for (unsigned i = 0; i < HISTORY; ++i) p->raw[i] = (uint16_t)(i + 256);
        r->next = narrow ? (512u << 10) : HISTORY;
    }
    return true;
}

// The rest of a block, in symbols of 16 bits as long as unknown ones are around.
static bool symbol_block(Reader *r, bool *pause)
{
    Part *p = r->p;
    Decoder *dec = &r->dec;
    const size_t limit = r->limit;
    const bool stop = *pause;
    *pause = false;
    for (;;) {
        size_t cap = p->cap < limit ? p->cap : limit;
        int k = inflate_block16(&r->b, dec, p->raw + HISTORY, r->first ? 0 : HISTORY, &r->n, cap, &r->last_unk,
                                !r->first, cap < limit);
        if (k == 1) return true;
        if (k == 2) {
            if (!clean_window(p, r->n)) return false;
            r->next = SIZE_MAX;
#ifdef WIDE
            if (stop && dec->width == BINARY) return *pause = true;
#endif
            (void)stop;
            return part_block8(&r->b, p, dec, &r->n, limit, true, true);
        }
        if (k < 0) return false;
        if (shares(p)) {
            if (!move_out(p->host ? p : p->lodger)) return false;
            continue;
        }
        size_t need = r->n + OUT_MARGIN;
        if (need <= p->cap) need = p->cap + 1;
        if (!make_room(p, need, limit)) return false;
    }
}

// A block with codes, whose header has been read. False on error. Sets *pause
// instead of reading it if it suits a lane and the caller asks for that.
static bool coded_block(Reader *r, unsigned kind, bool *pause)
{
    Part *p = r->p;
    Decoder *dec = &r->dec;
    const size_t n = r->n, limit = r->limit;
    if (!read_tables(&r->b, kind, dec)) return false;
    if (n >= r->next) {
        if (p->cut == SIZE_MAX) {
            if (clean_window(p, n)) r->next = SIZE_MAX;
            else if (r->narrow) {
                if (narrow_window(p, n, dec->low)) r->next = n + (1u << 20);
                else r->next = n + (512u << 10);
            } else r->next = n + HISTORY;
        } else if (!p->clean) {
            if (compact_window(p, n)) r->next = SIZE_MAX;
            else r->next = n + (2u << 20);
        } else r->next = SIZE_MAX;
    }
    if (p->clean) {
        prepare(dec, true, !r->first || n >= HISTORY);
#ifdef WIDE
        if (*pause && dec->width == BINARY) return true;
#endif
        *pause = false;
        return part_block8(&r->b, p, dec, &r->n, limit, !r->first, true);
    }
    if (p->cut != SIZE_MAX) {
        *pause = false;
        if (p->compact == SIZE_MAX && (dec->low & p->reserved)) return false;
        prepare(dec, false, true);
        return part_block8(&r->b, p, dec, &r->n, limit, true, false);
    }
    prepare(dec, true, !r->first);
#ifdef WIDE
    if (*pause && dec->width == BINARY) return r->symbols = true;
#endif
    return symbol_block(r, pause);
}

static bool stored_block(Reader *r)
{
    Part *p = r->p;
    Bits *b = &r->b;
    const size_t n = r->n, limit = r->limit;
    b->bit = (b->bit + 7) & ~(size_t)7;
    unsigned k = pull(b, 16);
    if ((k ^ pull(b, 16)) != 65535 || b->bit + 8 * k > b->end) return false;
    const Byte *src = b->data + (b->bit >> 3);
    if (p->clean) {
        size_t cap = 2 * p->cap - p->cut;
        if (cap > limit) cap = limit;
        if (n + k > cap && (n + k > limit || !make_room(p, (n + k + p->cut + 1) / 2, limit))) return false;
        if (k) memcpy(narrow_bytes(p) + (n - p->cut), src, k);
    } else {
        if (p->cut != SIZE_MAX) return false;
        if (n + k > p->cap && !make_room(p, n + k, limit)) return false;
        for (unsigned i = 0; i < k; ++i) p->raw[HISTORY + n + i] = src[i];
    }
    r->n += k;
    b->bit += 8 * k;
    return true;
}

static Progress read_part(Reader *r, bool pause)
{
    Part *p = r->p;
    Bits *b = &r->b;
    for (;;) {
        if (r->place == BETWEEN) {
            if (r->meet && b->bit >= r->meet) return PART_MEETS;
            if (b->bit >= b->end) {
                p->len = r->n;
                return !r->last && b->bit == b->end ? PART_ENDS : PART_FAILS;
            }
            r->final = pull(b, 1);
            unsigned kind = pull(b, 2);
            if (kind == 3 || (r->final && !r->last) || b->bit > b->end) return PART_FAILS;
            if (!kind) {
                if (!stored_block(r)) return PART_FAILS;
            } else {
                bool stop = pause;
                if (!coded_block(r, kind, &stop)) return PART_FAILS;
                if (stop) {
                    r->place = INSIDE;
                    return PART_PAUSES;
                }
            }
        } else if (r->place == INSIDE) {
            bool stop = pause && r->symbols;
            if (!(r->symbols ? symbol_block(r, &stop) : part_block8(b, p, &r->dec, &r->n, r->limit, !r->first, true)))
                return PART_FAILS;
            r->symbols = false;
            if (stop) return PART_PAUSES;
        }
        r->place = BETWEEN;
        if (b->bit > b->end) return PART_FAILS;
        if (r->final) {
            // BFINAL determines the end of the zlib member. PDF Length
            // sometimes includes white space before endstream. The four
            // checksum bytes are adjacent to the final block in either
            // case, just as in the serial decoder.
            p->checksum_at = (b->bit + 7) / 8;
            p->len = r->n;
            return p->checksum_at <= r->trailer ? PART_ENDS : PART_FAILS;
        }
    }
}

static bool unpack_part(Split *s, int index, bool narrow)
{
    Reader r;
    Part *p = s->parts + index;
    bool last = index + 1 == s->count;
    return open_part(&r, s, p, last ? (s->src.len - 4) * 8 : p[1].bit, !index, last, narrow, s->spares) &&
           read_part(&r, false) == PART_ENDS;
}

#ifdef WIDE
// From a reader that paused inside a block to a lane and back. Symbols go a
// few KB at a time, then a look at them tells how many are still unknown.
static bool enter(Lane *l, const Reader *r)
{
    const Part *p = r->p;
    const size_t byte = r->b.bit >> 3, skip = r->b.bit & 7, end = r->b.end >> 3;
    if (byte + 16 >= end) return false;
    *l = (Lane){.b = load64_le(r->b.data + byte) >> skip,
                .nb = 56 - skip,
                .in = r->b.data + byte + 7,
                .wide = r->dec.wide,
                .lit = r->dec.lit,
                .dist = r->dec.dist,
                .in_fast = r->b.data + (end - 16),
                .lit_lim = 256};
    size_t cap;
    if (r->symbols) {
        cap = p->cap < r->limit ? p->cap : r->limit;
        cap = cap > OUT_MARGIN ? cap - OUT_MARGIN : 0;
        if (cap > r->n + 6144) cap = r->n + 6144;
        l->out = (Byte *)(p->raw + HISTORY + r->n);
        l->lim = (Byte *)(p->raw + HISTORY + cap);
    } else {
        cap = 2 * p->cap - p->cut;
        if (cap > r->limit) cap = r->limit;
        cap -= p->cut;
        Byte *out = narrow_bytes(r->p);
        l->out = out + (r->n - p->cut);
        l->lim = out + (cap > OUT_MARGIN ? cap - OUT_MARGIN : 0);
    }
    return true;
}

// Returns whether the lane has to be looked after: it did not get on, or its block ended.
static bool leave(const Lane *l, Reader *r, bool ended)
{
    Part *p = r->p;
    const size_t from = r->n;
    r->b.bit = (size_t)(l->in - r->b.data) * 8 - l->nb;
    r->place = ended ? AFTER : INSIDE;
    if (!r->symbols) {
        r->n = p->cut + (size_t)(l->out - narrow_bytes(p));
        return true;
    }
    const uint16_t *out = p->raw + HISTORY;
    r->n = (size_t)((const uint16_t *)(const void *)l->out - out);
    r->last_unk = still_unknown(out, from, r->n, r->last_unk);
    if (!ended && r->n >= r->last_unk && clean_window(p, r->n)) {
        r->next = SIZE_MAX;
        r->symbols = false;
    }
    if (ended) r->symbols = false;
    return ended || r->n == from;
}

#endif

// The document leaves memory behind the parts that are decoded.
static bool decoded(const Split *s, int index)
{
    size_t from = s->parts[index].bit / 8;
    size_t to = index + 1 == s->count ? s->src.len : s->parts[index + 1].bit / 8;
    if (to > from) mem_past(s->src.data + from, to - from);
    return true;
}

static bool unpack(void *context, int index, int slot)
{
    (void)slot;
    Split *s = context;
    const Part *p = s->parts + index;
    if (s->spares) atomic_fetch_sub(&s->spares->waiting, 1);
    if (!unpack_part(s, index, true) && (p->cut == SIZE_MAX || p->clean || !unpack_part(s, index, false))) return false;
    return decoded(s, index);
}

// Eight 16-way shuffles resolve the high half of the alphabet on AVX2.
// Two additional tables handle borrowed codes where needed. AArch64
// table extension preserves out-of-range bytes directly.
static inline void translate(Byte *out, const Byte *in, size_t count, const Byte *table, bool low)
{
    size_t i = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    __m256i lut[8];
    for (unsigned j = 0; j < 8; ++j)
        lut[j] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(table + 128 + 16 * j)));
    for (; i + 32 <= count; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(in + i));
        __m256i a = _mm256_slli_epi16(v, 3), b = _mm256_slli_epi16(v, 2), c = _mm256_slli_epi16(v, 1);
        __m256i k = _mm256_and_si256(v, _mm256_set1_epi8(15));
        __m256i pair[4];
        for (unsigned j = 0; j < 4; ++j)
            pair[j] = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut[2 * j], k), _mm256_shuffle_epi8(lut[2 * j + 1], k), a);
        __m256i x = _mm256_blendv_epi8(pair[0], pair[1], b);
        __m256i y = _mm256_blendv_epi8(pair[2], pair[3], b);
        __m256i r = _mm256_blendv_epi8(v, _mm256_blendv_epi8(x, y, c), v);
        if (low) {
            __m256i l = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)table));
            __m256i h = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(table + 16)));
            __m256i q = _mm256_blendv_epi8(_mm256_shuffle_epi8(l, k), _mm256_shuffle_epi8(h, k), a);
            __m256i small = _mm256_cmpeq_epi8(_mm256_and_si256(v, _mm256_set1_epi8(-32)), _mm256_setzero_si256());
            r = _mm256_blendv_epi8(r, q, small);
        }
        _mm256_storeu_si256((__m256i *)(out + i), r);
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    uint8x16x4_t lo = vld1q_u8_x4(table + 128), hi = vld1q_u8_x4(table + 192);
    for (; i + 16 <= count; i += 16) {
        uint8x16_t v = vld1q_u8(in + i);
        uint8x16_t x = low ? vqtbx2q_u8(v, vld1q_u8_x2(table), v) : v;
        x = vqtbx4q_u8(x, lo, vsubq_u8(v, vdupq_n_u8(128)));
        vst1q_u8(out + i, vqtbx4q_u8(x, hi, vsubq_u8(v, vdupq_n_u8(192))));
    }
#endif
    (void)low;
    for (; i < count; ++i) out[i] = table[in[i]];
}

static void resolve_wide(Byte *out, const uint16_t *in, size_t count, const Byte *table)
{
    size_t j = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    const __m256i hi = _mm256_set1_epi16((short)0xFF00);
    for (; j + 32 <= count; j += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(in + j));
        __m256i b = _mm256_loadu_si256((const __m256i *)(in + j + 16));
        if (_mm256_testz_si256(_mm256_or_si256(a, b), hi)) {
            __m256i p = _mm256_packus_epi16(a, b);
            p = _mm256_permute4x64_epi64(p, 0xD8);
            _mm256_storeu_si256((__m256i *)(out + j), p);
        } else {
            for (size_t k = 0; k < 32; ++k) out[j + k] = table[in[j + k]];
        }
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    for (; j + 16 <= count; j += 16) {
        uint16x8_t a = vld1q_u16(in + j);
        uint16x8_t b = vld1q_u16(in + j + 8);
        if (vmaxvq_u16(vorrq_u16(a, b)) < 256) {
            vst1q_u8(out + j, vcombine_u8(vmovn_u16(a), vmovn_u16(b)));
        } else {
            for (size_t k = 0; k < 16; ++k) out[j + k] = table[in[j + k]];
        }
    }
#endif
    for (; j < count; ++j) out[j] = table[in[j]];
}

static bool resolve_part(void *context, int index, int slot)
{
    (void)slot;
    Split *s = context;
    Part *p = s->parts + index;
    const uint16_t *in = p->raw + HISTORY;
    const Byte *table = p->translate;
    uint32_t adler = 1;
    size_t wide = p->cut == SIZE_MAX ? p->len : p->cut;
    // Whoever only looks at the bytes gets a clean part where it was decoded:
    // translate the short wide prefix directly before narrow_bytes(p) in reverse
    // chunks so the clean tail needs zero bytes copied. Combine with worker-side
    // Adler-32 so the main thread never re-scans the clean tail.
    if (!p->dest && p->clean) {
        Byte *out = narrow_bytes(p) - wide;
        for (size_t i = wide; i > 0;) {
            size_t chunk = i > 4096 ? 4096 : i;
            i -= chunk;
            resolve_wide(out + i, in + i, chunk, table);
        }
        p->dest = out;
        if (p->has_clean_adler) {
            uint32_t aw_ab = wide ? checksum(1, out, wide) : 1;
            uint32_t aw = aw_ab & 65535, bw = aw_ab >> 16;
            uint32_t ac = p->clean_adler & 65535, bc = p->clean_adler >> 16;
            uint32_t rem = (uint32_t)((p->len - wide) % 65521);
            uint32_t sum = (aw + ac + 65520) % 65521;
            uint32_t weighted = (uint32_t)((bw + bc + (uint64_t)rem * (aw + 65520)) % 65521);
            p->adler = (weighted << 16) | sum;
        } else {
            p->adler = checksum(1, out, p->len);
        }
        return true;
    }
    if (!p->dest) p->dest = (Byte *)p->raw;
    for (size_t i = 0; i < wide;) {
        size_t count = wide - i;
        if (count > 65536) count = 65536;
        Byte *out = p->dest + i;
        resolve_wide(out, in + i, count, table);
        adler = checksum(adler, out, count);
        i += count;
    }
    if (wide < p->len) {
        const Byte *packed = narrow_bytes(p);
        if (p->clean) {
            adler = sum_bytes(adler, packed, p->len - wide, p->dest + wide, NULL);
        } else {
            Byte dictionary[256];
            for (int j = 0; j < 256; ++j) dictionary[j] = table[p->expand[j]];
            size_t mid = p->compact < p->len ? p->compact : p->len;
            for (size_t i = 0; i < mid - wide;) {
                size_t count = mid - wide - i;
                if (count > 65536) count = 65536;
                Byte *out = p->dest + wide + i;
                translate(out, packed + i, count, dictionary, p->reserved != 0);
                adler = checksum(adler, out, count);
                i += count;
            }
            if (mid < p->len) {
                Byte lut[16] = {0};
                for (unsigned j = 0; j < p->nrefs; ++j) lut[j] = table[p->refs[j]];
                const Byte *src = packed + (mid - wide);
                Byte *out = p->dest + mid;
                adler = sum_bytes(adler, src, p->len - mid, out, p->nrefs ? lut : NULL);
            }
        }
    }
    p->adler = adler;
    return true;
}

typedef struct {
    Split *source;
    Ticket search, read, resolve;
    bool resolved;
} Pending;
struct FlateFlow {
    Pool *pool;
    Part *parts;
    Split members[MAX_PARTS];
    Pending *jobs;
    Byte *tables;
    size_t total, limit;
    int streams, count, queued, searched, prepared, consumed;
    bool sliding;
    Job read;
    Spares spares;
};

static bool can_split(Bytes src, size_t limit, Pool *pool)
{
#ifdef EMIPDF_NO_PARALLEL_FLATE
    return false;
#endif
    return src.len >= (512u << 10) && src.len < SIZE_MAX / 8 && limit >= 65536 && pool_threads(pool) >= 2 &&
           (src.data[0] & 15) == 8 && src.data[0] <= 0x78 && !(src.data[1] & 32) &&
           (src.data[0] * 256 + src.data[1]) % 31 == 0;
}

static int splits(Bytes src, size_t limit, Pool *pool)
{
    if (src.len > (size_t)1 << 30 || !can_split(src, limit, pool)) return 0;
    int n = (int)(src.len / (256u << 10));
    if (n > 3 * pool_threads(pool)) n = 3 * pool_threads(pool);
    if (n > MAX_PARTS) n = MAX_PARTS;
    return n;
}

static bool verify_parts(const Split *s)
{
    uint32_t sum = 1, weighted = 0;
    for (int i = 0; i < s->count; ++i) {
        const Part *p = s->parts + i;
        uint32_t a = p->adler & 65535, b = p->adler >> 16;
        weighted = (uint32_t)((weighted + b + (p->len % 65521) * (sum + 65520)) % 65521);
        sum = (sum + a + 65520) % 65521;
    }
    size_t at = s->parts[s->count - 1].checksum_at;
    if (at < 2 || at > s->src.len - 4) return false;
    const Byte *z = s->src.data + at;
    return ((weighted << 16) | sum) == ((uint32_t)z[0] << 24 | (uint32_t)z[1] << 16 | (uint32_t)z[2] << 8 | z[3]);
}

static void bind_window(Part *p, Byte *history)
{
    if (p->cut == SIZE_MAX) {
        const uint16_t *tail = p->raw + p->len;
        for (unsigned j = 0; j < HISTORY; ++j) history[j] = p->translate[tail[j]];
    } else if (p->clean) {
        const Byte *tail = narrow_bytes(p) + (p->len - p->cut) - HISTORY;
        memcpy(history, tail, HISTORY);
    } else {
        const Byte *tail = narrow_bytes(p) + (p->len - p->cut) - HISTORY;
        if (p->compact == SIZE_MAX) {
            for (unsigned j = 0; j < HISTORY; ++j) history[j] = p->translate[p->expand[tail[j]]];
        } else {
            for (unsigned j = 0; j < HISTORY; ++j)
                history[j] = tail[j] < 128 ? tail[j] : p->translate[p->refs[tail[j] - 128]];
        }
    }
}

#ifdef WIDE
// Append what b has read to a. The history b did not know are a's last bytes.
// A lodger's bytes move towards them, never beyond the place they are read from.
static bool join(Reader *a, Part *q)
{
    Part *p = a->p;
    const size_t total = a->n + q->len, wide = q->cut == SIZE_MAX ? q->len : q->cut;
    const size_t need = (total + p->cut + 1) / 2;
    if (q->host && need > p->whole && !move_out(q)) return false;
    if (q->host) p->cap = p->whole;
    if (total > a->limit || (need > p->cap && !make_room(p, need, a->limit))) return false;
    Byte table[256 + HISTORY], *out = narrow_bytes(p) + (a->n - p->cut);
    for (unsigned j = 0; j < 256; ++j) table[j] = (Byte)j;
    memcpy(table + 256, out - HISTORY, HISTORY);
    uint32_t adler = checksum(1, narrow_bytes(p), a->n - p->cut);
    for (size_t i = 0; i < wide; i += 65536) {
        const size_t count = wide - i < 65536 ? wide - i : 65536;
        resolve_wide(out + i, q->raw + HISTORY + i, count, table);
        adler = checksum(adler, out + i, count);
    }
    if (wide < q->len)
        adler = sum_bytes(adler, (const Byte *)(q->raw + HISTORY + wide) + HISTORY, q->len - wide, out + wide, NULL);
    p->clean_adler = adler;
    p->has_clean_adler = true;
    p->checksum_at = q->checksum_at;
    p->len = total;
    return true;
}

// Puts the second half behind the first in the same memory and divides what is
// free between them by the length of their input, with some more for the
// 16-bit symbols of the second. If that was wrong, make_room() moves it out.
static void lodge(const Reader *a, Part *q)
{
    enum { MORE = 1 << 17 };
    Part *p = a->p;
    // Places in symbols of 16 bits.
    size_t at = p->cut == SIZE_MAX ? HISTORY + HISTORY / 2 + a->n + MORE
                                   : p->cut + HISTORY + HISTORY / 2 + (a->n - p->cut) / 2 + 1;
    if (at + 3 * SLACK + MORE > p->cap) return;
    const double share = (double)(q->bit - a->b.bit) / (double)(a->b.end - a->b.bit);
    at = (at + SLACK + (size_t)(share * (double)(p->cap - at - 2 * SLACK - MORE))) & ~(size_t)31;
    q->raw = p->raw + at;
    q->cap = p->cap - at;
    q->host = p;
    p->lodger = q;
    p->whole = p->cap;
    p->cap = at - SLACK;
}

static void drop_half(Part *q)
{
    if (q->host) leave_host(q);
    mem_free(q->raw);
    q->raw = NULL;
}

// The rest of a part in two halves at the same time, by one thread. The second
// one begins where a block seems to begin. That is certain when the first
// arrives there between two blocks. Otherwise the first reads on alone.
static Progress read_halves(const Split *s, Reader *a)
{
    const size_t left = a->b.end - a->b.bit;
    Progress k = PART_PAUSES, m = PART_FAILS;
    Part q = {0};
    Reader b;
    if (left >= (size_t)4 << 20) {
        const size_t start = a->b.bit + left / 2;
        q.bit = find_block(s->src, start, start + ((size_t)1 << 20), a->b.end);
        if (q.bit) lodge(a, &q);
        if (q.bit && open_part(&b, s, &q, a->b.end, false, a->last, false, NULL)) {
            a->meet = q.bit;
            m = read_part(&b, true);
        }
    }
    while (k == PART_PAUSES && m == PART_PAUSES) {
        Lane la, lb, *stopped;
        if (!enter(&la, a)) k = read_part(a, true);
        else if (!enter(&lb, &b)) m = read_part(&b, true);
        else {
            int r;
            if (a->symbols) r = b.symbols ? run_lanes_16(&la, &lb, &stopped) : run_lanes_8_16(&lb, &la, &stopped);
            else r = b.symbols ? run_lanes_8_16(&la, &lb, &stopped) : run_lanes(&la, &lb, &stopped);
            const bool first = stopped == &la;
            const bool see_a = leave(&la, a, r == 1 && first), see_b = leave(&lb, &b, r == 1 && !first);
            if (first && r < 0) k = PART_FAILS;
            else if (r < 0) m = PART_FAILS;
            else if (first && see_a) k = read_part(a, true);
            else if (!first && see_b) m = read_part(&b, true);
        }
    }
    if (m == PART_FAILS) {
        a->meet = 0;
        drop_half(&q);
    }
    if (k == PART_PAUSES) k = read_part(a, false);
    if (k == PART_MEETS) {
        // The history of the second must be known now.
        const bool right = a->b.bit == a->meet && a->p->clean;
        if (right && m == PART_PAUSES) m = read_part(&b, false);
        if (right && m == PART_ENDS) k = join(a, &q) ? PART_ENDS : PART_FAILS;
        else {
            a->meet = 0;
            drop_half(&q);
            k = read_part(a, false);
        }
    }
    drop_half(&q);
    return k;
}
#endif

static bool binary_chunk(void *context, int index, int slot)
{
    (void)slot;
    Split *s = context;
    atomic_fetch_sub(&s->spares->waiting, 1);
    Reader r;
    Part *p = s->parts + index;
    const bool last = index + 1 == s->count;
    if (!open_part(&r, s, p, last ? (s->src.len - 4) * 8 : p[1].bit, !index, last, false, s->spares)) return false;
    Progress k = read_part(&r, true);
#ifdef WIDE
    if (k == PART_PAUSES) k = read_halves(s, &r);
#endif
    if (k != PART_ENDS) return false;
    if (p->clean && !p->has_clean_adler && p->len > p->cut) {
        // Checksum the resolved clean tail on the worker while it is still hot in L2/L3.
        p->clean_adler = checksum(1, narrow_bytes(p), p->len - p->cut);
        p->has_clean_adler = true;
    }
    return decoded(s, index);
}

// Look for boundaries a few parts ahead of the window, which else waits for them.
static void search(FlateFlow *f)
{
    for (; f->searched < f->count && f->searched < f->queued + 4; ++f->searched) {
        Pending *job = f->jobs + f->searched;
        Split *s = job->source;
        int index = (int)(f->parts + f->searched - s->parts);
        if (index + 1 < s->count) submit(f->pool, &job->search, locate, s, index, true);
        else job->search = (Ticket){.done = true, .valid = true};
    }
}

typedef enum { TEXT_PARTS, FINE_PARTS, LENT_PARTS, BINARY_PARTS } Delivery;

static FlateFlow *launch(const Bytes *input, int streams, size_t limit, Pool *pool, int *count, Delivery mode)
{
    bool sliding = mode == BINARY_PARTS;
    bool fine = mode == FINE_PARTS || mode == LENT_PARTS;
    if (streams < 1 || streams > MAX_PARTS) return NULL;
    int n = 0, sizes[MAX_PARTS];
    if (sliding) {
        if (streams != 1 || input->len > (size_t)8 << 30 || !can_split(*input, limit, pool)) return NULL;
        n = (int)(input->len >> 21);
        if (n < 2) n = 2;
        sizes[0] = n;
    } else
        for (int k = 0; k < streams; ++k) {
            sizes[k] = splits(input[k], limit, pool);
            if (sizes[k] && fine) {
                // Smaller parts of a huge stream bound the text held at a time.
                size_t all = 0;
                for (int j = 0; j < streams; ++j) all += input[j].len;
                int small = (int)(input[k].len >> 20);
                int fair = 1 + (int)((double)(MAX_PARTS - streams) * (double)input[k].len / (double)all);
                if (sizes[k] < small) sizes[k] = small;
                if (sizes[k] > fair) sizes[k] = fair;
            }
            if (streams > 1) {
                // Independent streams already supply parallel work. Avoid
                // repeating dictionary setup for short pieces in each one.
                int wanted = 1 + (int)(input[k].len >> 20);
                if (sizes[k] > wanted) sizes[k] = wanted;
            }
            if (!sizes[k] || sizes[k] > MAX_PARTS - n) return NULL;
            n += sizes[k];
        }
    FlateFlow *f = mem_zero(1, sizeof *f);
    if (!f) return NULL;
    // A caller borrowing fragments for its own parallel jobs keeps
    // fewer decoders in flight. A reader consuming a stream of marks
    // needs all the workers preparing the next fragments.
    bool small = sliding || mode == LENT_PARTS;
#ifdef WIDE
    enum { FEW = 7 };  // parts of a binary stream; each takes half as long as elsewhere
#else
    enum { FEW = 8 };
#endif
    int first = pool_threads(pool), window = small ? (first < FEW ? first : FEW) : first + first / 2;
    bool bounded = n > (small ? window : 4 * first);
    int ahead = !bounded && n > 2 * first ? (first + 3) / 4 : 0;
    f->pool = pool;
    f->limit = limit;
    f->streams = streams;
    f->count = n;
    f->queued = bounded ? window : n;
    f->sliding = sliding;
    f->read = sliding ? binary_chunk : unpack;
    atomic_init(&f->spares.waiting, n);
    // A table is free again as soon as its part is consumed.
    int slots = bounded ? window + 1 : n;
    f->parts = mem_zero(n, sizeof(Part));
    f->jobs = mem_zero(n, sizeof(Pending));
    f->tables = mem_new(slots, 256 + HISTORY);
    if (!f->parts || !f->jobs || !f->tables) goto fail;
    for (int i = 0; i < n; ++i) {
        Byte *table = f->parts[i].translate = f->tables + (size_t)(i % slots) * (256 + HISTORY);
        if (i < slots)
            for (int j = 0; j < 256; ++j) table[j] = (Byte)j;
    }
    // Each member has its own dictionary, final bit and checksum. Only
    // scheduling, the total expansion bound and output order are shared.
    int offset = 0;
    for (int k = 0; k < streams; ++k) {
        Split *s = f->members + k;
        *s = (Split){input[k], limit, f->parts + offset, sizes[k], &f->spares, RESERVED / n};
        if (sliding && s->limit > (96u << 20)) s->limit = 96u << 20;
        s->parts[0].bit = 16;
        int ends = f->queued - offset;
        if (ends > s->count - 1) ends = s->count - 1;
        if (ends > 0 && !parallel(pool, ends, locate, s)) goto fail;
        for (int i = 0; i < sizes[k]; ++i) f->jobs[offset++].source = s;
    }
    f->searched = f->queued;
    if (!begin_stream(pool)) goto fail;
    // Keep the first wave in order to feed the interpreter. Start a few
    // tail blocks next. A slow expansion there would otherwise leave
    // little other work available while the interpreter waits for it.
    for (int k = 0; k < f->queued; ++k) {
        int i = k < first ? k : k < first + ahead ? n - 1 - (k - first) : k - ahead;
        Split *s = f->jobs[i].source;
        submit(pool, &f->jobs[i].read, f->read, s, (int)(f->parts + i - s->parts), false);
    }
    search(f);
    *count = n;
    return f;
fail:
    mem_free(f->tables);
    mem_free(f->jobs);
    mem_free(f->parts);
    mem_free(f);
    return NULL;
}

FlateFlow *flate_start(const Bytes *input, int streams, size_t limit, Pool *pool, int *count)
{ return launch(input, streams, limit, pool, count, TEXT_PARTS); }

FlateFlow *flate_fine(const Bytes *input, int streams, size_t limit, Pool *pool, int *count)
{ return launch(input, streams, limit, pool, count, FINE_PARTS); }

FlateFlow *flate_lend(Bytes in, size_t limit, Pool *pool, int *count)
{ return launch(&in, 1, limit, pool, count, LENT_PARTS); }

FlateFlow *flate_window(Bytes in, size_t limit, Pool *pool, int *count)
{ return launch(&in, 1, limit, pool, count, BINARY_PARTS); }

// Finish the next part and let the window move on by one.
static Part *advance(FlateFlow *f)
{
    if (f->consumed >= f->count) return NULL;
    while (f->prepared < f->queued) {
        int i = f->prepared;
        if (i > f->consumed && !ready(f->pool, &f->jobs[i].read)) break;
        if (!receive_ticket(f->pool, &f->jobs[i].read)) return NULL;
        Part *p = f->parts + i;
        Split *s = f->jobs[i].source;
        int index = (int)(p - s->parts);
        if (p->len < HISTORY || p->len > f->limit - f->total) return NULL;
        f->total += p->len;
        // Transfer the tail before admitting any in-place writes. The
        // next worker may still be unpacking but never uses this table.
        if (index + 1 < s->count) bind_window(p, p[1].translate + 256);
        if (!f->sliding) p->dest = (Byte *)p->raw;
        // The part needed now is finished here: waiting for it, this thread
        // could pick up the long decoding of a later one.
        if (i == f->consumed) {
            if (!resolve_part(s, index, 0)) return NULL;
            f->jobs[i].resolved = true;
        } else submit(f->pool, &f->jobs[i].resolve, resolve_part, s, index, true);
        ++f->prepared;
    }
    int i = f->consumed;
    if (!f->jobs[i].resolved && !receive_ticket(f->pool, &f->jobs[i].resolve)) return NULL;
    if (f->queued < f->count) {
        Pending *job = f->jobs + f->queued;
        if (!receive_ticket(f->pool, &job->search)) return NULL;
        submit(f->pool, &job->read, f->read, job->source, (int)(f->parts + f->queued - job->source->parts), false);
        ++f->queued;
        search(f);
    }
    ++f->consumed;
    return f->parts + i;
}

bool flate_next(FlateFlow *f, Buffer *dst, bool *first)
{
    if (dst->data || f->sliding) return false;
    Part *p = advance(f);
    if (!p) return false;
    if (first) *first = p == f->jobs[p - f->parts].source->parts;
    *dst = (Buffer){(Byte *)p->raw, p->len, 2 * (p->cap + SLACK)};
    p->raw = NULL;
    return true;
}

bool flate_borrow(FlateFlow *f, Bytes *part, Buffer *memory)
{
    if (memory->data || !f->sliding) return false;
    Part *p = advance(f);
    if (!p) return false;
    *part = (Bytes){p->dest, p->len};
    *memory = (Buffer){(Byte *)p->raw, p->len, 2 * (p->cap + SLACK)};
    p->raw = NULL;
    return true;
}

void flate_recycle(FlateFlow *f, Buffer *b)
{
    size_t cap = b->cap / 2;
    if (f && cap > 2 * SLACK && atomic_load(&f->spares.waiting) > 0) {
        if (lay_by(&f->spares, (uint16_t *)(void *)b->data, cap - SLACK)) {
            *b = (Buffer){0};
            return;
        }
    }
    discard(b);
}

bool flate_end(FlateFlow *f)
{
    if (!f) return false;
    bool ok = finish_stream(f->pool) && f->consumed == f->count;
    for (int k = 0; k < f->streams && ok; ++k) ok = verify_parts(f->members + k);
    for (int i = f->consumed; i < f->count; ++i) mem_free(f->parts[i].raw);
    for (int i = 0; i < 32; ++i) mem_free(f->spares.block[i]);
    mem_free(f->tables);
    mem_free(f->jobs);
    mem_free(f->parts);
    mem_free(f);
    return ok;
}

static bool parallel_decode(Bytes src, Buffer *out, size_t limit, Pool *pool)
{
    int n = splits(src, limit, pool);
    if (!n) return false;
    size_t before = out->len;
    if (before >= limit) return false;
    Split split = {
        .src = src, .limit = limit - before, .count = n, .parts = mem_zero(n, sizeof(Part)), .share = RESERVED / n};
    Part *part = split.parts;
    Byte *tables = mem_zero((size_t)n * (256 + HISTORY), 1);
    if (!part || !tables) {
        mem_free(tables);
        mem_free(part);
        return false;
    }
    for (int i = 0; i < n; ++i) {
        part[i].translate = tables + (size_t)i * (256 + HISTORY);
        for (unsigned j = 0; j < 256; ++j) part[i].translate[j] = (Byte)j;
    }
    part->bit = 16;
    bool ok = parallel(pool, n - 1, locate, &split);
    if (ok) ok = parallel(pool, n, unpack, &split);
    size_t total = 0;
    for (int i = 0; i < n && ok; ++i) {
        Part *p = part + i;
        if (p->len > limit - before - total || p->len < HISTORY) {
            ok = false;
            break;
        }
        total += p->len;
        if (i) bind_window(p - 1, p->translate + 256);
    }
    if (ok) ok = reserve(out, before + total, limit);
    if (ok) {
        size_t offset = before;
        for (int i = 0; i < n; ++i) {
            part[i].dest = out->data + offset;
            offset += part[i].len;
        }
        ok = parallel(pool, n, resolve_part, &split);
        if (ok) ok = verify_parts(&split);
        if (ok) out->len = before + total;
    }
    for (int i = 0; i < n; ++i) mem_free(part[i].raw);
    mem_free(tables);
    mem_free(part);
    return ok;
}

bool flate(Bytes in, Buffer *out, size_t limit, Pool *pool)
{
    if (out->len || out->cap > limit) return false;
    if (parallel_decode(in, out, limit, pool)) return true;
    Output o = {.buf = out, .limit = limit, .adler = 1};
    return decode(in, &o);
}

bool flate_append(Bytes in, Buffer *out, size_t limit, Pool *pool)
{
    if (out->len > limit) return false;
    if (!out->len) return flate(in, out, limit, pool);
    if (parallel_decode(in, out, limit, pool)) return true;
    Buffer b = {0};
    Output o = {.buf = &b, .limit = limit - out->len, .adler = 1};
    bool ok = decode(in, &o) && append(out, b.data, b.len, limit);
    discard(&b);
    return ok;
}

size_t flate_peek(Bytes in, Byte *scratch, size_t cap)
{
    if (!cap || !scratch) return 0;
    // The limit equals the supplied capacity, so reserve cannot grow it.
    Buffer view = {.data = scratch, .cap = cap};
    Output o = {.buf = &view, .limit = cap, .adler = 1};
    (void)decode(in, &o);
    return view.len;
}

bool flate_send(Bytes in, Sink sink, void *ctx, size_t limit)
{
    if (!sink) return false;
    Buffer b = {0};
    Output o = {.buf = &b, .limit = limit, .sink = sink, .ctx = ctx, .adler = 1};
    bool ok = decode(in, &o);
    discard(&b);
    return ok;
}

bool flate_give(Bytes in, Keeper keep, void *ctx, size_t limit)
{
    if (!keep) return false;
    Buffer b = {0};
    Output o = {.buf = &b, .limit = limit, .keep = keep, .ctx = ctx, .adler = 1};
    bool ok = decode(in, &o);
    ok = keep(ctx, (Bytes){0}, &b) && ok;
    discard(&b);
    return ok;
}

#ifdef WIDE
bool flate_block(FlateBlock *t, const Byte *len, unsigned nl, unsigned nd)
{
    Codes lit, dist;
    Width width = TEXT;
    return build_table(t->lit, LIT_BITS, LIT_ROOM, &lit, len, (int)nl, false) &&
           build_table(t->dist, DIST_BITS, DIST_ROOM, &dist, len + nl, (int)nd, true) &&
           enter_tokens(t->tokens, &lit, &dist, true, &width);
}

static inline __attribute__((always_inline)) void steps(FlateStep *s, const unsigned unit)
{
    const Lane l = {.wide = s->block->tokens, .lit = s->block->lit, .dist = s->block->dist, .lit_lim = 256};
    uint64_t b = s->hold, nb = s->have;
    const Byte *in = s->in;
    Byte *out = s->out;
    uint16_t pair[32] = {0};
    if (in > s->safe || out >= s->limit) return;
    refill(&b, &nb, &in);
    size_t at = b & WIDE_MASK;
    uint64_t v = l.wide[at];
    for (unsigned turn = 0; (turn & 1) || (in <= s->safe && out < s->limit); ++turn) {
        if (!(turn & 1)) refill(&b, &nb, &in);
        if (__builtin_expect(!v, 0)) {
            const uint64_t was = b, had = nb;
            const Byte *from = in;
            size_t dist = 0;
            uint32_t len = 0;
            if (odd_token(&l, &b, &nb, &in, &dist, &len) || dist * unit > (size_t)(out - s->base)) {
                b = was;
                nb = had;
                in = from;
                break;
            }
            if (dist) {
                if (unit == 1) copy_far(out, dist, len);
                else repeat_u16((uint16_t *)(void *)out, dist, len);
                out += (size_t)len * unit;
            } else {
                const uint16_t one = (uint16_t)len;
                memcpy(out, &one, unit);
                out += unit;
            }
            turn |= 1;  // it may have been a long one: look at the room again
        } else {
            uint64_t far;
            memcpy(&far, reach_text + (v >> 16 & 511), 8);
            const size_t dist = (uint16_t)far + ((b >> (v >> 8 & 63)) & far >> 48), len = v >> 25;
            if (__builtin_expect(dist * unit > (size_t)(out - s->base), 0)) break;
            __asm__("" : "+r"(at));  // apart from the address of the look-up
            b >>= v & 63;
            take_bits(&nb, v);
            const bool own = dist - 1 < len - 1;  // overlaps itself
            if (unit == 1) {
                if (__builtin_expect(own, 0)) copy_far(out, dist, (uint32_t)len);
                else vst1q_u8_x2(out, vld1q_u8_x2(dist ? out - dist : (const Byte *)l.wide + 1 + 4 * at));
            } else {
                uint16_t *to = (uint16_t *)(void *)out;
                vst1q_u16(pair, vmovl_u8(vcreate_u8(v >> 8)));
                if (__builtin_expect(own, 0)) repeat_u16(to, dist, (unsigned)len);
                else vst1q_u16_x4(to, vld1q_u16_x4(dist ? to - dist : pair));
            }
            out += len * unit;
        }
        at = b & WIDE_MASK;
        v = l.wide[at];
    }
    s->in = in - (nb >> 3);
    s->have = nb & 7;
    s->hold = b & ((1u << (nb & 7)) - 1);
    s->out = out;
}

void flate_steps(FlateStep *s, unsigned unit)
{
    if (unit == 1) steps(s, 1);
    else steps(s, 2);
}

#else
bool flate_block(FlateBlock *block, const Byte *len, unsigned nl, unsigned nd)
{
    (void)block;
    (void)len;
    (void)nl;
    (void)nd;
    return false;
}

void flate_steps(FlateStep *s, unsigned unit)
{
    (void)s;
    (void)unit;
}
#endif

bool predict_row(Byte *row, const Byte *prior, size_t len, int stride, int kind)
{
    if (stride < 1 || (size_t)stride > len || kind < 0 || kind > 4) return false;
    if (!kind) return true;
    size_t st = (size_t)stride;
    if (kind == 2) {
        if (prior)
            for (size_t i = 0; i < len; ++i) row[i] += prior[i];
        return true;
    }
    if (kind == 1 || (!prior && kind == 4)) {
        for (size_t i = st; i < len; ++i) row[i] += row[i - st];
        return true;
    }
    if (kind == 3) {
        if (!prior) {
            for (size_t i = st; i < len; ++i) row[i] = (Byte)(row[i] + (row[i - st] >> 1));
        } else {
            for (size_t i = 0; i < st; ++i) row[i] = (Byte)(row[i] + (prior[i] >> 1));
            for (size_t i = st; i < len; ++i) row[i] = (Byte)(row[i] + ((row[i - st] + prior[i]) >> 1));
        }
        return true;
    }
    for (size_t i = 0; i < st; ++i) row[i] += prior[i];
    for (size_t i = st; i < len; ++i) {
        int a = row[i - st], b = prior[i], c = prior[i - st];
        int pa = b - c, pb = a - c, pc = pa + pb;
        if (pa < 0) pa = -pa;
        if (pb < 0) pb = -pb;
        if (pc < 0) pc = -pc;
        row[i] = (Byte)(row[i] + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c));
    }
    return true;
}
