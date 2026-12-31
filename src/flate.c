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

// The head of a dynamic block: how many codes there are, and the runs of their lengths by the next
// seven bits. Every entry is a run: bits 0..3 of the code and its count together, 4..7
// of the code, 8..15 the mask of the count's bits, 16..23 the count without them, 24..27 the length
// that is repeated, or bit 28: the one before. 0: no code.
typedef struct {
    unsigned nl, nd;
    uint32_t entry[128];
} Runs;

static bool read_runs(Bits *b, Runs *runs)
{
    static const Byte order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    if (b->bit + 14 > b->end) return false;
    runs->nl = pull(b, 5) + 257;
    runs->nd = pull(b, 5) + 1;
    unsigned nc = pull(b, 4) + 4;
    if (runs->nl > 286 || runs->nd > 32) return false;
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
    memset(runs->entry, 0, sizeof runs->entry);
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
        for (uint32_t k = c; k < 128; k += 1u << l) runs->entry[k] = e;
    }
    return true;
}

// The bits from here on, 57 at least where there are so many.
static inline uint64_t load_bits(const Bits *b)
{
    const size_t byte = b->bit >> 3;
    return byte + 8 <= (b->end + 7) >> 3 ? load64_le(b->data + byte) >> (b->bit & 7) : look(b);
}

static bool read_dynamic_lens(Bits *b, Byte *lens, unsigned *nl_out, unsigned *nd_out)
{
    Runs runs;
    if (!read_runs(b, &runs)) return false;
    const unsigned total = runs.nl + runs.nd;
    unsigned i = 0;
    uint32_t before = 16;  // no length yet
    uint64_t w = 0;
    // Four runs of up to 14 bits fit into what is left of a word.
    for (unsigned turn = 0; i < total; ++turn) {
        if (!(turn & 3)) {
            if (b->bit >= b->end) return false;
            w = load_bits(b);
        }
        const uint32_t e = runs.entry[w & 127];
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
        b->bit += e & 15;
    }
    if (!lens[256] || b->bit > b->end) return false;
    *nl_out = runs.nl;
    *nd_out = runs.nd;
    return true;
}

// Is this the head of a block as a writer makes it? Most others soon have too many short codes.
static bool valid_dynamic(Bits *b)
{
    enum { ALL = 1 << 15 };  // the space of a complete code
    Runs runs;
    if (!read_runs(b, &runs)) return false;
    const unsigned total = runs.nl + runs.nd;
    uint32_t before = 16, space[2] = {0}, number[2] = {0};
    bool ends = false, matches = false;
    uint64_t w = 0;
    for (unsigned i = 0, turn = 0; i < total; ++turn) {
        if (!(turn & 3)) {
            if (b->bit >= b->end) return false;
            w = load_bits(b);
        }
        const uint32_t e = runs.entry[w & 127];
        if (!e) return false;
        const unsigned run = (e >> 16 & 255) + ((unsigned)(w >> (e >> 4 & 15)) & (e >> 8 & 255));
        const uint32_t v = e >> 28 ? before : e >> 24;
        if (v > 15 || run > total - i) return false;
        if (v) {
            const unsigned first = i >= runs.nl ? 0 : run < runs.nl - i ? run : runs.nl - i;
            number[0] += first;
            number[1] += run - first;
            space[0] += first << (15 - v);
            space[1] += (run - first) << (15 - v);
            if (space[0] > ALL || space[1] > ALL) return false;
            ends |= i <= 256 && i + first > 256;
            matches |= i + first > 257;
        }
        i += run;
        before = v;
        w >>= e & 15;
        b->bit += e & 15;
    }
    // There may be a single distance, or none if there are no matches.
    return ends && b->bit <= b->end && space[0] == ALL &&
           (space[1] == ALL || (number[1] == 1 && space[1] == ALL / 2) || (!number[1] && !matches));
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
    size_t from;  // what is before that in the buffer is not of this stream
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
    o->adler = checksum(o->adler, v->data + o->from, n - o->from);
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
        Byte *const own = v->data + o->from;
        size_t len = v->len - o->from;
        int r = use_fast ? inflate_block8_nohist(b, dec, own, &len, cap - o->from, true, growable)
                         : inflate_block8_simple(b, dec, own, &len, cap - o->from, growable);
        v->len = o->from + len;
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

// Writers that flush without finishing leave an empty stored block at the
// end, and neither a final block nor a checksum.
static bool ends_flushed(Bytes in) { return !memcmp(in.data + in.len - 4, "\0\0\377\377", 4); }

static bool decode(Bytes in, Output *o, size_t *consumed)
{
    if (in.len < 6 || in.len > SIZE_MAX / 8 || (in.data[0] & 15) != 8 || in.data[0] > 0x78 || (in.data[1] & 32) ||
        (in.data[0] * 256 + in.data[1]) % 31)
        return false;
    const size_t all = in.len * 8;
    const bool flushed = !consumed && ends_flushed(in);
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
                prepare(&dec, true, o->buf->len - o->from >= HISTORY);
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
    if (!emit(o, true) || o->adler != ((uint32_t)z[0] << 24 | (uint32_t)z[1] << 16 | (uint32_t)z[2] << 8 | z[3]))
        return false;
    if (consumed) *consumed = (size_t)(z - in.data) + 4;
    return true;
}

// Parallel DEFLATE with symbolic history, as published by Kerbiriou
// and Chikhi (pugz, 2019) and Knespel and Brunst (rapidgzip, 2023).
// The stream is cut at equal distances. Behind each cut a reader looks for the first block
// whose header can hardly be an accident, and reads on from there, with symbols for the
// history that it does not know. It ends where it arrives at the start of another reader. It
// passes over a start that was none, and over a cut behind which none was found. So the parts
// that follow each other from the first one on are right whatever was guessed, and the others
// are left out: a wrong guess costs time, nothing else.
enum { MAX_PARTS = 160 };
#define NOWHERE SIZE_MAX
typedef struct Part Part;
struct Part {
    size_t from, to;  // the bits that were read
    size_t len, cap, cut, compact;
    uint16_t refs[16];
    unsigned nrefs;
    uint16_t expand[256];
    uint32_t reserved;
    uint16_t *raw;
    Byte *dest;
    uint32_t adler, clean_adler;
    bool clean, has_clean_adler;
    bool right, final;  // read without an error, and up to the last block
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
    const Passage *run;  // or short passages that one job reads whole, and how many
    int passages;
    bool joined;       // src is plain and goes on where that of the split before ended
    size_t step, end;  // in bits: from cut to cut, and behind the last block
    bool flushed;      // there is no last block and no checksum
    bool dense;        // the parts will need much of what they reserve
    int cuts;
    _Atomic size_t *start;  // where the reader behind a cut began, NOWHERE, or 0: not known yet
    _Atomic bool over;      // nobody needs the rest
    size_t room, most;      // symbols that a part reserves at first, and at most
    _Atomic size_t *made;   // by all parts that became longer than that, or NULL if somebody takes them away
    Spares *spares;
} Split;
enum { RESERVED = 1 << 29 };  // by all parts together, which is 1 GB

static bool is_whole(const Split *s) { return s->passages > 0; }
static size_t cut_at(const Split *s, int k) { return 16 + (size_t)k * s->step; }

// What four code lengths of three bits take of the code space, in 128ths.
static Byte space4[4096];
static pthread_once_t space4_once = PTHREAD_ONCE_INIT;

static void init_space4(void)
{
    static const Byte space[8] = {0, 64, 32, 16, 8, 4, 2, 1};
    for (unsigned i = 0; i < 4096; ++i) {
        const unsigned sum = space[i & 7] + space[i >> 3 & 7] + space[i >> 6 & 7] + space[i >> 9];
        space4[i] = sum < 256 ? (Byte)sum : 255;
    }
}

// Do the first n + 4 code lengths in v make a complete code?
static inline bool complete_lens(uint64_t v, unsigned n)
{
    v <<= 52 - 3 * n;
    return space4[v >> 52] + space4[v >> 40 & 4095] + space4[v >> 28 & 4095] + space4[v >> 16 & 4095] +
               space4[v >> 4 & 4095] == 128;
}

// May a dynamic block begin here?
static bool plausible(Bytes src, size_t bit, size_t end)
{
    Bits b = {src.data, bit, end};
    const uint64_t word = look(&b);
    if ((word & 6) != 4 || (word >> 3 & 31) > 29 || (word >> 8 & 31) > 29) return false;
    b.bit = bit + 17;
    if (!complete_lens(look(&b), word >> 13 & 15)) return false;
    b.bit = bit + 3;
    return valid_dynamic(&b);
}

// Reads a block with the fixed codes, *left of them at most. Returns 1 if it ends, 0 if there was
// no error for a long time, or else -1.
static int try_fixed(Bits *b, size_t *left)
{
    pthread_once(&fixed_dec_once, init_fixed_dec);
    for (int i = 0; i < 1 << 16; ++i) {
        if (!*left) return -1;
        --*left;
        const uint64_t w = look(b);
        const uint32_t e = fixed_dec.lit[w & LIT_MASK], used = e & 31;
        b->bit += used;
        if (b->bit > b->end || (e & E_BAD)) return -1;
        if (e & E_END) return 1;
        if (e & E_LIT) continue;
        const uint32_t d = fixed_dec.dist[w >> used & DIST_MASK];
        if (d & D_SPEC) return -1;
        b->bit += d & 31;
    }
    return 0;
}

// The bytes of a stored block whose length stands here, or -1.
static int stored_size(Bytes src, size_t byte, size_t end)
{
    if (byte + 4 > end >> 3) return -1;
    const Byte *p = src.data + byte;
    const unsigned n = p[0] | (unsigned)p[1] << 8;
    return (n ^ (p[2] | (unsigned)p[3] << 8)) == 65535 && byte + 4 + n <= end >> 3 ? (int)n : -1;
}

// Do blocks follow each other from here on? The length of a stored block and its complement can be an
// accident, more so among bytes near 0 and 255, and any three bits may announce the fixed
// codes. So it takes several of them, or a dynamic one, or the end of the stream.
static bool plausible_row(Bytes src, size_t bit, size_t end, size_t *left)
{
    enum { ENOUGH = 32, TRAILER = 8 * 64 };  // that many bits of the last kind may stand behind the end
    for (int proof = 0; proof < ENOUGH && bit != end;) {
        Bits b = {src.data, bit, end};
        const uint64_t word = look(&b);
        const unsigned kind = word >> 1 & 3;
        if (kind == 2) return plausible(src, bit, end);
        if (kind == 0) {
            const size_t byte = (bit + 10) >> 3;
            const int n = stored_size(src, byte, end);
            if (n < 0) return false;
            bit = 8 * (byte + 4 + (size_t)n);
            proof += 4;
        } else {
            b.bit += 3;
            const int k = kind == 1 ? try_fixed(&b, left) : -1;
            if (k <= 0) return !k;
            bit = b.bit;
            proof += 3;
        }
        if (word & 1) return end - bit < TRAILER;
    }
    return true;
}

// The first place between start and stop where a dynamic block may begin that is not the last one, or 0.
static size_t find_dynamic(Bytes src, size_t start, size_t stop, size_t end)
{
    size_t bit = start;
    const size_t fast_end = src.len > 16 ? (src.len - 16) * 8 : 0;
    // Places are tried 48 at a time.
    for (size_t byte = start >> 3; byte * 8 < stop && byte * 8 < fast_end; byte += 6) {
        const uint64_t w = load64_le(src.data + byte);
        // The kind, and at most 29 for each of the two numbers of codes.
        uint64_t c = ~w & ~(w >> 1) & w >> 2 & ~(w >> 4 & w >> 5 & w >> 6 & w >> 7) &
                     ~(w >> 9 & w >> 10 & w >> 11 & w >> 12) & (((uint64_t)1 << 48) - 1);
        for (; c; c &= c - 1) {
            const unsigned k = (unsigned)__builtin_ctzll(c);
            bit = byte * 8 + k;
            const size_t lens = bit + 17;
            const uint64_t v = load64_le(src.data + (lens >> 3)) >> (lens & 7);
            if (bit < start || !complete_lens(v, w >> k >> 13 & 15)) continue;
            if (bit >= stop) return 0;
            Bits b = {src.data, bit + 3, end};
            if (valid_dynamic(&b)) return bit;
        }
        bit = byte * 8 + 48;
    }
    for (; bit < stop; ++bit)
        if (!(src.data[bit >> 3] >> (bit & 7) & 1) && plausible(src, bit, end)) return bit;
    return 0;
}

// The same for a stored block. Between its header, which is three zero bits, and its length
// more of them fill the byte. How many is not known here: the last three will do.
static size_t find_stored(Bytes src, size_t start, size_t stop, size_t end, size_t *left)
{
    typedef Byte U8 __attribute__((vector_size(16)));
    typedef uint64_t U64 __attribute__((vector_size(16)));
    size_t byte = (start + 10) >> 3;
    while (8 * byte < stop + 3 && byte + 4 <= end >> 3) {
        if (byte + 19 <= src.len) {
            U8 a, b, c, d;
            memcpy(&a, src.data + byte, 16);
            memcpy(&b, src.data + byte + 1, 16);
            memcpy(&c, src.data + byte + 2, 16);
            memcpy(&d, src.data + byte + 3, 16);
            const U64 same = (U64)(((a ^ c) == 255) & ((b ^ d) == 255));
            if (!(same[0] | same[1])) {
                byte += 16;
                continue;
            }
        }
        for (int i = 0; i < 16 && 8 * byte < stop + 3; ++i, ++byte)
            if (src.data[byte - 1] < 32 && stored_size(src, byte, end) >= 0 &&
                plausible_row(src, 8 * byte - 3, end, left))
                return 8 * byte - 3;
    }
    return 0;
}

// The first place where a block may begin, or 0. Looks up from time to time whether another
// thread has found an answer.
static size_t find_block(Bytes src, size_t start, size_t stop, size_t end, const _Atomic size_t *answer)
{
    enum { STRETCH = 1 << 15 };
    size_t left = 1 << 20;  // codes that may be read to prove stored blocks: many can lead to the same ones
    pthread_once(&space4_once, init_space4);
    for (size_t to; start < stop && !(answer && atomic_load_explicit(answer, memory_order_relaxed)); start = to) {
        to = stop - start < STRETCH ? stop : start + STRETCH;
        const size_t stored = find_stored(src, start, to, end, &left);
        const size_t dynamic = find_dynamic(src, start, stored ? stored : to, end);
        if (stored || dynamic) return dynamic ? dynamic : stored;
    }
    return 0;
}

// Where the reader behind a cut begins. If the one before it gets there first, that one says
// where, see arrived().
static size_t start_behind(Split *s, int k)
{
    _Atomic size_t *start = s->start + k;
    size_t at = atomic_load(start), unknown = 0;
    if (at) return at;
    at = find_block(s->src, cut_at(s, k), k + 1 < s->cuts ? cut_at(s, k + 1) : s->end, s->end, start);
    if (!at) at = NOWHERE;
    return atomic_compare_exchange_strong(start, &unknown, at) ? at : unknown;
}

// A name for a place between two blocks. That before a stored block has several, see find_stored().
static size_t place_of(const Split *s, size_t bit)
{
    const Bits b = {s->src.data, bit, s->end};
    return look(&b) & 7 ? bit : ((bit + 10) & ~(size_t)7) - 3;
}

enum { SLACK = HISTORY + HISTORY / 2 + 16 };
static bool move_out(Part *q);
static bool make_room(Part *p, size_t need, size_t most)
{
    size_t n = p->cap ? p->cap + (p->cap >> 1) : need;
    if (n < need) n = need;
    if (n > most) n = most;
    uint16_t *data = mem_resize(p->raw, n + SLACK, sizeof *data);
    if (!data) return false;
    p->raw = data;
    p->cap = n;
    return true;
}

static Buffer memory_of(const Part *p)
{ return p->raw ? (Buffer){(Byte *)p->raw, p->len, 2 * (p->cap + SLACK)} : (Buffer){0}; }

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

static inline Byte *narrow_bytes(const Part *p) { return (Byte *)(p->raw + HISTORY + p->cut) + HISTORY; }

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
static inline __attribute__((always_inline)) void copy_match16(const uint16_t *out0, uint16_t *at, size_t dist,
                                                               uint32_t len, size_t *last_unk)
{
    const size_t n = (size_t)(at - out0);
    if (n + HISTORY - dist < *last_unk) *last_unk = n + HISTORY + len;
    if (__builtin_expect(dist < 8, 0)) {
        repeat_u16(at, dist, len);
        return;
    }
    const uint16_t *src = at - dist;
    uint16_t *const stop = at + len;
    do {
        memcpy(at, src, 16);
        at += 8;
        src += 8;
    } while (at < stop);
}

// 16-bit symbolic-history block decoder for the unknown-window prefix.
// Tracks the shifted position last_unk of the latest possible unknown symbol;
// returns 2 as soon as the trailing 32 KiB window is guaranteed clean (pos >= last_unk),
// 1 on EOB, 0 when output capacity is reached, -1 on error.
static int inflate_block16(Bits *bs, const Decoder *dec, uint16_t *out0, size_t *pos, size_t cap, size_t *last_unk_io)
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
            last_unk = still_unknown(out0, from, (size_t)(out - out0), last_unk);
            if (r) break;
            if ((size_t)(out - out0) >= last_unk) {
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
            if ((size_t)(out - out0) >= last_unk) {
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
                b >>= used;
                nb -= used;
                copy_match16(out0, out, dist, len, &last_unk);
                out += len;
                continue;
            }
            if (__builtin_expect(v != F_SLOW, 1)) {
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
                    uint32_t used = d & 31;
                    b = c >> used;
                    nb -= (Byte)v + used;
                    out[0] = (uint16_t)((v >> 32) & 255);
                    out[1] = (uint16_t)((v >> 40) & 255);
                    out += (v >> 16) & 3;
                    copy_match16(out0, out, dist, len, &last_unk);
                    out += len;
                    continue;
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
            copy_match16(out0, out, dist, len, &last_unk);
            out += len;
        }
#endif

    for (;;) {
        if ((size_t)(out - out0) >= last_unk) {
            r = 2;
            goto done;
        }
        if (out >= lim) {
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
        if (over * 8 > nb) {
            r = -1;
            goto done;
        }
        copy_match16(out0, out, dist, len, &last_unk);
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

// Reads the blocks of a part. It stops where it arrives at the beginning of another
// one, or when the part has all the room that it may have. It can pause before a block
// of clean bytes for the wide table, which then may be read elsewhere up to its end.
typedef enum { BETWEEN, INSIDE, AFTER } Place;
typedef enum { FAILS = -1, DONE, PAUSES, MEETS, FULL } Progress;
typedef struct {
    const Split *s;
    Part *p;
    Bits b;
    size_t n, next, last_unk;
    size_t told;  // how much of it is in made
    size_t meet;  // where the second half of the part began, or 0
    int ahead;    // the next cut that it may come to
    bool first, narrow, final;
    bool fixed;    // the block has the fixed codes
    bool symbols;  // and is read as symbols of 16 bits
    Place place;
    Decoder dec;
} Reader;

static const Decoder *codes(const Reader *r) { return r->fixed ? &fixed_dec : &r->dec; }

// Symbols above 255 stand for the bytes of the unknown 32 KiB in front of the part.
// Matches copy them just like literals, even when they overlap or reach over many blocks.
// If the history is known, or there is none, all bytes are clean from the beginning.
static bool open_part(Reader *r, Part *p, bool known)
{
    const Split *s = r->s;
    r->p = p;
    r->n = r->told = 0;
    r->last_unk = HISTORY;
    r->first = p->from == cut_at(s, 0);
    p->compact = SIZE_MAX;
    p->has_clean_adler = false;
    p->clean = known || r->first;
    p->cut = p->clean ? 0 : SIZE_MAX;
    r->next = p->clean ? SIZE_MAX : r->narrow ? (512u << 10) : HISTORY;
    if (!p->raw && !reuse(s->spares, p)) {
        if (!make_room(p, s->room, s->most)) return false;
        if (s->dense) mem_dense(p->raw);
    }
    if (!p->clean)
        for (unsigned i = 0; i < HISTORY; ++i) p->raw[i] = (uint16_t)(i + 256);
    return true;
}

// The part begins with a block, and may end behind the cut ahead.
static bool begin_part(Reader *r, const Split *s, Part *p, int ahead, bool narrow)
{
    r->s = s;
    r->b = (Bits){s->src.data, p->from, s->end};
    r->ahead = ahead;
    r->narrow = narrow;
    r->meet = 0;
    r->final = r->symbols = r->fixed = false;
    r->place = BETWEEN;
    return open_part(r, p, false);
}

// More room for a part, if it may have more.
static Progress grow(Reader *r, size_t need)
{
    Part *p = r->p;
    const Split *s = r->s;
    const size_t more = r->n - r->told;
    // There may be enough without the other half.
    if (shares(p)) return move_out(p->host ? p : p->lodger) ? DONE : FAILS;
    if (p->cap >= s->most) return FULL;
    // A few kilobytes can hold gigabytes. All parts together get no more than one alone.
    // If only wrong guesses were as long as that, the text is right when it is read in order.
    if (s->made && atomic_fetch_add(s->made, more) + more > s->most) return FAILS;
    r->told = r->n;
    return make_room(p, need > p->cap ? need : p->cap + 1, s->most) ? DONE : FAILS;
}

// The rest of a block, in bytes.
static Progress byte_block(Reader *r)
{
    Part *p = r->p;
    const size_t cut = p->cut;
    for (;;) {
        size_t pos = r->n - cut;
        const size_t cap = 2 * (p->cap - cut);
        const int k = r->first ? inflate_block8_nohist(&r->b, codes(r), narrow_bytes(p), &pos, cap, p->clean, true)
                               : inflate_block8_hist(&r->b, codes(r), narrow_bytes(p), &pos, cap, p->clean, true);
        r->n = cut + pos;
        if (k) return k == 1 ? DONE : FAILS;
        const Progress more = grow(r, (r->n + OUT_MARGIN + cut + 1) / 2);
        if (more != DONE) return more;
    }
}

// The rest of a block, in symbols of 16 bits as long as unknown ones are around.
static Progress symbol_block(Reader *r, bool pause)
{
    Part *p = r->p;
    for (;;) {
        const int k = inflate_block16(&r->b, codes(r), p->raw + HISTORY, &r->n, p->cap, &r->last_unk);
        if (k == 2) {
            if (!clean_window(p, r->n)) return FAILS;
            r->next = SIZE_MAX;
            r->symbols = false;
#ifdef WIDE
            if (pause && codes(r)->width == BINARY) return PAUSES;
#endif
            (void)pause;
            return byte_block(r);
        }
        if (k) return k == 1 ? DONE : FAILS;
        const Progress more = grow(r, r->n + OUT_MARGIN);
        if (more != DONE) return more;
    }
}

// Look at the history from time to time: are the unknown bytes gone, or so few that bytes can
// stand for them?
static void look_back(Reader *r)
{
    Part *p = r->p;
    const size_t n = r->n;
    if (p->cut == SIZE_MAX) {
        if (clean_window(p, n)) r->next = SIZE_MAX;
        else if (!r->narrow) r->next = n + HISTORY;
        else r->next = n + (narrow_window(p, n, codes(r)->low) ? 1u << 20 : 512u << 10);
    } else r->next = compact_window(p, n) ? SIZE_MAX : n + (2u << 20);
}

// A block with codes. It pauses instead of reading it if it suits a lane and the caller asks for that.
static Progress coded_block(Reader *r, unsigned kind, bool pause)
{
    Part *p = r->p;
    Decoder *dec = &r->dec;
    r->fixed = kind == 1 && (p->clean || !r->narrow);
    if (r->fixed) pthread_once(&fixed_dec_once, init_fixed_dec);
    else if (!read_tables(&r->b, kind, dec)) return FAILS;
    if (r->n >= r->next) look_back(r);
    r->symbols = p->cut == SIZE_MAX;
    if (!p->clean && !r->symbols) {
        if (p->compact == SIZE_MAX && (dec->low & p->reserved)) return FAILS;
        prepare(dec, false, true);
    } else if (!r->fixed) prepare(dec, true, !r->first || r->n >= HISTORY);
#ifdef WIDE
    if (pause && codes(r)->width == BINARY) return PAUSES;
#endif
    return r->symbols ? symbol_block(r, pause) : byte_block(r);
}

static Progress stored_block(Reader *r)
{
    Part *p = r->p;
    const size_t at = (r->b.bit + 7) >> 3;
    const int k = stored_size(r->s->src, at, r->b.end);
    if (k < 0) return FAILS;
    const size_t n = r->n + (size_t)k;
    const Byte *src = r->b.data + at + 4;
    const bool symbols = p->cut == SIZE_MAX;
    while (n > (symbols ? p->cap : 2 * p->cap - p->cut)) {
        const Progress more = grow(r, symbols ? n : (n + p->cut + 1) / 2);
        if (more != DONE) return more;
    }
    if (symbols)
        for (int i = 0; i < k; ++i) p->raw[HISTORY + r->n + (size_t)i] = src[i];
    else {
        // Bytes that stand for others must not occur.
        const uint32_t reserved = p->compact == SIZE_MAX ? p->reserved : 0;
        for (int i = 0; !p->clean && i < k; ++i)
            if (src[i] > 127 || (src[i] < 32 && (reserved >> src[i] & 1))) return FAILS;
        memcpy(narrow_bytes(p) + (r->n - p->cut), src, (size_t)k);
    }
    r->n = n;
    r->b.bit = 8 * (at + 4 + (size_t)k);
    if (symbols && n >= r->last_unk && clean_window(p, n)) r->next = SIZE_MAX;
    return DONE;
}

// Between two blocks: is this where another reader began? Those behind a cut which has been
// reached and who have not begun yet are told to begin here. If one began elsewhere before this
// place, that was wrong, and it does not count any more.
static bool arrived(Reader *r)
{
    const Split *s = r->s;
    if (r->first && r->n < HISTORY) return false;  // the next one must have a whole history
    const size_t at = place_of(s, r->b.bit);
    for (; r->ahead < s->cuts && at >= cut_at(s, r->ahead); ++r->ahead) {
        const bool here = r->ahead + 1 == s->cuts || at < cut_at(s, r->ahead + 1);
        size_t begun = 0;
        if (atomic_compare_exchange_strong(s->start + r->ahead, &begun, here ? r->b.bit : NOWHERE)) {
            if (here) return true;
        } else if (begun != NOWHERE && place_of(s, begun) >= at) return place_of(s, begun) == at;
    }
    return false;
}

static Progress read_part(Reader *r, bool pause)
{
    const Split *s = r->s;
    Bits *b = &r->b;
    for (;;) {
        Progress k = DONE;
        if (r->place == BETWEEN) {
            if (r->meet && place_of(s, b->bit) >= r->meet) return MEETS;
            if (arrived(r)) return DONE;
            if (b->bit >= b->end) return s->flushed && b->bit == b->end ? DONE : FAILS;
            if (atomic_load_explicit(&s->over, memory_order_relaxed)) return FAILS;
            const size_t start = b->bit;
            r->final = pull(b, 1);
            const unsigned kind = pull(b, 2);
            if (kind == 3 || b->bit > b->end) return FAILS;
            if (kind) k = coded_block(r, kind, pause);
            else if ((k = stored_block(r)) == FULL) {
                b->bit = start;
                r->final = false;
                return FULL;
            }
        } else if (r->place == INSIDE) k = r->symbols ? symbol_block(r, pause) : byte_block(r);
        r->place = k == DONE ? BETWEEN : INSIDE;
        if (k != DONE || b->bit > b->end) return k == DONE ? FAILS : k;
        if (r->final) return DONE;
    }
}

// What a reader leaves. The document leaves memory behind it.
static void close_part(const Reader *r, Progress k)
{
    Part *p = r->p;
    p->to = r->b.bit;
    p->len = r->n;
    p->right = k == DONE || k == FULL;
    p->final = k == DONE && r->final;
    if (p->right) mem_past(r->b.data + p->from / 8, p->to / 8 - p->from / 8);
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

static void init_table(Byte *table)
{
    for (unsigned i = 0; i < 256; ++i) table[i] = (Byte)i;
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
    if (r->symbols) {
        size_t cap = p->cap > OUT_MARGIN ? p->cap - OUT_MARGIN : 0;
        if (cap > r->n + 6144) cap = r->n + 6144;
        l->out = (Byte *)(p->raw + HISTORY + r->n);
        l->lim = (Byte *)(p->raw + HISTORY + cap);
    } else {
        const size_t cap = 2 * (p->cap - p->cut);
        Byte *out = narrow_bytes(p);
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

// Append what b has read to a. The history b did not know are a's last bytes.
// A lodger's bytes move towards them, never beyond the place they are read from.
static bool join(Reader *a, Reader *b)
{
    Part *p = a->p, *q = b->p;
    const size_t total = a->n + b->n, wide = q->cut == SIZE_MAX ? b->n : q->cut;
    const size_t need = (total + p->cut + 1) / 2;
    if (need > a->s->most || (q->host && need > p->whole && !move_out(q))) return false;
    if (q->host) p->cap = p->whole;
    if (need > p->cap && !make_room(p, need, a->s->most)) return false;
    Byte table[256 + HISTORY], *out = narrow_bytes(p) + (a->n - p->cut);
    init_table(table);
    memcpy(table + 256, out - HISTORY, HISTORY);
    uint32_t adler = checksum(1, narrow_bytes(p), a->n - p->cut);
    for (size_t i = 0; i < wide; i += 65536) {
        const size_t count = wide - i < 65536 ? wide - i : 65536;
        resolve_wide(out + i, q->raw + HISTORY + i, count, table);
        adler = checksum(adler, out + i, count);
    }
    if (wide < b->n)
        adler = sum_bytes(adler, (const Byte *)(q->raw + HISTORY + wide) + HISTORY, b->n - wide, out + wide, NULL);
    p->clean_adler = adler;
    p->has_clean_adler = true;
    a->n = total;
    a->b.bit = b->b.bit;
    a->final = b->final;
    return true;
}

// Puts the second half behind the first in the same memory and divides what is
// free between them by the length of their input, with some more for the
// 16-bit symbols of the second. If that was wrong, grow() moves it out.
static void lodge(const Reader *a, Part *q, size_t stop)
{
    enum { MORE = 1 << 17 };
    Part *p = a->p;
    // Places in symbols of 16 bits.
    size_t at = p->cut == SIZE_MAX ? HISTORY + HISTORY / 2 + a->n + MORE
                                   : p->cut + HISTORY + HISTORY / 2 + (a->n - p->cut) / 2 + 1;
    if (at + 3 * SLACK + MORE > p->cap) return;
    const double share = (double)(q->from - a->b.bit) / (double)(stop - a->b.bit);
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
static Progress read_halves(Reader *a)
{
    const Split *s = a->s;
    const size_t stop = a->ahead < s->cuts ? cut_at(s, a->ahead) : s->end, bit = a->b.bit;
    Progress k = PAUSES, m = FAILS;
    Part q = {0};
    Reader b;
    if (stop > bit && stop - bit >= (size_t)4 << 20) {
        const size_t middle = bit + (stop - bit) / 2;
        q.from = find_block(s->src, middle, middle + ((size_t)1 << 20), s->end, NULL);
        if (q.from) lodge(a, &q, stop);
        if (q.from && begin_part(&b, s, &q, a->ahead, false)) {
            a->meet = place_of(s, q.from);
            m = read_part(&b, true);
        }
    }
    while (k == PAUSES && m == PAUSES) {
        Lane la, lb, *stopped;
        if (!enter(&la, a)) k = read_part(a, true);
        else if (!enter(&lb, &b)) m = read_part(&b, true);
        else {
            int r;
            if (a->symbols) r = b.symbols ? run_lanes_16(&la, &lb, &stopped) : run_lanes_8_16(&lb, &la, &stopped);
            else r = b.symbols ? run_lanes_8_16(&la, &lb, &stopped) : run_lanes(&la, &lb, &stopped);
            const bool first = stopped == &la;
            const bool see_a = leave(&la, a, r == 1 && first), see_b = leave(&lb, &b, r == 1 && !first);
            if (first && r < 0) k = FAILS;
            else if (r < 0) m = FAILS;
            else if (first && see_a) k = read_part(a, true);
            else if (!first && see_b) m = read_part(&b, true);
        }
    }
    if (k == PAUSES && m == DONE) k = read_part(a, false);
    if (k == MEETS && place_of(s, a->b.bit) == a->meet && a->p->clean) {
        // The history of the second is known now.
        if (m == PAUSES) m = read_part(&b, false);
        if (m == DONE && join(a, &b)) k = DONE;
    }
    drop_half(&q);
    a->meet = 0;
    return k == PAUSES || k == MEETS ? read_part(a, false) : k;
}
#endif

// What the owner of the threads keeps about a part.
typedef struct Piece Piece;
typedef struct {
    Byte reader[sizeof(Reader)];
    bool known;
    Byte history[HISTORY];
} Rest;
struct Piece {
    Part part;
    Split *split;
    int cut;     // it is read behind this one
    Rest *rest;  // or goes on behind another part, which had become too long
    Ticket read, resolve;
    bool sent, taken, resolved;
    Piece *next;
    Byte table[256 + HISTORY];  // what the symbols stand for: themselves, and the history
};

// Text is read with a small alphabet at first, see narrow_window().
static bool read_text(void *context, int index, int slot)
{
    (void)slot;
    Piece *q = (Piece *)context + index;
    Part *p = &q->part;
    if (q->split->spares) atomic_fetch_sub(&q->split->spares->waiting, 1);
    p->from = start_behind(q->split, q->cut);
    if (p->from == NOWHERE) return true;
    Reader r;
    Progress k = FAILS;
    for (int narrow = 1; narrow >= 0 && begin_part(&r, q->split, p, q->cut + 1, narrow); --narrow) {
        k = read_part(&r, false);
        if (k == DONE || p->cut == SIZE_MAX || p->clean) break;
    }
    close_part(&r, k == DONE ? DONE : FAILS);
    return true;
}

// A part that has become too long is closed. The reader is put aside until another one goes on.
static bool put_aside(Piece *q, const Reader *r)
{
    Rest *rest = q->rest = mem_new(1, sizeof *rest);
    if (!rest) return false;
    memcpy(rest->reader, r, sizeof *r);
    rest->known = r->p->clean;
    if (rest->known) memcpy(rest->history, narrow_bytes(r->p) + (r->n - r->p->cut) - HISTORY, HISTORY);
    return true;
}

static bool go_on(Piece *q, Reader *r)
{
    Rest *rest = q->rest;
    Part *p = &q->part;
    memcpy(r, rest->reader, sizeof *r);
    p->from = r->b.bit;
    const bool ok = open_part(r, p, rest->known);
    if (ok && rest->known) memcpy(narrow_bytes(p) - HISTORY, rest->history, HISTORY);
    mem_free(rest);
    q->rest = NULL;
    return ok;
}

static bool read_binary(void *context, int index, int slot)
{
    (void)slot;
    Piece *q = (Piece *)context + index;
    Part *p = &q->part;
    Reader r;
    if (!q->rest) {
        atomic_fetch_sub(&q->split->spares->waiting, 1);
        p->from = start_behind(q->split, q->cut);
        if (p->from == NOWHERE || !begin_part(&r, q->split, p, q->cut + 1, false)) return true;
    } else if (!go_on(q, &r)) return true;
    Progress k = read_part(&r, true);
#ifdef WIDE
    if (k == PAUSES) k = read_halves(&r);
#endif
    if (k == FULL && !put_aside(q, &r)) k = FAILS;
    close_part(&r, k);
    if (p->right && p->clean && !p->has_clean_adler && p->len > p->cut) {
        // Checksum the clean tail while it is still hot in L2/L3.
        p->clean_adler = checksum(1, narrow_bytes(p), p->len - p->cut);
        p->has_clean_adler = true;
    }
    return true;
}

static bool resolve_part(void *context, int index, int slot)
{
    (void)slot;
    Piece *q = (Piece *)context + index;
    Part *p = &q->part;
    if (!q->taken) return true;
    const uint16_t *in = p->raw + HISTORY;
    const Byte *table = q->table;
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

// Text that needs no cuts, read by one job: passages with blanks between them, or a plain piece.
static bool read_whole(void *context, int index, int slot)
{
    (void)slot;
    Piece *q = (Piece *)context + index;
    Part *p = &q->part;
    const Split *s = q->split;
    atomic_fetch_sub(&s->spares->waiting, 1);
    p->from = cut_at(s, 0);
    if (!reuse(s->spares, p) && !make_room(p, s->room, s->most)) return true;
    Buffer out = memory_of(p);
    // A recycled allocation includes workspace for 16-bit samples.
    // Present only the allowed byte capacity to the first decoder.
    const size_t reserved = out.cap;
    if (out.cap > s->most) out.cap = s->most;
    const Passage plain = {s->src, false}, *v = s->run ? s->run : &plain;
    bool ok = true;
    for (int i = 0; i < s->passages && ok; ++i) {
        const Bytes in = v[i].data;
        ok = (!i || append(&out, " ", 1, s->most)) &&
             (v[i].packed ? flate_append(in, &out, s->most, NULL) : append(&out, in.data, in.len, s->most));
        mem_past(in.data, in.len);
    }
    p->raw = (uint16_t *)(void *)out.data;
    // A clamped view cannot grow. Keep the whole allocation for reuse.
    p->cap = (out.cap < reserved ? reserved : out.cap) / 2 - SLACK;
    p->len = out.len;
    p->right = p->final = ok;
    return true;
}

// How far a stream has been put together: where the last part ended, and what it ended with.
typedef struct {
    size_t at;
    Byte history[HISTORY];
} Chain;

static void next_history(const Part *p, const Byte *table, Byte *history)
{
    if (p->cut == SIZE_MAX) {
        const uint16_t *tail = p->raw + p->len;
        for (unsigned j = 0; j < HISTORY; ++j) history[j] = table[tail[j]];
        return;
    }
    const Byte *tail = narrow_bytes(p) + (p->len - p->cut) - HISTORY;
    if (p->clean) memcpy(history, tail, HISTORY);
    else if (p->compact == SIZE_MAX)
        for (unsigned j = 0; j < HISTORY; ++j) history[j] = table[p->expand[tail[j]]];
    else
        for (unsigned j = 0; j < HISTORY; ++j) history[j] = tail[j] < 128 ? tail[j] : table[p->refs[tail[j] - 128]];
}

static bool is_last(const Piece *q) { return q->part.final || (q->split->flushed && q->part.to == q->split->end); }

// The next part is the one that begins where the last one ended.
static bool take_over(Chain *c, Piece *q)
{
    const Part *p = &q->part;
    if (is_whole(q->split)) return q->taken = q->resolved = true;
    if (p->from == NOWHERE || place_of(q->split, p->from) != place_of(q->split, c->at)) return false;
    memcpy(q->table + 256, c->history, HISTORY);
    if (p->right && !is_last(q)) next_history(p, q->table, c->history);
    c->at = p->to;
    return q->taken = true;
}

// The Adler sum of a stream, from that of what comes before a part and that of the part.
static uint32_t add_sum(uint32_t adler, const Part *p)
{
    const uint32_t sum = adler & 65535, a = p->adler & 65535;
    const uint64_t weighted = (adler >> 16) + (p->adler >> 16) + (p->len % 65521) * (uint64_t)(sum + 65520);
    return (uint32_t)(weighted % 65521) << 16 | (sum + a + 65520) % 65521;
}

static bool verified(uint32_t adler, const Piece *last)
{
    if (!last->part.final) return true;
    const Bytes src = last->split->src;
    const size_t at = (last->part.to + 7) / 8;
    if (at > src.len - 4) return false;
    const Byte *z = src.data + at;
    return adler == ((uint32_t)z[0] << 24 | (uint32_t)z[1] << 16 | (uint32_t)z[2] << 8 | z[3]);
}

static bool can_split(Bytes src, size_t limit, Pool *pool)
{
#ifdef EMIPDF_NO_PARALLEL_FLATE
    return false;
#endif
    return src.len >= (512u << 10) && src.len < SIZE_MAX / 8 && limit >= 65536 && pool_threads(pool) >= 2 &&
           (src.data[0] & 15) == 8 && src.data[0] <= 0x78 && !(src.data[1] & 32) &&
           (src.data[0] * 256 + src.data[1]) % 31 == 0;
}

// How many parts a stream is worth.
static int splits(Bytes src, size_t limit, Pool *pool)
{
    if (src.len > (size_t)1 << 30 || src.len > limit || !can_split(src, limit, pool)) return 0;
    int n = (int)(src.len / (256u << 10));
    if (n > 3 * pool_threads(pool)) n = 3 * pool_threads(pool);
    if (n > MAX_PARTS) n = MAX_PARTS;
    return n;
}

static void cut_up(Split *s, _Atomic size_t *start, Spares *spares)
{
    if (!is_whole(s)) {
        s->flushed = ends_flushed(s->src);
        s->end = 8 * (s->flushed ? s->src.len : s->src.len - 4);
        s->step = (s->end - 16) / (size_t)s->cuts;
    }
    s->start = start;
    s->spares = spares;
    atomic_init(&s->over, false);
    atomic_init(start, cut_at(s, 0));
    for (int k = 1; k < s->cuts; ++k) atomic_init(start + k, 0);
}

// Reserve headroom for compressible text, reducing costly moves during parallel expansion.
// What is reserved for guesses is bounded on large members.
static void text_room(Split *s, size_t limit, size_t share)
{
    s->dense = s->src.len <= (256u << 20);
    s->most = limit + OUT_MARGIN;
    s->room = s->step / 4;
    if (s->dense && !is_whole(s) && s->room < share) s->room = s->step < share ? s->step : share;
    if (s->room < HISTORY) s->room = HISTORY;
    if (s->room > s->most) s->room = s->most;
}

// The pieces stand in the order of the stream. Those before open are taken over: they have their
// history and are being resolved. The others are being read, but the first of them
// may wait to be sent, if it goes on behind one that became too long.
struct FlateFlow {
    Pool *pool;
    Split *member;
    _Atomic size_t *starts;
    int members, room, taking, giving, coming, cut;  // splits, and the next cut of the coming one
    Chain chain;
    Piece *first, **open, **last, *spare;
    int held, window;  // sent and not given yet
    size_t total, limit;
    uint32_t adler;
    bool sliding, fresh, wrong, failed;
    Spares spares;
};

static Piece *add_piece(FlateFlow *f, Split *s, Piece **link)
{
    Piece *q = f->spare;
    if (q) f->spare = q->next;
    else if (!(q = mem_new(1, sizeof *q))) return NULL;
    memset(q, 0, offsetof(Piece, table));
    init_table(q->table);
    q->split = s;
    q->next = *link;
    *link = q;
    if (f->last == link) f->last = &q->next;
    return q;
}

static void drop_piece(FlateFlow *f, Piece **link)
{
    Piece *q = *link;
    *link = q->next;
    if (f->last == &q->next) f->last = link;
    if (f->open == &q->next) f->open = link;
    f->held -= q->sent;
    mem_free(q->part.raw);
    mem_free(q->rest);
    q->next = f->spare;
    f->spare = q;
}

static void send(FlateFlow *f, Piece *q)
{
    q->sent = true;
    ++f->held;
    submit(f->pool, &q->read,
           is_whole(q->split) ? read_whole
           : f->sliding       ? read_binary
                              : read_text,
           q, 0, q->rest != NULL);
}

// A piece for the next cut, or NULL if there is none, or it is far ahead.
static Piece *next_piece(FlateFlow *f)
{
    enum { FAR = 32 };
    for (; f->coming < f->members; ++f->coming, f->cut = 0) {
        Split *s = f->member + f->coming;
        if (atomic_load(&s->over)) continue;
        while (f->cut < s->cuts && atomic_load(s->start + f->cut) == NOWHERE) ++f->cut;
        if (f->cut == s->cuts) continue;
        if (f->sliding && (size_t)f->cut > f->chain.at / s->step + FAR) return NULL;
        Piece *q = add_piece(f, s, f->last);
        if (q) q->cut = f->cut++;
        return q;
    }
    return NULL;
}

static void feed(FlateFlow *f)
{
    enum { CROWDED = 1 << 30 };
    // Nobody waits for a reader that found no beginning.
    for (Piece **link = f->open; *link;) {
        Piece *q = *link;
        if (q->sent && ready(f->pool, &q->read) && q->part.from == NOWHERE) drop_piece(f, link);
        else link = &q->next;
    }
    Piece *q = *f->open;
    if (q && !q->sent && f->held <= f->window) send(f, q);
    // Text can be much longer than most.
    while (f->held < (mem_used() < CROWDED ? f->window : 2) && (q = next_piece(f))) send(f, q);
}

// Takes over the next piece. False if that is not possible.
static bool take_next(FlateFlow *f, Piece *q)
{
    Split *s = q->split;
    if (!q->part.right) return false;
    if (is_last(q)) {
        atomic_store(&s->over, true);
        f->chain.at = cut_at(s, 0);
        ++f->taking;
    } else if (q->rest) {
        Piece *more = add_piece(f, s, &q->next);
        if (!more) return false;
        more->rest = q->rest;
        q->rest = NULL;
    }
    f->open = &q->next;
    if (q->resolved) return true;
    if (!f->sliding) q->part.dest = (Byte *)q->part.raw;
    // The part needed now is finished here: waiting for it, this thread
    // could pick up the long decoding of a later one.
    if (q == f->first) q->resolved = resolve_part(q, 0, 0);
    else submit(f->pool, &q->resolve, resolve_part, q, 0, true);
    return true;
}

// Goes through what has been read. It waits only for the piece needed now.
static void follow(FlateFlow *f)
{
    for (Piece *q; !f->failed && (q = *f->open) && q->sent;) {
        if (q != f->first && !ready(f->pool, &q->read)) break;
        (void)receive_ticket(f->pool, &q->read);
        const bool over = atomic_load(&q->split->over);
        if (!over && q->split != f->member + f->taking) f->failed = true;
        else if (over || !take_over(&f->chain, q)) drop_piece(f, f->open);
        else f->failed = !take_next(f, q);
    }
}

// The next part that is not empty, or one without memory at the end. False on failure.
static bool advance(FlateFlow *f, Part *p, bool *first)
{
    *p = (Part){0};
    while (!f->failed && f->giving < f->members) {
        feed(f);
        f->failed = !f->first;
        follow(f);
        Piece *q = f->first;
        if (!q || !q->taken || f->failed) continue;
        if (!q->resolved) (void)receive_ticket(f->pool, &q->resolve);
        *p = q->part;
        q->part.raw = NULL;
        *first = f->fresh && !q->split->joined;
        if (p->len) f->fresh = false;
        f->failed = p->len > f->limit - f->total;
        f->total += p->len;
        if (!is_whole(q->split)) f->adler = add_sum(f->adler, p);
        if (is_last(q)) {
            if (!is_whole(q->split) && !verified(f->adler, q)) f->wrong = true;
            f->adler = 1;
            f->fresh = true;
            ++f->giving;
        }
        drop_piece(f, &f->first);
        feed(f);
        if (p->len && !f->failed) return true;
        mem_free(p->raw);
        *p = (Part){0};
    }
    return !f->failed;
}

typedef enum { TEXT_PARTS, FINE_PARTS, LENT_PARTS, BINARY_PARTS } Delivery;

// A job reads about so many packed bytes, or several times as many that are plain.
enum { LOAD = 1 << 20, PLAIN = 4 };

static size_t load_of(const Passage *v) { return v->packed ? v->data.len : v->data.len / PLAIN; }

// A passage made entirely of stored blocks has no dictionary to rebuild at a cut.
// This only chooses job sizes. The decoder still verifies the stream and its checksum.
static bool stored_text(Bytes src)
{
    const size_t end = src.len - 4;  // can_split has checked the zlib header and size.
    for (size_t at = 2; at < end;) {
        const unsigned header = src.data[at++];
        if (header & 6) return false;
        const int n = stored_size(src, at, end * 8);
        if (n < 0) return false;
        at += 4 + (size_t)n;
        if (header & 1) return at == end;
    }
    return false;
}

// Into how many parts a long passage is cut.
static int text_cuts(Bytes src, bool alone, bool fine, int threads)
{
    const size_t len = src.len;
    // The parts that are read at a time have to fit into memory.
    const size_t most = fine ? LOAD : ((size_t)96 << 20) / (size_t)threads;
    size_t n = len / (256u << 10);
    if (n > 3 * (size_t)threads) n = 3 * (size_t)threads;
    if (n > MAX_PARTS) n = MAX_PARTS;
    // Several passages already supply parallel work. Avoid repeating
    // dictionary setup for short pieces in each one.
    if (!alone) {
        const size_t parts = 1 + len / LOAD;
        if (n > parts) n = parts;
        // Bound each stored fragment even with few workers. Large fragments
        // otherwise force the path reader to retain the whole display list.
        else if (n < parts && n < MAX_PARTS && stored_text(src))
            n = parts < MAX_PARTS ? parts : MAX_PARTS;
    }
    return (int)(n > len / most ? n : len / most);
}

static Split *add_split(FlateFlow *f, Split split)
{
    if (f->members == f->room) {
        const int room = f->room ? 2 * f->room : 16;
        Split *v = mem_resize(f->member, (size_t)room, sizeof *v);
        if (!v) return NULL;
        f->member = v;
        f->room = room;
    }
    f->member[f->members] = split;
    return f->member + f->members++;
}

// Long passages are cut, and short ones read together.
static bool arrange(FlateFlow *f, const Passage *v, int n, bool fine)
{
    for (int i = 0; i < n;) {
        const Bytes in = v[i].data;
        if (v[i].packed && in.len >= (n > 1 ? LOAD : LOAD / 2) && can_split(in, f->limit, f->pool)) {
            if (!add_split(f, (Split){.src = in, .cuts = text_cuts(in, n == 1, fine, pool_threads(f->pool))}))
                return false;
            ++i;
            continue;
        }
        if (!v[i].packed && load_of(v + i) >= LOAD) {
            for (size_t at = 0; at < in.len; at += LOAD * PLAIN) {
                const Bytes src = {in.data + at, in.len - at < LOAD * PLAIN ? in.len - at : LOAD * PLAIN};
                if (!add_split(f, (Split){.src = src, .passages = 1, .joined = at > 0, .cuts = 1, .step = 2 * src.len}))
                    return false;
            }
            ++i;
            continue;
        }
        Split *s = add_split(f, (Split){.run = v + i, .cuts = 1});
        if (!s) return false;
        for (size_t load = 0; i < n && load < LOAD && (!s->passages || load_of(v + i) < LOAD); ++i, ++s->passages) {
            load += load_of(v + i);
            s->step = 8 * load;
        }
    }
    return true;
}

// Parts of a binary stream give a few MB each. How much that is of the input is not known for sure.
static int binary_parts(Bytes in, size_t limit)
{
    enum { OUTPUT = 6 << 20, SHORT = 32 << 10, LONG = 2 << 20 };
    const double step = (double)OUTPUT * (double)in.len / (double)limit;
    const size_t bytes = step < SHORT ? SHORT : step > LONG ? LONG : (size_t)step;
    return in.len / bytes < 1u << 30 ? 1 + (int)(in.len / bytes) : 0;
}

static void binary_room(Split *s, size_t limit)
{
    size_t output = limit / (size_t)s->cuts;
    if (output > (16u << 20)) output = 16u << 20;
    s->room = s->step / 16 * 5;
    if (s->room < output / 5 * 4) s->room = output / 5 * 4;
    s->most = 3 * s->room;
}

static void drop_flow(FlateFlow *f)
{
    while (f->first) drop_piece(f, &f->first);
    for (Piece *q; (q = f->spare);) {
        f->spare = q->next;
        mem_free(q);
    }
    for (int i = 0; i < 32; ++i) mem_free(f->spares.block[i]);
    mem_free(f->starts);
    mem_free(f->member);
    mem_free(f);
}

static FlateFlow *launch(const Passage *input, int passages, size_t limit, Pool *pool, Delivery mode)
{
#ifdef EMIPDF_NO_PARALLEL_FLATE
    return NULL;
#endif
    const bool sliding = mode == BINARY_PARTS;
    const int threads = pool_threads(pool);
    FlateFlow *f = threads > 1 ? mem_zero(1, sizeof *f) : NULL;
    if (!f) return NULL;
    f->pool = pool;
    f->limit = limit;
    f->sliding = sliding;
    f->adler = 1;
    f->fresh = true;
    f->chain.at = 16;
    f->open = f->last = &f->first;
    bool ok;
    if (!sliding) ok = arrange(f, input, passages, mode != TEXT_PARTS);
    else ok = can_split(input->data, limit, pool) &&
              add_split(f, (Split){.src = input->data, .cuts = binary_parts(input->data, limit)});
    int n = 0;
    size_t load = 0;
    for (int k = 0; k < passages; ++k) load += load_of(input + k);
    for (int k = 0; k < f->members; ++k) n += f->member[k].cuts;
    f->starts = n ? mem_zero((size_t)n, sizeof *f->starts) : NULL;
    if (!ok || !f->starts || !begin_stream(pool)) {
        drop_flow(f);
        return NULL;
    }
    // Each member has its own dictionary, final bit and checksum. Only
    // scheduling, the total expansion bound and output order are shared.
    atomic_init(&f->spares.waiting, n);
    _Atomic size_t *start = f->starts;
    for (Split *s = f->member; s < f->member + f->members; start += s++->cuts) {
        cut_up(s, start, &f->spares);
        if (sliding) binary_room(s, limit);
        else text_room(s, limit, RESERVED / (size_t)n);
    }
    // A caller borrowing fragments for its own parallel jobs keeps
    // fewer decoders in flight. A reader consuming a stream of marks
    // needs all the workers preparing the next fragments. All of a text
    // is read at once if half of our memory is enough for that.
#ifdef WIDE
    enum { FEW = 7 };  // parts of a binary stream; each takes half as long as elsewhere
#else
    enum { FEW = 8 };
#endif
    if (sliding || mode == LENT_PARTS) f->window = threads < FEW ? threads : FEW;
    else f->window = n <= 4 * threads && load <= (160u << 20) ? n : threads + threads / 2;
    if (f->window > MAX_PARTS) f->window = MAX_PARTS;
    // Keep the first wave in order to feed the interpreter. Start a few
    // tail blocks next. A slow expansion there would otherwise leave
    // little other work available while the interpreter waits for it.
    Piece *wave[MAX_PARTS];
    int size = 0;
    while (size < f->window && (wave[size] = next_piece(f))) ++size;
    const int ahead = size == n && n > 2 * threads ? (threads + 3) / 4 : 0;
    for (int i = 0; i < size; ++i)
        send(f, wave[i < threads ? i : i < threads + ahead ? n - 1 - (i - threads) : i - ahead]);
    return f;
}

FlateFlow *flate_start(const Passage *input, int passages, size_t limit, Pool *pool)
{ return launch(input, passages, limit, pool, TEXT_PARTS); }

FlateFlow *flate_fine(const Passage *input, int passages, size_t limit, Pool *pool)
{ return launch(input, passages, limit, pool, FINE_PARTS); }

FlateFlow *flate_lend(const Passage *input, int passages, size_t limit, Pool *pool)
{ return launch(input, passages, limit, pool, LENT_PARTS); }

FlateFlow *flate_window(Bytes in, size_t limit, Pool *pool)
{ return launch(&(Passage){in, true}, 1, limit, pool, BINARY_PARTS); }

bool flate_next(FlateFlow *f, Buffer *dst, bool *first)
{
    Part p;
    bool leads = false;
    if (dst->data || f->sliding || !advance(f, &p, &leads)) return false;
    if (first) *first = leads;
    *dst = memory_of(&p);
    return true;
}

bool flate_borrow(FlateFlow *f, Bytes *part, Buffer *memory)
{
    Part p;
    bool leads;
    if (memory->data || !f->sliding || !advance(f, &p, &leads)) return false;
    *part = (Bytes){p.dest, p.len};
    *memory = memory_of(&p);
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
    for (int k = 0; k < f->members; ++k) atomic_store(&f->member[k].over, true);
    const bool ok = finish_stream(f->pool) && !f->failed && !f->wrong && f->giving == f->members;
    drop_flow(f);
    return ok;
}

static bool parallel_decode(Bytes src, Buffer *out, size_t limit, Pool *pool)
{
    const int n = splits(src, limit, pool);
    const size_t before = out->len;
    if (!n || before >= limit) return false;
    Piece *piece = mem_zero((size_t)n, sizeof *piece);
    if (!piece) return false;
    _Atomic size_t start[MAX_PARTS], made;
    atomic_init(&made, 0);
    Split s = {.src = src, .cuts = n, .made = &made};
    cut_up(&s, start, NULL);
    text_room(&s, limit - before, RESERVED / (size_t)n);
    for (int i = 0; i < n; ++i) {
        piece[i].split = &s;
        piece[i].cut = i;
        init_table(piece[i].table);
    }
    bool ok = parallel(pool, n, read_text, piece), ended = false;
    Chain chain = {.at = cut_at(&s, 0)};
    size_t total = 0;
    for (Piece *q = piece; q < piece + n && ok && !ended; ++q) {
        if (!take_over(&chain, q)) continue;
        ok = q->part.right && q->part.len <= limit - before - total;
        total += q->part.len;
        ended = is_last(q);
    }
    ok = ok && ended && reserve(out, before + total, limit);
    Byte *dest = ok ? out->data + before : NULL;
    for (Piece *q = piece; q < piece + n && ok; ++q)
        if (q->taken) {
            q->part.dest = dest;
            dest += q->part.len;
        }
    ok = ok && parallel(pool, n, resolve_part, piece);
    uint32_t adler = 1;
    for (Piece *q = piece; q < piece + n && ok; ++q)
        if (q->taken) {
            adler = add_sum(adler, &q->part);
            if (is_last(q)) ok = verified(adler, q);
        }
    if (ok) out->len = before + total;
    for (int i = 0; i < n; ++i) mem_free(piece[i].part.raw);
    mem_free(piece);
    return ok;
}

size_t flate_member(Bytes in, Buffer *out, size_t limit)
{
    if (out->len || out->cap > limit) return 0;
    Output o = {.buf = out, .limit = limit, .adler = 1};
    size_t used = 0;
    if (decode(in, &o, &used)) return used;
    out->len = 0;
    return 0;
}

bool flate(Bytes in, Buffer *out, size_t limit, Pool *pool)
{
    if (out->len || out->cap > limit) return false;
    if (parallel_decode(in, out, limit, pool)) return true;
    Output o = {.buf = out, .limit = limit, .adler = 1};
    return decode(in, &o, NULL);
}

bool flate_append(Bytes in, Buffer *out, size_t limit, Pool *pool)
{
    const size_t before = out->len;
    if (before > limit) return false;
    if (!before) return flate(in, out, limit, pool);
    if (parallel_decode(in, out, limit, pool)) return true;
    Output o = {.buf = out, .limit = limit, .from = before, .adler = 1};
    if (decode(in, &o, NULL)) return true;
    out->len = before;
    return false;
}

size_t flate_peek(Bytes in, Byte *scratch, size_t cap)
{
    if (!cap || !scratch) return 0;
    // The limit equals the supplied capacity, so reserve cannot grow it.
    Buffer view = {.data = scratch, .cap = cap};
    Output o = {.buf = &view, .limit = cap, .adler = 1};
    (void)decode(in, &o, NULL);
    return view.len;
}

bool flate_send(Bytes in, Sink sink, void *ctx, size_t limit)
{
    if (!sink) return false;
    Buffer b = {0};
    Output o = {.buf = &b, .limit = limit, .sink = sink, .ctx = ctx, .adler = 1};
    bool ok = decode(in, &o, NULL);
    discard(&b);
    return ok;
}

bool flate_give(Bytes in, Keeper keep, void *ctx, size_t limit)
{
    if (!keep) return false;
    Buffer b = {0};
    Output o = {.buf = &b, .limit = limit, .keep = keep, .ctx = ctx, .adler = 1};
    bool ok = decode(in, &o, NULL);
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

// The bytes of a row from one to another, with so many for a pixel. Those in front of them are restored already.
static void predict_part(Byte *row, const Byte *prior, size_t from, size_t till, size_t stride, int kind)
{
    // The first pixel has nothing to its left.
    const size_t start = from >= stride ? from : stride < till ? stride : till;
    if (kind == 2 && prior)
        for (size_t i = from; i < till; ++i) row[i] += prior[i];
    if (kind == 1 || (kind == 4 && !prior))
        for (size_t i = start; i < till; ++i) row[i] += row[i - stride];
    if (kind == 3 && !prior)
        for (size_t i = start; i < till; ++i) row[i] = (Byte)(row[i] + (row[i - stride] >> 1));
    if (kind < 3 || !prior) return;
    for (size_t i = from; i < start; ++i) row[i] = (Byte)(row[i] + (kind == 3 ? prior[i] >> 1 : prior[i]));
    if (kind == 3)
        for (size_t i = start; i < till; ++i) row[i] = (Byte)(row[i] + ((row[i - stride] + prior[i]) >> 1));
    else
        for (size_t i = start; i < till; ++i) {
            int a = row[i - stride], b = prior[i], c = prior[i - stride];
            int pa = b - c, pb = a - c, pc = pa + pb;
            if (pa < 0) pa = -pa;
            if (pb < 0) pb = -pb;
            if (pc < 0) pc = -pc;
            row[i] = (Byte)(row[i] + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c));
        }
}

bool predict_row(Byte *row, const Byte *prior, size_t len, int stride, int kind)
{
    if (stride < 1 || kind < 0 || kind > 4) return false;
    predict_part(row, prior, 0, len, (size_t)stride, kind);
    return true;
}

#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
#define ABREAST
typedef uint32_t Quads __attribute__((vector_size(16)));
typedef Byte Sixteen __attribute__((vector_size(16)));
#ifdef __AVX2__
enum { SETS = 1 };
static inline Sixteen apart(Sixteen a, Sixteen b)
{ return (Sixteen)_mm_or_si128(_mm_subs_epu8((__m128i)a, (__m128i)b), _mm_subs_epu8((__m128i)b, (__m128i)a)); }
static inline Sixteen twice(Sixteen a) { return (Sixteen)_mm_adds_epu8((__m128i)a, (__m128i)a); }
static inline Sixteen within(Sixteen a, Sixteen b) { return (Sixteen)_mm_cmpeq_epi8(_mm_min_epu8((__m128i)a, (__m128i)b), (__m128i)a); }
static inline Sixteen middle(Sixteen a, Sixteen b) { return (Sixteen)_mm_avg_epu8((__m128i)a, (__m128i)b) - ((a ^ b) & 1); }
static inline Sixteen pick(Sixteen mask, Sixteen a, Sixteen b)
{ return (Sixteen)_mm_blendv_epi8((__m128i)b, (__m128i)a, (__m128i)mask); }
static inline Sixteen bytes_at(Sixteen v, Sixteen places) { return (Sixteen)_mm_shuffle_epi8((__m128i)v, (__m128i)places); }
#else
enum { SETS = 2 };  // each step waits longer for the one before, which leaves time for twice as many rows
static inline Sixteen apart(Sixteen a, Sixteen b) { return vabdq_u8(a, b); }
static inline Sixteen twice(Sixteen a) { return vqaddq_u8(a, a); }
static inline Sixteen within(Sixteen a, Sixteen b) { return vcleq_u8(a, b); }
static inline Sixteen middle(Sixteen a, Sixteen b) { return vhaddq_u8(a, b); }
static inline Sixteen pick(Sixteen mask, Sixteen a, Sixteen b) { return vbslq_u8(mask, a, b); }
static inline Sixteen bytes_at(Sixteen v, Sixteen places) { return vqtbl1q_u8(v, places); }
#endif

static inline uint32_t four_at(const Byte *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

// Four rows with a pixel of each, or up to four bytes of it.
typedef struct {
    Sixteen left, corner;            // what is to the left of the next pixels, and above that
    Sixteen sub, up, average, best;  // which rows have these predictors
} FourRows;

// The next pixels from what is above them and what the predictors have left of them. For Paeth's in bytes: with
// A = |b-c| and B = |a-c|, |a+b-2c| is A+B if a and b lie on the same side of c. Then a is nearest if A <= B, else b.
// On different sides it is |A-B|: then a if 2A <= B, b if 2B <= A, else c.
static inline __attribute__((always_inline)) Sixteen predict_pixels(FourRows *q, Sixteen b, Sixteen x)
{
    const Sixteen a = q->left, c = q->corner, A = apart(b, c), B = apart(a, c);
    const Sixteen sides = within(a, c) ^ within(b, c);
    const Sixteen near_a = pick(sides, within(twice(A), B), within(A, B)), near_c = sides & ~within(twice(B), A);
    const Sixteen best = pick(near_a, x + a, pick(near_c, x + c, x + b));
    const Sixteen other = x + ((a & q->sub) | (b & q->up) | (middle(a, b) & q->average));
    q->corner = b;
    return q->left = pick(q->best, best, other);
}

// Four pixels that lie side by side, each in four bytes. Small ones are read all at once, 16 bytes.
static inline __attribute__((always_inline)) Quads load_pixels(const Byte *p, size_t stride)
{
    static const Byte spread[3][16] = {{0, 255, 255, 255, 1, 255, 255, 255, 2, 255, 255, 255, 3, 255, 255, 255},
                                       {0, 1, 255, 255, 2, 3, 255, 255, 4, 5, 255, 255, 6, 7, 255, 255},
                                       {0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255}};
    if (stride > 4) return (Quads){four_at(p), four_at(p + stride), four_at(p + 2 * stride), four_at(p + 3 * stride)};
    Sixteen v, places;
    memcpy(&v, p, 16);
    if (stride == 4) return (Quads)v;
    memcpy(&places, spread[stride - 1], 16);
    return (Quads)bytes_at(v, places);
}

static inline __attribute__((always_inline)) void store_pixels(Byte *p, Quads v, size_t stride, size_t width)
{
    static const Byte tight[3][16] = {{0, 4, 8, 12}, {0, 1, 4, 5, 8, 9, 12, 13}, {0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14}};
    Sixteen places;
    if (stride > 4) {
        for (int k = 0; k < 4; ++k, p += stride) {
            const uint32_t one = v[k];
            memcpy(p, &one, width);
        }
        return;
    }
    if (stride < 4) {
        memcpy(&places, tight[stride - 1], 16);
        v = (Quads)bytes_at((Sixteen)v, places);
    }
    memcpy(p, &v, 4 * stride);
}

// Exchanges rows and columns.
static inline void turn(Quads v[4])
{
    const Quads a = __builtin_shufflevector(v[0], v[1], 0, 4, 1, 5), b = __builtin_shufflevector(v[0], v[1], 2, 6, 3, 7);
    const Quads c = __builtin_shufflevector(v[2], v[3], 0, 4, 1, 5), d = __builtin_shufflevector(v[2], v[3], 2, 6, 3, 7);
    v[0] = __builtin_shufflevector(a, c, 0, 1, 4, 5);
    v[1] = __builtin_shufflevector(a, c, 2, 3, 6, 7);
    v[2] = __builtin_shufflevector(b, d, 0, 1, 4, 5);
    v[3] = __builtin_shufflevector(b, d, 2, 3, 6, 7);
}

// Each row is a pixel behind the one above, so all it needs is there from the step before. Goes from pixel t of
// the first row to end, four at a time, and restores so many bytes of each.
static inline __attribute__((always_inline)) void predict_steps(Byte *const *row, const Byte *kind, const Byte *prior, size_t t,
                                                                size_t end, size_t stride, size_t width, int sets)
{
    FourRows rows[SETS];
    for (int i = 0; i < sets; ++i) {
        Quads left = {0}, corner = {0}, is[5] = {{0}};
        for (int k = 0; k < 4; ++k) {
            const int r = 4 * i + k;
            const size_t before = (t - (size_t)r - 1) * stride;
            left[k] = four_at(row[r] + before);
            corner[k] = four_at((r ? row[r - 1] : prior) + before);
            is[kind[r]][k] = ~0u;
        }
        rows[i] = (FourRows){(Sixteen)left, (Sixteen)corner, (Sixteen)is[1], (Sixteen)is[2], (Sixteen)is[3], (Sixteen)is[4]};
    }
    for (; t < end; t += 4) {
        Quads x[4 * SETS], next = load_pixels(prior + t * stride, stride);
        for (int r = 0; r < 4 * sets; ++r) x[r] = load_pixels(row[r] + (t - (size_t)r) * stride, stride);
        for (int i = 0; i < sets; ++i) turn(x + 4 * i);
        for (int k = 0; k < 4; ++k) {
            Quads above = next;
            next = __builtin_shufflevector(next, next, 1, 2, 3, 0);
            for (int i = 0; i < sets; ++i) {
                const Quads done = (Quads)rows[i].left, up = __builtin_shufflevector(above, done, 0, 4, 5, 6);
                x[4 * i + k] = (Quads)predict_pixels(rows + i, (Sixteen)up, (Sixteen)x[4 * i + k]);
                above = __builtin_shufflevector(done, done, 3, 3, 3, 3);
            }
        }
        for (int i = 0; i < sets; ++i) turn(x + 4 * i);
        for (int r = 0; r < 4 * sets; ++r) store_pixels(row[r] + (t - (size_t)r) * stride, x[r], stride, width);
    }
}

// Restores four or eight rows at once.
static inline __attribute__((always_inline)) void predict_group(Byte *first, size_t step, const Byte *prior, size_t len,
                                                                size_t stride, int sets)
{
    const size_t rows = 4 * (size_t)sets, end = rows + (((len - 16) / stride - rows) & ~(size_t)3);
    Byte *row[4 * SETS], kind[4 * SETS];
    for (size_t r = 0; r < rows; ++r) {
        row[r] = first + r * step + 1;
        kind[r] = row[r][-1];
        predict_part(row[r], r ? row[r - 1] : prior, 0, (rows - r) * stride, stride, kind[r]);
    }
#define STEPS(stride, width) predict_steps(row, kind, prior + at, rows, end, stride, width, sets)
    for (size_t at = 0; at < stride; at += 4) {
        const size_t width = stride - at;
        if (stride == 1) STEPS(1, 1);
        else if (stride == 2) STEPS(2, 2);
        else if (stride == 3) STEPS(3, 3);
        else if (stride == 4) STEPS(4, 4);
        else if (width >= 4) STEPS(stride, 4);
        else if (width == 3) STEPS(stride, 3);
        else if (width == 2) STEPS(stride, 2);
        else STEPS(stride, 1);
        for (size_t r = 0; r < rows; ++r) row[r] += 4;
    }
#undef STEPS
    for (size_t r = 0; r < rows; ++r) {
        row[r] = first + r * step + 1;
        predict_part(row[r], r ? row[r - 1] : prior, (end - r) * stride, len, stride, kind[r]);
    }
}

// How many times four of the next rows are worth restoring at once. That takes as long as one row with the
// last predictor, or three with others that look to the left.
static int groups(const Byte *rows, size_t step, size_t count, size_t len, size_t stride)
{
    static const Byte effort[5] = {0, 1, 0, 1, 3};
    int sets = 0;
    for (size_t r = 0; sets < SETS && r + 4 <= count && len >= 16 && (len - 16) / stride >= r + 8; r += 4, ++sets)
        if (effort[rows[r * step]] + effort[rows[(r + 1) * step]] + effort[rows[(r + 2) * step]] + effort[rows[(r + 3) * step]] < 3)
            break;
    return sets;
}
#endif

bool predict_rows(Byte *rows, size_t step, size_t count, const Byte *prior, size_t len, int stride)
{
    const size_t pixel = (size_t)stride;
    if (stride < 1 || pixel > len) return false;
    for (size_t r = 0; r < count; ++r)
        if (rows[r * step] > 4) return false;
#define ABOVE(r) ((r) ? rows + ((r) - 1) * step + 1 : prior)
    for (size_t r = 0; r < count;) {
        int sets = 0;
#ifdef ABREAST
        // The last ones go together with some that are restored, which does not change those.
        const size_t from = count - r < 4 && count > 4 ? count - 4 : r;
        if (ABOVE(from)) sets = groups(rows + from * step, step, count - from, len, pixel);
        if (sets > 1) predict_group(rows + from * step, step, ABOVE(from), len, pixel, SETS);
        else if (sets) predict_group(rows + from * step, step, ABOVE(from), len, pixel, 1);
        if (sets) r = from;
#endif
        if (!sets) predict_part(rows + r * step + 1, ABOVE(r), 0, len, pixel, rows[r * step]);
        for (int k = 0; k < (sets ? 4 * sets : 1); ++k) rows[r++ * step] = 0;
    }
#undef ABOVE
    return true;
}

bool predict_all(Buffer *b, size_t len, int stride)
{
    enum { AT_ONCE = 8 };
    const size_t step = len + 1, count = b->len / step, rest = b->len % step;
    const Byte *prior = NULL;
    Byte *to = b->data;
    for (size_t r = 0, n; r < count; r += n) {
        Byte *rows = b->data + r * step;
        n = count - r < AT_ONCE ? count - r : AT_ONCE;
        if (!predict_rows(rows, step, n, prior, len, stride)) return false;
        for (size_t i = 0; i < n; ++i, to += len) memmove(to, rows + i * step + 1, len);
        prior = to - len;
    }
    const int kind = rest ? b->data[count * step] : 0;
    // The last row can end early. What is shorter than a pixel can also be the end of a line.
    if (rest > 1 && (rest > (size_t)stride || kind <= 4)) {
        if (!predict_row(memmove(to, b->data + count * step + 1, rest - 1), prior, rest - 1, stride, kind)) return false;
        to += rest - 1;
    }
    b->len = (size_t)(to - b->data);
    return true;
}
