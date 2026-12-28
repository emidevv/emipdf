// SPDX-License-Identifier: AGPL-3.0-or-later
#include "codec.h"
#include "bilevel.h"
#include "jbig2.h"
#include "jpx.h"
#include "filters.h"
#include "flate.h"
#include "func.h"
#include "native_fitz.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#include <immintrin.h>
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#include <arm_neon.h>
#endif

enum {
    MAX_IMAGE_PIXELS = 32u << 20,
    MAX_PACKED_PIXELS = 512u << 20,  // of one bit
    MAX_STREAM_BYTES = 128u << 20,
    MAX_FILTER_CHAIN = 8
};

// What is no number, like the difference of two infinite ones, becomes the lowest value.
static inline double clamp_range(double x, double lo, double hi) { return !(x >= lo) ? lo : x > hi ? hi : x; }
static inline double clamp01(double x) { return clamp_range(x, 0, 1); }
static inline uint16_t to_u16(double x)
{ return (uint16_t)(!(x > 0) ? 0 : x >= 1 ? 65535 : (unsigned)(x * 65535.0 + 0.5)); }
static inline Byte clamp_u8(int x) { return (Byte)(x < 0 ? 0 : x > 255 ? 255 : x); }

void decoded_image_free(DecodedImage *img)
{
    if (!img) return;
    mem_free(img->rgb);
    mem_free(img->rgb8);
    mem_free(img->alpha);
    mem_free(img->bits);
    *img = (DecodedImage){0};
}

void decoded_mask_free(DecodedMask *mask)
{
    if (!mask) return;
    mem_free(mask->alpha);
    mem_free(mask->bits);
    *mask = (DecodedMask){0};
}

static bool boolean_obj(Obj v, int fallback, int *out)
{
    if (!v.kind) *out = fallback;
    else if (word(v, "false")) *out = 0;
    else if (word(v, "true")) *out = 1;
    else return false;
    return true;
}

static bool param_nat(File *f, Obj dict, const char *key, size_t def, size_t max, size_t *v)
{
    Obj a = dict.kind ? get(f, dict, key) : (Obj){0};
    if (!a.kind || word(a, "null")) {
        *v = def;
        return true;
    }
    return natural(a, max, v);
}

static Obj unwrap_single(File *f, Obj v)
{
    if (v.kind == ARRAY && !item(v, 1).kind && item(v, 0).kind) return resolve(f, item(v, 0));
    return v;
}

// =========================================================================
// 1. Predictors for ALL bit depths (1, 2, 4, 8, 16) — ISO 32000-1 §7.4.4.4
// =========================================================================

static bool apply_predictor(File *f, Obj parms, Buffer *out)
{
    if (!parms.kind || word(parms, "null")) return true;
    if (parms.kind != DICT) return false;
    size_t pred, colors, cols, bpc;
    if (!param_nat(f, parms, "Predictor", 1, 15, &pred)) return false;
    if (pred == 1) return true;
    if ((pred != 2 && pred < 10) || !param_nat(f, parms, "Colors", 1, 32, &colors) || !colors ||
        !param_nat(f, parms, "Columns", 1, 1u << 26, &cols) || !cols ||
        !param_nat(f, parms, "BitsPerComponent", 8, 16, &bpc))
        return false;
    if (bpc != 1 && bpc != 2 && bpc != 4 && bpc != 8 && bpc != 16) return false;
    if (cols > (MAX_STREAM_BYTES * 8) / (colors * bpc)) return false;
    size_t row = (cols * colors * bpc + 7) / 8;
    if (!row) return false;

    if (pred == 2) {
        if (out->len % row != 0) return false;
        size_t rows = out->len / row;
        if (bpc == 8) {
            for (size_t r = 0; r < rows; ++r) {
                Byte *p = out->data + r * row;
                for (size_t j = colors; j < row; ++j) p[j] = (Byte)(p[j] + p[j - colors]);
            }
        } else if (bpc == 16) {
            for (size_t r = 0; r < rows; ++r) {
                Byte *p = out->data + r * row;
                for (size_t x = 1; x < cols; ++x) {
                    for (size_t c = 0; c < colors; ++c) {
                        size_t cur = (x * colors + c) * 2;
                        size_t prv = ((x - 1) * colors + c) * 2;
                        unsigned a = ((unsigned)p[prv] << 8) | p[prv + 1];
                        unsigned b = ((unsigned)p[cur] << 8) | p[cur + 1];
                        unsigned s = (a + b) & 0xFFFFu;
                        p[cur] = (Byte)(s >> 8);
                        p[cur + 1] = (Byte)(s & 0xFFu);
                    }
                }
            }
        } else {
            unsigned mask = (1u << bpc) - 1u;
            for (size_t r = 0; r < rows; ++r) {
                Byte *p = out->data + r * row;
                unsigned prev[32] = {0};
                for (size_t x = 0; x < cols; ++x) {
                    for (size_t c = 0; c < colors; ++c) {
                        size_t bit = (x * colors + c) * bpc;
                        size_t idx = bit >> 3;
                        unsigned shift = (unsigned)(8 - bpc - (bit & 7));
                        unsigned raw = (p[idx] >> shift) & mask;
                        unsigned val = (raw + prev[c]) & mask;
                        p[idx] = (Byte)((p[idx] & ~(mask << shift)) | (val << shift));
                        prev[c] = val;
                    }
                }
            }
        }
        return true;
    }

    // PNG predictors 10..15: byte-level with bpp = max(1, (colors * bpc + 7) / 8)
    size_t step = row + 1;
    if (out->len % step != 0) return false;
    int bpp = (int)((colors * bpc + 7) / 8);
    if (bpp < 1) bpp = 1;
    size_t dst = 0;
    for (size_t i = 0; i < out->len; i += step) {
        int kind = out->data[i];
        memmove(out->data + dst, out->data + i + 1, row);
        if (!predict_row(out->data + dst, dst ? out->data + dst - row : NULL, row, bpp, kind)) return false;
        dst += row;
    }
    out->len = dst;
    return true;
}

static bool rle_decode_lenient(Bytes src, Buffer *out, size_t limit, Pool *pool)
{
    if (filter_decode(RUN_FILTER, src, out, limit, false, pool)) return true;
    out->len = 0;
    for (size_t i = 0; i < src.len;) {
        unsigned c = src.data[i++];
        if (c == 128) return true;
        if (c < 128) {
            size_t count = c + 1;
            if (count > src.len - i || !append(out, src.data + i, count, limit)) return false;
            i += count;
        } else {
            size_t count = 257 - c;
            if (i == src.len || count > limit - out->len || !reserve(out, out->len + count, limit)) return false;
            memset(out->data + out->len, src.data[i++], count);
            out->len += count;
        }
    }
    return true;
}

// =========================================================================
// 2. Standard ITU-T T.81 JPEG Decoder (8x8 IDCT + libjpeg-turbo fancy upsampling)
//    Avoids IJG libjpeg-9's 16x16 DCT chroma ringing on subsampled JPEGs.
// =========================================================================

static unsigned u16be(const Byte *p) { return ((unsigned)p[0] << 8) | p[1]; }

enum { HUFF_FAST_BITS = 10, HUFF_FAST_SIZE = 1 << HUFF_FAST_BITS };

typedef struct {
    bool present;
    int eob_code, eob_len;
    int mincode[17], maxcode[17], valptr[17];
    Byte huffval[256];
    int32_t fast_raw[HUFF_FAST_SIZE];  // (sym << 8) | len
    // Fused sequential lookup:
    //   0 => slow (>10 bits)
    //   tag = (e >> 8) & 3:
    //     0: need extra bits, sym=(e>>16)&0xFF, len=e&15
    //     1: EOB, len=e&15
    //     2: ready! val=(e>>16), run=(e>>4)&15, total_len=e&15
    //     3: ZRL (run=16), len=e&15
    int32_t fast_dc[HUFF_FAST_SIZE];
    int32_t fast_ac[HUFF_FAST_SIZE];
} JpegHuff;

typedef struct {
    const Byte *data;
    size_t len, pos;
    uint64_t bitbuf;
    int bitcnt;
    bool hit_marker;
    Byte marker;
} JpegBits;

static void jbits_init(JpegBits *b, const Byte *data, size_t len, size_t pos)
{ *b = (JpegBits){.data = data, .len = len, .pos = pos}; }

static void jbits_fill_slow(JpegBits *b)
{
    while (b->bitcnt <= 55) {
        if (b->hit_marker || b->pos >= b->len) {
            b->bitbuf |= (uint64_t)0xFFu << (56 - b->bitcnt);
            b->bitcnt += 8;
            continue;
        }
        Byte c = b->data[b->pos++];
        if (c == 0xFF) {
            while (b->pos < b->len && b->data[b->pos] == 0xFF) ++b->pos;
            if (b->pos >= b->len) {
                b->hit_marker = true;
                b->marker = 0xD9;
                b->bitbuf |= (uint64_t)0xFFu << (56 - b->bitcnt);
                b->bitcnt += 8;
                continue;
            }
            Byte next = b->data[b->pos++];
            if (next != 0x00) {
                b->hit_marker = true;
                b->marker = next;
                b->bitbuf |= (uint64_t)0xFFu << (56 - b->bitcnt);
                b->bitcnt += 8;
                continue;
            }
        }
        b->bitbuf |= (uint64_t)c << (56 - b->bitcnt);
        b->bitcnt += 8;
    }
}

static inline void jbits_fill(JpegBits *b)
{
    if (b->bitcnt < 32 && !b->hit_marker && b->pos + 4 <= b->len) {
        uint32_t w;
        memcpy(&w, b->data + b->pos, 4);
        if ((((~w) - 0x01010101u) & w & 0x80808080u) == 0) {
            b->bitbuf |= (uint64_t)__builtin_bswap32(w) << (32 - b->bitcnt);
            b->pos += 4;
            b->bitcnt += 32;
            return;
        }
    }
    jbits_fill_slow(b);
}

static inline int jbits_get(JpegBits *b, int n)
{
    if (n == 0) return 0;
    if (b->bitcnt < n) jbits_fill(b);
    int v = (int)(b->bitbuf >> (64 - n));
    b->bitbuf <<= n;
    b->bitcnt -= n;
    return v;
}

static int jbits_huff_slow(JpegBits *b, const JpegHuff *h)
{
    if (b->bitcnt < 16) jbits_fill(b);
    int code = 0;
    for (int bits = 1; bits <= 16; ++bits) {
        code = (code << 1) | (int)((b->bitbuf >> (64 - bits)) & 1u);
        if (code <= h->maxcode[bits]) {
            b->bitbuf <<= bits;
            b->bitcnt -= bits;
            int idx = h->valptr[bits] + (code - h->mincode[bits]);
            return idx >= 0 && idx < 256 ? h->huffval[idx] : -1;
        }
    }
    return -1;
}

static inline int jbits_huff(JpegBits *b, const JpegHuff *h)
{
    if (b->bitcnt < 16) jbits_fill(b);
    unsigned peek = (unsigned)(b->bitbuf >> (64 - HUFF_FAST_BITS));
    int32_t e = h->fast_raw[peek];
    if (e) {
        int len = e & 0xFF;
        b->bitbuf <<= len;
        b->bitcnt -= len;
        return e >> 8;
    }
    return jbits_huff_slow(b, h);
}

static inline int jbits_extend(int v, int t)
{
    if (t == 0) return 0;
    int vt = 1 << (t - 1);
    return v < vt ? v - ((1 << t) - 1) : v;
}

static bool jhuff_build(JpegHuff *h, const Byte bits[16], const Byte *vals, int total)
{
    if (total > 256) return false;
    memset(h, 0, sizeof *h);
    memcpy(h->huffval, vals, (size_t)total);
    int code = 0, p = 0;
    for (int l = 1; l <= 16; ++l) {
        if (bits[l - 1] == 0) {
            h->mincode[l] = 0;
            h->maxcode[l] = -1;
            h->valptr[l] = 0;
        } else {
            h->valptr[l] = p;
            h->mincode[l] = code;
            for (int j = 0; j < bits[l - 1]; ++j) {
                if (code >= (1 << l)) return false;
                if (vals[p] == 0 && h->eob_len == 0) {
                    h->eob_code = code;
                    h->eob_len = l;
                }
                if (l <= HUFF_FAST_BITS) {
                    int sym = vals[p];
                    int shift = HUFF_FAST_BITS - l;
                    int base = code << shift;
                    int span = 1 << shift;
                    int32_t raw_e = (sym << 8) | l;
                    int r = sym >> 4, s = sym & 15;
                    for (int k = 0; k < span; ++k) {
                        h->fast_raw[base + k] = raw_e;
                        // DC fused table
                        if (sym == 0) {
                            h->fast_dc[base + k] = (2 << 8) | l;
                        } else if (sym <= 11 && l + sym <= HUFF_FAST_BITS) {
                            int extra = (k >> (shift - sym)) & ((1 << sym) - 1);
                            int val = jbits_extend(extra, sym);
                            h->fast_dc[base + k] = (int32_t)(((uint32_t)val << 16) | (2u << 8) | (uint32_t)(l + sym));
                        } else if (sym <= 11) {
                            h->fast_dc[base + k] = (int32_t)(((uint32_t)sym << 16) | (uint32_t)l);
                        }
                        // AC fused table
                        if (s == 0) {
                            h->fast_ac[base + k] = ((r == 15 ? 3 : 1) << 8) | l;
                        } else if (s <= 10 && l + s <= HUFF_FAST_BITS) {
                            int extra = (k >> (shift - s)) & ((1 << s) - 1);
                            int val = jbits_extend(extra, s);
                            h->fast_ac[base + k] =
                                (int32_t)(((uint32_t)val << 16) | (2u << 8) | ((uint32_t)r << 4) | (uint32_t)(l + s));
                        } else if (s <= 10) {
                            h->fast_ac[base + k] = (int32_t)(((uint32_t)sym << 16) | (uint32_t)l);
                        }
                    }
                }
                ++code;
                ++p;
            }
            h->maxcode[l] = code - 1;
        }
        code <<= 1;
    }
    h->present = true;
    return true;
}

static const Byte ZZ[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
                            41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
                            30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

typedef struct {
    int w, h, nf, maxH, maxV, mcus_x, mcus_y;
    bool progressive, has_sof, has_adobe;
    int adobe_transform, restart_interval;
    int cid[4], H[4], V[4], tq[4];
    int qt[4][64];
    int32_t qt_nat[4][64];
    bool qt_ok[4];
    JpegHuff dc[4], ac[4];
    int16_t *coeffs[4];
    int bw[4], bh[4];  // total blocks horizontally/vertically (MCU-padded)
} JpegState;

static void jpeg_free(JpegState *j)
{
    for (int c = 0; c < 4; ++c) mem_free(j->coeffs[c]);
    memset(j->coeffs, 0, sizeof j->coeffs);
}

static bool jpeg_consume_restart(JpegBits *br, int expected_rst)
{
    // Discard remaining bits in current byte
    br->bitcnt = 0;
    br->bitbuf = 0;
    if (br->hit_marker) {
        if (br->marker != (Byte)(0xD0 + (expected_rst & 7))) return false;
        br->hit_marker = false;
        br->marker = 0;
        return true;
    }
    while (br->pos < br->len && br->data[br->pos] == 0xFF) ++br->pos;
    if (br->pos >= br->len) return false;
    Byte m = br->data[br->pos++];
    return m == (Byte)(0xD0 + (expected_rst & 7));
}

static inline int16_t jpeg_add_dc(int *dc_pred, int diff)
{
    uint32_t u = (uint32_t)(*dc_pred) + (uint32_t)diff;
    *dc_pred = (int)u;
    return (int16_t)u;
}

// Sequential block decode directly into natural (row-major) order blk[64].
// Caller must pass a zeroed blk[64] (or only blk[0] is written when *dc_only is true).
static inline bool jpeg_decode_block_seq_nat(JpegBits *br, const JpegHuff *hdc, const JpegHuff *hac, int *dc_pred,
                                             int16_t *blk, bool *dc_only)
{
    if (br->bitcnt < 16) jbits_fill(br);
    unsigned peek = (unsigned)(br->bitbuf >> (64 - HUFF_FAST_BITS));
    int32_t de = hdc->fast_dc[peek];
    int diff;
    if (de) {
        int tag = (de >> 8) & 3;
        int len = de & 15;
        br->bitbuf <<= len;
        br->bitcnt -= len;
        if (tag == 2) {
            diff = de >> 16;
        } else {
            int t = (de >> 16) & 0xFF;
            if (br->bitcnt < t) jbits_fill(br);
            int v = (int)(br->bitbuf >> (64 - t));
            br->bitbuf <<= t;
            br->bitcnt -= t;
            diff = jbits_extend(v, t);
        }
    } else {
        int t = jbits_huff_slow(br, hdc);
        if (t < 0 || t > 11) return false;
        diff = t ? jbits_extend(jbits_get(br, t), t) : 0;
    }
    blk[0] = jpeg_add_dc(dc_pred, diff);
    bool has_ac = false;
    for (int k = 1; k < 64;) {
        if (br->bitcnt < 16) jbits_fill(br);
        unsigned apeek = (unsigned)(br->bitbuf >> (64 - HUFF_FAST_BITS));
        int32_t ae = hac->fast_ac[apeek];
        if (ae) {
            int tag = (ae >> 8) & 3;
            int len = ae & 15;
            br->bitbuf <<= len;
            br->bitcnt -= len;
            if (tag == 2) {
                k += (ae >> 4) & 15;
                if (k >= 64) return false;
                blk[ZZ[k]] = (int16_t)(ae >> 16);
                has_ac = true;
                ++k;
                continue;
            }
            if (tag == 1) break;  // EOB
            if (tag == 3) {
                k += 16;
                continue;
            }  // ZRL
            // tag == 0: need extra bits
            int sym = (ae >> 16) & 0xFF;
            int r = sym >> 4, s = sym & 15;
            k += r;
            if (k >= 64) return false;
            if (br->bitcnt < s) jbits_fill(br);
            int v = (int)(br->bitbuf >> (64 - s));
            br->bitbuf <<= s;
            br->bitcnt -= s;
            blk[ZZ[k]] = (int16_t)jbits_extend(v, s);
            has_ac = true;
            ++k;
            continue;
        }
        int rs = jbits_huff_slow(br, hac);
        if (rs < 0) return false;
        int r = rs >> 4, s = rs & 15;
        if (s == 0) {
            if (r == 15) {
                k += 16;
                continue;
            }
            break;
        }
        if (s > 10) return false;
        k += r;
        if (k >= 64) return false;
        blk[ZZ[k]] = (int16_t)jbits_extend(jbits_get(br, s), s);
        has_ac = true;
        ++k;
    }
    if (dc_only) *dc_only = !has_ac;
    return true;
}

static inline bool jpeg_decode_block_skip_ac(JpegBits *br, const JpegHuff *hdc, const JpegHuff *hac, int *dc_pred,
                                             int16_t *dc_out)
{
    if (br->bitcnt < 16) jbits_fill(br);
    unsigned peek = (unsigned)(br->bitbuf >> (64 - HUFF_FAST_BITS));
    int32_t de = hdc->fast_dc[peek];
    int diff;
    if (de) {
        int tag = (de >> 8) & 3;
        int len = de & 15;
        br->bitbuf <<= len;
        br->bitcnt -= len;
        if (tag == 2) {
            diff = de >> 16;
        } else {
            int t = (de >> 16) & 0xFF;
            if (br->bitcnt < t) jbits_fill(br);
            int v = (int)(br->bitbuf >> (64 - t));
            br->bitbuf <<= t;
            br->bitcnt -= t;
            diff = jbits_extend(v, t);
        }
    } else {
        int t = jbits_huff_slow(br, hdc);
        if (t < 0 || t > 11) return false;
        diff = t ? jbits_extend(jbits_get(br, t), t) : 0;
    }
    int16_t dc_val = jpeg_add_dc(dc_pred, diff);
    if (dc_out) *dc_out = dc_val;
    for (int k = 1; k < 64;) {
        if (br->bitcnt < 16) jbits_fill(br);
        unsigned apeek = (unsigned)(br->bitbuf >> (64 - HUFF_FAST_BITS));
        int32_t ae = hac->fast_ac[apeek];
        if (ae) {
            int tag = (ae >> 8) & 3;
            int len = ae & 15;
            br->bitbuf <<= len;
            br->bitcnt -= len;
            if (tag == 2) {
                k += ((ae >> 4) & 15) + 1;
                if (k > 64) return false;
                continue;
            }
            if (tag == 1) break;  // EOB
            if (tag == 3) {
                k += 16;
                continue;
            }  // ZRL
            int sym = (ae >> 16) & 0xFF;
            int r = sym >> 4, s = sym & 15;
            k += r + 1;
            if (k > 64) return false;
            if (br->bitcnt < s) jbits_fill(br);
            br->bitbuf <<= s;
            br->bitcnt -= s;
            continue;
        }
        int rs = jbits_huff_slow(br, hac);
        if (rs < 0) return false;
        int r = rs >> 4, s = rs & 15;
        if (s == 0) {
            if (r == 15) {
                k += 16;
                continue;
            }
            break;
        }
        if (s > 10) return false;
        k += r + 1;
        if (k > 64) return false;
        if (br->bitcnt < s) jbits_fill(br);
        br->bitbuf <<= s;
        br->bitcnt -= s;
    }
    return true;
}

static bool jpeg_decode_block_prog(JpegBits *br, const JpegHuff *hdc, const JpegHuff *hac, int *dc_pred, int *eobrun,
                                   int Ss, int Se, int Ah, int Al, int16_t *blk)
{
    if (Ss == 0) {
        if (Ah == 0) {
            int t = jbits_huff(br, hdc);
            if (t < 0 || t > 11) return false;
            int diff = t ? jbits_extend(jbits_get(br, t), t) : 0;
            (void)jpeg_add_dc(dc_pred, diff);
            blk[0] = (int16_t)((unsigned)(*dc_pred) << Al);
        } else {
            unsigned bit = (unsigned)jbits_get(br, 1);
            blk[0] = (int16_t)((uint16_t)blk[0] | (uint16_t)(bit << Al));
        }
        return true;
    }
    if (Ah == 0) {
        if (*eobrun > 0) {
            --(*eobrun);
            return true;
        }
        for (int k = Ss; k <= Se;) {
            int rs = jbits_huff(br, hac);
            if (rs < 0) return false;
            int r = rs >> 4, s = rs & 15;
            if (s == 0) {
                if (r == 15) {
                    k += 16;
                    continue;
                }
                *eobrun = (1 << r) + (r ? jbits_get(br, r) : 0) - 1;
                break;
            }
            if (s > 10) return false;
            k += r;
            if (k > Se) return false;
            int v = jbits_extend(jbits_get(br, s), s);
            blk[k] = (int16_t)((unsigned)v << Al);
            ++k;
        }
        return true;
    }
    // Progressive AC refinement (ITU-T T.81 Annex G.1.2.3)
    int p1 = 1 << Al, m1 = -p1;
    int k = Ss;
    if (*eobrun > 0) {
        for (; k <= Se; ++k) {
            if (blk[k] != 0 && jbits_get(br, 1)) blk[k] = (int16_t)(blk[k] + (blk[k] > 0 ? p1 : m1));
        }
        --(*eobrun);
        return true;
    }
    while (k <= Se) {
        int rs = jbits_huff(br, hac);
        if (rs < 0) return false;
        int r = rs >> 4, s = rs & 15;
        int val = 0;
        if (s == 0) {
            if (r < 15) {
                *eobrun = (1 << r) + (r ? jbits_get(br, r) : 0);
                for (; k <= Se; ++k) {
                    if (blk[k] != 0 && jbits_get(br, 1)) blk[k] = (int16_t)(blk[k] + (blk[k] > 0 ? p1 : m1));
                }
                --(*eobrun);
                return true;
            }
        } else if (s == 1) {
            val = jbits_get(br, 1) ? p1 : m1;
        } else return false;
        while (k <= Se) {
            if (blk[k] != 0) {
                if (jbits_get(br, 1)) blk[k] = (int16_t)(blk[k] + (blk[k] > 0 ? p1 : m1));
            } else {
                if (r == 0) break;
                --r;
            }
            ++k;
        }
        if (s == 1) {
            if (k > Se) return false;
            blk[k] = (int16_t)val;
        }
        ++k;
    }
    return true;
}

// The 8x8 inverse cosine transform, written from its definition in ITU-T T.81, A.3.3:
// f(x,y) = 1/4 sum over u,v of C(u) C(v) F(u,v) cos((2x+1) u pi/16) cos((2y+1) v pi/16), C(0) = 1/sqrt(2), otherwise 1.
// First the columns, then the rows. in_nat and qt_nat hold coefficients and quantizer row by row.
// Row x contains round(2^14 * sqrt(2) * C(k) * cos((2*x+1)*k*pi/16)).
// At 7-x only the odd cosines change sign. The two factors of sqrt(2)
// and the 1/4 in the definition give a total right shift of 14+14+3.
static const int32_t idct8_even[4][4] = {{16384, 21407, 16384, 8867},
                                         {16384, 8867, -16384, -21407},
                                         {16384, -8867, -16384, 21407},
                                         {16384, -21407, 16384, -8867}};
static const int32_t idct8_odd[4][4] = {{22725, 19266, 12873, 4520},
                                        {19266, -4520, -22725, -12873},
                                        {12873, -22725, 4520, 19266},
                                        {4520, -12873, 19266, -22725}};

// When the data needs wider sums, use the extra precision for the
// weights as well. These are the same cosines scaled by 2^27.
static const int32_t idct8_even_wide[4][4] = {{134217728, 175363913, 134217728, 72638111},
                                              {134217728, 72638111, -134217728, -175363913},
                                              {134217728, -72638111, -134217728, 175363913},
                                              {134217728, -175363913, 134217728, -72638111}};
static const int32_t idct8_odd_wide[4][4] = {{186165337, 157823352, 105454192, 37030588},
                                             {157823352, -37030588, -186165337, -105454192},
                                             {105454192, -186165337, 37030588, 157823352},
                                             {37030588, -105454192, 157823352, -186165337}};

static inline int32_t idct8_product(int16_t c, int32_t q)
{
    // At either limit every nonzero input already saturates.
    if (q < -32768) q = -32768;
    if (q > 32768) q = 32768;
    int32_t p = c * q;
    return p < -32768 ? -32768 : p > 32767 ? 32767 : p;
}

static inline Byte idct8_clip(int32_t x) { return x < -128 ? 0 : x > 127 ? 255 : (Byte)(x + 128); }

static inline Byte idct_dc_val(int32_t dc, int32_t qt0)
{
    // Both DC weights are exact. The byte clips before either 16-bit limit.
    int64_t p = (int64_t)dc * qt0 + 8 * 128 + 4;
    return p < 0 ? 0 : p >= 8 * 255 ? 255 : (Byte)(p / 8);
}

static inline void idct_8x8_dc_only(int32_t dc, int32_t qt0, Byte *out, int stride)
{
    Byte b = idct_dc_val(dc, qt0);
    for (int i = 0; i < 8; ++i) memset(out + (int64_t)i * stride, b, 8);
}

static inline int32_t idct8_round(int64_t a, int shift)
{
    // Round ties up. The offset keeps the shift nonnegative in C.
    const int64_t offset = (int64_t)1 << 61;
    a += offset + ((int64_t)1 << (shift - 1));
    return (int32_t)((a >> shift) - (offset >> shift));
}

static inline void idct8_sum(const int32_t *a, int32_t *b, int step, int shift, int wide)
{
    for (int x = 0; x < 4; ++x) {
        const int32_t *e = wide ? idct8_even_wide[x] : idct8_even[x];
        const int32_t *o = wide ? idct8_odd_wide[x] : idct8_odd[x];
        int64_t even = (int64_t)a[0] * e[0] + (int64_t)a[2] * e[1] + (int64_t)a[4] * e[2] + (int64_t)a[6] * e[3];
        int64_t odd = (int64_t)a[1] * o[0] + (int64_t)a[3] * o[1] + (int64_t)a[5] * o[2] + (int64_t)a[7] * o[3];
        b[x * step] = idct8_round(even + odd, shift);
        b[(7 - x) * step] = idct8_round(even - odd, shift);
    }
}

// 17500 * sum of absolute weights (122426) leaves room to round in
// 32 bits. Keeping four fractional bits lets a DC of -1024 fit too.
// In the wide case the sum is 1002910949. After shifting by 14 the
// column fits in 32 bits and the row magnitude stays below 2^61.
static const int16_t idct8_limit = 17500;

static inline int idct8_transform(const int32_t *f, int32_t *values, int wide)
{
    int32_t tmp[64], a[8];
    for (int u = 0; u < 8; ++u) {
        int ac = 0;
        a[0] = f[u];
        for (int v = 1; v < 8; ++v) {
            a[v] = f[v * 8 + u];
            ac |= a[v];
        }
        if (ac) idct8_sum(a, tmp + u, 8, wide ? 14 : 10, wide);
        else
            for (int y = 0; y < 8; ++y) tmp[y * 8 + u] = a[0] * (wide ? 8192 : 16);
    }
    if (!wide) {
        int large = 0;
        for (int i = 0; i < 64; ++i) large |= tmp[i] < -idct8_limit || tmp[i] > idct8_limit;
        if (large) return 0;
    }
    for (int y = 0; y < 8; ++y) idct8_sum(tmp + y * 8, values + y * 8, 1, wide ? 43 : 21, wide);
    return 1;
}

static inline void idct8_values(const int16_t *in, const int32_t *qt, int32_t *values, int wide)
{
    int32_t f[64];
    for (int i = 0; i < 64; ++i) {
        f[i] = idct8_product(in[i], qt[i]);
        wide |= f[i] < -idct8_limit || f[i] > idct8_limit;
    }
    if (wide || !idct8_transform(f, values, 0)) idct8_transform(f, values, 1);
}

// The vector versions already know when they need the wide calculation.
static void idct8_plain(const int16_t *in, const int32_t *qt, Byte *out, int stride, int wide)
{
    int32_t values[64];
    idct8_values(in, qt, values, wide);
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) out[(int64_t)y * stride + x] = idct8_clip(values[y * 8 + x]);
}

#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
// A quantizer narrowed here gives either a zero product or one large
// enough to repeat the calculation with the original 32-bit quantizer.
static inline __m256i idct8_dequant(__m256i in, const int32_t *qt)
{
    __m256i q = _mm256_packs_epi32(_mm256_loadu_si256((const void *)qt), _mm256_loadu_si256((const void *)(qt + 8)));
    in = _mm256_permute4x64_epi64(in, 0xd8);
    __m256i lo = _mm256_mullo_epi16(in, q), hi = _mm256_mulhi_epi16(in, q);
    return _mm256_packs_epi32(_mm256_unpacklo_epi16(lo, hi), _mm256_unpackhi_epi16(lo, hi));
}

static inline __m256i idct8_pair(int16_t a, int16_t b)
{ return _mm256_setr_epi16(a, b, a, b, a, b, a, b, a, b, a, b, a, b, a, b); }

static inline __m256i idct8_dot(__m256i a, __m256i b, const int32_t *t)
{ return _mm256_add_epi32(_mm256_madd_epi16(a, idct8_pair(t[0], t[2])), _mm256_madd_epi16(b, idct8_pair(t[1], t[3]))); }

static inline void idct8_columns(__m256i a, __m256i b, __m256i c, __m256i d, __m256i *p, int small)
{
    // Packing two rows kept their low columns in the low lane.
    __m256i e02 = _mm256_unpacklo_epi16(a, b), o13 = _mm256_unpackhi_epi16(a, b);
    __m256i e04 = _mm256_unpacklo_epi16(a, c), e26 = _mm256_unpacklo_epi16(b, d);
    __m256i o15 = _mm256_unpackhi_epi16(a, c), o37 = _mm256_unpackhi_epi16(b, d);
    __m256i y[8];
    for (int i = 0; i < 4; ++i) {
        const int32_t *te = idct8_even[i], *to = idct8_odd[i];
        __m256i e = small ? _mm256_madd_epi16(e02, idct8_pair(te[0], te[1])) : idct8_dot(e04, e26, te);
        __m256i o = small ? _mm256_madd_epi16(o13, idct8_pair(to[0], to[1])) : idct8_dot(o15, o37, to);
        e = _mm256_add_epi32(e, _mm256_set1_epi32(512));
        y[i] = _mm256_srai_epi32(_mm256_add_epi32(e, o), 10);
        y[7 - i] = _mm256_srai_epi32(_mm256_sub_epi32(e, o), 10);
    }
    for (int i = 0; i < 4; ++i) p[i] = _mm256_packs_epi32(y[i * 2], y[i * 2 + 1]);
}

// Pick coefficients k and k+2 from each row. Repeat them for x = 0..3.
// The first byte mask selects the two shorts at 0 and 2.
static inline __m256i idct8_terms(__m256i p, const int32_t t[4][4], int k)
{
    __m256i select = _mm256_set1_epi32(0x05040100 + k * 0x02020202);
    int j = k / 2;
    __m128i w = _mm_setr_epi16(t[0][j], t[0][j + 1], t[1][j], t[1][j + 1], t[2][j], t[2][j + 1], t[3][j], t[3][j + 1]);
    return _mm256_madd_epi16(_mm256_shuffle_epi8(p, select), _mm256_broadcastsi128_si256(w));
}

static inline void idct8_rows(__m256i p, Byte *out, int stride, int small)
{
    // Put one row in each 128-bit lane.
    p = _mm256_permute4x64_epi64(p, 0xd8);
    __m256i e = idct8_terms(p, idct8_even, 0);
    __m256i o = idct8_terms(p, idct8_odd, 1);
    if (!small) {
        e = _mm256_add_epi32(e, idct8_terms(p, idct8_even, 4));
        o = _mm256_add_epi32(o, idct8_terms(p, idct8_odd, 5));
    }
    e = _mm256_add_epi32(e, _mm256_set1_epi32(1 << 20));
    __m256i left = _mm256_srai_epi32(_mm256_add_epi32(e, o), 21);
    __m256i right = _mm256_srai_epi32(_mm256_sub_epi32(e, o), 21);
    __m256i s = _mm256_add_epi16(_mm256_packs_epi32(left, right), _mm256_set1_epi16(128));
    s = _mm256_packus_epi16(s, s);
    __m128i flip = _mm_setr_epi8(0, 1, 2, 3, 7, 6, 5, 4, 0, 1, 2, 3, 7, 6, 5, 4);
    s = _mm256_shuffle_epi8(s, _mm256_broadcastsi128_si256(flip));
    _mm_storel_epi64((void *)out, _mm256_castsi256_si128(s));
    _mm_storel_epi64((void *)(out + stride), _mm256_extracti128_si256(s, 1));
}

// The input limit and the column limit are the same.
static inline int idct8_large(__m256i a, __m256i b, __m256i c, __m256i d)
{
    __m256i m = _mm256_max_epu16(_mm256_abs_epi16(a), _mm256_abs_epi16(b));
    __m256i n = _mm256_max_epu16(_mm256_abs_epi16(c), _mm256_abs_epi16(d));
    __m256i excess = _mm256_subs_epu16(_mm256_max_epu16(m, n), _mm256_set1_epi16(idct8_limit));
    return !_mm256_testz_si256(excess, excess);
}

static void idct_8x8_nat(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    __m256i top = _mm256_loadu_si256((const void *)in_nat);
    __m256i next = _mm256_loadu_si256((const void *)(in_nat + 16));
    __m256i third = _mm256_loadu_si256((const void *)(in_nat + 32));
    __m256i last = _mm256_loadu_si256((const void *)(in_nat + 48));
    __m256i bottom = _mm256_or_si256(third, last);
    __m256i right = _mm256_and_si256(_mm256_or_si256(top, next), _mm256_set_epi64x(-1, 0, -1, 0));
    // With only the top left 4 by 4, both dot products lose two terms.
    __m256i rest = _mm256_or_si256(bottom, right);
    int small = _mm256_testz_si256(rest, rest);
    if (small && _mm256_testz_si256(top, _mm256_set_epi64x(-1, -1, -1, -65536)) && _mm256_testz_si256(next, next)) {
        idct_8x8_dc_only(in_nat[0], qt_nat[0], out, stride);
        return;
    }
    __m256i p[4];
    __m256i a = idct8_dequant(top, qt_nat);
    __m256i b = idct8_dequant(next, qt_nat + 16);
    __m256i c = small ? _mm256_setzero_si256() : idct8_dequant(third, qt_nat + 32);
    __m256i d = small ? _mm256_setzero_si256() : idct8_dequant(last, qt_nat + 48);
    if (idct8_large(a, b, c, d)) {
        idct8_plain(in_nat, qt_nat, out, stride, 1);
        return;
    }
    idct8_columns(a, b, c, d, p, small);
    if (idct8_large(p[0], p[1], p[2], p[3])) {
        idct8_plain(in_nat, qt_nat, out, stride, 1);
        return;
    }
    for (int i = 0; i < 4; ++i) idct8_rows(p[i], out + (int64_t)2 * i * stride, stride, small);
}
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
static inline int16x4_t idct8_dequant(const int16_t *in, const int32_t *qt)
{
    // A saturated quantizer and nonzero input will always take the wide path.
    int16x4_t q = vqmovn_s32(vld1q_s32(qt));
    return vqmovn_s32(vmull_s16(vld1_s16(in), q));
}

// Four columns at once. In the top left 4 by 4 the last two terms of
// each dot product vanish, and the other four columns need no work.
static inline int idct8_columns(const int16_t *in, const int32_t *qt, int16x4_t *y, int small)
{
    int16x4_t f[8], peak = vdup_n_s16(0);
    for (int v = 0; v < (small ? 4 : 8); ++v) {
        f[v] = idct8_dequant(in + v * 8, qt + v * 8);
        peak = vmax_s16(peak, vqabs_s16(f[v]));
    }
    if (vmaxv_s16(peak) > idct8_limit) return 0;
    for (int i = 0; i < 4; ++i) {
        int16x4_t te = vmovn_s32(vld1q_s32(idct8_even[i]));
        int16x4_t to = vmovn_s32(vld1q_s32(idct8_odd[i]));
        int32x4_t e = vmull_lane_s16(f[0], te, 0);
        int32x4_t o = vmull_lane_s16(f[1], to, 0);
        e = vmlal_lane_s16(e, f[2], te, 1);
        o = vmlal_lane_s16(o, f[3], to, 1);
        if (!small) {
            e = vmlal_lane_s16(e, f[4], te, 2);
            o = vmlal_lane_s16(o, f[5], to, 2);
            e = vmlal_lane_s16(e, f[6], te, 3);
            o = vmlal_lane_s16(o, f[7], to, 3);
        }
        y[i] = vqrshrn_n_s32(vaddq_s32(e, o), 10);
        y[7 - i] = vqrshrn_n_s32(vsubq_s32(e, o), 10);
        peak = vmax_s16(peak, vqabs_s16(y[i]));
        peak = vmax_s16(peak, vqabs_s16(y[7 - i]));
    }
    return vmaxv_s16(peak) <= idct8_limit;
}

static inline int16x4_t idct8_weights(const int32_t t[4][4], int k)
{
    int16x4_t w = {t[0][k], t[1][k], t[2][k], t[3][k]};
    return w;
}

// For the rows the lanes are x positions, so take a column of weights.
static inline void idct8_row(int16x4_t a, int16x4_t b, Byte *out, int small)
{
    int32x4_t e = vmull_lane_s16(idct8_weights(idct8_even, 0), a, 0);
    int32x4_t o = vmull_lane_s16(idct8_weights(idct8_odd, 0), a, 1);
    e = vmlal_lane_s16(e, idct8_weights(idct8_even, 1), a, 2);
    o = vmlal_lane_s16(o, idct8_weights(idct8_odd, 1), a, 3);
    if (!small) {
        e = vmlal_lane_s16(e, idct8_weights(idct8_even, 2), b, 0);
        o = vmlal_lane_s16(o, idct8_weights(idct8_odd, 2), b, 1);
        e = vmlal_lane_s16(e, idct8_weights(idct8_even, 3), b, 2);
        o = vmlal_lane_s16(o, idct8_weights(idct8_odd, 3), b, 3);
    }
    int16x4_t left = vmovn_s32(vrshrq_n_s32(vaddq_s32(e, o), 21));
    int16x4_t right = vmovn_s32(vrshrq_n_s32(vsubq_s32(e, o), 21));
    int16x8_t row = vcombine_s16(left, vrev64_s16(right));
    vst1_u8(out, vqmovun_s16(vaddq_s16(row, vdupq_n_s16(128))));
}

static void idct_8x8_nat(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    int16x8_t a = vld1q_s16(in_nat);
    int16x8_t b = vorrq_s16(vld1q_s16(in_nat + 8), vld1q_s16(in_nat + 16));
    b = vorrq_s16(b, vld1q_s16(in_nat + 24));
    int16x8_t bottom = vorrq_s16(vld1q_s16(in_nat + 32), vld1q_s16(in_nat + 40));
    bottom = vorrq_s16(bottom, vorrq_s16(vld1q_s16(in_nat + 48), vld1q_s16(in_nat + 56)));
    int16x4_t right = vget_high_s16(vorrq_s16(a, b));
    int small = !vmaxvq_u16(vreinterpretq_u16_s16(bottom)) && !vmaxv_u16(vreinterpret_u16_s16(right));
    if (small && !vmaxvq_u16(vreinterpretq_u16_s16(vorrq_s16(vsetq_lane_s16(0, a, 0), b)))) {
        idct_8x8_dc_only(in_nat[0], qt_nat[0], out, stride);
        return;
    }
    int16x4_t lo[8], hi[8];
    if (!idct8_columns(in_nat, qt_nat, lo, small) || (!small && !idct8_columns(in_nat + 4, qt_nat + 4, hi, 0))) {
        idct8_plain(in_nat, qt_nat, out, stride, 1);
        return;
    }
    for (int y = 0; y < 8; ++y) idct8_row(lo[y], small ? vdup_n_s16(0) : hi[y], out + (int64_t)y * stride, small);
}
#else
static void idct_8x8_nat(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    int ac = 0;
    for (int i = 1; i < 64; ++i) ac |= in_nat[i];
    if (!ac) idct_8x8_dc_only(in_nat[0], qt_nat[0], out, stride);
    else idct8_plain(in_nat, qt_nat, out, stride, 0);
}
#endif

// =========================================================================
// Exact Block-Average Scaled IDCTs (1/2 -> 4x4, 1/4 -> 2x2, 1/8 -> 1x1)
// Exact projection of orthonormal 8x8 IDCT onto 2x2, 4x4, or 8x8 averages
// directly from quantized DCT coefficients (AVX2 + AArch64 NEON + scalar).
// =========================================================================

static inline void idct_1x1_dc(int32_t dc, int32_t qt0, Byte *out) { out[0] = idct_dc_val(dc, qt0); }

static inline void idct_2x2_dc_only(int32_t dc, int32_t qt0, Byte *out, int stride)
{
    Byte v = idct_dc_val(dc, qt0);
    out[0] = v;
    out[1] = v;
    out[stride] = v;
    out[stride + 1] = v;
}

static inline void idct_4x4_dc_only(int32_t dc, int32_t qt0, Byte *out, int stride)
{
    Byte v = idct_dc_val(dc, qt0);
    uint32_t fill = (uint32_t)v * 0x01010101u;
    for (int y = 0; y < 4; ++y) memcpy(out + (ptrdiff_t)y * stride, &fill, 4);
}

// Zigzag bitmasks of AC coefficients with nonzero weight in exact block-average
// scaled IDCTs (idct_4x4_avg drops row/col 4; idct_2x2_avg drops rows/cols 2,4,6).
#define JPEG_MASK_4X4 UINT64_C(0xfdab9f7e7d76bbfe)
#define JPEG_MASK_TOP4 UINT64_C(0x0000000001063bfe)
#define JPEG_MASK_2X2 UINT64_C(0x942a05581550aa56)
#define JPEG_MASK_2X2_013 UINT64_C(0x0000000001002a56)
#define JPEG_MASK_TOP2 UINT64_C(0x0000000000000016)

// Zigzag-to-natural maps with dead coefficients redirected to dummy slot 64 (blk[65]).
static const uint8_t ZZ_4X4[64] = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 64, 25, 18, 11, 64, 5,  64, 19, 26, 64, 40, 48,
    41, 64, 27, 64, 13, 6,  7,  14, 21, 64, 64, 42, 49, 56, 57, 50, 43, 64, 29, 22, 15, 23,
    30, 64, 64, 51, 58, 59, 64, 45, 64, 31, 64, 46, 53, 64, 61, 54, 47, 55, 62, 63,
};
static const uint8_t ZZ_2X2[64] = {
    0,  1,  8,  64, 9,  64, 3,  64, 64, 24, 64, 25, 64, 11, 64, 5,  64, 64, 64, 64, 40, 64,
    41, 64, 27, 64, 13, 64, 7,  64, 64, 64, 64, 64, 64, 56, 57, 64, 43, 64, 29, 64, 15, 64,
    64, 64, 64, 64, 64, 59, 64, 45, 64, 31, 64, 64, 64, 64, 61, 64, 47, 64, 64, 63,
};

static inline int32_t clamp16k_mul(int16_t c, int32_t q)
{
    int64_t v = (int64_t)c * (int64_t)q;
    return v < -16384 ? -16384 : v > 16384 ? 16384 : (int32_t)v;
}

static inline int32_t clamp32k(int32_t v) { return v < -32768 ? -32768 : v > 32767 ? 32767 : v; }

static void idct_2x2_top2(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    int32_t r00 = clamp16k_mul(in_nat[0], qt_nat[0]);
    int32_t r10 = clamp16k_mul(in_nat[8], qt_nat[8]);
    int32_t ev0 = r00 * 8192, od0 = r10 * 7423;
    int32_t a0 = clamp32k((ev0 + od0 + 512) >> 10);
    int32_t b0 = clamp32k((ev0 - od0 + 512) >> 10);

    int32_t r01 = clamp16k_mul(in_nat[1], qt_nat[1]);
    int32_t r11 = clamp16k_mul(in_nat[9], qt_nat[9]);
    int32_t ev1 = r01 * 8192, od1 = r11 * 7423;
    int32_t a1 = clamp32k((ev1 + od1 + 512) >> 10);
    int32_t b1 = clamp32k((ev1 - od1 + 512) >> 10);

    const int32_t bias = (128 << 19) + (1 << 18);
    int32_t ae = a0 * 8192 + bias, ao = a1 * 7423;
    int32_t be = b0 * 8192 + bias, bo = b1 * 7423;
    out[0] = clamp_u8((ae + ao) >> 19);
    out[1] = clamp_u8((ae - ao) >> 19);
    out[stride + 0] = clamp_u8((be + bo) >> 19);
    out[stride + 1] = clamp_u8((be - bo) >> 19);
}

static void idct_2x2_013(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    static const int cols[3] = {0, 1, 3};
    int32_t a[3], b[3];
    for (int ci = 0; ci < 3; ++ci) {
        int col = cols[ci];
        int32_t r0 = clamp16k_mul(in_nat[0 * 8 + col], qt_nat[0 * 8 + col]);
        int32_t r1 = clamp16k_mul(in_nat[1 * 8 + col], qt_nat[1 * 8 + col]);
        int32_t r3 = clamp16k_mul(in_nat[3 * 8 + col], qt_nat[3 * 8 + col]);
        int32_t ev = r0 * 8192;
        int32_t od = r1 * 7423 + r3 * (-2607);
        a[ci] = clamp32k((ev + od + 512) >> 10);
        b[ci] = clamp32k((ev - od + 512) >> 10);
    }
    const int32_t bias = (128 << 19) + (1 << 18);
    int32_t ae = a[0] * 8192 + bias, ao = a[1] * 7423 + a[2] * (-2607);
    int32_t be = b[0] * 8192 + bias, bo = b[1] * 7423 + b[2] * (-2607);
    out[0] = clamp_u8((ae + ao) >> 19);
    out[1] = clamp_u8((ae - ao) >> 19);
    out[stride + 0] = clamp_u8((be + bo) >> 19);
    out[stride + 1] = clamp_u8((be - bo) >> 19);
}

#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
static inline __m256i deq_row_avx2(const int16_t *in_row, const int32_t *qt_row)
{
    const __m256i lo_lim = _mm256_set1_epi32(-16384);
    const __m256i hi_lim = _mm256_set1_epi32(16384);
    __m256i c = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)in_row));
    __m256i q = _mm256_loadu_si256((const __m256i *)qt_row);
    return _mm256_min_epi32(hi_lim, _mm256_max_epi32(lo_lim, _mm256_mullo_epi32(c, q)));
}

static void idct_2x2_avg(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    __m256i r0 = deq_row_avx2(in_nat + 0, qt_nat + 0);
    __m256i r1 = deq_row_avx2(in_nat + 8, qt_nat + 8);
    __m256i r3 = deq_row_avx2(in_nat + 24, qt_nat + 24);
    __m256i r5 = deq_row_avx2(in_nat + 40, qt_nat + 40);
    __m256i r7 = deq_row_avx2(in_nat + 56, qt_nat + 56);

    __m256i ev = _mm256_slli_epi32(r0, 13);
    __m256i od = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(r1, _mm256_set1_epi32(7423)),
                                                   _mm256_mullo_epi32(r3, _mm256_set1_epi32(-2607))),
                                  _mm256_add_epi32(_mm256_mullo_epi32(r5, _mm256_set1_epi32(1742)),
                                                   _mm256_mullo_epi32(r7, _mm256_set1_epi32(-1477))));
    const __m256i rnd1 = _mm256_set1_epi32(512);
    const __m256i c_lo = _mm256_set1_epi32(-32768), c_hi = _mm256_set1_epi32(32767);
    __m256i t0 = _mm256_min_epi32(
        c_hi, _mm256_max_epi32(c_lo, _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(ev, od), rnd1), 10)));
    __m256i t1 = _mm256_min_epi32(
        c_hi, _mm256_max_epi32(c_lo, _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(ev, od), rnd1), 10)));
    int32_t a[8], b[8];
    _mm256_storeu_si256((__m256i *)a, t0);
    _mm256_storeu_si256((__m256i *)b, t1);
    const int32_t bias = (128 << 19) + (1 << 18);
    int32_t ae = a[0] * 8192 + bias;
    int32_t ao = a[1] * 7423 + a[3] * (-2607) + a[5] * 1742 + a[7] * (-1477);
    int32_t be = b[0] * 8192 + bias;
    int32_t bo = b[1] * 7423 + b[3] * (-2607) + b[5] * 1742 + b[7] * (-1477);
    out[0] = clamp_u8((ae + ao) >> 19);
    out[1] = clamp_u8((ae - ao) >> 19);
    out[stride + 0] = clamp_u8((be + bo) >> 19);
    out[stride + 1] = clamp_u8((be - bo) >> 19);
}

static void idct_4x4_avg(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    __m256i r0 = deq_row_avx2(in_nat + 0, qt_nat + 0);
    __m256i r1 = deq_row_avx2(in_nat + 8, qt_nat + 8);
    __m256i r2 = deq_row_avx2(in_nat + 16, qt_nat + 16);
    __m256i r3 = deq_row_avx2(in_nat + 24, qt_nat + 24);
    __m256i r5 = deq_row_avx2(in_nat + 40, qt_nat + 40);
    __m256i r6 = deq_row_avx2(in_nat + 48, qt_nat + 48);
    __m256i r7 = deq_row_avx2(in_nat + 56, qt_nat + 56);

    __m256i e0 = _mm256_slli_epi32(r0, 13);
    __m256i e1 = _mm256_sub_epi32(_mm256_mullo_epi32(r2, _mm256_set1_epi32(7568)),
                                  _mm256_mullo_epi32(r6, _mm256_set1_epi32(3135)));
    __m256i p0 = _mm256_add_epi32(e0, e1);
    __m256i p1 = _mm256_sub_epi32(e0, e1);
    __m256i o0 = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(r1, _mm256_set1_epi32(10498)),
                                                   _mm256_mullo_epi32(r3, _mm256_set1_epi32(3686))),
                                  _mm256_add_epi32(_mm256_mullo_epi32(r5, _mm256_set1_epi32(-2463)),
                                                   _mm256_mullo_epi32(r7, _mm256_set1_epi32(-2088))));
    __m256i o1 = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(r1, _mm256_set1_epi32(4348)),
                                                   _mm256_mullo_epi32(r3, _mm256_set1_epi32(-8900))),
                                  _mm256_add_epi32(_mm256_mullo_epi32(r5, _mm256_set1_epi32(5946)),
                                                   _mm256_mullo_epi32(r7, _mm256_set1_epi32(-865))));
    const __m256i rnd1 = _mm256_set1_epi32(512);
    const __m256i c_lo = _mm256_set1_epi32(-32768), c_hi = _mm256_set1_epi32(32767);
    __m256i c0 = _mm256_min_epi32(
        c_hi, _mm256_max_epi32(c_lo, _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(p0, o0), rnd1), 10)));
    __m256i c1 = _mm256_min_epi32(
        c_hi, _mm256_max_epi32(c_lo, _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(p1, o1), rnd1), 10)));
    __m256i c2 = _mm256_min_epi32(
        c_hi, _mm256_max_epi32(c_lo, _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(p1, o1), rnd1), 10)));
    __m256i c3 = _mm256_min_epi32(
        c_hi, _mm256_max_epi32(c_lo, _mm256_srai_epi32(_mm256_add_epi32(_mm256_sub_epi32(p0, o0), rnd1), 10)));

    __m256i a0 = _mm256_unpacklo_epi32(c0, c1), a1 = _mm256_unpackhi_epi32(c0, c1);
    __m256i a2 = _mm256_unpacklo_epi32(c2, c3), a3 = _mm256_unpackhi_epi32(c2, c3);
    __m256i b0 = _mm256_unpacklo_epi64(a0, a2), b1 = _mm256_unpackhi_epi64(a0, a2);
    __m256i b2 = _mm256_unpacklo_epi64(a1, a3), b3 = _mm256_unpackhi_epi64(a1, a3);
    __m128i x0 = _mm256_castsi256_si128(b0), x1 = _mm256_castsi256_si128(b1);
    __m128i x2 = _mm256_castsi256_si128(b2), x3 = _mm256_castsi256_si128(b3);
    __m128i x5 = _mm256_extracti128_si256(b1, 1);
    __m128i x6 = _mm256_extracti128_si256(b2, 1);
    __m128i x7 = _mm256_extracti128_si256(b3, 1);

    const __m128i bias2 = _mm_set1_epi32((128 << 19) + (1 << 18));
    __m128i he0 = _mm_add_epi32(_mm_slli_epi32(x0, 13), bias2);
    __m128i he1 = _mm_sub_epi32(_mm_mullo_epi32(x2, _mm_set1_epi32(7568)), _mm_mullo_epi32(x6, _mm_set1_epi32(3135)));
    __m128i hp0 = _mm_add_epi32(he0, he1);
    __m128i hp1 = _mm_sub_epi32(he0, he1);
    __m128i ho0 = _mm_add_epi32(
        _mm_add_epi32(_mm_mullo_epi32(x1, _mm_set1_epi32(10498)), _mm_mullo_epi32(x3, _mm_set1_epi32(3686))),
        _mm_add_epi32(_mm_mullo_epi32(x5, _mm_set1_epi32(-2463)), _mm_mullo_epi32(x7, _mm_set1_epi32(-2088))));
    __m128i ho1 = _mm_add_epi32(
        _mm_add_epi32(_mm_mullo_epi32(x1, _mm_set1_epi32(4348)), _mm_mullo_epi32(x3, _mm_set1_epi32(-8900))),
        _mm_add_epi32(_mm_mullo_epi32(x5, _mm_set1_epi32(5946)), _mm_mullo_epi32(x7, _mm_set1_epi32(-865))));
    __m128i q0 = _mm_srai_epi32(_mm_add_epi32(hp0, ho0), 19);
    __m128i q1 = _mm_srai_epi32(_mm_add_epi32(hp1, ho1), 19);
    __m128i q2 = _mm_srai_epi32(_mm_sub_epi32(hp1, ho1), 19);
    __m128i q3 = _mm_srai_epi32(_mm_sub_epi32(hp0, ho0), 19);
    __m128i b16 = _mm_packus_epi16(_mm_packs_epi32(q0, q1), _mm_packs_epi32(q2, q3));
    __m128i tr = _mm_shuffle_epi8(b16, _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    uint32_t rows4[4];
    _mm_storeu_si128((__m128i *)rows4, tr);
    memcpy(out + 0 * (ptrdiff_t)stride, &rows4[0], 4);
    memcpy(out + 1 * (ptrdiff_t)stride, &rows4[1], 4);
    memcpy(out + 2 * (ptrdiff_t)stride, &rows4[2], 4);
    memcpy(out + 3 * (ptrdiff_t)stride, &rows4[3], 4);
}

static inline __m128i deq_row4_avx2(const int16_t *in_row, const int32_t *qt_row)
{
    const __m128i lo_lim = _mm_set1_epi32(-16384);
    const __m128i hi_lim = _mm_set1_epi32(16384);
    __m128i c = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i *)in_row));
    __m128i q = _mm_loadu_si128((const __m128i *)qt_row);
    return _mm_min_epi32(hi_lim, _mm_max_epi32(lo_lim, _mm_mullo_epi32(c, q)));
}

static void idct_4x4_top4(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    __m128i r0 = deq_row4_avx2(in_nat + 0, qt_nat + 0);
    __m128i r1 = deq_row4_avx2(in_nat + 8, qt_nat + 8);
    __m128i r2 = deq_row4_avx2(in_nat + 16, qt_nat + 16);
    __m128i r3 = deq_row4_avx2(in_nat + 24, qt_nat + 24);

    __m128i e0 = _mm_slli_epi32(r0, 13);
    __m128i e1 = _mm_mullo_epi32(r2, _mm_set1_epi32(7568));
    __m128i p0 = _mm_add_epi32(e0, e1), p1 = _mm_sub_epi32(e0, e1);
    __m128i o0 = _mm_add_epi32(_mm_mullo_epi32(r1, _mm_set1_epi32(10498)), _mm_mullo_epi32(r3, _mm_set1_epi32(3686)));
    __m128i o1 = _mm_add_epi32(_mm_mullo_epi32(r1, _mm_set1_epi32(4348)), _mm_mullo_epi32(r3, _mm_set1_epi32(-8900)));
    const __m128i rnd1 = _mm_set1_epi32(512);
    const __m128i c_lo = _mm_set1_epi32(-32768), c_hi = _mm_set1_epi32(32767);
    __m128i c0 =
        _mm_min_epi32(c_hi, _mm_max_epi32(c_lo, _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(p0, o0), rnd1), 10)));
    __m128i c1 =
        _mm_min_epi32(c_hi, _mm_max_epi32(c_lo, _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(p1, o1), rnd1), 10)));
    __m128i c2 =
        _mm_min_epi32(c_hi, _mm_max_epi32(c_lo, _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(p1, o1), rnd1), 10)));
    __m128i c3 =
        _mm_min_epi32(c_hi, _mm_max_epi32(c_lo, _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(p0, o0), rnd1), 10)));

    __m128i a0 = _mm_unpacklo_epi32(c0, c1), a1 = _mm_unpackhi_epi32(c0, c1);
    __m128i a2 = _mm_unpacklo_epi32(c2, c3), a3 = _mm_unpackhi_epi32(c2, c3);
    __m128i x0 = _mm_unpacklo_epi64(a0, a2), x1 = _mm_unpackhi_epi64(a0, a2);
    __m128i x2 = _mm_unpacklo_epi64(a1, a3), x3 = _mm_unpackhi_epi64(a1, a3);

    const __m128i bias2 = _mm_set1_epi32((128 << 19) + (1 << 18));
    __m128i he0 = _mm_add_epi32(_mm_slli_epi32(x0, 13), bias2);
    __m128i he1 = _mm_mullo_epi32(x2, _mm_set1_epi32(7568));
    __m128i hp0 = _mm_add_epi32(he0, he1), hp1 = _mm_sub_epi32(he0, he1);
    __m128i ho0 = _mm_add_epi32(_mm_mullo_epi32(x1, _mm_set1_epi32(10498)), _mm_mullo_epi32(x3, _mm_set1_epi32(3686)));
    __m128i ho1 = _mm_add_epi32(_mm_mullo_epi32(x1, _mm_set1_epi32(4348)), _mm_mullo_epi32(x3, _mm_set1_epi32(-8900)));
    __m128i q0 = _mm_srai_epi32(_mm_add_epi32(hp0, ho0), 19);
    __m128i q1 = _mm_srai_epi32(_mm_add_epi32(hp1, ho1), 19);
    __m128i q2 = _mm_srai_epi32(_mm_sub_epi32(hp1, ho1), 19);
    __m128i q3 = _mm_srai_epi32(_mm_sub_epi32(hp0, ho0), 19);
    __m128i b16 = _mm_packus_epi16(_mm_packs_epi32(q0, q1), _mm_packs_epi32(q2, q3));
    __m128i tr = _mm_shuffle_epi8(b16, _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    uint32_t rows4[4];
    _mm_storeu_si128((__m128i *)rows4, tr);
    memcpy(out + 0 * (ptrdiff_t)stride, &rows4[0], 4);
    memcpy(out + 1 * (ptrdiff_t)stride, &rows4[1], 4);
    memcpy(out + 2 * (ptrdiff_t)stride, &rows4[2], 4);
    memcpy(out + 3 * (ptrdiff_t)stride, &rows4[3], 4);
}
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
static inline void deq_row_neon(const int16_t *in_row, const int32_t *qt_row, int32x4_t *lo, int32x4_t *hi)
{
    int16x8_t m = vld1q_s16(in_row);
    int32x4_t lo_lim = vdupq_n_s32(-16384), hi_lim = vdupq_n_s32(16384);
    *lo = vminq_s32(hi_lim, vmaxq_s32(lo_lim, vmulq_s32(vmovl_s16(vget_low_s16(m)), vld1q_s32(qt_row))));
    *hi = vminq_s32(hi_lim, vmaxq_s32(lo_lim, vmulq_s32(vmovl_s16(vget_high_s16(m)), vld1q_s32(qt_row + 4))));
}

static void idct_2x2_avg(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    int32x4_t r0l, r0h, r1l, r1h, r3l, r3h, r5l, r5h, r7l, r7h;
    deq_row_neon(in_nat + 0, qt_nat + 0, &r0l, &r0h);
    deq_row_neon(in_nat + 8, qt_nat + 8, &r1l, &r1h);
    deq_row_neon(in_nat + 24, qt_nat + 24, &r3l, &r3h);
    deq_row_neon(in_nat + 40, qt_nat + 40, &r5l, &r5h);
    deq_row_neon(in_nat + 56, qt_nat + 56, &r7l, &r7h);

    int32x4_t evl = vshlq_n_s32(r0l, 13), evh = vshlq_n_s32(r0h, 13);
    int32x4_t odl = vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(r1l, 7423), r3l, -2607), r5l, 1742), r7l, -1477);
    int32x4_t odh = vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(r1h, 7423), r3h, -2607), r5h, 1742), r7h, -1477);
    int32x4_t rnd1 = vdupq_n_s32(512), c_lo = vdupq_n_s32(-32768), c_hi = vdupq_n_s32(32767);
    int32_t a[8], b[8];
    vst1q_s32(a, vminq_s32(c_hi, vmaxq_s32(c_lo, vshrq_n_s32(vaddq_s32(vaddq_s32(evl, odl), rnd1), 10))));
    vst1q_s32(a + 4, vminq_s32(c_hi, vmaxq_s32(c_lo, vshrq_n_s32(vaddq_s32(vaddq_s32(evh, odh), rnd1), 10))));
    vst1q_s32(b, vminq_s32(c_hi, vmaxq_s32(c_lo, vshrq_n_s32(vaddq_s32(vsubq_s32(evl, odl), rnd1), 10))));
    vst1q_s32(b + 4, vminq_s32(c_hi, vmaxq_s32(c_lo, vshrq_n_s32(vaddq_s32(vsubq_s32(evh, odh), rnd1), 10))));
    const int32_t bias = (128 << 19) + (1 << 18);
    int32_t ae = a[0] * 8192 + bias;
    int32_t ao = a[1] * 7423 + a[3] * (-2607) + a[5] * 1742 + a[7] * (-1477);
    int32_t be = b[0] * 8192 + bias;
    int32_t bo = b[1] * 7423 + b[3] * (-2607) + b[5] * 1742 + b[7] * (-1477);
    out[0] = clamp_u8((ae + ao) >> 19);
    out[1] = clamp_u8((ae - ao) >> 19);
    out[stride + 0] = clamp_u8((be + bo) >> 19);
    out[stride + 1] = clamp_u8((be - bo) >> 19);
}

static inline void neon_idct4_1d(int32x4_t x0, int32x4_t x1, int32x4_t x2, int32x4_t x3, int32x4_t x5, int32x4_t x6,
                                 int32x4_t x7, int32x4_t bias, bool clamp16, int32x4_t out[4])
{
    int32x4_t e0 = vaddq_s32(vshlq_n_s32(x0, 13), bias);
    int32x4_t e1 = vmlsq_n_s32(vmulq_n_s32(x2, 7568), x6, 3135);
    int32x4_t p0 = vaddq_s32(e0, e1), p1 = vsubq_s32(e0, e1);
    int32x4_t o0 = vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(x1, 10498), x3, 3686), x5, -2463), x7, -2088);
    int32x4_t o1 = vmlaq_n_s32(vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(x1, 4348), x3, -8900), x5, 5946), x7, -865);
    int32x4_t v[4] = {vaddq_s32(p0, o0), vaddq_s32(p1, o1), vsubq_s32(p1, o1), vsubq_s32(p0, o0)};
    if (clamp16) {
        int32x4_t c_lo = vdupq_n_s32(-32768), c_hi = vdupq_n_s32(32767);
        for (int i = 0; i < 4; ++i) out[i] = vminq_s32(c_hi, vmaxq_s32(c_lo, vshrq_n_s32(v[i], 10)));
    } else {
        for (int i = 0; i < 4; ++i) out[i] = vshrq_n_s32(v[i], 19);
    }
}

static inline void neon_trn4x4_s32(int32x4_t *a0, int32x4_t *a1, int32x4_t *a2, int32x4_t *a3)
{
    int32x4_t t0 = vtrn1q_s32(*a0, *a1), t1 = vtrn2q_s32(*a0, *a1);
    int32x4_t t2 = vtrn1q_s32(*a2, *a3), t3 = vtrn2q_s32(*a2, *a3);
    *a0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
    *a2 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
    *a1 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
    *a3 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
}

static void idct_4x4_avg(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    int32x4_t r0l, r0h, r1l, r1h, r2l, r2h, r3l, r3h, r5l, r5h, r6l, r6h, r7l, r7h;
    deq_row_neon(in_nat + 0, qt_nat + 0, &r0l, &r0h);
    deq_row_neon(in_nat + 8, qt_nat + 8, &r1l, &r1h);
    deq_row_neon(in_nat + 16, qt_nat + 16, &r2l, &r2h);
    deq_row_neon(in_nat + 24, qt_nat + 24, &r3l, &r3h);
    deq_row_neon(in_nat + 40, qt_nat + 40, &r5l, &r5h);
    deq_row_neon(in_nat + 48, qt_nat + 48, &r6l, &r6h);
    deq_row_neon(in_nat + 56, qt_nat + 56, &r7l, &r7h);

    int32x4_t cl[4], ch[4];
    int32x4_t rnd1 = vdupq_n_s32(512);
    neon_idct4_1d(r0l, r1l, r2l, r3l, r5l, r6l, r7l, rnd1, true, cl);
    neon_idct4_1d(r0h, r1h, r2h, r3h, r5h, r6h, r7h, rnd1, true, ch);
    neon_trn4x4_s32(&cl[0], &cl[1], &cl[2], &cl[3]);
    neon_trn4x4_s32(&ch[0], &ch[1], &ch[2], &ch[3]);

    int32x4_t q[4];
    int32x4_t bias2 = vdupq_n_s32((128 << 19) + (1 << 18));
    neon_idct4_1d(cl[0], cl[1], cl[2], cl[3], ch[1], ch[2], ch[3], bias2, false, q);

    uint8x16_t b16 = vcombine_u8(vqmovun_s16(vcombine_s16(vqmovn_s32(q[0]), vqmovn_s32(q[1]))),
                                 vqmovun_s16(vcombine_s16(vqmovn_s32(q[2]), vqmovn_s32(q[3]))));
    const uint8x16_t idx = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
    uint32_t rows4[4];
    vst1q_u32(rows4, vreinterpretq_u32_u8(vqtbl1q_u8(b16, idx)));
    memcpy(out + 0 * (ptrdiff_t)stride, &rows4[0], 4);
    memcpy(out + 1 * (ptrdiff_t)stride, &rows4[1], 4);
    memcpy(out + 2 * (ptrdiff_t)stride, &rows4[2], 4);
    memcpy(out + 3 * (ptrdiff_t)stride, &rows4[3], 4);
}

static inline int32x4_t deq_row4_neon(const int16_t *in_row, const int32_t *qt_row)
{
    int32x4_t lo_lim = vdupq_n_s32(-16384), hi_lim = vdupq_n_s32(16384);
    return vminq_s32(hi_lim, vmaxq_s32(lo_lim, vmulq_s32(vmovl_s16(vld1_s16(in_row)), vld1q_s32(qt_row))));
}

static inline void neon_idct4_top4_1d(int32x4_t x0, int32x4_t x1, int32x4_t x2, int32x4_t x3, int32x4_t bias,
                                      bool clamp16, int32x4_t out[4])
{
    int32x4_t e0 = vaddq_s32(vshlq_n_s32(x0, 13), bias);
    int32x4_t e1 = vmulq_n_s32(x2, 7568);
    int32x4_t p0 = vaddq_s32(e0, e1), p1 = vsubq_s32(e0, e1);
    int32x4_t o0 = vmlaq_n_s32(vmulq_n_s32(x1, 10498), x3, 3686);
    int32x4_t o1 = vmlaq_n_s32(vmulq_n_s32(x1, 4348), x3, -8900);
    int32x4_t v[4] = {vaddq_s32(p0, o0), vaddq_s32(p1, o1), vsubq_s32(p1, o1), vsubq_s32(p0, o0)};
    if (clamp16) {
        int32x4_t c_lo = vdupq_n_s32(-32768), c_hi = vdupq_n_s32(32767);
        for (int i = 0; i < 4; ++i) out[i] = vminq_s32(c_hi, vmaxq_s32(c_lo, vshrq_n_s32(v[i], 10)));
    } else {
        for (int i = 0; i < 4; ++i) out[i] = vshrq_n_s32(v[i], 19);
    }
}

static void idct_4x4_top4(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    int32x4_t r0 = deq_row4_neon(in_nat + 0, qt_nat + 0);
    int32x4_t r1 = deq_row4_neon(in_nat + 8, qt_nat + 8);
    int32x4_t r2 = deq_row4_neon(in_nat + 16, qt_nat + 16);
    int32x4_t r3 = deq_row4_neon(in_nat + 24, qt_nat + 24);
    int32x4_t c[4], q[4];
    neon_idct4_top4_1d(r0, r1, r2, r3, vdupq_n_s32(512), true, c);
    neon_trn4x4_s32(&c[0], &c[1], &c[2], &c[3]);
    neon_idct4_top4_1d(c[0], c[1], c[2], c[3], vdupq_n_s32((128 << 19) + (1 << 18)), false, q);
    uint8x16_t b16 = vcombine_u8(vqmovun_s16(vcombine_s16(vqmovn_s32(q[0]), vqmovn_s32(q[1]))),
                                 vqmovun_s16(vcombine_s16(vqmovn_s32(q[2]), vqmovn_s32(q[3]))));
    const uint8x16_t idx = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
    uint32_t rows4[4];
    vst1q_u32(rows4, vreinterpretq_u32_u8(vqtbl1q_u8(b16, idx)));
    memcpy(out + 0 * (ptrdiff_t)stride, &rows4[0], 4);
    memcpy(out + 1 * (ptrdiff_t)stride, &rows4[1], 4);
    memcpy(out + 2 * (ptrdiff_t)stride, &rows4[2], 4);
    memcpy(out + 3 * (ptrdiff_t)stride, &rows4[3], 4);
}
#else
static void idct_2x2_avg(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    static const int cols[5] = {0, 1, 3, 5, 7};
    int32_t a[8] = {0}, b[8] = {0};
    for (int ci = 0; ci < 5; ++ci) {
        int col = cols[ci];
        int32_t r0 = clamp16k_mul(in_nat[0 * 8 + col], qt_nat[0 * 8 + col]);
        int32_t r1 = clamp16k_mul(in_nat[1 * 8 + col], qt_nat[1 * 8 + col]);
        int32_t r3 = clamp16k_mul(in_nat[3 * 8 + col], qt_nat[3 * 8 + col]);
        int32_t r5 = clamp16k_mul(in_nat[5 * 8 + col], qt_nat[5 * 8 + col]);
        int32_t r7 = clamp16k_mul(in_nat[7 * 8 + col], qt_nat[7 * 8 + col]);
        int32_t ev = r0 * 8192;
        int32_t od = r1 * 7423 + r3 * (-2607) + r5 * 1742 + r7 * (-1477);
        a[col] = clamp32k((ev + od + 512) >> 10);
        b[col] = clamp32k((ev - od + 512) >> 10);
    }
    const int32_t bias = (128 << 19) + (1 << 18);
    int32_t ae = a[0] * 8192 + bias;
    int32_t ao = a[1] * 7423 + a[3] * (-2607) + a[5] * 1742 + a[7] * (-1477);
    int32_t be = b[0] * 8192 + bias;
    int32_t bo = b[1] * 7423 + b[3] * (-2607) + b[5] * 1742 + b[7] * (-1477);
    out[0] = clamp_u8((ae + ao) >> 19);
    out[1] = clamp_u8((ae - ao) >> 19);
    out[stride + 0] = clamp_u8((be + bo) >> 19);
    out[stride + 1] = clamp_u8((be - bo) >> 19);
}

static void idct_4x4_avg(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    int32_t tmp[4][8];
    for (int col = 0; col < 8; ++col) {
        if (col == 4) continue;
        int32_t r0 = clamp16k_mul(in_nat[0 * 8 + col], qt_nat[0 * 8 + col]);
        int32_t r1 = clamp16k_mul(in_nat[1 * 8 + col], qt_nat[1 * 8 + col]);
        int32_t r2 = clamp16k_mul(in_nat[2 * 8 + col], qt_nat[2 * 8 + col]);
        int32_t r3 = clamp16k_mul(in_nat[3 * 8 + col], qt_nat[3 * 8 + col]);
        int32_t r5 = clamp16k_mul(in_nat[5 * 8 + col], qt_nat[5 * 8 + col]);
        int32_t r6 = clamp16k_mul(in_nat[6 * 8 + col], qt_nat[6 * 8 + col]);
        int32_t r7 = clamp16k_mul(in_nat[7 * 8 + col], qt_nat[7 * 8 + col]);
        int32_t e0 = r0 * 8192, e1 = r2 * 7568 - r6 * 3135;
        int32_t p0 = e0 + e1, p1 = e0 - e1;
        int32_t o0 = r1 * 10498 + r3 * 3686 + r5 * (-2463) + r7 * (-2088);
        int32_t o1 = r1 * 4348 + r3 * (-8900) + r5 * 5946 + r7 * (-865);
        tmp[0][col] = clamp32k((p0 + o0 + 512) >> 10);
        tmp[1][col] = clamp32k((p1 + o1 + 512) >> 10);
        tmp[2][col] = clamp32k((p1 - o1 + 512) >> 10);
        tmp[3][col] = clamp32k((p0 - o0 + 512) >> 10);
    }
    const int32_t bias = (128 << 19) + (1 << 18);
    for (int row = 0; row < 4; ++row) {
        const int32_t *r = tmp[row];
        int32_t e0 = r[0] * 8192 + bias, e1 = r[2] * 7568 - r[6] * 3135;
        int32_t p0 = e0 + e1, p1 = e0 - e1;
        int32_t o0 = r[1] * 10498 + r[3] * 3686 + r[5] * (-2463) + r[7] * (-2088);
        int32_t o1 = r[1] * 4348 + r[3] * (-8900) + r[5] * 5946 + r[7] * (-865);
        Byte *dst = out + (ptrdiff_t)row * stride;
        dst[0] = clamp_u8((p0 + o0) >> 19);
        dst[1] = clamp_u8((p1 + o1) >> 19);
        dst[2] = clamp_u8((p1 - o1) >> 19);
        dst[3] = clamp_u8((p0 - o0) >> 19);
    }
}

static void idct_4x4_top4(const int16_t *in_nat, const int32_t *qt_nat, Byte *out, int stride)
{
    int32_t tmp[4][4];
    for (int col = 0; col < 4; ++col) {
        int32_t r0 = clamp16k_mul(in_nat[0 * 8 + col], qt_nat[0 * 8 + col]);
        int32_t r1 = clamp16k_mul(in_nat[1 * 8 + col], qt_nat[1 * 8 + col]);
        int32_t r2 = clamp16k_mul(in_nat[2 * 8 + col], qt_nat[2 * 8 + col]);
        int32_t r3 = clamp16k_mul(in_nat[3 * 8 + col], qt_nat[3 * 8 + col]);
        int32_t e0 = r0 * 8192, e1 = r2 * 7568;
        int32_t p0 = e0 + e1, p1 = e0 - e1;
        int32_t o0 = r1 * 10498 + r3 * 3686;
        int32_t o1 = r1 * 4348 + r3 * (-8900);
        tmp[0][col] = clamp32k((p0 + o0 + 512) >> 10);
        tmp[1][col] = clamp32k((p1 + o1 + 512) >> 10);
        tmp[2][col] = clamp32k((p1 - o1 + 512) >> 10);
        tmp[3][col] = clamp32k((p0 - o0 + 512) >> 10);
    }
    const int32_t bias = (128 << 19) + (1 << 18);
    for (int row = 0; row < 4; ++row) {
        const int32_t *r = tmp[row];
        int32_t e0 = r[0] * 8192 + bias, e1 = r[2] * 7568;
        int32_t p0 = e0 + e1, p1 = e0 - e1;
        int32_t o0 = r[1] * 10498 + r[3] * 3686;
        int32_t o1 = r[1] * 4348 + r[3] * (-8900);
        Byte *dst = out + (ptrdiff_t)row * stride;
        dst[0] = clamp_u8((p0 + o0) >> 19);
        dst[1] = clamp_u8((p1 + o1) >> 19);
        dst[2] = clamp_u8((p1 - o1) >> 19);
        dst[3] = clamp_u8((p0 - o0) >> 19);
    }
}
#endif

static inline void jpeg_idct_scaled_masked(int cdiv, uint64_t used, int16_t *blk, const int32_t *qt, Byte *dst,
                                           int stride, bool clear_blk)
{
    if (cdiv == 2) {
        if (!used) {
            idct_4x4_dc_only(blk[0], qt[0], dst, stride);
            if (clear_blk) blk[0] = 0;
            return;
        }
        if (!(used & ~JPEG_MASK_TOP4)) {
            idct_4x4_top4(blk, qt, dst, stride);
            if (clear_blk) {
                memset(blk + 0, 0, 8);
                memset(blk + 8, 0, 8);
                memset(blk + 16, 0, 8);
                memset(blk + 24, 0, 8);
            }
            return;
        }
        idct_4x4_avg(blk, qt, dst, stride);
        if (clear_blk) memset(blk, 0, 64 * sizeof(int16_t));
    } else if (cdiv == 4) {
        if (!used) {
            idct_2x2_dc_only(blk[0], qt[0], dst, stride);
            if (clear_blk) blk[0] = 0;
            return;
        }
        if (!(used & ~JPEG_MASK_TOP2)) {
            idct_2x2_top2(blk, qt, dst, stride);
            if (clear_blk) { blk[0] = blk[1] = blk[8] = blk[9] = 0; }
            return;
        }
        if (!(used & ~JPEG_MASK_2X2_013)) {
            idct_2x2_013(blk, qt, dst, stride);
            if (clear_blk) {
                blk[0] = blk[1] = blk[3] = 0;
                blk[8] = blk[9] = blk[11] = 0;
                blk[24] = blk[25] = blk[27] = 0;
            }
            return;
        }
        idct_2x2_avg(blk, qt, dst, stride);
        if (clear_blk) memset(blk, 0, 64 * sizeof(int16_t));
    } else if (cdiv == 8) {
        idct_1x1_dc(blk[0], qt[0], dst);
        if (clear_blk) blk[0] = 0;
    } else {
        if (!used) {
            idct_8x8_dc_only(blk[0], qt[0], dst, stride);
            if (clear_blk) blk[0] = 0;
        } else {
            idct_8x8_nat(blk, qt, dst, stride);
            if (clear_blk) memset(blk, 0, 64 * sizeof(int16_t));
        }
    }
}

static inline void jpeg_idct_block_scaled(int div, bool dc_only, const int16_t *blk, const int32_t *qt, Byte *dst,
                                          int stride)
{
    if (div == 1) {
        if (dc_only) idct_8x8_dc_only(blk[0], qt[0], dst, stride);
        else idct_8x8_nat(blk, qt, dst, stride);
    } else if (div == 2) {
        if (dc_only) idct_4x4_dc_only(blk[0], qt[0], dst, stride);
        else idct_4x4_avg(blk, qt, dst, stride);
    } else if (div == 4) {
        if (dc_only) idct_2x2_dc_only(blk[0], qt[0], dst, stride);
        else idct_2x2_avg(blk, qt, dst, stride);
    } else {
        idct_1x1_dc(blk[0], qt[0], dst);
    }
}

static void jpeg_idct_block_scaled_zz(int div, const int16_t *in_zz, const int32_t *qt, Byte *dst, int stride)
{
    if (div == 8) {
        idct_1x1_dc(in_zz[0], qt[0], dst);
        return;
    }
    int16_t nat[64];
    for (int k = 0; k < 64; ++k) nat[ZZ[k]] = in_zz[k];
    jpeg_idct_block_scaled(div, false, nat, qt, dst, stride);
}

// =========================================================================
// Vectorized Fancy Upsampling ([3/4, 1/4]) and YCbCr/YCCK Color Conversion
// (AVX2 + AArch64 NEON twin + scalar fallback)
// =========================================================================

static void upsample_h2v1_span(const Byte *src, int cw, Byte *dst, int x0, int x1)
{
    int x = x0;
    if (cw <= 1 || x1 - x0 <= 4) {
        for (; x < x1; ++x) {
            int r = x >> 1;
            if (x == 0 || cw == 1) dst[x - x0] = src[0];
            else if ((x & 1) == 0) dst[x - x0] = (Byte)((3 * src[r] + src[r - 1] + 1) >> 2);
            else if (r + 1 < cw) dst[x - x0] = (Byte)((3 * src[r] + src[r + 1] + 2) >> 2);
            else dst[x - x0] = src[cw - 1];
        }
        return;
    }
    while (x < x1 && (x < 2 || (x & 1))) {
        int r = x >> 1;
        if (x == 0) dst[x - x0] = src[0];
        else if ((x & 1) == 0) dst[x - x0] = (Byte)((3 * src[r] + src[r - 1] + 1) >> 2);
        else if (r + 1 < cw) dst[x - x0] = (Byte)((3 * src[r] + src[r + 1] + 2) >> 2);
        else dst[x - x0] = src[cw - 1];
        ++x;
    }
    int rx = x >> 1;
    int rx_lim = cw - 1;
    if (2 * rx_lim > x1) rx_lim = x1 >> 1;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    const __m256i one = _mm256_set1_epi16(1);
    const __m256i two = _mm256_set1_epi16(2);
    for (; rx + 16 <= rx_lim; rx += 16) {
        __m256i c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + rx)));
        __m256i l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + rx - 1)));
        __m256i r = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + rx + 1)));
        __m256i c3 = _mm256_add_epi16(c, _mm256_slli_epi16(c, 1));
        __m256i ev = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(c3, l), one), 2);
        __m256i od = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(c3, r), two), 2);
        __m128i ev8 = _mm_packus_epi16(_mm256_castsi256_si128(ev), _mm256_extracti128_si256(ev, 1));
        __m128i od8 = _mm_packus_epi16(_mm256_castsi256_si128(od), _mm256_extracti128_si256(od, 1));
        _mm_storeu_si128((__m128i *)(dst + 2 * rx - x0), _mm_unpacklo_epi8(ev8, od8));
        _mm_storeu_si128((__m128i *)(dst + 2 * rx - x0 + 16), _mm_unpackhi_epi8(ev8, od8));
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    const uint16x8_t one = vdupq_n_u16(1), two = vdupq_n_u16(2);
    for (; rx + 16 <= rx_lim; rx += 16) {
        uint8x16_t vc = vld1q_u8(src + rx), vl = vld1q_u8(src + rx - 1), vr = vld1q_u8(src + rx + 1);
        uint16x8_t cl = vmovl_u8(vget_low_u8(vc)), ch = vmovl_u8(vget_high_u8(vc));
        uint16x8_t c3l = vaddq_u16(cl, vshlq_n_u16(cl, 1));
        uint16x8_t c3h = vaddq_u16(ch, vshlq_n_u16(ch, 1));
        uint8x16_t ev8 = vcombine_u8(vshrn_n_u16(vaddq_u16(vaddq_u16(c3l, vmovl_u8(vget_low_u8(vl))), one), 2),
                                     vshrn_n_u16(vaddq_u16(vaddq_u16(c3h, vmovl_u8(vget_high_u8(vl))), one), 2));
        uint8x16_t od8 = vcombine_u8(vshrn_n_u16(vaddq_u16(vaddq_u16(c3l, vmovl_u8(vget_low_u8(vr))), two), 2),
                                     vshrn_n_u16(vaddq_u16(vaddq_u16(c3h, vmovl_u8(vget_high_u8(vr))), two), 2));
        uint8x16x2_t pair = {{ev8, od8}};
        vst2q_u8(dst + 2 * rx - x0, pair);
    }
#endif
    for (x = 2 * rx; x < x1; ++x) {
        int r = x >> 1;
        if ((x & 1) == 0) dst[x - x0] = (Byte)((3 * src[r] + src[r - 1] + 1) >> 2);
        else if (r + 1 < cw) dst[x - x0] = (Byte)((3 * src[r] + src[r + 1] + 2) >> 2);
        else dst[x - x0] = src[cw - 1];
    }
}

static void upsample_h1v2_row(const Byte *p0, const Byte *p1, int w, int bias, Byte *dst)
{
    int x = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    __m256i vb = _mm256_set1_epi16((short)bias);
    for (; x + 16 <= w; x += 16) {
        __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p0 + x)));
        __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p1 + x)));
        __m256i s = _mm256_srli_epi16(
            _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(a, _mm256_slli_epi16(a, 1)), b), vb), 2);
        _mm_storeu_si128((__m128i *)(dst + x),
                         _mm_packus_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)));
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    uint16x8_t vb = vdupq_n_u16((uint16_t)bias);
    for (; x + 16 <= w; x += 16) {
        uint8x16_t a = vld1q_u8(p0 + x), b = vld1q_u8(p1 + x);
        uint16x8_t sl =
            vaddq_u16(vaddq_u16(vaddl_u8(vget_low_u8(a), vget_low_u8(b)), vshll_n_u8(vget_low_u8(a), 1)), vb);
        uint16x8_t sh =
            vaddq_u16(vaddq_u16(vaddl_u8(vget_high_u8(a), vget_high_u8(b)), vshll_n_u8(vget_high_u8(a), 1)), vb);
        vst1q_u8(dst + x, vcombine_u8(vshrn_n_u16(sl, 2), vshrn_n_u16(sh, 2)));
    }
#endif
    for (; x < w; ++x) dst[x] = (Byte)((3 * p0[x] + p1[x] + bias) >> 2);
}

static void upsample_h2v2_span(const Byte *p0, const Byte *p1, int cw, Byte *dst, int x0, int x1)
{
    int x = x0;
    if (cw <= 1 || x1 - x0 <= 4) {
        for (; x < x1; ++x) {
            int r = x >> 1;
            int vc = 3 * p0[r] + p1[r];
            int val;
            if (x == 0 || cw == 1) val = (4 * vc + 8) >> 4;
            else if ((x & 1) == 0) val = (3 * vc + (3 * p0[r - 1] + p1[r - 1]) + 7) >> 4;
            else if (r + 1 < cw) val = (3 * vc + (3 * p0[r + 1] + p1[r + 1]) + 8) >> 4;
            else val = (4 * vc + 7) >> 4;
            dst[x - x0] = (Byte)val;
        }
        return;
    }
    while (x < x1 && (x < 2 || (x & 1))) {
        int r = x >> 1;
        int vc = 3 * p0[r] + p1[r];
        int val;
        if (x == 0) val = (4 * vc + 8) >> 4;
        else if ((x & 1) == 0) val = (3 * vc + (3 * p0[r - 1] + p1[r - 1]) + 7) >> 4;
        else if (r + 1 < cw) val = (3 * vc + (3 * p0[r + 1] + p1[r + 1]) + 8) >> 4;
        else val = (4 * vc + 7) >> 4;
        dst[x - x0] = (Byte)val;
        ++x;
    }
    int rx = x >> 1;
    int rx_lim = cw - 1;
    if (2 * rx_lim > x1) rx_lim = x1 >> 1;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    const __m256i sev = _mm256_set1_epi16(7);
    const __m256i eig = _mm256_set1_epi16(8);
    for (; rx + 16 <= rx_lim; rx += 16) {
        __m256i a_c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p0 + rx)));
        __m256i b_c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p1 + rx)));
        __m256i a_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p0 + rx - 1)));
        __m256i b_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p1 + rx - 1)));
        __m256i a_r = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p0 + rx + 1)));
        __m256i b_r = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p1 + rx + 1)));
        __m256i vc = _mm256_add_epi16(_mm256_add_epi16(a_c, _mm256_slli_epi16(a_c, 1)), b_c);
        __m256i vl = _mm256_add_epi16(_mm256_add_epi16(a_l, _mm256_slli_epi16(a_l, 1)), b_l);
        __m256i vr = _mm256_add_epi16(_mm256_add_epi16(a_r, _mm256_slli_epi16(a_r, 1)), b_r);
        __m256i vc3 = _mm256_add_epi16(vc, _mm256_slli_epi16(vc, 1));
        __m256i ev = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(vc3, vl), sev), 4);
        __m256i od = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(vc3, vr), eig), 4);
        __m128i ev8 = _mm_packus_epi16(_mm256_castsi256_si128(ev), _mm256_extracti128_si256(ev, 1));
        __m128i od8 = _mm_packus_epi16(_mm256_castsi256_si128(od), _mm256_extracti128_si256(od, 1));
        _mm_storeu_si128((__m128i *)(dst + 2 * rx - x0), _mm_unpacklo_epi8(ev8, od8));
        _mm_storeu_si128((__m128i *)(dst + 2 * rx - x0 + 16), _mm_unpackhi_epi8(ev8, od8));
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    const uint16x8_t sev = vdupq_n_u16(7), eig = vdupq_n_u16(8);
    for (; rx + 16 <= rx_lim; rx += 16) {
        uint8x16_t a_c = vld1q_u8(p0 + rx), b_c = vld1q_u8(p1 + rx);
        uint8x16_t a_l = vld1q_u8(p0 + rx - 1), b_l = vld1q_u8(p1 + rx - 1);
        uint8x16_t a_r = vld1q_u8(p0 + rx + 1), b_r = vld1q_u8(p1 + rx + 1);
        uint16x8_t vcl = vaddq_u16(vaddl_u8(vget_low_u8(a_c), vget_low_u8(b_c)), vshll_n_u8(vget_low_u8(a_c), 1));
        uint16x8_t vch = vaddq_u16(vaddl_u8(vget_high_u8(a_c), vget_high_u8(b_c)), vshll_n_u8(vget_high_u8(a_c), 1));
        uint16x8_t vll = vaddq_u16(vaddl_u8(vget_low_u8(a_l), vget_low_u8(b_l)), vshll_n_u8(vget_low_u8(a_l), 1));
        uint16x8_t vlh = vaddq_u16(vaddl_u8(vget_high_u8(a_l), vget_high_u8(b_l)), vshll_n_u8(vget_high_u8(a_l), 1));
        uint16x8_t vrl = vaddq_u16(vaddl_u8(vget_low_u8(a_r), vget_low_u8(b_r)), vshll_n_u8(vget_low_u8(a_r), 1));
        uint16x8_t vrh = vaddq_u16(vaddl_u8(vget_high_u8(a_r), vget_high_u8(b_r)), vshll_n_u8(vget_high_u8(a_r), 1));
        uint16x8_t vc3l = vaddq_u16(vcl, vshlq_n_u16(vcl, 1));
        uint16x8_t vc3h = vaddq_u16(vch, vshlq_n_u16(vch, 1));
        uint8x16_t ev8 = vcombine_u8(vshrn_n_u16(vaddq_u16(vaddq_u16(vc3l, vll), sev), 4),
                                     vshrn_n_u16(vaddq_u16(vaddq_u16(vc3h, vlh), sev), 4));
        uint8x16_t od8 = vcombine_u8(vshrn_n_u16(vaddq_u16(vaddq_u16(vc3l, vrl), eig), 4),
                                     vshrn_n_u16(vaddq_u16(vaddq_u16(vc3h, vrh), eig), 4));
        uint8x16x2_t pair = {{ev8, od8}};
        vst2q_u8(dst + 2 * rx - x0, pair);
    }
#endif
    for (x = 2 * rx; x < x1; ++x) {
        int r = x >> 1;
        int vc = 3 * p0[r] + p1[r];
        int val;
        if ((x & 1) == 0) val = (3 * vc + (3 * p0[r - 1] + p1[r - 1]) + 7) >> 4;
        else if (r + 1 < cw) val = (3 * vc + (3 * p0[r + 1] + p1[r + 1]) + 8) >> 4;
        else val = (4 * vc + 7) >> 4;
        dst[x - x0] = (Byte)val;
    }
}

static void ycbcr_to_rgb_row(const Byte *py, const Byte *pcb, const Byte *pcr, Byte *dst, int w)
{
    int x = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    const __m256i v128 = _mm256_set1_epi16(128);
    const __m256i k_cr_r = _mm256_set1_epi16(22970);
    const __m256i k_cb_g = _mm256_set1_epi16(-5638);
    const __m256i k_cr_g = _mm256_set1_epi16(-11700);
    const __m256i k_cb_b = _mm256_set1_epi16(29032);
    const __m128i mr0 = _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5);
    const __m128i mg0 = _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1);
    const __m128i mb0 = _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);
    const __m128i mr1 = _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1);
    const __m128i mg1 = _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10);
    const __m128i mb1 = _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1);
    const __m128i mr2 = _mm_setr_epi8(-1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1);
    const __m128i mg2 = _mm_setr_epi8(-1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1);
    const __m128i mb2 = _mm_setr_epi8(10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15);
    for (; x + 16 <= w; x += 16) {
        __m256i Y = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(py + x)));
        __m256i cb = _mm256_slli_epi16(
            _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(pcb + x))), v128), 1);
        __m256i cr = _mm256_slli_epi16(
            _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(pcr + x))), v128), 1);
        __m256i R = _mm256_add_epi16(Y, _mm256_mulhrs_epi16(cr, k_cr_r));
        __m256i G =
            _mm256_add_epi16(Y, _mm256_add_epi16(_mm256_mulhrs_epi16(cb, k_cb_g), _mm256_mulhrs_epi16(cr, k_cr_g)));
        __m256i B = _mm256_add_epi16(Y, _mm256_mulhrs_epi16(cb, k_cb_b));
        __m128i r8 = _mm_packus_epi16(_mm256_castsi256_si128(R), _mm256_extracti128_si256(R, 1));
        __m128i g8 = _mm_packus_epi16(_mm256_castsi256_si128(G), _mm256_extracti128_si256(G, 1));
        __m128i b8 = _mm_packus_epi16(_mm256_castsi256_si128(B), _mm256_extracti128_si256(B, 1));
        __m128i o0 =
            _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r8, mr0), _mm_shuffle_epi8(g8, mg0)), _mm_shuffle_epi8(b8, mb0));
        __m128i o1 =
            _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r8, mr1), _mm_shuffle_epi8(g8, mg1)), _mm_shuffle_epi8(b8, mb1));
        __m128i o2 =
            _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(r8, mr2), _mm_shuffle_epi8(g8, mg2)), _mm_shuffle_epi8(b8, mb2));
        _mm_storeu_si128((__m128i *)(dst + 3 * x), o0);
        _mm_storeu_si128((__m128i *)(dst + 3 * x + 16), o1);
        _mm_storeu_si128((__m128i *)(dst + 3 * x + 32), o2);
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    const int16x8_t v128 = vdupq_n_s16(128);
    for (; x + 16 <= w; x += 16) {
        uint8x16_t uy = vld1q_u8(py + x), ucb = vld1q_u8(pcb + x), ucr = vld1q_u8(pcr + x);
        int16x8_t yl = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(uy)));
        int16x8_t yh = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(uy)));
        int16x8_t cbl = vshlq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ucb))), v128), 1);
        int16x8_t cbh = vshlq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ucb))), v128), 1);
        int16x8_t crl = vshlq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ucr))), v128), 1);
        int16x8_t crh = vshlq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ucr))), v128), 1);
        uint8x16_t r8 = vcombine_u8(vqmovun_s16(vaddq_s16(yl, vqrdmulhq_n_s16(crl, 22970))),
                                    vqmovun_s16(vaddq_s16(yh, vqrdmulhq_n_s16(crh, 22970))));
        uint8x16_t g8 = vcombine_u8(
            vqmovun_s16(vaddq_s16(yl, vaddq_s16(vqrdmulhq_n_s16(cbl, -5638), vqrdmulhq_n_s16(crl, -11700)))),
            vqmovun_s16(vaddq_s16(yh, vaddq_s16(vqrdmulhq_n_s16(cbh, -5638), vqrdmulhq_n_s16(crh, -11700)))));
        uint8x16_t b8 = vcombine_u8(vqmovun_s16(vaddq_s16(yl, vqrdmulhq_n_s16(cbl, 29032))),
                                    vqmovun_s16(vaddq_s16(yh, vqrdmulhq_n_s16(cbh, 29032))));
        uint8x16x3_t rgb = {{r8, g8, b8}};
        vst3q_u8(dst + 3 * x, rgb);
    }
#endif
    for (; x < w; ++x) {
        int Y = py[x], cb = (int)pcb[x] - 128, cr = (int)pcr[x] - 128;
        dst[3 * x + 0] = clamp_u8(Y + ((91881 * cr + 32768) >> 16));
        dst[3 * x + 1] = clamp_u8(Y + ((-22554 * cb - 46802 * cr + 32768) >> 16));
        dst[3 * x + 2] = clamp_u8(Y + ((116130 * cb + 32768) >> 16));
    }
}

static void ycck_to_cmyk_row(const Byte *py, const Byte *pcb, const Byte *pcr, const Byte *pk, Byte *dst, int w)
{
    int x = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    const __m256i v128 = _mm256_set1_epi16(128);
    const __m256i k_cr_r = _mm256_set1_epi16(22970);
    const __m256i k_cb_g = _mm256_set1_epi16(-5638);
    const __m256i k_cr_g = _mm256_set1_epi16(-11700);
    const __m256i k_cb_b = _mm256_set1_epi16(29032);
    const __m128i ff = _mm_set1_epi8((char)0xFF);
    for (; x + 16 <= w; x += 16) {
        __m256i Y = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(py + x)));
        __m256i cb = _mm256_slli_epi16(
            _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(pcb + x))), v128), 1);
        __m256i cr = _mm256_slli_epi16(
            _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(pcr + x))), v128), 1);
        __m256i R = _mm256_add_epi16(Y, _mm256_mulhrs_epi16(cr, k_cr_r));
        __m256i G =
            _mm256_add_epi16(Y, _mm256_add_epi16(_mm256_mulhrs_epi16(cb, k_cb_g), _mm256_mulhrs_epi16(cr, k_cr_g)));
        __m256i B = _mm256_add_epi16(Y, _mm256_mulhrs_epi16(cb, k_cb_b));
        __m128i c8 = _mm_xor_si128(_mm_packus_epi16(_mm256_castsi256_si128(R), _mm256_extracti128_si256(R, 1)), ff);
        __m128i m8 = _mm_xor_si128(_mm_packus_epi16(_mm256_castsi256_si128(G), _mm256_extracti128_si256(G, 1)), ff);
        __m128i y8 = _mm_xor_si128(_mm_packus_epi16(_mm256_castsi256_si128(B), _mm256_extracti128_si256(B, 1)), ff);
        __m128i k8 = _mm_loadu_si128((const __m128i *)(pk + x));
        __m128i cm_lo = _mm_unpacklo_epi8(c8, m8), cm_hi = _mm_unpackhi_epi8(c8, m8);
        __m128i yk_lo = _mm_unpacklo_epi8(y8, k8), yk_hi = _mm_unpackhi_epi8(y8, k8);
        _mm_storeu_si128((__m128i *)(dst + 4 * x), _mm_unpacklo_epi16(cm_lo, yk_lo));
        _mm_storeu_si128((__m128i *)(dst + 4 * x + 16), _mm_unpackhi_epi16(cm_lo, yk_lo));
        _mm_storeu_si128((__m128i *)(dst + 4 * x + 32), _mm_unpacklo_epi16(cm_hi, yk_hi));
        _mm_storeu_si128((__m128i *)(dst + 4 * x + 48), _mm_unpackhi_epi16(cm_hi, yk_hi));
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    const int16x8_t v128 = vdupq_n_s16(128);
    for (; x + 16 <= w; x += 16) {
        uint8x16_t uy = vld1q_u8(py + x), ucb = vld1q_u8(pcb + x), ucr = vld1q_u8(pcr + x), uk = vld1q_u8(pk + x);
        int16x8_t yl = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(uy)));
        int16x8_t yh = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(uy)));
        int16x8_t cbl = vshlq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ucb))), v128), 1);
        int16x8_t cbh = vshlq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ucb))), v128), 1);
        int16x8_t crl = vshlq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ucr))), v128), 1);
        int16x8_t crh = vshlq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ucr))), v128), 1);
        uint8x16_t c8 = vmvnq_u8(vcombine_u8(vqmovun_s16(vaddq_s16(yl, vqrdmulhq_n_s16(crl, 22970))),
                                             vqmovun_s16(vaddq_s16(yh, vqrdmulhq_n_s16(crh, 22970)))));
        uint8x16_t m8 = vmvnq_u8(vcombine_u8(
            vqmovun_s16(vaddq_s16(yl, vaddq_s16(vqrdmulhq_n_s16(cbl, -5638), vqrdmulhq_n_s16(crl, -11700)))),
            vqmovun_s16(vaddq_s16(yh, vaddq_s16(vqrdmulhq_n_s16(cbh, -5638), vqrdmulhq_n_s16(crh, -11700))))));
        uint8x16_t y8 = vmvnq_u8(vcombine_u8(vqmovun_s16(vaddq_s16(yl, vqrdmulhq_n_s16(cbl, 29032))),
                                             vqmovun_s16(vaddq_s16(yh, vqrdmulhq_n_s16(cbh, 29032)))));
        uint8x16x4_t cmyk = {{c8, m8, y8, uk}};
        vst4q_u8(dst + 4 * x, cmyk);
    }
#endif
    for (; x < w; ++x) {
        int Y = py[x], cb = (int)pcb[x] - 128, cr = (int)pcr[x] - 128;
        dst[4 * x + 0] = (Byte)(255 - clamp_u8(Y + ((91881 * cr + 32768) >> 16)));
        dst[4 * x + 1] = (Byte)(255 - clamp_u8(Y + ((-22554 * cb - 46802 * cr + 32768) >> 16)));
        dst[4 * x + 2] = (Byte)(255 - clamp_u8(Y + ((116130 * cb + 32768) >> 16)));
        dst[4 * x + 3] = pk[x];
    }
}

typedef struct {
    int scale_div;
    int sw, sh;
    int mcu_w, mcu_h;
    int clip_x0, clip_x1;
    int clip_y0, clip_y1;
    int mx_lo, mx_hi;
    int my_lo, my_hi;
    int comp_div[4];
    int bs[4];
    int pw[4];
    int cw[4];
    int ch[4];
    bool eff_h2[4], eff_v2[4];
    bool need_v_up, need_h_up;
} JpegScaleGeom;

static void jpeg_scale_geom_init(const JpegState *j, const JpegStreamOpts *opts, JpegScaleGeom *g)
{
    *g = (JpegScaleGeom){0};
    int sd = (opts && (opts->scale_div == 2 || opts->scale_div == 4 || opts->scale_div == 8)) ? opts->scale_div : 1;
    g->scale_div = sd;
    g->sw = (j->w + sd - 1) / sd;
    g->sh = (j->h + sd - 1) / sd;
    g->mcu_w = (8 * j->maxH) / sd;
    g->mcu_h = (8 * j->maxV) / sd;
    for (int c = 0; c < j->nf; ++c) {
        // A larger IDCT can replace upsampling only if both axes need
        // the same factor. Otherwise a component strip may be too short.
        if (sd > 1 && j->maxH == j->maxV && j->H[c] == j->V[c]) {
            g->comp_div[c] = (sd * j->H[c]) / j->maxH;
            g->eff_h2[c] = false;
            g->eff_v2[c] = false;
        } else {
            g->comp_div[c] = sd;
            g->eff_h2[c] = (j->maxH == 2 && j->H[c] == 1);
            g->eff_v2[c] = (j->maxV == 2 && j->V[c] == 1);
        }
        g->bs[c] = 8 / g->comp_div[c];
        g->pw[c] = j->bw[c] * g->bs[c];
        g->cw[c] = g->eff_h2[c] ? ((g->sw + 1) >> 1) : g->sw;
        g->ch[c] = g->eff_v2[c] ? ((g->sh + 1) >> 1) : g->sh;
        if (g->eff_v2[c]) g->need_v_up = true;
        if (g->eff_h2[c]) g->need_h_up = true;
    }
    if (opts && opts->clip_x1 > opts->clip_x0) {
        g->clip_x0 = opts->clip_x0 < 0 ? 0 : (opts->clip_x0 > g->sw ? g->sw : opts->clip_x0);
        g->clip_x1 = opts->clip_x1 > g->sw ? g->sw : (opts->clip_x1 < g->clip_x0 ? g->clip_x0 : opts->clip_x1);
    } else {
        g->clip_x0 = 0;
        g->clip_x1 = g->sw;
    }
    if (opts && opts->clip_y1 > opts->clip_y0) {
        g->clip_y0 = opts->clip_y0 < 0 ? 0 : (opts->clip_y0 > g->sh ? g->sh : opts->clip_y0);
        g->clip_y1 = opts->clip_y1 > g->sh ? g->sh : (opts->clip_y1 < g->clip_y0 ? g->clip_y0 : opts->clip_y1);
    } else {
        g->clip_y0 = 0;
        g->clip_y1 = g->sh;
    }
    if (g->clip_x0 >= g->clip_x1 || g->clip_y0 >= g->clip_y1) {
        g->mx_lo = g->mx_hi = 0;
        g->my_lo = g->my_hi = 0;
    } else {
        int pad_x = g->need_h_up ? 2 : 0;
        g->mx_lo = g->clip_x0 > pad_x ? ((g->clip_x0 - pad_x) / g->mcu_w) : 0;
        g->mx_hi = (g->clip_x1 + pad_x + g->mcu_w - 1) / g->mcu_w;
        if (g->mx_hi > j->mcus_x) g->mx_hi = j->mcus_x;

        int pad_y = g->need_v_up ? 2 : 0;
        int yl = g->clip_y0 > pad_y ? g->clip_y0 - pad_y : 0;
        int yh = g->clip_y1 + pad_y;
        if (yh > g->sh) yh = g->sh;
        g->my_lo = yl / g->mcu_h;
        g->my_hi = (yh + g->mcu_h - 1) / g->mcu_h;
        if (g->my_hi > j->mcus_y) g->my_hi = j->mcus_y;
    }
}

static inline void jpeg_emit_row(const JpegState *j, const JpegScaleGeom *g, int y, int do_transform,
                                 const Byte *row_cur[4], const Byte *row_nbr[4], Byte *up_buf[4], Byte *dst)
{
    int cx0 = g->clip_x0, cx1 = g->clip_x1;
    int vis_w = cx1 - cx0;
    if (vis_w <= 0) return;
    const Byte *cp[4];
    for (int c = 0; c < j->nf; ++c) {
        bool h2 = g->eff_h2[c];
        bool v2 = g->eff_v2[c];
        if (!h2 && !v2) {
            cp[c] = row_cur[c] + cx0;
        } else if (!h2 && v2) {
            upsample_h1v2_row(row_cur[c] + cx0, row_nbr[c] + cx0, vis_w, (y & 1) ? 2 : 1, up_buf[c]);
            cp[c] = up_buf[c];
        } else if (h2 && !v2) {
            upsample_h2v1_span(row_cur[c], g->cw[c], up_buf[c], cx0, cx1);
            cp[c] = up_buf[c];
        } else {
            upsample_h2v2_span(row_cur[c], row_nbr[c], g->cw[c], up_buf[c], cx0, cx1);
            cp[c] = up_buf[c];
        }
    }
    Byte *out_p = dst + (size_t)cx0 * (size_t)j->nf;
    if (j->nf == 1) {
        memcpy(out_p, cp[0], (size_t)vis_w);
    } else if (j->nf == 3) {
        if (do_transform) {
            ycbcr_to_rgb_row(cp[0], cp[1], cp[2], out_p, vis_w);
        } else {
            for (int x = 0; x < vis_w; ++x) {
                out_p[3 * x + 0] = cp[0][x];
                out_p[3 * x + 1] = cp[1][x];
                out_p[3 * x + 2] = cp[2][x];
            }
        }
    } else {
        if (do_transform) {
            ycck_to_cmyk_row(cp[0], cp[1], cp[2], cp[3], out_p, vis_w);
        } else {
            int x = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
            for (; x + 16 <= vis_w; x += 16) {
                __m128i c0 = _mm_loadu_si128((const __m128i *)(cp[0] + x));
                __m128i c1 = _mm_loadu_si128((const __m128i *)(cp[1] + x));
                __m128i c2 = _mm_loadu_si128((const __m128i *)(cp[2] + x));
                __m128i c3 = _mm_loadu_si128((const __m128i *)(cp[3] + x));
                __m128i cm_lo = _mm_unpacklo_epi8(c0, c1), cm_hi = _mm_unpackhi_epi8(c0, c1);
                __m128i yk_lo = _mm_unpacklo_epi8(c2, c3), yk_hi = _mm_unpackhi_epi8(c2, c3);
                _mm_storeu_si128((__m128i *)(out_p + 4 * x), _mm_unpacklo_epi16(cm_lo, yk_lo));
                _mm_storeu_si128((__m128i *)(out_p + 4 * x + 16), _mm_unpackhi_epi16(cm_lo, yk_lo));
                _mm_storeu_si128((__m128i *)(out_p + 4 * x + 32), _mm_unpacklo_epi16(cm_hi, yk_hi));
                _mm_storeu_si128((__m128i *)(out_p + 4 * x + 48), _mm_unpackhi_epi16(cm_hi, yk_hi));
            }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
            for (; x + 16 <= vis_w; x += 16) {
                uint8x16x4_t cmyk = {
                    {vld1q_u8(cp[0] + x), vld1q_u8(cp[1] + x), vld1q_u8(cp[2] + x), vld1q_u8(cp[3] + x)}};
                vst4q_u8(out_p + 4 * x, cmyk);
            }
#endif
            for (; x < vis_w; ++x) {
                out_p[4 * x + 0] = cp[0][x];
                out_p[4 * x + 1] = cp[1][x];
                out_p[4 * x + 2] = cp[2][x];
                out_p[4 * x + 3] = cp[3][x];
            }
        }
    }
}

static inline int jpeg_do_transform(const JpegState *j, int color_transform)
{
    if (color_transform >= 0) return color_transform;
    if (j->has_adobe) return (j->nf == 3 && j->adobe_transform == 1) || (j->nf == 4 && j->adobe_transform == 2);
    if (j->nf == 3) return !(j->cid[0] == 'R' && j->cid[1] == 'G' && j->cid[2] == 'B');
    return 0;
}

// Emit one MCU row `my` from component strip planes `cur_p[c]`, clipping rows to
// [g->clip_y0, g->clip_y1) and columns to [g->clip_x0, g->clip_x1).
static bool jpeg_emit_mcu_row(const JpegState *j, const JpegScaleGeom *g, int my, int do_transform, Byte *cur_p[4],
                              const Byte *above_last[4], const Byte *below_first[4], Byte *up_buf[4], Byte *out,
                              JpegStripFn on_strip, int slot_id, void *sink_ctx, Byte *emit_buf)
{
    int mcu_y0 = my * g->mcu_h;
    int y0 = mcu_y0 < g->clip_y0 ? g->clip_y0 : mcu_y0;
    int y1 = mcu_y0 + g->mcu_h;
    if (y1 > g->clip_y1) y1 = g->clip_y1;
    int nrows = y1 - y0;
    if (nrows <= 0) return true;
    size_t row_stride = (size_t)g->sw * (size_t)j->nf;
    Byte *base_dst = on_strip ? emit_buf : (out + (size_t)y0 * row_stride);

    for (int dy = 0; dy < nrows; ++dy) {
        int y = y0 + dy;
        int ly = y - mcu_y0;
        const Byte *row_cur[4], *row_nbr[4];
        for (int c = 0; c < j->nf; ++c) {
            if (!g->eff_v2[c]) {
                row_cur[c] = cur_p[c] + (size_t)ly * (size_t)g->pw[c];
                row_nbr[c] = row_cur[c];
            } else {
                int ch = g->ch[c];
                int ry = y >> 1;
                int lry = ly >> 1;
                row_cur[c] = cur_p[c] + (size_t)lry * (size_t)g->pw[c];
                if (y == 0 || ch == 1) {
                    row_nbr[c] = row_cur[c];
                } else if ((y & 1) == 0) {
                    row_nbr[c] = lry > 0 ? (cur_p[c] + (size_t)(lry - 1) * (size_t)g->pw[c]) : above_last[c];
                } else {
                    if (ry + 1 >= ch) row_nbr[c] = row_cur[c];
                    else if (lry + 1 < g->bs[c]) row_nbr[c] = cur_p[c] + (size_t)(lry + 1) * (size_t)g->pw[c];
                    else row_nbr[c] = below_first[c];
                }
            }
        }
        jpeg_emit_row(j, g, y, do_transform, row_cur, row_nbr, up_buf, base_dst + (size_t)dy * row_stride);
    }
    return on_strip ? on_strip(sink_ctx, slot_id, y0, nrows, emit_buf) : true;
}

// =========================================================================
// Pipelined multi-threaded baseline JPEG decoder (DRI == 0)
// =========================================================================

enum { JPEG_PIPE_MAX_MCUS = 8 };

typedef struct JpegPipeShared JpegPipeShared;
typedef struct {
    const JpegPipeShared *sh;
    Ticket tk;
    int slot_id, my0, my1, y0, nrows;
    int16_t *row_c[JPEG_PIPE_MAX_MCUS];
    Byte *row_dc[JPEG_PIPE_MAX_MCUS];
    int16_t *top_c[4], *bot_c[4];
    Byte *top_dc[4], *bot_dc[4];
    Byte *top_plane[4], *bot_plane[4];
    Byte *prev_last[4];
    Byte *plane[2][4];
    Byte *up_buf[4];
    Byte *emit_buf;
} JpegPipeSlot;

struct JpegPipeShared {
    const JpegState *j;
    const JpegScaleGeom *g;
    int ns;
    int sc[4];
    int blocks_per_mcu;
    size_t mcu_row_blocks;
    int do_transform;
    Byte *out;
    JpegStripFn on_strip;
    void *sink_ctx;
};

static void jhuff_build_dc_comb(const JpegHuff *hdc, const JpegHuff *hac, int32_t out[HUFF_FAST_SIZE])
{
    memcpy(out, hdc->fast_dc, HUFF_FAST_SIZE * sizeof(int32_t));
    int elen = hac->eob_len;
    if (elen <= 0 || elen >= HUFF_FAST_BITS) return;
    int ecode = hac->eob_code;
    for (int k = 0; k < HUFF_FAST_SIZE; ++k) {
        int32_t de = out[k];
        if (!de || ((de >> 8) & 3) != 2) continue;
        int dlen = de & 15;
        int tot = dlen + elen;
        if (tot > HUFF_FAST_BITS) continue;
        int rem = (k >> (HUFF_FAST_BITS - tot)) & ((1 << elen) - 1);
        if (rem == ecode) {
            uint32_t hi = (uint32_t)(de >> 16) << 16;
            out[k] = (int32_t)(hi | (3u << 8) | (uint32_t)tot);
        }
    }
}

// Multi-symbol AC skip table for Pass 1 synchronization and 1x1 DC-only decoding
// (Klein & Wiseman 2003; Weissenberger & Schmidt 2018). Packs consecutive short AC
// codes fitting in HUFF_FAST_BITS: bits 0..3 = bit length, 4..8 = index delta, 9 = EOB.
static void jhuff_build_skip_ac(const JpegHuff *hac, uint16_t out[HUFF_FAST_SIZE])
{
    for (int k = 0; k < HUFF_FAST_SIZE; ++k) {
        int bits = 0, dk = 0, syms = 0, eob = 0, cur = k;
        for (;;) {
            int32_t a = hac->fast_ac[cur];
            int tag = (a >> 8) & 3;
            int len = a & 15;
            if (!a || tag == 0 || bits + len > HUFF_FAST_BITS) break;
            if (tag == 1) {
                bits += len;
                eob = 1;
                break;
            }
            int inc = (tag == 3) ? 16 : (((a >> 4) & 15) + 1);
            if (syms > 0 && dk + inc > 15) break;
            bits += len;
            dk += inc;
            cur = (cur << len) & (HUFF_FAST_SIZE - 1);
            ++syms;
            if (tag == 3) break;
        }
        out[k] = bits ? (uint16_t)((eob << 9) | (dk << 4) | bits) : 0;
    }
}

typedef struct {
    int comp, cdiv, bs, pwc;
    int32_t qt0;
    const int32_t *qt;
    const JpegHuff *hdc, *hac;
    const int32_t *dc_comb;
    const uint16_t *skip_ac;
    size_t row_off, x_step;
} McuBlockPlan;

static bool jpeg_build_mcu_plan(const JpegState *j, const JpegScaleGeom *g, const int sc[4], const int td[4],
                                const int ta[4], int ns, int32_t dc_comb_tbl[4][HUFF_FAST_SIZE],
                                uint16_t skip_tbl[4][HUFF_FAST_SIZE], bool all_skip, McuBlockPlan plan[16],
                                int *n_plan_out)
{
    const uint16_t *built_skip[4] = {0};
    int n_plan = 0;
    for (int i = 0; i < ns; ++i) {
        int c = sc[i];
        int reuse = -1;
        for (int p_i = 0; p_i < i; ++p_i)
            if (td[p_i] == td[i] && ta[p_i] == ta[i]) {
                reuse = p_i;
                break;
            }
        const int32_t *comb_ptr = (reuse >= 0) ? dc_comb_tbl[reuse] : dc_comb_tbl[i];
        if (reuse < 0) jhuff_build_dc_comb(&j->dc[td[i]], &j->ac[ta[i]], dc_comb_tbl[i]);
        const uint16_t *skip_ptr = NULL;
        if (skip_tbl && (all_skip || g->comp_div[c] == 8)) {
            int sreuse = -1;
            for (int p_i = 0; p_i < i; ++p_i)
                if (ta[p_i] == ta[i] && built_skip[p_i]) {
                    sreuse = p_i;
                    break;
                }
            if (sreuse >= 0) skip_ptr = built_skip[sreuse];
            else {
                jhuff_build_skip_ac(&j->ac[ta[i]], skip_tbl[i]);
                skip_ptr = skip_tbl[i];
            }
            built_skip[i] = skip_ptr;
        }
        for (int vy = 0; vy < j->V[c]; ++vy) {
            for (int vx = 0; vx < j->H[c]; ++vx) {
                if (n_plan >= 16) return false;
                plan[n_plan++] =
                    (McuBlockPlan){.comp = c,
                                   .cdiv = g->comp_div[c],
                                   .bs = g->bs[c],
                                   .pwc = g->pw[c],
                                   .qt0 = j->qt_nat[j->tq[c]][0],
                                   .qt = j->qt_nat[j->tq[c]],
                                   .hdc = &j->dc[td[i]],
                                   .hac = &j->ac[ta[i]],
                                   .dc_comb = comb_ptr,
                                   .skip_ac = skip_ptr,
                                   .row_off = (size_t)(vy * g->bs[c]) * (size_t)g->pw[c] + (size_t)(vx * g->bs[c]),
                                   .x_step = (size_t)(j->H[c] * g->bs[c])};
            }
        }
    }
    *n_plan_out = n_plan;
    return true;
}

static bool jpeg_seq_mcu_span_fast(const McuBlockPlan *plan, int n_plan, int mx0, int mx1, Byte *cur_p[4], JpegBits *br,
                                   int dc_pred[4], int16_t blk[65])
{
    uint64_t bitbuf = br->bitbuf;
    int bitcnt = br->bitcnt;
    const Byte *p = br->data + br->pos;
    const Byte *end = br->data + br->len;
    bool ok = true;

#define SEQ_REFILL()                                                             \
    do {                                                                         \
        if (bitcnt < 32) {                                                       \
            if (!br->hit_marker && end - p >= 4) {                               \
                uint32_t w4_;                                                    \
                memcpy(&w4_, p, 4);                                              \
                if ((((~w4_) - 0x01010101u) & w4_ & 0x80808080u) == 0) {         \
                    bitbuf |= (uint64_t)__builtin_bswap32(w4_) << (32 - bitcnt); \
                    p += 4;                                                      \
                    bitcnt += 32;                                                \
                } else {                                                         \
                    br->bitbuf = bitbuf;                                         \
                    br->bitcnt = bitcnt;                                         \
                    br->pos = (size_t)(p - br->data);                            \
                    jbits_fill_slow(br);                                         \
                    bitbuf = br->bitbuf;                                         \
                    bitcnt = br->bitcnt;                                         \
                    p = br->data + br->pos;                                      \
                }                                                                \
            } else {                                                             \
                br->bitbuf = bitbuf;                                             \
                br->bitcnt = bitcnt;                                             \
                br->pos = (size_t)(p - br->data);                                \
                jbits_fill_slow(br);                                             \
                bitbuf = br->bitbuf;                                             \
                bitcnt = br->bitcnt;                                             \
                p = br->data + br->pos;                                          \
            }                                                                    \
        }                                                                        \
    } while (0)

    Byte *dsts[16];
    for (int bi = 0; bi < n_plan; ++bi)
        dsts[bi] = cur_p[plan[bi].comp] + plan[bi].row_off + (size_t)mx0 * plan[bi].x_step;

    for (int mx = mx0; ok && mx < mx1; ++mx) {
        for (int bi = 0; bi < n_plan; ++bi) {
            const McuBlockPlan *pl = &plan[bi];
            int c = pl->comp;
            Byte *dst = dsts[bi];
            dsts[bi] = dst + pl->x_step;

            SEQ_REFILL();
            int32_t de = pl->dc_comb[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
            int diff;
            if (de) {
                int tag = (de >> 8) & 3;
                int len = de & 15;
                bitbuf <<= len;
                bitcnt -= len;
                if (tag == 3) {
                    int32_t dc_val = jpeg_add_dc(&dc_pred[c], de >> 16);
                    int cdiv = pl->cdiv;
                    if (cdiv == 1) idct_8x8_dc_only(dc_val, pl->qt0, dst, pl->pwc);
                    else if (cdiv == 2) idct_4x4_dc_only(dc_val, pl->qt0, dst, pl->pwc);
                    else if (cdiv == 4) idct_2x2_dc_only(dc_val, pl->qt0, dst, pl->pwc);
                    else idct_1x1_dc(dc_val, pl->qt0, dst);
                    continue;
                }
                if (tag == 2) {
                    diff = de >> 16;
                } else {
                    int t = (de >> 16) & 0xFF;
                    int v = (int)(bitbuf >> (64 - t));
                    bitbuf <<= t;
                    bitcnt -= t;
                    diff = jbits_extend(v, t);
                }
            } else {
                br->bitbuf = bitbuf;
                br->bitcnt = bitcnt;
                br->pos = (size_t)(p - br->data);
                int t = jbits_huff_slow(br, pl->hdc);
                if (t < 0 || t > 11) {
                    ok = false;
                    break;
                }
                diff = t ? jbits_extend(jbits_get(br, t), t) : 0;
                bitbuf = br->bitbuf;
                bitcnt = br->bitcnt;
                p = br->data + br->pos;
            }
            int32_t dc_val = jpeg_add_dc(&dc_pred[c], diff);
            const JpegHuff *hac = pl->hac;

            if (pl->cdiv == 8) {
                const uint16_t *sk = pl->skip_ac;
                int k = 1;
                for (;;) {
                    SEQ_REFILL();
                    unsigned peek = (unsigned)(bitbuf >> (64 - HUFF_FAST_BITS));
                    if (sk) {
                        uint16_t se = sk[peek];
                        int dk = (se >> 4) & 31;
                        if (se && k + dk < 64) {
                            int len = se & 15;
                            bitbuf <<= len;
                            bitcnt -= len;
                            if (se & 512) break;
                            k += dk;
                            continue;
                        }
                    }
                    int32_t ae = hac->fast_ac[peek];
                    if (ae) {
                        int tag = (ae >> 8) & 3;
                        int len = ae & 15;
                        bitbuf <<= len;
                        bitcnt -= len;
                        if (tag == 2) {
                            k += ((ae >> 4) & 15) + 1;
                            if (k > 64) {
                                ok = false;
                                break;
                            }
                            if (k == 64) break;
                        } else if (tag == 1) {
                            break;
                        } else if (tag == 3) {
                            k += 16;
                            if (k >= 64) break;
                        } else {
                            int sym = (ae >> 16) & 0xFF;
                            int r = sym >> 4, s = sym & 15;
                            k += r + 1;
                            if (k > 64) {
                                ok = false;
                                break;
                            }
                            bitbuf <<= s;
                            bitcnt -= s;
                            if (k == 64) break;
                        }
                    } else {
                        br->bitbuf = bitbuf;
                        br->bitcnt = bitcnt;
                        br->pos = (size_t)(p - br->data);
                        int rs = jbits_huff_slow(br, hac);
                        if (rs < 0) {
                            ok = false;
                            break;
                        }
                        int r = rs >> 4, s = rs & 15;
                        if (s == 0) {
                            bitbuf = br->bitbuf;
                            bitcnt = br->bitcnt;
                            p = br->data + br->pos;
                            if (r == 15) {
                                k += 16;
                                if (k >= 64) break;
                            } else break;
                        } else {
                            if (s > 10) {
                                ok = false;
                                break;
                            }
                            k += r + 1;
                            if (k > 64) {
                                ok = false;
                                break;
                            }
                            (void)jbits_get(br, s);
                            bitbuf = br->bitbuf;
                            bitcnt = br->bitcnt;
                            p = br->data + br->pos;
                            if (k == 64) break;
                        }
                    }
                }
                if (!ok) break;
                idct_1x1_dc(dc_val, pl->qt0, dst);
                continue;
            }

            SEQ_REFILL();
            int32_t ae = hac->fast_ac[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
            if (((ae >> 8) & 3) == 1) {
                int len = ae & 15;
                bitbuf <<= len;
                bitcnt -= len;
                int cdiv = pl->cdiv;
                if (cdiv == 1) idct_8x8_dc_only(dc_val, pl->qt0, dst, pl->pwc);
                else if (cdiv == 2) idct_4x4_dc_only(dc_val, pl->qt0, dst, pl->pwc);
                else idct_2x2_dc_only(dc_val, pl->qt0, dst, pl->pwc);
                continue;
            }

            if (pl->cdiv > 1) {
                const uint8_t *zz = (pl->cdiv == 2) ? ZZ_4X4 : ZZ_2X2;
                const uint64_t keep = (pl->cdiv == 2) ? JPEG_MASK_4X4 : JPEG_MASK_2X2;
                uint64_t used = 0;
                blk[0] = (int16_t)dc_val;
                int k = 1;
                for (;;) {
                    if (ae) {
                        int tag = (ae >> 8) & 3;
                        int len = ae & 15;
                        bitbuf <<= len;
                        bitcnt -= len;
                        if (tag == 2) {
                            k += (ae >> 4) & 15;
                            if (k >= 64) {
                                ok = false;
                                break;
                            }
                            blk[zz[k]] = (int16_t)(ae >> 16);
                            used |= UINT64_C(1) << k;
                            if (++k >= 64) break;
                        } else if (tag == 1) {
                            break;
                        } else if (tag == 3) {
                            k += 16;
                            if (k >= 64) break;
                        } else {
                            int sym = (ae >> 16) & 0xFF;
                            int r = sym >> 4, s = sym & 15;
                            k += r;
                            if (k >= 64) {
                                ok = false;
                                break;
                            }
                            int v = (int)(bitbuf >> (64 - s));
                            bitbuf <<= s;
                            bitcnt -= s;
                            blk[zz[k]] = (int16_t)jbits_extend(v, s);
                            used |= UINT64_C(1) << k;
                            if (++k >= 64) break;
                        }
                    } else {
                        br->bitbuf = bitbuf;
                        br->bitcnt = bitcnt;
                        br->pos = (size_t)(p - br->data);
                        int rs = jbits_huff_slow(br, hac);
                        if (rs < 0) {
                            ok = false;
                            break;
                        }
                        int r = rs >> 4, s = rs & 15;
                        if (s == 0) {
                            bitbuf = br->bitbuf;
                            bitcnt = br->bitcnt;
                            p = br->data + br->pos;
                            if (r == 15) {
                                k += 16;
                                if (k >= 64) break;
                            } else break;
                        } else {
                            if (s > 10) {
                                ok = false;
                                break;
                            }
                            k += r;
                            if (k >= 64) {
                                ok = false;
                                break;
                            }
                            int v = jbits_get(br, s);
                            bitbuf = br->bitbuf;
                            bitcnt = br->bitcnt;
                            p = br->data + br->pos;
                            blk[zz[k]] = (int16_t)jbits_extend(v, s);
                            used |= UINT64_C(1) << k;
                            if (++k >= 64) break;
                        }
                    }
                    SEQ_REFILL();
                    ae = hac->fast_ac[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
                }
                if (!ok) break;
                jpeg_idct_scaled_masked(pl->cdiv, used & keep, blk, pl->qt, dst, pl->pwc, true);
                continue;
            }

            blk[0] = (int16_t)dc_val;
            int k = 1;
            for (;;) {
                if (ae) {
                    int tag = (ae >> 8) & 3;
                    int len = ae & 15;
                    bitbuf <<= len;
                    bitcnt -= len;
                    if (tag == 2) {
                        k += (ae >> 4) & 15;
                        if (k >= 64) {
                            ok = false;
                            break;
                        }
                        blk[ZZ[k]] = (int16_t)(ae >> 16);
                        if (++k >= 64) break;
                    } else if (tag == 1) {
                        break;
                    } else if (tag == 3) {
                        k += 16;
                        if (k >= 64) break;
                    } else {
                        int sym = (ae >> 16) & 0xFF;
                        int r = sym >> 4, s = sym & 15;
                        k += r;
                        if (k >= 64) {
                            ok = false;
                            break;
                        }
                        int v = (int)(bitbuf >> (64 - s));
                        bitbuf <<= s;
                        bitcnt -= s;
                        blk[ZZ[k]] = (int16_t)jbits_extend(v, s);
                        if (++k >= 64) break;
                    }
                } else {
                    br->bitbuf = bitbuf;
                    br->bitcnt = bitcnt;
                    br->pos = (size_t)(p - br->data);
                    int rs = jbits_huff_slow(br, hac);
                    if (rs < 0) {
                        ok = false;
                        break;
                    }
                    int r = rs >> 4, s = rs & 15;
                    if (s == 0) {
                        bitbuf = br->bitbuf;
                        bitcnt = br->bitcnt;
                        p = br->data + br->pos;
                        if (r == 15) {
                            k += 16;
                            if (k >= 64) break;
                        } else break;
                    } else {
                        if (s > 10) {
                            ok = false;
                            break;
                        }
                        k += r;
                        if (k >= 64) {
                            ok = false;
                            break;
                        }
                        blk[ZZ[k]] = (int16_t)jbits_extend(jbits_get(br, s), s);
                        bitbuf = br->bitbuf;
                        bitcnt = br->bitcnt;
                        p = br->data + br->pos;
                        if (++k >= 64) break;
                    }
                }
                SEQ_REFILL();
                ae = hac->fast_ac[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
            }
            if (!ok) break;
            idct_8x8_nat(blk, pl->qt, dst, pl->pwc);
            memset(blk, 0, 64 * sizeof(int16_t));
        }
    }
#undef SEQ_REFILL
    br->bitbuf = bitbuf;
    br->bitcnt = bitcnt;
    br->pos = (size_t)(p - br->data);
    return ok;
}

static bool jpeg_huff_skip_mcu_span(const JpegState *j, const int sc[4], const int td[4], const int ta[4], int ns,
                                    int count, JpegBits *br, int dc_pred[4])
{
    for (int mx = 0; mx < count; ++mx) {
        for (int i = 0; i < ns; ++i) {
            int c = sc[i];
            const JpegHuff *hdc = &j->dc[td[i]];
            const JpegHuff *hac = &j->ac[ta[i]];
            int hv = j->H[c] * j->V[c];
            for (int b = 0; b < hv; ++b) {
                if (!jpeg_decode_block_skip_ac(br, hdc, hac, &dc_pred[c], NULL)) return false;
            }
        }
    }
    return true;
}

static bool jpeg_huff_skip_mcu_row(const JpegState *j, const int sc[4], const int td[4], const int ta[4], int ns,
                                   JpegBits *br, int dc_pred[4])
{ return jpeg_huff_skip_mcu_span(j, sc, td, ta, ns, j->mcus_x, br, dc_pred); }

// Physical address of the next bit, independent of how far the reader
// looked ahead. Each FF data byte has a stuffed zero behind it (T.81 B.1.1.2).
// Only used before the reader reaches a marker or the end of the stream.
static size_t jpeg_bit(const JpegBits *b)
{
    size_t p = b->pos;
    for (int n = b->bitcnt; n > 0; n -= 8) {
        if (!p) return SIZE_MAX;
        --p;
        if (p && b->data[p] == 0 && b->data[p - 1] == 255) --p;
        if (p && b->data[p - 1] == 255) return SIZE_MAX;  // ambiguous fill bytes
    }
    return p * 8 + ((-b->bitcnt) & 7);
}

static inline bool jpeg_before(const JpegBits *b, size_t cut)
{ return b->pos < cut || (b->pos - cut < 16 && jpeg_bit(b) < cut * 8); }

enum { JPEG_PIECE_CKPTS = 16 };

typedef struct {
    size_t pos;
    uint64_t bitbuf;
    int bitcnt;
    int local_mcu;
    int dc[4];
} JpegCkpt;

typedef struct {
    JpegBits end;
    size_t start;
    int first, count, dc[4], dc_base[4];
    int nckpt;
    JpegCkpt ckpt[JPEG_PIECE_CKPTS];
    bool valid;
} JpegPiece;

typedef struct {
    Bytes raw;
    size_t pos, step;
    const McuBlockPlan *plan;
    const uint16_t *skip_ac[16];
    int blocks, pieces, ckpt_stride;
    JpegPiece *piece;
} JpegScan;

// Register-pinned skip of `count` MCUs (or until byte cut when count < 0),
// updating DC predictions and optional sparse checkpoints. Zero AC writes.
static bool jpeg_scan_run(const JpegScan *s, JpegBits *br, int dc[4], int count, size_t cut, JpegPiece *rec)
{
    uint64_t bitbuf = br->bitbuf;
    int bitcnt = br->bitcnt;
    const Byte *p = br->data + br->pos;
    const Byte *end = br->data + br->len;
    const Byte *cut_p = (count < 0) ? (br->data + cut) : NULL;
    int done = 0;
    int next_ckpt = s->ckpt_stride;

    if (rec) {
        rec->count = 0;
        rec->nckpt = 1;
        rec->ckpt[0] = (JpegCkpt){br->pos, bitbuf, bitcnt, 0, {0, 0, 0, 0}};
    }

#define SCAN_REFILL()                                                            \
    do {                                                                         \
        if (bitcnt < 32) {                                                       \
            if (!br->hit_marker && end - p >= 4) {                               \
                uint32_t w4_;                                                    \
                memcpy(&w4_, p, 4);                                              \
                if ((((~w4_) - 0x01010101u) & w4_ & 0x80808080u) == 0) {         \
                    bitbuf |= (uint64_t)__builtin_bswap32(w4_) << (32 - bitcnt); \
                    p += 4;                                                      \
                    bitcnt += 32;                                                \
                } else {                                                         \
                    br->bitbuf = bitbuf;                                         \
                    br->bitcnt = bitcnt;                                         \
                    br->pos = (size_t)(p - br->data);                            \
                    jbits_fill_slow(br);                                         \
                    bitbuf = br->bitbuf;                                         \
                    bitcnt = br->bitcnt;                                         \
                    p = br->data + br->pos;                                      \
                }                                                                \
            } else {                                                             \
                br->bitbuf = bitbuf;                                             \
                br->bitcnt = bitcnt;                                             \
                br->pos = (size_t)(p - br->data);                                \
                jbits_fill_slow(br);                                             \
                bitbuf = br->bitbuf;                                             \
                bitcnt = br->bitcnt;                                             \
                p = br->data + br->pos;                                          \
            }                                                                    \
        }                                                                        \
    } while (0)

    for (;;) {
        if (count >= 0) {
            if (done >= count) break;
        } else if (p >= cut_p) {
            br->bitbuf = bitbuf;
            br->bitcnt = bitcnt;
            br->pos = (size_t)(p - br->data);
            if (!jpeg_before(br, cut)) break;
        }
        if (rec && done == next_ckpt && rec->nckpt < JPEG_PIECE_CKPTS && !br->hit_marker) {
            rec->ckpt[rec->nckpt++] =
                (JpegCkpt){(size_t)(p - br->data), bitbuf, bitcnt, done, {dc[0], dc[1], dc[2], dc[3]}};
            next_ckpt += s->ckpt_stride;
        }
        for (int bi = 0; bi < s->blocks; ++bi) {
            const McuBlockPlan *pl = &s->plan[bi];
            SCAN_REFILL();
            int32_t de = pl->dc_comb[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
            int diff;
            if (de) {
                int tag = (de >> 8) & 3;
                int len = de & 15;
                bitbuf <<= len;
                bitcnt -= len;
                if (tag == 3) {
                    jpeg_add_dc(dc + pl->comp, de >> 16);
                    continue;
                }
                if (tag == 2) {
                    diff = de >> 16;
                } else {
                    int t = (de >> 16) & 0xFF;
                    int v = (int)(bitbuf >> (64 - t));
                    bitbuf <<= t;
                    bitcnt -= t;
                    diff = jbits_extend(v, t);
                }
            } else {
                br->bitbuf = bitbuf;
                br->bitcnt = bitcnt;
                br->pos = (size_t)(p - br->data);
                int t = jbits_huff_slow(br, pl->hdc);
                if (t < 0 || t > 11) { return false; }
                diff = t ? jbits_extend(jbits_get(br, t), t) : 0;
                bitbuf = br->bitbuf;
                bitcnt = br->bitcnt;
                p = br->data + br->pos;
            }
            jpeg_add_dc(dc + pl->comp, diff);

            const uint16_t *sk = s->skip_ac[bi];
            const JpegHuff *hac = pl->hac;
            int k = 1;
            for (;;) {
                SCAN_REFILL();
                unsigned peek = (unsigned)(bitbuf >> (64 - HUFF_FAST_BITS));
                uint16_t se = sk[peek];
                int dk = (se >> 4) & 31;
                if (se && k + dk < 64) {
                    int len = se & 15;
                    bitbuf <<= len;
                    bitcnt -= len;
                    if (se & 512) break;
                    k += dk;
                    continue;
                }
                int32_t ae = hac->fast_ac[peek];
                if (ae) {
                    int tag = (ae >> 8) & 3;
                    int len = ae & 15;
                    bitbuf <<= len;
                    bitcnt -= len;
                    if (tag == 2) {
                        k += ((ae >> 4) & 15) + 1;
                        if (k > 64) {
                            br->pos = (size_t)(p - br->data);
                            return false;
                        }
                        if (k == 64) break;
                    } else if (tag == 1) {
                        break;
                    } else if (tag == 3) {
                        k += 16;
                        if (k >= 64) break;
                    } else {
                        int sym = (ae >> 16) & 0xFF;
                        int r = sym >> 4, sz = sym & 15;
                        k += r + 1;
                        if (k > 64) {
                            br->pos = (size_t)(p - br->data);
                            return false;
                        }
                        bitbuf <<= sz;
                        bitcnt -= sz;
                        if (k == 64) break;
                    }
                } else {
                    br->bitbuf = bitbuf;
                    br->bitcnt = bitcnt;
                    br->pos = (size_t)(p - br->data);
                    int rs = jbits_huff_slow(br, hac);
                    if (rs < 0) return false;
                    int r = rs >> 4, sz = rs & 15;
                    if (sz == 0) {
                        bitbuf = br->bitbuf;
                        bitcnt = br->bitcnt;
                        p = br->data + br->pos;
                        if (r == 15) {
                            k += 16;
                            if (k >= 64) break;
                        } else break;
                    } else {
                        if (sz > 10) return false;
                        k += r + 1;
                        if (k > 64) return false;
                        (void)jbits_get(br, sz);
                        bitbuf = br->bitbuf;
                        bitcnt = br->bitcnt;
                        p = br->data + br->pos;
                        if (k == 64) break;
                    }
                }
            }
        }
        ++done;
        if (count < 0 && (br->hit_marker || p >= end)) {
            br->bitbuf = bitbuf;
            br->bitcnt = bitcnt;
            br->pos = (size_t)(p - br->data);
            return false;
        }
    }
#undef SCAN_REFILL
    br->bitbuf = bitbuf;
    br->bitcnt = bitcnt;
    br->pos = (size_t)(p - br->data);
    if (rec) rec->count = done;
    return true;
}

static bool jpeg_scan_piece(const JpegScan *s, int i, JpegBits b, int tail)
{
    JpegPiece *r = s->piece + i;
    memset(r->dc, 0, sizeof r->dc);
    r->start = jpeg_bit(&b);
    // Leave the last few bytes to the exact MCU count, including padding.
    size_t cut = i + 1 < s->pieces ? s->pos + (size_t)(i + 1) * s->step : s->raw.len - 64;
    if (!jpeg_scan_run(s, &b, r->dc, tail, cut, r)) return false;
    r->end = b;
    return true;
}

static bool jpeg_guess_piece(void *arg, int i, int slot)
{
    (void)slot;
    JpegScan *s = arg;
    size_t cut = s->pos + (size_t)i * s->step;
    if (i == 0) {
        JpegBits b;
        jbits_init(&b, s->raw.data, s->raw.len, cut);
        s->piece[0].valid = jpeg_scan_piece(s, 0, b, -1);
        return true;
    }
    size_t lead = s->step / 4;
    if (lead > 2048) lead = 2048;
    if (lead < 512) lead = 512;
    size_t p = cut - lead;
    if (s->raw.data[p - 1] == 255) {
        if (s->raw.data[p] != 0) return true;
        ++p;
    }
    JpegBits b;
    jbits_init(&b, s->raw.data, s->raw.len, p);
    int dc[4] = {0};
    while (jpeg_before(&b, cut)) {
        if (!jpeg_scan_run(s, &b, dc, 1, 0, NULL)) {
            if (b.hit_marker || b.pos >= cut) return true;
            jbits_init(&b, s->raw.data, s->raw.len, b.pos);
        }
        if (b.hit_marker || b.pos >= b.len) return true;
    }
    s->piece[i].valid = jpeg_scan_piece(s, i, b, -1);
    return true;
}

static bool jpeg_join_pieces(JpegScan *s, int mcus)
{
    JpegBits b;
    jbits_init(&b, s->raw.data, s->raw.len, s->pos);
    int dc[4] = {0}, first = 0;
    for (int i = 0; i <= s->pieces; ++i) {
        JpegPiece *r = s->piece + i;
        if (i == s->pieces) {
            if (!jpeg_scan_piece(s, i, b, mcus - first)) return false;
        } else if (!r->valid || r->start == SIZE_MAX || r->start != jpeg_bit(&b)) {
            if (!jpeg_scan_piece(s, i, b, -1)) return false;
        }
        if (r->count > mcus - first) return false;
        for (int c = 0; c < 4; ++c) {
            r->dc_base[c] = dc[c];
            jpeg_add_dc(dc + c, r->dc[c]);
        }
        r->first = first;
        first += r->count;
        b = r->end;
    }
    return true;
}

typedef struct {
    const JpegState *j;
    const JpegScaleGeom *g;
    const JpegScan *scan;
    int transform, strips;
    Byte *out;
    JpegStripFn strip;
    void *ctx;
} JpegRows;

static int jpeg_split_row(const JpegRows *rows, int i)
{
    const JpegScaleGeom *g = rows->g;
    return g->my_lo + (g->my_hi - g->my_lo) * i / rows->strips;
}

static bool jpeg_draw_strip(void *arg, int i, int slot)
{
    (void)slot;
    const JpegRows *rows = arg;
    const JpegState *j = rows->j;
    const JpegScaleGeom *g = rows->g;
    const JpegScan *s = rows->scan;
    int lo = jpeg_split_row(rows, i), hi = jpeg_split_row(rows, i + 1);
    // The vertical filter can read one chroma row on either side.
    int first = lo - (g->need_v_up && lo > g->my_lo);
    int last = hi + (g->need_v_up && hi < g->my_hi);
    int n = g->need_v_up ? 3 : 1;
    Byte *plane[3][4] = {{0}}, *up[4] = {0}, *buf = NULL;
    bool ok = true;
    for (int c = 0; c < j->nf && ok; ++c) {
        for (int a = 0; a < n; ++a) {
            plane[a][c] = mem_new(g->pw[c], g->bs[c] * j->V[c]);
            if (!plane[a][c]) ok = false;
        }
        if (g->eff_h2[c] || g->eff_v2[c]) {
            up[c] = mem_new(g->sw + 32, 1);
            if (!up[c]) ok = false;
        }
    }
    if (ok && rows->strip) {
        buf = mem_new(g->sw, g->mcu_h * j->nf);
        if (!buf) ok = false;
    }

    int target = first * j->mcus_x;
    const JpegPiece *r = s->piece;
    while (target >= r->first + r->count) ++r;
    int ci = r->nckpt - 1;
    while (ci > 0 && r->first + r->ckpt[ci].local_mcu > target) --ci;
    const JpegCkpt *ck = &r->ckpt[ci];
    JpegBits br = {.data = s->raw.data, .len = s->raw.len, .pos = ck->pos, .bitbuf = ck->bitbuf, .bitcnt = ck->bitcnt};
    int dc[4];
    for (int c = 0; c < 4; ++c) {
        dc[c] = r->dc_base[c];
        jpeg_add_dc(dc + c, ck->dc[c]);
    }
    int skip = target - (r->first + ck->local_mcu);
    if (ok && skip > 0) ok = jpeg_scan_run(s, &br, dc, skip, 0, NULL);

    int16_t block[65] = {0};
    int emit = lo;
    for (int my = first; ok && my < last; ++my) {
        Byte **dest = plane[my % n];
        if (g->mx_lo > 0) ok = jpeg_scan_run(s, &br, dc, g->mx_lo, 0, NULL);
        if (ok && g->mx_hi > g->mx_lo)
            ok = jpeg_seq_mcu_span_fast(s->plan, s->blocks, g->mx_lo, g->mx_hi, dest, &br, dc, block);
        if (ok && g->mx_hi < j->mcus_x) ok = jpeg_scan_run(s, &br, dc, j->mcus_x - g->mx_hi, 0, NULL);
        while (ok && emit < hi && (my >= emit + g->need_v_up || my == last - 1)) {
            const Byte *above[4] = {0}, *below[4] = {0};
            for (int c = 0; c < j->nf; ++c) {
                if (!g->eff_v2[c]) continue;
                above[c] = plane[(emit + 2) % 3][c] + (size_t)(g->bs[c] - 1) * g->pw[c];
                below[c] = plane[(emit + 1) % 3][c];
            }
            ok = jpeg_emit_mcu_row(j, g, emit, rows->transform, plane[emit % n], above, below, up, rows->out,
                                   rows->strip, i, rows->ctx, buf);
            ++emit;
        }
    }
    for (int c = 0; c < 4; ++c) {
        for (int a = 0; a < n; ++a) mem_free(plane[a][c]);
        mem_free(up[c]);
    }
    mem_free(buf);
    return ok;
}

static bool jpeg_draw_rows(JpegRows *rows, JpegMergeFn merge, Pool *pool)
{
    const JpegScaleGeom *g = rows->g;
    if (!parallel(pool, rows->strips, jpeg_draw_strip, rows)) return false;
    for (int i = 0; merge && i < rows->strips; ++i) {
        int y0 = jpeg_split_row(rows, i) * g->mcu_h;
        int y1 = jpeg_split_row(rows, i + 1) * g->mcu_h;
        if (y0 < g->clip_y0) y0 = g->clip_y0;
        if (y1 > g->clip_y1) y1 = g->clip_y1;
        if (y0 < y1 && !merge(rows->ctx, i, y0, y1 - y0)) return false;
    }
    return true;
}

static bool jpeg_parallel_scan(const JpegState *j, const JpegScaleGeom *g, Bytes raw, size_t pos, const int sc[4],
                               const int td[4], const int ta[4], int ns, int transform, Byte *out, JpegStripFn strip,
                               JpegMergeFn merge, int slots, void *ctx, Pool *pool, bool *attempted)
{
    size_t len = raw.len - pos;
    if (!codec_jpeg_large(len, g->sw, g->sh, j->nf) || g->my_lo >= g->my_hi || (strip && (!merge || slots < 2)))
        return false;
    int threads = pool_threads(pool);
    int pieces = (int)(len / 32768);
    if (pieces < threads) pieces = threads;
    if (pieces > (int)(len / 4096)) pieces = (int)(len / 4096);
    if (pieces > 128) pieces = 128;
    if (pieces < 1) pieces = 1;

    int32_t comb[4][HUFF_FAST_SIZE];
    uint16_t skip_tbl[4][HUFF_FAST_SIZE];
    McuBlockPlan plan[16];
    int blocks;
    if (!jpeg_build_mcu_plan(j, g, sc, td, ta, ns, comb, skip_tbl, true, plan, &blocks)) return false;
    JpegScan scan = {
        .raw = raw, .pos = pos, .step = len / (size_t)pieces, .plan = plan, .blocks = blocks, .pieces = pieces};
    for (int bi = 0; bi < blocks; ++bi) scan.skip_ac[bi] = plan[bi].skip_ac;
    int total_mcus = j->mcus_x * j->mcus_y;
    int stride = total_mcus / (pieces * 12);
    if (stride < 64) stride = 64;
    scan.ckpt_stride = stride;

    JpegPiece *part = mem_zero((size_t)(pieces + 1), sizeof *part);
    bool ok = false;
    if (part) {
        scan.piece = part;
        if (parallel(pool, pieces, jpeg_guess_piece, &scan) && jpeg_join_pieces(&scan, total_mcus)) {
            int strips = strip ? slots : threads * 2;
            if (strip && strips > threads) strips = threads;
            if (strips > 64) strips = 64;
            if (strips > g->my_hi - g->my_lo) strips = g->my_hi - g->my_lo;
            if (strips < 1) strips = 1;
            JpegRows rows = {j, g, &scan, jpeg_do_transform(j, transform), strips, out, strip, ctx};
            *attempted = true;
            ok = jpeg_draw_rows(&rows, merge, pool);
        }
    }
    mem_free(part);
    return ok;
}

// Caller ensures blocks with row_dc[idx] == 1 already have blk[1..63] == 0.
static bool jpeg_huff_one_mcu_row(const JpegState *j, const JpegScaleGeom *g, const int sc[4], const int td[4],
                                  const int ta[4], const int32_t *const dc_comb[4], int ns, JpegBits *br,
                                  int dc_pred[4], int16_t *row_coeffs, Byte *row_dc)
{
    uint64_t bitbuf = br->bitbuf;
    int bitcnt = br->bitcnt;
    const Byte *p = br->data + br->pos;
    const Byte *end = br->data + br->len;
    int16_t *blk = row_coeffs;
    Byte *dcp = row_dc;
    bool ok = true;

#define PIPE_REFILL()                                                            \
    do {                                                                         \
        if (bitcnt < 32) {                                                       \
            if (!br->hit_marker && end - p >= 4) {                               \
                uint32_t w4_;                                                    \
                memcpy(&w4_, p, 4);                                              \
                if ((((~w4_) - 0x01010101u) & w4_ & 0x80808080u) == 0) {         \
                    bitbuf |= (uint64_t)__builtin_bswap32(w4_) << (32 - bitcnt); \
                    p += 4;                                                      \
                    bitcnt += 32;                                                \
                } else {                                                         \
                    br->bitbuf = bitbuf;                                         \
                    br->bitcnt = bitcnt;                                         \
                    br->pos = (size_t)(p - br->data);                            \
                    jbits_fill_slow(br);                                         \
                    bitbuf = br->bitbuf;                                         \
                    bitcnt = br->bitcnt;                                         \
                    p = br->data + br->pos;                                      \
                }                                                                \
            } else {                                                             \
                br->bitbuf = bitbuf;                                             \
                br->bitcnt = bitcnt;                                             \
                br->pos = (size_t)(p - br->data);                                \
                jbits_fill_slow(br);                                             \
                bitbuf = br->bitbuf;                                             \
                bitcnt = br->bitcnt;                                             \
                p = br->data + br->pos;                                          \
            }                                                                    \
        }                                                                        \
    } while (0)

    for (int mx = 0; ok && mx < j->mcus_x; ++mx) {
        bool vis_x = (mx >= g->mx_lo && mx < g->mx_hi);
        for (int i = 0; ok && i < ns; ++i) {
            int c = sc[i];
            const JpegHuff *hdc = &j->dc[td[i]];
            const JpegHuff *hac = &j->ac[ta[i]];
            const int32_t *dcomb = dc_comb[i];
            int hv = j->H[c] * j->V[c];
            bool dc_only_mode = !vis_x || (g->comp_div[c] == 8);
            if (dc_only_mode) {
                br->bitbuf = bitbuf;
                br->bitcnt = bitcnt;
                br->pos = (size_t)(p - br->data);
                for (int b = 0; b < hv; ++b) {
                    if (!jpeg_decode_block_skip_ac(br, hdc, hac, &dc_pred[c], vis_x ? &blk[0] : NULL)) {
                        ok = false;
                        break;
                    }
                    if (!*dcp) memset(blk + 1, 0, 63 * sizeof(int16_t));
                    *dcp++ = 1;
                    blk += 64;
                }
                bitbuf = br->bitbuf;
                bitcnt = br->bitcnt;
                p = br->data + br->pos;
            } else {
                for (int b = 0; b < hv; ++b) {
                    PIPE_REFILL();
                    int32_t de = dcomb[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
                    int diff;
                    if (de) {
                        int tag = (de >> 8) & 3;
                        int len = de & 15;
                        bitbuf <<= len;
                        bitcnt -= len;
                        if (tag == 3) {
                            blk[0] = jpeg_add_dc(&dc_pred[c], de >> 16);
                            if (!*dcp) memset(blk + 1, 0, 63 * sizeof(int16_t));
                            *dcp++ = 1;
                            blk += 64;
                            continue;
                        }
                        if (tag == 2) {
                            diff = de >> 16;
                        } else {
                            int t = (de >> 16) & 0xFF;
                            int v = (int)(bitbuf >> (64 - t));
                            bitbuf <<= t;
                            bitcnt -= t;
                            diff = jbits_extend(v, t);
                        }
                    } else {
                        br->bitbuf = bitbuf;
                        br->bitcnt = bitcnt;
                        br->pos = (size_t)(p - br->data);
                        int t = jbits_huff_slow(br, hdc);
                        if (t < 0 || t > 11) {
                            ok = false;
                            break;
                        }
                        diff = t ? jbits_extend(jbits_get(br, t), t) : 0;
                        bitbuf = br->bitbuf;
                        bitcnt = br->bitcnt;
                        p = br->data + br->pos;
                    }
                    blk[0] = jpeg_add_dc(&dc_pred[c], diff);
                    PIPE_REFILL();
                    int32_t ae = hac->fast_ac[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
                    if (((ae >> 8) & 3) == 1) {
                        int len = ae & 15;
                        bitbuf <<= len;
                        bitcnt -= len;
                        if (!*dcp) memset(blk + 1, 0, 63 * sizeof(int16_t));
                        *dcp++ = 1;
                        blk += 64;
                        continue;
                    }
                    if (!*dcp) memset(blk + 1, 0, 63 * sizeof(int16_t));
                    int k = 1;
                    for (;;) {
                        if (ae) {
                            int tag = (ae >> 8) & 3;
                            int len = ae & 15;
                            bitbuf <<= len;
                            bitcnt -= len;
                            if (tag == 2) {
                                k += (ae >> 4) & 15;
                                if (k >= 64) {
                                    ok = false;
                                    break;
                                }
                                blk[ZZ[k]] = (int16_t)(ae >> 16);
                                if (++k >= 64) break;
                            } else if (tag == 1) {
                                break;
                            } else if (tag == 3) {
                                k += 16;
                                if (k >= 64) break;
                            } else {
                                int sym = (ae >> 16) & 0xFF;
                                int r = sym >> 4, s = sym & 15;
                                k += r;
                                if (k >= 64) {
                                    ok = false;
                                    break;
                                }
                                int v = (int)(bitbuf >> (64 - s));
                                bitbuf <<= s;
                                bitcnt -= s;
                                blk[ZZ[k]] = (int16_t)jbits_extend(v, s);
                                if (++k >= 64) break;
                            }
                        } else {
                            br->bitbuf = bitbuf;
                            br->bitcnt = bitcnt;
                            br->pos = (size_t)(p - br->data);
                            int rs = jbits_huff_slow(br, hac);
                            if (rs < 0) {
                                ok = false;
                                break;
                            }
                            int r = rs >> 4, s = rs & 15;
                            if (s == 0) {
                                bitbuf = br->bitbuf;
                                bitcnt = br->bitcnt;
                                p = br->data + br->pos;
                                if (r == 15) {
                                    k += 16;
                                    if (k >= 64) break;
                                } else break;
                            } else {
                                if (s > 10) {
                                    ok = false;
                                    break;
                                }
                                k += r;
                                if (k >= 64) {
                                    ok = false;
                                    break;
                                }
                                blk[ZZ[k]] = (int16_t)jbits_extend(jbits_get(br, s), s);
                                bitbuf = br->bitbuf;
                                bitcnt = br->bitcnt;
                                p = br->data + br->pos;
                                if (++k >= 64) break;
                            }
                        }
                        PIPE_REFILL();
                        ae = hac->fast_ac[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
                    }
                    if (!ok) break;
                    *dcp++ = 0;
                    blk += 64;
                }
            }
        }
    }
#undef PIPE_REFILL
    br->bitbuf = bitbuf;
    br->bitcnt = bitcnt;
    br->pos = (size_t)(p - br->data);
    return ok;
}

static void jpeg_extract_chroma_row(const JpegPipeShared *sh, const int16_t *row_coeffs, const Byte *row_dc,
                                    int16_t *dst_c[4], Byte *dst_dc[4])
{
    const JpegState *j = sh->j;
    const JpegScaleGeom *g = sh->g;
    int comp_off[4] = {0};
    int off = 0;
    for (int i = 0; i < sh->ns; ++i) {
        int c = sh->sc[i];
        comp_off[c] = off;
        off += j->H[c] * j->V[c];
    }
    for (int c = 0; c < j->nf; ++c) {
        if (!g->eff_v2[c]) continue;
        int hc = j->H[c];
        int16_t *dc = dst_c[c];
        Byte *dd = dst_dc[c];
        for (int mx = g->mx_lo; mx < g->mx_hi; ++mx) {
            size_t base = (size_t)mx * (size_t)sh->blocks_per_mcu + (size_t)comp_off[c];
            memcpy(dc + (size_t)(mx * hc) * 64, row_coeffs + base * 64, (size_t)hc * 64 * sizeof(int16_t));
            memcpy(dd + (size_t)(mx * hc), row_dc + base, (size_t)hc);
        }
    }
}

static bool jpeg_pipe_worker(void *arg, int index, int wslot)
{
    (void)index;
    (void)wslot;
    JpegPipeSlot *sl = arg;
    const JpegPipeShared *sh = sl->sh;
    const JpegState *j = sh->j;
    const JpegScaleGeom *g = sh->g;
    int count = sl->my1 - sl->my0;
    bool ok = true;

    if (g->need_v_up) {
        if (sl->my0 > g->my_lo) {
            for (int c = 0; c < j->nf; ++c) {
                if (!g->eff_v2[c]) continue;
                const int32_t *qt = j->qt_nat[j->tq[c]];
                int bx0 = g->mx_lo * j->H[c], bx1 = g->mx_hi * j->H[c];
                for (int bx = bx0; bx < bx1; ++bx) {
                    const int16_t *blk = sl->top_c[c] + (size_t)bx * 64;
                    Byte *dst = sl->top_plane[c] + (size_t)(bx * g->bs[c]);
                    jpeg_idct_block_scaled(g->comp_div[c], sl->top_dc[c][bx] != 0, blk, qt, dst, g->pw[c]);
                }
                memcpy(sl->prev_last[c], sl->top_plane[c] + (size_t)(g->bs[c] - 1) * (size_t)g->pw[c],
                       (size_t)g->pw[c]);
            }
        }
        if (sl->my1 < g->my_hi) {
            for (int c = 0; c < j->nf; ++c) {
                if (!g->eff_v2[c]) continue;
                const int32_t *qt = j->qt_nat[j->tq[c]];
                int bx0 = g->mx_lo * j->H[c], bx1 = g->mx_hi * j->H[c];
                for (int bx = bx0; bx < bx1; ++bx) {
                    const int16_t *blk = sl->bot_c[c] + (size_t)bx * 64;
                    Byte *dst = sl->bot_plane[c] + (size_t)(bx * g->bs[c]);
                    jpeg_idct_block_scaled(g->comp_div[c], sl->bot_dc[c][bx] != 0, blk, qt, dst, g->pw[c]);
                }
            }
        }
    }

    for (int lmy = 0; ok && lmy < count; ++lmy) {
        int cur = g->need_v_up ? (lmy & 1) : 0;
        int prv = cur ^ 1;
        size_t skip_blks = (size_t)g->mx_lo * (size_t)sh->blocks_per_mcu;
        const int16_t *blk = sl->row_c[lmy] + skip_blks * 64;
        const Byte *dcp = sl->row_dc[lmy] + skip_blks;
        for (int mx = g->mx_lo; mx < g->mx_hi; ++mx) {
            for (int i = 0; i < sh->ns; ++i) {
                int c = sh->sc[i];
                const int32_t *qt = j->qt_nat[j->tq[c]];
                int bs = g->bs[c], cdiv = g->comp_div[c], pwc = g->pw[c];
                for (int vy = 0; vy < j->V[c]; ++vy) {
                    for (int vx = 0; vx < j->H[c]; ++vx) {
                        Byte *dst = sl->plane[cur][c] + (size_t)(vy * bs) * (size_t)pwc +
                                    (size_t)((mx * j->H[c] + vx) * bs);
                        jpeg_idct_block_scaled(cdiv, *dcp++ != 0, blk, qt, dst, pwc);
                        blk += 64;
                    }
                }
            }
        }
        if (!g->need_v_up) {
            const Byte *null4[4] = {0};
            ok = jpeg_emit_mcu_row(j, g, sl->my0 + lmy, sh->do_transform, sl->plane[cur], null4, null4, sl->up_buf,
                                   sh->out, sh->on_strip, sl->slot_id, sh->sink_ctx, sl->emit_buf);
        } else if (lmy > 0) {
            const Byte *above4[4], *below4[4];
            for (int c = 0; c < j->nf; ++c) {
                above4[c] = sl->prev_last[c];
                below4[c] = sl->plane[cur][c];
            }
            ok = jpeg_emit_mcu_row(j, g, sl->my0 + lmy - 1, sh->do_transform, sl->plane[prv], above4, below4,
                                   sl->up_buf, sh->out, sh->on_strip, sl->slot_id, sh->sink_ctx, sl->emit_buf);
            for (int c = 0; c < j->nf; ++c)
                if (g->eff_v2[c])
                    memcpy(sl->prev_last[c], sl->plane[prv][c] + (size_t)(g->bs[c] - 1) * (size_t)g->pw[c],
                           (size_t)g->pw[c]);
        }
    }
    if (ok && g->need_v_up && count > 0) {
        int last = (count - 1) & 1;
        const Byte *above4[4], *below4[4];
        for (int c = 0; c < j->nf; ++c) {
            above4[c] = sl->prev_last[c];
            below4[c] = (sl->my1 < g->my_hi && g->eff_v2[c])
                            ? sl->bot_plane[c]
                            : (sl->plane[last][c] + (size_t)(g->bs[c] - 1) * (size_t)g->pw[c]);
        }
        ok = jpeg_emit_mcu_row(j, g, sl->my1 - 1, sh->do_transform, sl->plane[last], above4, below4, sl->up_buf,
                               sh->out, sh->on_strip, sl->slot_id, sh->sink_ctx, sl->emit_buf);
    }
    return ok;
}

static bool jpeg_decode_pipelined(const JpegState *j, const JpegScaleGeom *g, Bytes raw, size_t pos, const int sc[4],
                                  const int td[4], const int ta[4], int ns, int color_transform, Byte *out,
                                  JpegStripFn on_strip, JpegMergeFn on_merge, int max_slots, void *sink_ctx, Pool *pool)
{
    int nslots = pool_threads(pool) + 1;
    if (nslots > max_slots) nslots = max_slots;
    if (!pool) nslots = 1;
    if (nslots > CODEC_JPEG_MAX_SLOTS) nslots = CODEC_JPEG_MAX_SLOTS;

    JpegPipeShared sh = {.j = j,
                         .g = g,
                         .ns = ns,
                         .do_transform = jpeg_do_transform(j, color_transform),
                         .out = out,
                         .on_strip = on_strip,
                         .sink_ctx = sink_ctx};
    for (int i = 0; i < ns; ++i) sh.sc[i] = sc[i];
    for (int c = 0; c < j->nf; ++c) sh.blocks_per_mcu += j->H[c] * j->V[c];
    sh.mcu_row_blocks = (size_t)j->mcus_x * (size_t)sh.blocks_per_mcu;

    // Keep per-slot coefficient storage L3-resident (~<= 2 MB/slot even for 140 MP JPEGs)
    int strip_mcus = (g->mcu_h <= 8) ? 8 : 4;
    if (sh.mcu_row_blocks > 0 && (size_t)strip_mcus * sh.mcu_row_blocks > 16384u) {
        strip_mcus = (int)(16384u / sh.mcu_row_blocks);
        if (strip_mcus < 1) strip_mcus = 1;
    }

    JpegPipeSlot slots[CODEC_JPEG_MAX_SLOTS];
    memset(slots, 0, sizeof slots);
    int16_t *ahead_coeffs = mem_zero(sh.mcu_row_blocks * 64, sizeof(int16_t));
    Byte *ahead_dc = mem_new(sh.mcu_row_blocks, 1);
    if (ahead_dc) memset(ahead_dc, 1, sh.mcu_row_blocks);
    int16_t *prev_c[4] = {0};
    Byte *prev_dc[4] = {0};
    bool alloc_ok = (ahead_coeffs != NULL && ahead_dc != NULL);

    if (alloc_ok && g->need_v_up) {
        for (int c = 0; alloc_ok && c < j->nf; ++c) {
            if (!g->eff_v2[c]) continue;
            prev_c[c] = mem_new((size_t)j->bw[c] * 64, sizeof(int16_t));
            prev_dc[c] = mem_new((size_t)j->bw[c], 1);
            if (!prev_c[c] || !prev_dc[c]) alloc_ok = false;
        }
    }
    for (int s = 0; alloc_ok && s < nslots; ++s) {
        JpegPipeSlot *sl = &slots[s];
        sl->sh = &sh;
        sl->slot_id = s;
        for (int r = 0; alloc_ok && r < strip_mcus; ++r) {
            sl->row_c[r] = mem_zero(sh.mcu_row_blocks * 64, sizeof(int16_t));
            sl->row_dc[r] = mem_new(sh.mcu_row_blocks, 1);
            if (!sl->row_c[r] || !sl->row_dc[r]) alloc_ok = false;
            else memset(sl->row_dc[r], 1, sh.mcu_row_blocks);
        }
        if (!alloc_ok) break;
        for (int c = 0; alloc_ok && c < j->nf; ++c) {
            size_t pbytes = (size_t)g->pw[c] * (size_t)(g->bs[c] * j->V[c]);
            sl->plane[0][c] = mem_new(pbytes, 1);
            if (g->need_v_up) {
                sl->plane[1][c] = mem_new(pbytes, 1);
                sl->prev_last[c] = mem_new((size_t)g->pw[c], 1);
                if (g->eff_v2[c]) {
                    sl->top_c[c] = mem_new((size_t)j->bw[c] * 64, sizeof(int16_t));
                    sl->top_dc[c] = mem_new((size_t)j->bw[c], 1);
                    sl->bot_c[c] = mem_new((size_t)j->bw[c] * 64, sizeof(int16_t));
                    sl->bot_dc[c] = mem_new((size_t)j->bw[c], 1);
                    sl->top_plane[c] = mem_new((size_t)g->pw[c] * (size_t)g->bs[c], 1);
                    sl->bot_plane[c] = mem_new((size_t)g->pw[c] * (size_t)g->bs[c], 1);
                    if (!sl->top_c[c] || !sl->top_dc[c] || !sl->bot_c[c] || !sl->bot_dc[c] || !sl->top_plane[c] ||
                        !sl->bot_plane[c])
                        alloc_ok = false;
                }
            }
            if (g->eff_h2[c] || g->eff_v2[c]) {
                sl->up_buf[c] = mem_new((size_t)g->sw + 32, 1);
                if (!sl->up_buf[c]) alloc_ok = false;
            }
            if (!sl->plane[0][c] || (g->need_v_up && (!sl->plane[1][c] || !sl->prev_last[c]))) alloc_ok = false;
        }
        if (alloc_ok && on_strip) {
            sl->emit_buf = mem_new((size_t)g->mcu_h * (size_t)g->sw * (size_t)j->nf, 1);
            if (!sl->emit_buf) alloc_ok = false;
        }
    }

    bool ok = alloc_ok;
    int head = 0, tail = 0, in_flight = 0;

    if (ok) {
        int32_t dc_comb_tbl[4][HUFF_FAST_SIZE];
        const int32_t *dc_comb[4] = {0};
        for (int i = 0; i < ns; ++i) {
            int reuse = -1;
            for (int p_i = 0; p_i < i; ++p_i)
                if (td[p_i] == td[i] && ta[p_i] == ta[i]) {
                    reuse = p_i;
                    break;
                }
            if (reuse >= 0) dc_comb[i] = dc_comb[reuse];
            else {
                jhuff_build_dc_comb(&j->dc[td[i]], &j->ac[ta[i]], dc_comb_tbl[i]);
                dc_comb[i] = dc_comb_tbl[i];
            }
        }
        JpegBits br;
        jbits_init(&br, raw.data, raw.len, pos);
        int dc_pred[4] = {0};

        // Skip MCU rows above clip window (validates bitstream without IDCT/color work)
        for (int my = 0; ok && my < g->my_lo; ++my) ok = jpeg_huff_skip_mcu_row(j, sc, td, ta, ns, &br, dc_pred);

        if (ok && g->my_lo < g->my_hi)
            ok = jpeg_huff_one_mcu_row(j, g, sc, td, ta, dc_comb, ns, &br, dc_pred, ahead_coeffs, ahead_dc);

        for (int my0 = g->my_lo; ok && my0 < g->my_hi; my0 += strip_mcus) {
            while (in_flight > 0 && ready(pool, &slots[head].tk)) {
                JpegPipeSlot *done = &slots[head];
                bool wok = receive_ticket(pool, &done->tk);
                if (ok && wok && on_merge && done->nrows > 0)
                    wok = on_merge(sink_ctx, done->slot_id, done->y0, done->nrows);
                ok = ok && wok;
                head = (head + 1) % nslots;
                --in_flight;
            }
            if (!ok) break;
            if (in_flight == nslots) {
                JpegPipeSlot *done = &slots[head];
                bool wok = receive_ticket(pool, &done->tk);
                if (ok && wok && on_merge && done->nrows > 0)
                    wok = on_merge(sink_ctx, done->slot_id, done->y0, done->nrows);
                ok = ok && wok;
                head = (head + 1) % nslots;
                --in_flight;
                if (!ok) break;
            }

            int my1 = my0 + strip_mcus;
            if (my1 > g->my_hi) my1 = g->my_hi;
            int count = my1 - my0;

            JpegPipeSlot *sl = &slots[tail];
            sl->my0 = my0;
            sl->my1 = my1;
            int sy0 = my0 * g->mcu_h;
            int sy1 = my1 * g->mcu_h;
            if (sy0 < g->clip_y0) sy0 = g->clip_y0;
            if (sy1 > g->clip_y1) sy1 = g->clip_y1;
            sl->y0 = sy0;
            sl->nrows = sy1 > sy0 ? sy1 - sy0 : 0;

            int16_t *tc = sl->row_c[0];
            sl->row_c[0] = ahead_coeffs;
            ahead_coeffs = tc;
            Byte *tdc = sl->row_dc[0];
            sl->row_dc[0] = ahead_dc;
            ahead_dc = tdc;

            for (int lmy = 1; ok && lmy < count; ++lmy) {
                ok =
                    jpeg_huff_one_mcu_row(j, g, sc, td, ta, dc_comb, ns, &br, dc_pred, sl->row_c[lmy], sl->row_dc[lmy]);
            }
            if (ok && my1 < g->my_hi) {
                ok = jpeg_huff_one_mcu_row(j, g, sc, td, ta, dc_comb, ns, &br, dc_pred, ahead_coeffs, ahead_dc);
            }
            if (!ok) break;

            if (g->need_v_up) {
                if (my0 > g->my_lo) {
                    for (int c = 0; c < j->nf; ++c) {
                        if (!g->eff_v2[c]) continue;
                        memcpy(sl->top_c[c], prev_c[c], (size_t)j->bw[c] * 64 * sizeof(int16_t));
                        memcpy(sl->top_dc[c], prev_dc[c], (size_t)j->bw[c]);
                    }
                }
                if (my1 < g->my_hi) {
                    jpeg_extract_chroma_row(&sh, ahead_coeffs, ahead_dc, sl->bot_c, sl->bot_dc);
                    jpeg_extract_chroma_row(&sh, sl->row_c[count - 1], sl->row_dc[count - 1], prev_c, prev_dc);
                }
            }

            if (pool) {
                tail = (tail + 1) % nslots;
                ++in_flight;
                submit(pool, &sl->tk, jpeg_pipe_worker, sl, 0, true);
            } else {
                ok = jpeg_pipe_worker(sl, 0, 0);
                if (ok && on_merge && sl->nrows > 0) ok = on_merge(sink_ctx, 0, sl->y0, sl->nrows);
            }
        }

        // Validate remaining clipped-out MCU rows below clip window
        for (int my = g->my_hi; ok && my < j->mcus_y; ++my)
            ok = jpeg_huff_skip_mcu_row(j, sc, td, ta, ns, &br, dc_pred);

        while (in_flight > 0) {
            JpegPipeSlot *done = &slots[head];
            bool wok = receive_ticket(pool, &done->tk);
            if (ok && wok && on_merge && done->nrows > 0)
                wok = on_merge(sink_ctx, done->slot_id, done->y0, done->nrows);
            ok = ok && wok;
            head = (head + 1) % nslots;
            --in_flight;
        }
    }

    mem_free(ahead_coeffs);
    mem_free(ahead_dc);
    for (int c = 0; c < 4; ++c) {
        mem_free(prev_c[c]);
        mem_free(prev_dc[c]);
    }
    for (int s = 0; s < nslots; ++s) {
        JpegPipeSlot *sl = &slots[s];
        for (int r = 0; r < strip_mcus; ++r) {
            mem_free(sl->row_c[r]);
            mem_free(sl->row_dc[r]);
        }
        mem_free(sl->emit_buf);
        for (int c = 0; c < 4; ++c) {
            mem_free(sl->top_c[c]);
            mem_free(sl->top_dc[c]);
            mem_free(sl->bot_c[c]);
            mem_free(sl->bot_dc[c]);
            mem_free(sl->top_plane[c]);
            mem_free(sl->bot_plane[c]);
            mem_free(sl->prev_last[c]);
            mem_free(sl->plane[0][c]);
            mem_free(sl->plane[1][c]);
            mem_free(sl->up_buf[c]);
        }
    }
    return ok;
}

// =========================================================================
// Parallel restart-interval baseline JPEG decoder (DRI > 0)
// =========================================================================

typedef struct {
    const JpegState *j;
    const JpegScaleGeom *g;
    Bytes raw;
    const size_t *offsets;
    int n_intervals, total_mcus;
    int ns, sc[4], td[4], ta[4];
    const McuBlockPlan *plan;
    int n_plan;
    Byte *planes[4];
} JpegRstJob;

static bool jpeg_rst_worker(void *arg, int idx, int slot)
{
    (void)slot;
    JpegRstJob *rj = arg;
    const JpegState *j = rj->j;
    const JpegScaleGeom *g = rj->g;
    int dri = j->restart_interval;
    int mcu0 = idx * dri;
    int mcu1 = mcu0 + dri;
    if (mcu1 > rj->total_mcus) mcu1 = rj->total_mcus;

    JpegBits br;
    jbits_init(&br, rj->raw.data, rj->raw.len, rj->offsets[idx]);
    int dc_pred[4] = {0};
    int16_t blk[65] = {0};

    for (int mcu = mcu0; mcu < mcu1;) {
        int my = mcu / j->mcus_x;
        int mx = mcu % j->mcus_x;
        int end_mx = j->mcus_x;
        if (mcu + (end_mx - mx) > mcu1) end_mx = mx + (mcu1 - mcu);
        int span = end_mx - mx;
        bool vis_y = (my >= g->my_lo && my < g->my_hi);
        if (!vis_y) {
            if (!jpeg_huff_skip_mcu_span(j, rj->sc, rj->td, rj->ta, rj->ns, span, &br, dc_pred)) return false;
        } else {
            Byte *row_p[4] = {0};
            for (int c = 0; c < j->nf; ++c)
                row_p[c] = rj->planes[c] + (size_t)(my * j->V[c] * g->bs[c]) * (size_t)g->pw[c];
            int c0 = mx < g->mx_lo ? (end_mx < g->mx_lo ? end_mx : g->mx_lo) : mx;
            int c1 = c0 < g->mx_hi ? (end_mx < g->mx_hi ? end_mx : g->mx_hi) : c0;
            if (c0 > mx && !jpeg_huff_skip_mcu_span(j, rj->sc, rj->td, rj->ta, rj->ns, c0 - mx, &br, dc_pred))
                return false;
            if (c1 > c0 && !jpeg_seq_mcu_span_fast(rj->plan, rj->n_plan, c0, c1, row_p, &br, dc_pred, blk))
                return false;
            if (end_mx > c1 && !jpeg_huff_skip_mcu_span(j, rj->sc, rj->td, rj->ta, rj->ns, end_mx - c1, &br, dc_pred))
                return false;
        }
        mcu += span;
    }
    if (idx + 1 < rj->n_intervals && (!jpeg_consume_restart(&br, idx) || br.pos != rj->offsets[idx + 1])) return false;
    return true;
}

typedef struct {
    const JpegState *j;
    const JpegScaleGeom *g;
    Byte *planes[4];
    int do_transform, strips;
    Byte *out;
    JpegStripFn on_strip;
    void *sink_ctx;
} ProgEmitJob;

static bool jpeg_emit_planes(const JpegState *j, const JpegScaleGeom *g, Byte *planes[4], int do_transform, Byte *out,
                             JpegStripFn on_strip, JpegMergeFn on_merge, int max_slots, void *sink_ctx, Pool *pool);

typedef struct {
    int int0, int1;
    int v_lo, v_hi;
    int emitted_y0, emitted_nrows;
    bool defer_first, defer_last;
    Byte *first_p[4], *last_p[4];
    Byte *first_chroma[4], *second_chroma[4], *penult_chroma[4], *last_chroma[4];
} JpegRstBand;

typedef struct {
    const JpegState *j;
    const JpegScaleGeom *g;
    Bytes raw;
    const size_t *offsets;
    int n_intervals;
    int rows_per_int;
    int ns, sc[4], td[4], ta[4];
    const McuBlockPlan *plan;
    int n_plan;
    int do_transform;
    Byte *out;
    JpegStripFn on_strip;
    void *sink_ctx;
    JpegRstBand bands[CODEC_JPEG_MAX_SLOTS];
} JpegRstRowJob;

static bool jpeg_rst_row_worker(void *arg, int bi, int wslot)
{
    (void)wslot;
    JpegRstRowJob *rj = arg;
    const JpegState *j = rj->j;
    const JpegScaleGeom *g = rj->g;
    JpegRstBand *bd = &rj->bands[bi];

    Byte *strip_p[2][4] = {{0}};
    Byte *prev_last[4] = {0};
    Byte *up_buf[4] = {0};
    Byte *emit_buf = NULL;
    bool ok = true;
    for (int c = 0; ok && c < j->nf; ++c) {
        size_t pbytes = (size_t)g->pw[c] * (size_t)(g->bs[c] * j->V[c]);
        strip_p[0][c] = mem_new(pbytes, 1);
        if (g->need_v_up) {
            strip_p[1][c] = mem_new(pbytes, 1);
            prev_last[c] = mem_new((size_t)g->pw[c], 1);
        }
        if (g->eff_h2[c] || g->eff_v2[c]) up_buf[c] = mem_new((size_t)g->sw + 32, 1);
        if (!strip_p[0][c] || (g->need_v_up && (!strip_p[1][c] || !prev_last[c])) ||
            ((g->eff_h2[c] || g->eff_v2[c]) && !up_buf[c]))
            ok = false;
    }
    if (ok && rj->on_strip) {
        emit_buf = mem_new((size_t)g->mcu_h * (size_t)g->sw * (size_t)j->nf, 1);
        if (!emit_buf) ok = false;
    }

    int16_t blk[65] = {0};
    int vis_count = 0;
    int rpi = rj->rows_per_int;

    for (int iv = bd->int0; ok && iv < bd->int1; ++iv) {
        JpegBits br;
        jbits_init(&br, rj->raw.data, rj->raw.len, rj->offsets[iv]);
        int dc_pred[4] = {0};
        int my0 = iv * rpi;
        int my1 = my0 + rpi;
        if (my1 > j->mcus_y) my1 = j->mcus_y;
        for (int my = my0; ok && my < my1; ++my) {
            bool vis_y = (my >= g->my_lo && my < g->my_hi);
            if (!vis_y) {
                ok = jpeg_huff_skip_mcu_row(j, rj->sc, rj->td, rj->ta, rj->ns, &br, dc_pred);
                continue;
            }
            int cur = g->need_v_up ? (vis_count & 1) : 0;
            int prv = cur ^ 1;
            if (g->mx_lo > 0) ok = jpeg_huff_skip_mcu_span(j, rj->sc, rj->td, rj->ta, rj->ns, g->mx_lo, &br, dc_pred);
            if (ok && g->mx_hi > g->mx_lo)
                ok = jpeg_seq_mcu_span_fast(rj->plan, rj->n_plan, g->mx_lo, g->mx_hi, strip_p[cur], &br, dc_pred, blk);
            if (ok && g->mx_hi < j->mcus_x)
                ok = jpeg_huff_skip_mcu_span(j, rj->sc, rj->td, rj->ta, rj->ns, j->mcus_x - g->mx_hi, &br, dc_pred);
            if (!ok) break;

            if (!g->need_v_up) {
                const Byte *null4[4] = {0};
                ok = jpeg_emit_mcu_row(j, g, my, rj->do_transform, strip_p[cur], null4, null4, up_buf, rj->out,
                                       rj->on_strip, bi, rj->sink_ctx, emit_buf);
            } else {
                if (my == bd->v_lo) {
                    for (int c = 0; c < j->nf; ++c) {
                        if (g->eff_v2[c]) memcpy(bd->first_chroma[c], strip_p[cur][c], (size_t)g->pw[c]);
                        if (bd->defer_first)
                            memcpy(bd->first_p[c], strip_p[cur][c], (size_t)g->pw[c] * (size_t)(g->bs[c] * j->V[c]));
                    }
                } else if (my == bd->v_lo + 1) {
                    if (bd->defer_first) {
                        for (int c = 0; c < j->nf; ++c) {
                            if (g->eff_v2[c]) {
                                memcpy(bd->second_chroma[c], strip_p[cur][c], (size_t)g->pw[c]);
                                memcpy(prev_last[c], bd->first_p[c] + (size_t)(g->bs[c] - 1) * (size_t)g->pw[c],
                                       (size_t)g->pw[c]);
                            }
                        }
                    } else {
                        const Byte *above4[4], *below4[4];
                        for (int c = 0; c < j->nf; ++c) {
                            above4[c] = strip_p[prv][c];
                            below4[c] = strip_p[cur][c];
                        }
                        ok = jpeg_emit_mcu_row(j, g, my - 1, rj->do_transform, strip_p[prv], above4, below4, up_buf,
                                               rj->out, rj->on_strip, bi, rj->sink_ctx, emit_buf);
                        for (int c = 0; c < j->nf; ++c)
                            if (g->eff_v2[c])
                                memcpy(prev_last[c], strip_p[prv][c] + (size_t)(g->bs[c] - 1) * (size_t)g->pw[c],
                                       (size_t)g->pw[c]);
                    }
                } else {
                    const Byte *above4[4], *below4[4];
                    for (int c = 0; c < j->nf; ++c) {
                        above4[c] = prev_last[c];
                        below4[c] = strip_p[cur][c];
                    }
                    ok = jpeg_emit_mcu_row(j, g, my - 1, rj->do_transform, strip_p[prv], above4, below4, up_buf,
                                           rj->out, rj->on_strip, bi, rj->sink_ctx, emit_buf);
                    for (int c = 0; c < j->nf; ++c)
                        if (g->eff_v2[c])
                            memcpy(prev_last[c], strip_p[prv][c] + (size_t)(g->bs[c] - 1) * (size_t)g->pw[c],
                                   (size_t)g->pw[c]);
                }
            }
            ++vis_count;
        }
        if (ok && iv + 1 < rj->n_intervals) ok = jpeg_consume_restart(&br, iv) && br.pos == rj->offsets[iv + 1];
    }

    if (ok && g->need_v_up && vis_count > 0) {
        int last = (vis_count - 1) & 1;
        for (int c = 0; c < j->nf; ++c) {
            if (g->eff_v2[c])
                memcpy(bd->last_chroma[c], strip_p[last][c] + (size_t)(g->bs[c] - 1) * (size_t)g->pw[c],
                       (size_t)g->pw[c]);
        }
        if (bd->defer_last) {
            for (int c = 0; c < j->nf; ++c) {
                memcpy(bd->last_p[c], strip_p[last][c], (size_t)g->pw[c] * (size_t)(g->bs[c] * j->V[c]));
                if (g->eff_v2[c]) memcpy(bd->penult_chroma[c], prev_last[c], (size_t)g->pw[c]);
            }
        } else {
            const Byte *above4[4], *below4[4];
            for (int c = 0; c < j->nf; ++c) {
                above4[c] = prev_last[c];
                below4[c] = strip_p[last][c] + (size_t)(g->bs[c] - 1) * (size_t)g->pw[c];
            }
            ok = jpeg_emit_mcu_row(j, g, bd->v_hi - 1, rj->do_transform, strip_p[last], above4, below4, up_buf, rj->out,
                                   rj->on_strip, bi, rj->sink_ctx, emit_buf);
        }
    }

    for (int c = 0; c < 4; ++c) {
        mem_free(strip_p[0][c]);
        mem_free(strip_p[1][c]);
        mem_free(prev_last[c]);
        mem_free(up_buf[c]);
    }
    mem_free(emit_buf);
    return ok;
}

static bool jpeg_try_parallel_rst(const JpegState *j, const JpegScaleGeom *g, Bytes raw, size_t pos, const int sc[4],
                                  const int td[4], const int ta[4], int ns, int color_transform, Byte *out,
                                  JpegStripFn on_strip, JpegMergeFn on_merge, int max_slots, void *sink_ctx, Pool *pool,
                                  bool *attempted)
{
    *attempted = false;
    Pool *workers = codec_jpeg_large(raw.len - pos, g->sw, g->sh, j->nf) ? pool : NULL;
    int total_mcus = j->mcus_x * j->mcus_y;
    int dri = j->restart_interval;
    if (dri <= 0 || total_mcus <= dri) return false;
    int n_int = (total_mcus + dri - 1) / dri;
    if (n_int < 2 || n_int > 65536) return false;

    size_t *offsets = mem_new((size_t)n_int, sizeof *offsets);
    if (!offsets) return false;
    offsets[0] = pos;
    int found = 1;
    size_t p = pos;
    bool scan_ok = true;
    while (p < raw.len && found < n_int) {
        const Byte *ff = memchr(raw.data + p, 0xFF, raw.len - p);
        if (!ff) break;
        p = (size_t)(ff - raw.data) + 1;
        while (p < raw.len && raw.data[p] == 0xFF) ++p;
        if (p >= raw.len) break;
        Byte m = raw.data[p++];
        if (m == 0x00) continue;
        if (m == (Byte)(0xD0 + ((found - 1) & 7))) {
            offsets[found++] = p;
        } else {
            scan_ok = false;
            break;
        }
    }
    if (!scan_ok || found != n_int) {
        mem_free(offsets);
        return false;
    }

    // Zero-plane streaming parallel DRI when intervals align to MCU rows:
    // 100% of Huffman, IDCT, upsampling, color and strip reduction run in parallel!
    if ((dri % j->mcus_x) == 0 && (!on_strip || (on_merge != NULL && max_slots >= 2))) {
        int rows_per_int = dri / j->mcus_x;
        int nb = pool_threads(pool);
        if (on_strip && nb > max_slots) nb = max_slots;
        if (nb > CODEC_JPEG_MAX_SLOTS) nb = CODEC_JPEG_MAX_SLOTS;
        if (nb > n_int) nb = n_int;

        int32_t dc_comb_tbl[4][HUFF_FAST_SIZE];
        uint16_t skip_tbl[4][HUFF_FAST_SIZE];
        McuBlockPlan plan[16];
        int n_plan = 0;
        if (nb >= 2 && jpeg_build_mcu_plan(j, g, sc, td, ta, ns, dc_comb_tbl, skip_tbl, false, plan, &n_plan)) {
            while (nb >= 2) {
                bool valid_split = true;
                for (int bi = 0; bi < nb; ++bi) {
                    int iv0 = (bi * n_int) / nb;
                    int iv1 = ((bi + 1) * n_int) / nb;
                    int m0 = iv0 * rows_per_int;
                    int m1 = iv1 * rows_per_int;
                    if (m1 > j->mcus_y) m1 = j->mcus_y;
                    int vlo = m0 > g->my_lo ? m0 : g->my_lo;
                    int vhi = m1 < g->my_hi ? m1 : g->my_hi;
                    if (g->need_v_up && vhi > vlo && (vhi - vlo) < 3) {
                        valid_split = false;
                        break;
                    }
                }
                if (valid_split) break;
                --nb;
            }
            if (nb >= 2) {
                *attempted = true;
                JpegRstRowJob rj = {.j = j,
                                    .g = g,
                                    .raw = raw,
                                    .offsets = offsets,
                                    .n_intervals = n_int,
                                    .rows_per_int = rows_per_int,
                                    .ns = ns,
                                    .plan = plan,
                                    .n_plan = n_plan,
                                    .do_transform = jpeg_do_transform(j, color_transform),
                                    .out = out,
                                    .on_strip = on_strip,
                                    .sink_ctx = sink_ctx};
                for (int i = 0; i < ns; ++i) {
                    rj.sc[i] = sc[i];
                    rj.td[i] = td[i];
                    rj.ta[i] = ta[i];
                }
                bool ok = true;
                for (int bi = 0; ok && bi < nb; ++bi) {
                    JpegRstBand *bd = &rj.bands[bi];
                    bd->int0 = (bi * n_int) / nb;
                    bd->int1 = ((bi + 1) * n_int) / nb;
                    int m0 = bd->int0 * rows_per_int;
                    int m1 = bd->int1 * rows_per_int;
                    if (m1 > j->mcus_y) m1 = j->mcus_y;
                    bd->v_lo = m0 > g->my_lo ? m0 : g->my_lo;
                    bd->v_hi = m1 < g->my_hi ? m1 : g->my_hi;
                    if (bd->v_hi > bd->v_lo) {
                        bd->defer_first = g->need_v_up && (bd->v_lo > g->my_lo);
                        bd->defer_last = g->need_v_up && (bd->v_hi < g->my_hi);
                        int em0 = bd->v_lo + (bd->defer_first ? 1 : 0);
                        int em1 = bd->v_hi - (bd->defer_last ? 1 : 0);
                        int y0 = em0 * g->mcu_h, y1 = em1 * g->mcu_h;
                        if (y0 < g->clip_y0) y0 = g->clip_y0;
                        if (y1 > g->clip_y1) y1 = g->clip_y1;
                        bd->emitted_y0 = y0;
                        bd->emitted_nrows = y1 > y0 ? y1 - y0 : 0;
                        if (g->need_v_up) {
                            for (int c = 0; ok && c < j->nf; ++c) {
                                size_t pbytes = (size_t)g->pw[c] * (size_t)(g->bs[c] * j->V[c]);
                                if (bd->defer_first) bd->first_p[c] = mem_new(pbytes, 1);
                                if (bd->defer_last) bd->last_p[c] = mem_new(pbytes, 1);
                                if (g->eff_v2[c]) {
                                    bd->first_chroma[c] = mem_new((size_t)g->pw[c], 1);
                                    bd->last_chroma[c] = mem_new((size_t)g->pw[c], 1);
                                    if (bd->defer_first) bd->second_chroma[c] = mem_new((size_t)g->pw[c], 1);
                                    if (bd->defer_last) bd->penult_chroma[c] = mem_new((size_t)g->pw[c], 1);
                                }
                                if ((bd->defer_first && !bd->first_p[c]) || (bd->defer_last && !bd->last_p[c]) ||
                                    (g->eff_v2[c] && (!bd->first_chroma[c] || !bd->last_chroma[c] ||
                                                      (bd->defer_first && !bd->second_chroma[c]) ||
                                                      (bd->defer_last && !bd->penult_chroma[c]))))
                                    ok = false;
                            }
                        }
                    }
                }
                if (ok) ok = parallel(workers, nb, jpeg_rst_row_worker, &rj);
                mem_free(offsets);

                Byte *up_buf[4] = {0};
                Byte *emit_buf = NULL;
                if (ok && g->need_v_up) {
                    for (int c = 0; ok && c < j->nf; ++c)
                        if (g->eff_h2[c] || g->eff_v2[c]) {
                            up_buf[c] = mem_new((size_t)g->sw + 32, 1);
                            if (!up_buf[c]) ok = false;
                        }
                    if (ok && on_strip) {
                        emit_buf = mem_new((size_t)g->mcu_h * (size_t)g->sw * (size_t)j->nf, 1);
                        if (!emit_buf) ok = false;
                    }
                }
                for (int bi = 0; ok && bi < nb; ++bi) {
                    JpegRstBand *bd = &rj.bands[bi];
                    if (bd->v_hi <= bd->v_lo) continue;
                    if (bd->defer_first) {
                        const Byte *above4[4], *below4[4];
                        for (int c = 0; c < j->nf; ++c) {
                            above4[c] = rj.bands[bi - 1].last_chroma[c];
                            below4[c] = bd->second_chroma[c];
                        }
                        ok = jpeg_emit_mcu_row(j, g, bd->v_lo, rj.do_transform, bd->first_p, above4, below4, up_buf,
                                               out, on_strip, 0, sink_ctx, emit_buf);
                        if (ok && on_merge) {
                            int y0 = bd->v_lo * g->mcu_h, y1 = y0 + g->mcu_h;
                            if (y0 < g->clip_y0) y0 = g->clip_y0;
                            if (y1 > g->clip_y1) y1 = g->clip_y1;
                            if (y1 > y0) ok = on_merge(sink_ctx, 0, y0, y1 - y0);
                        }
                    }
                    if (ok && on_merge && bd->emitted_nrows > 0)
                        ok = on_merge(sink_ctx, bi, bd->emitted_y0, bd->emitted_nrows);
                    if (ok && bd->defer_last) {
                        const Byte *above4[4], *below4[4];
                        for (int c = 0; c < j->nf; ++c) {
                            above4[c] = bd->penult_chroma[c];
                            below4[c] = rj.bands[bi + 1].first_chroma[c];
                        }
                        ok = jpeg_emit_mcu_row(j, g, bd->v_hi - 1, rj.do_transform, bd->last_p, above4, below4, up_buf,
                                               out, on_strip, 0, sink_ctx, emit_buf);
                        if (ok && on_merge) {
                            int y0 = (bd->v_hi - 1) * g->mcu_h, y1 = y0 + g->mcu_h;
                            if (y0 < g->clip_y0) y0 = g->clip_y0;
                            if (y1 > g->clip_y1) y1 = g->clip_y1;
                            if (y1 > y0) ok = on_merge(sink_ctx, 0, y0, y1 - y0);
                        }
                    }
                }
                for (int c = 0; c < 4; ++c) mem_free(up_buf[c]);
                mem_free(emit_buf);
                for (int bi = 0; bi < nb; ++bi) {
                    JpegRstBand *bd = &rj.bands[bi];
                    for (int c = 0; c < 4; ++c) {
                        mem_free(bd->first_p[c]);
                        mem_free(bd->last_p[c]);
                        mem_free(bd->first_chroma[c]);
                        mem_free(bd->second_chroma[c]);
                        mem_free(bd->penult_chroma[c]);
                        mem_free(bd->last_chroma[c]);
                    }
                }
                return ok;
            }
        }
    }

    // General non-row-aligned DRI fallback: cap temporary scaled plane memory at 64 MiB
    size_t plane_total = 0;
    for (int c = 0; c < j->nf; ++c) plane_total += (size_t)g->pw[c] * (size_t)(j->bh[c] * g->bs[c]);
    if (plane_total > (64u << 20)) {
        mem_free(offsets);
        return false;
    }

    int32_t dc_comb_tbl[4][HUFF_FAST_SIZE];
    uint16_t skip_tbl[4][HUFF_FAST_SIZE];
    McuBlockPlan plan[16];
    int n_plan = 0;
    if (!jpeg_build_mcu_plan(j, g, sc, td, ta, ns, dc_comb_tbl, skip_tbl, false, plan, &n_plan)) {
        mem_free(offsets);
        return false;
    }

    *attempted = true;
    JpegRstJob rj = {.j = j,
                     .g = g,
                     .raw = raw,
                     .offsets = offsets,
                     .n_intervals = n_int,
                     .total_mcus = total_mcus,
                     .ns = ns,
                     .plan = plan,
                     .n_plan = n_plan};
    for (int i = 0; i < ns; ++i) {
        rj.sc[i] = sc[i];
        rj.td[i] = td[i];
        rj.ta[i] = ta[i];
    }
    bool ok = true;
    for (int c = 0; ok && c < j->nf; ++c) {
        rj.planes[c] = mem_new((size_t)g->pw[c] * (size_t)(j->bh[c] * g->bs[c]), 1);
        if (!rj.planes[c]) ok = false;
    }
    if (ok) ok = parallel(workers, n_int, jpeg_rst_worker, &rj);
    mem_free(offsets);

    if (ok) {
        ok = jpeg_emit_planes(j, g, rj.planes, jpeg_do_transform(j, color_transform), out, on_strip, on_merge,
                              max_slots, sink_ctx, workers);
    }
    for (int c = 0; c < 4; ++c) mem_free(rj.planes[c]);
    return ok;
}

static bool jpeg_emit_plane_strip(void *arg, int idx, int slot)
{
    (void)slot;
    const ProgEmitJob *pj = arg;
    const JpegState *j = pj->j;
    const JpegScaleGeom *g = pj->g;
    int span = g->my_hi - g->my_lo;
    int my0 = g->my_lo + span * idx / pj->strips;
    int my1 = g->my_lo + span * (idx + 1) / pj->strips;
    if (my0 >= my1) return true;
    Byte *up_buf[4] = {0};
    Byte *emit_buf = NULL;
    bool ok = true;
    for (int c = 0; ok && c < j->nf; ++c) {
        if (g->eff_h2[c] || g->eff_v2[c]) {
            up_buf[c] = mem_new((size_t)g->sw + 32, 1);
            if (!up_buf[c]) ok = false;
        }
    }
    if (ok && pj->on_strip) {
        emit_buf = mem_new((size_t)g->mcu_h * (size_t)g->sw * (size_t)j->nf, 1);
        if (!emit_buf) ok = false;
    }
    size_t row_stride = (size_t)g->sw * (size_t)j->nf;
    for (int my = my0; ok && my < my1; ++my) {
        int y0 = my * g->mcu_h, y1 = y0 + g->mcu_h;
        if (y0 < g->clip_y0) y0 = g->clip_y0;
        if (y1 > g->clip_y1) y1 = g->clip_y1;
        if (y1 <= y0) continue;
        Byte *base = pj->on_strip ? emit_buf : (pj->out + (size_t)y0 * row_stride);
        for (int y = y0; y < y1; ++y) {
            const Byte *row_cur[4], *row_nbr[4];
            for (int c = 0; c < j->nf; ++c) {
                if (!g->eff_v2[c]) {
                    row_cur[c] = pj->planes[c] + (size_t)y * (size_t)g->pw[c];
                    row_nbr[c] = row_cur[c];
                } else {
                    int ch = g->ch[c];
                    int ry = y >> 1;
                    int r1 = (y == 0 || ch == 1) ? 0 : ((y & 1) == 0) ? (ry - 1) : (ry + 1 < ch ? ry + 1 : ch - 1);
                    row_cur[c] = pj->planes[c] + (size_t)ry * (size_t)g->pw[c];
                    row_nbr[c] = pj->planes[c] + (size_t)r1 * (size_t)g->pw[c];
                }
            }
            jpeg_emit_row(j, g, y, pj->do_transform, row_cur, row_nbr, up_buf, base + (size_t)(y - y0) * row_stride);
        }
        if (pj->on_strip) ok = pj->on_strip(pj->sink_ctx, idx, y0, y1 - y0, emit_buf);
    }
    for (int c = 0; c < 4; ++c) mem_free(up_buf[c]);
    mem_free(emit_buf);
    return ok;
}

static bool jpeg_emit_planes(const JpegState *j, const JpegScaleGeom *g, Byte *planes[4], int do_transform, Byte *out,
                             JpegStripFn on_strip, JpegMergeFn on_merge, int max_slots, void *sink_ctx, Pool *pool)
{
    int span = g->my_hi - g->my_lo;
    if (span <= 0) return true;
    int strips = 1;
    Pool *use_pool = NULL;
    if (pool && pool_threads(pool) >= 2 && (!on_strip || (on_merge && max_slots >= 2))) {
        use_pool = pool;
        strips = on_strip ? max_slots : pool_threads(pool) * 2;
        if (on_strip && strips > pool_threads(pool)) strips = pool_threads(pool);
        if (strips > 64) strips = 64;
        if (strips > span) strips = span;
    }
    ProgEmitJob pj = {.j = j,
                      .g = g,
                      .do_transform = do_transform,
                      .strips = strips,
                      .out = out,
                      .on_strip = on_strip,
                      .sink_ctx = sink_ctx};
    for (int c = 0; c < j->nf; ++c) pj.planes[c] = planes[c];
    if (!parallel(use_pool, strips, jpeg_emit_plane_strip, &pj)) return false;
    for (int i = 0; on_strip && on_merge && i < strips; ++i) {
        int my0 = g->my_lo + span * i / strips;
        int my1 = g->my_lo + span * (i + 1) / strips;
        int y0 = my0 * g->mcu_h, y1 = my1 * g->mcu_h;
        if (y0 < g->clip_y0) y0 = g->clip_y0;
        if (y1 > g->clip_y1) y1 = g->clip_y1;
        if (y0 < y1 && !on_merge(sink_ctx, i, y0, y1 - y0)) return false;
    }
    return true;
}

typedef struct {
    const JpegState *j;
    const JpegScaleGeom *g;
    int comp;
    Byte *plane;
} ProgIdctJob;

static bool prog_idct_block_row(void *arg, int by, int slot)
{
    (void)slot;
    ProgIdctJob *ij = arg;
    const JpegState *j = ij->j;
    const JpegScaleGeom *g = ij->g;
    int c = ij->comp;
    int my = by / j->V[c];
    if (my < g->my_lo || my >= g->my_hi) return true;
    int bw = j->bw[c], bs = g->bs[c], cdiv = g->comp_div[c], pwc = g->pw[c];
    int bx0 = g->mx_lo * j->H[c], bx1 = g->mx_hi * j->H[c];
    const int32_t *qt = j->qt_nat[j->tq[c]];
    for (int bx = bx0; bx < bx1; ++bx) {
        const int16_t *blk = j->coeffs[c] + ((size_t)by * (size_t)bw + (size_t)bx) * 64;
        Byte *dst = ij->plane + (size_t)(by * bs) * (size_t)pwc + (size_t)(bx * bs);
        if (j->progressive) jpeg_idct_block_scaled_zz(cdiv, blk, qt, dst, pwc);
        else jpeg_idct_block_scaled(cdiv, false, blk, qt, dst, pwc);
    }
    return true;
}

enum { MAX_JPEG_SCANS = 256 };

// Fast progressive JPEG decoder (ITU-T T.81 Annex G):
//   - Pre-scans markers to snapshot per-scan DHT/DRI state and boundaries.
//   - Keeps DC (blk[0]) and AC nonzero bitmasks (nz_mask[1..63]) in compact
//     arrays so AC coefficients need no upfront zeroing and AC refinement
//     skips zero coefficients via bitmasks instead of scanning 63 shorts.
//   - Runs independent tracks (DC, and per-component AC) in parallel.
//   - Fuses sparse-scatter IDCT, upsampling, color transform, and strip emit.
typedef struct {
    size_t data_pos, next_pos;
    bool next_eoi;
    int ns, sc[4], dc_idx[4], ac_idx[4];
    int Ss, Se, Ah, Al, dri;
} ProgScan;

static size_t prog_scan_end_pos(Bytes raw, const JpegBits *br, bool *hit_eoi)
{
    *hit_eoi = false;
    if (br->hit_marker) {
        if (br->marker == 0xD9) {
            *hit_eoi = true;
            return br->pos;
        }
        if (br->pos < 2) return SIZE_MAX;
        size_t p = br->pos - 2;
        while (p > 0 && raw.data[p] != 0xFF) --p;
        return p;
    }
    size_t p = br->pos;
    while (p < raw.len && raw.data[p] != 0xFF) ++p;
    return p;
}

#define PROG_REFILL_NOW()                                                    \
    do {                                                                     \
        if (!br.hit_marker && end - p >= 4) {                                \
            uint32_t w4_;                                                    \
            memcpy(&w4_, p, 4);                                              \
            if ((((~w4_) - 0x01010101u) & w4_ & 0x80808080u) == 0) {         \
                bitbuf |= (uint64_t)__builtin_bswap32(w4_) << (32 - bitcnt); \
                p += 4;                                                      \
                bitcnt += 32;                                                \
            } else {                                                         \
                br.bitbuf = bitbuf;                                          \
                br.bitcnt = bitcnt;                                          \
                br.pos = (size_t)(p - br.data);                              \
                jbits_fill_slow(&br);                                        \
                bitbuf = br.bitbuf;                                          \
                bitcnt = br.bitcnt;                                          \
                p = br.data + br.pos;                                        \
            }                                                                \
        } else {                                                             \
            br.bitbuf = bitbuf;                                              \
            br.bitcnt = bitcnt;                                              \
            br.pos = (size_t)(p - br.data);                                  \
            jbits_fill_slow(&br);                                            \
            bitbuf = br.bitbuf;                                              \
            bitcnt = br.bitcnt;                                              \
            p = br.data + br.pos;                                            \
        }                                                                    \
    } while (0)

static bool prog_check_end(Bytes raw, const ProgScan *sc, const JpegBits *br)
{
    bool hit_eoi = false;
    size_t ep = prog_scan_end_pos(raw, br, &hit_eoi);
    if (hit_eoi) return sc->next_eoi && ep == sc->next_pos + 2;
    return ep == sc->next_pos;
}

static bool prog_finish_range(Bytes raw, const ProgScan *sc, JpegBits *br, bool is_last, int rst_idx, size_t expect_end)
{
    if (is_last) return prog_check_end(raw, sc, br);
    return jpeg_consume_restart(br, rst_idx) && br->pos == expect_end;
}

static bool prog_run_dc_range(const JpegState *j, Bytes raw, const ProgScan *sc, const JpegHuff *hpool,
                              int16_t *dc_arr[4], size_t start_pos, size_t expect_end, int unit_lo, int unit_hi,
                              int rst_base, bool is_last)
{
    JpegBits br;
    jbits_init(&br, raw.data, raw.len, start_pos);
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    const Byte *p = br.data + br.pos;
    const Byte *end = br.data + br.len;
    int dc_pred[4] = {0};
    int dri = is_last && unit_lo == 0 ? sc->dri : 0;
    int rst_todo = dri, rst_idx = rst_base;
    int Al = sc->Al;

    if (sc->ns == 1) {
        int c = sc->sc[0];
        int cw_px = (j->w * j->H[c] + j->maxH - 1) / j->maxH;
        int nbx = (cw_px + 7) / 8;
        const JpegHuff *hdc = sc->Ah == 0 ? &hpool[sc->dc_idx[0]] : NULL;
        int16_t *dst_base = dc_arr[c];
        int bw = j->bw[c];
        int by = unit_lo / nbx, bx = unit_lo - by * nbx;
        int16_t *row = dst_base + (size_t)by * (size_t)bw;
        for (int u = unit_lo; u < unit_hi; ++u) {
            int16_t *dst = row + bx;
            if (sc->Ah == 0) {
                if (bitcnt < 16) PROG_REFILL_NOW();
                int32_t de = hdc->fast_dc[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
                int diff;
                if (de) {
                    int tag = (de >> 8) & 3;
                    int len = de & 15;
                    bitbuf <<= len;
                    bitcnt -= len;
                    if (tag == 2) {
                        diff = de >> 16;
                    } else {
                        int t = (de >> 16) & 0xFF;
                        if (bitcnt < t) PROG_REFILL_NOW();
                        int v = (int)(bitbuf >> (64 - t));
                        bitbuf <<= t;
                        bitcnt -= t;
                        diff = jbits_extend(v, t);
                    }
                } else {
                    br.bitbuf = bitbuf;
                    br.bitcnt = bitcnt;
                    br.pos = (size_t)(p - br.data);
                    int t = jbits_huff_slow(&br, hdc);
                    if (t < 0 || t > 11) return false;
                    diff = t ? jbits_extend(jbits_get(&br, t), t) : 0;
                    bitbuf = br.bitbuf;
                    bitcnt = br.bitcnt;
                    p = br.data + br.pos;
                }
                (void)jpeg_add_dc(&dc_pred[c], diff);
                *dst = (int16_t)((unsigned)dc_pred[c] << Al);
            } else {
                if (bitcnt == 0) PROG_REFILL_NOW();
                unsigned bit = (unsigned)(bitbuf >> 63);
                bitbuf <<= 1;
                --bitcnt;
                *dst = (int16_t)((uint16_t)*dst | (uint16_t)(bit << Al));
            }
            if (++bx == nbx) {
                bx = 0;
                ++by;
                row += bw;
            }
            if (dri && --rst_todo == 0 && u + 1 < unit_hi) {
                br.bitbuf = bitbuf;
                br.bitcnt = bitcnt;
                br.pos = (size_t)(p - br.data);
                if (!jpeg_consume_restart(&br, rst_idx++)) return false;
                bitbuf = br.bitbuf;
                bitcnt = br.bitcnt;
                p = br.data + br.pos;
                dc_pred[c] = 0;
                rst_todo = dri;
            }
        }
    } else {
        const JpegHuff *hdcs[4] = {0};
        if (sc->Ah == 0)
            for (int i = 0; i < sc->ns; ++i) hdcs[i] = &hpool[sc->dc_idx[i]];
        int mx_n = j->mcus_x;
        int my = unit_lo / mx_n, mx = unit_lo - my * mx_n;
        for (int u = unit_lo; u < unit_hi; ++u) {
            for (int i = 0; i < sc->ns; ++i) {
                int c = sc->sc[i];
                const JpegHuff *hdc = hdcs[i];
                int bw = j->bw[c];
                for (int vy = 0; vy < j->V[c]; ++vy) {
                    int16_t *row = dc_arr[c] + (size_t)(my * j->V[c] + vy) * (size_t)bw + (size_t)(mx * j->H[c]);
                    for (int vx = 0; vx < j->H[c]; ++vx) {
                        if (sc->Ah == 0) {
                            if (bitcnt < 16) PROG_REFILL_NOW();
                            int32_t de = hdc->fast_dc[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
                            int diff;
                            if (de) {
                                int tag = (de >> 8) & 3;
                                int len = de & 15;
                                bitbuf <<= len;
                                bitcnt -= len;
                                if (tag == 2) {
                                    diff = de >> 16;
                                } else {
                                    int t = (de >> 16) & 0xFF;
                                    if (bitcnt < t) PROG_REFILL_NOW();
                                    int v = (int)(bitbuf >> (64 - t));
                                    bitbuf <<= t;
                                    bitcnt -= t;
                                    diff = jbits_extend(v, t);
                                }
                            } else {
                                br.bitbuf = bitbuf;
                                br.bitcnt = bitcnt;
                                br.pos = (size_t)(p - br.data);
                                int t = jbits_huff_slow(&br, hdc);
                                if (t < 0 || t > 11) return false;
                                diff = t ? jbits_extend(jbits_get(&br, t), t) : 0;
                                bitbuf = br.bitbuf;
                                bitcnt = br.bitcnt;
                                p = br.data + br.pos;
                            }
                            (void)jpeg_add_dc(&dc_pred[c], diff);
                            row[vx] = (int16_t)((unsigned)dc_pred[c] << Al);
                        } else {
                            if (bitcnt == 0) PROG_REFILL_NOW();
                            unsigned bit = (unsigned)(bitbuf >> 63);
                            bitbuf <<= 1;
                            --bitcnt;
                            row[vx] = (int16_t)((uint16_t)row[vx] | (uint16_t)(bit << Al));
                        }
                    }
                }
            }
            if (++mx == mx_n) {
                mx = 0;
                ++my;
            }
            if (dri && --rst_todo == 0 && u + 1 < unit_hi) {
                br.bitbuf = bitbuf;
                br.bitcnt = bitcnt;
                br.pos = (size_t)(p - br.data);
                if (!jpeg_consume_restart(&br, rst_idx++)) return false;
                bitbuf = br.bitbuf;
                bitcnt = br.bitcnt;
                p = br.data + br.pos;
                memset(dc_pred, 0, sizeof dc_pred);
                rst_todo = dri;
            }
        }
    }
    br.bitbuf = bitbuf;
    br.bitcnt = bitcnt;
    br.pos = (size_t)(p - br.data);
    return prog_finish_range(raw, sc, &br, is_last, rst_base, expect_end);
}

static bool prog_run_ac_first_range(const JpegState *j, Bytes raw, const ProgScan *sc, const JpegHuff *hac,
                                    int16_t *ac_arr, uint64_t *nz_arr, size_t start_pos, size_t expect_end, int unit_lo,
                                    int unit_hi, int rst_base, bool is_last)
{
    int c = sc->sc[0];
    int cw_px = (j->w * j->H[c] + j->maxH - 1) / j->maxH;
    int nbx = (cw_px + 7) / 8;
    int bw = j->bw[c];
    int Ss = sc->Ss, Se = sc->Se, Al = sc->Al;

    JpegBits br;
    jbits_init(&br, raw.data, raw.len, start_pos);
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    const Byte *p = br.data + br.pos;
    const Byte *end = br.data + br.len;
    int dri = is_last && unit_lo == 0 ? sc->dri : 0;
    int eobrun = 0, rst_todo = dri, rst_idx = rst_base;

    int by = unit_lo / nbx, bx = unit_lo - by * nbx;
    size_t row_b = (size_t)by * (size_t)bw;
    for (int u = unit_lo; u < unit_hi; ++u) {
        if (eobrun > 0) {
            if (!dri) {
                int skip = unit_hi - u;
                if (skip > eobrun) skip = eobrun;
                eobrun -= skip;
                u += skip;
                if (u >= unit_hi) break;
                by = u / nbx;
                bx = u - by * nbx;
                row_b = (size_t)by * (size_t)bw;
                --u;
                continue;
            }
            --eobrun;
        } else {
            size_t bidx = row_b + (size_t)bx;
            int16_t *blk = ac_arr + bidx * 64;
            uint64_t nz = nz_arr[bidx];
            for (int k = Ss; k <= Se;) {
                if (bitcnt < 16) PROG_REFILL_NOW();
                unsigned peek = (unsigned)(bitbuf >> (64 - HUFF_FAST_BITS));
                int32_t ae = hac->fast_ac[peek];
                if (ae) {
                    int tag = (ae >> 8) & 3;
                    int len = ae & 15;
                    bitbuf <<= len;
                    bitcnt -= len;
                    if (tag == 2) {
                        k += (ae >> 4) & 15;
                        if (k > Se) return false;
                        int16_t nv = (int16_t)((unsigned)(ae >> 16) << Al);
                        blk[k] = nv;
                        if (nv) nz |= UINT64_C(1) << k;
                        else nz &= ~(UINT64_C(1) << k);
                        ++k;
                        continue;
                    }
                    if (tag == 3) {
                        k += 16;
                        continue;
                    }
                    if (tag == 1) {
                        int r = (hac->fast_raw[peek] >> 12) & 15;
                        if (r) {
                            if (bitcnt < r) PROG_REFILL_NOW();
                            int ex = (int)(bitbuf >> (64 - r));
                            bitbuf <<= r;
                            bitcnt -= r;
                            eobrun = (1 << r) + ex - 1;
                        } else {
                            eobrun = 0;
                        }
                        break;
                    }
                    int sym = (ae >> 16) & 0xFF;
                    int r = sym >> 4, s = sym & 15;
                    k += r;
                    if (k > Se) return false;
                    if (bitcnt < s) PROG_REFILL_NOW();
                    int v = (int)(bitbuf >> (64 - s));
                    bitbuf <<= s;
                    bitcnt -= s;
                    int16_t nv = (int16_t)((unsigned)jbits_extend(v, s) << Al);
                    blk[k] = nv;
                    if (nv) nz |= UINT64_C(1) << k;
                    else nz &= ~(UINT64_C(1) << k);
                    ++k;
                    continue;
                }
                br.bitbuf = bitbuf;
                br.bitcnt = bitcnt;
                br.pos = (size_t)(p - br.data);
                int rs = jbits_huff_slow(&br, hac);
                if (rs < 0) return false;
                int r = rs >> 4, s = rs & 15;
                if (s == 0) {
                    if (r == 15) {
                        bitbuf = br.bitbuf;
                        bitcnt = br.bitcnt;
                        p = br.data + br.pos;
                        k += 16;
                        continue;
                    }
                    eobrun = (1 << r) + (r ? jbits_get(&br, r) : 0) - 1;
                    bitbuf = br.bitbuf;
                    bitcnt = br.bitcnt;
                    p = br.data + br.pos;
                    break;
                }
                if (s > 10) return false;
                k += r;
                if (k > Se) return false;
                int v = jbits_extend(jbits_get(&br, s), s);
                bitbuf = br.bitbuf;
                bitcnt = br.bitcnt;
                p = br.data + br.pos;
                int16_t nv = (int16_t)((unsigned)v << Al);
                blk[k] = nv;
                if (nv) nz |= UINT64_C(1) << k;
                else nz &= ~(UINT64_C(1) << k);
                ++k;
            }
            nz_arr[bidx] = nz;
        }
        if (++bx == nbx) {
            bx = 0;
            ++by;
            row_b += (size_t)bw;
        }
        if (dri && --rst_todo == 0 && u + 1 < unit_hi) {
            br.bitbuf = bitbuf;
            br.bitcnt = bitcnt;
            br.pos = (size_t)(p - br.data);
            if (!jpeg_consume_restart(&br, rst_idx++)) return false;
            bitbuf = br.bitbuf;
            bitcnt = br.bitcnt;
            p = br.data + br.pos;
            eobrun = 0;
            rst_todo = dri;
        }
    }
    br.bitbuf = bitbuf;
    br.bitcnt = bitcnt;
    br.pos = (size_t)(p - br.data);
    return prog_finish_range(raw, sc, &br, is_last, rst_base, expect_end);
}

#define PROG_REFINE_NZ(kk_)                                                                  \
    do {                                                                                     \
        if (bitcnt == 0) PROG_REFILL_NOW();                                                  \
        int16_t v_ = blk[(kk_)];                                                             \
        uint32_t mask_ = -(uint32_t)(bitbuf >> 63);                                          \
        int16_t nv_ = (int16_t)((uint32_t)(int)v_ + ((uint32_t)(v_ > 0 ? p1 : m1) & mask_)); \
        blk[(kk_)] = nv_;                                                                    \
        if (__builtin_expect(!nv_, 0)) nz &= ~(UINT64_C(1) << (kk_));                        \
        bitbuf <<= 1;                                                                        \
        --bitcnt;                                                                            \
    } while (0)

static bool prog_run_ac_refine_range(const JpegState *j, Bytes raw, const ProgScan *sc, const JpegHuff *hac,
                                     int16_t *ac_arr, uint64_t *nz_arr, size_t start_pos, size_t expect_end,
                                     int unit_lo, int unit_hi, int rst_base, bool is_last)
{
    int c = sc->sc[0];
    int cw_px = (j->w * j->H[c] + j->maxH - 1) / j->maxH;
    int nbx = (cw_px + 7) / 8;
    int bw = j->bw[c];
    int Ss = sc->Ss, Se = sc->Se;
    int p1 = 1 << sc->Al, m1 = -p1;
    uint64_t band_mask = (Se == 63 ? ~UINT64_C(0) : ((UINT64_C(1) << (Se + 1)) - 1u)) & (~UINT64_C(0) << Ss);

    JpegBits br;
    jbits_init(&br, raw.data, raw.len, start_pos);
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    const Byte *p = br.data + br.pos;
    const Byte *end = br.data + br.len;
    int dri = is_last && unit_lo == 0 ? sc->dri : 0;
    int eobrun = 0, rst_todo = dri, rst_idx = rst_base;

    int by = unit_lo / nbx, bx = unit_lo - by * nbx;
    size_t row_b = (size_t)by * (size_t)bw;
    for (int u = unit_lo; u < unit_hi; ++u) {
        size_t bidx = row_b + (size_t)bx;
        uint64_t nz = nz_arr[bidx];
        if (eobrun > 0) {
            uint64_t m = nz & band_mask;
            if (m) {
                int16_t *blk = ac_arr + bidx * 64;
                do {
                    int kk = __builtin_ctzll(m);
                    m &= m - 1;
                    PROG_REFINE_NZ(kk);
                } while (m);
                nz_arr[bidx] = nz;
            }
            --eobrun;
        } else {
            int16_t *blk = ac_arr + bidx * 64;
            int k = Ss;
            while (k <= Se) {
                if (bitcnt < 16) PROG_REFILL_NOW();
                int32_t re = hac->fast_raw[(unsigned)(bitbuf >> (64 - HUFF_FAST_BITS))];
                int rs;
                if (re) {
                    int len = re & 0xFF;
                    bitbuf <<= len;
                    bitcnt -= len;
                    rs = re >> 8;
                } else {
                    br.bitbuf = bitbuf;
                    br.bitcnt = bitcnt;
                    br.pos = (size_t)(p - br.data);
                    rs = jbits_huff_slow(&br, hac);
                    if (rs < 0) return false;
                    bitbuf = br.bitbuf;
                    bitcnt = br.bitcnt;
                    p = br.data + br.pos;
                }
                int r = rs >> 4, s = rs & 15;
                int val = 0;
                if (s == 0) {
                    if (r < 15) {
                        if (r) {
                            if (bitcnt < r) PROG_REFILL_NOW();
                            eobrun = (1 << r) + (int)(bitbuf >> (64 - r));
                            bitbuf <<= r;
                            bitcnt -= r;
                        } else {
                            eobrun = 1;
                        }
                        uint64_t m = nz & band_mask & (~UINT64_C(0) << k);
                        while (m) {
                            int kk = __builtin_ctzll(m);
                            m &= m - 1;
                            PROG_REFINE_NZ(kk);
                        }
                        --eobrun;
                        break;
                    }
                } else if (s == 1) {
                    if (bitcnt == 0) PROG_REFILL_NOW();
                    val = (bitbuf >> 63) ? p1 : m1;
                    bitbuf <<= 1;
                    --bitcnt;
                } else {
                    return false;
                }
                if (r > 0 && k + r <= Se && ((nz >> k) & ((UINT64_C(1) << (r + 1)) - 1u)) == 0) {
                    k += r;
                } else {
                    for (int z = r; k <= Se; --z) {
                        int run1 = __builtin_ctzll(~(nz >> k));
                        int k_end = k + run1;
                        if (k_end > Se + 1) k_end = Se + 1;
                        for (int kk = k; kk < k_end; ++kk) PROG_REFINE_NZ(kk);
                        k = k_end;
                        if (k > Se || z == 0) break;
                        ++k;
                    }
                }
                if (s == 1) {
                    if (k > Se) return false;
                    blk[k] = (int16_t)val;
                    nz |= UINT64_C(1) << k;
                }
                ++k;
            }
            nz_arr[bidx] = nz;
        }
        if (++bx == nbx) {
            bx = 0;
            ++by;
            row_b += (size_t)bw;
        }
        if (dri && --rst_todo == 0 && u + 1 < unit_hi) {
            br.bitbuf = bitbuf;
            br.bitcnt = bitcnt;
            br.pos = (size_t)(p - br.data);
            if (!jpeg_consume_restart(&br, rst_idx++)) return false;
            bitbuf = br.bitbuf;
            bitcnt = br.bitcnt;
            p = br.data + br.pos;
            eobrun = 0;
            rst_todo = dri;
        }
    }
    br.bitbuf = bitbuf;
    br.bitcnt = bitcnt;
    br.pos = (size_t)(p - br.data);
    return prog_finish_range(raw, sc, &br, is_last, rst_base, expect_end);
}
#undef PROG_REFINE_NZ
#undef PROG_REFILL_NOW

static int prog_scan_units(const JpegState *j, const ProgScan *sc)
{
    if (sc->ns > 1) return j->mcus_x * j->mcus_y;
    int c = sc->sc[0];
    int cw_px = (j->w * j->H[c] + j->maxH - 1) / j->maxH;
    int ch_px = (j->h * j->V[c] + j->maxV - 1) / j->maxV;
    return ((cw_px + 7) / 8) * ((ch_px + 7) / 8);
}

typedef struct {
    const JpegState *j;
    Bytes raw;
    const ProgScan *sc;
    const JpegHuff *hpool;
    int16_t **dc;
    int16_t *ac;
    uint64_t *nz;
    const size_t *offsets;
    int n_iv, total;
} ProgRstJob;

static bool prog_rst_worker(void *arg, int iv, int slot)
{
    (void)slot;
    const ProgRstJob *rj = arg;
    const ProgScan *sc = rj->sc;
    int lo = iv * sc->dri;
    int hi = lo + sc->dri;
    if (hi > rj->total) hi = rj->total;
    bool is_last = (iv == rj->n_iv - 1);
    size_t start_pos = rj->offsets[iv];
    size_t expect_end = is_last ? sc->next_pos : rj->offsets[iv + 1];
    if (sc->Ss == 0)
        return prog_run_dc_range(rj->j, rj->raw, sc, rj->hpool, rj->dc, start_pos, expect_end, lo, hi, iv, is_last);
    const JpegHuff *hac = &rj->hpool[sc->ac_idx[0]];
    return sc->Ah == 0 ? prog_run_ac_first_range(rj->j, rj->raw, sc, hac, rj->ac, rj->nz, start_pos, expect_end, lo, hi,
                                                 iv, is_last)
                       : prog_run_ac_refine_range(rj->j, rj->raw, sc, hac, rj->ac, rj->nz, start_pos, expect_end, lo,
                                                  hi, iv, is_last);
}

static bool prog_run_scan_one(const JpegState *j, Bytes raw, const ProgScan *sc, const JpegHuff *hpool, int16_t *dc[4],
                              int16_t *ac[4], uint64_t *nz_use, Pool *rst_pool)
{
    int total = prog_scan_units(j, sc);
    if (rst_pool && sc->dri > 0 && sc->next_pos > sc->data_pos && sc->next_pos - sc->data_pos >= CODEC_JPEG_PAR_MIN) {
        int n_iv = (total + sc->dri - 1) / sc->dri;
        if (n_iv >= 2 && n_iv <= 65536) {
            size_t *offsets = mem_new((size_t)n_iv, sizeof *offsets);
            if (offsets) {
                offsets[0] = sc->data_pos;
                int found = 1;
                bool clean = true;
                size_t q = sc->data_pos;
                while (q < sc->next_pos) {
                    const Byte *ff = memchr(raw.data + q, 0xFF, sc->next_pos - q);
                    if (!ff) break;
                    q = (size_t)(ff - raw.data) + 1;
                    while (q < sc->next_pos && raw.data[q] == 0xFF) ++q;
                    if (q >= sc->next_pos) break;
                    Byte m = raw.data[q++];
                    if (m == 0x00) continue;
                    if (m >= 0xD0 && m <= 0xD7) {
                        if (found >= n_iv || m != (Byte)(0xD0 + ((found - 1) & 7))) {
                            clean = false;
                            break;
                        }
                        offsets[found++] = q;
                        continue;
                    }
                    clean = false;
                    break;
                }
                if (clean && found == n_iv) {
                    ProgRstJob rj = {.j = j,
                                     .raw = raw,
                                     .sc = sc,
                                     .hpool = hpool,
                                     .dc = dc,
                                     .ac = sc->Ss > 0 ? ac[sc->sc[0]] : NULL,
                                     .nz = nz_use,
                                     .offsets = offsets,
                                     .n_iv = n_iv,
                                     .total = total};
                    bool ok = parallel(rst_pool, n_iv, prog_rst_worker, &rj);
                    mem_free(offsets);
                    return ok;
                }
                mem_free(offsets);
            }
        }
    }
    if (sc->Ss == 0) return prog_run_dc_range(j, raw, sc, hpool, dc, sc->data_pos, sc->next_pos, 0, total, 0, true);
    const JpegHuff *hac = &hpool[sc->ac_idx[0]];
    return sc->Ah == 0 ? prog_run_ac_first_range(j, raw, sc, hac, ac[sc->sc[0]], nz_use, sc->data_pos, sc->next_pos, 0,
                                                 total, 0, true)
                       : prog_run_ac_refine_range(j, raw, sc, hac, ac[sc->sc[0]], nz_use, sc->data_pos, sc->next_pos, 0,
                                                  total, 0, true);
}

typedef struct {
    const JpegState *j;
    Bytes raw;
    const ProgScan *scans;
    const JpegHuff *hpool;
    int16_t *dc[4];
    int16_t *ac[4];
    const int *scan_ids;
    const int *chain_next;
    uint64_t **nz_slot;
} ProgWaveJob;

static bool prog_wave_worker(void *arg, int idx, int slot)
{
    (void)slot;
    const ProgWaveJob *wj = arg;
    for (int sid = wj->scan_ids[idx]; sid >= 0; sid = wj->chain_next[sid]) {
        const ProgScan *sc = &wj->scans[sid];
        if (!prog_run_scan_one(wj->j, wj->raw, sc, wj->hpool, (int16_t **)wj->dc, (int16_t **)wj->ac, wj->nz_slot[idx],
                               NULL))
            return false;
    }
    return true;
}

static uint64_t prog_scan_band_mask(const ProgScan *sc)
{
    if (sc->Ss == 0) return 0;
    return (sc->Se == 63 ? ~UINT64_C(0) : ((UINT64_C(1) << (sc->Se + 1)) - 1u)) & (~UINT64_C(0) << sc->Ss);
}

static unsigned prog_scan_dc_mask(const ProgScan *sc)
{
    if (sc->Ss != 0) return 0;
    unsigned m = 0;
    for (int i = 0; i < sc->ns; ++i) m |= 1u << sc->sc[i];
    return m;
}

static bool prog_scans_conflict(const ProgScan *a, const ProgScan *b)
{
    if (a->Ss == 0 && b->Ss == 0) return (prog_scan_dc_mask(a) & prog_scan_dc_mask(b)) != 0;
    if (a->Ss > 0 && b->Ss > 0 && a->sc[0] == b->sc[0]) return (prog_scan_band_mask(a) & prog_scan_band_mask(b)) != 0;
    return false;
}

typedef struct {
    const JpegState *j;
    const JpegScaleGeom *g;
    int16_t *dc[4];
    int16_t *ac[4];
    uint64_t *nz[4];
    int transform, strips;
    Byte *out;
    JpegStripFn strip;
    void *ctx;
} ProgDrawJob;

static bool prog_draw_strip(void *arg, int i, int slot)
{
    (void)slot;
    const ProgDrawJob *pj = arg;
    const JpegState *j = pj->j;
    const JpegScaleGeom *g = pj->g;
    int span = g->my_hi - g->my_lo;
    int lo = g->my_lo + span * i / pj->strips;
    int hi = g->my_lo + span * (i + 1) / pj->strips;
    if (lo >= hi) return true;
    int first = lo - (g->need_v_up && lo > g->my_lo);
    int last = hi + (g->need_v_up && hi < g->my_hi);
    int n = g->need_v_up ? 3 : 1;
    Byte *plane[3][4] = {{0}}, *up[4] = {0}, *buf = NULL;
    bool ok = true;
    for (int c = 0; c < j->nf && ok; ++c) {
        for (int a = 0; a < n; ++a) {
            plane[a][c] = mem_new(g->pw[c], g->bs[c] * j->V[c]);
            if (!plane[a][c]) ok = false;
        }
        if (g->eff_h2[c] || g->eff_v2[c]) {
            up[c] = mem_new(g->sw + 32, 1);
            if (!up[c]) ok = false;
        }
    }
    if (ok && pj->strip) {
        buf = mem_new(g->sw, g->mcu_h * j->nf);
        if (!buf) ok = false;
    }

    int16_t blk[64] = {0};
    int emit = lo;
    for (int my = first; ok && my < last; ++my) {
        Byte **dest = plane[my % n];
        for (int c = 0; c < j->nf; ++c) {
            int hc = j->H[c], vc = j->V[c], bw = j->bw[c];
            int bs = g->bs[c], cdiv = g->comp_div[c], pwc = g->pw[c];
            const int32_t *qt = j->qt_nat[j->tq[c]];
            const int16_t *dc_c = pj->dc[c];
            const int16_t *ac_c = pj->ac[c];
            const uint64_t *nz_c = pj->nz[c];
            for (int vy = 0; vy < vc; ++vy) {
                int by = my * vc + vy;
                size_t row_b = (size_t)by * (size_t)bw;
                Byte *dst_row = dest[c] + (size_t)(vy * bs) * (size_t)pwc;
                int bx0 = g->mx_lo * hc, bx1 = g->mx_hi * hc;
                for (int bx = bx0; bx < bx1; ++bx) {
                    size_t bidx = row_b + (size_t)bx;
                    int16_t dcv = dc_c[bidx];
                    uint64_t m = nz_c[bidx];
                    if (cdiv == 2) m &= JPEG_MASK_4X4;
                    else if (cdiv == 4) m &= JPEG_MASK_2X2;
                    Byte *dst = dst_row + (size_t)(bx * bs);
                    if (!m || cdiv == 8) {
                        jpeg_idct_block_scaled(cdiv, true, &dcv, qt, dst, pwc);
                    } else {
                        const int16_t *src = ac_c + bidx * 64;
                        blk[0] = dcv;
                        uint64_t u = m;
                        do {
                            int k = __builtin_ctzll(u);
                            u &= u - 1;
                            blk[ZZ[k]] = src[k];
                        } while (u);
                        jpeg_idct_scaled_masked(cdiv, m, blk, qt, dst, pwc, true);
                    }
                }
            }
        }
        while (ok && emit < hi && (my >= emit + g->need_v_up || my == last - 1)) {
            const Byte *above[4] = {0}, *below[4] = {0};
            for (int c = 0; c < j->nf; ++c) {
                if (!g->eff_v2[c]) continue;
                above[c] = plane[(emit + 2) % 3][c] + (size_t)(g->bs[c] - 1) * g->pw[c];
                below[c] = plane[(emit + 1) % 3][c];
            }
            ok = jpeg_emit_mcu_row(j, g, emit, pj->transform, plane[emit % n], above, below, up, pj->out, pj->strip, i,
                                   pj->ctx, buf);
            ++emit;
        }
    }
    for (int c = 0; c < 4; ++c) {
        for (int a = 0; a < n; ++a) mem_free(plane[a][c]);
        mem_free(up[c]);
    }
    mem_free(buf);
    return ok;
}

static bool prog_hpool_push(JpegHuff **hpool, int *n, int *cap, const JpegHuff *src, int *out_idx)
{
    if (*n >= *cap) {
        int ncap = *cap ? *cap * 2 : 16;
        JpegHuff *np = mem_new((size_t)ncap, sizeof *np);
        if (!np) return false;
        if (*hpool) {
            memcpy(np, *hpool, (size_t)(*n) * sizeof *np);
            mem_free(*hpool);
        }
        *hpool = np;
        *cap = ncap;
    }
    (*hpool)[*n] = *src;
    *out_idx = (*n)++;
    return true;
}

static bool jpeg_decode_progressive(const JpegState *j_in, const JpegScaleGeom *g, Bytes raw, size_t first_sos_pos,
                                    int color_transform, Byte *out, JpegStripFn on_strip, JpegMergeFn on_merge,
                                    int max_slots, void *sink_ctx, Pool *pool, bool *attempted)
{
    *attempted = false;
    JpegState jp = *j_in;
    ProgScan scans[MAX_JPEG_SCANS];
    int n_scans = 0;
    JpegHuff *hpool = NULL;
    int nh = 0, hcap = 0, in_use = 0;  // tables from in_use on are not of any scan yet
    int cur_dc[4] = {-1, -1, -1, -1}, cur_ac[4] = {-1, -1, -1, -1};
    bool parse_ok = true;

    for (int t = 0; parse_ok && t < 4; ++t) {
        if (jp.dc[t].present) parse_ok = prog_hpool_push(&hpool, &nh, &hcap, &jp.dc[t], &cur_dc[t]);
        if (parse_ok && jp.ac[t].present) parse_ok = prog_hpool_push(&hpool, &nh, &hcap, &jp.ac[t], &cur_ac[t]);
    }

    size_t pos = first_sos_pos;
    while (parse_ok && pos < raw.len) {
        if (raw.data[pos] != 0xFF) {
            parse_ok = false;
            break;
        }
        while (pos < raw.len && raw.data[pos] == 0xFF) ++pos;
        if (pos >= raw.len) {
            parse_ok = false;
            break;
        }
        Byte marker = raw.data[pos++];
        if (marker == 0xD9) break;
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > raw.len) {
            parse_ok = false;
            break;
        }
        unsigned seg_len = u16be(raw.data + pos);
        if (seg_len < 2 || pos + seg_len > raw.len) {
            parse_ok = false;
            break;
        }
        const Byte *seg = raw.data + pos + 2;
        size_t slen = seg_len - 2;
        pos += seg_len;

        if (marker == 0xDB) {
            size_t p = 0;
            while (p < slen) {
                unsigned pq = seg[p] >> 4, tq = seg[p] & 15;
                ++p;
                if (tq > 3 || pq > 1) {
                    parse_ok = false;
                    break;
                }
                size_t need = pq ? 128 : 64;
                if (p + need > slen) {
                    parse_ok = false;
                    break;
                }
                for (int k = 0; k < 64; ++k) {
                    int qv = pq ? (int)u16be(seg + p + 2 * k) : (int)seg[p + k];
                    jp.qt[tq][k] = qv;
                    jp.qt_nat[tq][ZZ[k]] = (int32_t)qv;
                }
                jp.qt_ok[tq] = true;
                p += need;
            }
        } else if (marker == 0xC4) {
            size_t p = 0;
            while (p < slen) {
                if (p + 17 > slen) {
                    parse_ok = false;
                    break;
                }
                unsigned tc = seg[p] >> 4, th = seg[p] & 15;
                const Byte *bits = seg + p + 1;
                p += 17;
                int total = 0;
                for (int i = 0; i < 16; ++i) total += bits[i];
                if (tc > 1 || th > 3 || p + (size_t)total > slen) {
                    parse_ok = false;
                    break;
                }
                JpegHuff tmp;
                if (!jhuff_build(&tmp, bits, seg + p, total)) {
                    parse_ok = false;
                    break;
                }
                int *cur = tc ? &cur_ac[th] : &cur_dc[th];
                if (*cur >= in_use) hpool[*cur] = tmp;
                else if (!prog_hpool_push(&hpool, &nh, &hcap, &tmp, cur)) {
                    parse_ok = false;
                    break;
                }
                p += (size_t)total;
            }
        } else if (marker == 0xDD) {
            if (slen != 2) {
                parse_ok = false;
                break;
            }
            jp.restart_interval = (int)u16be(seg);
        } else if (marker == 0xDA) {
            if (slen < 4 || n_scans >= MAX_JPEG_SCANS) {
                parse_ok = false;
                break;
            }
            int ns = seg[0];
            if (ns < 1 || ns > jp.nf || slen != (size_t)(4 + 2 * ns)) {
                parse_ok = false;
                break;
            }
            ProgScan *sc = &scans[n_scans];
            *sc = (ProgScan){.data_pos = pos, .ns = ns, .dri = jp.restart_interval};
            for (int i = 0; i < ns; ++i) {
                int id = seg[1 + 2 * i], found = -1;
                for (int c = 0; c < jp.nf; ++c)
                    if (jp.cid[c] == id) {
                        found = c;
                        break;
                    }
                if (found < 0) {
                    parse_ok = false;
                    break;
                }
                int td = seg[2 + 2 * i] >> 4, ta = seg[2 + 2 * i] & 15;
                if (td > 3 || ta > 3) {
                    parse_ok = false;
                    break;
                }
                sc->sc[i] = found;
                sc->dc_idx[i] = cur_dc[td];
                sc->ac_idx[i] = cur_ac[ta];
            }
            if (!parse_ok) break;
            sc->Ss = seg[1 + 2 * ns];
            sc->Se = seg[2 + 2 * ns];
            sc->Ah = seg[3 + 2 * ns] >> 4;
            sc->Al = seg[3 + 2 * ns] & 15;
            if (sc->Ss > sc->Se || sc->Se > 63 || sc->Ah > 13 || sc->Al > 13) {
                parse_ok = false;
                break;
            }
            if (sc->Ss == 0 && sc->Se != 0) {
                parse_ok = false;
                break;
            }
            if (sc->Ss > 0 && ns != 1) {
                parse_ok = false;
                break;
            }
            for (int i = 0; i < ns; ++i) {
                if ((sc->Ss == 0 && sc->Ah == 0 && sc->dc_idx[i] < 0) || (sc->Se > 0 && sc->ac_idx[i] < 0)) {
                    parse_ok = false;
                    break;
                }
            }
            if (!parse_ok) break;

            // Locate next non-stuffed, non-restart marker ending this scan.
            size_t q = pos;
            size_t next_pos = raw.len;
            bool next_eoi = false;
            while (q < raw.len) {
                const Byte *ff = memchr(raw.data + q, 0xFF, raw.len - q);
                if (!ff) break;
                q = (size_t)(ff - raw.data) + 1;
                while (q < raw.len && raw.data[q] == 0xFF) ++q;
                if (q >= raw.len) break;
                Byte m = raw.data[q++];
                if (m == 0x00 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) continue;
                next_pos = q - 2;
                next_eoi = (m == 0xD9);
                break;
            }
            sc->next_pos = next_pos;
            sc->next_eoi = next_eoi;
            ++n_scans;
            in_use = nh;
            pos = next_pos;
            if (next_eoi) break;
        } else if (marker == 0xCC || (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4)) {
            parse_ok = false;
            break;
        }
    }

    if (!parse_ok || n_scans == 0) {
        mem_free(hpool);
        return false;
    }
    for (int c = 0; c < jp.nf; ++c)
        if (!jp.qt_ok[jp.tq[c]]) {
            mem_free(hpool);
            return false;
        }

    size_t total_blks = 0, comp_blks[4] = {0};
    for (int c = 0; c < jp.nf; ++c) {
        comp_blks[c] = (size_t)jp.bw[c] * (size_t)jp.bh[c];
        total_blks += comp_blks[c];
    }
    int16_t *dc_buf = mem_zero(total_blks, sizeof(int16_t));
    uint64_t *nz_buf = mem_zero(total_blks, sizeof(uint64_t));
    int16_t *ac_buf = mem_new(total_blks * 64, sizeof(int16_t));
    int16_t *dc[4] = {0}, *ac[4] = {0};
    uint64_t *nz[4] = {0};
    bool ok = dc_buf && nz_buf && ac_buf;
    if (ok) {
        size_t off = 0;
        for (int c = 0; c < jp.nf; ++c) {
            dc[c] = dc_buf + off;
            nz[c] = nz_buf + off;
            ac[c] = ac_buf + off * 64;
            off += comp_blks[c];
        }
    }

    if (ok) {
        Pool *use_pool = codec_jpeg_large(raw.len, g->sw, g->sh, jp.nf) ? pool : NULL;
        if (!use_pool || pool_threads(use_pool) < 2) {
            for (int i = 0; ok && i < n_scans; ++i) {
                uint64_t *nz_use = scans[i].Ss > 0 ? nz[scans[i].sc[0]] : NULL;
                ok = prog_run_scan_one(&jp, raw, &scans[i], hpool, dc, ac, nz_use, NULL);
            }
        } else {
            bool done_scan[MAX_JPEG_SCANS] = {0};
            int rem = n_scans;
            while (ok && rem > 0) {
                int wave[MAX_JPEG_SCANS], chain_next[MAX_JPEG_SCANS];
                uint64_t *nz_slot[MAX_JPEG_SCANS] = {0};
                bool nz_owned[MAX_JPEG_SCANS] = {0};
                int nw = 0, n_done_wave = 0;
                int comp_tail[4] = {-1, -1, -1, -1};
                for (int i = 0; i < n_scans; ++i) chain_next[i] = -1;
                for (int i = 0; i < n_scans; ++i) {
                    if (done_scan[i]) continue;
                    bool blocked = false;
                    for (int p = 0; p < i; ++p) {
                        if (!done_scan[p] && prog_scans_conflict(&scans[p], &scans[i])) {
                            blocked = true;
                            break;
                        }
                    }
                    if (blocked) continue;
                    // Chain tiny same-component disjoint bands onto the primary slot to avoid nz_tmp.
                    if (scans[i].Ss > 0 && comp_tail[scans[i].sc[0]] >= 0 &&
                        scans[i].next_pos - scans[i].data_pos < 8192) {
                        chain_next[comp_tail[scans[i].sc[0]]] = i;
                        comp_tail[scans[i].sc[0]] = i;
                        ++n_done_wave;
                        continue;
                    }
                    if (scans[i].Ss > 0 && comp_tail[scans[i].sc[0]] < 0) comp_tail[scans[i].sc[0]] = i;
                    wave[nw++] = i;
                    ++n_done_wave;
                }
                if (nw == 0) {
                    ok = false;
                    break;
                }
                if (nw == 1 && chain_next[wave[0]] < 0) {
                    const ProgScan *sc = &scans[wave[0]];
                    uint64_t *nz_use = sc->Ss > 0 ? nz[sc->sc[0]] : NULL;
                    ok = prog_run_scan_one(&jp, raw, sc, hpool, dc, ac, nz_use, use_pool);
                } else {
                    bool comp_primary_taken[4] = {0};
                    for (int k = 0; ok && k < nw; ++k) {
                        const ProgScan *sc = &scans[wave[k]];
                        if (sc->Ss == 0) continue;
                        int c = sc->sc[0];
                        if (!comp_primary_taken[c]) {
                            comp_primary_taken[c] = true;
                            nz_slot[k] = nz[c];
                        } else {
                            uint64_t *tmp = sc->Ah == 0 ? mem_zero(comp_blks[c], sizeof(uint64_t))
                                                        : mem_new(comp_blks[c], sizeof(uint64_t));
                            if (!tmp) {
                                ok = false;
                                break;
                            }
                            if (sc->Ah > 0) memcpy(tmp, nz[c], comp_blks[c] * sizeof(uint64_t));
                            nz_slot[k] = tmp;
                            nz_owned[k] = true;
                        }
                    }
                    if (ok) {
                        ProgWaveJob wj = {.j = &jp,
                                          .raw = raw,
                                          .scans = scans,
                                          .hpool = hpool,
                                          .scan_ids = wave,
                                          .chain_next = chain_next,
                                          .nz_slot = nz_slot};
                        for (int c = 0; c < jp.nf; ++c) {
                            wj.dc[c] = dc[c];
                            wj.ac[c] = ac[c];
                        }
                        ok = parallel(use_pool, nw, prog_wave_worker, &wj);
                    }
                    for (int k = 0; k < nw; ++k) {
                        if (!nz_owned[k]) continue;
                        if (ok) {
                            const ProgScan *sc = &scans[wave[k]];
                            int c = sc->sc[0];
                            uint64_t bm = prog_scan_band_mask(sc);
                            uint64_t *dst = nz[c], *src = nz_slot[k];
                            size_t nb = comp_blks[c];
                            for (size_t b = 0; b < nb; ++b) dst[b] = (dst[b] & ~bm) | (src[b] & bm);
                        }
                        mem_free(nz_slot[k]);
                    }
                }
                for (int k = 0; k < nw; ++k)
                    for (int sid = wave[k]; sid >= 0; sid = chain_next[sid]) done_scan[sid] = true;
                rem -= n_done_wave;
            }
        }
        if (ok) {
            *attempted = true;
            int span = g->my_hi - g->my_lo;
            if (span > 0) {
                int strips = 1;
                Pool *emit_pool = NULL;
                if (use_pool && pool_threads(use_pool) >= 2 && (!on_strip || (on_merge && max_slots >= 2))) {
                    emit_pool = use_pool;
                    strips = on_strip ? max_slots : pool_threads(use_pool) * 2;
                    if (on_strip && strips > pool_threads(use_pool)) strips = pool_threads(use_pool);
                    if (strips > 64) strips = 64;
                    if (strips > span) strips = span;
                }
                ProgDrawJob dj = {.j = &jp,
                                  .g = g,
                                  .transform = jpeg_do_transform(&jp, color_transform),
                                  .strips = strips,
                                  .out = out,
                                  .strip = on_strip,
                                  .ctx = sink_ctx};
                for (int c = 0; c < jp.nf; ++c) {
                    dj.dc[c] = dc[c];
                    dj.ac[c] = ac[c];
                    dj.nz[c] = nz[c];
                }
                ok = parallel(emit_pool, strips, prog_draw_strip, &dj);
                for (int i = 0; ok && on_strip && on_merge && i < strips; ++i) {
                    int my0 = g->my_lo + span * i / strips;
                    int my1 = g->my_lo + span * (i + 1) / strips;
                    int y0 = my0 * g->mcu_h, y1 = my1 * g->mcu_h;
                    if (y0 < g->clip_y0) y0 = g->clip_y0;
                    if (y1 > g->clip_y1) y1 = g->clip_y1;
                    if (y0 < y1) ok = on_merge(sink_ctx, i, y0, y1 - y0);
                }
            }
        }
    }

    mem_free(dc_buf);
    mem_free(nz_buf);
    mem_free(ac_buf);
    mem_free(hpool);
    return ok;
}

// Standard 8x8 / exact scaled block-average IDCT + fancy upsampling decoder.
static bool jpeg_decode_standard_ex(Bytes raw, int expect_w, int expect_h, int expect_n, int color_transform,
                                    const JpegStreamOpts *opts, Byte *out, JpegStripFn on_strip, JpegMergeFn on_merge,
                                    int max_slots, void *sink_ctx, Pool *pool)
{
    if (raw.len < 4 || raw.data[0] != 0xFF || raw.data[1] != 0xD8) return false;
    uint64_t npix = (uint64_t)expect_w * (uint64_t)expect_h;
    if (expect_w <= 0 || expect_h <= 0 || expect_w > 65535 || expect_h > 65535) return false;
    if (!on_strip && npix > (32u << 20)) return false;
    if (on_strip && npix > (1ULL << 30)) return false;

    JpegState j = {0};
    JpegScaleGeom g = {0};
    size_t pos = 2;
    bool ok = true;
    int scans = 0;
    bool streamed_done = false;

    while (ok && pos < raw.len) {
        size_t marker_pos = pos;
        if (raw.data[pos] != 0xFF) {
            ok = false;
            break;
        }
        while (pos < raw.len && raw.data[pos] == 0xFF) ++pos;
        if (pos >= raw.len) {
            ok = false;
            break;
        }
        Byte marker = raw.data[pos++];
        if (marker == 0xD9) break;  // EOI
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > raw.len) {
            ok = false;
            break;
        }
        unsigned seg_len = u16be(raw.data + pos);
        if (seg_len < 2 || pos + seg_len > raw.len) {
            ok = false;
            break;
        }
        const Byte *seg = raw.data + pos + 2;
        size_t slen = seg_len - 2;
        pos += seg_len;

        if (marker == 0xDB) {  // DQT
            size_t p = 0;
            while (p < slen) {
                unsigned pq = seg[p] >> 4, tq = seg[p] & 15;
                ++p;
                if (tq > 3 || pq > 1) {
                    ok = false;
                    break;
                }
                size_t need = pq ? 128 : 64;
                if (p + need > slen) {
                    ok = false;
                    break;
                }
                for (int k = 0; k < 64; ++k) {
                    int qv = pq ? (int)u16be(seg + p + 2 * k) : (int)seg[p + k];
                    j.qt[tq][k] = qv;
                    j.qt_nat[tq][ZZ[k]] = (int32_t)qv;
                }
                j.qt_ok[tq] = true;
                p += need;
            }
        } else if (marker == 0xC4) {  // DHT
            size_t p = 0;
            while (p < slen) {
                if (p + 17 > slen) {
                    ok = false;
                    break;
                }
                unsigned tc = seg[p] >> 4, th = seg[p] & 15;
                const Byte *bits = seg + p + 1;
                p += 17;
                int total = 0;
                for (int i = 0; i < 16; ++i) total += bits[i];
                if (tc > 1 || th > 3 || p + (size_t)total > slen) {
                    ok = false;
                    break;
                }
                if (!jhuff_build(tc ? &j.ac[th] : &j.dc[th], bits, seg + p, total)) {
                    ok = false;
                    break;
                }
                p += (size_t)total;
            }
        } else if (marker == 0xDD) {  // DRI
            if (slen != 2) {
                ok = false;
                break;
            }
            j.restart_interval = (int)u16be(seg);
        } else if (marker == 0xEE) {  // APP14
            if (slen >= 12 && !memcmp(seg, "Adobe", 5)) {
                j.has_adobe = true;
                j.adobe_transform = seg[11];
            }
        } else if (marker >= 0xC0 && marker <= 0xC2) {  // SOF0/1/2
            if (j.has_sof || slen < 6) {
                ok = false;
                break;
            }
            j.progressive = (marker == 0xC2);
            if (seg[0] != 8) {
                ok = false;
                break;
            }
            j.h = (int)u16be(seg + 1);
            j.w = (int)u16be(seg + 3);
            j.nf = seg[5];
            if (j.w != expect_w || j.h != expect_h || j.nf != expect_n || (j.nf != 1 && j.nf != 3 && j.nf != 4) ||
                slen != (size_t)(6 + 3 * j.nf)) {
                ok = false;
                break;
            }
            j.maxH = j.maxV = 1;
            int hv_lim = (j.nf == 1) ? 4 : 2;
            for (int c = 0; c < j.nf; ++c) {
                j.cid[c] = seg[6 + 3 * c];
                j.H[c] = seg[7 + 3 * c] >> 4;
                j.V[c] = seg[7 + 3 * c] & 15;
                j.tq[c] = seg[8 + 3 * c];
                if (j.H[c] < 1 || j.H[c] > hv_lim || j.V[c] < 1 || j.V[c] > hv_lim || j.tq[c] > 3) {
                    ok = false;
                    break;
                }
                if (j.H[c] > j.maxH) j.maxH = j.H[c];
                if (j.V[c] > j.maxV) j.maxV = j.V[c];
            }
            if (!ok) break;
            if (j.nf == 1) {
                j.H[0] = 1;
                j.V[0] = 1;
                j.maxH = 1;
                j.maxV = 1;
            }
            int mcu_w = 8 * j.maxH, mcu_h = 8 * j.maxV;
            j.mcus_x = (j.w + mcu_w - 1) / mcu_w;
            j.mcus_y = (j.h + mcu_h - 1) / mcu_h;
            uint64_t total_blocks = 0;
            for (int c = 0; c < j.nf; ++c) {
                j.bw[c] = j.mcus_x * j.H[c];
                j.bh[c] = j.mcus_y * j.V[c];
                total_blocks += (uint64_t)j.bw[c] * (uint64_t)j.bh[c];
            }
            // Bound image dimensions against stream size: every 8x8 DC block
            // requires >= 1 bit, and progressive coefficient planes <= 128 MiB.
            if (total_blocks > (uint64_t)raw.len * 8u + 1024u) {
                ok = false;
                break;
            }
            if (j.progressive && total_blocks > (1u << 20)) {
                ok = false;
                break;
            }
            jpeg_scale_geom_init(&j, opts, &g);
            j.has_sof = true;
        } else if (marker == 0xDA) {  // SOS
            if (!j.has_sof || slen < 4 || scans >= MAX_JPEG_SCANS) {
                ok = false;
                break;
            }
            if (j.progressive && scans == 0) {
                bool attempted = false;
                bool pok = jpeg_decode_progressive(&j, &g, raw, marker_pos, color_transform, out, on_strip, on_merge,
                                                   on_strip ? max_slots : CODEC_JPEG_MAX_SLOTS, sink_ctx, pool,
                                                   &attempted);
                if (attempted) {
                    ok = pok;
                    if (ok) {
                        ++scans;
                        streamed_done = true;
                    }
                    break;
                }
            }
            int ns = seg[0];
            if (ns < 1 || ns > j.nf || slen != (size_t)(4 + 2 * ns)) {
                ok = false;
                break;
            }
            int sc[4], td[4], ta[4];
            for (int i = 0; i < ns; ++i) {
                int id = seg[1 + 2 * i];
                int found = -1;
                for (int c = 0; c < j.nf; ++c)
                    if (j.cid[c] == id) {
                        found = c;
                        break;
                    }
                if (found < 0) {
                    ok = false;
                    break;
                }
                sc[i] = found;
                td[i] = seg[2 + 2 * i] >> 4;
                ta[i] = seg[2 + 2 * i] & 15;
                if (td[i] > 3 || ta[i] > 3) {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
            int Ss = seg[1 + 2 * ns], Se = seg[2 + 2 * ns];
            int Ah = seg[3 + 2 * ns] >> 4, Al = seg[3 + 2 * ns] & 15;
            if (Ss > Se || Se > 63 || Ah > 13 || Al > 13) {
                ok = false;
                break;
            }
            if (!j.progressive && (Ss != 0 || Se != 63 || Ah != 0 || Al != 0)) {
                ok = false;
                break;
            }
            if (j.progressive && Ss == 0 && Se != 0) {
                ok = false;
                break;
            }
            if (j.progressive && Ss > 0 && ns != 1) {
                ok = false;
                break;
            }
            for (int i = 0; i < ns; ++i) {
                if ((Ss == 0 && Ah == 0 && !j.dc[td[i]].present) || (Se > 0 && !j.ac[ta[i]].present)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;

            // Fast streaming/parallel paths for single-scan baseline JPEGs
            if (!j.progressive && ns == j.nf && scans == 0) {
                bool dup = false;
                for (int i = 0; i < ns; ++i)
                    for (int k = i + 1; k < ns; ++k)
                        if (sc[i] == sc[k]) dup = true;
                for (int c = 0; c < j.nf; ++c)
                    if (!j.qt_ok[j.tq[c]]) dup = true;
                if (!dup) {
                    if (opts && opts->begun) *opts->begun = true;
                    bool large = codec_jpeg_large(raw.len - pos, g.sw, g.sh, j.nf);
                    bool use_mt = pool && pool_threads(pool) >= 2 && (!on_strip || max_slots >= 2);
                    if (large && use_mt && j.restart_interval > 0) {
                        bool attempted = false;
                        bool rok = jpeg_try_parallel_rst(
                            &j, &g, raw, pos, sc, td, ta, ns, color_transform, out, on_strip, on_merge,
                            on_strip ? max_slots : CODEC_JPEG_MAX_SLOTS, sink_ctx, pool, &attempted);
                        if (attempted) {
                            ok = rok;
                            if (ok) {
                                ++scans;
                                streamed_done = true;
                            }
                            break;
                        }
                    }
                    if (large && use_mt && j.restart_interval == 0) {
                        bool attempted = false;
                        bool rok = jpeg_parallel_scan(&j, &g, raw, pos, sc, td, ta, ns, color_transform, out, on_strip,
                                                      on_merge, on_strip ? max_slots : CODEC_JPEG_MAX_SLOTS, sink_ctx,
                                                      pool, &attempted);
                        if (attempted) {
                            ok = rok;
                            if (ok) {
                                ++scans;
                                streamed_done = true;
                            }
                            break;
                        }
                    }
                    if (large && use_mt && j.restart_interval == 0 && g.scale_div == 1 && g.my_hi - g.my_lo >= 16 &&
                        begin_stream(pool)) {
                        ok = jpeg_decode_pipelined(&j, &g, raw, pos, sc, td, ta, ns, color_transform, out, on_strip,
                                                   on_merge, on_strip ? max_slots : CODEC_JPEG_MAX_SLOTS, sink_ctx,
                                                   pool);
                        bool fok = finish_stream(pool);
                        ok = ok && fok;
                        if (ok) {
                            ++scans;
                            streamed_done = true;
                        }
                        break;
                    }

                    // Single-threaded L2-resident MCU-row strip streaming
                    Byte *strip_p[2][4] = {{0}};
                    Byte *prev_last[4] = {0};
                    Byte *up_buf[4] = {0};
                    Byte *emit_buf = NULL;
                    for (int c = 0; ok && c < j.nf; ++c) {
                        size_t pbytes = (size_t)g.pw[c] * (size_t)(g.bs[c] * j.V[c]);
                        strip_p[0][c] = mem_new(pbytes, 1);
                        if (g.need_v_up) {
                            strip_p[1][c] = mem_new(pbytes, 1);
                            prev_last[c] = mem_new((size_t)g.pw[c], 1);
                        }
                        if (g.eff_h2[c] || g.eff_v2[c]) up_buf[c] = mem_new((size_t)g.sw + 32, 1);
                        if (!strip_p[0][c] || (g.need_v_up && (!strip_p[1][c] || !prev_last[c])) ||
                            ((g.eff_h2[c] || g.eff_v2[c]) && !up_buf[c]))
                            ok = false;
                    }
                    if (ok && on_strip) {
                        emit_buf = mem_new((size_t)g.mcu_h * (size_t)g.sw * (size_t)j.nf, 1);
                        if (!emit_buf) ok = false;
                    }
                    int do_transform = jpeg_do_transform(&j, color_transform);
                    JpegBits br;
                    jbits_init(&br, raw.data, raw.len, pos);
                    int dc_pred[4] = {0};
                    int rst_todo = j.restart_interval, rst_idx = 0;
                    int total_mcus = j.mcus_x * j.mcus_y, done = 0;
                    int16_t blk[65] = {0};
                    int vis_count = 0;

                    McuBlockPlan plan[16];
                    int32_t dc_comb_tbl[4][HUFF_FAST_SIZE];
                    uint16_t skip_tbl[4][HUFF_FAST_SIZE];
                    int n_plan = 0;
                    bool can_fast_row =
                        jpeg_build_mcu_plan(&j, &g, sc, td, ta, ns, dc_comb_tbl, skip_tbl, false, plan, &n_plan);

                    for (int my = 0; ok && my < j.mcus_y; ++my) {
                        bool vis_y = (my >= g.my_lo && my < g.my_hi);
                        int cur = g.need_v_up ? (vis_count & 1) : 0;
                        int prv = cur ^ 1;
                        if (can_fast_row) {
                            int mx = 0;
                            while (ok && mx < j.mcus_x) {
                                int step = j.mcus_x - mx;
                                if (j.restart_interval && step > rst_todo) step = rst_todo;
                                int mx_end = mx + step;
                                if (!vis_y) {
                                    ok = jpeg_huff_skip_mcu_span(&j, sc, td, ta, ns, step, &br, dc_pred);
                                } else {
                                    int c0 = mx < g.mx_lo ? (mx_end < g.mx_lo ? mx_end : g.mx_lo) : mx;
                                    int c1 = c0 < g.mx_hi ? (mx_end < g.mx_hi ? mx_end : g.mx_hi) : c0;
                                    if (c0 > mx)
                                        ok = jpeg_huff_skip_mcu_span(&j, sc, td, ta, ns, c0 - mx, &br, dc_pred);
                                    if (ok && c1 > c0)
                                        ok = jpeg_seq_mcu_span_fast(plan, n_plan, c0, c1, strip_p[cur], &br, dc_pred,
                                                                    blk);
                                    if (ok && mx_end > c1)
                                        ok = jpeg_huff_skip_mcu_span(&j, sc, td, ta, ns, mx_end - c1, &br, dc_pred);
                                }
                                mx = mx_end;
                                done += step;
                                if (ok && j.restart_interval) {
                                    rst_todo -= step;
                                    if (rst_todo == 0 && done < total_mcus) {
                                        ok = jpeg_consume_restart(&br, rst_idx++);
                                        memset(dc_pred, 0, sizeof dc_pred);
                                        rst_todo = j.restart_interval;
                                    }
                                }
                            }
                        } else {
                            for (int mx = 0; ok && mx < j.mcus_x; ++mx) {
                                bool vis = vis_y && (mx >= g.mx_lo && mx < g.mx_hi);
                                for (int i = 0; ok && i < ns; ++i) {
                                    int c = sc[i];
                                    int32_t *qt = j.qt_nat[j.tq[c]];
                                    int bs = g.bs[c], cdiv = g.comp_div[c], pwc = g.pw[c];
                                    for (int vy = 0; ok && vy < j.V[c]; ++vy) {
                                        for (int vx = 0; ok && vx < j.H[c]; ++vx) {
                                            if (!vis || cdiv == 8) {
                                                int16_t dc_val = 0;
                                                ok = jpeg_decode_block_skip_ac(&br, &j.dc[td[i]], &j.ac[ta[i]],
                                                                               &dc_pred[c], vis ? &dc_val : NULL);
                                                if (ok && vis) {
                                                    Byte *dst = strip_p[cur][c] + (size_t)(vy * bs) * (size_t)pwc +
                                                                (size_t)((mx * j.H[c] + vx) * bs);
                                                    idct_1x1_dc(dc_val, qt[0], dst);
                                                }
                                            } else {
                                                bool dc_only = false;
                                                ok = jpeg_decode_block_seq_nat(&br, &j.dc[td[i]], &j.ac[ta[i]],
                                                                               &dc_pred[c], blk, &dc_only);
                                                if (!ok) break;
                                                Byte *dst = strip_p[cur][c] + (size_t)(vy * bs) * (size_t)pwc +
                                                            (size_t)((mx * j.H[c] + vx) * bs);
                                                jpeg_idct_block_scaled(cdiv, dc_only, blk, qt, dst, pwc);
                                                if (!dc_only) memset(blk, 0, sizeof blk);
                                            }
                                        }
                                    }
                                }
                                ++done;
                                if (ok && j.restart_interval && --rst_todo == 0 && done < total_mcus) {
                                    ok = jpeg_consume_restart(&br, rst_idx++);
                                    memset(dc_pred, 0, sizeof dc_pred);
                                    rst_todo = j.restart_interval;
                                }
                            }
                        }
                        if (!ok || !vis_y) continue;
                        if (!g.need_v_up) {
                            const Byte *null4[4] = {0};
                            ok = jpeg_emit_mcu_row(&j, &g, my, do_transform, strip_p[cur], null4, null4, up_buf, out,
                                                   on_strip, 0, sink_ctx, emit_buf);
                            if (ok && on_merge) {
                                int y0 = my * g.mcu_h, y1 = y0 + g.mcu_h;
                                if (y0 < g.clip_y0) y0 = g.clip_y0;
                                if (y1 > g.clip_y1) y1 = g.clip_y1;
                                if (y1 > y0) ok = on_merge(sink_ctx, 0, y0, y1 - y0);
                            }
                        } else if (vis_count > 0) {
                            const Byte *above4[4], *below4[4];
                            for (int c = 0; c < j.nf; ++c) {
                                above4[c] = prev_last[c];
                                below4[c] = strip_p[cur][c];
                            }
                            ok = jpeg_emit_mcu_row(&j, &g, my - 1, do_transform, strip_p[prv], above4, below4, up_buf,
                                                   out, on_strip, 0, sink_ctx, emit_buf);
                            if (ok && on_merge) {
                                int y0 = (my - 1) * g.mcu_h, y1 = y0 + g.mcu_h;
                                if (y0 < g.clip_y0) y0 = g.clip_y0;
                                if (y1 > g.clip_y1) y1 = g.clip_y1;
                                if (y1 > y0) ok = on_merge(sink_ctx, 0, y0, y1 - y0);
                            }
                            for (int c = 0; c < j.nf; ++c)
                                if (g.eff_v2[c])
                                    memcpy(prev_last[c], strip_p[prv][c] + (size_t)(g.bs[c] - 1) * (size_t)g.pw[c],
                                           (size_t)g.pw[c]);
                        }
                        ++vis_count;
                    }
                    if (ok && g.need_v_up && vis_count > 0) {
                        int last_my = g.my_hi - 1;
                        int last = (vis_count - 1) & 1;
                        const Byte *above4[4], *below4[4];
                        for (int c = 0; c < j.nf; ++c) {
                            above4[c] = prev_last[c];
                            below4[c] = strip_p[last][c] + (size_t)(g.bs[c] - 1) * (size_t)g.pw[c];
                        }
                        ok = jpeg_emit_mcu_row(&j, &g, last_my, do_transform, strip_p[last], above4, below4, up_buf,
                                               out, on_strip, 0, sink_ctx, emit_buf);
                        if (ok && on_merge) {
                            int y0 = last_my * g.mcu_h, y1 = y0 + g.mcu_h;
                            if (y0 < g.clip_y0) y0 = g.clip_y0;
                            if (y1 > g.clip_y1) y1 = g.clip_y1;
                            if (y1 > y0) ok = on_merge(sink_ctx, 0, y0, y1 - y0);
                        }
                    }
                    for (int c = 0; c < 4; ++c) {
                        mem_free(strip_p[0][c]);
                        mem_free(strip_p[1][c]);
                        mem_free(prev_last[c]);
                        mem_free(up_buf[c]);
                    }
                    mem_free(emit_buf);
                    if (!ok) break;
                    ++scans;
                    streamed_done = true;
                    break;
                }
            }

            // Lazy allocate full coefficient planes for progressive or multi-scan JPEGs
            // Bounded to <= 128 MiB total coefficient storage
            {
                uint64_t coeff_blks = 0;
                for (int c = 0; c < j.nf; ++c) coeff_blks += (uint64_t)j.bw[c] * (uint64_t)j.bh[c];
                if (coeff_blks > (1u << 20)) {
                    ok = false;
                    break;
                }
            }
            for (int c = 0; ok && c < j.nf; ++c) {
                if (!j.coeffs[c]) {
                    j.coeffs[c] = mem_zero((size_t)j.bw[c] * (size_t)j.bh[c] * 64, sizeof(int16_t));
                    if (!j.coeffs[c]) ok = false;
                }
            }
            if (!ok) break;

            JpegBits br;
            jbits_init(&br, raw.data, raw.len, pos);
            int dc_pred[4] = {0};
            int eobrun = 0;
            int rst_todo = j.restart_interval;
            int rst_idx = 0;

            if (ns == 1) {
                int c = sc[0];
                int cw_px = (j.w * j.H[c] + j.maxH - 1) / j.maxH;
                int ch_px = (j.h * j.V[c] + j.maxV - 1) / j.maxV;
                int nbx = (cw_px + 7) / 8, nby = (ch_px + 7) / 8;
                int total_blks = nbx * nby, done = 0;
                for (int by = 0; ok && by < nby; ++by) {
                    for (int bx = 0; ok && bx < nbx; ++bx) {
                        int16_t *blk = j.coeffs[c] + ((size_t)by * (size_t)j.bw[c] + (size_t)bx) * 64;
                        ok = j.progressive
                                 ? jpeg_decode_block_prog(&br, &j.dc[td[0]], &j.ac[ta[0]], &dc_pred[c], &eobrun, Ss, Se,
                                                          Ah, Al, blk)
                                 : jpeg_decode_block_seq_nat(&br, &j.dc[td[0]], &j.ac[ta[0]], &dc_pred[c], blk, NULL);
                        ++done;
                        if (ok && j.restart_interval && --rst_todo == 0 && done < total_blks) {
                            ok = jpeg_consume_restart(&br, rst_idx++);
                            dc_pred[c] = 0;
                            eobrun = 0;
                            rst_todo = j.restart_interval;
                        }
                    }
                }
            } else {
                int total_mcus = j.mcus_x * j.mcus_y, done = 0;
                for (int my = 0; ok && my < j.mcus_y; ++my) {
                    for (int mx = 0; ok && mx < j.mcus_x; ++mx) {
                        for (int i = 0; ok && i < ns; ++i) {
                            int c = sc[i];
                            for (int vy = 0; ok && vy < j.V[c]; ++vy) {
                                for (int vx = 0; ok && vx < j.H[c]; ++vx) {
                                    int bx = mx * j.H[c] + vx, by = my * j.V[c] + vy;
                                    int16_t *blk = j.coeffs[c] + ((size_t)by * (size_t)j.bw[c] + (size_t)bx) * 64;
                                    ok = j.progressive
                                             ? jpeg_decode_block_prog(&br, &j.dc[td[i]], &j.ac[ta[i]], &dc_pred[c],
                                                                      &eobrun, Ss, Se, Ah, Al, blk)
                                             : jpeg_decode_block_seq_nat(&br, &j.dc[td[i]], &j.ac[ta[i]], &dc_pred[c],
                                                                         blk, NULL);
                                }
                            }
                        }
                        ++done;
                        if (ok && j.restart_interval && --rst_todo == 0 && done < total_mcus) {
                            ok = jpeg_consume_restart(&br, rst_idx++);
                            memset(dc_pred, 0, sizeof dc_pred);
                            eobrun = 0;
                            rst_todo = j.restart_interval;
                        }
                    }
                }
            }
            if (!ok) break;
            ++scans;
            if (br.hit_marker) {
                if (br.marker == 0xD9) break;
                if (br.pos < 2) {
                    ok = false;
                    break;
                }
                pos = br.pos - 2;
                while (pos > 0 && raw.data[pos] != 0xFF) --pos;
            } else {
                pos = br.pos;
                while (pos < raw.len && raw.data[pos] != 0xFF) ++pos;
            }
        } else if (marker == 0xCC || (marker >= 0xC3 && marker <= 0xCF && marker != 0xC4)) {
            ok = false;
            break;
        }
    }

    if (!ok || !j.has_sof || scans == 0) {
        jpeg_free(&j);
        return false;
    }
    if (streamed_done) {
        jpeg_free(&j);
        return true;
    }

    for (int c = 0; c < j.nf; ++c)
        if (!j.qt_ok[j.tq[c]]) {
            jpeg_free(&j);
            return false;
        }

    // Progressive / multi-scan: parallel scaled IDCT per component + parallel emit
    Pool *use_pool = codec_jpeg_large(raw.len, g.sw, g.sh, j.nf) ? pool : NULL;
    Byte *planes[4] = {0};
    for (int c = 0; ok && c < j.nf; ++c) {
        size_t ph = (size_t)j.bh[c] * (size_t)g.bs[c];
        planes[c] = mem_new((size_t)g.pw[c] * ph, 1);
        if (!planes[c]) {
            ok = false;
            break;
        }
        ProgIdctJob ij = {.j = &j, .g = &g, .comp = c, .plane = planes[c]};
        ok = parallel(use_pool, j.bh[c], prog_idct_block_row, &ij);
    }

    if (ok) {
        ok = jpeg_emit_planes(&j, &g, planes, jpeg_do_transform(&j, color_transform), out, on_strip, on_merge,
                              max_slots, sink_ctx, use_pool);
    }

    for (int c = 0; c < 4; ++c) mem_free(planes[c]);
    jpeg_free(&j);
    return ok;
}

static bool jpeg_decode_standard(Bytes raw, int expect_w, int expect_h, int expect_n, int color_transform, Byte *out)
{
    return jpeg_decode_standard_ex(raw, expect_w, expect_h, expect_n, color_transform, NULL, out, NULL, NULL, 0, NULL,
                                   NULL);
}

// =========================================================================
// 3. MuPDF Fitz Codec Helpers (DCT fallback, CCITT Fax, JPX)
// =========================================================================

typedef struct {
    bool jpeg;
    int transform, k, eol, align, cols, rows, end, black;
} CodecOpts;

// Reuse one private Fitz codec context (reset on exception, cleaned at exit)
// and a strictly bounded document-local LRU cache of decoded images (16 MiB).
enum { DEC_CACHE_SLOTS = 16, DEC_CACHE_MAX_ENTRY = 2u << 20, DEC_CACHE_MAX_TOTAL = 16u << 20 };

typedef struct {
    int obj_id, obj_gen;
    const Byte *dict_ptr;
    size_t dict_len, bytes;
    uint64_t dict_hash, stamp;
    DecodedImage img;
    DecodedMask mask;
    bool used;
} DecCacheEntry;

typedef struct {
    int kind;  // 0=identity, 1=gamma, 2=lut, 3=para
    int para_type;
    double params[7];
    uint16_t *lut;
    int count;
} IccCurve;

struct IccNative {
    int refs;
    int n;  // 1 (Gray) or 3 (RGB)
    bool is_identity_mat;
    bool is_srgb_identity;
    double mat[9];  // D50 PCS -> linear sRGB combined with [rXYZ gXYZ bXYZ]
    float mat_f[9];
    IccCurve trc[3];  // trc[0] for Gray; trc[0..2] for RGB
    float trc8[3][256];
    uint16_t lut8[3][256];  // Gray: lut8[0]; RGB identity-matrix: lut8[0..2]
    Byte lut8_u8[3][256];
};

enum { ICC_CACHE_SLOTS = 32, ICC_CACHE_MAX_ENTRY = 256u << 10, ICC_CACHE_MAX_TOTAL = 4u << 20, FITZ_ICC_SLOTS = 16 };

typedef struct {
    bool used;
    bool parsed_native;  // true if native!=NULL; false means negative (not Matrix-TRC)
    int n;
    uint64_t hash, stamp;
    size_t len;
    Byte *bytes;
    IccNative *native;
} IccCacheEntry;

typedef struct {
    bool used;
    int n;
    uint64_t hash, stamp;
    size_t len;
    Byte *bytes;
    fz_colorspace *cs;
} FitzIccEntry;

static pthread_mutex_t codec_lock = PTHREAD_MUTEX_INITIALIZER;
static fz_alloc_context codec_alloc;
static fz_context *codec_ctx;
static bool codec_atexit;
#ifndef EMIPDF_NO_CACHE
static const File *dec_cache_file;
static DecCacheEntry dec_cache[DEC_CACHE_SLOTS];
static size_t dec_cache_bytes;
static uint64_t dec_cache_clock;
static IccCacheEntry icc_cache[ICC_CACHE_SLOTS];
static size_t icc_cache_bytes;
static uint64_t icc_cache_clock;
static FitzIccEntry fitz_icc_cache[FITZ_ICC_SLOTS];
static uint64_t fitz_icc_clock;

static void dec_entry_free(DecCacheEntry *e)
{
    free(e->img.rgb);
    free(e->img.rgb8);
    free(e->img.alpha);
    free(e->img.bits);
    free(e->mask.alpha);
    free(e->mask.bits);
    *e = (DecCacheEntry){0};
}
#endif

static void icc_native_free(IccNative *nat)
{
    if (!nat) return;
    for (int c = 0; c < 3; ++c) free(nat->trc[c].lut);
    free(nat);
}

static void icc_native_drop_locked(IccNative *nat)
{
    if (nat && --nat->refs <= 0) icc_native_free(nat);
}

static void icc_native_drop(IccNative *nat)
{
    if (!nat) return;
    pthread_mutex_lock(&codec_lock);
    icc_native_drop_locked(nat);
    pthread_mutex_unlock(&codec_lock);
}

static void fitz_icc_clear_locked(void)
{
#ifndef EMIPDF_NO_CACHE
    for (int i = 0; i < FITZ_ICC_SLOTS; ++i) {
        if (fitz_icc_cache[i].used) {
            if (codec_ctx && fitz_icc_cache[i].cs) fz_drop_colorspace(codec_ctx, fitz_icc_cache[i].cs);
            free(fitz_icc_cache[i].bytes);
            fitz_icc_cache[i] = (FitzIccEntry){0};
        }
    }
#endif
}

static void codec_ctx_reset_locked(void)
{
    fitz_icc_clear_locked();
    if (codec_ctx) {
        fz_drop_context(codec_ctx);
        codec_ctx = NULL;
    }
}

static void dec_cache_clear_locked(void)
{
#ifndef EMIPDF_NO_CACHE
    for (int i = 0; i < DEC_CACHE_SLOTS; ++i)
        if (dec_cache[i].used) dec_entry_free(&dec_cache[i]);
    dec_cache_bytes = 0;
    dec_cache_file = NULL;
#endif
}

void codec_forget(const File *file)
{
#ifndef EMIPDF_NO_CACHE
    pthread_mutex_lock(&codec_lock);
    if (file && dec_cache_file == file) dec_cache_clear_locked();
    pthread_mutex_unlock(&codec_lock);
#else
    (void)file;
#endif
}

static void codec_shutdown(void)
{
    pthread_mutex_lock(&codec_lock);
    dec_cache_clear_locked();
#ifndef EMIPDF_NO_CACHE
    for (int i = 0; i < ICC_CACHE_SLOTS; ++i) {
        if (icc_cache[i].used) {
            icc_native_drop_locked(icc_cache[i].native);
            free(icc_cache[i].bytes);
            icc_cache[i] = (IccCacheEntry){0};
        }
    }
    icc_cache_bytes = 0;
#endif
    codec_ctx_reset_locked();
    pthread_mutex_unlock(&codec_lock);
}

static fz_context *codec_ctx_ensure_locked(void)
{
    if (!codec_ctx) {
        codec_ctx = native_fitz(&codec_alloc);
        if (codec_ctx && !codec_atexit) {
            atexit(codec_shutdown);
            codec_atexit = true;
        }
    }
    return codec_ctx;
}

#ifndef EMIPDF_NO_CACHE
static uint64_t hash_dict_bytes(Bytes b)
{
    uint64_t h = 14695981039346656037ULL ^ b.len;
    size_t n = b.len < 512 ? b.len : 512;
    for (size_t i = 0; i < n; ++i) {
        h ^= b.data[i];
        h *= 1099511628211ULL;
    }
    if (b.len > n) {
        for (size_t i = b.len - 64; i < b.len; ++i) {
            h ^= b.data[i];
            h *= 1099511628211ULL;
        }
    }
    return h;
}
#endif

static bool fitz_dct_or_fax(CodecOpts o, Bytes in, Byte *out, size_t count)
{
    pthread_mutex_lock(&codec_lock);
    fz_context *ctx = codec_ctx_ensure_locked();
    if (!ctx) {
        pthread_mutex_unlock(&codec_lock);
        return false;
    }
    fz_stream *source = NULL, *stream = NULL;
    bool ok = false, threw = false;
    fz_var(source);
    fz_var(stream);
    fz_var(ok);
    fz_var(threw);
    fz_try(ctx)
    {
        source = fz_open_memory(ctx, in.data, in.len);
        if (o.jpeg) stream = fz_open_dctd(ctx, source, o.transform, 0, 0, NULL);
        else stream = fz_open_faxd(ctx, source, o.k, o.eol, o.align, o.cols, o.rows, o.end, o.black);
        size_t got = fz_read(ctx, stream, out, count);
        if (o.jpeg) {
            Byte extra;
            ok = got == count && fz_read(ctx, stream, &extra, 1) == 0 && !stream->error && !source->error;
        } else {
            ok = got == count && !stream->error && !source->error;
        }
    }
    fz_always(ctx)
    {
        fz_drop_stream(ctx, stream);
        fz_drop_stream(ctx, source);
    }
    fz_catch(ctx)
    {
        fz_report_error(ctx);
        ok = false;
        threw = true;
    }
    if (threw) codec_ctx_reset_locked();
    pthread_mutex_unlock(&codec_lock);
    return ok;
}

static bool jpeg_has_soi(Bytes raw)
{
    if (raw.len >= 2 && raw.data[0] == 0xFF && raw.data[1] == 0xD8) return true;
    return false;
}

static bool jpeg_no_soi_anywhere(Bytes raw)
{
    if (raw.len > (1u << 20)) return false;
    for (size_t i = 1; i < raw.len; ++i)
        if (raw.data[i - 1] == 0xFF && raw.data[i] == 0xD8) return false;
    return true;
}

bool codec_jpeg_unreasonable(Bytes raw, int w, int h, int n)
{
    if (w <= 0 || h <= 0 || (n != 1 && n != 3 && n != 4)) return false;
    if (raw.len < 4 || raw.data[0] != 0xFF || raw.data[1] != 0xD8) return false;
    uint64_t min_blocks = (uint64_t)((w + 7) / 8) * (uint64_t)((h + 7) / 8);
    if (min_blocks > (uint64_t)raw.len * 8u + 1024u) return true;
    if (raw.len <= (4u << 20)) {
        int sos = 0;
        size_t p = 0;
        while (p + 1 < raw.len) {
            const Byte *ff = memchr(raw.data + p, 0xFF, raw.len - p - 1);
            if (!ff) break;
            p = (size_t)(ff - raw.data) + 1;
            if (raw.data[p] == 0xDA && ++sos > MAX_JPEG_SCANS) return true;
            ++p;
        }
    }
    return false;
}

static bool jpeg_frame_check(Bytes raw, int w, int h, int n, int bits)
{
    if (bits != 8 || raw.len < 4 || raw.data[0] != 255 || raw.data[1] != 216) return false;
    if (codec_jpeg_unreasonable(raw, w, h, n)) return false;
    size_t i = 2;
    while (i < raw.len) {
        if (raw.data[i] != 255) return false;
        while (i < raw.len && raw.data[i] == 255) ++i;
        if (raw.len - i < 3) return false;
        unsigned marker = raw.data[i++];
        const Byte *p = raw.data + i;
        unsigned size = u16be(p);
        if (size < 2 || size > raw.len - i) return false;
        if (marker >= 0xc0 && marker <= 0xc2)
            return size == (unsigned)(8 + 3 * n) && p[2] == 8 && p[7] == n && u16be(p + 3) == (unsigned)h &&
                   u16be(p + 5) == (unsigned)w;
        if ((marker < 0xe0 || marker > 0xef) && marker != 0xfe && marker != 0xc4 && marker != 0xdb && marker != 0xdd)
            return false;
        i += size;
    }
    return false;
}

static bool decode_jpeg(Bytes raw, int w, int h, int n, int color_transform, Byte *out, Pool *pool)
{
    if (w <= 0 || h <= 0 || (n != 1 && n != 3 && n != 4) || !raw.len || raw.len > MAX_STREAM_BYTES) return false;
    if (jpeg_decode_standard_ex(raw, w, h, n, color_transform, NULL, out, NULL, NULL, CODEC_JPEG_MAX_SLOTS, NULL, pool))
        return true;
    if (!jpeg_frame_check(raw, w, h, n, 8)) return false;
    CodecOpts o = {.jpeg = true, .transform = color_transform};
    return fitz_dct_or_fax(o, raw, out, (size_t)w * (size_t)h * (size_t)n);
}

// Lightweight header pre-check (no allocations): returns true only if
// jpeg_decode_standard_ex supports this JPEG's header, SOF, DQT, DHT, and SOS.
bool codec_jpeg_streamable(Bytes raw, int expect_w, int expect_h, int expect_n)
{
    if (raw.len < 4 || raw.data[0] != 0xFF || raw.data[1] != 0xD8) return false;
    if (expect_w <= 0 || expect_h <= 0 || expect_w > 65535 || expect_h > 65535 ||
        (uint64_t)expect_w * (uint64_t)expect_h > (1ULL << 30))
        return false;

    bool has_sof = false, progressive = false;
    bool qt_ok[4] = {0}, dc_ok[4] = {0}, ac_ok[4] = {0};
    int nf = 0, cid[4] = {0}, tq[4] = {0}, H[4] = {0}, V[4] = {0}, maxH = 1, maxV = 1;
    uint64_t total_blocks = 0;
    size_t pos = 2;

    while (pos < raw.len) {
        if (raw.data[pos] != 0xFF) return false;
        while (pos < raw.len && raw.data[pos] == 0xFF) ++pos;
        if (pos >= raw.len) return false;
        Byte marker = raw.data[pos++];
        if (marker == 0xD9) return false;
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (pos + 2 > raw.len) return false;
        unsigned seg_len = u16be(raw.data + pos);
        if (seg_len < 2 || pos + seg_len > raw.len) return false;
        const Byte *seg = raw.data + pos + 2;
        size_t slen = seg_len - 2;
        pos += seg_len;

        if (marker == 0xDB) {
            size_t p = 0;
            while (p < slen) {
                unsigned pq = seg[p] >> 4, t = seg[p] & 15;
                ++p;
                if (t > 3 || pq > 1) return false;
                size_t need = pq ? 128 : 64;
                if (p + need > slen) return false;
                qt_ok[t] = true;
                p += need;
            }
        } else if (marker == 0xC4) {
            size_t p = 0;
            while (p < slen) {
                if (p + 17 > slen) return false;
                unsigned tc = seg[p] >> 4, th = seg[p] & 15;
                const Byte *bits = seg + p + 1;
                p += 17;
                int total = 0;
                for (int i = 0; i < 16; ++i) total += bits[i];
                if (tc > 1 || th > 3 || total > 256 || p + (size_t)total > slen) return false;
                if (tc) ac_ok[th] = true;
                else dc_ok[th] = true;
                p += (size_t)total;
            }
        } else if (marker == 0xDD) {
            if (slen != 2) return false;
        } else if (marker >= 0xC0 && marker <= 0xC2) {
            if (has_sof || slen < 6 || seg[0] != 8) return false;
            progressive = (marker == 0xC2);
            int h = (int)u16be(seg + 1), w = (int)u16be(seg + 3);
            nf = seg[5];
            if (w != expect_w || h != expect_h || nf != expect_n || (nf != 1 && nf != 3 && nf != 4) ||
                slen != (size_t)(6 + 3 * nf))
                return false;
            int hv_lim = (nf == 1) ? 4 : 2;
            maxH = maxV = 1;
            for (int c = 0; c < nf; ++c) {
                cid[c] = seg[6 + 3 * c];
                H[c] = seg[7 + 3 * c] >> 4;
                V[c] = seg[7 + 3 * c] & 15;
                tq[c] = seg[8 + 3 * c];
                if (H[c] < 1 || H[c] > hv_lim || V[c] < 1 || V[c] > hv_lim || tq[c] > 3) return false;
                if (H[c] > maxH) maxH = H[c];
                if (V[c] > maxV) maxV = V[c];
            }
            if (nf == 1) { H[0] = V[0] = maxH = maxV = 1; }
            int mcus_x = (w + 8 * maxH - 1) / (8 * maxH);
            int mcus_y = (h + 8 * maxV - 1) / (8 * maxV);
            total_blocks = 0;
            for (int c = 0; c < nf; ++c) total_blocks += (uint64_t)(mcus_x * H[c]) * (uint64_t)(mcus_y * V[c]);
            if (total_blocks > (uint64_t)raw.len * 8u + 1024u) return false;
            if (progressive && total_blocks > (1u << 20)) return false;
            has_sof = true;
        } else if (marker == 0xDA) {
            if (!has_sof || slen < 4) return false;
            int ns = seg[0];
            if (ns < 1 || ns > nf || slen != (size_t)(4 + 2 * ns)) return false;
            int Ss = seg[1 + 2 * ns], Se = seg[2 + 2 * ns];
            int Ah = seg[3 + 2 * ns] >> 4, Al = seg[3 + 2 * ns] & 15;
            if (Ss > Se || Se > 63 || Ah > 13 || Al > 13) return false;
            if (!progressive && (Ss != 0 || Se != 63 || Ah != 0 || Al != 0)) return false;
            if (progressive && Ss == 0 && Se != 0) return false;
            if (progressive && Ss > 0 && ns != 1) return false;
            for (int c = 0; c < nf; ++c)
                if (!qt_ok[tq[c]]) return false;
            for (int i = 0; i < ns; ++i) {
                int id = seg[1 + 2 * i], found = -1;
                for (int c = 0; c < nf; ++c)
                    if (cid[c] == id) {
                        found = c;
                        break;
                    }
                if (found < 0) return false;
                int td = seg[2 + 2 * i] >> 4, ta = seg[2 + 2 * i] & 15;
                if (td > 3 || ta > 3) return false;
                if ((Ss == 0 && Ah == 0 && !dc_ok[td]) || (Se > 0 && !ac_ok[ta])) return false;
            }
            if (!progressive && ns != nf && total_blocks > (1u << 20)) return false;
            return true;
        } else if (marker == 0xCC || (marker >= 0xC3 && marker <= 0xCF && marker != 0xC4)) {
            return false;
        }
    }
    return false;
}

bool codec_decode_jpeg_stream(Bytes raw, int w, int h, int n, int color_transform, const JpegStreamOpts *opts,
                              JpegStripFn on_strip, JpegMergeFn on_merge, int max_slots, void *ctx, Pool *pool)
{
    if (!on_strip || w <= 0 || h <= 0 || (n != 1 && n != 3 && n != 4) || !raw.len || raw.len > MAX_STREAM_BYTES)
        return false;
    if (codec_jpeg_streamable(raw, w, h, n))
        return jpeg_decode_standard_ex(raw, w, h, n, color_transform, opts, NULL, on_strip, on_merge, max_slots, ctx,
                                       pool);
    // Fitz fallback only supports scale_div == 1 and <= 32 MP
    if (opts && opts->scale_div > 1) return false;
    if ((uint64_t)w * (uint64_t)h > (32u << 20)) return false;
    if (!jpeg_frame_check(raw, w, h, n, 8)) return false;
    size_t bytes = (size_t)w * (size_t)h * (size_t)n;
    Byte *tmp = mem_new(bytes, 1);
    if (!tmp) return false;
    CodecOpts o = {.jpeg = true, .transform = color_transform};
    bool ok = fitz_dct_or_fax(o, raw, tmp, bytes) && on_strip(ctx, 0, 0, h, tmp) &&
              (!on_merge || on_merge(ctx, 0, 0, h));
    mem_free(tmp);
    return ok;
}

static bool decode_dct_bytes(Bytes raw, Obj args, int w, int h, int n, int bits, Buffer *out, Pool *pool)
{
    if (bits != 8 || (n != 1 && n != 3 && n != 4) || !raw.len || raw.len > MAX_STREAM_BYTES) return false;
    int ct = -1;
    if (args.kind && !word(args, "null")) {
        if (args.kind != DICT) return false;
        Obj cto = field(args, "ColorTransform");
        if (cto.kind && !word(cto, "null")) {
            if (cto.kind != NUMBER || !(cto.num == 0 || cto.num == 1)) return false;
            ct = (int)cto.num;
        }
    }
    size_t bytes = (size_t)w * (size_t)h * (size_t)n;
    if (!reserve(out, bytes, bytes)) return false;
    if (!decode_jpeg(raw, w, h, n, ct, out->data, pool)) return false;
    out->len = bytes;
    return true;
}

static bool decode_fax_bytes(File *f, Bytes raw, Obj args, int w, int h, int n, int bits, Buffer *out)
{
    if (n != 1 || bits != 1 || !raw.len || raw.len > MAX_STREAM_BYTES) return false;
    if (args.kind && !word(args, "null") && args.kind != DICT) return false;
    Obj k = args.kind == DICT ? get(f, args, "K") : (Obj){0};
    Obj cols = args.kind == DICT ? get(f, args, "Columns") : (Obj){0};
    Obj rows = args.kind == DICT ? get(f, args, "Rows") : (Obj){0};
    Obj dmg = args.kind == DICT ? get(f, args, "DamagedRowsBeforeError") : (Obj){0};
    CodecOpts o = {.jpeg = false, .cols = w};
    if ((cols.kind && !word(cols, "null") ? cols.num != w : w != 1728) ||
        (rows.kind && !word(rows, "null") && (rows.kind != NUMBER || (rows.num && rows.num != h))) ||
        (k.kind && !word(k, "null") && (k.kind != NUMBER || !k.integer || fabs(k.num) > 1000000)) ||
        (dmg.kind && dmg.num) || !boolean_obj(args.kind == DICT ? get(f, args, "EndOfLine") : (Obj){0}, 0, &o.eol) ||
        !boolean_obj(args.kind == DICT ? get(f, args, "EncodedByteAlign") : (Obj){0}, 0, &o.align) ||
        !boolean_obj(args.kind == DICT ? get(f, args, "EndOfBlock") : (Obj){0}, 1, &o.end) ||
        !boolean_obj(args.kind == DICT ? get(f, args, "BlackIs1") : (Obj){0}, 0, &o.black))
        return false;
    o.k = k.kind == NUMBER ? (int)k.num : 0;
    o.rows = rows.kind == NUMBER ? (int)rows.num : 0;
    size_t stride = ((size_t)w + 7) / 8;
    size_t bytes = stride * (size_t)h;
    if (!reserve(out, bytes + 8, bytes + 8)) return false;
    // Sound data of group 4 are decoded here, all others by the library.
    if (!(o.k < 0 && !o.eol && t6_bitmap(raw, w, h, o.align, o.black, out->data)) &&
        !fitz_dct_or_fax(o, raw, out->data, bytes))
        return false;
    out->len = bytes;
    return true;
}

// General stream decoder supporting full filter chains + 1/2/4/8/16-bit predictors.
// If the terminal filter is JPXDecode, returns *is_jpx = true and leaves the
// raw JPX codestream in `out`. If terminal filter is JBIG2Decode, decodes via
// jbig2_decode and sets *is_empty = true on invalid standalone JBIG2 header.
static bool decode_image_stream(File *f, Obj d, int w, int h, int n, int bits, Buffer *out, bool *is_jpx,
                                bool *is_empty)
{
    *is_jpx = false;
    *is_empty = false;
    Bytes raw = {0};
    Buffer recovered = {0};
    Obj filter = get(f, d, "Filter"), parms = get(f, d, "DecodeParms");
    if (word(parms, "null")) parms = (Obj){0};

    // Unpack filter list
    Obj flist[MAX_FILTER_CHAIN], plist[MAX_FILTER_CHAIN];
    int nf = 0;
    if (!filter.kind || word(filter, "null")) {
        if (parms.kind) return false;
    } else if (filter.kind == NAME) {
        flist[0] = filter;
        plist[0] = unwrap_single(f, parms);
        if (word(plist[0], "null")) plist[0] = (Obj){0};
        nf = 1;
    } else if (filter.kind == ARRAY) {
        Lexer fn = elements(filter);
        Lexer pa = parms.kind == ARRAY ? elements(parms) : (Lexer){0};
        for (;;) {
            Obj item_f = resolve(f, object(&fn));
            if (!item_f.kind) break;
            if (item_f.kind != NAME || nf >= MAX_FILTER_CHAIN) return false;
            Obj item_p = {0};
            if (parms.kind == ARRAY) {
                item_p = resolve(f, object(&pa));
                if (!item_p.kind) return false;
            } else if (parms.kind == DICT) {
                item_p = parms;
            } else if (parms.kind) return false;
            if (word(item_p, "null")) item_p = (Obj){0};
            flist[nf] = item_f;
            plist[nf] = item_p;
            ++nf;
        }
        if (parms.kind == ARRAY && token(&pa).kind) return false;
        if (parms.kind == DICT && nf > 1) return false;
    } else return false;

    bool have_payload = stream_payload(f, d, &raw);
    int start_idx = 0;
    if (!have_payload) {
        // Recover /Length 0 leading Flate stream if applicable
        if (nf > 0 && (name(flist[0], "FlateDecode") || name(flist[0], "Fl")) &&
            inflate_payload(f, d, &recovered, MAX_STREAM_BYTES) && apply_predictor(f, plist[0], &recovered)) {
            raw = bytes(&recovered);
            start_idx = 1;
        } else {
            discard(&recovered);
            return false;
        }
    }

    if (nf == 0) {
        bool ok = append(out, raw.data, raw.len, MAX_STREAM_BYTES);
        discard(&recovered);
        return ok;
    }

    Buffer cur = recovered;
    Bytes in = raw;
    bool ok = true;
    for (int i = start_idx; ok && i < nf; ++i) {
        Obj fl = flist[i], dp = plist[i];
        bool last = (i == nf - 1);
        Buffer next = {0};
        Buffer *dst = last ? out : &next;
        if (name(fl, "FlateDecode") || name(fl, "Fl")) {
            ok = flate(in, dst, MAX_STREAM_BYTES, file_pool(f)) && apply_predictor(f, dp, dst);
        } else if (name(fl, "LZWDecode") || name(fl, "LZW")) {
            size_t early;
            ok = param_nat(f, dp, "EarlyChange", 1, 1, &early) &&
                 filter_decode(LZW_FILTER, in, dst, MAX_STREAM_BYTES, early != 0, NULL) && apply_predictor(f, dp, dst);
        } else if (name(fl, "ASCIIHexDecode") || name(fl, "AHx")) {
            ok = !dp.kind && filter_decode(HEX_FILTER, in, dst, MAX_STREAM_BYTES, false, file_pool(f));
        } else if (name(fl, "ASCII85Decode") || name(fl, "A85")) {
            ok = !dp.kind && filter_decode(A85_FILTER, in, dst, MAX_STREAM_BYTES, false, file_pool(f));
        } else if (name(fl, "RunLengthDecode") || name(fl, "RL")) {
            ok = !dp.kind && rle_decode_lenient(in, dst, MAX_STREAM_BYTES, file_pool(f));
        } else if (name(fl, "DCTDecode") || name(fl, "DCT")) {
            if (!last) {
                ok = false;
            } else if (!jpeg_has_soi(in) && jpeg_no_soi_anywhere(in)) {
                *is_empty = true;
                ok = true;
            } else {
                ok = decode_dct_bytes(in, dp, w, h, n, bits, dst, file_pool(f));
            }
        } else if (name(fl, "CCITTFaxDecode") || name(fl, "CCF")) {
            ok = last && decode_fax_bytes(f, in, dp, w, h, n, bits, dst);
        } else if (name(fl, "JPXDecode")) {
            if (!last) ok = false;
            else {
                ok = append(dst, in.data, in.len, MAX_STREAM_BYTES);
                *is_jpx = ok;
            }
        } else if (name(fl, "JBIG2Decode")) {
            if (!last || n != 1 || bits != 1) ok = false;
            else {
                Jbig2Status st = jbig2_decode(f, d, in, w, h, dst);
                if (st == JBIG2_EMPTY) {
                    *is_empty = true;
                    ok = true;
                } else ok = (st == JBIG2_OK);
            }
        } else {
            ok = false;
        }
        discard(&cur);
        if (!last) {
            cur = next;
            in = bytes(&cur);
        }
    }
    discard(&cur);
    return ok;
}

// Pure stream decode for non-image streams (e.g. Indexed lookup, ICC profile, Type 0 function)
static bool decode_aux_stream(File *f, Obj d, Buffer *out, size_t limit)
{
    if (decode_stream(f, d, out, limit)) return true;
    out->len = 0;
    bool is_jpx = false, is_empty = false;
    if (!decode_image_stream(f, d, 1, 1, 1, 8, out, &is_jpx, &is_empty)) return false;
    if (is_jpx || is_empty || out->len > limit) return false;
    return true;
}

// =========================================================================
// 4. General PDF Functions (Type 0 Sampled, Type 2 Exponential,
//    Type 3 Stitching, Type 4 PostScript Calculator) for Separation / DeviceN
// =========================================================================

typedef struct PdfFunc PdfFunc;
typedef struct PsStep PsStep;  // of a calculator
struct PdfFunc {
    int type;  // 0, 2, 3, 4
    int m, n;  // inputs (1..8), outputs (1..8)
    double domain[16], range[16];
    bool has_range;
    // Type 0
    int size[4], bps;
    double encode[8], decode[16];
    Buffer table;
    // Type 2
    double c0[8], c1[8], power;
    // Type 3
    int k;
    PdfFunc *subs[32];
    double bounds[31], sencode[64];
    // Type 4
    Function *fast4;
    PsStep *steps4;
};

// What it takes to evaluate functions: the steps that calculators have carried out, and registers for a
// compiled one. Every thread has its own.
typedef struct {
    int64_t steps;
    const Function *of;
    Registers *bank;
} Reckoner;

static Registers *registers_for(Reckoner *r, const Function *fn)
{
    if (r->of == fn) return r->bank;
    registers_drop(r->bank);
    r->bank = registers_new(fn);
    r->of = r->bank ? fn : NULL;
    return r->bank;
}

static void pdf_func_free(PdfFunc *fn)
{
    if (!fn) return;
    discard(&fn->table);
    for (int i = 0; i < fn->k; ++i) pdf_func_free(fn->subs[i]);
    function_drop(fn->fast4);
    mem_free(fn->steps4);
    mem_free(fn);
}

static bool read_num_array(File *f, Obj arr, double *out, int max_n, int *got)
{
    if (arr.kind != ARRAY) return false;
    Lexer s = elements(arr);
    int k = 0;
    for (;;) {
        Obj v = resolve(f, object(&s));
        if (!v.kind) break;
        if (v.kind != NUMBER || k >= max_n || !isfinite(v.num)) return false;
        out[k++] = v.num;
    }
    *got = k;
    return k > 0;
}

static PsStep *ps_load(Bytes text);

// A function can name another one often, and that one the next. A calculator counts once more for
// every 2 KB of its text, as its steps take up to twelve times as much.
typedef struct {
    int functions;
    size_t bytes;
} Allowance;  // for all of them

static PdfFunc *pdf_func_load(File *f, Obj obj, int depth, Allowance *left)
{
    obj = resolve(f, obj);
    if (depth > 8 || obj.kind != DICT || --left->functions < 0) return NULL;
    size_t ftype;
    if (!natural(get(f, obj, "FunctionType"), 4, &ftype)) return NULL;
    PdfFunc *fn = mem_zero(1, sizeof *fn);
    if (!fn) return NULL;
    fn->type = (int)ftype;
    int nd = 0, nr = 0;
    if (!read_num_array(f, get(f, obj, "Domain"), fn->domain, 16, &nd) || (nd & 1) || nd < 2) goto fail;
    fn->m = nd / 2;
    for (int i = 0; i < fn->m; ++i)
        if (fn->domain[2 * i] > fn->domain[2 * i + 1]) goto fail;
    Obj r_obj = get(f, obj, "Range");
    if (r_obj.kind && !word(r_obj, "null")) {
        if (!read_num_array(f, r_obj, fn->range, 16, &nr) || (nr & 1) || nr < 2) goto fail;
        fn->n = nr / 2;
        fn->has_range = true;
    }

    if (fn->type == 0) {
        if (!fn->has_range || fn->m > 4) goto fail;
        double sz[4];
        int ns = 0;
        if (!read_num_array(f, get(f, obj, "Size"), sz, 4, &ns) || ns != fn->m) goto fail;
        size_t samples = 1;
        for (int i = 0; i < fn->m; ++i) {
            if (sz[i] < 1 || sz[i] > 65536 || sz[i] != floor(sz[i])) goto fail;
            fn->size[i] = (int)sz[i];
            if (samples > (1u << 22) / (size_t)fn->size[i]) goto fail;
            samples *= (size_t)fn->size[i];
        }
        size_t bps;
        if (!natural(get(f, obj, "BitsPerSample"), 32, &bps) ||
            (bps != 1 && bps != 2 && bps != 4 && bps != 8 && bps != 12 && bps != 16 && bps != 24 && bps != 32))
            goto fail;
        fn->bps = (int)bps;
        for (int i = 0; i < fn->m; ++i) {
            fn->encode[2 * i] = 0;
            fn->encode[2 * i + 1] = fn->size[i] - 1;
        }
        Obj enc = get(f, obj, "Encode");
        if (enc.kind && !word(enc, "null")) {
            int ne = 0;
            if (!read_num_array(f, enc, fn->encode, 8, &ne) || ne != 2 * fn->m) goto fail;
        }
        memcpy(fn->decode, fn->range, (size_t)(2 * fn->n) * sizeof(double));
        Obj dec = get(f, obj, "Decode");
        if (dec.kind && !word(dec, "null")) {
            int ndec = 0;
            if (!read_num_array(f, dec, fn->decode, 16, &ndec) || ndec != 2 * fn->n) goto fail;
        }
        size_t need = (samples * (size_t)fn->n * bps + 7) / 8;
        if (need > left->bytes) goto fail;
        left->bytes -= need;
        if (!decode_aux_stream(f, obj, &fn->table, need + 4096) || fn->table.len < need) goto fail;
    } else if (fn->type == 2) {
        if (fn->m != 1) goto fail;
        Obj nobj = get(f, obj, "N");
        if (nobj.kind != NUMBER || !isfinite(nobj.num)) goto fail;
        fn->power = nobj.num;
        int nc0 = 1, nc1 = 1;
        fn->c0[0] = 0;
        fn->c1[0] = 1;
        Obj c0 = get(f, obj, "C0"), c1 = get(f, obj, "C1");
        if (c0.kind && !word(c0, "null") && !read_num_array(f, c0, fn->c0, 8, &nc0)) goto fail;
        if (c1.kind && !word(c1, "null") && !read_num_array(f, c1, fn->c1, 8, &nc1)) goto fail;
        if (nc0 != nc1) goto fail;
        if (fn->has_range && fn->n != nc0) goto fail;
        fn->n = nc0;
    } else if (fn->type == 3) {
        if (fn->m != 1) goto fail;
        Obj flist = get(f, obj, "Functions");
        if (flist.kind != ARRAY) goto fail;
        Lexer s = elements(flist);
        for (;;) {
            Obj sub = resolve(f, object(&s));
            if (!sub.kind) break;
            if (fn->k >= 32) goto fail;
            PdfFunc *part = pdf_func_load(f, sub, depth + 1, left);
            if (!part) goto fail;
            fn->subs[fn->k++] = part;
            if (part->m != 1 || part->n != fn->subs[0]->n) goto fail;
        }
        if (fn->k < 1) goto fail;
        if (fn->has_range && fn->n != fn->subs[0]->n) goto fail;
        fn->n = fn->subs[0]->n;
        if (fn->k > 1) {
            int nb = 0;
            if (!read_num_array(f, get(f, obj, "Bounds"), fn->bounds, 31, &nb) || nb != fn->k - 1) goto fail;
        }
        int ne = 0;
        if (!read_num_array(f, get(f, obj, "Encode"), fn->sencode, 64, &ne) || ne != 2 * fn->k) goto fail;
    } else if (fn->type == 4) {
        if (!fn->has_range) goto fail;
        if ((fn->m == 1 || fn->m == 2) && fn->n == 3) {
            fn->fast4 = function_load_inputs(f, obj, fn->m);
            if (fn->fast4 && function_cost(fn->fast4) <= 2048) return fn;
            function_drop(fn->fast4);
            fn->fast4 = NULL;
        }
        // Any other number of inputs and outputs
        Buffer code = {0};
        const bool ok = decode_aux_stream(f, obj, &code, 65536);
        fn->steps4 = ok ? ps_load(bytes(&code)) : NULL;
        left->functions -= (int)(code.len >> 11);
        discard(&code);
        if (!ok) goto fail;
    } else goto fail;

    return fn;
fail:
    pdf_func_free(fn);
    return NULL;
}

// bytes: what its tables take.
static PdfFunc *tint_load(File *f, Obj obj, size_t *bytes)
{
    enum { MOST = 32 << 20 };
    Allowance left = {256, MOST};
    PdfFunc *fn = pdf_func_load(f, obj, 0, &left);
    *bytes = MOST - left.bytes;
    return fn;
}

static uint32_t read_bits_be(const Byte *data, size_t bit_off, int bps)
{
    uint32_t v = 0;
    size_t byte = bit_off >> 3;
    int shift = (int)(bit_off & 7);
    int left = bps;
    while (left > 0) {
        int take = 8 - shift;
        if (take > left) take = left;
        unsigned mask = (1u << take) - 1u;
        unsigned bits = (data[byte] >> (8 - shift - take)) & mask;
        v = (v << take) | bits;
        left -= take;
        shift += take;
        if (shift == 8) {
            shift = 0;
            ++byte;
        }
    }
    return v;
}

// Simple interpreter for general Type 4 PostScript tint functions (for n != 3 or m > 2).
// What it refuses the library draws.
typedef struct {
    int steps, skipped, depth;  // operators carried out, words of procedures looked at
} Effort;

// About a second for all of a picture.
enum { MOST_STEPS = 1 << 25 };

// The number of an operand for index, copy and roll.
static bool ps_whole(double x, int *n)
{
    if (!(fabs(x) < 1e9)) return false;
    *n = (int)x;
    return true;
}

// Only of true and false. Of other numbers these operators take the bits.
static bool ps_logic(double x) { return x == 0 || x == 1; }

// The text of a procedure whose brace is read.
static bool ps_block(Lexer *s, Effort *e, Bytes *text)
{
    const Byte *start = s->p;
    for (int depth = 1; depth > 0;) {
        Obj t = token(s);
        if (t.kind == END || ++e->skipped > 1 << 16) return false;
        depth += (t.kind == PROC) - (t.kind == RPROC);
    }
    *text = (Bytes){start, (size_t)(s->p - start - 1)};
    return true;
}

// A calculator is read once. What makes no sense in it only matters if it is reached.
typedef enum {
    PS_BAD,
    PS_END,
    PS_NUMBER,
    PS_IF,
    PS_IFELSE,
    PS_ABS,
    PS_ADD,
    PS_AND,
    PS_ATAN,
    PS_CEILING,
    PS_COPY,
    PS_COS,
    PS_CVI,
    PS_CVR,
    PS_DIV,
    PS_DUP,
    PS_EQ,
    PS_EXCH,
    PS_EXP,
    PS_FALSE,
    PS_FLOOR,
    PS_GE,
    PS_GT,
    PS_IDIV,
    PS_INDEX,
    PS_LE,
    PS_LN,
    PS_LOG,
    PS_LT,
    PS_MOD,
    PS_MUL,
    PS_NE,
    PS_NEG,
    PS_NOT,
    PS_OR,
    PS_POP,
    PS_ROLL,
    PS_ROUND,
    PS_SIN,
    PS_SQRT,
    PS_SUB,
    PS_TRUE,
    PS_TRUNCATE,
    PS_XOR
} PsWord;
static const char *const ps_words[] = {
    "abs", "add",   "and",   "atan", "ceiling", "copy", "cos",   "cvi", "cvr",  "div", "dup",  "eq",       "exch",
    "exp", "false", "floor", "ge",   "gt",      "idiv", "index", "le",  "ln",   "log", "lt",   "mod",      "mul",
    "ne",  "neg",   "not",   "or",   "pop",     "roll", "round", "sin", "sqrt", "sub", "true", "truncate", "xor"};
struct PsStep {
    PsWord word;
    int other, next;  // of a condition: the second procedure, and what comes behind
    int skipped;      // words in its procedures
    double number;
};
enum { PS_DEEP = 128 };

static PsStep *ps_put(Buffer *b, PsWord word)
{
    const PsStep new = {.word = word};
    if (!append(b, &new, sizeof new, 64u << 20)) return NULL;
    return (PsStep *)(void *)(b->data + b->len) - 1;
}

static int ps_count(const Buffer *b) { return (int)(b->len / sizeof(PsStep)); }

// Each procedure ends with PS_END or, where it cannot go on, with PS_BAD. False without memory.
static bool ps_read(Buffer *out, Bytes code, int depth)
{
    Lexer s = lexer(code);
    if (depth > PS_DEEP) return ps_put(out, PS_BAD);
    for (;;) {
        const Obj t = token(&s);
        if (t.kind == END) return ps_put(out, PS_END);
        if (t.kind == NUMBER) {
            PsStep *step = ps_put(out, PS_NUMBER);
            if (!step) return false;
            step->number = t.num;
        } else if (t.kind == PROC) {
            Effort e = {0};
            Bytes yes, no = {0};
            if (!ps_block(&s, &e, &yes)) return ps_put(out, PS_BAD);
            Obj next = token(&s);
            const bool both = next.kind == PROC;
            if (both && !ps_block(&s, &e, &no)) return ps_put(out, PS_BAD);
            if (both) next = token(&s);
            if (!word(next, both ? "ifelse" : "if")) return ps_put(out, PS_BAD);
            const int at = ps_count(out);
            if (!ps_put(out, both ? PS_IFELSE : PS_IF) || !ps_read(out, yes, depth + 1)) return false;
            const int other = ps_count(out);
            if (both && !ps_read(out, no, depth + 1)) return false;
            PsStep *step = (PsStep *)(void *)out->data + at;
            step->other = other;
            step->next = ps_count(out);
            step->skipped = e.skipped;
        } else {
            int i = 0;
            enum { WORDS = sizeof ps_words / sizeof *ps_words };
            while (i < WORDS && !word(t, ps_words[i])) ++i;
            if (t.kind != KEYWORD || i == WORDS) return ps_put(out, PS_BAD);
            if (!ps_put(out, (PsWord)(PS_ABS + i))) return false;
        }
    }
}

#define PS_NEED(n)                  \
    do {                            \
        if (sp < (n)) return false; \
    } while (0)
#define PS_TWO(value)                                \
    do {                                             \
        PS_NEED(2);                                  \
        const double a = st[sp - 2], b = st[sp - 1]; \
        (void)a;                                     \
        (void)b;                                     \
        st[sp - 2] = (value);                        \
        --sp;                                        \
    } while (0)
#define PS_ONE(value)                \
    do {                             \
        PS_NEED(1);                  \
        const double a = st[sp - 1]; \
        st[sp - 1] = (value);        \
    } while (0)
static bool ps_run(const PsStep *code, int at, double *st, int *top, int max_st, Effort *effort)
{
    int sp = *top;
    if (effort->depth > PS_DEEP) return false;
    for (const PsStep *p = code + at;; ++p) {
        if (++effort->steps > 4096) return false;
        switch (p->word) {
        case PS_BAD: return false;
        case PS_END: *top = sp; return true;
        case PS_NUMBER:
            if (sp >= max_st) return false;
            st[sp++] = p->number;
            break;
        case PS_IF:
        case PS_IFELSE: {
            if ((effort->skipped += p->skipped) > 1 << 16) return false;
            PS_NEED(1);
            const bool yes = st[--sp] != 0;
            if (yes || p->word == PS_IFELSE) {
                ++effort->depth;
                if (!ps_run(code, yes ? (int)(p - code) + 1 : p->other, st, &sp, max_st, effort)) return false;
                --effort->depth;
            }
            p = code + p->next - 1;
            break;
        }
        case PS_ADD: PS_TWO(a + b); break;
        case PS_SUB: PS_TWO(a - b); break;
        case PS_MUL: PS_TWO(a * b); break;
        case PS_DIV:
            PS_NEED(2);
            if (st[sp - 1] == 0) return false;
            PS_TWO(a / b);
            break;
        case PS_IDIV:
            PS_NEED(2);
            if (st[sp - 1] == 0) return false;
            PS_TWO(trunc(a / b));
            break;
        case PS_MOD:
            PS_NEED(2);
            if (st[sp - 1] == 0) return false;
            PS_TWO(fmod(a, b));
            break;
        case PS_NEG: PS_ONE(-a); break;
        case PS_ABS: PS_ONE(fabs(a)); break;
        case PS_CEILING: PS_ONE(ceil(a)); break;
        case PS_FLOOR: PS_ONE(floor(a)); break;
        case PS_ROUND: PS_ONE(floor(a + 0.5)); break;
        case PS_TRUNCATE:
        case PS_CVI: PS_ONE(trunc(a)); break;
        case PS_CVR: PS_NEED(1); break;
        case PS_SQRT:
            PS_NEED(1);
            if (st[sp - 1] < 0) return false;
            PS_ONE(sqrt(a));
            break;
        case PS_EXP: PS_TWO(pow(a, b)); break;
        case PS_LN:
            PS_NEED(1);
            if (st[sp - 1] <= 0) return false;
            PS_ONE(log(a));
            break;
        case PS_LOG:
            PS_NEED(1);
            if (st[sp - 1] <= 0) return false;
            PS_ONE(log10(a));
            break;
        case PS_SIN: PS_ONE(sin(a * 3.14159265358979323846 / 180.0)); break;
        case PS_COS: PS_ONE(cos(a * 3.14159265358979323846 / 180.0)); break;
        case PS_ATAN: {
            PS_NEED(2);
            const double d = atan2(st[sp - 2], st[sp - 1]) * 180.0 / 3.14159265358979323846;
            st[sp - 2] = d < 0 ? d + 360 : d;
            --sp;
            break;
        }
        case PS_DUP:
            PS_NEED(1);
            if (sp >= max_st) return false;
            st[sp] = st[sp - 1];
            ++sp;
            break;
        case PS_EXCH: {
            PS_NEED(2);
            const double v = st[sp - 2];
            st[sp - 2] = st[sp - 1];
            st[sp - 1] = v;
            break;
        }
        case PS_POP:
            PS_NEED(1);
            --sp;
            break;
        case PS_INDEX: {
            int i;
            PS_NEED(1);
            if (!ps_whole(st[--sp], &i) || i < 0 || i >= sp || sp >= max_st) return false;
            st[sp] = st[sp - 1 - i];
            ++sp;
            break;
        }
        case PS_COPY: {
            int n;
            PS_NEED(1);
            if (!ps_whole(st[--sp], &n) || n < 0 || n > sp || sp + n > max_st) return false;
            for (int i = 0; i < n; ++i) st[sp + i] = st[sp - n + i];
            sp += n;
            break;
        }
        case PS_ROLL: {
            int by, n;
            double turned[64];
            PS_NEED(2);
            if (!ps_whole(st[sp - 1], &by) || !ps_whole(st[sp - 2], &n)) return false;
            sp -= 2;
            if (n < 0 || n > sp || n > 64) return false;
            if (n < 2) break;
            by %= n;
            if (by < 0) by += n;
            for (int i = 0; i < n; ++i) turned[(i + by) % n] = st[sp - n + i];
            memcpy(st + sp - n, turned, (size_t)n * sizeof *st);
            break;
        }
        case PS_EQ: PS_TWO(a == b); break;
        case PS_NE: PS_TWO(a != b); break;
        case PS_LT: PS_TWO(a < b); break;
        case PS_LE: PS_TWO(a <= b); break;
        case PS_GT: PS_TWO(a > b); break;
        case PS_GE: PS_TWO(a >= b); break;
        case PS_AND:
            PS_NEED(2);
            if (!ps_logic(st[sp - 2]) || !ps_logic(st[sp - 1])) return false;
            PS_TWO(a != 0 && b != 0);
            break;
        case PS_OR:
            PS_NEED(2);
            if (!ps_logic(st[sp - 2]) || !ps_logic(st[sp - 1])) return false;
            PS_TWO(a != 0 || b != 0);
            break;
        case PS_XOR:
            PS_NEED(2);
            if (!ps_logic(st[sp - 2]) || !ps_logic(st[sp - 1])) return false;
            PS_TWO((a != 0) != (b != 0));
            break;
        case PS_NOT:
            PS_NEED(1);
            if (!ps_logic(st[sp - 1])) return false;
            PS_ONE(a == 0);
            break;
        case PS_TRUE:
        case PS_FALSE:
            if (sp >= max_st) return false;
            st[sp++] = p->word == PS_TRUE;
            break;
        }
    }
}
#undef PS_NEED
#undef PS_TWO
#undef PS_ONE

// The steps of the procedure that is the whole calculator, or NULL.
static PsStep *ps_load(Bytes text)
{
    Lexer s = lexer(text);
    if (token(&s).kind != PROC) return NULL;
    const Byte *end = text.data + text.len;
    while (end > s.p && white(end[-1])) --end;
    if (end <= s.p || end[-1] != '}') return NULL;
    Buffer out = {0};
    if (!ps_read(&out, (Bytes){s.p, (size_t)(end - s.p - 1)}, 0)) discard(&out);
    return (PsStep *)(void *)out.data;
}

static bool pdf_func_eval(const PdfFunc *fn, const double *in, double *out, Reckoner *r)
{
    double x[8];
    for (int i = 0; i < fn->m; ++i) x[i] = clamp_range(in[i], fn->domain[2 * i], fn->domain[2 * i + 1]);

    if (fn->type == 0) {
        int i0[4], i1[4];
        double f[4];
        for (int d = 0; d < fn->m; ++d) {
            double span = fn->domain[2 * d + 1] - fn->domain[2 * d];
            double t = span > 0 ? (x[d] - fn->domain[2 * d]) / span : 0;
            double e = fn->encode[2 * d] + t * (fn->encode[2 * d + 1] - fn->encode[2 * d]);
            e = clamp_range(e, 0, (double)(fn->size[d] - 1));
            i0[d] = (int)floor(e);
            i1[d] = i0[d] + 1 < fn->size[d] ? i0[d] + 1 : i0[d];
            f[d] = e - i0[d];
        }
        double denom = fn->bps == 32 ? 4294967295.0 : (double)((1u << fn->bps) - 1u);
        for (int c = 0; c < fn->n; ++c) out[c] = 0;
        int corners = 1 << fn->m;
        for (int mask = 0; mask < corners; ++mask) {
            double w = 1.0;
            size_t idx = 0;
            // Sample index order: dimension 0 varies fastest (ISO 32000-1 §7.10.2)
            size_t mult = 1;
            for (int d = 0; d < fn->m; ++d) {
                int k = (mask & (1 << d)) ? i1[d] : i0[d];
                w *= (mask & (1 << d)) ? f[d] : (1.0 - f[d]);
                idx += (size_t)k * mult;
                mult *= (size_t)fn->size[d];
            }
            if (w == 0) continue;
            size_t bit_base = idx * (size_t)fn->n * (size_t)fn->bps;
            for (int c = 0; c < fn->n; ++c) {
                uint32_t raw = read_bits_be(fn->table.data, bit_base + (size_t)c * (size_t)fn->bps, fn->bps);
                double v = fn->decode[2 * c] + (fn->decode[2 * c + 1] - fn->decode[2 * c]) * ((double)raw / denom);
                out[c] += w * v;
            }
        }
    } else if (fn->type == 2) {
        double p = pow(x[0], fn->power);
        if (!isfinite(p)) return false;
        for (int c = 0; c < fn->n; ++c) out[c] = fn->c0[c] + p * (fn->c1[c] - fn->c0[c]);
    } else if (fn->type == 3) {
        int idx = 0;
        while (idx < fn->k - 1 && x[0] >= fn->bounds[idx]) ++idx;
        double d0 = idx == 0 ? fn->domain[0] : fn->bounds[idx - 1];
        double d1 = idx == fn->k - 1 ? fn->domain[1] : fn->bounds[idx];
        double t = d1 > d0 ? (x[0] - d0) / (d1 - d0) : 0;
        double sub_x = fn->sencode[2 * idx] + t * (fn->sencode[2 * idx + 1] - fn->sencode[2 * idx]);
        if (!pdf_func_eval(fn->subs[idx], &sub_x, out, r)) return false;
    } else if (fn->type == 4) {
        if (fn->fast4) {
            double res[1][3];
            double y0 = fn->m > 1 ? x[1] : 0;
            if (!evaluate(fn->fast4, registers_for(r, fn->fast4), &x[0], &y0, 1, res)) return false;
            out[0] = res[0][0];
            out[1] = res[0][1];
            out[2] = res[0][2];
        } else {
            double st[64];
            int sp = fn->m;
            Effort effort = {0};
            for (int i = 0; i < fn->m; ++i) st[i] = x[i];
            if (!fn->steps4 || !ps_run(fn->steps4, 0, st, &sp, 64, &effort) || sp != fn->n) return false;
            r->steps += effort.steps + effort.skipped;
            for (int c = 0; c < fn->n; ++c) {
                if (!isfinite(st[c])) return false;
                out[c] = st[c];
            }
        }
    } else return false;

    if (fn->has_range) {
        for (int c = 0; c < fn->n; ++c) out[c] = clamp_range(out[c], fn->range[2 * c], fn->range[2 * c + 1]);
    }
    return true;
}

// =========================================================================
// 5. Complete PDF ColorSpace Converter
// =========================================================================

typedef enum {
    CS_GRAY,
    CS_RGB,
    CS_CMYK,
    CS_INDEXED,
    CS_CALGRAY,
    CS_CALRGB,
    CS_LAB,
    CS_ICC,
    CS_SEP,
    CS_DEVN,
    CS_NONE
} CSKind;

typedef struct ImageCS ImageCS;
struct ImageCS {
    CSKind kind;
    int refs;  // of the document's list, and of spaces whose alternate it is
    int n;     // number of components
    double default_decode[16];
    // Indexed
    int hival;
    uint16_t palette[256][3];
    // CalGray / CalRGB / Lab
    double white[3], gamma[3], mat[9], lab_range[4], bradford_scale[3];
    // ICCBased / CMYK Fitz helper
    Buffer icc_bytes;
    int icc_n;
    IccNative *icc_native;
    Press *press;  // of four inks, whose profile is not read for icc_bytes then
    Obj profile;
    // Separation / DeviceN
    bool sep_all;
    PdfFunc *tint;
    size_t tint_bytes;
    ImageCS *alt;
    // The colours of all samples of one component of so many bits, with the last /Decode
    struct {
        int bits;
        double decode[2];
        uint16_t color[256][3];
    } table;
};

static inline uint32_t u32be(const Byte *p)
{ return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3]; }
static inline int32_t s32be(const Byte *p) { return (int32_t)u32be(p); }

#ifndef EMIPDF_NO_CACHE
static uint64_t hash_bytes_full(Bytes b)
{
    uint64_t h = 14695981039346656037ULL ^ b.len;
    for (size_t i = 0; i < b.len; ++i) {
        h ^= b.data[i];
        h *= 1099511628211ULL;
    }
    return h;
}
#endif

static uint16_t srgb_enc_u16[4097];
static pthread_once_t srgb_enc_once = PTHREAD_ONCE_INIT;

static double srgb_gamma(double x)
{
    x = clamp01(x);
    return x <= 0.0031308 ? 12.92 * x : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

static void init_srgb_enc_lut(void)
{
    for (int i = 0; i <= 4096; ++i) srgb_enc_u16[i] = to_u16(srgb_gamma((double)i / 4096.0));
}

static inline uint16_t srgb_encode_u16_f(float x)
{
    if (x <= 0.0f) return 0;
    if (x >= 1.0f) return 65535;
    if (x <= 0.0031308f) return (uint16_t)(x * (12.92f * 65535.0f) + 0.5f);
    float t = x * 4096.0f;
    int idx = (int)t;
    if (idx >= 4096) return 65535;
    float f = t - (float)idx;
    return (uint16_t)((float)srgb_enc_u16[idx] + f * (float)(srgb_enc_u16[idx + 1] - srgb_enc_u16[idx]) + 0.5f);
}

static bool icc_parse_xyz(const Byte *p, size_t sz, double out[3])
{
    if (sz < 20 || memcmp(p, "XYZ ", 4) != 0) return false;
    for (int i = 0; i < 3; ++i) {
        out[i] = (double)s32be(p + 8 + 4 * i) / 65536.0;
        if (!isfinite(out[i]) || fabs(out[i]) > 100.0) return false;
    }
    return true;
}

static bool icc_parse_curve(const Byte *p, size_t sz, IccCurve *c)
{
    *c = (IccCurve){0};
    if (sz < 12) return false;
    if (memcmp(p, "curv", 4) == 0) {
        uint32_t cnt = u32be(p + 8);
        if (cnt == 0) {
            c->kind = 0;
            return true;
        }
        if (cnt == 1) {
            if (sz < 14) return false;
            double g = (double)u16be(p + 12) / 256.0;
            if (!(g > 0.0 && g < 100.0)) return false;
            c->kind = 1;
            c->params[0] = g;
            return true;
        }
        if (cnt > 65536 || (size_t)cnt * 2 > sz - 12) return false;
        c->lut = malloc((size_t)cnt * sizeof(uint16_t));
        if (!c->lut) return false;
        for (uint32_t i = 0; i < cnt; ++i) c->lut[i] = (uint16_t)u16be(p + 12 + 2 * i);
        c->kind = 2;
        c->count = (int)cnt;
        return true;
    }
    if (memcmp(p, "para", 4) == 0) {
        if (sz < 16) return false;
        unsigned ft = u16be(p + 8);
        static const int nparams[5] = {1, 3, 4, 5, 7};
        if (ft > 4) return false;
        int np = nparams[ft];
        if (12 + (size_t)np * 4 > sz) return false;
        for (int i = 0; i < np; ++i) {
            c->params[i] = (double)s32be(p + 12 + 4 * i) / 65536.0;
            if (!isfinite(c->params[i]) || fabs(c->params[i]) > 1e4) return false;
        }
        if (!(c->params[0] > 0.0 && c->params[0] < 100.0)) return false;
        c->kind = 3;
        c->para_type = (int)ft;
        return true;
    }
    return false;
}

static double icc_curve_eval(const IccCurve *c, double x)
{
    x = clamp01(x);
    if (c->kind == 0) return x;
    if (c->kind == 1) return pow(x, c->params[0]);
    if (c->kind == 2) {
        double t = x * (double)(c->count - 1);
        int i = (int)t;
        if (i >= c->count - 1) return (double)c->lut[c->count - 1] / 65535.0;
        double f = t - (double)i;
        return ((1.0 - f) * (double)c->lut[i] + f * (double)c->lut[i + 1]) / 65535.0;
    }
    // ICC.1 §10.16 parametricCurveType
    double g = c->params[0], a = c->params[1], b = c->params[2];
    double cc = c->params[3], d = c->params[4], e = c->params[5], f = c->params[6];
    double y = 0.0;
    switch (c->para_type) {
    case 0: y = pow(x, g); break;
    case 1: {
        double ax = a * x + b;
        y = ax > 0.0 ? pow(ax, g) : 0.0;
        break;
    }
    case 2: {
        double ax = a * x + b;
        y = (ax > 0.0 ? pow(ax, g) : 0.0) + cc;
        break;
    }
    case 3: {
        if (x >= d) {
            double ax = a * x + b;
            y = ax > 0.0 ? pow(ax, g) : 0.0;
        } else y = cc * x;
        break;
    }
    case 4: {
        if (x >= d) {
            double ax = a * x + b;
            y = (ax > 0.0 ? pow(ax, g) : 0.0) + e;
        } else y = cc * x + f;
        break;
    }
    default: break;
    }
    return clamp01(y);
}

// Parse an ICC.1 Matrix-TRC profile (RGB with rXYZ/gXYZ/bXYZ/rTRC/gTRC/bTRC
// or Gray with kTRC, PCS = XYZ, no A2B0 table). Returns heap-allocated
// IccNative with refs=1 on success, or NULL to delegate to cached Fitz.
static IccNative *icc_parse_matrix_trc(Bytes b, int expect_n)
{
    if ((expect_n != 1 && expect_n != 3) || b.len < 132) return NULL;
    const Byte *p = b.data;
    if (memcmp(p + 36, "acsp", 4) != 0) return NULL;
    if (memcmp(p + 20, "XYZ ", 4) != 0) return NULL;
    if (expect_n == 3 && memcmp(p + 16, "RGB ", 4) != 0) return NULL;
    if (expect_n == 1 && memcmp(p + 16, "GRAY", 4) != 0) return NULL;

    uint32_t ntags = u32be(p + 128);
    if (ntags == 0 || ntags > 256 || 132 + (size_t)ntags * 12 > b.len) return NULL;

    size_t off_rxyz = 0, sz_rxyz = 0, off_gxyz = 0, sz_gxyz = 0, off_bxyz = 0, sz_bxyz = 0;
    size_t off_rtrc = 0, sz_rtrc = 0, off_gtrc = 0, sz_gtrc = 0, off_btrc = 0, sz_btrc = 0;
    size_t off_ktrc = 0, sz_ktrc = 0;

    for (uint32_t i = 0; i < ntags; ++i) {
        const Byte *t = p + 132 + (size_t)i * 12;
        uint32_t off = u32be(t + 4), sz = u32be(t + 8);
        if (off >= b.len || sz > b.len - off) return NULL;
        if (memcmp(t, "A2B0", 4) == 0) return NULL;  // table profile -> Fitz
        if (memcmp(t, "rXYZ", 4) == 0) {
            off_rxyz = off;
            sz_rxyz = sz;
        } else if (memcmp(t, "gXYZ", 4) == 0) {
            off_gxyz = off;
            sz_gxyz = sz;
        } else if (memcmp(t, "bXYZ", 4) == 0) {
            off_bxyz = off;
            sz_bxyz = sz;
        } else if (memcmp(t, "rTRC", 4) == 0) {
            off_rtrc = off;
            sz_rtrc = sz;
        } else if (memcmp(t, "gTRC", 4) == 0) {
            off_gtrc = off;
            sz_gtrc = sz;
        } else if (memcmp(t, "bTRC", 4) == 0) {
            off_btrc = off;
            sz_btrc = sz;
        } else if (memcmp(t, "kTRC", 4) == 0) {
            off_ktrc = off;
            sz_ktrc = sz;
        }
    }

    pthread_once(&srgb_enc_once, init_srgb_enc_lut);
    IccNative *nat = calloc(1, sizeof *nat);
    if (!nat) return NULL;
    nat->refs = 1;
    nat->n = expect_n;

    if (expect_n == 1) {
        if (!sz_ktrc || !icc_parse_curve(p + off_ktrc, sz_ktrc, &nat->trc[0])) {
            icc_native_free(nat);
            return NULL;
        }
        bool srgb_id = true;
        for (int v = 0; v < 256; ++v) {
            double lin = icc_curve_eval(&nat->trc[0], (double)v / 255.0);
            nat->trc8[0][v] = (float)lin;
            uint16_t q = to_u16(srgb_gamma(lin));
            nat->lut8[0][v] = q;
            Byte b8 = (Byte)((q + 128u) / 257u);
            nat->lut8_u8[0][v] = b8;
            if (b8 != (Byte)v) srgb_id = false;
        }
        nat->is_srgb_identity = srgb_id;
        return nat;
    }

    double rxyz[3], gxyz[3], bxyz[3];
    if (!sz_rxyz || !sz_gxyz || !sz_bxyz || !sz_rtrc || !sz_gtrc || !sz_btrc ||
        !icc_parse_xyz(p + off_rxyz, sz_rxyz, rxyz) || !icc_parse_xyz(p + off_gxyz, sz_gxyz, gxyz) ||
        !icc_parse_xyz(p + off_bxyz, sz_bxyz, bxyz) || !icc_parse_curve(p + off_rtrc, sz_rtrc, &nat->trc[0]) ||
        !icc_parse_curve(p + off_gtrc, sz_gtrc, &nat->trc[1]) ||
        !icc_parse_curve(p + off_btrc, sz_btrc, &nat->trc[2])) {
        icc_native_free(nat);
        return NULL;
    }

    // Verify primaries sum near ICC D50 PCS white (0.9642, 1.0, 0.8249)
    double sx = rxyz[0] + gxyz[0] + bxyz[0];
    double sy = rxyz[1] + gxyz[1] + bxyz[1];
    double sz_sum = rxyz[2] + gxyz[2] + bxyz[2];
    if (fabs(sx - 0.9642) > 0.05 || fabs(sy - 1.0) > 0.05 || fabs(sz_sum - 0.8249) > 0.05) {
        icc_native_free(nat);
        return NULL;
    }

    // Inverse of ICC sRGB D50-adapted primary matrix (D50 PCS -> linear sRGB)
    static const double d50_to_srgb[3][3] = {
        {3.1338561, -1.6168667, -0.4906146}, {-0.9787684, 1.9161415, 0.0334540}, {0.0719453, -0.2289914, 1.4052427}};
    const double *cols[3] = {rxyz, gxyz, bxyz};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            double v = d50_to_srgb[row][0] * cols[col][0] + d50_to_srgb[row][1] * cols[col][1] +
                       d50_to_srgb[row][2] * cols[col][2];
            nat->mat[row * 3 + col] = v;
            nat->mat_f[row * 3 + col] = (float)v;
        }
    }

    bool ident = true;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            if (fabs(nat->mat[row * 3 + col] - (row == col ? 1.0 : 0.0)) > 5e-4) ident = false;
    nat->is_identity_mat = ident;

    bool srgb_id = ident;
    for (int c = 0; c < 3; ++c) {
        for (int v = 0; v < 256; ++v) {
            double lin = icc_curve_eval(&nat->trc[c], (double)v / 255.0);
            nat->trc8[c][v] = (float)lin;
            if (ident) {
                uint16_t q = to_u16(srgb_gamma(lin));
                nat->lut8[c][v] = q;
                Byte b8 = (Byte)((q + 128u) / 257u);
                nat->lut8_u8[c][v] = b8;
                if (b8 != (Byte)v) srgb_id = false;
            }
        }
    }
    nat->is_srgb_identity = srgb_id;
    return nat;
}

static IccNative *icc_native_get(Bytes icc, int n)
{
    if (n != 1 && n != 3) return NULL;
#ifdef EMIPDF_NO_CACHE
    return icc_parse_matrix_trc(icc, n);
#else
    if (icc.len > ICC_CACHE_MAX_ENTRY) return icc_parse_matrix_trc(icc, n);
    uint64_t h = hash_bytes_full(icc);
    pthread_mutex_lock(&codec_lock);
    for (int i = 0; i < ICC_CACHE_SLOTS; ++i) {
        IccCacheEntry *e = &icc_cache[i];
        if (e->used && e->n == n && e->hash == h && e->len == icc.len &&
            (!icc.len || memcmp(e->bytes, icc.data, icc.len) == 0)) {
            e->stamp = ++icc_cache_clock;
            IccNative *res = e->native;
            if (res) ++res->refs;
            pthread_mutex_unlock(&codec_lock);
            return res;
        }
    }
    pthread_mutex_unlock(&codec_lock);

    IccNative *nat = icc_parse_matrix_trc(icc, n);
    Byte *copy = malloc(icc.len ? icc.len : 1);
    if (!copy) return nat;
    if (icc.len) memcpy(copy, icc.data, icc.len);

    pthread_mutex_lock(&codec_lock);
    if (!codec_atexit) {
        atexit(codec_shutdown);
        codec_atexit = true;
    }
    // Check if another thread inserted the same profile while we parsed
    for (int i = 0; i < ICC_CACHE_SLOTS; ++i) {
        IccCacheEntry *e = &icc_cache[i];
        if (e->used && e->n == n && e->hash == h && e->len == icc.len &&
            (!icc.len || memcmp(e->bytes, icc.data, icc.len) == 0)) {
            free(copy);
            icc_native_free(nat);
            e->stamp = ++icc_cache_clock;
            IccNative *res = e->native;
            if (res) ++res->refs;
            pthread_mutex_unlock(&codec_lock);
            return res;
        }
    }
    while (icc_cache_bytes + icc.len > ICC_CACHE_MAX_TOTAL) {
        int victim = -1;
        for (int i = 0; i < ICC_CACHE_SLOTS; ++i)
            if (icc_cache[i].used && (victim < 0 || icc_cache[i].stamp < icc_cache[victim].stamp)) victim = i;
        if (victim < 0) break;
        icc_cache_bytes -= icc_cache[victim].len;
        icc_native_drop_locked(icc_cache[victim].native);
        free(icc_cache[victim].bytes);
        icc_cache[victim] = (IccCacheEntry){0};
    }
    int slot = -1;
    for (int i = 0; i < ICC_CACHE_SLOTS; ++i) {
        if (!icc_cache[i].used) {
            slot = i;
            break;
        }
        if (slot < 0 || icc_cache[i].stamp < icc_cache[slot].stamp) slot = i;
    }
    if (icc_cache[slot].used) {
        icc_cache_bytes -= icc_cache[slot].len;
        icc_native_drop_locked(icc_cache[slot].native);
        free(icc_cache[slot].bytes);
        icc_cache[slot] = (IccCacheEntry){0};
    }
    IccCacheEntry *e = &icc_cache[slot];
    e->used = true;
    e->parsed_native = (nat != NULL);
    e->n = n;
    e->hash = h;
    e->stamp = ++icc_cache_clock;
    e->len = icc.len;
    e->bytes = copy;
    e->native = nat;
    if (nat) ++nat->refs;
    icc_cache_bytes += icc.len;
    pthread_mutex_unlock(&codec_lock);
    return nat;
#endif
}

static void icc_native_convert_u8_row(const IccNative *nat, const Byte *src, int w, uint16_t *dst)
{
    if (nat->n == 1) {
        const uint16_t *lut = nat->lut8[0];
        for (int x = 0; x < w; ++x) {
            uint16_t g = lut[src[x]];
            dst[3 * x + 0] = dst[3 * x + 1] = dst[3 * x + 2] = g;
        }
        return;
    }
    if (nat->is_identity_mat) {
        const uint16_t *l0 = nat->lut8[0], *l1 = nat->lut8[1], *l2 = nat->lut8[2];
        for (int x = 0; x < w; ++x) {
            dst[3 * x + 0] = l0[src[3 * x + 0]];
            dst[3 * x + 1] = l1[src[3 * x + 1]];
            dst[3 * x + 2] = l2[src[3 * x + 2]];
        }
        return;
    }
    const float *t0 = nat->trc8[0], *t1 = nat->trc8[1], *t2 = nat->trc8[2];
    const float *m = nat->mat_f;
    int x = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    __m256 m00 = _mm256_set1_ps(m[0]), m01 = _mm256_set1_ps(m[1]), m02 = _mm256_set1_ps(m[2]);
    __m256 m10 = _mm256_set1_ps(m[3]), m11 = _mm256_set1_ps(m[4]), m12 = _mm256_set1_ps(m[5]);
    __m256 m20 = _mm256_set1_ps(m[6]), m21 = _mm256_set1_ps(m[7]), m22 = _mm256_set1_ps(m[8]);
    for (; x + 8 <= w; x += 8) {
        const Byte *s = src + 3 * x;
        __m256 r = _mm256_set_ps(t0[s[21]], t0[s[18]], t0[s[15]], t0[s[12]], t0[s[9]], t0[s[6]], t0[s[3]], t0[s[0]]);
        __m256 g = _mm256_set_ps(t1[s[22]], t1[s[19]], t1[s[16]], t1[s[13]], t1[s[10]], t1[s[7]], t1[s[4]], t1[s[1]]);
        __m256 b = _mm256_set_ps(t2[s[23]], t2[s[20]], t2[s[17]], t2[s[14]], t2[s[11]], t2[s[8]], t2[s[5]], t2[s[2]]);
        __m256 or0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m00, r), _mm256_mul_ps(m01, g)), _mm256_mul_ps(m02, b));
        __m256 og0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m10, r), _mm256_mul_ps(m11, g)), _mm256_mul_ps(m12, b));
        __m256 ob0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m20, r), _mm256_mul_ps(m21, g)), _mm256_mul_ps(m22, b));
        float vr[8], vg[8], vb[8];
        _mm256_storeu_ps(vr, or0);
        _mm256_storeu_ps(vg, og0);
        _mm256_storeu_ps(vb, ob0);
        uint16_t *d = dst + 3 * x;
        for (int k = 0; k < 8; ++k) {
            d[3 * k + 0] = srgb_encode_u16_f(vr[k]);
            d[3 * k + 1] = srgb_encode_u16_f(vg[k]);
            d[3 * k + 2] = srgb_encode_u16_f(vb[k]);
        }
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    for (; x + 4 <= w; x += 4) {
        const Byte *s = src + 3 * x;
        float lr[4] = {t0[s[0]], t0[s[3]], t0[s[6]], t0[s[9]]};
        float lg[4] = {t1[s[1]], t1[s[4]], t1[s[7]], t1[s[10]]};
        float lb[4] = {t2[s[2]], t2[s[5]], t2[s[8]], t2[s[11]]};
        float32x4_t r = vld1q_f32(lr), g = vld1q_f32(lg), b = vld1q_f32(lb);
        float32x4_t or0 = vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(r, m[0]), g, m[1]), b, m[2]);
        float32x4_t og0 = vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(r, m[3]), g, m[4]), b, m[5]);
        float32x4_t ob0 = vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(r, m[6]), g, m[7]), b, m[8]);
        float vr[4], vg[4], vb[4];
        vst1q_f32(vr, or0);
        vst1q_f32(vg, og0);
        vst1q_f32(vb, ob0);
        uint16_t *d = dst + 3 * x;
        for (int k = 0; k < 4; ++k) {
            d[3 * k + 0] = srgb_encode_u16_f(vr[k]);
            d[3 * k + 1] = srgb_encode_u16_f(vg[k]);
            d[3 * k + 2] = srgb_encode_u16_f(vb[k]);
        }
    }
#endif
    for (; x < w; ++x) {
        float r = t0[src[3 * x + 0]], g = t1[src[3 * x + 1]], b = t2[src[3 * x + 2]];
        dst[3 * x + 0] = srgb_encode_u16_f(m[0] * r + m[1] * g + m[2] * b);
        dst[3 * x + 1] = srgb_encode_u16_f(m[3] * r + m[4] * g + m[5] * b);
        dst[3 * x + 2] = srgb_encode_u16_f(m[6] * r + m[7] * g + m[8] * b);
    }
}

static inline Byte srgb_encode_u8_f(float x) { return (Byte)((srgb_encode_u16_f(x) + 128u) / 257u); }

void codec_icc_apply_u8_inplace(const IccNative *nat, Byte *buf, int w)
{
    if (!nat || nat->is_srgb_identity || w <= 0) return;
    if (nat->n == 1) {
        const Byte *lut = nat->lut8_u8[0];
        for (int x = 0; x < w; ++x) buf[x] = lut[buf[x]];
        return;
    }
    if (nat->is_identity_mat) {
        const Byte *l0 = nat->lut8_u8[0], *l1 = nat->lut8_u8[1], *l2 = nat->lut8_u8[2];
        for (int x = 0; x < w; ++x) {
            buf[3 * x + 0] = l0[buf[3 * x + 0]];
            buf[3 * x + 1] = l1[buf[3 * x + 1]];
            buf[3 * x + 2] = l2[buf[3 * x + 2]];
        }
        return;
    }
    const float *t0 = nat->trc8[0], *t1 = nat->trc8[1], *t2 = nat->trc8[2];
    const float *m = nat->mat_f;
    int x = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    __m256 m00 = _mm256_set1_ps(m[0]), m01 = _mm256_set1_ps(m[1]), m02 = _mm256_set1_ps(m[2]);
    __m256 m10 = _mm256_set1_ps(m[3]), m11 = _mm256_set1_ps(m[4]), m12 = _mm256_set1_ps(m[5]);
    __m256 m20 = _mm256_set1_ps(m[6]), m21 = _mm256_set1_ps(m[7]), m22 = _mm256_set1_ps(m[8]);
    for (; x + 8 <= w; x += 8) {
        Byte *s = buf + 3 * x;
        __m256 r = _mm256_set_ps(t0[s[21]], t0[s[18]], t0[s[15]], t0[s[12]], t0[s[9]], t0[s[6]], t0[s[3]], t0[s[0]]);
        __m256 g = _mm256_set_ps(t1[s[22]], t1[s[19]], t1[s[16]], t1[s[13]], t1[s[10]], t1[s[7]], t1[s[4]], t1[s[1]]);
        __m256 b = _mm256_set_ps(t2[s[23]], t2[s[20]], t2[s[17]], t2[s[14]], t2[s[11]], t2[s[8]], t2[s[5]], t2[s[2]]);
        __m256 or0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m00, r), _mm256_mul_ps(m01, g)), _mm256_mul_ps(m02, b));
        __m256 og0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m10, r), _mm256_mul_ps(m11, g)), _mm256_mul_ps(m12, b));
        __m256 ob0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m20, r), _mm256_mul_ps(m21, g)), _mm256_mul_ps(m22, b));
        float vr[8], vg[8], vb[8];
        _mm256_storeu_ps(vr, or0);
        _mm256_storeu_ps(vg, og0);
        _mm256_storeu_ps(vb, ob0);
        for (int k = 0; k < 8; ++k) {
            s[3 * k + 0] = srgb_encode_u8_f(vr[k]);
            s[3 * k + 1] = srgb_encode_u8_f(vg[k]);
            s[3 * k + 2] = srgb_encode_u8_f(vb[k]);
        }
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    for (; x + 4 <= w; x += 4) {
        Byte *s = buf + 3 * x;
        float lr[4] = {t0[s[0]], t0[s[3]], t0[s[6]], t0[s[9]]};
        float lg[4] = {t1[s[1]], t1[s[4]], t1[s[7]], t1[s[10]]};
        float lb[4] = {t2[s[2]], t2[s[5]], t2[s[8]], t2[s[11]]};
        float32x4_t r = vld1q_f32(lr), g = vld1q_f32(lg), b = vld1q_f32(lb);
        float32x4_t or0 = vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(r, m[0]), g, m[1]), b, m[2]);
        float32x4_t og0 = vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(r, m[3]), g, m[4]), b, m[5]);
        float32x4_t ob0 = vmlaq_n_f32(vmlaq_n_f32(vmulq_n_f32(r, m[6]), g, m[7]), b, m[8]);
        float vr[4], vg[4], vb[4];
        vst1q_f32(vr, or0);
        vst1q_f32(vg, og0);
        vst1q_f32(vb, ob0);
        for (int k = 0; k < 4; ++k) {
            s[3 * k + 0] = srgb_encode_u8_f(vr[k]);
            s[3 * k + 1] = srgb_encode_u8_f(vg[k]);
            s[3 * k + 2] = srgb_encode_u8_f(vb[k]);
        }
    }
#endif
    for (; x < w; ++x) {
        float r = t0[buf[3 * x + 0]], g = t1[buf[3 * x + 1]], b = t2[buf[3 * x + 2]];
        buf[3 * x + 0] = srgb_encode_u8_f(m[0] * r + m[1] * g + m[2] * b);
        buf[3 * x + 1] = srgb_encode_u8_f(m[3] * r + m[4] * g + m[5] * b);
        buf[3 * x + 2] = srgb_encode_u8_f(m[6] * r + m[7] * g + m[8] * b);
    }
}

void codec_icc_release(IccNative *nat) { icc_native_drop(nat); }

static void icc_native_convert_batch(const IccNative *nat, const double *src, int count, uint16_t *dst)
{
    if (nat->n == 1) {
        for (int i = 0; i < count; ++i) {
            double lin = icc_curve_eval(&nat->trc[0], src[i]);
            uint16_t g = srgb_encode_u16_f((float)lin);
            dst[3 * i + 0] = dst[3 * i + 1] = dst[3 * i + 2] = g;
        }
        return;
    }
    const double *m = nat->mat;
    for (int i = 0; i < count; ++i) {
        double r = icc_curve_eval(&nat->trc[0], src[3 * i + 0]);
        double g = icc_curve_eval(&nat->trc[1], src[3 * i + 1]);
        double b = icc_curve_eval(&nat->trc[2], src[3 * i + 2]);
        if (nat->is_identity_mat) {
            dst[3 * i + 0] = srgb_encode_u16_f((float)r);
            dst[3 * i + 1] = srgb_encode_u16_f((float)g);
            dst[3 * i + 2] = srgb_encode_u16_f((float)b);
        } else {
            dst[3 * i + 0] = srgb_encode_u16_f((float)(m[0] * r + m[1] * g + m[2] * b));
            dst[3 * i + 1] = srgb_encode_u16_f((float)(m[3] * r + m[4] * g + m[5] * b));
            dst[3 * i + 2] = srgb_encode_u16_f((float)(m[6] * r + m[7] * g + m[8] * b));
        }
    }
}

static void bradford_map(const double v[3], double out[3])
{
    out[0] = 0.8951 * v[0] + 0.2664 * v[1] - 0.1614 * v[2];
    out[1] = -0.7502 * v[0] + 1.7135 * v[1] + 0.0367 * v[2];
    out[2] = 0.0389 * v[0] - 0.0685 * v[1] + 1.0296 * v[2];
}

static inline void xyz_to_srgb_u16(const double xyz[3], const double scale[3], uint16_t out[3])
{
    double lms[3];
    bradford_map(xyz, lms);
    double l = lms[0] * scale[0], m = lms[1] * scale[1], s = lms[2] * scale[2];
    double X = 0.9869929 * l - 0.1470543 * m + 0.1599627 * s;
    double Y = 0.4323053 * l + 0.5183603 * m + 0.0492912 * s;
    double Z = -0.0085287 * l + 0.0400428 * m + 0.9684867 * s;
    out[0] = srgb_encode_u16_f((float)(3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z));
    out[1] = srgb_encode_u16_f((float)(-0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z));
    out[2] = srgb_encode_u16_f((float)(0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z));
}

static bool init_bradford(const double wp[3], double scale[3])
{
    if (!(wp[0] > 0 && wp[1] == 1 && wp[2] > 0 && wp[0] <= 10 && wp[2] <= 10)) return false;
    double src[3], dst[3];
    bradford_map(wp, src);
    bradford_map((double[]){0.95047, 1.0, 1.08883}, dst);
    for (int i = 0; i < 3; ++i) {
        if (src[i] < 1e-6) return false;
        scale[i] = dst[i] / src[i];
    }
    return true;
}

static void image_cs_drop(ImageCS *cs)
{
    if (!cs || --cs->refs) return;
    discard(&cs->icc_bytes);
    icc_native_drop(cs->icc_native);
    pdf_func_free(cs->tint);
    image_cs_drop(cs->alt);
    mem_free(cs);
}

static bool cs_convert_batch(const ImageCS *cs, const double *src, int count, uint16_t *dst_rgb, fz_context *ctx,
                             fz_colorspace *fz_cs, Reckoner *r)
{
    switch (cs->kind) {
    case CS_GRAY:
        for (int i = 0; i < count; ++i) {
            uint16_t g = to_u16(src[i]);
            dst_rgb[3 * i] = dst_rgb[3 * i + 1] = dst_rgb[3 * i + 2] = g;
        }
        return true;
    case CS_RGB:
        for (int i = 0; i < count; ++i) {
            dst_rgb[3 * i + 0] = to_u16(src[3 * i + 0]);
            dst_rgb[3 * i + 1] = to_u16(src[3 * i + 1]);
            dst_rgb[3 * i + 2] = to_u16(src[3 * i + 2]);
        }
        return true;
    case CS_CALGRAY:
        pthread_once(&srgb_enc_once, init_srgb_enc_lut);
        for (int i = 0; i < count; ++i) {
            double a = pow(clamp01(src[i]), cs->gamma[0]);
            double xyz[3] = {cs->white[0] * a, cs->white[1] * a, cs->white[2] * a};
            xyz_to_srgb_u16(xyz, cs->bradford_scale, dst_rgb + 3 * i);
        }
        return true;
    case CS_CALRGB:
        pthread_once(&srgb_enc_once, init_srgb_enc_lut);
        for (int i = 0; i < count; ++i) {
            double a = pow(clamp01(src[3 * i + 0]), cs->gamma[0]);
            double b = pow(clamp01(src[3 * i + 1]), cs->gamma[1]);
            double c = pow(clamp01(src[3 * i + 2]), cs->gamma[2]);
            double xyz[3] = {cs->mat[0] * a + cs->mat[3] * b + cs->mat[6] * c,
                             cs->mat[1] * a + cs->mat[4] * b + cs->mat[7] * c,
                             cs->mat[2] * a + cs->mat[5] * b + cs->mat[8] * c};
            xyz_to_srgb_u16(xyz, cs->bradford_scale, dst_rgb + 3 * i);
        }
        return true;
    case CS_LAB:
        pthread_once(&srgb_enc_once, init_srgb_enc_lut);
        for (int i = 0; i < count; ++i) {
            double y = (clamp_range(src[3 * i + 0], 0, 100) + 16.0) / 116.0;
            double a = clamp_range(src[3 * i + 1], cs->lab_range[0], cs->lab_range[1]);
            double b = clamp_range(src[3 * i + 2], cs->lab_range[2], cs->lab_range[3]);
            double tx = y + a / 500.0, tz = y - b / 200.0;
            double gx = tx > 6.0 / 29.0 ? tx * tx * tx : (108.0 / 841.0) * (tx - 4.0 / 29.0);
            double gy = y > 6.0 / 29.0 ? y * y * y : (108.0 / 841.0) * (y - 4.0 / 29.0);
            double gz = tz > 6.0 / 29.0 ? tz * tz * tz : (108.0 / 841.0) * (tz - 4.0 / 29.0);
            double xyz[3] = {cs->white[0] * gx, gy, cs->white[2] * gz};
            xyz_to_srgb_u16(xyz, cs->bradford_scale, dst_rgb + 3 * i);
        }
        return true;
    case CS_CMYK:
    case CS_ICC: {
        if (cs->press) {
            for (int i = 0; i < count; ++i) {
                double rgb[3];
                press_color(cs->press, src + 4 * i, rgb);
                for (int j = 0; j < 3; ++j) dst_rgb[3 * i + j] = to_u16(rgb[j]);
            }
            return true;
        }
        if (cs->icc_native) {
            icc_native_convert_batch(cs->icc_native, src, count, dst_rgb);
            return true;
        }
        if (!ctx || !fz_cs) return false;
        fz_colorspace *rgb_cs = fz_device_rgb(ctx);
        int n = cs->n;
        bool cok = true;
        fz_var(cok);
        fz_try(ctx)
        {
            for (int i = 0; i < count; ++i) {
                float sv[4], dv[3];
                for (int c = 0; c < n; ++c) sv[c] = (float)src[i * n + c];
                fz_convert_color(ctx, fz_cs, sv, rgb_cs, dv, NULL, fz_default_color_params);
                dst_rgb[3 * i + 0] = to_u16(dv[0]);
                dst_rgb[3 * i + 1] = to_u16(dv[1]);
                dst_rgb[3 * i + 2] = to_u16(dv[2]);
            }
        }
        fz_catch(ctx)
        {
            fz_report_error(ctx);
            cok = false;
        }
        return cok;
    }
    case CS_SEP:
        if (cs->sep_all) {
            for (int i = 0; i < count; ++i) {
                uint16_t g = to_u16(1.0 - clamp01(src[i]));
                dst_rgb[3 * i] = dst_rgb[3 * i + 1] = dst_rgb[3 * i + 2] = g;
            }
            return true;
        }
        /* fall through */
    case CS_DEVN: {
        double *alt_buf = mem_new((size_t)count * (size_t)cs->alt->n, sizeof(double));
        if (!alt_buf) return false;
        bool ok = true;
        for (int i = 0; ok && i < count; ++i)
            ok = pdf_func_eval(cs->tint, src + i * cs->n, alt_buf + i * cs->alt->n, r);
        if (ok) ok = cs_convert_batch(cs->alt, alt_buf, count, dst_rgb, ctx, fz_cs, r);
        mem_free(alt_buf);
        return ok;
    }
    default: return false;
    }
}

// Must be called with codec_lock held and ctx == codec_ctx.
static fz_colorspace *make_fz_cs_locked(fz_context *ctx, const ImageCS *cs)
{
    if (!ctx || !cs) return NULL;
    if (cs->kind == CS_CMYK) return fz_keep_colorspace(ctx, fz_device_cmyk(ctx));
    if (cs->kind == CS_ICC) {
        Bytes b = bytes(&cs->icc_bytes);
#ifndef EMIPDF_NO_CACHE
        uint64_t h = hash_bytes_full(b);
        for (int i = 0; i < FITZ_ICC_SLOTS; ++i) {
            FitzIccEntry *e = &fitz_icc_cache[i];
            if (e->used && e->n == cs->icc_n && e->hash == h && e->len == b.len &&
                (!b.len || memcmp(e->bytes, b.data, b.len) == 0)) {
                e->stamp = ++fitz_icc_clock;
                return fz_keep_colorspace(ctx, e->cs);
            }
        }
#endif
        enum fz_colorspace_type t = cs->icc_n == 1   ? FZ_COLORSPACE_GRAY
                                    : cs->icc_n == 3 ? FZ_COLORSPACE_RGB
                                                     : FZ_COLORSPACE_CMYK;
        int flags = cs->icc_n == 4 ? FZ_COLORSPACE_HAS_CMYK : 0;
        fz_buffer *buf = fz_new_buffer_from_shared_data(ctx, b.data, b.len);
        fz_colorspace *res = NULL;
        fz_var(res);
        fz_try(ctx) res = fz_new_icc_colorspace(ctx, t, flags, "ICC", buf);
        fz_always(ctx) fz_drop_buffer(ctx, buf);
        fz_catch(ctx)
        {
            fz_report_error(ctx);
            res = NULL;
        }
        if (!res) {
            res = cs->icc_n == 1   ? fz_keep_colorspace(ctx, fz_device_gray(ctx))
                  : cs->icc_n == 3 ? fz_keep_colorspace(ctx, fz_device_rgb(ctx))
                                   : fz_keep_colorspace(ctx, fz_device_cmyk(ctx));
        }
#ifndef EMIPDF_NO_CACHE
        if (res && b.len <= (1u << 20)) {
            Byte *copy = malloc(b.len ? b.len : 1);
            if (copy) {
                if (b.len) memcpy(copy, b.data, b.len);
                int slot = -1;
                for (int i = 0; i < FITZ_ICC_SLOTS; ++i) {
                    if (!fitz_icc_cache[i].used) {
                        slot = i;
                        break;
                    }
                    if (slot < 0 || fitz_icc_cache[i].stamp < fitz_icc_cache[slot].stamp) slot = i;
                }
                if (fitz_icc_cache[slot].used) {
                    fz_drop_colorspace(ctx, fitz_icc_cache[slot].cs);
                    free(fitz_icc_cache[slot].bytes);
                }
                fitz_icc_cache[slot] = (FitzIccEntry){.used = true,
                                                      .n = cs->icc_n,
                                                      .hash = h,
                                                      .stamp = ++fitz_icc_clock,
                                                      .len = b.len,
                                                      .bytes = copy,
                                                      .cs = fz_keep_colorspace(ctx, res)};
            }
        }
#endif
        return res;
    }
    if ((cs->kind == CS_SEP || cs->kind == CS_DEVN) && cs->alt) return make_fz_cs_locked(ctx, cs->alt);
    return NULL;
}

static bool cs_needs_fitz(const ImageCS *cs)
{
    if (!cs) return false;
    if (cs->kind == CS_ICC) return !cs->icc_native && !cs->press;
    if ((cs->kind == CS_SEP || cs->kind == CS_DEVN) && cs->alt) return cs_needs_fitz(cs->alt);
    return false;
}

// A few colours, with the library where it has to help.
static bool cs_convert(const ImageCS *cs, const double *src, int count, uint16_t *rgb)
{
    Reckoner reckoner = {0};
    bool ok = false, threw = false;
    if (!cs_needs_fitz(cs)) {
        ok = cs_convert_batch(cs, src, count, rgb, NULL, NULL, &reckoner);
        registers_drop(reckoner.bank);
        return ok;
    }
    pthread_mutex_lock(&codec_lock);
    fz_context *ctx = codec_ctx_ensure_locked();
    fz_colorspace *fz_cs = ctx ? make_fz_cs_locked(ctx, cs) : NULL;
    if (fz_cs) {
        fz_var(ok);
        fz_var(threw);
        fz_var(reckoner);
        fz_try(ctx) ok = cs_convert_batch(cs, src, count, rgb, ctx, fz_cs, &reckoner);
        fz_always(ctx) fz_drop_colorspace(ctx, fz_cs);
        fz_catch(ctx)
        {
            fz_report_error(ctx);
            ok = false;
            threw = true;
        }
        if (threw) codec_ctx_reset_locked();
    }
    pthread_mutex_unlock(&codec_lock);
    registers_drop(reckoner.bank);
    return ok;
}

static ImageCS *image_cs_open(File *f, Obj space, int bits, int depth);

static bool alternate_load(File *f, Obj space, ImageCS *cs, int depth)
{
    cs->alt = image_cs_open(f, item(space, 2), 8, depth + 1);
    if (!cs->alt) return false;
    cs->tint = tint_load(f, item(space, 3), &cs->tint_bytes);
    return cs->tint && cs->tint->m == cs->n && cs->tint->n == cs->alt->n;
}

// What it leaves of a space that it refuses can be dropped.
static bool image_cs_load(File *f, Obj space, int bits, ImageCS *cs, int depth)
{
    if (name(space, "DeviceGray") || name(space, "G")) {
        cs->kind = CS_GRAY;
        cs->n = 1;
        cs->default_decode[0] = 0;
        cs->default_decode[1] = 1;
        return true;
    }
    if (name(space, "DeviceRGB") || name(space, "RGB")) {
        cs->kind = CS_RGB;
        cs->n = 3;
        for (int c = 0; c < 3; ++c) {
            cs->default_decode[2 * c] = 0;
            cs->default_decode[2 * c + 1] = 1;
        }
        return true;
    }
    if (name(space, "DeviceCMYK") || name(space, "CMYK")) {
        cs->kind = CS_CMYK;
        cs->n = 4;
        cs->press = press_open(f, (Obj){0});
        for (int c = 0; c < 4; ++c) {
            cs->default_decode[2 * c] = 0;
            cs->default_decode[2 * c + 1] = 1;
        }
        return true;
    }
    if (space.kind != ARRAY) return false;
    Obj type = resolve(f, item(space, 0));

    if (name(type, "CalGray")) {
        Obj dict = resolve(f, item(space, 1));
        if (dict.kind != DICT) return false;
        double wp[3] = {0}, bp[3] = {0};
        if (!numbers(get(f, dict, "WhitePoint"), wp, 3) || !init_bradford(wp, cs->bradford_scale)) return false;
        Obj bpo = get(f, dict, "BlackPoint");
        if (bpo.kind && !numbers(bpo, bp, 3)) return false;
        Obj go = get(f, dict, "Gamma");
        double g = go.kind == NUMBER ? go.num : 1.0;
        if (!(g > 0 && g < 100)) return false;
        cs->kind = CS_CALGRAY;
        cs->n = 1;
        memcpy(cs->white, wp, sizeof wp);
        cs->gamma[0] = g;
        cs->default_decode[0] = 0;
        cs->default_decode[1] = 1;
        return true;
    }
    if (name(type, "CalRGB")) {
        Obj dict = resolve(f, item(space, 1));
        if (dict.kind != DICT) return false;
        double wp[3] = {0}, bp[3] = {0};
        if (!numbers(get(f, dict, "WhitePoint"), wp, 3) || !init_bradford(wp, cs->bradford_scale)) return false;
        Obj bpo = get(f, dict, "BlackPoint");
        if (bpo.kind && !numbers(bpo, bp, 3)) return false;
        cs->gamma[0] = cs->gamma[1] = cs->gamma[2] = 1.0;
        Obj go = get(f, dict, "Gamma");
        if (go.kind && !numbers(go, cs->gamma, 3)) return false;
        for (int i = 0; i < 3; ++i)
            if (!(cs->gamma[i] > 0 && cs->gamma[i] < 100)) return false;
        double ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        memcpy(cs->mat, ident, sizeof ident);
        Obj mo = get(f, dict, "Matrix");
        if (mo.kind && !numbers(mo, cs->mat, 9)) return false;
        cs->kind = CS_CALRGB;
        cs->n = 3;
        memcpy(cs->white, wp, sizeof wp);
        for (int c = 0; c < 3; ++c) {
            cs->default_decode[2 * c] = 0;
            cs->default_decode[2 * c + 1] = 1;
        }
        return true;
    }
    if (name(type, "Lab")) {
        Obj dict = resolve(f, item(space, 1));
        if (dict.kind != DICT) return false;
        double wp[3] = {0}, bp[3] = {0};
        if (!numbers(get(f, dict, "WhitePoint"), wp, 3) || !init_bradford(wp, cs->bradford_scale)) return false;
        Obj bpo = get(f, dict, "BlackPoint");
        if (bpo.kind && !numbers(bpo, bp, 3)) return false;
        cs->lab_range[0] = -100;
        cs->lab_range[1] = 100;
        cs->lab_range[2] = -100;
        cs->lab_range[3] = 100;
        Obj ro = get(f, dict, "Range");
        if (ro.kind && !numbers(ro, cs->lab_range, 4)) return false;
        for (int i = 0; i < 4; i += 2)
            if (!(cs->lab_range[i] <= cs->lab_range[i + 1] && cs->lab_range[i] >= -10000 &&
                  cs->lab_range[i + 1] <= 10000))
                return false;
        cs->kind = CS_LAB;
        cs->n = 3;
        memcpy(cs->white, wp, sizeof wp);
        cs->default_decode[0] = 0;
        cs->default_decode[1] = 100;
        cs->default_decode[2] = cs->lab_range[0];
        cs->default_decode[3] = cs->lab_range[1];
        cs->default_decode[4] = cs->lab_range[2];
        cs->default_decode[5] = cs->lab_range[3];
        return true;
    }
    if (name(type, "ICCBased")) {
        Obj stm = resolve(f, item(space, 1));
        if (stm.kind != DICT) return false;
        size_t icc_n;
        if (!natural(get(f, stm, "N"), 4, &icc_n) || (icc_n != 1 && icc_n != 3 && icc_n != 4)) return false;
        cs->profile = stm;
        if (icc_n == 4) cs->press = press_open(f, stm);
        if (!cs->press && !decode_aux_stream(f, stm, &cs->icc_bytes, 16u << 20)) return false;
        cs->kind = CS_ICC;
        cs->n = cs->icc_n = (int)icc_n;
        cs->icc_native = icc_native_get(bytes(&cs->icc_bytes), cs->icc_n);
        for (int c = 0; c < cs->n; ++c) {
            cs->default_decode[2 * c] = 0;
            cs->default_decode[2 * c + 1] = 1;
        }
        Obj ro = get(f, stm, "Range");
        if (ro.kind && !word(ro, "null")) {
            int got = 0;
            if (!read_num_array(f, ro, cs->default_decode, 8, &got) || got != 2 * cs->n) return false;
        }
        if (cs->icc_native) discard(&cs->icc_bytes);
        // A profile that leaves all levels as they are is no work.
        if (bits <= 8 && cs->icc_native && cs->icc_native->is_srgb_identity) cs->kind = cs->n == 3 ? CS_RGB : CS_GRAY;
        return true;
    }
    if (name(type, "Indexed") || name(type, "I")) {
        if (depth > 0 || (bits != 1 && bits != 2 && bits != 4 && bits != 8)) return false;
        size_t hival;
        if (!natural(resolve(f, item(space, 2)), 255, &hival)) return false;
        ImageCS *base = image_cs_open(f, item(space, 1), 8, depth + 1);
        if (!base) return false;
        if (base->kind == CS_NONE) {
            image_cs_drop(base);
            cs->kind = CS_NONE;
            cs->n = 1;
            return true;
        }
        Obj lookup = resolve(f, item(space, 3));
        Buffer table = {0};
        size_t need = (size_t)base->n * (hival + 1);
        bool ok = lookup.kind == STRING ? unquote(lookup, &table, 4096)
                                        : lookup.kind == DICT && decode_aux_stream(f, lookup, &table, 65536);
        ok = ok && table.len >= need;
        if (ok) {
            double vals[256 * 8];
            for (size_t j = 0; j < need; ++j) {
                const double *range = base->default_decode + 2 * (j % (size_t)base->n);
                vals[j] = range[0] + (range[1] - range[0]) * (table.data[j] / 255.0);
            }
            ok = cs_convert(base, vals, (int)hival + 1, &cs->palette[0][0]);
        }
        discard(&table);
        image_cs_drop(base);
        if (!ok) return false;
        cs->kind = CS_INDEXED;
        cs->n = 1;
        cs->hival = (int)hival;
        cs->default_decode[0] = 0;
        cs->default_decode[1] = (double)((1u << bits) - 1u);
        return true;
    }
    if (name(type, "Separation")) {
        Obj cname = resolve(f, item(space, 1));
        if (cname.kind != NAME) return false;
        if (name(cname, "None")) {
            cs->kind = CS_NONE;
            cs->n = 1;
            return true;
        }
        cs->kind = CS_SEP;
        cs->n = 1;
        cs->default_decode[0] = 0;
        cs->default_decode[1] = 1;
        if (name(cname, "All")) {
            cs->sep_all = true;
            return true;
        }
        return alternate_load(f, space, cs, depth);
    }
    if (name(type, "DeviceN")) {
        Obj names = resolve(f, item(space, 1));
        if (names.kind != ARRAY) return false;
        Lexer ns = elements(names);
        int cnt = 0;
        bool all_none = true;
        for (;;) {
            Obj cn = resolve(f, object(&ns));
            if (!cn.kind) break;
            if (cn.kind != NAME || cnt >= 8) return false;
            if (!name(cn, "None")) all_none = false;
            ++cnt;
        }
        if (cnt < 1) return false;
        if (all_none) {
            cs->kind = CS_NONE;
            cs->n = cnt;
            return true;
        }
        cs->kind = CS_DEVN;
        cs->n = cnt;
        for (int c = 0; c < cnt; ++c) {
            cs->default_decode[2 * c] = 0;
            cs->default_decode[2 * c + 1] = 1;
        }
        return alternate_load(f, space, cs, depth);
    }
    return false;
}

// The colour spaces of pictures, with their profiles, palettes and functions, are read once for a document.
enum { MOST_SPACES = 64, MOST_SPACE_BYTES = 32 << 20, DEEPEST_SPACE = 4 };
typedef struct {
    struct {
        Bytes text;
        int bits;
        ImageCS *cs;
    } kept[MOST_SPACES];  // the text stays in the file
    unsigned next, count;
} Spaces;

// The profiles and the tables of a space and of those below it.
static size_t space_bytes(const ImageCS *cs)
{
    size_t sum = 0;
    for (; cs; cs = cs->alt) sum += cs->icc_bytes.len + cs->tint_bytes;
    return sum;
}

#ifndef EMIPDF_NO_CACHE
static int spaces_below(const ImageCS *cs)
{
    int n = 0;
    while ((cs = cs->alt)) ++n;
    return n;
}
#endif

static void oldest_out(Spaces *s) { image_cs_drop(s->kept[(s->next - s->count--) % MOST_SPACES].cs); }

static void make_room(Spaces *s, size_t sum)
{
    for (unsigned i = 1; i <= s->count; ++i) sum += space_bytes(s->kept[(s->next - i) % MOST_SPACES].cs);
    while (s->count && sum > MOST_SPACE_BYTES) {
        sum -= space_bytes(s->kept[(s->next - s->count) % MOST_SPACES].cs);
        oldest_out(s);
    }
}

static void spaces_drop(void *at)
{
    Spaces *s = at;
    while (s->count) oldest_out(s);
    mem_free(s);
}

static ImageCS *image_cs_find(File *f, Obj space, int bits, int depth)
{
    Kept *place = file_spaces(f);
    if (!place->at) *place = (Kept){.at = mem_zero(1, sizeof(Spaces)), .drop = spaces_drop};
    Spaces *s = place->at;
    if (!s) return NULL;
#ifndef EMIPDF_NO_CACHE
    for (unsigned i = 1; i <= s->count; ++i) {
        ImageCS *cs = s->kept[(s->next - i) % MOST_SPACES].cs;
        const Bytes text = s->kept[(s->next - i) % MOST_SPACES].text;
        if (s->kept[(s->next - i) % MOST_SPACES].bits == bits && text.len == space.raw.len &&
            !memcmp(text.data, space.raw.data, text.len))
            return (depth && cs->kind == CS_INDEXED) || depth + spaces_below(cs) > DEEPEST_SPACE ? NULL : cs;
    }
#endif
    ImageCS *cs = mem_zero(1, sizeof *cs);
    if (!cs) return NULL;
    cs->refs = 1;
    if (!image_cs_load(f, space, bits, cs, depth)) {
        image_cs_drop(cs);
        return NULL;
    }
    if (s->count == MOST_SPACES) oldest_out(s);
    make_room(s, space_bytes(cs));
    s->kept[s->next % MOST_SPACES].text = space.raw;
    s->kept[s->next % MOST_SPACES].bits = bits;
    s->kept[s->next++ % MOST_SPACES].cs = cs;
    ++s->count;
    return cs;
}

// It is to be closed, or dropped by whoever holds the lock of the file.
static ImageCS *image_cs_open(File *f, Obj space, int bits, int depth)
{
    if (depth > DEEPEST_SPACE) return NULL;
    space = resolve(f, space);
    if (space.kind == ARRAY && !item(space, 1).kind && item(space, 0).kind) space = resolve(f, item(space, 0));
    const bool shared = file_enter(f);
    ImageCS *cs = image_cs_find(f, space, bits, depth);
    if (cs) ++cs->refs;
    file_leave(f, shared);
    return cs;
}

static void image_cs_close(File *f, ImageCS *cs)
{
    const bool shared = file_enter(f);
    image_cs_drop(cs);
    file_leave(f, shared);
}

// The curves and the matrix of a profile for one or three components from 0 to 1.
IccNative *codec_icc_acquire(File *f, Obj space, int *n)
{
    ImageCS *cs = image_cs_open(f, space, 8, 0);
    if (!cs) return NULL;
    IccNative *native = cs->icc_native;
    for (int c = 0; c < cs->n; ++c)
        if (cs->default_decode[2 * c] != 0 || cs->default_decode[2 * c + 1] != 1) native = NULL;
    *n = cs->n;
    if (native) {
        pthread_mutex_lock(&codec_lock);
        ++native->refs;
        pthread_mutex_unlock(&codec_lock);
    }
    image_cs_close(f, cs);
    return native;
}

// =========================================================================
// 6. Unpacking, Matte, Masking, and Full Image Loader
// =========================================================================

static inline unsigned unpack_sample(const Byte *row, int idx, int bits)
{
    if (bits == 8) return row[idx];
    if (bits == 16) return ((unsigned)row[2 * idx] << 8) | row[2 * idx + 1];
    int bit = idx * bits;
    return (row[bit >> 3] >> (8 - bits - (bit & 7))) & ((1u << bits) - 1u);
}

// Eight samples of one bit are read at once, up to the last one.
static bool pad(Buffer *raw)
{
    static const Byte ahead[8];
    if (append(raw, ahead, sizeof ahead, SIZE_MAX)) return true;
    discard(raw);
    return false;
}

typedef struct {
    const Byte *raw;
    size_t stride, w, h;
    int bits;
    double from, step;    // the opacity of a sample of 16 bits
    uint16_t level[256];  // and of one with fewer
    uint16_t *alpha;
} MaskJob;

static bool mask_band(void *arg, int band, int slot)
{
    (void)slot;
    const MaskJob *j = arg;
    for (size_t y = (size_t)band * 64; y < j->h && y < (size_t)band * 64 + 64; ++y) {
        const Byte *row = j->raw + y * j->stride;
        uint16_t *out = j->alpha + y * j->w;
        if (j->bits == 8)
            for (size_t x = 0; x < j->w; ++x) out[x] = j->level[row[x]];
        else if (j->bits < 8)
            for (size_t x = 0; x < j->w; ++x) out[x] = j->level[unpack_sample(row, (int)x, j->bits)];
        else
            for (size_t x = 0; x < j->w; ++x)
                out[x] = to_u16(clamp01(j->from + j->step * unpack_sample(row, (int)x, j->bits)));
    }
    return true;
}

static bool load_mask_object(File *f, Obj d, bool is_smask, DecodedMask *mask, double *matte_out, int matte_n,
                             bool *has_matte)
{
    *mask = (DecodedMask){0};
    if (has_matte) *has_matte = false;
    d = resolve(f, d);
    if (d.kind != DICT || !name(get(f, d, "Subtype"), "Image")) return false;
    size_t w, h, bits = 1;
    if (!natural(get(f, d, "Width"), 32768, &w) || !natural(get(f, d, "Height"), 32768, &h) || !w || !h ||
        w * h > MAX_PACKED_PIXELS)
        return false;
    if (is_smask) {
        Obj cs = unwrap_single(f, get(f, d, "ColorSpace"));
        if (cs.kind && !name(cs, "DeviceGray") && !name(cs, "G")) return false;
        if (!natural(get(f, d, "BitsPerComponent"), 16, &bits) ||
            (bits != 1 && bits != 2 && bits != 4 && bits != 8 && bits != 16))
            return false;
    } else {
        if (!word(get(f, d, "ImageMask"), "true")) return false;
        Obj b = get(f, d, "BitsPerComponent");
        if (b.kind && b.num != 1) return false;
        bits = 1;
    }
    double decode[2] = {0, 1};
    Obj dec = get(f, d, "Decode");
    if (dec.kind && !word(dec, "null")) {
        if (!numbers(dec, decode, 2)) return false;
        if (!is_smask && !((decode[0] == 0 && decode[1] == 1) || (decode[0] == 1 && decode[1] == 0))) return false;
    }
    if (is_smask && has_matte && matte_out && matte_n > 0) {
        Obj mo = get(f, d, "Matte");
        if (mo.kind && !word(mo, "null")) {
            int got = 0;
            if (!read_num_array(f, mo, matte_out, matte_n, &got) || got != matte_n) return false;
            *has_matte = true;
        }
    }
    uint16_t two[2];
    for (int v = 0; v < 2; ++v) two[v] = is_smask ? to_u16(clamp01(decode[v])) : v == (int)decode[0] ? 65535 : 0;
    const bool packed = bits == 1 && (!two[0] || !two[1]);
    if (!packed && w * h > MAX_IMAGE_PIXELS) return false;

    Buffer raw = {0};
    bool is_jpx = false, is_empty = false;
    if (!decode_image_stream(f, d, (int)w, (int)h, 1, (int)bits, &raw, &is_jpx, &is_empty)) {
        discard(&raw);
        return false;
    }
    if (is_jpx || is_empty) {
        discard(&raw);
        return false;
    }
    size_t stride = (w * bits + 7) / 8;
    if (raw.len < stride * h) {
        discard(&raw);
        return false;
    }

    mask->w = (int)w;
    mask->h = (int)h;
    if (packed) {
        if (!pad(&raw)) return false;
        mask->bits = raw.data;
        mask->stride = stride;
        memcpy(mask->two, two, sizeof two);
        return true;
    }

    MaskJob job = {.raw = raw.data, .stride = stride, .w = w, .h = h, .bits = (int)bits};
    const double maxv = (double)((1u << bits) - 1u);
    job.from = decode[0];
    job.step = (decode[1] - decode[0]) / maxv;
    for (unsigned v = 0; bits <= 8 && v < 1u << bits; ++v)
        job.level[v] = to_u16(clamp01(decode[0] + (decode[1] - decode[0]) * ((double)v / maxv)));
    // Many programs write a mask with every picture, also if it hides nothing.
    if (bits == 8 && job.level[raw.data[0]] == 65535 && !memcmp(raw.data, raw.data + 1, w * h - 1)) {
        *mask = (DecodedMask){0};
        if (has_matte) *has_matte = false;
        discard(&raw);
        return true;
    }
    uint16_t *alpha = job.alpha = mem_new(w * h, sizeof *alpha);
    if (!alpha) {
        discard(&raw);
        return false;
    }
    bool ok = parallel(w * h >= 1u << 16 ? file_pool(f) : NULL, (int)((h + 63) / 64), mask_band, &job);
    discard(&raw);
    if (ok) mask->alpha = alpha;
    else mem_free(alpha);
    return ok;
}

// The samples of our own decoder as they are, if they are just the colours of the space.
static fz_pixmap *jpx_colors(fz_context *ctx, JpxPicture *q, fz_colorspace *space)
{
    if (!space) space = q->inks == 1 ? fz_device_gray(ctx) : q->inks == 3 ? fz_device_rgb(ctx) : NULL;
    if (!q->samples.data || !space || q->n != q->inks || q->inks != fz_colorspace_n(ctx, space) ||
        q->colors != JPX_PLAIN || q->x0 || q->y0)
        return NULL;
    return fz_new_pixmap_with_data(ctx, space, q->w, q->h, NULL, 0, q->w * q->n, q->samples.data);
}

// The bytes of a profile that is only known by its press so far. Not inline: gcc then takes ok for
// something that longjmp() might clobber.
static __attribute__((noinline)) bool profile_load(File *f, ImageCS *cs)
{
    const bool shared = file_enter(f);
    const bool ok = cs->kind != CS_ICC || !cs->press || cs->icc_bytes.len ||
                    decode_aux_stream(f, cs->profile, &cs->icc_bytes, 16u << 20);
    if (!ok) discard(&cs->icc_bytes);
    make_room(file_spaces(f)->at, 0);
    file_leave(f, shared);
    return ok;
}

// own: from our own decoder, if that reads it. It is given back here. Not for
// pictures with a palette. pdf_cs: NULL if the space is in the data.
static bool load_jpx_image(File *f, Bytes jpx_bytes, JpxPicture *own, int w, int h, DecodedImage *img, ImageCS *pdf_cs,
                           bool has_decode, const double *decode, int smask_in_data)
{
    const bool use_pdf_cs = pdf_cs != NULL;
    if (use_pdf_cs && !profile_load(f, pdf_cs)) {
        discard(&own->samples);
        return false;
    }

    pthread_mutex_lock(&codec_lock);
    fz_context *ctx = codec_ctx_ensure_locked();
    if (!ctx) {
        pthread_mutex_unlock(&codec_lock);
        discard(&own->samples);
        return false;
    }

    fz_colorspace *fz_in = NULL;
    bool use_native_icc = use_pdf_cs && pdf_cs->kind == CS_ICC && pdf_cs->icc_native != NULL;
    if (use_pdf_cs) {
        if (pdf_cs->kind == CS_GRAY || (use_native_icc && pdf_cs->n == 1))
            fz_in = fz_keep_colorspace(ctx, fz_device_gray(ctx));
        else if (pdf_cs->kind == CS_RGB || (use_native_icc && pdf_cs->n == 3))
            fz_in = fz_keep_colorspace(ctx, fz_device_rgb(ctx));
        else if (pdf_cs->kind == CS_CMYK || pdf_cs->kind == CS_ICC) fz_in = make_fz_cs_locked(ctx, pdf_cs);
    }

    Reckoner reckoner = {0};
    fz_pixmap *pix = NULL, *rgb_pix = NULL, *bare = NULL;
    uint16_t *alpha = NULL;
    bool ok = false, threw = false;
    fz_var(pix);
    fz_var(rgb_pix);
    fz_var(bare);
    fz_var(alpha);
    fz_var(ok);
    fz_var(threw);
    fz_var(reckoner);
    fz_try(ctx)
    {
        pix = jpx_colors(ctx, own, fz_in);
        if (!pix) pix = fz_load_jpx(ctx, jpx_bytes.data, jpx_bytes.len, fz_in);
        if (pix && pix->w == w && pix->h == h) {
            int comp = pix->n - pix->alpha;
            if (use_pdf_cs && comp != pdf_cs->n) {
                ok = false;
            } else {
                // Handle optional alpha embedded in JPX
                if (pix->alpha && (smask_in_data == 1 || smask_in_data == 2)) {
                    alpha = mem_new((size_t)w * (size_t)h, sizeof *alpha);
                    if (!alpha) fz_throw(ctx, FZ_ERROR_SYSTEM, "oom");
                    for (int y = 0; y < h; ++y) {
                        const Byte *row = pix->samples + (ptrdiff_t)y * pix->stride;
                        for (int x = 0; x < w; ++x)
                            alpha[(size_t)y * (size_t)w + (size_t)x] = (uint16_t)(row[x * pix->n + comp] * 257u);
                    }
                }
                if (use_native_icc && !has_decode && !pix->alpha) {
                    uint16_t *rgb = mem_new((size_t)w * (size_t)h * 3, sizeof *rgb);
                    if (!rgb) fz_throw(ctx, FZ_ERROR_SYSTEM, "oom");
                    for (int y = 0; y < h; ++y) {
                        const Byte *srow = pix->samples + (ptrdiff_t)y * pix->stride;
                        icc_native_convert_u8_row(pdf_cs->icc_native, srow, w, rgb + (size_t)y * (size_t)w * 3);
                    }
                    img->w = w;
                    img->h = h;
                    img->rgb = rgb;
                    img->alpha = alpha;
                    ok = true;
                } else if (use_pdf_cs && (has_decode || !fz_in || use_native_icc)) {
                    uint16_t *rgb = mem_new((size_t)w * (size_t)h * 3, sizeof *rgb);
                    double *row_d = mem_new((size_t)w * (size_t)comp, sizeof *row_d);
                    if (!rgb || !row_d) {
                        mem_free(rgb);
                        mem_free(row_d);
                        fz_throw(ctx, FZ_ERROR_SYSTEM, "oom");
                    }
                    bool rok = true;
                    for (int y = 0; rok && y < h; ++y) {
                        const Byte *row = pix->samples + (ptrdiff_t)y * pix->stride;
                        for (int x = 0; x < w; ++x) {
                            double a = (alpha && smask_in_data == 2)
                                           ? alpha[(size_t)y * (size_t)w + (size_t)x] / 65535.0
                                           : 1.0;
                            for (int c = 0; c < comp; ++c) {
                                double raw_v = row[x * pix->n + c] / 255.0;
                                if (smask_in_data == 2 && alpha) raw_v = a > 1e-6 ? clamp01(raw_v / a) : 0;
                                double d0 = has_decode ? decode[2 * c] : pdf_cs->default_decode[2 * c];
                                double d1 = has_decode ? decode[2 * c + 1] : pdf_cs->default_decode[2 * c + 1];
                                row_d[x * comp + c] = d0 + (d1 - d0) * raw_v;
                            }
                        }
                        rok =
                            cs_convert_batch(pdf_cs, row_d, w, rgb + (size_t)y * (size_t)w * 3, ctx, fz_in, &reckoner);
                    }
                    mem_free(row_d);
                    if (rok) {
                        img->w = w;
                        img->h = h;
                        img->rgb = rgb;
                        img->alpha = alpha;
                        ok = true;
                    } else mem_free(rgb);
                } else {
                    // Strip alpha from pixmap before color conversion if needed, or convert directly
                    if (pix->colorspace == fz_device_rgb(ctx) && !pix->alpha && !has_decode) {
                        rgb_pix = fz_keep_pixmap(ctx, pix);
                    } else if (!has_decode) {
                        fz_pixmap *noa = pix;
                        if (pix->alpha) {
                            // Copy color channels without alpha so fz_convert_pixmap doesn't premultiply
                            bare = fz_new_pixmap(ctx, pix->colorspace, w, h, NULL, 0);
                            for (int y = 0; y < h; ++y) {
                                const Byte *srow = pix->samples + (ptrdiff_t)y * pix->stride;
                                Byte *drow = bare->samples + (ptrdiff_t)y * bare->stride;
                                for (int x = 0; x < w; ++x) {
                                    double a = smask_in_data == 2 ? srow[x * pix->n + comp] / 255.0 : 1.0;
                                    for (int c = 0; c < comp; ++c) {
                                        double v = srow[x * pix->n + c];
                                        if (smask_in_data == 2) v = a > 1e-6 ? fmin(255.0, v / a) : 0;
                                        drow[x * comp + c] = clamp_u8((int)(v + 0.5));
                                    }
                                }
                            }
                            noa = bare;
                        }
                        rgb_pix =
                            fz_convert_pixmap(ctx, noa, fz_device_rgb(ctx), NULL, NULL, fz_default_color_params, 1);
                    }
                    if (rgb_pix && rgb_pix->n == 3 && !rgb_pix->alpha) {
                        uint16_t *rgb = mem_new((size_t)w * (size_t)h * 3, sizeof *rgb);
                        if (!rgb) fz_throw(ctx, FZ_ERROR_SYSTEM, "oom");
                        for (int y = 0; y < h; ++y) {
                            const Byte *srow = rgb_pix->samples + (ptrdiff_t)y * rgb_pix->stride;
                            uint16_t *drow = rgb + (size_t)y * (size_t)w * 3;
                            for (int x = 0; x < w * 3; ++x) drow[x] = (uint16_t)(srow[x] * 257u);
                        }
                        img->w = w;
                        img->h = h;
                        img->rgb = rgb;
                        img->alpha = alpha;
                        ok = true;
                    }
                }
            }
        }
    }
    fz_always(ctx)
    {
        fz_drop_pixmap(ctx, bare);
        fz_drop_pixmap(ctx, rgb_pix);
        fz_drop_pixmap(ctx, pix);
        fz_drop_colorspace(ctx, fz_in);
    }
    fz_catch(ctx)
    {
        fz_report_error(ctx);
        ok = false;
        threw = true;
    }
    if (threw) codec_ctx_reset_locked();
    pthread_mutex_unlock(&codec_lock);
    registers_drop(reckoner.bank);
    discard(&own->samples);
    if (!ok) mem_free(alpha);
    return ok;
}

// Take over the packed samples of a stencil or of a gray picture.
static bool keep_bits(DecodedImage *img, Buffer *raw, size_t stride, const double decode[2])
{
    if (!pad(raw)) return false;
    img->bits = raw->data;
    img->stride = stride;
    for (int v = 0; v < 2; ++v) {
        uint16_t *two = img->two[v];
        if (img->stencil) two[3] = v == (int)decode[0] ? 65535 : 0;
        else {
            two[0] = two[1] = two[2] = to_u16(decode[0] + (decode[1] - decode[0]) * v);
            two[3] = 65535;
        }
    }
    return true;
}

typedef struct {
    const Byte *raw;
    size_t stride;
    uint16_t *rgb;
    Byte *rgb8;
    int w;
    const IccNative *nat;
    Press *press;
    const double *decode;  // of the inks, if it is given
    const Byte (*cmyk_lut)[256];
} ConvRowJob;

static bool press_row_job(void *ctx, int y, int slot)
{
    (void)slot;
    const ConvRowJob *j = ctx;
    const Byte *s = j->raw + (size_t)y * j->stride;
    if (j->rgb8) {
        Byte *d8 = j->rgb8 + (size_t)y * (size_t)j->w * 3;
        press_row_u8(j->press, s, d8, j->w, j->cmyk_lut);
        return true;
    }
    uint16_t *d = j->rgb + (size_t)y * (size_t)j->w * 3;
    if (!j->decode) press_row(j->press, s, d, j->w);
    else
        for (int x = 0; x < j->w; ++x, s += 4, d += 3) {
            if (x && !memcmp(s, s - 4, 4)) memcpy(d, d - 3, 3 * sizeof *d);
            else {
                double ink[4], rgb[3];
                for (int c = 0; c < 4; ++c)
                    ink[c] = j->decode[2 * c] + (j->decode[2 * c + 1] - j->decode[2 * c]) * (s[c] / 255.);
                press_color(j->press, ink, rgb);
                for (int c = 0; c < 3; ++c) d[c] = to_u16(rgb[c]);
            }
        }
    return true;
}

typedef struct {
    Press *press;
    Byte *rgb8;
    int w, h;
    const Byte (*lut)[256];
} CmykJpegFuseCtx;

static bool cmyk_jpeg_to_rgb8_strip(void *ctx, int slot_id, int y0, int nrows, Byte *rows)
{
    (void)slot_id;
    const CmykJpegFuseCtx *c = ctx;
    if (y0 < 0 || nrows < 0 || y0 > c->h || nrows > c->h - y0) return false;
    size_t in_stride = (size_t)c->w * 4;
    size_t out_stride = (size_t)c->w * 3;
    for (int i = 0; i < nrows; ++i) {
        press_row_u8(c->press, rows + (size_t)i * in_stride, c->rgb8 + (size_t)(y0 + i) * out_stride, c->w, c->lut);
    }
    return true;
}

static bool cmyk_jpeg_noop_merge(void *ctx, int slot_id, int y0, int nrows)
{
    (void)ctx;
    (void)slot_id;
    (void)y0;
    (void)nrows;
    return true;
}

static bool cmyk_exact_decode_lut(const double *decode, Byte lut[4][256], bool *use_lut)
{
    *use_lut = false;
    if (!decode) return true;
    bool any = false;
    for (int c = 0; c < 4; ++c) {
        double lo = decode[2 * c], hi = decode[2 * c + 1];
        if (!((lo == 0.0 || lo == 1.0) && (hi == 0.0 || hi == 1.0))) return false;
        if (lo != 0.0 || hi != 1.0) any = true;
        for (int k = 0; k < 256; ++k) {
            int v = lo == hi ? (lo ? 255 : 0) : (lo ? 255 - k : k);
            lut[c][k] = (Byte)v;
        }
    }
    *use_lut = any;
    return true;
}

static bool try_fuse_cmyk_jpeg(File *f, Obj d, int w, int h, Press *press, const Byte decode_lut[4][256], bool use_lut,
                               Byte **out_rgb8)
{
    *out_rgb8 = NULL;
    Obj filter = get(f, d, "Filter"), parms = get(f, d, "DecodeParms");
    if (word(parms, "null")) parms = (Obj){0};
    bool dct_plain = false, flate_dct = false;
    Obj flate_dp = {0}, dct_dp = {0};

    if (name(filter, "DCTDecode") || name(filter, "DCT")) {
        dct_plain = true;
        dct_dp = unwrap_single(f, parms);
        if (word(dct_dp, "null")) dct_dp = (Obj){0};
    } else if (filter.kind == ARRAY) {
        Obj f0 = resolve(f, item(filter, 0));
        Obj f1 = resolve(f, item(filter, 1));
        Obj f2 = resolve(f, item(filter, 2));
        if (!f2.kind && !f1.kind && (name(f0, "DCTDecode") || name(f0, "DCT"))) {
            dct_plain = true;
            dct_dp = unwrap_single(f, parms);
            if (word(dct_dp, "null")) dct_dp = (Obj){0};
        } else if (!f2.kind && (name(f0, "FlateDecode") || name(f0, "Fl")) &&
                   (name(f1, "DCTDecode") || name(f1, "DCT"))) {
            flate_dct = true;
            if (parms.kind) {
                if (parms.kind != ARRAY || item(parms, 2).kind) return false;
                flate_dp = resolve(f, item(parms, 0));
                dct_dp = resolve(f, item(parms, 1));
                if (!flate_dp.kind || !dct_dp.kind) return false;
                if (word(flate_dp, "null")) flate_dp = (Obj){0};
                if (word(dct_dp, "null")) dct_dp = (Obj){0};
            }
        }
    }
    if (!dct_plain && !flate_dct) return false;

    int ct = -1;
    if (dct_dp.kind) {
        if (dct_dp.kind != DICT) return false;
        Obj cto = get(f, dct_dp, "ColorTransform");
        if (cto.kind && !word(cto, "null")) {
            if (cto.kind != NUMBER || !(cto.num == 0 || cto.num == 1)) return false;
            ct = (int)cto.num;
        }
    }

    Bytes jpeg_bytes = {0};
    Buffer inner = {0};
    if (dct_plain) {
        if (!stream_payload(f, d, &jpeg_bytes)) return false;
    } else {
        if (!inflate_payload(f, d, &inner, MAX_STREAM_BYTES) || !apply_predictor(f, flate_dp, &inner)) {
            discard(&inner);
            return false;
        }
        jpeg_bytes = bytes(&inner);
    }
    if (!codec_jpeg_streamable(jpeg_bytes, w, h, 4)) {
        discard(&inner);
        return false;
    }
    Byte *rgb8 = mem_new((size_t)w * (size_t)h * 3, 1);
    if (!rgb8) {
        discard(&inner);
        return false;
    }
    Pool *pool = file_pool(f);
    int max_slots = pool ? pool_threads(pool) + 1 : 1;
    if (max_slots > CODEC_JPEG_MAX_SLOTS) max_slots = CODEC_JPEG_MAX_SLOTS;
    CmykJpegFuseCtx fctx = {.press = press, .rgb8 = rgb8, .w = w, .h = h, .lut = use_lut ? decode_lut : NULL};
    bool ok = codec_decode_jpeg_stream(jpeg_bytes, w, h, 4, ct, NULL, cmyk_jpeg_to_rgb8_strip, cmyk_jpeg_noop_merge,
                                       max_slots, &fctx, pool);
    discard(&inner);
    if (!ok) {
        mem_free(rgb8);
        return false;
    }
    *out_rgb8 = rgb8;
    return true;
}

static bool icc_conv_row_job(void *ctx, int y, int slot)
{
    (void)slot;
    const ConvRowJob *j = ctx;
    const Byte *srow = j->raw + (size_t)y * j->stride;
    icc_native_convert_u8_row(j->nat, srow, j->w, j->rgb + (size_t)y * (size_t)j->w * 3);
    return true;
}

typedef struct {
    const Byte *raw;
    size_t stride;
    Byte *rgb8;
    uint16_t *rgb16;
    int w, h;
} ExpandJob;

static bool gray8_band_job(void *ctx, int band, int slot)
{
    (void)slot;
    const ExpandJob *j = ctx;
    int y0 = band * 64, y1 = y0 + 64 < j->h ? y0 + 64 : j->h;
    for (int y = y0; y < y1; ++y) {
        const Byte *s = j->raw + (size_t)y * j->stride;
        Byte *d = j->rgb8 + (size_t)y * (size_t)j->w * 3;
        for (int x = 0; x < j->w; ++x, d += 3) d[0] = d[1] = d[2] = s[x];
    }
    return true;
}

static bool gray16_band_job(void *ctx, int band, int slot)
{
    (void)slot;
    const ExpandJob *j = ctx;
    int y0 = band * 64, y1 = y0 + 64 < j->h ? y0 + 64 : j->h;
    for (int y = y0; y < y1; ++y) {
        const Byte *s = j->raw + (size_t)y * j->stride;
        uint16_t *d = j->rgb16 + (size_t)y * (size_t)j->w * 3;
        for (int x = 0; x < j->w; ++x, s += 2, d += 3) d[0] = d[1] = d[2] = (uint16_t)(((unsigned)s[0] << 8) | s[1]);
    }
    return true;
}

static bool rgb16_band_job(void *ctx, int band, int slot)
{
    (void)slot;
    const ExpandJob *j = ctx;
    int y0 = band * 64, y1 = y0 + 64 < j->h ? y0 + 64 : j->h;
    size_t n3 = (size_t)j->w * 3;
    for (int y = y0; y < y1; ++y) {
        const Byte *s = j->raw + (size_t)y * j->stride;
        uint16_t *d = j->rgb16 + (size_t)y * n3;
        for (size_t i = 0; i < n3; ++i, s += 2) d[i] = (uint16_t)(((unsigned)s[0] << 8) | s[1]);
    }
    return true;
}

typedef struct {
    const ImageCS *cs;
    const Byte *raw;
    size_t stride;
    uint16_t *rgb;
    const double (*lut)[256];
    int w, h;
} CalRgb8Job;

static bool calrgb8_band_job(void *ctx, int band, int slot)
{
    (void)slot;
    const CalRgb8Job *j = ctx;
    const ImageCS *cs = j->cs;
    int y0 = band * 64, y1 = y0 + 64 < j->h ? y0 + 64 : j->h;
    const double *m = cs->mat;
    for (int y = y0; y < y1; ++y) {
        const Byte *s = j->raw + (size_t)y * j->stride;
        uint16_t *d = j->rgb + (size_t)y * (size_t)j->w * 3;
        for (int x = 0; x < j->w; ++x, s += 3, d += 3) {
            double a = j->lut[0][s[0]], b = j->lut[1][s[1]], c = j->lut[2][s[2]];
            double xyz[3] = {m[0] * a + m[3] * b + m[6] * c, m[1] * a + m[4] * b + m[7] * c,
                             m[2] * a + m[5] * b + m[8] * c};
            xyz_to_srgb_u16(xyz, cs->bradford_scale, d);
        }
    }
    return true;
}

typedef struct {
    const ImageCS *cs;
    const Byte *raw;
    size_t stride;
    uint16_t *rgb;
    uint16_t *alpha;
    const DecodedMask *mask;
    const double *decode;
    const double *matte;
    const int *ckey;
    double maxv;
    int64_t most;  // steps of calculators for a band. The library compiles them, which pays for a large picture.
    int w, h, n_comp, bits;
    bool has_colorkey, has_matte;
} GeneralConvJob;

static bool general_conv_band_job(void *ctx, int band, int slot)
{
    (void)slot;
    const GeneralConvJob *j = ctx;
    int y0 = band * 16, y1 = y0 + 16 < j->h ? y0 + 16 : j->h;
    size_t row_elems = (size_t)j->w * (size_t)j->n_comp;
    double stack_row[2048];
    double *heap_row = NULL;
    double *row_d = row_elems <= 2048 ? stack_row : (heap_row = mem_new(row_elems, sizeof *heap_row));
    if (!row_d) return false;
    Reckoner reckoner = {0};
    bool ok = true;
    for (int y = y0; ok && y < y1; ++y) {
        const Byte *row = j->raw + (size_t)y * j->stride;
        uint16_t *adst = j->alpha ? j->alpha + (size_t)y * (size_t)j->w : NULL;
        for (int x = 0; x < j->w; ++x) {
            bool clear = j->has_colorkey;
            double ma = j->has_matte ? mask_sample(j->mask, (size_t)x, (size_t)y) / 65535.0 : 1.0;
            for (int c = 0; c < j->n_comp; ++c) {
                unsigned s = unpack_sample(row, x * j->n_comp + c, j->bits);
                if (clear && ((int)s < j->ckey[2 * c] || (int)s > j->ckey[2 * c + 1])) clear = false;
                double v = j->decode[2 * c] + (j->decode[2 * c + 1] - j->decode[2 * c]) * ((double)s / j->maxv);
                if (j->has_matte) {
                    v = ma > 1e-6 ? j->matte[c] + (v - j->matte[c]) / ma : 0.0;
                    v = clamp_range(v, j->cs->default_decode[2 * c], j->cs->default_decode[2 * c + 1]);
                }
                row_d[(size_t)x * (size_t)j->n_comp + (size_t)c] = v;
            }
            if (adst) adst[x] = clear ? 0 : 65535;
        }
        ok = cs_convert_batch(j->cs, row_d, j->w, j->rgb + (size_t)y * (size_t)j->w * 3, NULL, NULL, &reckoner) &&
             reckoner.steps <= j->most;
    }
    registers_drop(reckoner.bank);
    mem_free(heap_row);
    return ok;
}

// The colours of all samples of one component of up to eight bits. The space keeps the last ones, as its
// pictures mostly have the same /Decode.
static bool sample_colors(File *f, ImageCS *cs, int bits, const double *decode, uint16_t color[256][3])
{
    const int count = 1 << bits;
    const bool shared = file_enter(f);
    bool ok = cs->table.bits == bits && cs->table.decode[0] == decode[0] && cs->table.decode[1] == decode[1];
    if (!ok) {
        double v[256];
        for (int i = 0; i < count; ++i) v[i] = decode[0] + (decode[1] - decode[0]) * ((double)i / (count - 1));
        cs->table.bits = 0;
        ok = true;
        if (cs->kind == CS_INDEXED)
            for (int i = 0; i < count; ++i)
                memcpy(cs->table.color[i], cs->palette[(int)floor(clamp_range(v[i], 0, (double)cs->hival) + 0.5)],
                       sizeof cs->palette[0]);
        else ok = cs_convert(cs, v, count, &cs->table.color[0][0]);
        if (ok) cs->table.bits = bits;
        memcpy(cs->table.decode, decode, sizeof cs->table.decode);
    }
    if (ok) memcpy(color, cs->table.color, (size_t)count * sizeof *color);
    file_leave(f, shared);
    return ok;
}

typedef struct {
    DecodedImage *img;
    const Byte *raw;
    size_t stride;
    int w, h, bits;
    const uint16_t (*color)[3];
    Byte color8[256][3];
    const int *key;
} LookupJob;

static bool lookup_band_job(void *ctx, int band, int slot)
{
    (void)slot;
    const LookupJob *j = ctx;
    enum { PART = 256 };
    Byte part[PART];
    for (int y = band * 64; y < j->h && y < band * 64 + 64; ++y)
        for (int x = 0; x < j->w; x += PART) {
            const Byte *s = j->raw + (size_t)y * j->stride + (size_t)x * (size_t)j->bits / 8;
            const int n = j->w - x < PART ? j->w - x : PART;
            const size_t at = (size_t)y * (size_t)j->w + (size_t)x;
            if (j->bits < 8) {
                for (int i = 0; i < n; ++i) part[i] = (Byte)unpack_sample(s, i, j->bits);
                s = part;
            }
            if (j->img->rgb8)
                for (int i = 0; i < n; ++i) memcpy(j->img->rgb8 + 3 * (at + (size_t)i), j->color8[s[i]], 3);
            else
                for (int i = 0; i < n; ++i) memcpy(j->img->rgb + 3 * (at + (size_t)i), j->color[s[i]], 6);
            if (j->key)
                for (int i = 0; i < n; ++i)
                    j->img->alpha[at + (size_t)i] = s[i] >= j->key[0] && s[i] <= j->key[1] ? 0 : 65535;
        }
    return true;
}

// Samples of one component of up to eight bits. A picture of 8-bit colours stays one, but for the two
// colours of a packed one, and beside a key.
static bool look_up(File *file, DecodedImage *img, Bytes raw, size_t stride, int w, int h, int bits,
                    const uint16_t (*color)[3], const int *key)
{
    LookupJob j = {
        .img = img, .raw = raw.data, .stride = stride, .w = w, .h = h, .bits = bits, .color = color, .key = key};
    bool exact = !key && !img->bits;
    for (int i = 0; exact && i < 1 << bits; ++i)
        for (int c = 0; c < 3; ++c) {
            j.color8[i][c] = (Byte)(color[i][c] >> 8);
            exact = exact && color[i][c] % 257 == 0;
        }
    const size_t count = (size_t)w * (size_t)h;
    if (exact) img->rgb8 = mem_new(count, 3);
    else img->rgb = mem_new(count, 3 * sizeof *img->rgb);
    if (key) img->alpha = mem_new(count, sizeof *img->alpha);
    return (exact ? img->rgb8 != NULL : img->rgb != NULL) && (!key || img->alpha) &&
           parallel(count >= 1u << 16 ? file_pool(file) : NULL, (h + 63) / 64, lookup_band_job, &j);
}

// space: that of the picture, to be closed by the caller.
static bool load_with_space(File *file, Obj d, bool bare, ImageCS **space, DecodedImage *img, DecodedMask *mask)
{
    *img = (DecodedImage){0};
    *mask = (DecodedMask){0};
    if (d.kind != DICT || !name(get(file, d, "Subtype"), "Image")) return false;
    if (field(d, "Alternates").kind) return false;  // content.c has looked at /OC

    size_t w, h;
    if (!natural(get(file, d, "Width"), 32768, &w) || !natural(get(file, d, "Height"), 32768, &h) || !w || !h ||
        w * h > MAX_PACKED_PIXELS)
        return false;

    Obj interp = get(file, d, "Interpolate");
    img->interpolate = word(interp, "true");
    if (interp.kind && !img->interpolate && !word(interp, "false")) return false;

    Obj imask = get(file, d, "ImageMask");
    bool stencil = word(imask, "true");
    if (imask.kind && !stencil && !word(imask, "false")) return false;

    Obj smask_in_data_obj = get(file, d, "SMaskInData");
    int smask_in_data = 0;
    if (smask_in_data_obj.kind && !word(smask_in_data_obj, "null")) {
        size_t smid;
        if (!natural(smask_in_data_obj, 2, &smid)) return false;
        smask_in_data = (int)smid;
    }

    Obj cs_obj = get(file, d, "ColorSpace");
    Obj bits_obj = get(file, d, "BitsPerComponent");
    Obj dec_obj = get(file, d, "Decode");
    Obj mask_obj = get(file, d, "Mask");
    Obj smask_obj = bare ? (Obj){0} : get(file, d, "SMask");
    if (word(mask_obj, "null")) mask_obj = (Obj){0};
    if (word(smask_obj, "null")) smask_obj = (Obj){0};
    if (stencil && (cs_obj.kind || (bits_obj.kind && bits_obj.num != 1) || mask_obj.kind || smask_obj.kind))
        return false;
    if (mask_obj.kind && smask_obj.kind) return false;

    // Peek whether terminal filter is JPXDecode (where CS and BPC are optional)
    bool maybe_jpx = false;
    Obj fl = get(file, d, "Filter");
    if (name(fl, "JPXDecode")) maybe_jpx = true;
    else if (fl.kind == ARRAY) {
        Lexer s = elements(fl);
        Obj last = {0}, cur;
        while ((cur = resolve(file, object(&s))).kind) last = cur;
        maybe_jpx = name(last, "JPXDecode");
    }

    ImageCS *cs = &(ImageCS){0};
    size_t bits = 1;
    int n_comp = 1;
    if (stencil) {
        bits = 1;
        n_comp = 1;
    } else if (maybe_jpx && !cs_obj.kind) {
        bits = 8;
        n_comp = 3;
    } else {
        // The depth of JPEG 2000 is in its data, and we ask for 8 bits.
        if (maybe_jpx) bits = 8;
        else if (!natural(bits_obj, 16, &bits) || (bits != 1 && bits != 2 && bits != 4 && bits != 8 && bits != 16))
            return false;
        cs = *space = image_cs_open(file, cs_obj, (int)bits, 0);
        if (!cs) return false;
        if (cs->kind == CS_NONE) {
            img->w = (int)w;
            img->h = (int)h;
            img->empty = true;
            return true;
        }
        n_comp = cs->n;
    }

    // Parse Decode array
    double decode[16];
    bool has_decode = false;
    if (stencil) {
        decode[0] = 0;
        decode[1] = 1;
    } else if (!maybe_jpx || cs_obj.kind) {
        memcpy(decode, cs->default_decode, sizeof decode);
    }
    if (dec_obj.kind && !word(dec_obj, "null")) {
        int got = 0;
        if (!read_num_array(file, dec_obj, decode, 16, &got)) return false;
        if (!maybe_jpx && got != 2 * n_comp) return false;
        if (stencil && !((decode[0] == 0 && decode[1] == 1) || (decode[0] == 1 && decode[1] == 0))) return false;
        has_decode = true;
    }

    // Parse Color-key Mask array if present
    bool has_colorkey = false;
    int ckey[16] = {0};
    if (mask_obj.kind == ARRAY) {
        int max_sample = (int)((1u << bits) - 1u);
        Lexer ms = elements(mask_obj);
        for (int j = 0; j < 2 * n_comp; ++j) {
            size_t v;
            if (!natural(resolve(file, object(&ms)), (size_t)max_sample, &v)) return false;
            ckey[j] = (int)v;
            if ((j & 1) && ckey[j - 1] > ckey[j]) return false;
        }
        if (token(&ms).kind) return false;
        has_colorkey = true;
    }

    // Samples of one bit that a mask does not change one by one stay packed.
    const bool packed = bits == 1 && n_comp == 1 && !maybe_jpx &&
                        !(smask_obj.kind && get(file, smask_obj, "Matte").kind);
    if (!packed && w * h > MAX_IMAGE_PIXELS) return false;

    // Fused parallel CMYK/YCCK JPEG (plain DCT or Flate+DCT) directly into img->rgb8
    if (!stencil && !packed && cs->press && bits == 8 && n_comp == 4 && !has_colorkey &&
        (!smask_obj.kind || !field(resolve(file, smask_obj), "Matte").kind)) {
        Byte dec_lut[4][256];
        bool use_dec_lut = false;
        Byte *fused_rgb8 = NULL;
        if (cmyk_exact_decode_lut(has_decode ? decode : NULL, dec_lut, &use_dec_lut) &&
            try_fuse_cmyk_jpeg(file, d, (int)w, (int)h, cs->press, dec_lut, use_dec_lut, &fused_rgb8)) {
            double matte[8] = {0};
            bool has_matte = false;
            bool mok = true;
            if (smask_obj.kind) {
                mok = load_mask_object(file, smask_obj, true, mask, matte, n_comp, &has_matte) && !has_matte;
            } else if (mask_obj.kind == DICT) {
                mok = load_mask_object(file, mask_obj, false, mask, NULL, 0, NULL);
            }
            if (mok) {
                img->w = (int)w;
                img->h = (int)h;
                img->rgb8 = fused_rgb8;
                return true;
            }
            mem_free(fused_rgb8);
            decoded_mask_free(mask);
            return false;
        }
    }

    // Decode raw sample stream
    Buffer raw = {0};
    JpxPicture jpx = {0};
    bool is_jpx = false, is_empty = false;
    if (!decode_image_stream(file, d, (int)w, (int)h, n_comp, (int)bits, &raw, &is_jpx, &is_empty)) {
        discard(&raw);
        return false;
    }
    if (is_empty) {
        discard(&raw);
        img->w = (int)w;
        img->h = (int)h;
        img->empty = true;
        return true;
    }

    // Load optional SMask or explicit ImageMask XObject
    double matte[8] = {0};
    bool has_matte = false;
    if (smask_obj.kind) {
        if (!load_mask_object(file, smask_obj, true, mask, matte, n_comp, &has_matte)) {
            discard(&raw);
            return false;
        }
        if (has_matte && (mask->w != (int)w || mask->h != (int)h)) {
            discard(&raw);
            decoded_mask_free(mask);
            return false;
        }
    } else if (mask_obj.kind == DICT) {
        if (!load_mask_object(file, mask_obj, false, mask, NULL, 0, NULL)) {
            discard(&raw);
            return false;
        }
    }

    // JPX path
    if (is_jpx) {
        if (has_colorkey || has_matte || w * h > (16u << 20)) {
            discard(&raw);
            decoded_mask_free(mask);
            return false;
        }
        // What our own decoder gives is mostly like the samples of any other picture.
        const bool palette = cs->kind == CS_INDEXED;
        JpxPicture own;
        (void)jpx_decode(file_pool(file), bytes(&raw), 0, palette, &own);
        if (own.samples.data && own.w == (int)w && own.h == (int)h && !own.x0 && !own.y0 && own.n == own.inks &&
            own.colors == JPX_PLAIN && cs_obj.kind && own.n == n_comp &&
            (!has_decode || palette || numbers(dec_obj, decode, 2 * n_comp))) {
            discard(&raw);
            raw = own.samples;
            is_jpx = false;
            if (palette) {  // like fallback.c
                memcpy(decode, cs->default_decode, sizeof decode);
                has_decode = false;
            }
        } else if (palette) {
            discard(&own.samples);
            discard(&raw);
            decoded_mask_free(mask);
            return false;
        } else jpx = own;
    }
    if (is_jpx) {
        bool ok = load_jpx_image(file, bytes(&raw), &jpx, (int)w, (int)h, img, cs_obj.kind ? cs : NULL, has_decode,
                                 decode, smask_in_data);
        discard(&raw);
        if (!ok) {
            decoded_image_free(img);
            decoded_mask_free(mask);
        }
        return ok;
    }

    size_t stride = (w * (size_t)n_comp * bits + 7) / 8;
    if (raw.len < stride * h) {
        discard(&raw);
        decoded_mask_free(mask);
        return false;
    }

    img->w = (int)w;
    img->h = (int)h;

    // Stencil (ImageMask true)
    if (stencil) {
        img->stencil = true;
        return keep_bits(img, &raw, stride, decode);
    }

    // For packed samples, unpack a picture that is nothing but a zero and a one.
    if (packed) {
        static const Byte both = 0x40;
        if (!pad(&raw)) return false;
        img->bits = raw.data;
        img->stride = stride;
        raw = (Buffer){0};
        if (!append(&raw, &both, 1, 1)) return false;
        w = 2;
        h = stride = 1;
    }

    // Zero-copy 8-bit RGB fast path: transfer raw buffer directly into img->rgb8
    if (!img->bits && !has_matte && !has_colorkey && !has_decode && bits == 8) {
        if (cs->kind == CS_RGB && stride == w * 3) {
            img->rgb8 = raw.data;
            raw = (Buffer){0};
            return true;
        }
        if (cs->kind == CS_GRAY && stride == w) {
            img->rgb8 = mem_new(w * h * 3, 1);
            if (!img->rgb8) {
                discard(&raw);
                decoded_mask_free(mask);
                return false;
            }
            ExpandJob ej = {.raw = raw.data, .stride = stride, .rgb8 = img->rgb8, .w = (int)w, .h = (int)h};
            Pool *gpool = (w * h >= (1u << 16)) ? file_pool(file) : NULL;
            bool gok = parallel(gpool, ((int)h + 63) / 64, gray8_band_job, &ej);
            discard(&raw);
            if (gok) return true;
            decoded_image_free(img);
            decoded_mask_free(mask);
            return false;
        }
    }

    // Fast 8-bit CMYK (DeviceCMYK or 4-component ICCBased) directly to img->rgb8
    if (!img->bits && !has_matte && !has_colorkey && cs->press && bits == 8 && stride == w * 4) {
        Byte dec_lut[4][256];
        bool use_dec_lut = false;
        if (cmyk_exact_decode_lut(has_decode ? decode : NULL, dec_lut, &use_dec_lut)) {
            img->rgb8 = mem_new(w * h * 3, 1);
            if (!img->rgb8) {
                discard(&raw);
                decoded_mask_free(mask);
                return false;
            }
            ConvRowJob cj = {.raw = raw.data,
                             .stride = stride,
                             .rgb8 = img->rgb8,
                             .w = (int)w,
                             .press = cs->press,
                             .cmyk_lut = use_dec_lut ? dec_lut : NULL};
            Pool *cpool = (w * h >= (1u << 16)) ? file_pool(file) : NULL;
            bool cok = parallel(cpool, (int)h, press_row_job, &cj);
            discard(&raw);
            if (cok) return true;
            decoded_image_free(img);
            decoded_mask_free(mask);
            return false;
        }
    }

    double maxv = (double)((1u << bits) - 1u);
    bool fast_8_icc = (cs->kind == CS_ICC) && bits <= 8 && !has_matte && !has_decode;
    bool ok = true;
    if (n_comp == 1 && bits <= 8 && (cs->kind == CS_INDEXED || (!has_matte && !fast_8_icc))) {
        uint16_t color[256][3];
        ok = sample_colors(file, cs, (int)bits, decode, color) &&
             look_up(file, img, bytes(&raw), stride, (int)w, (int)h, (int)bits, color, has_colorkey ? ckey : NULL);
        // Standard non-stencil image: unpack, apply Decode, optional Matte, color-key, convert to RGB16
    } else if (!(img->rgb = mem_new(w * h * 3, sizeof *img->rgb)) ||
               (has_colorkey && !(img->alpha = mem_new(w * h, sizeof *img->alpha)))) {
        ok = false;
    } else if (cs->kind == CS_GRAY && !has_matte) {
        // Fast path for DeviceGray (16 bpc, any Decode, optional color-key)
        if (bits == 16 && !has_decode && !img->alpha) {
            ExpandJob ej = {.raw = raw.data, .stride = stride, .rgb16 = img->rgb, .w = (int)w, .h = (int)h};
            Pool *gpool = (w * h >= (1u << 16)) ? file_pool(file) : NULL;
            ok = parallel(gpool, ((int)h + 63) / 64, gray16_band_job, &ej);
        } else {
            for (size_t y = 0; y < h; ++y) {
                const Byte *row = raw.data + y * stride;
                uint16_t *dst = img->rgb + y * w * 3;
                uint16_t *adst = img->alpha ? img->alpha + y * w : NULL;
                for (size_t x = 0; x < w; ++x) {
                    unsigned s = unpack_sample(row, (int)x, (int)bits);
                    if (adst) adst[x] = ((int)s >= ckey[0] && (int)s <= ckey[1]) ? 0 : 65535;
                    uint16_t g = to_u16(decode[0] + (decode[1] - decode[0]) * ((double)s / maxv));
                    dst[3 * x] = dst[3 * x + 1] = dst[3 * x + 2] = g;
                }
            }
        }
    } else if (cs->kind == CS_RGB && !has_matte) {
        if (bits == 16 && !has_decode && !img->alpha) {
            ExpandJob ej = {.raw = raw.data, .stride = stride, .rgb16 = img->rgb, .w = (int)w, .h = (int)h};
            Pool *rpool = (w * h >= (1u << 16)) ? file_pool(file) : NULL;
            ok = parallel(rpool, ((int)h + 63) / 64, rgb16_band_job, &ej);
        } else {
            uint16_t lut[3][256];
            bool use_lut = bits <= 8;
            if (use_lut) {
                unsigned cnt = 1u << bits;
                for (int c = 0; c < 3; ++c)
                    for (unsigned v = 0; v < cnt; ++v)
                        lut[c][v] = to_u16(decode[2 * c] + (decode[2 * c + 1] - decode[2 * c]) * ((double)v / maxv));
            }
            for (size_t y = 0; y < h; ++y) {
                const Byte *row = raw.data + y * stride;
                uint16_t *dst = img->rgb + y * w * 3;
                uint16_t *adst = img->alpha ? img->alpha + y * w : NULL;
                if (bits == 8 && !has_decode && !adst) {  // the usual case: v/255 of 65535
                    for (size_t i = 0; i < 3 * w; ++i) dst[i] = (uint16_t)(row[i] * 257);
                    continue;
                }
                for (size_t x = 0; x < w; ++x) {
                    unsigned s0 = unpack_sample(row, (int)(3 * x + 0), (int)bits);
                    unsigned s1 = unpack_sample(row, (int)(3 * x + 1), (int)bits);
                    unsigned s2 = unpack_sample(row, (int)(3 * x + 2), (int)bits);
                    if (adst) {
                        bool clear = (int)s0 >= ckey[0] && (int)s0 <= ckey[1] && (int)s1 >= ckey[2] &&
                                     (int)s1 <= ckey[3] && (int)s2 >= ckey[4] && (int)s2 <= ckey[5];
                        adst[x] = clear ? 0 : 65535;
                    }
                    if (use_lut) {
                        dst[3 * x + 0] = lut[0][s0];
                        dst[3 * x + 1] = lut[1][s1];
                        dst[3 * x + 2] = lut[2][s2];
                    } else {
                        dst[3 * x + 0] = to_u16(decode[0] + (decode[1] - decode[0]) * ((double)s0 / maxv));
                        dst[3 * x + 1] = to_u16(decode[2] + (decode[3] - decode[2]) * ((double)s1 / maxv));
                        dst[3 * x + 2] = to_u16(decode[4] + (decode[5] - decode[4]) * ((double)s2 / maxv));
                    }
                }
            }
        }
    } else if (cs->press && bits == 8 && !has_matte && !has_colorkey) {
        ConvRowJob cj = {.raw = raw.data,
                         .stride = stride,
                         .rgb = img->rgb,
                         .w = (int)w,
                         .press = cs->press,
                         .decode = has_decode ? decode : NULL};
        Pool *cpool = (w * h >= (1u << 16)) ? file_pool(file) : NULL;
        ok = parallel(cpool, (int)h, press_row_job, &cj);
    } else if (fast_8_icc && cs->icc_native != NULL) {
        // Native ICC.1 Matrix-TRC path (no Fitz context, no locks)
        unsigned mult = 255u / ((1u << bits) - 1u);
        if (bits == 8 && !img->alpha) {
            ConvRowJob ij = {.raw = raw.data, .stride = stride, .rgb = img->rgb, .w = (int)w, .nat = cs->icc_native};
            Pool *ipool = (w * h >= (1u << 16)) ? file_pool(file) : NULL;
            ok = parallel(ipool, (int)h, icc_conv_row_job, &ij);
        } else {
            Byte *tmp_row = mem_new(w * (size_t)n_comp, 1);
            if (!tmp_row) {
                ok = false;
            } else {
                for (size_t y = 0; y < h; ++y) {
                    const Byte *srow = raw.data + y * stride;
                    uint16_t *adst = img->alpha ? img->alpha + y * w : NULL;
                    for (size_t x = 0; x < w; ++x) {
                        bool clear = has_colorkey;
                        for (int c = 0; c < n_comp; ++c) {
                            unsigned s = unpack_sample(srow, (int)(x * (size_t)n_comp + (size_t)c), (int)bits);
                            if (clear && ((int)s < ckey[2 * c] || (int)s > ckey[2 * c + 1])) clear = false;
                            tmp_row[x * (size_t)n_comp + (size_t)c] = (Byte)(s * mult);
                        }
                        if (adst) adst[x] = clear ? 0 : 65535;
                    }
                    icc_native_convert_u8_row(cs->icc_native, tmp_row, (int)w, img->rgb + y * w * 3);
                }
                mem_free(tmp_row);
            }
        }
    } else if (fast_8_icc && !cs->press) {
        // Table-based ICC (A2B0 / etc.): reuse persistent Fitz context + cached colorspace
        pthread_mutex_lock(&codec_lock);
        fz_context *ctx = codec_ctx_ensure_locked();
        if (!ctx) {
            ok = false;
        } else {
            fz_colorspace *fz_in = make_fz_cs_locked(ctx, cs);
            fz_pixmap *src_pix = NULL, *rgb_pix = NULL;
            bool threw = false;
            fz_var(src_pix);
            fz_var(rgb_pix);
            fz_var(ok);
            fz_var(threw);
            fz_try(ctx)
            {
                if (!fz_in) fz_throw(ctx, FZ_ERROR_GENERIC, "cs");
                src_pix = fz_new_pixmap(ctx, fz_in, (int)w, (int)h, NULL, 0);
                unsigned mult = 255u / ((1u << bits) - 1u);
                for (size_t y = 0; y < h; ++y) {
                    const Byte *srow = raw.data + y * stride;
                    Byte *drow = src_pix->samples + (ptrdiff_t)y * src_pix->stride;
                    uint16_t *adst = img->alpha ? img->alpha + y * w : NULL;
                    if (bits == 8 && !adst) {
                        memcpy(drow, srow, w * (size_t)n_comp);
                    } else {
                        for (size_t x = 0; x < w; ++x) {
                            bool clear = has_colorkey;
                            for (int c = 0; c < n_comp; ++c) {
                                unsigned s = unpack_sample(srow, (int)(x * (size_t)n_comp + (size_t)c), (int)bits);
                                if (clear && ((int)s < ckey[2 * c] || (int)s > ckey[2 * c + 1])) clear = false;
                                drow[x * (size_t)n_comp + (size_t)c] = (Byte)(s * mult);
                            }
                            if (adst) adst[x] = clear ? 0 : 65535;
                        }
                    }
                }
                rgb_pix = fz_convert_pixmap(ctx, src_pix, fz_device_rgb(ctx), NULL, NULL, fz_default_color_params, 1);
                for (size_t y = 0; y < h; ++y) {
                    const Byte *srow = rgb_pix->samples + (ptrdiff_t)y * rgb_pix->stride;
                    uint16_t *drow = img->rgb + y * w * 3;
                    for (size_t x = 0; x < w * 3; ++x) drow[x] = (uint16_t)(srow[x] * 257u);
                }
                ok = true;
            }
            fz_always(ctx)
            {
                fz_drop_pixmap(ctx, rgb_pix);
                fz_drop_pixmap(ctx, src_pix);
                fz_drop_colorspace(ctx, fz_in);
            }
            fz_catch(ctx)
            {
                fz_report_error(ctx);
                ok = false;
                threw = true;
            }
            if (threw) codec_ctx_reset_locked();
        }
        pthread_mutex_unlock(&codec_lock);
    } else {
        // General high-precision path (handles CalGray, CalRGB, Lab, Separation,
        // DeviceN, 16-bit CMYK/ICC, custom Decode on CMYK/ICC, and Matte)
        bool need_fz = cs_needs_fitz(cs);
        fz_context *ctx = NULL;
        fz_colorspace *fz_in = NULL;
        if (need_fz) {
            pthread_mutex_lock(&codec_lock);
            ctx = codec_ctx_ensure_locked();
            fz_in = ctx ? make_fz_cs_locked(ctx, cs) : NULL;
            if (!ctx || !fz_in) ok = false;
        }

        Reckoner reckoner = {0};
        // Precompute LUT for 2-comp <=4bpc DeviceN without Matte
        if (ok && !has_matte && n_comp == 2 && bits <= 4) {
            unsigned side = 1u << bits;
            unsigned cnt = side * side;
            double vals[256 * 2];
            uint16_t lut[256][3];
            for (unsigned v0 = 0; v0 < side; ++v0) {
                for (unsigned v1 = 0; v1 < side; ++v1) {
                    unsigned k = v0 * side + v1;
                    vals[2 * k + 0] = decode[0] + (decode[1] - decode[0]) * ((double)v0 / maxv);
                    vals[2 * k + 1] = decode[2] + (decode[3] - decode[2]) * ((double)v1 / maxv);
                }
            }
            ok = cs_convert_batch(cs, vals, (int)cnt, &lut[0][0], ctx, fz_in, &reckoner);
            for (size_t y = 0; ok && y < h; ++y) {
                const Byte *row = raw.data + y * stride;
                uint16_t *dst = img->rgb + y * w * 3;
                uint16_t *adst = img->alpha ? img->alpha + y * w : NULL;
                for (size_t x = 0; x < w; ++x) {
                    unsigned s0 = unpack_sample(row, (int)(2 * x + 0), (int)bits);
                    unsigned s1 = unpack_sample(row, (int)(2 * x + 1), (int)bits);
                    if (adst)
                        adst[x] = ((int)s0 >= ckey[0] && (int)s0 <= ckey[1] && (int)s1 >= ckey[2] && (int)s1 <= ckey[3])
                                      ? 0
                                      : 65535;
                    memcpy(dst + 3 * x, lut[s0 * side + s1], 6);
                }
            }
        } else if (ok && !has_matte && !has_colorkey && cs->kind == CS_CALRGB && bits == 8 && stride == w * 3) {
            pthread_once(&srgb_enc_once, init_srgb_enc_lut);
            double lut[3][256];
            for (int c = 0; c < 3; ++c) {
                for (unsigned v = 0; v < 256; ++v) {
                    double x = decode[2 * c] + (decode[2 * c + 1] - decode[2 * c]) * ((double)v / 255.0);
                    lut[c][v] = pow(clamp01(x), cs->gamma[c]);
                }
            }
            CalRgb8Job cj = {
                .cs = cs, .raw = raw.data, .stride = stride, .rgb = img->rgb, .lut = lut, .w = (int)w, .h = (int)h};
            Pool *cpool = (w * h >= (1u << 14)) ? file_pool(file) : NULL;
            ok = parallel(cpool, ((int)h + 63) / 64, calrgb8_band_job, &cj);
        } else if (ok && !need_fz) {
            Pool *gpool = (w * h >= (1u << 14)) ? file_pool(file) : NULL;
            const int bands = ((int)h + 15) / 16;
            GeneralConvJob gj = {.cs = cs,
                                 .raw = raw.data,
                                 .stride = stride,
                                 .rgb = img->rgb,
                                 .alpha = img->alpha,
                                 .mask = mask,
                                 .decode = decode,
                                 .matte = matte,
                                 .ckey = ckey,
                                 .maxv = maxv,
                                 .most = (int64_t)MOST_STEPS * (gpool ? pool_threads(gpool) : 1) / bands,
                                 .w = (int)w,
                                 .h = (int)h,
                                 .n_comp = n_comp,
                                 .bits = (int)bits,
                                 .has_colorkey = has_colorkey,
                                 .has_matte = has_matte};
            ok = parallel(gpool, bands, general_conv_band_job, &gj);
        } else if (ok) {
            double *row_d = mem_new(w * (size_t)n_comp, sizeof *row_d);
            if (!row_d) ok = false;
            for (size_t y = 0; ok && y < h; ++y) {
                const Byte *row = raw.data + y * stride;
                uint16_t *adst = img->alpha ? img->alpha + y * w : NULL;
                for (size_t x = 0; x < w; ++x) {
                    bool clear = has_colorkey;
                    double ma = has_matte ? mask_sample(mask, x, y) / 65535.0 : 1.0;
                    for (int c = 0; c < n_comp; ++c) {
                        unsigned s = unpack_sample(row, (int)(x * (size_t)n_comp + (size_t)c), (int)bits);
                        if (clear && ((int)s < ckey[2 * c] || (int)s > ckey[2 * c + 1])) clear = false;
                        double v = decode[2 * c] + (decode[2 * c + 1] - decode[2 * c]) * ((double)s / maxv);
                        if (has_matte) {
                            v = ma > 1e-6 ? matte[c] + (v - matte[c]) / ma : 0.0;
                            v = clamp_range(v, cs->default_decode[2 * c], cs->default_decode[2 * c + 1]);
                        }
                        row_d[x * (size_t)n_comp + (size_t)c] = v;
                    }
                    if (adst) adst[x] = clear ? 0 : 65535;
                }
                ok = cs_convert_batch(cs, row_d, (int)w, img->rgb + y * w * 3, ctx, fz_in, &reckoner);
                // The library compiles a calculator, which pays for a large picture.
                if (reckoner.steps / (int64_t)(y + 1) > MOST_STEPS / (int64_t)h) ok = false;
            }
            mem_free(row_d);
        }
        registers_drop(reckoner.bank);
        if (need_fz) {
            if (ctx) fz_drop_colorspace(ctx, fz_in);
            pthread_mutex_unlock(&codec_lock);
        }
    }

    discard(&raw);
    if (!ok) {
        decoded_image_free(img);
        decoded_mask_free(mask);
        return false;
    }
    // The two samples that were unpacked are the colours for the packed ones.
    if (packed) {
        for (int v = 0; v < 2; ++v) {
            memcpy(img->two[v], img->rgb + 3 * v, 3 * sizeof *img->rgb);
            img->two[v][3] = img->alpha ? img->alpha[v] : 65535;
        }
        mem_free(img->rgb);
        mem_free(img->alpha);
        img->rgb = img->alpha = NULL;
    }
    return true;
}

static bool load_decoded_image_uncached(File *file, Obj d, bool bare, DecodedImage *img, DecodedMask *mask)
{
    ImageCS *space = NULL;
    const bool ok = load_with_space(file, d, bare, &space, img, mask);
    image_cs_close(file, space);
    return ok;
}

bool load_decoded_image_direct(File *file, Obj orig, DecodedImage *img, DecodedMask *mask)
{
    *img = (DecodedImage){0};
    *mask = (DecodedMask){0};
    Obj d = resolve(file, orig);
    if (d.kind != DICT) return false;
    return load_decoded_image_uncached(file, d, false, img, mask);
}

bool load_colors(File *file, Obj orig, DecodedImage *img)
{
    DecodedMask none;
    return load_decoded_image_uncached(file, resolve(file, orig), true, img, &none);
}

bool load_veil(File *file, Obj orig, Buffer *samples, int *width, int *height)
{
    const Obj picture = resolve(file, orig), d = get(file, picture, "SMask");
    if (picture.kind != DICT || d.kind != DICT || !name(get(file, d, "Subtype"), "Image") || field(d, "Matte").kind ||
        field(d, "ImageMask").kind)
        return false;
    const Obj space = unwrap_single(file, get(file, d, "ColorSpace")), decode = get(file, d, "Decode");
    size_t w, h, bits;
    double range[2] = {0, 1};
    if ((space.kind && !name(space, "DeviceGray") && !name(space, "G")) ||
        (decode.kind && !word(decode, "null") && !numbers(decode, range, 2)) || range[0] != 0 || range[1] != 1 ||
        !natural(get(file, d, "BitsPerComponent"), 8, &bits) || bits != 8 ||
        !natural(get(file, d, "Width"), 32768, &w) || !natural(get(file, d, "Height"), 32768, &h) || !w || !h ||
        w * h > MAX_IMAGE_PIXELS)
        return false;
    bool jpx = false, empty = false;
    if (!decode_image_stream(file, d, (int)w, (int)h, 1, 8, samples, &jpx, &empty) || jpx || empty ||
        samples->len < w * h) {
        discard(samples);
        return false;
    }
    if (samples->data[0] == 255 && !memcmp(samples->data, samples->data + 1, w * h - 1)) discard(samples);
    *width = (int)w;
    *height = (int)h;
    return true;
}

bool load_decoded_image(File *file, Obj orig, DecodedImage *img, DecodedMask *mask)
{
    *img = (DecodedImage){0};
    *mask = (DecodedMask){0};
    Obj d = resolve(file, orig);
    if (d.kind != DICT) return false;
#ifndef EMIPDF_NO_CACHE
    int obj_id = orig.kind == REF ? orig.id : 0;
    int obj_gen = orig.kind == REF ? (int)orig.generation : 0;
    bool can_key = d.raw.data && d.raw.len;
    uint64_t dh = can_key ? hash_dict_bytes(d.raw) : 0;
    if (can_key) {
        pthread_mutex_lock(&codec_lock);
        if (dec_cache_file != file) {
            dec_cache_clear_locked();
            dec_cache_file = file;
        }
        for (int i = 0; i < DEC_CACHE_SLOTS; ++i) {
            DecCacheEntry *e = &dec_cache[i];
            if (!e->used || e->dict_len != d.raw.len || e->dict_hash != dh) continue;
            bool match = obj_id > 0 ? (e->obj_id == obj_id && e->obj_gen == obj_gen)
                                    : (e->obj_id == 0 && e->dict_ptr == d.raw.data);
            if (!match) continue;
            e->stamp = ++dec_cache_clock;
            size_t rgb_n = e->img.rgb ? (size_t)e->img.w * (size_t)e->img.h * 3 : 0;
            size_t rgb8_n = e->img.rgb8 ? (size_t)e->img.w * (size_t)e->img.h * 3 : 0;
            size_t alpha_n = e->img.alpha ? (size_t)e->img.w * (size_t)e->img.h : 0;
            size_t mask_n = e->mask.alpha ? (size_t)e->mask.w * (size_t)e->mask.h : 0;
            size_t bits_n = e->img.bits ? e->img.stride * (size_t)e->img.h + 8 : 0;
            size_t hole_n = e->mask.bits ? e->mask.stride * (size_t)e->mask.h + 8 : 0;
            *img = e->img;
            img->rgb = rgb_n ? mem_new(rgb_n, sizeof *img->rgb) : NULL;
            img->rgb8 = rgb8_n ? mem_new(rgb8_n, 1) : NULL;
            img->alpha = alpha_n ? mem_new(alpha_n, sizeof *img->alpha) : NULL;
            img->bits = bits_n ? mem_new(bits_n, 1) : NULL;
            *mask = e->mask;
            mask->alpha = mask_n ? mem_new(mask_n, sizeof *mask->alpha) : NULL;
            mask->bits = hole_n ? mem_new(hole_n, 1) : NULL;
            bool ok = (!rgb_n || img->rgb) && (!rgb8_n || img->rgb8) && (!alpha_n || img->alpha) &&
                      (!mask_n || mask->alpha) && (!bits_n || img->bits) && (!hole_n || mask->bits);
            if (ok) {
                if (rgb_n) memcpy(img->rgb, e->img.rgb, rgb_n * sizeof *img->rgb);
                if (rgb8_n) memcpy(img->rgb8, e->img.rgb8, rgb8_n);
                if (alpha_n) memcpy(img->alpha, e->img.alpha, alpha_n * sizeof *img->alpha);
                if (mask_n) memcpy(mask->alpha, e->mask.alpha, mask_n * sizeof *mask->alpha);
                if (bits_n) memcpy(img->bits, e->img.bits, bits_n);
                if (hole_n) memcpy(mask->bits, e->mask.bits, hole_n);
            } else {
                decoded_image_free(img);
                decoded_mask_free(mask);
            }
            pthread_mutex_unlock(&codec_lock);
            return ok;
        }
        pthread_mutex_unlock(&codec_lock);
    }
#endif
    if (!load_decoded_image_uncached(file, d, false, img, mask)) return false;
#ifndef EMIPDF_NO_CACHE
    if (can_key) {
        size_t rgb_b = img->rgb ? (size_t)img->w * (size_t)img->h * 3 * sizeof(uint16_t) : 0;
        size_t rgb8_b = img->rgb8 ? (size_t)img->w * (size_t)img->h * 3 : 0;
        size_t alpha_b = img->alpha ? (size_t)img->w * (size_t)img->h * sizeof(uint16_t) : 0;
        size_t mask_b = mask->alpha ? (size_t)mask->w * (size_t)mask->h * sizeof(uint16_t) : 0;
        size_t bits_b = img->bits ? img->stride * (size_t)img->h + 8 : 0;
        size_t hole_b = mask->bits ? mask->stride * (size_t)mask->h + 8 : 0;
        size_t total_b = rgb_b + rgb8_b + alpha_b + mask_b + bits_b + hole_b;
        if (total_b <= DEC_CACHE_MAX_ENTRY) {
            uint16_t *crgb = rgb_b ? malloc(rgb_b) : NULL;
            Byte *crgb8 = rgb8_b ? malloc(rgb8_b) : NULL;
            uint16_t *calpha = alpha_b ? malloc(alpha_b) : NULL;
            uint16_t *cmask = mask_b ? malloc(mask_b) : NULL;
            Byte *cbits = bits_b ? malloc(bits_b) : NULL;
            Byte *chole = hole_b ? malloc(hole_b) : NULL;
            if ((!rgb_b || crgb) && (!rgb8_b || crgb8) && (!alpha_b || calpha) && (!mask_b || cmask) &&
                (!bits_b || cbits) && (!hole_b || chole)) {
                if (rgb_b) memcpy(crgb, img->rgb, rgb_b);
                if (rgb8_b) memcpy(crgb8, img->rgb8, rgb8_b);
                if (alpha_b) memcpy(calpha, img->alpha, alpha_b);
                if (mask_b) memcpy(cmask, mask->alpha, mask_b);
                if (bits_b) memcpy(cbits, img->bits, bits_b);
                if (hole_b) memcpy(chole, mask->bits, hole_b);
                pthread_mutex_lock(&codec_lock);
                if (!codec_atexit) {
                    atexit(codec_shutdown);
                    codec_atexit = true;
                }
                if (dec_cache_file != file) {
                    dec_cache_clear_locked();
                    dec_cache_file = file;
                }
                while (dec_cache_bytes + total_b > DEC_CACHE_MAX_TOTAL) {
                    int victim = -1;
                    for (int i = 0; i < DEC_CACHE_SLOTS; ++i)
                        if (dec_cache[i].used && (victim < 0 || dec_cache[i].stamp < dec_cache[victim].stamp))
                            victim = i;
                    if (victim < 0) break;
                    dec_cache_bytes -= dec_cache[victim].bytes;
                    dec_entry_free(&dec_cache[victim]);
                }
                int slot = -1;
                for (int i = 0; i < DEC_CACHE_SLOTS; ++i) {
                    if (!dec_cache[i].used) {
                        slot = i;
                        break;
                    }
                    if (slot < 0 || dec_cache[i].stamp < dec_cache[slot].stamp) slot = i;
                }
                if (dec_cache[slot].used) {
                    dec_cache_bytes -= dec_cache[slot].bytes;
                    dec_entry_free(&dec_cache[slot]);
                }
                DecCacheEntry *e = &dec_cache[slot];
                e->obj_id = obj_id;
                e->obj_gen = obj_gen;
                e->dict_ptr = d.raw.data;
                e->dict_len = d.raw.len;
                e->dict_hash = dh;
                e->bytes = total_b;
                e->stamp = ++dec_cache_clock;
                e->img = *img;
                e->img.rgb = crgb;
                e->img.rgb8 = crgb8;
                e->img.alpha = calpha;
                e->img.bits = cbits;
                e->mask = *mask;
                e->mask.alpha = cmask;
                e->mask.bits = chole;
                e->used = true;
                dec_cache_bytes += total_b;
                pthread_mutex_unlock(&codec_lock);
            } else {
                free(crgb);
                free(crgb8);
                free(calpha);
                free(cmask);
                free(cbits);
                free(chole);
            }
        }
    }
#endif
    return true;
}

// =========================================================================
// 7. Inline Samples -> DecodedImage (handles 16bpc, CMYK, deferred CCF/DCT)
// =========================================================================

// Packed inline codec header written by inline_samples() when s->n < 0
typedef struct {
    int n_comp;                                 // 1, 3, 4
    int transform;                              // DCT ColorTransform (-1, 0, 1)
    int k, eol, align, cols, rows, end, black;  // CCITT params
    double decode[8];
} InlineCodecHeader;

bool decode_inline_image(File *file, const Samples *s, DecodedImage *img)
{
    *img = (DecodedImage){0};
    if (!s || s->w <= 0 || s->h <= 0 || (size_t)s->w * (size_t)s->h > MAX_IMAGE_PIXELS) return false;
    size_t w = (size_t)s->w, h = (size_t)s->h;
    img->w = s->w;
    img->h = s->h;

    // Deferred CCITT (n == -1) or DCT (n == -2) inline image
    if (s->n == -1 || s->n == -2) {
        if (s->raw.len <= sizeof(InlineCodecHeader)) return false;
        InlineCodecHeader hdr;
        memcpy(&hdr, s->raw.data, sizeof hdr);
        Bytes payload = {s->raw.data + sizeof hdr, s->raw.len - sizeof hdr};
        Buffer dec = {0};
        bool ok = false;
        if (s->n == -1) {
            size_t stride = (w + 7) / 8;
            size_t need = stride * h;
            CodecOpts o = {.jpeg = false,
                           .k = hdr.k,
                           .eol = hdr.eol,
                           .align = hdr.align,
                           .cols = hdr.cols,
                           .rows = hdr.rows,
                           .end = hdr.end,
                           .black = hdr.black};
            ok = reserve(&dec, need, need) && fitz_dct_or_fax(o, payload, dec.data, need);
            if (ok) dec.len = need;
        } else {
            size_t need = w * h * (size_t)hdr.n_comp;
            ok = reserve(&dec, need, need);
            if (ok) {
                ok = jpeg_decode_standard(payload, s->w, s->h, hdr.n_comp, hdr.transform, dec.data);
                if (!ok && jpeg_frame_check(payload, s->w, s->h, hdr.n_comp, 8)) {
                    CodecOpts o = {.jpeg = true, .transform = hdr.transform};
                    ok = fitz_dct_or_fax(o, payload, dec.data, need);
                }
                if (ok) dec.len = need;
            }
        }
        if (!ok) {
            discard(&dec);
            return false;
        }

        img->stencil = s->stencil;
        if (s->stencil || s->n == -1) return keep_bits(img, &dec, (w + 7) / 8, hdr.decode);
        bool def_dec = true;
        for (int c = 0; c < hdr.n_comp && c < 4; ++c)
            if (hdr.decode[2 * c] != 0.0 || hdr.decode[2 * c + 1] != 1.0) def_dec = false;
        if (def_dec && hdr.n_comp == 3) {
            img->rgb8 = dec.data;
            dec = (Buffer){0};
            return true;
        }
        if (def_dec && hdr.n_comp == 1) {
            img->rgb8 = mem_new(w * h * 3, 1);
            if (!img->rgb8) {
                discard(&dec);
                return false;
            }
            for (size_t i = 0; i < w * h; ++i)
                img->rgb8[3 * i] = img->rgb8[3 * i + 1] = img->rgb8[3 * i + 2] = dec.data[i];
            discard(&dec);
            return true;
        }
        img->rgb = mem_new(w * h * 3, sizeof *img->rgb);
        if (!img->rgb) {
            discard(&dec);
            return false;
        }
        size_t stride = w * (size_t)hdr.n_comp;
        if (hdr.n_comp == 1) {
            for (size_t y = 0; y < h; ++y) {
                const Byte *row = dec.data + y * stride;
                uint16_t *dst = img->rgb + y * w * 3;
                for (size_t x = 0; x < w; ++x) {
                    uint16_t g = to_u16(hdr.decode[0] + (hdr.decode[1] - hdr.decode[0]) * (row[x] / 255.0));
                    dst[3 * x] = dst[3 * x + 1] = dst[3 * x + 2] = g;
                }
            }
        } else if (hdr.n_comp == 3) {
            for (size_t y = 0; y < h; ++y) {
                const Byte *row = dec.data + y * stride;
                uint16_t *dst = img->rgb + y * w * 3;
                for (size_t x = 0; x < w; ++x) {
                    for (int c = 0; c < 3; ++c) {
                        double v = hdr.decode[2 * c] +
                                   (hdr.decode[2 * c + 1] - hdr.decode[2 * c]) * (row[3 * x + c] / 255.0);
                        dst[3 * x + c] = to_u16(v);
                    }
                }
            }
        } else if (hdr.n_comp == 4) {
            Press *press = press_open(file, (Obj){0});
            for (size_t y = 0; y < h; ++y) {
                const Byte *row = dec.data + y * stride;
                uint16_t *dst = img->rgb + y * w * 3;
                for (size_t x = 0; x < w; ++x) {
                    double ink[4], rgb[3];
                    for (int c = 0; c < 4; ++c)
                        ink[c] = hdr.decode[2 * c] +
                                 (hdr.decode[2 * c + 1] - hdr.decode[2 * c]) * (row[4 * x + c] / 255.0);
                    press_color(press, ink, rgb);
                    for (int c = 0; c < 3; ++c) dst[3 * x + c] = to_u16(rgb[c]);
                }
            }
        } else {
            discard(&dec);
            decoded_image_free(img);
            return false;
        }
        discard(&dec);
        return true;
    }

    img->stencil = s->stencil;
    if (s->stencil || (s->n == 1 && s->bits == 1)) {
        Buffer rows = {0};
        return append(&rows, s->raw.data, s->stride * h, SIZE_MAX) && keep_bits(img, &rows, s->stride, s->decode);
    }

    // Inline CMYK (already Decode-applied into 16-bit big-endian CMYK by inline_samples)
    if (s->n == 4) {
        Press *press = press_open(file, (Obj){0});
        img->rgb = mem_new(w * h * 3, sizeof *img->rgb);
        if (!img->rgb) return false;
        double inv_max = 1.0 / (double)((1u << s->bits) - 1u);
        for (size_t y = 0; y < h; ++y) {
            const Byte *row = s->raw.data + y * s->stride;
            uint16_t *dst = img->rgb + y * w * 3;
            for (size_t x = 0; x < w; ++x) {
                double ink[4], rgb[3];
                for (int c = 0; c < 4; ++c) ink[c] = unpack_sample(row, (int)(4 * x) + c, s->bits) * inv_max;
                press_color(press, ink, rgb);
                for (int c = 0; c < 3; ++c) dst[3 * x + c] = to_u16(rgb[c]);
            }
        }
        return true;
    }

    // Inline Gray (n == 1) or RGB (n == 3), 1/2/4/8/16 bpc
    if ((s->n != 1 && s->n != 3) || (s->bits != 1 && s->bits != 2 && s->bits != 4 && s->bits != 8 && s->bits != 16))
        return false;
    if (s->raw.len < s->stride * h) return false;
    bool def_dec = true;
    for (int c = 0; c < s->n; ++c)
        if (s->decode[2 * c] != 0.0 || s->decode[2 * c + 1] != 1.0) def_dec = false;
    if (s->bits == 8 && def_dec) {
        img->rgb8 = mem_new(w * h * 3, 1);
        if (!img->rgb8) return false;
        if (s->n == 3) {
            if (s->stride == w * 3) memcpy(img->rgb8, s->raw.data, w * h * 3);
            else
                for (size_t y = 0; y < h; ++y) memcpy(img->rgb8 + y * w * 3, s->raw.data + y * s->stride, w * 3);
        } else {
            for (size_t y = 0; y < h; ++y) {
                const Byte *row = s->raw.data + y * s->stride;
                Byte *dst = img->rgb8 + y * w * 3;
                for (size_t x = 0; x < w; ++x, dst += 3) dst[0] = dst[1] = dst[2] = row[x];
            }
        }
        return true;
    }
    img->rgb = mem_new(w * h * 3, sizeof *img->rgb);
    if (!img->rgb) return false;
    double maxv = (double)((1u << s->bits) - 1u);
    if (s->bits <= 8) {
        unsigned cnt = 1u << s->bits;
        if (s->n == 1) {
            uint16_t lut[256];
            for (unsigned v = 0; v < cnt; ++v)
                lut[v] = to_u16(s->decode[0] + (s->decode[1] - s->decode[0]) * ((double)v / maxv));
            for (size_t y = 0; y < h; ++y) {
                const Byte *row = s->raw.data + y * s->stride;
                uint16_t *dst = img->rgb + y * w * 3;
                for (size_t x = 0; x < w; ++x) {
                    uint16_t g = lut[unpack_sample(row, (int)x, s->bits)];
                    dst[3 * x] = dst[3 * x + 1] = dst[3 * x + 2] = g;
                }
            }
        } else {
            uint16_t lut[3][256];
            for (int c = 0; c < 3; ++c)
                for (unsigned v = 0; v < cnt; ++v)
                    lut[c][v] =
                        to_u16(s->decode[2 * c] + (s->decode[2 * c + 1] - s->decode[2 * c]) * ((double)v / maxv));
            for (size_t y = 0; y < h; ++y) {
                const Byte *row = s->raw.data + y * s->stride;
                uint16_t *dst = img->rgb + y * w * 3;
                for (size_t x = 0; x < w; ++x) {
                    dst[3 * x + 0] = lut[0][unpack_sample(row, (int)(3 * x + 0), s->bits)];
                    dst[3 * x + 1] = lut[1][unpack_sample(row, (int)(3 * x + 1), s->bits)];
                    dst[3 * x + 2] = lut[2][unpack_sample(row, (int)(3 * x + 2), s->bits)];
                }
            }
        }
        return true;
    }
    for (size_t y = 0; y < h; ++y) {
        const Byte *row = s->raw.data + y * s->stride;
        uint16_t *dst = img->rgb + y * w * 3;
        for (size_t x = 0; x < w; ++x) {
            if (s->n == 1) {
                unsigned v = unpack_sample(row, (int)x, s->bits);
                uint16_t g = to_u16(s->decode[0] + (s->decode[1] - s->decode[0]) * ((double)v / maxv));
                dst[3 * x] = dst[3 * x + 1] = dst[3 * x + 2] = g;
            } else {
                for (int c = 0; c < 3; ++c) {
                    unsigned v = unpack_sample(row, (int)(3 * x + c), s->bits);
                    dst[3 * x + c] =
                        to_u16(s->decode[2 * c] + (s->decode[2 * c + 1] - s->decode[2 * c]) * ((double)v / maxv));
                }
            }
        }
    }
    return true;
}

bool codec_indexed_palette(File *f, Obj cs_obj, int bpc, Obj decode_obj, uint16_t pal16[256][3], Byte pal8[256][3],
                           bool *all_u8)
{
    if (bpc != 1 && bpc != 2 && bpc != 4 && bpc != 8) return false;
    ImageCS *cs = image_cs_open(f, cs_obj, bpc, 0);
    double decode[2] = {0, (double)((1u << bpc) - 1u)};
    int got = 2;
    if (!cs || cs->kind != CS_INDEXED ||
        (decode_obj.kind && !word(decode_obj, "null") &&
         (!read_num_array(f, decode_obj, decode, 2, &got) || got != 2))) {
        image_cs_close(f, cs);
        return false;
    }
    unsigned cnt = 1u << bpc;
    double maxv = (double)(cnt - 1u);
    bool u8 = true;
    for (unsigned v = 0; v < cnt; ++v) {
        double idx_f = decode[0] + (decode[1] - decode[0]) * ((double)v / maxv);
        int idx = (int)floor(clamp_range(idx_f, 0, (double)cs->hival) + 0.5);
        for (int c = 0; c < 3; ++c) {
            uint16_t q = cs->palette[idx][c];
            pal16[v][c] = q;
            Byte b = (Byte)((q + 128u) / 257u);
            pal8[v][c] = b;
            if (q != (uint16_t)(b * 257u)) u8 = false;
        }
    }
    if (all_u8) *all_u8 = u8;
    image_cs_close(f, cs);
    return true;
}

void codec_cmyk_row_u8(Press *press, const Byte *src, Byte *dst, int w, const Byte decode_lut[4][256])
{ press_row_u8(press, src, dst, w, decode_lut); }
