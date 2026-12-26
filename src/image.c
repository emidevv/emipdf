// SPDX-License-Identifier: AGPL-3.0-or-later
#include "image.h"
#include "codec.h"
#include "press.h"
#include "blend.h"
#include "flate.h"
#include "native_fitz.h"
#include <string.h>

#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#include <immintrin.h>
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#include <arm_neon.h>
#endif

// Where a pixel is in the picture of the page. A layer is painted without one.
static inline Byte *pixel_at(const Frame *im, int x, int y)
{ return im->data ? im->data + 3 * ((size_t)y * (size_t)im->w + (size_t)x) : NULL; }

typedef struct {
    int first, limit;          // complete source columns [first,limit)
    double left, right, area;  // weights in device pixels
} Footprint;

typedef struct {
    uint64_t r, g, b;
} Sum64;

typedef struct {
    Color *vert;
    Sum64 *mid;
    Sum64 *left, *right;
    double *cov_vert;
    uint64_t *cov_mid, *cov_left, *cov_right;
    bool active;
} Band;

enum { MAX_POOL = 8 };

// Rows restored in stretches of so many pixels. On ARM the last few stretches
// of many rows are kept, see process_piece().
enum { STRETCH = 1024, RING = 4, RING_STEP = STRETCH * 3 + 64, WAY = 48 };
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
enum { WAY_BYTES = WAY * RING * RING_STEP };
#else
enum { WAY_BYTES = 1 };
#endif

typedef enum { SM_RGB8 = 0, SM_INDEXED, SM_U16, SM_SUB8, SM_CONVERT_8, SM_CKEY_8 } StreamMode;

typedef struct {
    uint64_t pal64[256];
    Byte pal8[256][3];
    uint16_t pal16[256][3];
    bool pal_u8;
    bool has_cmyk_lut;
    Byte cmyk_lut[4][256];
    struct Press *press;
    int ck_lo[3], ck_hi[3];
} StreamExtra;

typedef struct {
    Frame *im;
    bool transpose, flip_x, flip_y, invert[3], custom_decode, is_cmyk, has_ckey, flushed_any;
    StreamMode mode;
    int comps, raw_comps, bpc, pred, width, height, row, filter, from, to, cols_count, rows_count;
    int jpeg_orig_w, jpeg_orig_h, jpeg_scale;
    int vis_x0, vis_x1, vis_y0, vis_y1;
    int ring_count, ring_base;
    double sx, sy, top, sample_scale;
    double dec_lo[3], dec_span[3];
    Box bounds;
    size_t row_bytes, bytes, used;
    Byte *carry, *cur_buf, *prev_buf, *zero, *unpack_buf;
    uint16_t *u16_buf;
    Byte *strip_buf[MAX_POOL][2], *way_buf;
    uint16_t *tall;  // see narrow_columns()
    const Byte *prev;
    Footprint *cols;
    Color *horizontal;
    Band *ring, *kept;  // kept: the sum for row kept_y of the page, to which others add
    int kept_y;
    IccNative *icc;
    StreamExtra *extra;
} Image;

static Footprint column(int x, double min, double max, double origin, double step, int width)
{
    double a = fmax(x, min), b = fmin(x + 1, max);
    if (b <= a) return (Footprint){0, 0, 0, 0, 0};
    double lo = fmax(0, fmin(width, (a - origin) / step));
    double hi = fmax(0, fmin(width, (b - origin) / step));
    int first = (int)ceil(lo), limit = (int)floor(hi);
    if (limit < first) return (Footprint){first, first, b - a, 0, b - a};
    return (Footprint){first, limit, (first - lo) * step, (hi - limit) * step, b - a};
}

static inline Byte channel255(double v) { return (Byte)(v <= 0 ? 0 : v < 255 ? v + 0.5 : 255); }

static void flush_band(Image *s, int y)
{
    Band *b = &s->ring[y % s->ring_count];
    if (!b->active) return;
    if (s->kept && y == s->kept_y) {
        Band empty = *s->kept;
        *s->kept = *b;
        *b = empty;
        return;
    }
    int rows = s->rows_count, cols = s->cols_count;
    if (y >= 0 && y < rows) {
        s->flushed_any = true;
        double area = fmax(0, fmin(y + 1, s->bounds.y1) - fmax(y, s->bounds.y0));
        int j = s->flip_y ? rows - 1 - y : y;
        double sx = s->sx, sy = s->sy, ksx = sx * sy;
        int i0 = s->flip_x ? cols - 1 - s->from : s->from;
        size_t at0 = s->transpose ? (size_t)i0 * rows + j : (size_t)j * cols + i0;
        ptrdiff_t pstep = (s->transpose ? (ptrdiff_t)rows : 1) * (s->flip_x ? -3 : 3);
        Byte *p = s->im->data + at0 * 3;
        const Footprint *c_arr = s->cols;
        const Color *vert = b->vert;
        const Sum64 *mid = b->mid;
        const Sum64 *left = b->left, *right = b->right;
        double sc = s->sample_scale;
        double sy_s = sy * sc, ksx_s = sx * sy_s;
        if (s->has_ckey) {
            const double *cvert = b->cov_vert;
            const uint64_t *cmid = b->cov_mid, *cleft = b->cov_left, *cright = b->cov_right;
            if (s->comps == 3) {
                for (int x = s->from; x < s->to; ++x, p += pstep) {
                    const Footprint *c = &c_arr[x];
                    double cl = c->left, cr = c->right;
                    double weight = cvert[x] + (double)cmid[x] * ksx +
                                    ((double)cleft[x] * cl + (double)cright[x] * cr) * sy;
                    if (weight <= 0.0) continue;
                    if (weight > 1.0) weight = 1.0;
                    double a = 1.0 - weight;
                    double vr = vert[x].r + mid[x].r * ksx_s + (left[x].r * cl + right[x].r * cr) * sy_s;
                    double vg = vert[x].g + mid[x].g * ksx_s + (left[x].g * cl + right[x].g * cr) * sy_s;
                    double vb = vert[x].b + mid[x].b * ksx_s + (left[x].b * cl + right[x].b * cr) * sy_s;
                    if (s->custom_decode) {
                        vr = 255.0 * s->dec_lo[0] * weight + s->dec_span[0] * vr;
                        vg = 255.0 * s->dec_lo[1] * weight + s->dec_span[1] * vg;
                        vb = 255.0 * s->dec_lo[2] * weight + s->dec_span[2] * vb;
                    } else {
                        if (s->invert[0]) vr = 255.0 * weight - vr;
                        if (s->invert[1]) vg = 255.0 * weight - vg;
                        if (s->invert[2]) vb = 255.0 * weight - vb;
                    }
                    p[0] = channel255(vr + a * p[0]);
                    p[1] = channel255(vg + a * p[1]);
                    p[2] = channel255(vb + a * p[2]);
                }
            } else {
                for (int x = s->from; x < s->to; ++x, p += pstep) {
                    const Footprint *c = &c_arr[x];
                    double cl = c->left, cr = c->right;
                    double weight = cvert[x] + (double)cmid[x] * ksx +
                                    ((double)cleft[x] * cl + (double)cright[x] * cr) * sy;
                    if (weight <= 0.0) continue;
                    if (weight > 1.0) weight = 1.0;
                    double a = 1.0 - weight;
                    double vg = vert[x].r + mid[x].r * ksx_s + (left[x].r * cl + right[x].r * cr) * sy_s;
                    if (s->custom_decode) vg = 255.0 * s->dec_lo[0] * weight + s->dec_span[0] * vg;
                    else if (s->invert[0]) vg = 255.0 * weight - vg;
                    p[0] = channel255(vg + a * p[0]);
                    p[1] = channel255(vg + a * p[1]);
                    p[2] = channel255(vg + a * p[2]);
                }
            }
        } else if (s->comps == 3 && area == 1.0 && !s->invert[0] && !s->invert[1] && !s->invert[2] &&
                   !s->custom_decode && sc == 1.0) {
            for (int x = s->from; x < s->to; ++x, p += pstep) {
                const Footprint *c = &c_arr[x];
                double cl = c->left, cr = c->right;
                double vr = vert[x].r + mid[x].r * ksx + (left[x].r * cl + right[x].r * cr) * sy;
                double vg = vert[x].g + mid[x].g * ksx + (left[x].g * cl + right[x].g * cr) * sy;
                double vb = vert[x].b + mid[x].b * ksx + (left[x].b * cl + right[x].b * cr) * sy;
                if (c->area == 1.0) {
                    p[0] = channel255(vr);
                    p[1] = channel255(vg);
                    p[2] = channel255(vb);
                } else {
                    double a = 1.0 - c->area;
                    p[0] = channel255(vr + a * p[0]);
                    p[1] = channel255(vg + a * p[1]);
                    p[2] = channel255(vb + a * p[2]);
                }
            }
        } else if (s->comps == 3) {
            for (int x = s->from; x < s->to; ++x, p += pstep) {
                const Footprint *c = &c_arr[x];
                double weight = area * c->area;
                double a = 1.0 - weight;
                double cl = c->left, cr = c->right;
                double vr = vert[x].r + mid[x].r * ksx_s + (left[x].r * cl + right[x].r * cr) * sy_s;
                double vg = vert[x].g + mid[x].g * ksx_s + (left[x].g * cl + right[x].g * cr) * sy_s;
                double vb = vert[x].b + mid[x].b * ksx_s + (left[x].b * cl + right[x].b * cr) * sy_s;
                if (s->custom_decode) {
                    vr = 255.0 * s->dec_lo[0] * weight + s->dec_span[0] * vr;
                    vg = 255.0 * s->dec_lo[1] * weight + s->dec_span[1] * vg;
                    vb = 255.0 * s->dec_lo[2] * weight + s->dec_span[2] * vb;
                } else {
                    if (s->invert[0]) vr = 255.0 * weight - vr;
                    if (s->invert[1]) vg = 255.0 * weight - vg;
                    if (s->invert[2]) vb = 255.0 * weight - vb;
                }
                if (a == 0.0) {
                    p[0] = channel255(vr);
                    p[1] = channel255(vg);
                    p[2] = channel255(vb);
                } else {
                    p[0] = channel255(vr + a * p[0]);
                    p[1] = channel255(vg + a * p[1]);
                    p[2] = channel255(vb + a * p[2]);
                }
            }
        } else {
            for (int x = s->from; x < s->to; ++x, p += pstep) {
                const Footprint *c = &c_arr[x];
                double weight = area * c->area;
                double a = 1.0 - weight;
                double vg = vert[x].r + mid[x].r * ksx_s + (left[x].r * c->left + right[x].r * c->right) * sy_s;
                if (s->custom_decode) vg = 255.0 * s->dec_lo[0] * weight + s->dec_span[0] * vg;
                else if (s->invert[0]) vg = 255.0 * weight - vg;
                if (a == 0.0) {
                    Byte v = channel255(vg);
                    p[0] = v;
                    p[1] = v;
                    p[2] = v;
                } else {
                    p[0] = channel255(vg + a * p[0]);
                    p[1] = channel255(vg + a * p[1]);
                    p[2] = channel255(vg + a * p[2]);
                }
            }
        }
    }
    size_t n = (size_t)(s->to - s->from);
    memset(b->vert + s->from, 0, n * sizeof *b->vert);
    memset(b->mid + s->from, 0, n * sizeof *b->mid);
    memset(b->left + s->from, 0, n * sizeof *b->left);
    memset(b->right + s->from, 0, n * sizeof *b->right);
    if (b->cov_vert) {
        memset(b->cov_vert + s->from, 0, n * sizeof *b->cov_vert);
        memset(b->cov_mid + s->from, 0, n * sizeof *b->cov_mid);
        memset(b->cov_left + s->from, 0, n * sizeof *b->cov_left);
        memset(b->cov_right + s->from, 0, n * sizeof *b->cov_right);
    }
    b->active = false;
}

static void advance_ring(Image *s, int target_y)
{
    while (s->ring_base < target_y) {
        flush_band(s, s->ring_base);
        ++s->ring_base;
    }
}

static void flush_all(Image *s)
{
    for (int k = 0; k < s->ring_count; ++k) flush_band(s, s->ring_base + k);
}

static void reset_bands(Image *s)
{
    size_t n = (size_t)(s->to - s->from);
    for (int k = 0; k < s->ring_count; ++k) {
        Band *b = &s->ring[k];
        if (!b->active) continue;
        memset(b->vert + s->from, 0, n * sizeof *b->vert);
        memset(b->mid + s->from, 0, n * sizeof *b->mid);
        memset(b->left + s->from, 0, n * sizeof *b->left);
        memset(b->right + s->from, 0, n * sizeof *b->right);
        if (b->cov_vert) {
            memset(b->cov_vert + s->from, 0, n * sizeof *b->cov_vert);
            memset(b->cov_mid + s->from, 0, n * sizeof *b->cov_mid);
            memset(b->cov_left + s->from, 0, n * sizeof *b->cov_left);
            memset(b->cov_right + s->from, 0, n * sizeof *b->cov_right);
        }
        b->active = false;
    }
    s->ring_base = (int)floor(s->bounds.y0);
    if (s->ring_base < 0) s->ring_base = 0;
}

static void distribute_row(Image *s, int y, double height)
{
    if (height <= 0 || y < 0 || y >= s->rows_count) return;
    Band *b = &s->ring[y % s->ring_count];
    b->active = true;
    if (s->comps == 3) {
        for (int x = s->from; x < s->to; ++x) {
            Color v = s->horizontal[x];
            b->vert[x].r += v.r * height;
            b->vert[x].g += v.g * height;
            b->vert[x].b += v.b * height;
        }
    } else {
        for (int x = s->from; x < s->to; ++x) b->vert[x].r += s->horizontal[x].r * height;
    }
}

static inline int paeth_val(int a, int b, int c)
{
    int pa = b - c;
    if (pa < 0) pa = -pa;
    int pb = a - c;
    if (pb < 0) pb = -pb;
    int pc = a + b - 2 * c;
    if (pc < 0) pc = -pc;
    int p = pb <= pc ? b : c;
    int m = pb <= pc ? pb : pc;
    return pa <= m ? a : p;
}

typedef struct {
    Byte a[3], c[3];
    int j;
} RowState;

// =========================================================================
// Single-row fused PNG unfilter + horizontal integer reduction kernels
// =========================================================================

#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
static inline void rgb_none_sum_simd(const Byte *p, int n, uint32_t *out_r, uint32_t *out_g, uint32_t *out_b)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i shuf_rg = _mm256_setr_epi8(0, 3, 6, 9, 12, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, 0, 3, 6, 9, 12,
                                             -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1);
    const __m256i shuf_b = _mm256_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11,
                                            14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    __m256i acc_rg = zero, acc_b = zero;
    // n >= 11 => 3*n >= 33 bytes, so 16-byte loads at p and p+15 never over-read.
    while (n >= 11) {
        __m128i lo = _mm_loadu_si128((const __m128i *)p);
        __m128i hi = _mm_loadu_si128((const __m128i *)(p + 15));
        __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        acc_rg = _mm256_add_epi64(acc_rg, _mm256_sad_epu8(_mm256_shuffle_epi8(v, shuf_rg), zero));
        acc_b = _mm256_add_epi64(acc_b, _mm256_sad_epu8(_mm256_shuffle_epi8(v, shuf_b), zero));
        p += 30;
        n -= 10;
    }
    __m128i rg128 = _mm_add_epi64(_mm256_castsi256_si128(acc_rg), _mm256_extracti128_si256(acc_rg, 1));
    __m128i b128 = _mm_add_epi64(_mm256_castsi256_si128(acc_b), _mm256_extracti128_si256(acc_b, 1));
    if (n >= 6) {
        __m128i lo = _mm_loadu_si128((const __m128i *)p);
        __m128i z128 = _mm_setzero_si128();
        rg128 = _mm_add_epi64(rg128, _mm_sad_epu8(_mm_shuffle_epi8(lo, _mm256_castsi256_si128(shuf_rg)), z128));
        b128 = _mm_add_epi64(b128, _mm_sad_epu8(_mm_shuffle_epi8(lo, _mm256_castsi256_si128(shuf_b)), z128));
        p += 15;
        n -= 5;
    }
    uint32_t sr = (uint32_t)_mm_cvtsi128_si32(rg128);
    uint32_t sg = (uint32_t)_mm_extract_epi32(rg128, 2);
    uint32_t sb = (uint32_t)_mm_cvtsi128_si32(b128);
    while (n--) {
        sr += p[0];
        sg += p[1];
        sb += p[2];
        p += 3;
    }
    *out_r = sr;
    *out_g = sg;
    *out_b = sb;
}

static inline void rgb_sub_span_simd(const Byte *restrict sp, Byte *restrict dp, int n, Byte *ar_p, Byte *ag_p,
                                     Byte *ab_p, uint32_t *out_r, uint32_t *out_g, uint32_t *out_b)
{
    Byte ar = *ar_p, ag = *ag_p, ab = *ab_p;
    uint32_t sr = 0, sg = 0, sb = 0;
    if (n >= 11) {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i shuf_rg = _mm256_setr_epi8(0, 3, 6, 9, 12, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, 0, 3, 6, 9,
                                                 12, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1);
        const __m256i shuf_b = _mm256_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8,
                                                11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i bcast3 = _mm_setr_epi8(12, 13, 14, 12, 13, 14, 12, 13, 14, 12, 13, 14, 12, 13, 14, -1);
        __m128i carry = _mm_setr_epi8((char)ar, (char)ag, (char)ab, (char)ar, (char)ag, (char)ab, (char)ar, (char)ag,
                                      (char)ab, (char)ar, (char)ag, (char)ab, (char)ar, (char)ag, (char)ab, 0);
        __m256i acc_rg = zero, acc_b = zero;
        while (n >= 11) {
            __m128i lo = _mm_loadu_si128((const __m128i *)sp);
            __m128i hi = _mm_loadu_si128((const __m128i *)(sp + 15));
            __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            v = _mm256_add_epi8(v, _mm256_slli_si256(v, 3));
            v = _mm256_add_epi8(v, _mm256_slli_si256(v, 6));
            v = _mm256_add_epi8(v, _mm256_slli_si256(v, 12));
            __m128i ulo = _mm_add_epi8(_mm256_castsi256_si128(v), carry);
            carry = _mm_shuffle_epi8(ulo, bcast3);
            __m128i uhi = _mm_add_epi8(_mm256_extracti128_si256(v, 1), carry);
            carry = _mm_shuffle_epi8(uhi, bcast3);
            if (dp) {
                _mm_storeu_si128((__m128i *)dp, ulo);
                _mm_storeu_si128((__m128i *)(dp + 15), uhi);
                dp += 30;
            }
            if (out_r) {
                __m256i u = _mm256_inserti128_si256(_mm256_castsi128_si256(ulo), uhi, 1);
                acc_rg = _mm256_add_epi64(acc_rg, _mm256_sad_epu8(_mm256_shuffle_epi8(u, shuf_rg), zero));
                acc_b = _mm256_add_epi64(acc_b, _mm256_sad_epu8(_mm256_shuffle_epi8(u, shuf_b), zero));
            }
            sp += 30;
            n -= 10;
        }
        if (out_r) {
            __m128i rg128 = _mm_add_epi64(_mm256_castsi256_si128(acc_rg), _mm256_extracti128_si256(acc_rg, 1));
            __m128i b128 = _mm_add_epi64(_mm256_castsi256_si128(acc_b), _mm256_extracti128_si256(acc_b, 1));
            sr = (uint32_t)_mm_cvtsi128_si32(rg128);
            sg = (uint32_t)_mm_extract_epi32(rg128, 2);
            sb = (uint32_t)_mm_cvtsi128_si32(b128);
        }
        uint32_t c32 = (uint32_t)_mm_cvtsi128_si32(carry);
        ar = (Byte)c32;
        ag = (Byte)(c32 >> 8);
        ab = (Byte)(c32 >> 16);
    }
    if (dp) {
        for (int k = 0; k < n; ++k, sp += 3, dp += 3) {
            ar = (Byte)(ar + sp[0]);
            ag = (Byte)(ag + sp[1]);
            ab = (Byte)(ab + sp[2]);
            dp[0] = ar;
            dp[1] = ag;
            dp[2] = ab;
            sr += ar;
            sg += ag;
            sb += ab;
        }
    } else {
        for (int k = 0; k < n; ++k, sp += 3) {
            ar = (Byte)(ar + sp[0]);
            ag = (Byte)(ag + sp[1]);
            ab = (Byte)(ab + sp[2]);
            sr += ar;
            sg += ag;
            sb += ab;
        }
    }
    *ar_p = ar;
    *ag_p = ag;
    *ab_p = ab;
    if (out_r) {
        *out_r = sr;
        *out_g = sg;
        *out_b = sb;
    }
}

static inline void rgb_up_span_simd(const Byte *restrict sp, const Byte *restrict pp, Byte *restrict dp, int n,
                                    Byte *ar_p, Byte *ag_p, Byte *ab_p, uint32_t *out_r, uint32_t *out_g,
                                    uint32_t *out_b)
{
    uint32_t sr = 0, sg = 0, sb = 0;
    if (n >= 11) {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i shuf_rg = _mm256_setr_epi8(0, 3, 6, 9, 12, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, 0, 3, 6, 9,
                                                 12, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1);
        const __m256i shuf_b = _mm256_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8,
                                                11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        __m256i acc_rg = zero, acc_b = zero;
        while (n >= 11) {
            __m128i lo = _mm_add_epi8(_mm_loadu_si128((const __m128i *)sp), _mm_loadu_si128((const __m128i *)pp));
            __m128i hi =
                _mm_add_epi8(_mm_loadu_si128((const __m128i *)(sp + 15)), _mm_loadu_si128((const __m128i *)(pp + 15)));
            if (dp) {
                _mm_storeu_si128((__m128i *)dp, lo);
                _mm_storeu_si128((__m128i *)(dp + 15), hi);
                dp += 30;
            }
            if (out_r) {
                __m256i u = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                acc_rg = _mm256_add_epi64(acc_rg, _mm256_sad_epu8(_mm256_shuffle_epi8(u, shuf_rg), zero));
                acc_b = _mm256_add_epi64(acc_b, _mm256_sad_epu8(_mm256_shuffle_epi8(u, shuf_b), zero));
            }
            sp += 30;
            pp += 30;
            n -= 10;
        }
        if (out_r) {
            __m128i rg128 = _mm_add_epi64(_mm256_castsi256_si128(acc_rg), _mm256_extracti128_si256(acc_rg, 1));
            __m128i b128 = _mm_add_epi64(_mm256_castsi256_si128(acc_b), _mm256_extracti128_si256(acc_b, 1));
            sr = (uint32_t)_mm_cvtsi128_si32(rg128);
            sg = (uint32_t)_mm_extract_epi32(rg128, 2);
            sb = (uint32_t)_mm_cvtsi128_si32(b128);
        }
    }
    Byte ar = *ar_p, ag = *ag_p, ab = *ab_p;
    if (dp) {
        for (int k = 0; k < n; ++k, sp += 3, pp += 3, dp += 3) {
            ar = (Byte)(sp[0] + pp[0]);
            ag = (Byte)(sp[1] + pp[1]);
            ab = (Byte)(sp[2] + pp[2]);
            dp[0] = ar;
            dp[1] = ag;
            dp[2] = ab;
            sr += ar;
            sg += ag;
            sb += ab;
        }
    } else {
        for (int k = 0; k < n; ++k, sp += 3, pp += 3) {
            ar = (Byte)(sp[0] + pp[0]);
            ag = (Byte)(sp[1] + pp[1]);
            ab = (Byte)(sp[2] + pp[2]);
            sr += ar;
            sg += ag;
            sb += ab;
        }
    }
    *ar_p = ar;
    *ag_p = ag;
    *ab_p = ab;
    if (out_r) {
        *out_r = sr;
        *out_g = sg;
        *out_b = sb;
    }
}

static inline void rgb_avg_span_simd(const Byte *restrict sp, const Byte *restrict pp, Byte *restrict dp, int n,
                                     bool safe4, Byte *ar_p, Byte *ag_p, Byte *ab_p, uint32_t *out_r, uint32_t *out_g,
                                     uint32_t *out_b)
{
    Byte ar = *ar_p, ag = *ag_p, ab = *ab_p;
    uint32_t sr = 0, sg = 0, sb = 0;
    int vec_n = safe4 ? n : (n > 0 ? n - 1 : 0);
    if (vec_n > 0) {
        __m128i a = _mm_setr_epi16(ar, ag, ab, 0, 0, 0, 0, 0);
        n -= vec_n;
        while (vec_n > 0) {
            int chunk = vec_n > 255 ? 255 : vec_n;
            __m128i sum16 = _mm_setzero_si128();
            if (dp) {
                for (int k = 0; k < chunk; ++k, sp += 3, pp += 3, dp += 3) {
                    uint32_t sw, pw;
                    memcpy(&sw, sp, 4);
                    memcpy(&pw, pp, 4);
                    __m128i sv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)sw));
                    __m128i bv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)pw));
                    a = _mm_add_epi8(sv, _mm_srli_epi16(_mm_add_epi16(a, bv), 1));
                    sum16 = _mm_add_epi16(sum16, a);
                    uint32_t ow = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(a, a));
                    memcpy(dp, &ow, 4);
                }
            } else {
                for (int k = 0; k < chunk; ++k, sp += 3, pp += 3) {
                    uint32_t sw, pw;
                    memcpy(&sw, sp, 4);
                    memcpy(&pw, pp, 4);
                    __m128i sv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)sw));
                    __m128i bv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)pw));
                    a = _mm_add_epi8(sv, _mm_srli_epi16(_mm_add_epi16(a, bv), 1));
                    sum16 = _mm_add_epi16(sum16, a);
                }
            }
            if (out_r) {
                sr += (uint32_t)(uint16_t)_mm_extract_epi16(sum16, 0);
                sg += (uint32_t)(uint16_t)_mm_extract_epi16(sum16, 1);
                sb += (uint32_t)(uint16_t)_mm_extract_epi16(sum16, 2);
            }
            vec_n -= chunk;
        }
        ar = (Byte)_mm_extract_epi16(a, 0);
        ag = (Byte)_mm_extract_epi16(a, 1);
        ab = (Byte)_mm_extract_epi16(a, 2);
    }
    for (int k = 0; k < n; ++k, sp += 3, pp += 3) {
        ar = (Byte)(sp[0] + ((ar + pp[0]) >> 1));
        ag = (Byte)(sp[1] + ((ag + pp[1]) >> 1));
        ab = (Byte)(sp[2] + ((ab + pp[2]) >> 1));
        if (dp) {
            dp[0] = ar;
            dp[1] = ag;
            dp[2] = ab;
            dp += 3;
        }
        sr += ar;
        sg += ag;
        sb += ab;
    }
    *ar_p = ar;
    *ag_p = ag;
    *ab_p = ab;
    if (out_r) {
        *out_r = sr;
        *out_g = sg;
        *out_b = sb;
    }
}

static inline void rgb_paeth_span_simd(const Byte *restrict sp, const Byte *restrict pp, Byte *restrict dp, int n,
                                       bool safe4, Byte *ar_p, Byte *ag_p, Byte *ab_p, Byte *cr_p, Byte *cg_p,
                                       Byte *cb_p, uint32_t *out_r, uint32_t *out_g, uint32_t *out_b)
{
    Byte ar = *ar_p, ag = *ag_p, ab = *ab_p;
    Byte cr = *cr_p, cg = *cg_p, cb = *cb_p;
    uint32_t sr = 0, sg = 0, sb = 0;
    int vec_n = safe4 ? n : (n > 0 ? n - 1 : 0);
    if (vec_n > 0) {
        __m128i a = _mm_setr_epi16(ar, ag, ab, 0, 0, 0, 0, 0);
        __m128i c = _mm_setr_epi16(cr, cg, cb, 0, 0, 0, 0, 0);
        n -= vec_n;
        while (vec_n > 0) {
            int chunk = vec_n > 255 ? 255 : vec_n;
            __m128i sum16 = _mm_setzero_si128();
            if (dp) {
                for (int k = 0; k < chunk; ++k, sp += 3, pp += 3, dp += 3) {
                    uint32_t sw, pw;
                    memcpy(&sw, sp, 4);
                    memcpy(&pw, pp, 4);
                    __m128i sv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)sw));
                    __m128i b = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)pw));
                    __m128i bc = _mm_sub_epi16(b, c);
                    __m128i pa = _mm_abs_epi16(bc);
                    __m128i ac = _mm_sub_epi16(a, c);
                    __m128i pb = _mm_abs_epi16(ac);
                    __m128i pc = _mm_abs_epi16(_mm_add_epi16(ac, bc));
                    __m128i pa_gt_pb = _mm_cmpgt_epi16(pa, pb);
                    __m128i pb_gt_pc = _mm_cmpgt_epi16(pb, pc);
                    __m128i pa_gt_pc = _mm_cmpgt_epi16(pa, pc);
                    __m128i bc_sel = _mm_blendv_epi8(b, c, pb_gt_pc);
                    __m128i not_a = _mm_or_si128(pa_gt_pb, pa_gt_pc);
                    __m128i pred = _mm_blendv_epi8(a, bc_sel, not_a);
                    a = _mm_add_epi8(sv, pred);
                    c = b;
                    sum16 = _mm_add_epi16(sum16, a);
                    uint32_t ow = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(a, a));
                    memcpy(dp, &ow, 4);
                }
            } else {
                for (int k = 0; k < chunk; ++k, sp += 3, pp += 3) {
                    uint32_t sw, pw;
                    memcpy(&sw, sp, 4);
                    memcpy(&pw, pp, 4);
                    __m128i sv = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)sw));
                    __m128i b = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)pw));
                    __m128i bc = _mm_sub_epi16(b, c);
                    __m128i pa = _mm_abs_epi16(bc);
                    __m128i ac = _mm_sub_epi16(a, c);
                    __m128i pb = _mm_abs_epi16(ac);
                    __m128i pc = _mm_abs_epi16(_mm_add_epi16(ac, bc));
                    __m128i pa_gt_pb = _mm_cmpgt_epi16(pa, pb);
                    __m128i pb_gt_pc = _mm_cmpgt_epi16(pb, pc);
                    __m128i pa_gt_pc = _mm_cmpgt_epi16(pa, pc);
                    __m128i bc_sel = _mm_blendv_epi8(b, c, pb_gt_pc);
                    __m128i not_a = _mm_or_si128(pa_gt_pb, pa_gt_pc);
                    __m128i pred = _mm_blendv_epi8(a, bc_sel, not_a);
                    a = _mm_add_epi8(sv, pred);
                    c = b;
                    sum16 = _mm_add_epi16(sum16, a);
                }
            }
            if (out_r) {
                sr += (uint32_t)(uint16_t)_mm_extract_epi16(sum16, 0);
                sg += (uint32_t)(uint16_t)_mm_extract_epi16(sum16, 1);
                sb += (uint32_t)(uint16_t)_mm_extract_epi16(sum16, 2);
            }
            vec_n -= chunk;
        }
        ar = (Byte)_mm_extract_epi16(a, 0);
        ag = (Byte)_mm_extract_epi16(a, 1);
        ab = (Byte)_mm_extract_epi16(a, 2);
        cr = (Byte)_mm_extract_epi16(c, 0);
        cg = (Byte)_mm_extract_epi16(c, 1);
        cb = (Byte)_mm_extract_epi16(c, 2);
    }
    for (int k = 0; k < n; ++k, sp += 3, pp += 3) {
        Byte br = pp[0], bg = pp[1], bb = pp[2];
        ar = (Byte)(sp[0] + paeth_val(ar, br, cr));
        ag = (Byte)(sp[1] + paeth_val(ag, bg, cg));
        ab = (Byte)(sp[2] + paeth_val(ab, bb, cb));
        cr = br;
        cg = bg;
        cb = bb;
        if (dp) {
            dp[0] = ar;
            dp[1] = ag;
            dp[2] = ab;
            dp += 3;
        }
        sr += ar;
        sg += ag;
        sb += ab;
    }
    *ar_p = ar;
    *ag_p = ag;
    *ab_p = ab;
    *cr_p = cr;
    *cg_p = cg;
    *cb_p = cb;
    if (out_r) {
        *out_r = sr;
        *out_g = sg;
        *out_b = sb;
    }
}

static inline uint32_t gray_none_sum_simd(const Byte *p, int n)
{
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc = zero;
    while (n >= 32) {
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i *)p), zero));
        p += 32;
        n -= 32;
    }
    __m128i s128 = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    uint32_t sg = (uint32_t)_mm_cvtsi128_si32(s128) + (uint32_t)_mm_extract_epi32(s128, 2);
    while (n--) sg += *p++;
    return sg;
}

static inline uint32_t gray_up_span_simd(const Byte *restrict sp, const Byte *restrict pp, Byte *restrict dp, int n,
                                         Byte *ag_p, bool want_sum)
{
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc = zero;
    while (n >= 32) {
        __m256i u = _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)sp), _mm256_loadu_si256((const __m256i *)pp));
        if (dp) {
            _mm256_storeu_si256((__m256i *)dp, u);
            dp += 32;
        }
        if (want_sum) acc = _mm256_add_epi64(acc, _mm256_sad_epu8(u, zero));
        sp += 32;
        pp += 32;
        n -= 32;
    }
    __m128i s128 = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    uint32_t sg = (uint32_t)_mm_cvtsi128_si32(s128) + (uint32_t)_mm_extract_epi32(s128, 2);
    Byte ag = n ? *ag_p : (Byte)(sp[-1] + pp[-1]);
    for (int k = 0; k < n; ++k) {
        ag = (Byte)(sp[k] + pp[k]);
        if (dp) dp[k] = ag;
        sg += ag;
    }
    *ag_p = ag;
    return sg;
}

static inline uint32_t gray_sub_span_simd(const Byte *restrict sp, Byte *restrict dp, int n, Byte *ag_p, bool want_sum)
{
    Byte ag = *ag_p;
    uint32_t sg = 0;
    if (n >= 16) {
        const __m128i zero = _mm_setzero_si128();
        const __m128i bcast15 = _mm_set1_epi8(15);
        __m128i carry = _mm_set1_epi8((char)ag);
        __m128i acc = zero;
        while (n >= 16) {
            __m128i v = _mm_loadu_si128((const __m128i *)sp);
            v = _mm_add_epi8(v, _mm_slli_si128(v, 1));
            v = _mm_add_epi8(v, _mm_slli_si128(v, 2));
            v = _mm_add_epi8(v, _mm_slli_si128(v, 4));
            v = _mm_add_epi8(v, _mm_slli_si128(v, 8));
            v = _mm_add_epi8(v, carry);
            carry = _mm_shuffle_epi8(v, bcast15);
            if (dp) {
                _mm_storeu_si128((__m128i *)dp, v);
                dp += 16;
            }
            if (want_sum) acc = _mm_add_epi64(acc, _mm_sad_epu8(v, zero));
            sp += 16;
            n -= 16;
        }
        if (want_sum) sg = (uint32_t)_mm_cvtsi128_si32(acc) + (uint32_t)_mm_extract_epi32(acc, 2);
        ag = (Byte)_mm_cvtsi128_si32(carry);
    }
    for (int k = 0; k < n; ++k) {
        ag = (Byte)(ag + sp[k]);
        if (dp) dp[k] = ag;
        sg += ag;
    }
    *ag_p = ag;
    return sg;
}

#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
static inline void rgb_none_sum_simd(const Byte *p, int n, uint32_t *out_r, uint32_t *out_g, uint32_t *out_b)
{
    uint32x4_t acc_r = vdupq_n_u32(0), acc_g = vdupq_n_u32(0), acc_b = vdupq_n_u32(0);
    while (n >= 16) {
        int batch = n >> 4;
        if (batch > 128) batch = 128;
        uint16x8_t sr = vdupq_n_u16(0), sg = vdupq_n_u16(0), sb = vdupq_n_u16(0);
        for (int k = 0; k < batch; ++k, p += 48) {
            uint8x16x3_t v = vld3q_u8(p);
            sr = vpadalq_u8(sr, v.val[0]);
            sg = vpadalq_u8(sg, v.val[1]);
            sb = vpadalq_u8(sb, v.val[2]);
        }
        acc_r = vpadalq_u16(acc_r, sr);
        acc_g = vpadalq_u16(acc_g, sg);
        acc_b = vpadalq_u16(acc_b, sb);
        n -= batch << 4;
    }
    if (n >= 8) {
        uint8x8x3_t v = vld3_u8(p);
        uint8x8_t z = vdup_n_u8(0);
        acc_r = vpadalq_u16(acc_r, vpaddlq_u8(vcombine_u8(v.val[0], z)));
        acc_g = vpadalq_u16(acc_g, vpaddlq_u8(vcombine_u8(v.val[1], z)));
        acc_b = vpadalq_u16(acc_b, vpaddlq_u8(vcombine_u8(v.val[2], z)));
        p += 24;
        n -= 8;
    }
    uint32_t sr = vaddvq_u32(acc_r), sg = vaddvq_u32(acc_g), sb = vaddvq_u32(acc_b);
    while (n--) {
        sr += p[0];
        sg += p[1];
        sb += p[2];
        p += 3;
    }
    *out_r = sr;
    *out_g = sg;
    *out_b = sb;
}

static inline uint8x16_t neon_prefix16(uint8x16_t v, uint8x16_t zero, uint8x16_t carry)
{
    v = vaddq_u8(v, vextq_u8(zero, v, 15));
    v = vaddq_u8(v, vextq_u8(zero, v, 14));
    v = vaddq_u8(v, vextq_u8(zero, v, 12));
    v = vaddq_u8(v, vextq_u8(zero, v, 8));
    return vaddq_u8(v, carry);
}

static inline void rgb_sub_span_simd(const Byte *restrict sp, Byte *restrict dp, int n, Byte *ar_p, Byte *ag_p,
                                     Byte *ab_p, uint32_t *out_r, uint32_t *out_g, uint32_t *out_b)
{
    Byte ar = *ar_p, ag = *ag_p, ab = *ab_p;
    uint32_t sr = 0, sg = 0, sb = 0;
    if (n >= 16) {
        uint8x16_t z = vdupq_n_u8(0);
        uint8x16_t cr = vdupq_n_u8(ar), cg = vdupq_n_u8(ag), cb = vdupq_n_u8(ab);
        uint32x4_t acc_r = vdupq_n_u32(0), acc_g = vdupq_n_u32(0), acc_b = vdupq_n_u32(0);
        while (n >= 16) {
            int batch = n >> 4;
            if (batch > 128) batch = 128;
            uint16x8_t br = vdupq_n_u16(0), bg = vdupq_n_u16(0), bb = vdupq_n_u16(0);
            for (int k = 0; k < batch; ++k, sp += 48) {
                uint8x16x3_t v = vld3q_u8(sp);
                v.val[0] = neon_prefix16(v.val[0], z, cr);
                v.val[1] = neon_prefix16(v.val[1], z, cg);
                v.val[2] = neon_prefix16(v.val[2], z, cb);
                cr = vdupq_laneq_u8(v.val[0], 15);
                cg = vdupq_laneq_u8(v.val[1], 15);
                cb = vdupq_laneq_u8(v.val[2], 15);
                if (dp) {
                    vst3q_u8(dp, v);
                    dp += 48;
                }
                if (out_r) {
                    br = vpadalq_u8(br, v.val[0]);
                    bg = vpadalq_u8(bg, v.val[1]);
                    bb = vpadalq_u8(bb, v.val[2]);
                }
            }
            if (out_r) {
                acc_r = vpadalq_u16(acc_r, br);
                acc_g = vpadalq_u16(acc_g, bg);
                acc_b = vpadalq_u16(acc_b, bb);
            }
            n -= batch << 4;
        }
        if (out_r) {
            sr = vaddvq_u32(acc_r);
            sg = vaddvq_u32(acc_g);
            sb = vaddvq_u32(acc_b);
        }
        ar = vgetq_lane_u8(cr, 0);
        ag = vgetq_lane_u8(cg, 0);
        ab = vgetq_lane_u8(cb, 0);
    }
    for (int k = 0; k < n; ++k, sp += 3) {
        ar = (Byte)(ar + sp[0]);
        ag = (Byte)(ag + sp[1]);
        ab = (Byte)(ab + sp[2]);
        if (dp) {
            dp[0] = ar;
            dp[1] = ag;
            dp[2] = ab;
            dp += 3;
        }
        sr += ar;
        sg += ag;
        sb += ab;
    }
    *ar_p = ar;
    *ag_p = ag;
    *ab_p = ab;
    if (out_r) {
        *out_r = sr;
        *out_g = sg;
        *out_b = sb;
    }
}

static inline void rgb_up_span_simd(const Byte *restrict sp, const Byte *restrict pp, Byte *restrict dp, int n,
                                    Byte *ar_p, Byte *ag_p, Byte *ab_p, uint32_t *out_r, uint32_t *out_g,
                                    uint32_t *out_b)
{
    uint32_t sr = 0, sg = 0, sb = 0;
    uint32x4_t acc_r = vdupq_n_u32(0), acc_g = vdupq_n_u32(0), acc_b = vdupq_n_u32(0);
    while (n >= 16) {
        int batch = n >> 4;
        if (batch > 128) batch = 128;
        uint16x8_t br = vdupq_n_u16(0), bg = vdupq_n_u16(0), bb = vdupq_n_u16(0);
        for (int k = 0; k < batch; ++k, sp += 48, pp += 48) {
            uint8x16x3_t s = vld3q_u8(sp), pr = vld3q_u8(pp), u;
            u.val[0] = vaddq_u8(s.val[0], pr.val[0]);
            u.val[1] = vaddq_u8(s.val[1], pr.val[1]);
            u.val[2] = vaddq_u8(s.val[2], pr.val[2]);
            if (dp) {
                vst3q_u8(dp, u);
                dp += 48;
            }
            if (out_r) {
                br = vpadalq_u8(br, u.val[0]);
                bg = vpadalq_u8(bg, u.val[1]);
                bb = vpadalq_u8(bb, u.val[2]);
            }
        }
        if (out_r) {
            acc_r = vpadalq_u16(acc_r, br);
            acc_g = vpadalq_u16(acc_g, bg);
            acc_b = vpadalq_u16(acc_b, bb);
        }
        n -= batch << 4;
    }
    if (out_r) {
        sr = vaddvq_u32(acc_r);
        sg = vaddvq_u32(acc_g);
        sb = vaddvq_u32(acc_b);
    }
    Byte ar = n ? *ar_p : (Byte)(sp[-3] + pp[-3]);
    Byte ag = n ? *ag_p : (Byte)(sp[-2] + pp[-2]);
    Byte ab = n ? *ab_p : (Byte)(sp[-1] + pp[-1]);
    for (int k = 0; k < n; ++k, sp += 3, pp += 3) {
        ar = (Byte)(sp[0] + pp[0]);
        ag = (Byte)(sp[1] + pp[1]);
        ab = (Byte)(sp[2] + pp[2]);
        if (dp) {
            dp[0] = ar;
            dp[1] = ag;
            dp[2] = ab;
            dp += 3;
        }
        sr += ar;
        sg += ag;
        sb += ab;
    }
    *ar_p = ar;
    *ag_p = ag;
    *ab_p = ab;
    if (out_r) {
        *out_r = sr;
        *out_g = sg;
        *out_b = sb;
    }
}

static inline void rgb_avg_span_simd(const Byte *restrict sp, const Byte *restrict pp, Byte *restrict dp, int n,
                                     bool safe4, Byte *ar_p, Byte *ag_p, Byte *ab_p, uint32_t *out_r, uint32_t *out_g,
                                     uint32_t *out_b)
{
    Byte ar = *ar_p, ag = *ag_p, ab = *ab_p;
    uint32_t sr = 0, sg = 0, sb = 0;
    int vec_n = safe4 ? n : (n > 0 ? n - 1 : 0);
    if (vec_n > 0) {
        uint8x8_t a = vreinterpret_u8_u32(vdup_n_u32((uint32_t)ar | ((uint32_t)ag << 8) | ((uint32_t)ab << 16)));
        n -= vec_n;
        while (vec_n > 0) {
            int chunk = vec_n > 255 ? 255 : vec_n;
            uint16x8_t sum16 = vdupq_n_u16(0);
            for (int k = 0; k < chunk; ++k, sp += 3, pp += 3) {
                uint32_t sw, pw;
                memcpy(&sw, sp, 4);
                memcpy(&pw, pp, 4);
                uint8x8_t sv = vreinterpret_u8_u32(vdup_n_u32(sw));
                uint8x8_t bv = vreinterpret_u8_u32(vdup_n_u32(pw));
                a = vadd_u8(sv, vhadd_u8(a, bv));
                sum16 = vaddw_u8(sum16, a);
                if (dp) {
                    uint32_t ow = vget_lane_u32(vreinterpret_u32_u8(a), 0);
                    memcpy(dp, &ow, 4);
                    dp += 3;
                }
            }
            if (out_r) {
                sr += vgetq_lane_u16(sum16, 0);
                sg += vgetq_lane_u16(sum16, 1);
                sb += vgetq_lane_u16(sum16, 2);
            }
            vec_n -= chunk;
        }
        uint32_t a32 = vget_lane_u32(vreinterpret_u32_u8(a), 0);
        ar = (Byte)a32;
        ag = (Byte)(a32 >> 8);
        ab = (Byte)(a32 >> 16);
    }
    for (int k = 0; k < n; ++k, sp += 3, pp += 3) {
        ar = (Byte)(sp[0] + ((ar + pp[0]) >> 1));
        ag = (Byte)(sp[1] + ((ag + pp[1]) >> 1));
        ab = (Byte)(sp[2] + ((ab + pp[2]) >> 1));
        if (dp) {
            dp[0] = ar;
            dp[1] = ag;
            dp[2] = ab;
            dp += 3;
        }
        sr += ar;
        sg += ag;
        sb += ab;
    }
    *ar_p = ar;
    *ag_p = ag;
    *ab_p = ab;
    if (out_r) {
        *out_r = sr;
        *out_g = sg;
        *out_b = sb;
    }
}

static inline void rgb_paeth_span_simd(const Byte *restrict sp, const Byte *restrict pp, Byte *restrict dp, int n,
                                       bool safe4, Byte *ar_p, Byte *ag_p, Byte *ab_p, Byte *cr_p, Byte *cg_p,
                                       Byte *cb_p, uint32_t *out_r, uint32_t *out_g, uint32_t *out_b)
{
    Byte ar = *ar_p, ag = *ag_p, ab = *ab_p;
    Byte cr = *cr_p, cg = *cg_p, cb = *cb_p;
    uint32_t sr = 0, sg = 0, sb = 0;
    int vec_n = safe4 ? n : (n > 0 ? n - 1 : 0);
    if (vec_n > 0) {
        int16_t ai[4] = {ar, ag, ab, 0}, ci[4] = {cr, cg, cb, 0};
        int16x4_t a = vld1_s16(ai), c = vld1_s16(ci);
        n -= vec_n;
        while (vec_n > 0) {
            int chunk = vec_n > 255 ? 255 : vec_n;
            uint16x4_t sum16 = vdup_n_u16(0);
            for (int k = 0; k < chunk; ++k, sp += 3, pp += 3) {
                uint32_t sw, pw;
                memcpy(&sw, sp, 4);
                memcpy(&pw, pp, 4);
                int16x4_t sv = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(sw)))));
                int16x4_t b = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(pw)))));
                int16x4_t bc = vsub_s16(b, c);
                int16x4_t pa = vabs_s16(bc);
                int16x4_t ac = vsub_s16(a, c);
                int16x4_t pb = vabs_s16(ac);
                int16x4_t pc = vabs_s16(vadd_s16(ac, bc));
                uint16x4_t pa_gt_pb = vcgt_s16(pa, pb);
                uint16x4_t pb_gt_pc = vcgt_s16(pb, pc);
                uint16x4_t pa_gt_pc = vcgt_s16(pa, pc);
                int16x4_t bc_sel = vbsl_s16(pb_gt_pc, c, b);
                uint16x4_t not_a = vorr_u16(pa_gt_pb, pa_gt_pc);
                int16x4_t pred = vbsl_s16(not_a, bc_sel, a);
                a = vreinterpret_s16_u8(vadd_u8(vreinterpret_u8_s16(sv), vreinterpret_u8_s16(pred)));
                c = b;
                sum16 = vadd_u16(sum16, vreinterpret_u16_s16(a));
                if (dp) {
                    uint8x8_t pk = vqmovun_s16(vcombine_s16(a, a));
                    uint32_t ow = vget_lane_u32(vreinterpret_u32_u8(pk), 0);
                    memcpy(dp, &ow, 4);
                    dp += 3;
                }
            }
            if (out_r) {
                sr += vget_lane_u16(sum16, 0);
                sg += vget_lane_u16(sum16, 1);
                sb += vget_lane_u16(sum16, 2);
            }
            vec_n -= chunk;
        }
        ar = (Byte)vget_lane_s16(a, 0);
        ag = (Byte)vget_lane_s16(a, 1);
        ab = (Byte)vget_lane_s16(a, 2);
        cr = (Byte)vget_lane_s16(c, 0);
        cg = (Byte)vget_lane_s16(c, 1);
        cb = (Byte)vget_lane_s16(c, 2);
    }
    for (int k = 0; k < n; ++k, sp += 3, pp += 3) {
        Byte br = pp[0], bg = pp[1], bb = pp[2];
        ar = (Byte)(sp[0] + paeth_val(ar, br, cr));
        ag = (Byte)(sp[1] + paeth_val(ag, bg, cg));
        ab = (Byte)(sp[2] + paeth_val(ab, bb, cb));
        cr = br;
        cg = bg;
        cb = bb;
        if (dp) {
            dp[0] = ar;
            dp[1] = ag;
            dp[2] = ab;
            dp += 3;
        }
        sr += ar;
        sg += ag;
        sb += ab;
    }
    *ar_p = ar;
    *ag_p = ag;
    *ab_p = ab;
    *cr_p = cr;
    *cg_p = cg;
    *cb_p = cb;
    if (out_r) {
        *out_r = sr;
        *out_g = sg;
        *out_b = sb;
    }
}

static inline uint32_t gray_none_sum_simd(const Byte *p, int n)
{
    uint32x4_t acc = vdupq_n_u32(0);
    while (n >= 16) {
        int batch = n >> 4;
        if (batch > 128) batch = 128;
        uint16x8_t b = vdupq_n_u16(0);
        for (int k = 0; k < batch; ++k, p += 16) b = vpadalq_u8(b, vld1q_u8(p));
        acc = vpadalq_u16(acc, b);
        n -= batch << 4;
    }
    uint32_t sg = vaddvq_u32(acc);
    while (n--) sg += *p++;
    return sg;
}

static inline uint32_t gray_up_span_simd(const Byte *restrict sp, const Byte *restrict pp, Byte *restrict dp, int n,
                                         Byte *ag_p, bool want_sum)
{
    uint32x4_t acc = vdupq_n_u32(0);
    while (n >= 16) {
        int batch = n >> 4;
        if (batch > 128) batch = 128;
        uint16x8_t b = vdupq_n_u16(0);
        for (int k = 0; k < batch; ++k, sp += 16, pp += 16) {
            uint8x16_t u = vaddq_u8(vld1q_u8(sp), vld1q_u8(pp));
            if (dp) {
                vst1q_u8(dp, u);
                dp += 16;
            }
            if (want_sum) b = vpadalq_u8(b, u);
        }
        if (want_sum) acc = vpadalq_u16(acc, b);
        n -= batch << 4;
    }
    uint32_t sg = want_sum ? vaddvq_u32(acc) : 0;
    Byte ag = n ? *ag_p : (Byte)(sp[-1] + pp[-1]);
    for (int k = 0; k < n; ++k) {
        ag = (Byte)(sp[k] + pp[k]);
        if (dp) dp[k] = ag;
        sg += ag;
    }
    *ag_p = ag;
    return sg;
}

static inline uint32_t gray_sub_span_simd(const Byte *restrict sp, Byte *restrict dp, int n, Byte *ag_p, bool want_sum)
{
    Byte ag = *ag_p;
    uint32_t sg = 0;
    if (n >= 16) {
        uint8x16_t z = vdupq_n_u8(0), c = vdupq_n_u8(ag);
        uint32x4_t acc = vdupq_n_u32(0);
        while (n >= 16) {
            int batch = n >> 4;
            if (batch > 128) batch = 128;
            uint16x8_t b = vdupq_n_u16(0);
            for (int k = 0; k < batch; ++k, sp += 16) {
                uint8x16_t u = neon_prefix16(vld1q_u8(sp), z, c);
                c = vdupq_laneq_u8(u, 15);
                if (dp) {
                    vst1q_u8(dp, u);
                    dp += 16;
                }
                if (want_sum) b = vpadalq_u8(b, u);
            }
            if (want_sum) acc = vpadalq_u16(acc, b);
            n -= batch << 4;
        }
        if (want_sum) sg = vaddvq_u32(acc);
        ag = vgetq_lane_u8(c, 0);
    }
    for (int k = 0; k < n; ++k) {
        ag = (Byte)(ag + sp[k]);
        if (dp) dp[k] = ag;
        sg += ag;
    }
    *ag_p = ag;
    return sg;
}
#endif

static inline void rgb_step_span(int kind, const Byte *restrict src, const Byte *restrict prior, Byte *restrict dst,
                                 RowState *st, int target, int width, uint32_t *out_r, uint32_t *out_g, uint32_t *out_b)
{
    int j = st->j;
    int n = target - j;
    if (n <= 0) {
        if (out_r) *out_r = *out_g = *out_b = 0;
        return;
    }
    const Byte *sp = src + (size_t)j * 3;
    const Byte *pp = prior ? prior + (size_t)j * 3 : NULL;
    Byte *dp = dst ? dst + (size_t)j * 3 : NULL;

#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
    switch (kind) {
    case 0:
        if (out_r) rgb_none_sum_simd(sp, n, out_r, out_g, out_b);
        sp += (size_t)(n - 1) * 3;
        st->a[0] = sp[0];
        st->a[1] = sp[1];
        st->a[2] = sp[2];
        st->j = target;
        return;
    case 1:
        rgb_sub_span_simd(sp, dp, n, &st->a[0], &st->a[1], &st->a[2], out_r, out_g, out_b);
        st->j = target;
        return;
    case 2:
        rgb_up_span_simd(sp, pp, dp, n, &st->a[0], &st->a[1], &st->a[2], out_r, out_g, out_b);
        st->j = target;
        return;
    case 3:
        rgb_avg_span_simd(sp, pp, dp, n, target < width, &st->a[0], &st->a[1], &st->a[2], out_r, out_g, out_b);
        st->j = target;
        return;
    case 4:
        rgb_paeth_span_simd(sp, pp, dp, n, target < width, &st->a[0], &st->a[1], &st->a[2], &st->c[0], &st->c[1],
                            &st->c[2], out_r, out_g, out_b);
        st->j = target;
        return;
    }
#else
    (void)width;
    uint32_t sr = 0, sg = 0, sb = 0;
    Byte ar = st->a[0], ag = st->a[1], ab = st->a[2];
    Byte cr = st->c[0], cg = st->c[1], cb = st->c[2];
    switch (kind) {
    case 0:
        if (out_r) {
            for (int k = 0; k < n; ++k, sp += 3) {
                sr += sp[0];
                sg += sp[1];
                sb += sp[2];
            }
            ar = sp[-3];
            ag = sp[-2];
            ab = sp[-1];
        } else {
            sp += (size_t)(n - 1) * 3;
            ar = sp[0];
            ag = sp[1];
            ab = sp[2];
        }
        break;
    case 1:
        for (int k = 0; k < n; ++k, sp += 3) {
            ar = (Byte)(ar + sp[0]);
            ag = (Byte)(ag + sp[1]);
            ab = (Byte)(ab + sp[2]);
            if (dp) {
                dp[0] = ar;
                dp[1] = ag;
                dp[2] = ab;
                dp += 3;
            }
            sr += ar;
            sg += ag;
            sb += ab;
        }
        break;
    case 2:
        for (int k = 0; k < n; ++k, sp += 3, pp += 3) {
            ar = (Byte)(sp[0] + pp[0]);
            ag = (Byte)(sp[1] + pp[1]);
            ab = (Byte)(sp[2] + pp[2]);
            if (dp) {
                dp[0] = ar;
                dp[1] = ag;
                dp[2] = ab;
                dp += 3;
            }
            sr += ar;
            sg += ag;
            sb += ab;
        }
        break;
    case 3:
        for (int k = 0; k < n; ++k, sp += 3, pp += 3) {
            ar = (Byte)(sp[0] + ((ar + pp[0]) >> 1));
            ag = (Byte)(sp[1] + ((ag + pp[1]) >> 1));
            ab = (Byte)(sp[2] + ((ab + pp[2]) >> 1));
            if (dp) {
                dp[0] = ar;
                dp[1] = ag;
                dp[2] = ab;
                dp += 3;
            }
            sr += ar;
            sg += ag;
            sb += ab;
        }
        break;
    case 4:
        for (int k = 0; k < n; ++k, sp += 3, pp += 3) {
            Byte br = pp[0], bg = pp[1], bb = pp[2];
            ar = (Byte)(sp[0] + paeth_val(ar, br, cr));
            ag = (Byte)(sp[1] + paeth_val(ag, bg, cg));
            ab = (Byte)(sp[2] + paeth_val(ab, bb, cb));
            cr = br;
            cg = bg;
            cb = bb;
            if (dp) {
                dp[0] = ar;
                dp[1] = ag;
                dp[2] = ab;
                dp += 3;
            }
            sr += ar;
            sg += ag;
            sb += ab;
        }
        break;
    }
    st->a[0] = ar;
    st->a[1] = ag;
    st->a[2] = ab;
    st->c[0] = cr;
    st->c[1] = cg;
    st->c[2] = cb;
    st->j = target;
    if (out_r) {
        *out_r = sr;
        *out_g = sg;
        *out_b = sb;
    }
#endif
}

static inline void gray_step_span(int kind, const Byte *restrict src, const Byte *restrict prior, Byte *restrict dst,
                                  RowState *st, int target, uint32_t *out_g)
{
    int j = st->j;
    int n = target - j;
    if (n <= 0) {
        if (out_g) *out_g = 0;
        return;
    }
    const Byte *sp = src + j;
    const Byte *pp = prior ? prior + j : NULL;
    Byte *dp = dst ? dst + j : NULL;
    uint32_t sg = 0;
    Byte ag = st->a[0], cg = st->c[0];

#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
    if (kind == 0) {
        if (out_g) *out_g = gray_none_sum_simd(sp, n);
        st->a[0] = sp[n - 1];
        st->j = target;
        return;
    }
    if (kind == 1) {
        sg = gray_sub_span_simd(sp, dp, n, &st->a[0], out_g != NULL);
        st->j = target;
        if (out_g) *out_g = sg;
        return;
    }
    if (kind == 2) {
        sg = gray_up_span_simd(sp, pp, dp, n, &st->a[0], out_g != NULL);
        st->j = target;
        if (out_g) *out_g = sg;
        return;
    }
#endif
    switch (kind) {
    case 0:
        if (out_g)
            for (int k = 0; k < n; ++k) sg += sp[k];
        ag = sp[n - 1];
        break;
    case 1:
        for (int k = 0; k < n; ++k) {
            ag = (Byte)(ag + sp[k]);
            if (dp) dp[k] = ag;
            sg += ag;
        }
        break;
    case 2:
        for (int k = 0; k < n; ++k) {
            ag = (Byte)(sp[k] + pp[k]);
            if (dp) dp[k] = ag;
            sg += ag;
        }
        break;
    case 3:
        for (int k = 0; k < n; ++k) {
            ag = (Byte)(sp[k] + ((ag + pp[k]) >> 1));
            if (dp) dp[k] = ag;
            sg += ag;
        }
        break;
    case 4:
        for (int k = 0; k < n; ++k) {
            Byte bg = pp[k];
            ag = (Byte)(sp[k] + paeth_val(ag, bg, cg));
            cg = bg;
            if (dp) dp[k] = ag;
            sg += ag;
        }
        break;
    }
    st->a[0] = ag;
    st->c[0] = cg;
    st->j = target;
    if (out_g) *out_g = sg;
}

// =========================================================================
// Multi-row parallel SIMD Paeth & Average across independent PNG strips
// (4 rows at once in AVX2 __m256i, 2 rows at once in NEON int16x8_t/uint8x8_t)
// =========================================================================

#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#define TRANSPOSE4X4_RGB_IN(p0, p1, p2, p3, shuf, q0, q1, q2, q3)                       \
    do {                                                                                \
        __m128i r0_ = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p0)), (shuf)); \
        __m128i r1_ = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p1)), (shuf)); \
        __m128i r2_ = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p2)), (shuf)); \
        __m128i r3_ = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p3)), (shuf)); \
        __m128i t0_ = _mm_unpacklo_epi32(r0_, r1_);                                     \
        __m128i t1_ = _mm_unpacklo_epi32(r2_, r3_);                                     \
        __m128i t2_ = _mm_unpackhi_epi32(r0_, r1_);                                     \
        __m128i t3_ = _mm_unpackhi_epi32(r2_, r3_);                                     \
        (q0) = _mm_unpacklo_epi64(t0_, t1_);                                            \
        (q1) = _mm_unpackhi_epi64(t0_, t1_);                                            \
        (q2) = _mm_unpacklo_epi64(t2_, t3_);                                            \
        (q3) = _mm_unpackhi_epi64(t2_, t3_);                                            \
    } while (0)

#define TRANSPOSE4X4_RGB_OUT(o0, o1, o2, o3, shuf, dp0, dp1, dp2, dp3)                                    \
    do {                                                                                                  \
        __m128i ot0_ = _mm_unpacklo_epi32((o0), (o1));                                                    \
        __m128i ot1_ = _mm_unpacklo_epi32((o2), (o3));                                                    \
        __m128i ot2_ = _mm_unpackhi_epi32((o0), (o1));                                                    \
        __m128i ot3_ = _mm_unpackhi_epi32((o2), (o3));                                                    \
        if (dp0) {                                                                                        \
            _mm_storeu_si128((__m128i *)(dp0), _mm_shuffle_epi8(_mm_unpacklo_epi64(ot0_, ot1_), (shuf))); \
            (dp0) += 12;                                                                                  \
        }                                                                                                 \
        if (dp1) {                                                                                        \
            _mm_storeu_si128((__m128i *)(dp1), _mm_shuffle_epi8(_mm_unpackhi_epi64(ot0_, ot1_), (shuf))); \
            (dp1) += 12;                                                                                  \
        }                                                                                                 \
        if (dp2) {                                                                                        \
            _mm_storeu_si128((__m128i *)(dp2), _mm_shuffle_epi8(_mm_unpacklo_epi64(ot2_, ot3_), (shuf))); \
            (dp2) += 12;                                                                                  \
        }                                                                                                 \
        if (dp3) {                                                                                        \
            _mm_storeu_si128((__m128i *)(dp3), _mm_shuffle_epi8(_mm_unpackhi_epi64(ot2_, ot3_), (shuf))); \
            (dp3) += 12;                                                                                  \
        }                                                                                                 \
    } while (0)

#define PAETH4_PIXEL_AVX2(s_u8, p_u8)                               \
    do {                                                            \
        __m256i sv_ = _mm256_cvtepu8_epi16(s_u8);                   \
        __m256i b_ = _mm256_cvtepu8_epi16(p_u8);                    \
        __m256i bc_ = _mm256_sub_epi16(b_, c);                      \
        __m256i pa_ = _mm256_abs_epi16(bc_);                        \
        __m256i ac_ = _mm256_sub_epi16(a, c);                       \
        __m256i pb_ = _mm256_abs_epi16(ac_);                        \
        __m256i pc_ = _mm256_abs_epi16(_mm256_add_epi16(ac_, bc_)); \
        __m256i pa_gt_pb_ = _mm256_cmpgt_epi16(pa_, pb_);           \
        __m256i pb_gt_pc_ = _mm256_cmpgt_epi16(pb_, pc_);           \
        __m256i pa_gt_pc_ = _mm256_cmpgt_epi16(pa_, pc_);           \
        __m256i bc_sel_ = _mm256_blendv_epi8(b_, c, pb_gt_pc_);     \
        __m256i not_a_ = _mm256_or_si256(pa_gt_pb_, pa_gt_pc_);     \
        __m256i pred_ = _mm256_blendv_epi8(a, bc_sel_, not_a_);     \
        a = _mm256_add_epi8(sv_, pred_);                            \
        c = b_;                                                     \
        sum16 = _mm256_add_epi16(sum16, a);                         \
    } while (0)

#define AVG4_PIXEL_AVX2(s_u8, p_u8)                                               \
    do {                                                                          \
        __m256i sv_ = _mm256_cvtepu8_epi16(s_u8);                                 \
        __m256i bv_ = _mm256_cvtepu8_epi16(p_u8);                                 \
        a = _mm256_add_epi8(sv_, _mm256_srli_epi16(_mm256_add_epi16(a, bv_), 1)); \
        sum16 = _mm256_add_epi16(sum16, a);                                       \
    } while (0)

static inline void paeth4_span_avx2(const Byte *const src[4], const Byte *const prior[4], Byte *const dst[4],
                                    bool any_dst, int *cur_j, int target, int width, __m256i *a_io, __m256i *c_io,
                                    uint32_t out_r[4], uint32_t out_g[4], uint32_t out_b[4])
{
    int j = *cur_j;
    int n = target - j;
    if (n <= 0) {
        if (out_r) {
            memset(out_r, 0, 16);
            memset(out_g, 0, 16);
            memset(out_b, 0, 16);
        }
        return;
    }
    size_t off = (size_t)j * 3;
    const Byte *sp0 = src[0] + off, *sp1 = src[1] + off, *sp2 = src[2] + off, *sp3 = src[3] + off;
    const Byte *pp0 = prior[0] + off, *pp1 = prior[1] + off, *pp2 = prior[2] + off, *pp3 = prior[3] + off;
    Byte *dp0 = dst[0] ? dst[0] + off : NULL;
    Byte *dp1 = dst[1] ? dst[1] + off : NULL;
    Byte *dp2 = dst[2] ? dst[2] + off : NULL;
    Byte *dp3 = dst[3] ? dst[3] + off : NULL;
    __m256i a = *a_io, c = *c_io;
    uint32_t sr[4] = {0}, sg[4] = {0}, sb[4] = {0};

    // 4-pixel-per-row (16 pixels/iter) 4x4 transpose path.
    // Guard: width - j_last >= 6 guarantees 16-byte loads never over-read past 3*width.
    int quad_n = (width - j >= 6) ? (width - j - 2) : 0;
    if (quad_n > n) quad_n = n;
    quad_n &= ~3;
    if (quad_n > 0) {
        const __m128i shuf_in = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        const __m128i shuf_out = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        n -= quad_n;
        while (quad_n > 0) {
            int chunk = quad_n > 252 ? 252 : quad_n;
            __m256i sum16 = _mm256_setzero_si256();
            if (!any_dst) {
                for (int k = 0; k < chunk;
                     k += 4, sp0 += 12, sp1 += 12, sp2 += 12, sp3 += 12, pp0 += 12, pp1 += 12, pp2 += 12, pp3 += 12) {
                    __m128i sq0, sq1, sq2, sq3, pq0, pq1, pq2, pq3;
                    TRANSPOSE4X4_RGB_IN(sp0, sp1, sp2, sp3, shuf_in, sq0, sq1, sq2, sq3);
                    TRANSPOSE4X4_RGB_IN(pp0, pp1, pp2, pp3, shuf_in, pq0, pq1, pq2, pq3);
                    PAETH4_PIXEL_AVX2(sq0, pq0);
                    PAETH4_PIXEL_AVX2(sq1, pq1);
                    PAETH4_PIXEL_AVX2(sq2, pq2);
                    PAETH4_PIXEL_AVX2(sq3, pq3);
                }
            } else {
                for (int k = 0; k < chunk;
                     k += 4, sp0 += 12, sp1 += 12, sp2 += 12, sp3 += 12, pp0 += 12, pp1 += 12, pp2 += 12, pp3 += 12) {
                    __m128i sq0, sq1, sq2, sq3, pq0, pq1, pq2, pq3;
                    TRANSPOSE4X4_RGB_IN(sp0, sp1, sp2, sp3, shuf_in, sq0, sq1, sq2, sq3);
                    TRANSPOSE4X4_RGB_IN(pp0, pp1, pp2, pp3, shuf_in, pq0, pq1, pq2, pq3);
                    PAETH4_PIXEL_AVX2(sq0, pq0);
                    __m128i o0 = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                    PAETH4_PIXEL_AVX2(sq1, pq1);
                    __m128i o1 = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                    PAETH4_PIXEL_AVX2(sq2, pq2);
                    __m128i o2 = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                    PAETH4_PIXEL_AVX2(sq3, pq3);
                    __m128i o3 = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                    TRANSPOSE4X4_RGB_OUT(o0, o1, o2, o3, shuf_out, dp0, dp1, dp2, dp3);
                }
            }
            if (out_r) {
                uint16_t tmp[16];
                _mm256_storeu_si256((__m256i *)tmp, sum16);
                for (int r = 0; r < 4; ++r) {
                    sr[r] += tmp[4 * r];
                    sg[r] += tmp[4 * r + 1];
                    sb[r] += tmp[4 * r + 2];
                }
            }
            quad_n -= chunk;
        }
    }

    int vec_n = target < width ? n : (n > 0 ? n - 1 : 0);
    n -= vec_n;
    if (vec_n > 0) {
        __m256i sum16 = _mm256_setzero_si256();
        for (int k = 0; k < vec_n;
             ++k, sp0 += 3, sp1 += 3, sp2 += 3, sp3 += 3, pp0 += 3, pp1 += 3, pp2 += 3, pp3 += 3) {
            uint32_t sw0, sw1, sw2, sw3, pw0, pw1, pw2, pw3;
            memcpy(&sw0, sp0, 4);
            memcpy(&sw1, sp1, 4);
            memcpy(&sw2, sp2, 4);
            memcpy(&sw3, sp3, 4);
            memcpy(&pw0, pp0, 4);
            memcpy(&pw1, pp1, 4);
            memcpy(&pw2, pp2, 4);
            memcpy(&pw3, pp3, 4);
            PAETH4_PIXEL_AVX2(_mm_setr_epi32((int)sw0, (int)sw1, (int)sw2, (int)sw3),
                              _mm_setr_epi32((int)pw0, (int)pw1, (int)pw2, (int)pw3));
            if (any_dst) {
                __m128i pk = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                if (dp0) {
                    uint32_t w = (uint32_t)_mm_cvtsi128_si32(pk);
                    memcpy(dp0, &w, 4);
                    dp0 += 3;
                }
                if (dp1) {
                    uint32_t w = (uint32_t)_mm_extract_epi32(pk, 1);
                    memcpy(dp1, &w, 4);
                    dp1 += 3;
                }
                if (dp2) {
                    uint32_t w = (uint32_t)_mm_extract_epi32(pk, 2);
                    memcpy(dp2, &w, 4);
                    dp2 += 3;
                }
                if (dp3) {
                    uint32_t w = (uint32_t)_mm_extract_epi32(pk, 3);
                    memcpy(dp3, &w, 4);
                    dp3 += 3;
                }
            }
        }
        if (out_r) {
            uint16_t tmp[16];
            _mm256_storeu_si256((__m256i *)tmp, sum16);
            for (int r = 0; r < 4; ++r) {
                sr[r] += tmp[4 * r];
                sg[r] += tmp[4 * r + 1];
                sb[r] += tmp[4 * r + 2];
            }
        }
    }
    if (n > 0) {
        uint16_t av[16], cv[16];
        _mm256_storeu_si256((__m256i *)av, a);
        _mm256_storeu_si256((__m256i *)cv, c);
        const Byte *sps[4] = {sp0, sp1, sp2, sp3};
        const Byte *pps[4] = {pp0, pp1, pp2, pp3};
        Byte *dps[4] = {dp0, dp1, dp2, dp3};
        for (int r = 0; r < 4; ++r) {
            for (int ch = 0; ch < 3; ++ch) {
                Byte bv = pps[r][ch];
                Byte nv = (Byte)(sps[r][ch] + paeth_val(av[4 * r + ch], bv, cv[4 * r + ch]));
                av[4 * r + ch] = nv;
                cv[4 * r + ch] = bv;
                if (dps[r]) dps[r][ch] = nv;
            }
            sr[r] += av[4 * r];
            sg[r] += av[4 * r + 1];
            sb[r] += av[4 * r + 2];
        }
        a = _mm256_loadu_si256((const __m256i *)av);
        c = _mm256_loadu_si256((const __m256i *)cv);
    }
    *a_io = a;
    *c_io = c;
    *cur_j = target;
    if (out_r) {
        for (int r = 0; r < 4; ++r) {
            out_r[r] = sr[r];
            out_g[r] = sg[r];
            out_b[r] = sb[r];
        }
    }
}

static inline void avg4_span_avx2(const Byte *const src[4], const Byte *const prior[4], Byte *const dst[4],
                                  bool all_dst, bool any_dst, int *cur_j, int target, int width, __m256i *a_io,
                                  uint32_t out_r[4], uint32_t out_g[4], uint32_t out_b[4])
{
    int j = *cur_j;
    int n = target - j;
    if (n <= 0) {
        if (out_r) {
            memset(out_r, 0, 16);
            memset(out_g, 0, 16);
            memset(out_b, 0, 16);
        }
        return;
    }
    size_t off = (size_t)j * 3;
    const Byte *sp0 = src[0] + off, *sp1 = src[1] + off, *sp2 = src[2] + off, *sp3 = src[3] + off;
    const Byte *pp0 = prior[0] + off, *pp1 = prior[1] + off, *pp2 = prior[2] + off, *pp3 = prior[3] + off;
    Byte *dp0 = dst[0] ? dst[0] + off : NULL;
    Byte *dp1 = dst[1] ? dst[1] + off : NULL;
    Byte *dp2 = dst[2] ? dst[2] + off : NULL;
    Byte *dp3 = dst[3] ? dst[3] + off : NULL;
    __m256i a = *a_io;
    uint32_t sr[4] = {0}, sg[4] = {0}, sb[4] = {0};

    int quad_n = (width - j >= 6) ? (width - j - 2) : 0;
    if (quad_n > n) quad_n = n;
    quad_n &= ~3;
    if (quad_n > 0) {
        const __m128i shuf_in = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        const __m128i shuf_out = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        n -= quad_n;
        while (quad_n > 0) {
            int chunk = quad_n > 252 ? 252 : quad_n;
            __m256i sum16 = _mm256_setzero_si256();
            if (!any_dst) {
                for (int k = 0; k < chunk;
                     k += 4, sp0 += 12, sp1 += 12, sp2 += 12, sp3 += 12, pp0 += 12, pp1 += 12, pp2 += 12, pp3 += 12) {
                    __m128i sq0, sq1, sq2, sq3, pq0, pq1, pq2, pq3;
                    TRANSPOSE4X4_RGB_IN(sp0, sp1, sp2, sp3, shuf_in, sq0, sq1, sq2, sq3);
                    TRANSPOSE4X4_RGB_IN(pp0, pp1, pp2, pp3, shuf_in, pq0, pq1, pq2, pq3);
                    AVG4_PIXEL_AVX2(sq0, pq0);
                    AVG4_PIXEL_AVX2(sq1, pq1);
                    AVG4_PIXEL_AVX2(sq2, pq2);
                    AVG4_PIXEL_AVX2(sq3, pq3);
                }
            } else {
                (void)all_dst;
                for (int k = 0; k < chunk;
                     k += 4, sp0 += 12, sp1 += 12, sp2 += 12, sp3 += 12, pp0 += 12, pp1 += 12, pp2 += 12, pp3 += 12) {
                    __m128i sq0, sq1, sq2, sq3, pq0, pq1, pq2, pq3;
                    TRANSPOSE4X4_RGB_IN(sp0, sp1, sp2, sp3, shuf_in, sq0, sq1, sq2, sq3);
                    TRANSPOSE4X4_RGB_IN(pp0, pp1, pp2, pp3, shuf_in, pq0, pq1, pq2, pq3);
                    AVG4_PIXEL_AVX2(sq0, pq0);
                    __m128i o0 = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                    AVG4_PIXEL_AVX2(sq1, pq1);
                    __m128i o1 = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                    AVG4_PIXEL_AVX2(sq2, pq2);
                    __m128i o2 = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                    AVG4_PIXEL_AVX2(sq3, pq3);
                    __m128i o3 = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                    TRANSPOSE4X4_RGB_OUT(o0, o1, o2, o3, shuf_out, dp0, dp1, dp2, dp3);
                }
            }
            if (out_r) {
                uint16_t tmp[16];
                _mm256_storeu_si256((__m256i *)tmp, sum16);
                for (int r = 0; r < 4; ++r) {
                    sr[r] += tmp[4 * r];
                    sg[r] += tmp[4 * r + 1];
                    sb[r] += tmp[4 * r + 2];
                }
            }
            quad_n -= chunk;
        }
    }

    int vec_n = target < width ? n : (n > 0 ? n - 1 : 0);
    n -= vec_n;
    if (vec_n > 0) {
        __m256i sum16 = _mm256_setzero_si256();
        for (int k = 0; k < vec_n;
             ++k, sp0 += 3, sp1 += 3, sp2 += 3, sp3 += 3, pp0 += 3, pp1 += 3, pp2 += 3, pp3 += 3) {
            uint32_t sw0, sw1, sw2, sw3, pw0, pw1, pw2, pw3;
            memcpy(&sw0, sp0, 4);
            memcpy(&sw1, sp1, 4);
            memcpy(&sw2, sp2, 4);
            memcpy(&sw3, sp3, 4);
            memcpy(&pw0, pp0, 4);
            memcpy(&pw1, pp1, 4);
            memcpy(&pw2, pp2, 4);
            memcpy(&pw3, pp3, 4);
            AVG4_PIXEL_AVX2(_mm_setr_epi32((int)sw0, (int)sw1, (int)sw2, (int)sw3),
                            _mm_setr_epi32((int)pw0, (int)pw1, (int)pw2, (int)pw3));
            if (any_dst) {
                __m128i pk = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                if (dp0) {
                    uint32_t w = (uint32_t)_mm_cvtsi128_si32(pk);
                    memcpy(dp0, &w, 4);
                    dp0 += 3;
                }
                if (dp1) {
                    uint32_t w = (uint32_t)_mm_extract_epi32(pk, 1);
                    memcpy(dp1, &w, 4);
                    dp1 += 3;
                }
                if (dp2) {
                    uint32_t w = (uint32_t)_mm_extract_epi32(pk, 2);
                    memcpy(dp2, &w, 4);
                    dp2 += 3;
                }
                if (dp3) {
                    uint32_t w = (uint32_t)_mm_extract_epi32(pk, 3);
                    memcpy(dp3, &w, 4);
                    dp3 += 3;
                }
            }
        }
        if (out_r) {
            uint16_t tmp[16];
            _mm256_storeu_si256((__m256i *)tmp, sum16);
            for (int r = 0; r < 4; ++r) {
                sr[r] += tmp[4 * r];
                sg[r] += tmp[4 * r + 1];
                sb[r] += tmp[4 * r + 2];
            }
        }
    }
    if (n > 0) {
        uint16_t av[16];
        _mm256_storeu_si256((__m256i *)av, a);
        const Byte *sps[4] = {sp0, sp1, sp2, sp3};
        const Byte *pps[4] = {pp0, pp1, pp2, pp3};
        Byte *dps[4] = {dp0, dp1, dp2, dp3};
        for (int r = 0; r < 4; ++r) {
            for (int ch = 0; ch < 3; ++ch) {
                Byte nv = (Byte)(sps[r][ch] + ((av[4 * r + ch] + pps[r][ch]) >> 1));
                av[4 * r + ch] = nv;
                if (dps[r]) dps[r][ch] = nv;
            }
            sr[r] += av[4 * r];
            sg[r] += av[4 * r + 1];
            sb[r] += av[4 * r + 2];
        }
        a = _mm256_loadu_si256((const __m256i *)av);
    }
    *a_io = a;
    *cur_j = target;
    if (out_r) {
        for (int r = 0; r < 4; ++r) {
            out_r[r] = sr[r];
            out_g[r] = sg[r];
            out_b[r] = sb[r];
        }
    }
}
#undef TRANSPOSE4X4_RGB_IN
#undef TRANSPOSE4X4_RGB_OUT
#undef PAETH4_PIXEL_AVX2
#undef AVG4_PIXEL_AVX2

static void process_4rows_avx2(Image *s, int kind, const Byte *const src[4], const Byte *const prior[4],
                               Byte *const dst[4], Band *const band[4])
{
    bool any_dst = dst[0] || dst[1] || dst[2] || dst[3];
    bool all_dst = dst[0] && dst[1] && dst[2] && dst[3];
    bool same_band = band[0] == band[1] && band[1] == band[2] && band[2] == band[3];
    for (int k = 0; k < 4; ++k) band[k]->active = true;
    __m256i a = _mm256_setzero_si256(), c = _mm256_setzero_si256();
    int cur_j = 0;
    const int width = s->width;
    if (kind == 4) {
        for (int x = s->from; x < s->to; ++x) {
            const Footprint *fp = &s->cols[x];
            if (cur_j < fp->first)
                paeth4_span_avx2(src, prior, dst, any_dst, &cur_j, fp->first, width, &a, &c, NULL, NULL, NULL);
            if (fp->left) {
                uint16_t av[16];
                _mm256_storeu_si256((__m256i *)av, a);
                if (same_band) {
                    band[0]->left[x].r += (uint32_t)av[0] + av[4] + av[8] + av[12];
                    band[0]->left[x].g += (uint32_t)av[1] + av[5] + av[9] + av[13];
                    band[0]->left[x].b += (uint32_t)av[2] + av[6] + av[10] + av[14];
                } else {
                    for (int k = 0; k < 4; ++k) {
                        band[k]->left[x].r += av[4 * k];
                        band[k]->left[x].g += av[4 * k + 1];
                        band[k]->left[x].b += av[4 * k + 2];
                    }
                }
            }
            if (fp->limit > cur_j) {
                uint32_t sr[4], sg[4], sb[4];
                paeth4_span_avx2(src, prior, dst, any_dst, &cur_j, fp->limit, width, &a, &c, sr, sg, sb);
                if (same_band) {
                    band[0]->mid[x].r += (uint64_t)sr[0] + sr[1] + sr[2] + sr[3];
                    band[0]->mid[x].g += (uint64_t)sg[0] + sg[1] + sg[2] + sg[3];
                    band[0]->mid[x].b += (uint64_t)sb[0] + sb[1] + sb[2] + sb[3];
                } else {
                    for (int k = 0; k < 4; ++k) {
                        band[k]->mid[x].r += sr[k];
                        band[k]->mid[x].g += sg[k];
                        band[k]->mid[x].b += sb[k];
                    }
                }
            }
            if (fp->right) {
                if (cur_j + 1 < width) {
                    size_t off = (size_t)cur_j * 3;
                    uint32_t sw0, sw1, sw2, sw3, pw0, pw1, pw2, pw3;
                    memcpy(&sw0, src[0] + off, 4);
                    memcpy(&sw1, src[1] + off, 4);
                    memcpy(&sw2, src[2] + off, 4);
                    memcpy(&sw3, src[3] + off, 4);
                    memcpy(&pw0, prior[0] + off, 4);
                    memcpy(&pw1, prior[1] + off, 4);
                    memcpy(&pw2, prior[2] + off, 4);
                    memcpy(&pw3, prior[3] + off, 4);
                    __m256i sv = _mm256_cvtepu8_epi16(_mm_setr_epi32((int)sw0, (int)sw1, (int)sw2, (int)sw3));
                    __m256i b = _mm256_cvtepu8_epi16(_mm_setr_epi32((int)pw0, (int)pw1, (int)pw2, (int)pw3));
                    __m256i bc = _mm256_sub_epi16(b, c);
                    __m256i pa = _mm256_abs_epi16(bc);
                    __m256i ac = _mm256_sub_epi16(a, c);
                    __m256i pb = _mm256_abs_epi16(ac);
                    __m256i pc = _mm256_abs_epi16(_mm256_add_epi16(ac, bc));
                    __m256i bc_sel = _mm256_blendv_epi8(b, c, _mm256_cmpgt_epi16(pb, pc));
                    __m256i not_a = _mm256_or_si256(_mm256_cmpgt_epi16(pa, pb), _mm256_cmpgt_epi16(pa, pc));
                    a = _mm256_add_epi8(sv, _mm256_blendv_epi8(a, bc_sel, not_a));
                    c = b;
                    if (any_dst) {
                        __m128i pk = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                        if (dst[0]) {
                            uint32_t w = (uint32_t)_mm_cvtsi128_si32(pk);
                            memcpy(dst[0] + off, &w, 4);
                        }
                        if (dst[1]) {
                            uint32_t w = (uint32_t)_mm_extract_epi32(pk, 1);
                            memcpy(dst[1] + off, &w, 4);
                        }
                        if (dst[2]) {
                            uint32_t w = (uint32_t)_mm_extract_epi32(pk, 2);
                            memcpy(dst[2] + off, &w, 4);
                        }
                        if (dst[3]) {
                            uint32_t w = (uint32_t)_mm_extract_epi32(pk, 3);
                            memcpy(dst[3] + off, &w, 4);
                        }
                    }
                    ++cur_j;
                } else {
                    paeth4_span_avx2(src, prior, dst, any_dst, &cur_j, fp->limit + 1, width, &a, &c, NULL, NULL, NULL);
                }
                uint16_t av[16];
                _mm256_storeu_si256((__m256i *)av, a);
                if (same_band) {
                    band[0]->right[x].r += (uint32_t)av[0] + av[4] + av[8] + av[12];
                    band[0]->right[x].g += (uint32_t)av[1] + av[5] + av[9] + av[13];
                    band[0]->right[x].b += (uint32_t)av[2] + av[6] + av[10] + av[14];
                } else {
                    for (int k = 0; k < 4; ++k) {
                        band[k]->right[x].r += av[4 * k];
                        band[k]->right[x].g += av[4 * k + 1];
                        band[k]->right[x].b += av[4 * k + 2];
                    }
                }
            }
        }
        if (any_dst && cur_j < width)
            paeth4_span_avx2(src, prior, dst, true, &cur_j, width, width, &a, &c, NULL, NULL, NULL);
    } else {
        for (int x = s->from; x < s->to; ++x) {
            const Footprint *fp = &s->cols[x];
            if (cur_j < fp->first)
                avg4_span_avx2(src, prior, dst, all_dst, any_dst, &cur_j, fp->first, width, &a, NULL, NULL, NULL);
            if (fp->left) {
                uint16_t av[16];
                _mm256_storeu_si256((__m256i *)av, a);
                if (same_band) {
                    band[0]->left[x].r += (uint32_t)av[0] + av[4] + av[8] + av[12];
                    band[0]->left[x].g += (uint32_t)av[1] + av[5] + av[9] + av[13];
                    band[0]->left[x].b += (uint32_t)av[2] + av[6] + av[10] + av[14];
                } else {
                    for (int k = 0; k < 4; ++k) {
                        band[k]->left[x].r += av[4 * k];
                        band[k]->left[x].g += av[4 * k + 1];
                        band[k]->left[x].b += av[4 * k + 2];
                    }
                }
            }
            if (fp->limit > cur_j) {
                uint32_t sr[4], sg[4], sb[4];
                avg4_span_avx2(src, prior, dst, all_dst, any_dst, &cur_j, fp->limit, width, &a, sr, sg, sb);
                if (same_band) {
                    band[0]->mid[x].r += (uint64_t)sr[0] + sr[1] + sr[2] + sr[3];
                    band[0]->mid[x].g += (uint64_t)sg[0] + sg[1] + sg[2] + sg[3];
                    band[0]->mid[x].b += (uint64_t)sb[0] + sb[1] + sb[2] + sb[3];
                } else {
                    for (int k = 0; k < 4; ++k) {
                        band[k]->mid[x].r += sr[k];
                        band[k]->mid[x].g += sg[k];
                        band[k]->mid[x].b += sb[k];
                    }
                }
            }
            if (fp->right) {
                if (cur_j + 1 < width) {
                    size_t off = (size_t)cur_j * 3;
                    uint32_t sw0, sw1, sw2, sw3, pw0, pw1, pw2, pw3;
                    memcpy(&sw0, src[0] + off, 4);
                    memcpy(&sw1, src[1] + off, 4);
                    memcpy(&sw2, src[2] + off, 4);
                    memcpy(&sw3, src[3] + off, 4);
                    memcpy(&pw0, prior[0] + off, 4);
                    memcpy(&pw1, prior[1] + off, 4);
                    memcpy(&pw2, prior[2] + off, 4);
                    memcpy(&pw3, prior[3] + off, 4);
                    __m256i sv = _mm256_cvtepu8_epi16(_mm_setr_epi32((int)sw0, (int)sw1, (int)sw2, (int)sw3));
                    __m256i bv = _mm256_cvtepu8_epi16(_mm_setr_epi32((int)pw0, (int)pw1, (int)pw2, (int)pw3));
                    a = _mm256_add_epi8(sv, _mm256_srli_epi16(_mm256_add_epi16(a, bv), 1));
                    if (any_dst) {
                        __m128i pk = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                        if (dst[0]) {
                            uint32_t w = (uint32_t)_mm_cvtsi128_si32(pk);
                            memcpy(dst[0] + off, &w, 4);
                        }
                        if (dst[1]) {
                            uint32_t w = (uint32_t)_mm_extract_epi32(pk, 1);
                            memcpy(dst[1] + off, &w, 4);
                        }
                        if (dst[2]) {
                            uint32_t w = (uint32_t)_mm_extract_epi32(pk, 2);
                            memcpy(dst[2] + off, &w, 4);
                        }
                        if (dst[3]) {
                            uint32_t w = (uint32_t)_mm_extract_epi32(pk, 3);
                            memcpy(dst[3] + off, &w, 4);
                        }
                    }
                    ++cur_j;
                } else {
                    avg4_span_avx2(src, prior, dst, all_dst, any_dst, &cur_j, fp->limit + 1, width, &a, NULL, NULL,
                                   NULL);
                }
                uint16_t av[16];
                _mm256_storeu_si256((__m256i *)av, a);
                if (same_band) {
                    band[0]->right[x].r += (uint32_t)av[0] + av[4] + av[8] + av[12];
                    band[0]->right[x].g += (uint32_t)av[1] + av[5] + av[9] + av[13];
                    band[0]->right[x].b += (uint32_t)av[2] + av[6] + av[10] + av[14];
                } else {
                    for (int k = 0; k < 4; ++k) {
                        band[k]->right[x].r += av[4 * k];
                        band[k]->right[x].g += av[4 * k + 1];
                        band[k]->right[x].b += av[4 * k + 2];
                    }
                }
            }
        }
        if (any_dst && cur_j < width)
            avg4_span_avx2(src, prior, dst, all_dst, true, &cur_j, width, width, &a, NULL, NULL, NULL);
    }
}
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
// Whole rows of three components: first the pixels of a stretch are restored,
// then the sums of its columns are taken from there, while it is in the first cache.

// Red, green and blue of n <= 2048 pixels. Reads up to 15 pixels more.
static inline uint32x4_t add_pixels(const Byte *p, int n)
{
    static const Byte mask[32] = {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255};
    uint16x8_t r = vdupq_n_u16(0), g = r, b = r;
    for (; n >= 16; n -= 16, p += 48) {
        const uint8x16x3_t v = vld3q_u8(p);
        r = vpadalq_u8(r, v.val[0]);
        g = vpadalq_u8(g, v.val[1]);
        b = vpadalq_u8(b, v.val[2]);
    }
    if (n > 0) {
        const uint8x16x3_t v = vld3q_u8(p);
        const uint8x16_t m = vld1q_u8(mask + 16 - n);
        r = vpadalq_u8(r, vandq_u8(v.val[0], m));
        g = vpadalq_u8(g, vandq_u8(v.val[1], m));
        b = vpadalq_u8(b, vandq_u8(v.val[2], m));
    }
    const uint32x4_t rg = vpaddq_u32(vpaddlq_u16(r), vpaddlq_u16(g));
    return vpaddq_u32(rg, vpaddq_u32(vpaddlq_u16(b), vdupq_n_u32(0)));
}

static inline uint32x4_t column_pixels(const Image *s, const Byte *row, const Footprint *c)
{
    const int n = c->limit - c->first;
    if (n <= 0) return vdupq_n_u32(0);
    const Byte *p = row + (size_t)c->first * 3;
    if (n <= 2048 && c->first + ((n + 15) & ~15) <= s->width) return add_pixels(p, n);
    uint32_t sum[4] = {0};
    rgb_none_sum_simd(p, n, sum, sum + 1, sum + 2);
    return vld1q_u32(sum);
}

static inline void add_sum(Sum64 *q, uint32x4_t v)
{
    vst1q_u64(&q->r, vaddw_u32(vld1q_u64(&q->r), vget_low_u32(v)));
    q->b += vgetq_lane_u32(v, 2);
}

static inline void add_pixel(Sum64 *q, const Byte *p)
{
    q->r += p[0];
    q->g += p[1];
    q->b += p[2];
}

// Adds the columns from x on whose pixels all lie before done. Returns the next.
static int add_columns(const Image *s, Band *b, const Byte *row, int x, int done)
{
    for (; x < s->to; ++x) {
        const Footprint *c = &s->cols[x];
        if (c->limit + (c->right != 0) > done) break;
        if (c->left) add_pixel(&b->left[x], row + (size_t)c->first * 3 - 3);
        add_sum(&b->mid[x], column_pixels(s, row, c));
        if (c->right) add_pixel(&b->right[x], row + (size_t)c->limit * 3);
    }
    return x;
}

// Four rows whose prior rows are known, side by side, or twice four: every vector
// holds one pixel of each. src, prior and dst are the places in the rows, n is a
// multiple of four, and 16 bytes are read and written for four pixels.
// Paeth's predictor in bytes: with A = |b-c| and B = |a-c|, |a+b-2c| is A+B if
// a and b lie on the same side of c, then a is nearest if A <= B, else b.
// On different sides it is |A-B|: then a if 2A <= B, b if 2B <= A, else c.
static inline __attribute__((always_inline)) void restore_side(int kind, int sets, const Byte *const *src,
                                                               const Byte *const *prior, Byte *const *dst, int n,
                                                               uint32_t *left, uint32_t *above)
{
    static const Byte spread[16] = {0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255};
    static const Byte gather[16] = {0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 255, 255, 255, 255};
    const uint8x16_t wide = vld1q_u8(spread), tight = vld1q_u8(gather);
    uint8x16_t a[2], c[2];
    for (int g = 0; g < sets; ++g) {
        a[g] = vreinterpretq_u8_u32(vld1q_u32(left + 4 * g));
        c[g] = vreinterpretq_u8_u32(vld1q_u32(above + 4 * g));
    }
    for (size_t at = 0; at < (size_t)n * 3; at += 12) {
        uint8x16_t x[2][4], b[2][4], y[2][4];
#define TURN(q, in)                                                                           \
    do {                                                                                      \
        const uint32x4_t r0 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8((in)[0] + at), wide)); \
        const uint32x4_t r1 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8((in)[1] + at), wide)); \
        const uint32x4_t r2 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8((in)[2] + at), wide)); \
        const uint32x4_t r3 = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8((in)[3] + at), wide)); \
        const uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(r0, r1)),                      \
                         t1 = vreinterpretq_u64_u32(vtrn2q_u32(r0, r1));                      \
        const uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(r2, r3)),                      \
                         t3 = vreinterpretq_u64_u32(vtrn2q_u32(r2, r3));                      \
        (q)[0] = vreinterpretq_u8_u64(vtrn1q_u64(t0, t2));                                    \
        (q)[1] = vreinterpretq_u8_u64(vtrn1q_u64(t1, t3));                                    \
        (q)[2] = vreinterpretq_u8_u64(vtrn2q_u64(t0, t2));                                    \
        (q)[3] = vreinterpretq_u8_u64(vtrn2q_u64(t1, t3));                                    \
    } while (0)
        for (int g = 0; g < sets; ++g) {
            TURN(x[g], src + 4 * g);
            TURN(b[g], prior + 4 * g);
        }
#undef TURN
        for (int k = 0; k < 4; ++k)
            for (int g = 0; g < sets; ++g) {
                const uint8x16_t v = x[g][k], up = b[g][k];
                if (kind == 3) a[g] = vaddq_u8(v, vhaddq_u8(a[g], up));
                else {
                    const uint8x16_t A = vabdq_u8(up, c[g]), B = vabdq_u8(a[g], c[g]);
                    const uint8x16_t apart = veorq_u8(vcgtq_u8(a[g], c[g]), vcgtq_u8(up, c[g]));
                    const uint8x16_t is_a = vbslq_u8(apart, vcgeq_u8(B, vqaddq_u8(A, A)), vcgeq_u8(B, A));
                    const uint8x16_t is_c = vandq_u8(apart, vcgtq_u8(B, vshrq_n_u8(A, 1)));
                    const uint8x16_t other = vbslq_u8(is_c, vaddq_u8(c[g], v), vaddq_u8(up, v));
                    a[g] = vbslq_u8(is_a, vaddq_u8(a[g], v), other);
                    c[g] = up;
                }
                y[g][k] = a[g];
            }
        for (int g = 0; g < sets; ++g) {
            const uint32x4_t t0 = vtrn1q_u32(vreinterpretq_u32_u8(y[g][0]), vreinterpretq_u32_u8(y[g][1]));
            const uint32x4_t t1 = vtrn2q_u32(vreinterpretq_u32_u8(y[g][0]), vreinterpretq_u32_u8(y[g][1]));
            const uint32x4_t t2 = vtrn1q_u32(vreinterpretq_u32_u8(y[g][2]), vreinterpretq_u32_u8(y[g][3]));
            const uint32x4_t t3 = vtrn2q_u32(vreinterpretq_u32_u8(y[g][2]), vreinterpretq_u32_u8(y[g][3]));
#define PUT(k, how, u, v)         \
    vst1q_u8(dst[4 * g + k] + at, \
             vqtbl1q_u8(vreinterpretq_u8_u64(how(vreinterpretq_u64_u32(u), vreinterpretq_u64_u32(v))), tight))
            PUT(0, vtrn1q_u64, t0, t2);
            PUT(1, vtrn1q_u64, t1, t3);
            PUT(2, vtrn2q_u64, t0, t2);
            PUT(3, vtrn2q_u64, t1, t3);
#undef PUT
        }
    }
    for (int g = 0; g < sets; ++g) {
        vst1q_u32(left + 4 * g, vreinterpretq_u32_u8(a[g]));
        vst1q_u32(above + 4 * g, vreinterpretq_u32_u8(c[g]));
    }
}

// The same with places given for 1 to 8 rows.
static void restore_group(int kind, int rows, const Byte **src, const Byte **prior, Byte **dst, int n, uint32_t *left,
                          uint32_t *above)
{
    // A place that is left over does the first row again.
    for (int k = rows; k & 3; ++k) {
        src[k] = src[0];
        prior[k] = prior[0];
        dst[k] = dst[0];
        left[k] = left[0];
        above[k] = above[0];
    }
    if (kind == 3) {
        if (rows > 4) restore_side(3, 2, src, prior, dst, n, left, above);
        else restore_side(3, 1, src, prior, dst, n, left, above);
    } else {
        if (rows > 4) restore_side(4, 2, src, prior, dst, n, left, above);
        else restore_side(4, 1, src, prior, dst, n, left, above);
    }
}

static inline void restore_pixel(int kind, const Byte *src, const Byte *up, Byte *dst, uint32_t *left, uint32_t *above)
{
    Byte l[4], c[4];
    memcpy(l, left, 4);
    memcpy(c, above, 4);
    for (int i = 0; i < 3; ++i) {
        l[i] = (Byte)(src[i] + (kind == 3 ? (l[i] + up[i]) >> 1 : paeth_val(l[i], up[i], c[i])));
        c[i] = up[i];
        dst[i] = l[i];
    }
    memcpy(left, l, 4);
    memcpy(above, c, 4);
}

// One row of any kind in one piece. Rows of kind 0 stay where they are. Adds it
// to band if there is one. All pixels up to end are needed.
static void restore_row(const Image *s, int kind, const Byte *src, const Byte *prior, Byte *dst, Band *band, int end)
{
    const int whole = s->width >= 6 ? (s->width - 2) & ~3 : 0;
    uint32_t left[4] = {0}, above[4] = {0};
    RowState st = {0};
    if (kind == 0) dst = NULL;
    for (int j = 0, x = s->from; j < end;) {
        int to = end - j > STRETCH ? j + STRETCH : end;
        if (kind == 0) to = s->width;
        else if (kind < 3) rgb_step_span(kind, src, prior, dst, &st, to, s->width, NULL, NULL, NULL);
        else {
            if (j < whole) {
                to = (to + 3) & ~3;
                if (to > whole) to = whole;
                const Byte *sp[4] = {src + (size_t)j * 3}, *pp[4] = {prior + (size_t)j * 3};
                Byte *dp[4] = {dst + (size_t)j * 3};
                restore_group(kind, 1, sp, pp, dp, to - j, left, above);
            } else
                for (int i = j; i < to; ++i)
                    restore_pixel(kind, src + (size_t)i * 3, prior + (size_t)i * 3, dst + (size_t)i * 3, left, above);
        }
        if (band) x = add_columns(s, band, dst ? dst : src, x, to);
        j = to;
    }
}

// Up to where the pixels of a row are needed if no other row depends on it.
static int last_pixel(const Image *s)
{
    if (s->to <= s->from) return 0;
    const Footprint *c = &s->cols[s->to - 1];
    return c->limit + (c->right != 0);
}

// A row needs the one above it only up to the same column. So many rows are on
// their way at a time, each a stretch or more behind the one above, and nearly always
// some of a kind can go side by side. Of a restored row only the last few
// stretches are kept, until the row below has read them.
typedef struct {
    const Byte *src;  // as read
    const Byte *row;  // restored, in one piece, or NULL: then in the ring
    Byte *dst, *ring;
    Band *band;              // where it is added, if it lies in one row of the page
    int kind, done, end, x;  // pixels restored, pixels needed, next column
    bool needed, shared;     // by the row below; by two rows of the page
    int tall;                // which of the sums below it goes to, or -1
    signed char room;        // the buffer for a row in one piece, or -1
    uint32_t left, above;
} Way;

static inline Byte *ring_at(const Way *w, int j)
{ return w->ring + (size_t)(j / STRETCH % RING) * RING_STEP + (size_t)(j % STRETCH) * 3; }
static inline const Byte *read_at(const Way *w, int j) { return w->row ? w->row + (size_t)j * 3 : ring_at(w, j); }
static inline Byte *write_at(const Way *w, int j) { return w->dst ? w->dst + (size_t)j * 3 : ring_at(w, j); }

// Adds the pixels [from,to) of a row, which begin at p, to the columns from x on. Returns the first
// column that needs more of them. Up to 45 bytes behind them are read if there are any.
static int add_piece(const Image *s, Band *b, const Byte *p, int x, int from, int to, bool there)
{
    for (; x < s->to; ++x) {
        const Footprint *c = &s->cols[x];
        if (c->left && c->first > from && c->first <= to) add_pixel(&b->left[x], p + (size_t)(c->first - 1 - from) * 3);
        const int i = c->first > from ? c->first : from, k = c->limit < to ? c->limit : to, n = k - i;
        if (n > 0) {
            const Byte *q = p + (size_t)(i - from) * 3;
            if (n <= 2048 && (there || i + ((n + 15) & ~15) <= s->width)) add_sum(&b->mid[x], add_pixels(q, n));
            else {
                uint32_t sum[4] = {0};
                rgb_none_sum_simd(q, n, sum, sum + 1, sum + 2);
                add_sum(&b->mid[x], vld1q_u32(sum));
            }
        }
        if (c->right && c->limit >= from && c->limit < to) add_pixel(&b->right[x], p + (size_t)(c->limit - from) * 3);
        if (c->limit + (c->right != 0) > to) break;
    }
    return x;
}

// Where a pixel of the page has few of the picture side by side, but several
// rows of them, their sums are cheaper the other way round: first down, each byte of the
// rows for itself, then across once for a row of the page.
static bool narrow_columns(const Image *s) { return s->sx >= 1. / 7 && s->sy <= 0.5; }
static size_t tall_size(const Image *s) { return (size_t)s->width * 3 + 16; }
enum { TALL_ROWS = 257 };  // of 255 at most fit into 16 bits

static void add_down(uint16_t *sum, const Byte *p, size_t n)
{
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint8x16_t v = vld1q_u8(p + i);
        uint16x8x2_t a = vld1q_u16_x2(sum + i);
        a.val[0] = vaddw_u8(a.val[0], vget_low_u8(v));
        a.val[1] = vaddw_high_u8(a.val[1], v);
        vst1q_u16_x2(sum + i, a);
    }
    for (; i < n; ++i) sum[i] = (uint16_t)(sum[i] + p[i]);
}

static void add_across(const Image *s, Band *b, uint16_t *sum)
{
    for (int x = s->from; x < s->to; ++x) {
        const Footprint *c = &s->cols[x];
        const uint16_t *p = sum + (size_t)c->first * 3;
        if (c->left) {
            b->left[x].r += p[-3];
            b->left[x].g += p[-2];
            b->left[x].b += p[-1];
        }
        uint32x4_t mid = vdupq_n_u32(0);
        for (int j = c->first; j < c->limit; ++j, p += 3) mid = vaddw_u16(mid, vld1_u16(p));
        if (c->limit > c->first) add_sum(&b->mid[x], mid);
        if (c->right) {
            b->right[x].r += p[0];
            b->right[x].g += p[1];
            b->right[x].b += p[2];
        }
    }
    memset(sum, 0, tall_size(s) * sizeof *sum);
}

// A row that lies in two rows of the page, or in part outside.
static void share_row(Image *s, int row_idx, const Byte *row)
{
    const double from = fmax(s->top + s->sy * row_idx, s->bounds.y0);
    const double till = fmin(s->top + s->sy * (row_idx + 1), s->bounds.y1);
    if (till <= from) return;
    const int y = (int)floor(from);
    for (int x = s->from; x < s->to; ++x) {
        const Footprint *c = &s->cols[x];
        const Byte *l = row + (size_t)c->first * 3 - 3, *r = row + (size_t)c->limit * 3;
        const uint32x4_t sum = column_pixels(s, row, c);
        Color v = {0, 0, 0};
        if (c->left) {
            v.r += l[0] * c->left;
            v.g += l[1] * c->left;
            v.b += l[2] * c->left;
        }
        v.r += vgetq_lane_u32(sum, 0) * s->sx;
        v.g += vgetq_lane_u32(sum, 1) * s->sx;
        v.b += vgetq_lane_u32(sum, 2) * s->sx;
        if (c->right) {
            v.r += r[0] * c->right;
            v.g += r[1] * c->right;
            v.b += r[2] * c->right;
        }
        s->horizontal[x] = v;
    }
    const double split = fmin(y + 1, till);
    distribute_row(s, y, split - from);
    distribute_row(s, y + 1, till - split);
}

// Pixels from..to of a row are there, at p.
static inline void add_way(const Image *s, Way *w, const Byte *p, int from, int to, bool there)
{
    if (!w->band) return;
    if (w->tall >= 0) add_down(s->tall + (size_t)w->tall * tall_size(s) + (size_t)from * 3, p, (size_t)(to - from) * 3);
    else w->x = add_piece(s, w->band, p, w->x, from, to, there);
}

// Up to where w can go on now, at most to the end of its stretch.
static int way_limit(const Way *w, const Way *above, const Way *below, int whole)
{
    const int stretch = w->done / STRETCH;
    // The ring holds what the row below has not read.
    if (w->needed && !w->dst && !(below && below->done >= below->end) &&
        (below ? below->done : 0) < (stretch - RING + 1) * STRETCH)
        return w->done;
    int to = (stretch + 1) * STRETCH;
    if (w->kind >= 3 && w->done < whole) {
        if (to > whole) to = whole;
        if (to > w->end) to = (w->end + 3) & ~3;
        if (to > whole) to = whole;
        if (above && above->done < to) to = above->done & ~3;
    } else {
        if (to > w->end) to = w->end;
        if (w->kind >= 2 && above && above->done < to) to = above->done;
    }
    return to > w->done ? to : w->done;
}

// w has arrived: whose buffers nobody needs any more. A row that only needs the
// visible pixels of the one above may arrive before it.
static unsigned free_rooms(const Way *above, const Way *w, const Way *below)
{
    unsigned rooms = 0;
    if (above && above->needed && above->room >= 0 && above->done >= above->end) rooms |= 1u << above->room;
    if (w->room >= 0 && (!w->needed || (below && below->done >= below->end))) rooms |= 1u << w->room;
    return rooms;
}

static bool row_is_complete(const Image *s, int r, int *out_y);
static int row_max_y(const Image *s, int r);
// Where the rows of a piece lie, as they were read: in up to four places.
typedef struct {
    const Byte *at[4];
    int count[4];
} Rows;

static inline const Byte *row_in(const Rows *rows, int r, size_t bytes)
{
    int k = 0;
    while (r >= rows->count[k]) r -= rows->count[k++];
    return rows->at[k] + (size_t)r * bytes;
}

static bool process_piece(Image *s, const Rows *rows, int count, bool tail_need, bool may_flush)
{
    const int start = s->row, whole = s->width >= 6 ? (s->width - 2) & ~3 : 0;
    Way way[WAY];
    unsigned taken = 0;  // buffers for whole rows
    int first = 0, next = 0;
    int tall_rows[8] = {0}, tall_y[8] = {0};  // added to each sum since it was used, and its row of the page
    const bool narrow = s->tall && narrow_columns(s) && s->ring_count <= 8;
    // The row above the first one, if that needs it.
    Way before = {.row = s->prev, .done = s->width};
    for (;;) {
        while (first < next && way[first % WAY].done >= way[first % WAY].end) ++first;
        if (may_flush && first < count) {
            const double earliest = fmax(s->top + s->sy * (start + first), s->bounds.y0);
            if (earliest < s->bounds.y1) {
                const int y = (int)floor(earliest);
                for (int k = 0; narrow && k < s->ring_count; ++k)
                    if (tall_rows[k] && tall_y[k] < y) {
                        add_across(s, &s->ring[k], s->tall + (size_t)k * tall_size(s));
                        tall_rows[k] = 0;
                    }
                advance_ring(s, y);
            }
        }
        while (next < count && next - first < WAY - 1) {
            const Byte *raw = row_in(rows, next, s->bytes);
            const int r = start + next, y1 = row_max_y(s, r);
            Way *w = &way[next % WAY];
            int y = 0, kind = raw[0];
            if (kind > 4 || r >= s->height) return false;
            if (y1 >= s->ring_base + s->ring_count) {
                if (first == next) return false;
                break;
            }
            if (r == 0) kind = kind == 2 ? 0 : kind == 4 ? 1 : kind;
            *w = (Way){.src = raw + 1,
                       .kind = kind,
                       .x = s->from,
                       .room = -1,
                       .tall = -1,
                       .ring = s->way_buf + (size_t)(next % WAY) * RING * RING_STEP};
            if (next == 0) before.row = r == 0 ? s->zero : s->prev;
            if (next == 0 && kind >= 2 && !before.row) return false;
            w->needed = next + 1 < count ? row_in(rows, next + 1, s->bytes)[0] >= 2 : tail_need;
            const bool visible = y1 >= 0, inside = visible && row_is_complete(s, r, &y);
            w->shared = visible && !inside;
            if (inside) {
                const int k = y % s->ring_count;
                w->band = &s->ring[k];
                w->band->active = true;
                if (narrow) {
                    // Rows on their way may still add to the sum behind this.
                    if (tall_rows[k] >= TALL_ROWS - 1) {
                        add_across(s, w->band, s->tall + (size_t)k * tall_size(s));
                        tall_rows[k] = WAY;
                    }
                    w->tall = k;
                    ++tall_rows[k];
                    tall_y[k] = y;
                }
            }
            w->end = w->needed ? s->width : visible ? last_pixel(s) : 0;
            const bool tail = next + 1 == count && tail_need;
            if (kind == 0) {
                w->row = w->src;
                add_way(s, w, w->src, 0, s->width, false);
                if (w->shared) share_row(s, r, w->src);
                if (tail) memcpy(s->cur_buf, w->src, s->row_bytes);
                w->done = s->width;
            } else if (tail) w->row = w->dst = s->cur_buf;
            else if (w->shared && w->end) {
                int k = 0;
                while (k < 2 * MAX_POOL && taken >> k & 1) ++k;
                if (k == 2 * MAX_POOL) break;
                taken |= 1u << k;
                w->room = (signed char)k;
                w->row = w->dst = s->strip_buf[k / 2][k % 2];
            }
            ++next;
        }
        while (first < next && way[first % WAY].done >= way[first % WAY].end) ++first;
        if (first == next) {
            // Nobody is on the way, but the next one may need the last.
            const Way *w = next ? &way[(next - 1) % WAY] : &before;
            taken = next && w->needed && w->room >= 0 ? 1u << w->room : 0;
            if (next == count) break;
            continue;
        }

        // What needs no company goes on at once. Of the other rows the most
        // of a kind are taken, the first ones first.
        int found[2] = {0}, list[2][8], limit[2][8];
        bool moved = false;
        for (int i = first; i < next; ++i) {
            Way *w = &way[i % WAY];
            if (w->done >= w->end) continue;
            const Way *above = i ? &way[(i - 1) % WAY] : &before, *below = i + 1 < next ? &way[(i + 1) % WAY] : NULL;
            const int to = way_limit(w, above, below, whole);
            if (to == w->done) continue;
            if (w->kind >= 3 && w->done < whole) {
                const int k = w->kind - 3;
                if (found[k] < 8) {
                    list[k][found[k]] = i;
                    limit[k][found[k]++] = to;
                }
                continue;
            }
            const int j = w->done, n = to - j;
            const Byte *src = w->src + (size_t)j * 3, *up = w->kind == 1 ? NULL : read_at(above, j);
            Byte *dst = write_at(w, j);
            if (w->kind >= 3)
                for (int q = 0; q < n; ++q)
                    restore_pixel(w->kind, src + 3 * q, up + 3 * q, dst + 3 * q, &w->left, &w->above);
            else {
                Byte l[4];
                memcpy(l, &w->left, 4);
                if (w->kind == 1) rgb_sub_span_simd(src, dst, n, l, l + 1, l + 2, NULL, NULL, NULL);
                else rgb_up_span_simd(src, up, dst, n, l, l + 1, l + 2, NULL, NULL, NULL);
                memcpy(&w->left, l, 4);
            }
            add_way(s, w, dst, j, to, true);
            w->done = to;
            moved = true;
            if (to < w->end) continue;
            if (w->shared) share_row(s, start + i, w->row);
            taken &= ~free_rooms(i ? &way[(i - 1) % WAY] : NULL, w, i + 1 < next ? &way[(i + 1) % WAY] : NULL);
        }
        const int k = found[1] >= found[0];
        if (!found[k]) {
            if (!moved) return false;  // cannot be: the first row waits for nobody
            continue;
        }
        const Byte *src[8], *prior[8];
        Byte *dst[8];
        uint32_t left[8], up[8];
        int n = STRETCH;
        for (int l = 0; l < found[k]; ++l) {
            const int i = list[k][l];
            const Way *w = &way[i % WAY], *above = i ? &way[(i - 1) % WAY] : &before;
            src[l] = w->src + (size_t)w->done * 3;
            prior[l] = read_at(above, w->done);
            dst[l] = write_at(w, w->done);
            left[l] = w->left;
            up[l] = w->above;
            if (limit[k][l] - w->done < n) n = limit[k][l] - w->done;
        }
        restore_group(k + 3, found[k], src, prior, dst, n, left, up);
        for (int l = 0; l < found[k]; ++l) {
            const int i = list[k][l];
            Way *w = &way[i % WAY];
            w->left = left[l];
            w->above = up[l];
            add_way(s, w, dst[l], w->done, w->done + n, true);
            w->done += n;
            if (w->done < w->end) continue;
            if (w->shared) share_row(s, start + i, w->row);
            taken &= ~free_rooms(i ? &way[(i - 1) % WAY] : NULL, w, i + 1 < next ? &way[(i + 1) % WAY] : NULL);
        }
    }
    for (int k = 0; narrow && k < s->ring_count; ++k)
        if (tall_rows[k]) add_across(s, &s->ring[k], s->tall + (size_t)k * tall_size(s));
    if (tail_need) {
        Byte *row = s->cur_buf;
        s->cur_buf = s->prev_buf;
        s->prev = s->prev_buf = row;
    } else s->prev = NULL;
    s->row = start + count;
    return true;
}
#endif

// =========================================================================
// Fast direct reduction for unfiltered rows (JPEG, raw RGB/Gray, PNG kind 0)
// =========================================================================

static bool reduce_row_none(Image *s, int row_idx, const Byte *src, bool may_advance_ring)
{
    if (row_idx >= s->height) return false;
    double r0 = s->top + s->sy * row_idx;
    double r1 = s->top + s->sy * (row_idx + 1);
    double top = fmax(r0, s->bounds.y0);
    double bot = fmin(r1, s->bounds.y1);
    if (bot <= top) return true;

    int y = (int)floor(top);
    if (may_advance_ring) advance_ring(s, y);
    bool complete = (r0 >= s->bounds.y0) && (r1 <= s->bounds.y1) && (r1 <= y + 1);
    const Footprint *cols = s->cols;
    int from = s->from, to = s->to;

    if (complete) {
        Band *b = &s->ring[y % s->ring_count];
        b->active = true;
        Sum64 *mid = b->mid;
        Sum64 *left = b->left, *right = b->right;
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
        if (s->comps == 3) {
            add_columns(s, b, src, from, s->width);
            return true;
        }
#endif
        if (s->comps == 3) {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + (size_t)first * 3;
                if (c->left) {
                    left[x].r += p[-3];
                    left[x].g += p[-2];
                    left[x].b += p[-1];
                }
                int n = limit - first;
                if (n > 0) {
                    uint32_t sr, sg, sb;
                    if (n < 6) {
                        sr = p[0];
                        sg = p[1];
                        sb = p[2];
                        p += 3;
                        for (int k = 1; k < n; ++k, p += 3) {
                            sr += p[0];
                            sg += p[1];
                            sb += p[2];
                        }
                    } else {
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
                        rgb_none_sum_simd(p, n, &sr, &sg, &sb);
#else
                        sr = sg = sb = 0;
                        for (int k = 0; k < n; ++k) {
                            sr += p[3 * k];
                            sg += p[3 * k + 1];
                            sb += p[3 * k + 2];
                        }
#endif
                        p += (size_t)n * 3;
                    }
                    mid[x].r += sr;
                    mid[x].g += sg;
                    mid[x].b += sb;
                }
                if (c->right) {
                    right[x].r += p[0];
                    right[x].g += p[1];
                    right[x].b += p[2];
                }
            }
        } else {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + first;
                if (c->left) left[x].r += p[-1];
                int n = limit - first;
                if (n > 0) {
                    uint32_t sg = 0;
                    for (int k = 0; k < n; ++k) sg += p[k];
                    mid[x].r += sg;
                    p += n;
                }
                if (c->right) right[x].r += p[0];
            }
        }
    } else {
        double split = fmin(y + 1, bot);
        double h0 = split - top, h1 = bot - split;
        Band *b0 = (h0 > 0 && y >= 0 && y < s->rows_count) ? &s->ring[y % s->ring_count] : NULL;
        Band *b1 = (h1 > 0 && y + 1 >= 0 && y + 1 < s->rows_count) ? &s->ring[(y + 1) % s->ring_count] : NULL;
        if (b0) b0->active = true;
        if (b1) b1->active = true;
        Color *v0 = b0 ? b0->vert : NULL;
        Color *v1 = b1 ? b1->vert : NULL;
        double sx = s->sx;
        if (s->comps == 3) {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + (size_t)first * 3;
                double vr = 0, vg = 0, vb = 0;
                if (c->left) {
                    double cl = c->left;
                    vr += p[-3] * cl;
                    vg += p[-2] * cl;
                    vb += p[-1] * cl;
                }
                int n = limit - first;
                if (n > 0) {
                    uint32_t sr, sg, sb;
                    if (n < 6) {
                        sr = p[0];
                        sg = p[1];
                        sb = p[2];
                        p += 3;
                        for (int k = 1; k < n; ++k, p += 3) {
                            sr += p[0];
                            sg += p[1];
                            sb += p[2];
                        }
                    } else {
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
                        rgb_none_sum_simd(p, n, &sr, &sg, &sb);
#else
                        sr = sg = sb = 0;
                        for (int k = 0; k < n; ++k) {
                            sr += p[3 * k];
                            sg += p[3 * k + 1];
                            sb += p[3 * k + 2];
                        }
#endif
                        p += (size_t)n * 3;
                    }
                    vr += sr * sx;
                    vg += sg * sx;
                    vb += sb * sx;
                }
                if (c->right) {
                    double cr = c->right;
                    vr += p[0] * cr;
                    vg += p[1] * cr;
                    vb += p[2] * cr;
                }
                if (v0) {
                    v0[x].r += vr * h0;
                    v0[x].g += vg * h0;
                    v0[x].b += vb * h0;
                }
                if (v1) {
                    v1[x].r += vr * h1;
                    v1[x].g += vg * h1;
                    v1[x].b += vb * h1;
                }
            }
        } else {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + first;
                double vg = 0;
                if (c->left) vg += p[-1] * c->left;
                int n = limit - first;
                if (n > 0) {
                    uint32_t sg = 0;
                    for (int k = 0; k < n; ++k) sg += p[k];
                    vg += sg * sx;
                    p += n;
                }
                if (c->right) vg += p[0] * c->right;
                if (v0) v0[x].r += vg * h0;
                if (v1) v1[x].r += vg * h1;
            }
        }
    }
    return true;
}

// =========================================================================
// Single-row driver (works for any row, any ring position, RGB8 or Gray8)
// =========================================================================

static bool process_row_at(Image *s, int row_idx, const Byte *raw_row, const Byte *prior_in, Byte *dst_buf,
                           const Byte **next_prev, bool need_dst, bool may_advance_ring)
{
    if (row_idx >= s->height) return false;
    int kind = s->filter ? raw_row[0] : 0;
    if (kind > 4) return false;
    const Byte *src = raw_row + s->filter;
    const Byte *prior = row_idx ? prior_in : NULL;
    if (row_idx == 0) {
        if (kind == 2) kind = 0;
        else if (kind == 4) kind = 1;
        else if (kind == 3) prior = s->zero;
    } else if (kind >= 2 && !prior) {
        return false;
    }
    if (kind == 0) {
        if (!reduce_row_none(s, row_idx, src, may_advance_ring)) return false;
        if (next_prev) *next_prev = need_dst ? src : NULL;
        return true;
    }
    Byte *dst = need_dst ? dst_buf : NULL;
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    if (dst_buf && s->comps == 3) {
        const double y0 = s->top + s->sy * row_idx, y1 = s->top + s->sy * (row_idx + 1);
        const double from = fmax(y0, s->bounds.y0), till = fmin(y1, s->bounds.y1);
        const int y = (int)floor(from), end = need_dst ? s->width : last_pixel(s);
        Band *b = NULL;
        if (till > from) {
            if (may_advance_ring) advance_ring(s, y);
            if (y0 >= s->bounds.y0 && y1 <= s->bounds.y1 && y1 <= y + 1) {
                b = &s->ring[y % s->ring_count];
                b->active = true;
            }
        }
        if (need_dst || till > from) restore_row(s, kind, src, prior, dst_buf, b, end);
        if (till > from && !b) {
            // This row belongs to two rows of the page, or in part to none.
            for (int x = s->from; x < s->to; ++x) {
                const Footprint *c = &s->cols[x];
                const Byte *l = dst_buf + (size_t)c->first * 3 - 3, *r = dst_buf + (size_t)c->limit * 3;
                const uint32x4_t sum = column_pixels(s, dst_buf, c);
                Color v = {0, 0, 0};
                if (c->left) {
                    v.r += l[0] * c->left;
                    v.g += l[1] * c->left;
                    v.b += l[2] * c->left;
                }
                v.r += vgetq_lane_u32(sum, 0) * s->sx;
                v.g += vgetq_lane_u32(sum, 1) * s->sx;
                v.b += vgetq_lane_u32(sum, 2) * s->sx;
                if (c->right) {
                    v.r += r[0] * c->right;
                    v.g += r[1] * c->right;
                    v.b += r[2] * c->right;
                }
                s->horizontal[x] = v;
            }
            const double split = fmin(y + 1, till);
            distribute_row(s, y, split - from);
            distribute_row(s, y + 1, till - split);
        }
        if (next_prev) *next_prev = need_dst ? dst_buf : NULL;
        return true;
    }
#endif

    double r0 = s->top + s->sy * row_idx;
    double r1 = s->top + s->sy * (row_idx + 1);
    double top = fmax(r0, s->bounds.y0);
    double bot = fmin(r1, s->bounds.y1);

    RowState st = {0};
    if (bot <= top) {
        if (dst) {
            if (s->comps == 3) rgb_step_span(kind, src, prior, dst, &st, s->width, s->width, NULL, NULL, NULL);
            else gray_step_span(kind, src, prior, dst, &st, s->width, NULL);
        }
    } else {
        int y = (int)floor(top);
        if (may_advance_ring) advance_ring(s, y);
        bool complete = (r0 >= s->bounds.y0) && (r1 <= s->bounds.y1) && (r1 <= y + 1);
        if (complete) {
            Band *b = &s->ring[y % s->ring_count];
            b->active = true;
            if (s->comps == 3) {
                if (kind == 0) {
                    for (int x = s->from; x < s->to; ++x) {
                        const Footprint *c = &s->cols[x];
                        if (c->left) {
                            const Byte *q = src + (size_t)(c->first - 1) * 3;
                            b->left[x].r += q[0];
                            b->left[x].g += q[1];
                            b->left[x].b += q[2];
                        }
                        int n = c->limit - c->first;
                        if (n > 0) {
                            uint32_t sr, sg, sb;
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
                            rgb_none_sum_simd(src + (size_t)c->first * 3, n, &sr, &sg, &sb);
#else
                            sr = sg = sb = 0;
                            const Byte *p = src + (size_t)c->first * 3;
                            for (int k = 0; k < n; ++k, p += 3) {
                                sr += p[0];
                                sg += p[1];
                                sb += p[2];
                            }
#endif
                            b->mid[x].r += sr;
                            b->mid[x].g += sg;
                            b->mid[x].b += sb;
                        }
                        if (c->right) {
                            const Byte *p = src + (size_t)c->limit * 3;
                            b->right[x].r += p[0];
                            b->right[x].g += p[1];
                            b->right[x].b += p[2];
                        }
                    }
                    st.j = s->width;
                } else if (kind == 2) {
                    for (int x = s->from; x < s->to; ++x) {
                        const Footprint *c = &s->cols[x];
                        if (dst && st.j < c->first)
                            rgb_step_span(2, src, prior, dst, &st, c->first, s->width, NULL, NULL, NULL);
                        else st.j = c->first;
                        if (c->left) {
                            size_t off = (size_t)(c->first - 1) * 3;
                            b->left[x].r += (Byte)(src[off] + prior[off]);
                            b->left[x].g += (Byte)(src[off + 1] + prior[off + 1]);
                            b->left[x].b += (Byte)(src[off + 2] + prior[off + 2]);
                        }
                        int n = c->limit - c->first;
                        if (n > 0) {
                            uint32_t sr, sg, sb;
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
                            rgb_up_span_simd(src + (size_t)c->first * 3, prior + (size_t)c->first * 3,
                                             dst ? dst + (size_t)c->first * 3 : NULL, n, &st.a[0], &st.a[1], &st.a[2],
                                             &sr, &sg, &sb);
                            st.j = c->limit;
#else
                            rgb_step_span(2, src, prior, dst, &st, c->limit, s->width, &sr, &sg, &sb);
#endif
                            b->mid[x].r += sr;
                            b->mid[x].g += sg;
                            b->mid[x].b += sb;
                        }
                        if (c->right) {
                            size_t off = (size_t)c->limit * 3;
                            Byte ur = (Byte)(src[off] + prior[off]);
                            Byte ug = (Byte)(src[off + 1] + prior[off + 1]);
                            Byte ub = (Byte)(src[off + 2] + prior[off + 2]);
                            if (dst) {
                                dst[off] = ur;
                                dst[off + 1] = ug;
                                dst[off + 2] = ub;
                            }
                            b->right[x].r += ur;
                            b->right[x].g += ug;
                            b->right[x].b += ub;
                            st.j = c->limit + 1;
                        }
                    }
                } else if (kind == 1) {
                    for (int x = s->from; x < s->to; ++x) {
                        const Footprint *c = &s->cols[x];
                        if (st.j < c->first)
                            rgb_step_span(1, src, prior, dst, &st, c->first, s->width, NULL, NULL, NULL);
                        if (c->left) {
                            b->left[x].r += st.a[0];
                            b->left[x].g += st.a[1];
                            b->left[x].b += st.a[2];
                        }
                        int n = c->limit - c->first;
                        if (n > 0) {
                            uint32_t sr, sg, sb;
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
                            rgb_sub_span_simd(src + (size_t)c->first * 3, dst ? dst + (size_t)c->first * 3 : NULL, n,
                                              &st.a[0], &st.a[1], &st.a[2], &sr, &sg, &sb);
                            st.j = c->limit;
#else
                            rgb_step_span(1, src, prior, dst, &st, c->limit, s->width, &sr, &sg, &sb);
#endif
                            b->mid[x].r += sr;
                            b->mid[x].g += sg;
                            b->mid[x].b += sb;
                        }
                        if (c->right) {
                            size_t off = (size_t)c->limit * 3;
                            st.a[0] = (Byte)(st.a[0] + src[off]);
                            st.a[1] = (Byte)(st.a[1] + src[off + 1]);
                            st.a[2] = (Byte)(st.a[2] + src[off + 2]);
                            if (dst) {
                                dst[off] = st.a[0];
                                dst[off + 1] = st.a[1];
                                dst[off + 2] = st.a[2];
                            }
                            b->right[x].r += st.a[0];
                            b->right[x].g += st.a[1];
                            b->right[x].b += st.a[2];
                            st.j = c->limit + 1;
                        }
                    }
                } else {
                    for (int x = s->from; x < s->to; ++x) {
                        const Footprint *c = &s->cols[x];
                        if (st.j < c->first)
                            rgb_step_span(kind, src, prior, dst, &st, c->first, s->width, NULL, NULL, NULL);
                        if (c->left) {
                            b->left[x].r += st.a[0];
                            b->left[x].g += st.a[1];
                            b->left[x].b += st.a[2];
                        }
                        uint32_t sr, sg, sb;
                        rgb_step_span(kind, src, prior, dst, &st, c->limit, s->width, &sr, &sg, &sb);
                        b->mid[x].r += sr;
                        b->mid[x].g += sg;
                        b->mid[x].b += sb;
                        if (c->right) {
                            rgb_step_span(kind, src, prior, dst, &st, c->limit + 1, s->width, NULL, NULL, NULL);
                            b->right[x].r += st.a[0];
                            b->right[x].g += st.a[1];
                            b->right[x].b += st.a[2];
                        }
                    }
                }
            } else {
                for (int x = s->from; x < s->to; ++x) {
                    const Footprint *c = &s->cols[x];
                    if (c->left) {
                        if (st.j < c->first) gray_step_span(kind, src, prior, dst, &st, c->first, NULL);
                        b->left[x].r += st.a[0];
                    } else if (st.j < c->first) {
                        gray_step_span(kind, src, prior, dst, &st, c->first, NULL);
                    }
                    uint32_t sg;
                    gray_step_span(kind, src, prior, dst, &st, c->limit, &sg);
                    b->mid[x].r += sg;
                    if (c->right) {
                        gray_step_span(kind, src, prior, dst, &st, c->limit + 1, NULL);
                        b->right[x].r += st.a[0];
                    }
                }
            }
        } else {
            double sx = s->sx;
            if (s->comps == 3) {
                for (int x = s->from; x < s->to; ++x) {
                    const Footprint *c = &s->cols[x];
                    double vr = 0, vg = 0, vb = 0;
                    if (c->left) {
                        if (st.j < c->first)
                            rgb_step_span(kind, src, prior, dst, &st, c->first, s->width, NULL, NULL, NULL);
                        vr += st.a[0] * c->left;
                        vg += st.a[1] * c->left;
                        vb += st.a[2] * c->left;
                    } else if (st.j < c->first) {
                        rgb_step_span(kind, src, prior, dst, &st, c->first, s->width, NULL, NULL, NULL);
                    }
                    uint32_t sr, sg, sb;
                    rgb_step_span(kind, src, prior, dst, &st, c->limit, s->width, &sr, &sg, &sb);
                    vr += sr * sx;
                    vg += sg * sx;
                    vb += sb * sx;
                    if (c->right) {
                        rgb_step_span(kind, src, prior, dst, &st, c->limit + 1, s->width, NULL, NULL, NULL);
                        vr += st.a[0] * c->right;
                        vg += st.a[1] * c->right;
                        vb += st.a[2] * c->right;
                    }
                    s->horizontal[x] = (Color){vr, vg, vb};
                }
            } else {
                for (int x = s->from; x < s->to; ++x) {
                    const Footprint *c = &s->cols[x];
                    double vg = 0;
                    if (c->left) {
                        if (st.j < c->first) gray_step_span(kind, src, prior, dst, &st, c->first, NULL);
                        vg += st.a[0] * c->left;
                    } else if (st.j < c->first) {
                        gray_step_span(kind, src, prior, dst, &st, c->first, NULL);
                    }
                    uint32_t sg;
                    gray_step_span(kind, src, prior, dst, &st, c->limit, &sg);
                    vg += sg * sx;
                    if (c->right) {
                        gray_step_span(kind, src, prior, dst, &st, c->limit + 1, NULL);
                        vg += st.a[0] * c->right;
                    }
                    s->horizontal[x] = (Color){vg, vg, vg};
                }
            }
            double split = fmin(y + 1, bot);
            distribute_row(s, y, split - top);
            distribute_row(s, y + 1, bot - split);
        }
        if (dst && st.j < s->width) {
            if (s->comps == 3) rgb_step_span(kind, src, prior, dst, &st, s->width, s->width, NULL, NULL, NULL);
            else gray_step_span(kind, src, prior, dst, &st, s->width, NULL);
        }
    }

    if (next_prev) *next_prev = need_dst ? (kind == 0 ? src : dst) : NULL;
    return true;
}

static bool process_single_row_ex(Image *s, const Byte *raw_row, bool need_dst, bool may_advance)
{
    const Byte *np = NULL;
    if (!process_row_at(s, s->row, raw_row, s->prev, s->cur_buf, &np, need_dst, may_advance)) return false;
    if (np == s->cur_buf) {
        Byte *tmp = s->prev_buf;
        s->prev_buf = s->cur_buf;
        s->cur_buf = tmp;
        s->prev = s->prev_buf;
    } else {
        s->prev = np;
    }
    ++s->row;
    return true;
}

static bool process_single_row(Image *s, const Byte *raw_row, bool need_dst)
{ return process_single_row_ex(s, raw_row, need_dst, true); }

#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
static bool row_is_complete(const Image *s, int r, int *out_y)
{
    double r0 = s->top + s->sy * r;
    double r1 = s->top + s->sy * (r + 1);
    if (r0 < s->bounds.y0 || r1 > s->bounds.y1 || r1 <= r0) return false;
    int y = (int)floor(r0);
    if (r1 > y + 1) return false;
    *out_y = y;
    return true;
}

static int row_max_y(const Image *s, int r)
{
    double r0 = s->top + s->sy * r;
    double r1 = s->top + s->sy * (r + 1);
    double top = fmax(r0, s->bounds.y0);
    double bot = fmin(r1, s->bounds.y1);
    if (bot <= top) return -1;
    int y = (int)floor(top);
    return bot > y + 1 ? y + 1 : y;
}

#if defined(__AVX2__)
typedef struct {
    int cur, end;
    int which;
    bool active;
    const Byte *prev;
} Strip;

static bool process_chunk_multi(Image *s, const Byte *base, int count, bool tail_need, bool may_flush)
{
    enum { LANES = 4, POOL_SLOTS = 8 };
    int start_row = s->row;
    Strip st[POOL_SLOTS] = {0};
    int scan = 0;
    int active_count = 0;
    bool tail_saved = false;

    for (;;) {
        // Advance ring past all output rows strictly before the earliest active/unscanned row.
        if (may_flush) {
            int min_r = scan;
            for (int k = 0; k < POOL_SLOTS; ++k)
                if (st[k].active && st[k].cur < min_r) min_r = st[k].cur;
            if (min_r < count) {
                double earliest = fmax(s->top + s->sy * (start_row + min_r), s->bounds.y0);
                if (earliest < s->bounds.y1) advance_ring(s, (int)floor(earliest));
            }
        }

        // Refill empty pool slots with independent strips (starting at filter 0 or 1).
        while (active_count < POOL_SLOTS && scan < count) {
            int s_start = scan;
            Byte first_fk = base[(size_t)s_start * s->bytes];
            if (first_fk > 4) return false;
            int s_end = scan + 1;
            int max_y = row_max_y(s, start_row + scan);
            bool has_dep = (first_fk == 3 || first_fk == 4);
            while (s_end < count) {
                Byte fk = base[(size_t)s_end * s->bytes];
                if (fk > 4) return false;
                if (fk <= 1) break;
                if (fk == 3 || fk == 4) has_dep = true;
                int ry = row_max_y(s, start_row + s_end);
                if (ry > max_y) max_y = ry;
                ++s_end;
            }
            if (max_y >= s->ring_base + s->ring_count) {
                if (active_count > 0) break;
                // Single strip spans more output rows than the ring: run sequentially.
                s->row = start_row + s_start;
                for (int r = s_start; r < s_end; ++r) {
                    bool need = (r + 1 < count) ? (base[(size_t)(r + 1) * s->bytes] >= 2) : tail_need;
                    if (!process_single_row(s, base + (size_t)r * s->bytes, need)) return false;
                }
                scan = s_end;
                continue;
            }
            // Standalone None/Sub row with no dependent followers needs no pool slot.
            if (!has_dep && s_end == s_start + 1 && s_end < count && first_fk <= 1) {
                const Byte *np = NULL;
                if (!process_row_at(s, start_row + s_start, base + (size_t)s_start * s->bytes, NULL, NULL, &np, false,
                                    false))
                    return false;
                scan = s_end;
                continue;
            }
            int slot = -1;
            for (int k = 0; k < POOL_SLOTS; ++k) {
                if (!st[k].active) {
                    slot = k;
                    break;
                }
            }
            st[slot].cur = s_start;
            st[slot].end = s_end;
            st[slot].which = 0;
            st[slot].active = true;
            st[slot].prev = (s_start == 0) ? s->prev : NULL;
            ++active_count;
            scan = s_end;
        }

        if (active_count == 0) {
            if (scan >= count) break;
            continue;
        }

        // Drain non-pairable rows (0, 1, 2, row 0, clipped, boundary) from active strips.
        bool freed_any = false;
        int ready_kind[POOL_SLOTS] = {0}, ready_y[POOL_SLOTS] = {0};
        for (int k = 0; k < POOL_SLOTS; ++k) {
            if (!st[k].active) continue;
            while (st[k].cur < st[k].end) {
                int r = st[k].cur;
                const Byte *raw_row = base + (size_t)r * s->bytes;
                int fk = raw_row[0];
                if (fk > 4) return false;
                int y = 0;
                if ((fk == 3 || fk == 4) && (start_row + r > 0) && st[k].prev &&
                    row_is_complete(s, start_row + r, &y)) {
                    ready_kind[k] = fk;
                    ready_y[k] = y;
                    break;
                }
                bool need = (r + 1 < st[k].end) ? true : (r + 1 == count && tail_need);
                Byte *dst_b = s->strip_buf[k][st[k].which];
                const Byte *np = NULL;
                if (!process_row_at(s, start_row + r, raw_row, st[k].prev, dst_b, &np, need, false)) return false;
                if (np == dst_b) st[k].which ^= 1;
                st[k].prev = np;
                ++st[k].cur;
            }
            if (st[k].cur == st[k].end) {
                if (st[k].end == count && tail_need && st[k].prev) {
                    memcpy(s->cur_buf, st[k].prev, s->row_bytes);
                    tail_saved = true;
                }
                st[k].active = false;
                --active_count;
                freed_any = true;
            }
        }
        // Immediately refill freed slots before pairing so the pigeonhole pool stays full.
        if (freed_any && scan < count) continue;
        if (active_count == 0) continue;

        // Pick a filter (4 or 3) with at least LANES parked strips; choose the LANES earliest ones.
        int c3 = 0, c4 = 0, min3 = count, min4 = count;
        for (int k = 0; k < POOL_SLOTS; ++k) {
            if (ready_kind[k] == 4) {
                ++c4;
                if (st[k].cur < min4) min4 = st[k].cur;
            } else if (ready_kind[k] == 3) {
                ++c3;
                if (st[k].cur < min3) min3 = st[k].cur;
            }
        }
        int chosen = 0;
        if (c4 >= LANES && c3 >= LANES) chosen = (min4 <= min3) ? 4 : 3;
        else if (c4 >= LANES) chosen = 4;
        else if (c3 >= LANES) chosen = 3;

        if (chosen) {
            int idx[LANES];
            bool picked[POOL_SLOTS] = {0};
            for (int l = 0; l < LANES; ++l) {
                int best = -1;
                for (int k = 0; k < POOL_SLOTS; ++k) {
                    if (ready_kind[k] == chosen && !picked[k]) {
                        if (best < 0 || st[k].cur < st[best].cur) best = k;
                    }
                }
                idx[l] = best;
                picked[best] = true;
            }
            const Byte *srcs[LANES], *priors[LANES];
            Byte *dsts[LANES];
            Band *bands[LANES];
            for (int l = 0; l < LANES; ++l) {
                int k = idx[l];
                int r = st[k].cur;
                bool need = (r + 1 < st[k].end) ? true : (r + 1 == count && tail_need);
                srcs[l] = base + (size_t)r * s->bytes + 1;
                priors[l] = st[k].prev;
                dsts[l] = need ? s->strip_buf[k][st[k].which] : NULL;
                bands[l] = &s->ring[ready_y[k] % s->ring_count];
            }
            process_4rows_avx2(s, chosen, srcs, priors, dsts, bands);
            for (int l = 0; l < LANES; ++l) {
                int k = idx[l];
                if (dsts[l]) {
                    st[k].prev = dsts[l];
                    st[k].which ^= 1;
                } else {
                    st[k].prev = NULL;
                }
                ++st[k].cur;
                if (st[k].cur == st[k].end) {
                    if (st[k].end == count && tail_need && st[k].prev) {
                        memcpy(s->cur_buf, st[k].prev, s->row_bytes);
                        tail_saved = true;
                    }
                    st[k].active = false;
                    --active_count;
                }
            }
        } else {
            // Fewer than LANES parked on either filter: advance the earliest active strip.
            int best = -1;
            for (int k = 0; k < POOL_SLOTS; ++k) {
                if (st[k].active && (best < 0 || st[k].cur < st[best].cur)) best = k;
            }
            int r = st[best].cur;
            bool need = (r + 1 < st[best].end) ? true : (r + 1 == count && tail_need);
            Byte *dst_b = s->strip_buf[best][st[best].which];
            const Byte *np = NULL;
            if (!process_row_at(s, start_row + r, base + (size_t)r * s->bytes, st[best].prev, dst_b, &np, need, false))
                return false;
            if (np == dst_b) st[best].which ^= 1;
            st[best].prev = np;
            ++st[best].cur;
            if (st[best].cur == st[best].end) {
                if (st[best].end == count && tail_need && st[best].prev) {
                    memcpy(s->cur_buf, st[best].prev, s->row_bytes);
                    tail_saved = true;
                }
                st[best].active = false;
                --active_count;
            }
        }
    }

    if (tail_saved) {
        Byte *tmp = s->prev_buf;
        s->prev_buf = s->cur_buf;
        s->cur_buf = tmp;
        s->prev = s->prev_buf;
    } else if (!tail_need) {
        s->prev = NULL;
    }
    s->row = start_row + count;
    return true;
}
#else
static bool process_chunk_multi(Image *s, const Byte *base, int count, bool tail_need, bool may_flush)
{ return process_piece(s, &(Rows){{base}, {count}}, count, tail_need, may_flush); }
#endif

#if defined(__AVX2__)
enum { ASYNC_SLOTS = 4 };
#else
enum { ASYNC_SLOTS = 6 };  // one of them waits for its last rows
#endif
enum { ASYNC_BANDS = 4, ASYNC_EDGE_BANDS = 2 };

typedef struct AsyncState AsyncState;
typedef struct {
    Ticket tk;
    Image sub;
    const Byte *mid_base;
    int mid_count;
    Buffer memory;
    int head_y0, head_y1, mid_y0, mid_y1, tail_y0, tail_y1;
    Band *head_ring, *mid_ring, *tail_ring;
    Color *horiz;
    Byte *cur_buf, *prev_buf;
    Byte *strip_buf[MAX_POOL][2], *way_buf;
#if !defined(__AVX2__)
    uint16_t *tall;
    Rows rows;
    int first;  // number of the first row
    bool tail_need;
    Byte *seam;  // two rows that lie across the ends of chunks
#endif
} AsyncSlot;

struct AsyncState {
    Pool *pool;
    AsyncSlot slots[ASYNC_SLOTS];
    int head, tail, count;
    bool active;
    AsyncSlot *open;            // the piece that waits for the next chunk
    Buffer spare[ASYNC_SLOTS];  // memory of chunks that are done, if no flow takes it back
    int spares;
};

static int row_min_y(const Image *s, int r)
{
    double r0 = s->top + s->sy * r;
    double r1 = s->top + s->sy * (r + 1);
    double top = fmax(r0, s->bounds.y0);
    double bot = fmin(r1, s->bounds.y1);
    if (bot <= top) return -1;
    return (int)floor(top);
}

static void rows_y_span(const Image *s, int r_lo, int r_hi, int *out_y0, int *out_y1)
{
    int y0 = -1, y1 = -1;
    for (int r = r_lo; r < r_hi; ++r) {
        int ry = row_min_y(s, r);
        if (ry >= 0) {
            if (y0 < 0) y0 = ry;
            int my = row_max_y(s, r);
            if (my > y1) y1 = my;
        }
    }
    *out_y0 = y0;
    *out_y1 = y1;
}

static bool alloc_band_ring(Band **out, int count, int cols)
{
    Band *r = mem_zero(count, sizeof *r);
    if (!r) return false;
    for (int k = 0; k < count; ++k) {
        r[k].vert = mem_zero(cols, sizeof(Color));
        r[k].mid = mem_zero(cols, sizeof(Sum64));
        r[k].left = mem_zero(cols, sizeof(Sum64));
        r[k].right = mem_zero(cols, sizeof(Sum64));
        if (!r[k].vert || !r[k].mid || !r[k].left || !r[k].right) {
            for (int j = 0; j <= k; ++j) {
                mem_free(r[j].vert);
                mem_free(r[j].mid);
                mem_free(r[j].left);
                mem_free(r[j].right);
            }
            mem_free(r);
            return false;
        }
    }
    *out = r;
    return true;
}

static void free_band_ring(Band *r, int count)
{
    if (!r) return;
    for (int k = 0; k < count; ++k) {
        mem_free(r[k].vert);
        mem_free(r[k].mid);
        mem_free(r[k].left);
        mem_free(r[k].right);
    }
    mem_free(r);
}

static void merge_band_range(Image *s, Band *src_ring, int src_count, int y0, int y1)
{
    if (y0 < 0 || y1 < y0) return;
    size_t cn = (size_t)(s->to - s->from);
    for (int y = y0; y <= y1; ++y) {
        Band *src_b = &src_ring[y % src_count];
        if (!src_b->active) continue;
        advance_ring(s, y);
        Band *dst_b = &s->ring[y % s->ring_count];
        if (!dst_b->active) {
            dst_b->active = true;
            memcpy(dst_b->mid + s->from, src_b->mid + s->from, cn * sizeof *dst_b->mid);
            memcpy(dst_b->left + s->from, src_b->left + s->from, cn * sizeof *dst_b->left);
            memcpy(dst_b->right + s->from, src_b->right + s->from, cn * sizeof *dst_b->right);
            memcpy(dst_b->vert + s->from, src_b->vert + s->from, cn * sizeof *dst_b->vert);
        } else {
            for (int x = s->from; x < s->to; ++x) {
                dst_b->mid[x].r += src_b->mid[x].r;
                dst_b->mid[x].g += src_b->mid[x].g;
                dst_b->mid[x].b += src_b->mid[x].b;
                dst_b->left[x].r += src_b->left[x].r;
                dst_b->left[x].g += src_b->left[x].g;
                dst_b->left[x].b += src_b->left[x].b;
                dst_b->right[x].r += src_b->right[x].r;
                dst_b->right[x].g += src_b->right[x].g;
                dst_b->right[x].b += src_b->right[x].b;
                dst_b->vert[x].r += src_b->vert[x].r;
                dst_b->vert[x].g += src_b->vert[x].g;
                dst_b->vert[x].b += src_b->vert[x].b;
            }
        }
        memset(src_b->mid + s->from, 0, cn * sizeof *src_b->mid);
        memset(src_b->left + s->from, 0, cn * sizeof *src_b->left);
        memset(src_b->right + s->from, 0, cn * sizeof *src_b->right);
        memset(src_b->vert + s->from, 0, cn * sizeof *src_b->vert);
        src_b->active = false;
    }
}

#if defined(__AVX2__)
static bool async_slot_job(void *ctx, int index, int slot)
{
    (void)index;
    (void)slot;
    AsyncSlot *sl = ctx;
    return process_chunk_multi(&sl->sub, sl->mid_base, sl->mid_count, false, false);
}
#endif

static bool async_init(AsyncState *as, Pool *pool, const Image *s)
{
    *as = (AsyncState){.pool = pool};
    if (!s->filter || s->comps != 3 || !s->strip_buf[0][0] || pool_threads(pool) < 2 || s->cols_count > 2048)
        return false;
    bool ok = true;
    for (int i = 0; ok && i < ASYNC_SLOTS; ++i) {
        AsyncSlot *sl = &as->slots[i];
        sl->horiz = mem_new(s->cols_count, sizeof *sl->horiz);
        sl->cur_buf = mem_new(s->row_bytes + 64, 1);
        sl->prev_buf = mem_new(s->row_bytes + 64, 1);
        sl->way_buf = mem_new(WAY_BYTES, 1);
#if !defined(__AVX2__)
        sl->seam = mem_new(2 * s->bytes, 1);
        ok = sl->seam != NULL;
        if (s->tall) ok = (sl->tall = mem_zero(ASYNC_BANDS, tall_size(s) * sizeof *sl->tall)) && ok;
#endif
        ok = ok && sl->horiz && sl->cur_buf && sl->prev_buf && sl->way_buf &&
             alloc_band_ring(&sl->head_ring, ASYNC_EDGE_BANDS, s->cols_count) &&
             alloc_band_ring(&sl->mid_ring, ASYNC_BANDS, s->cols_count) &&
             alloc_band_ring(&sl->tail_ring, ASYNC_EDGE_BANDS, s->cols_count);
        for (int k = 0; ok && k < MAX_POOL; ++k) {
            sl->strip_buf[k][0] = mem_new(s->row_bytes + 64, 1);
            sl->strip_buf[k][1] = mem_new(s->row_bytes + 64, 1);
            ok = sl->strip_buf[k][0] && sl->strip_buf[k][1];
        }
    }
    if (!ok) {
        for (int i = 0; i < ASYNC_SLOTS; ++i) {
            AsyncSlot *sl = &as->slots[i];
            free_band_ring(sl->head_ring, ASYNC_EDGE_BANDS);
            free_band_ring(sl->mid_ring, ASYNC_BANDS);
            free_band_ring(sl->tail_ring, ASYNC_EDGE_BANDS);
            mem_free(sl->horiz);
            mem_free(sl->cur_buf);
            mem_free(sl->prev_buf);
            mem_free(sl->way_buf);
#if !defined(__AVX2__)
            mem_free(sl->seam);
            mem_free(sl->tall);
#endif
            for (int k = 0; k < MAX_POOL; ++k) {
                mem_free(sl->strip_buf[k][0]);
                mem_free(sl->strip_buf[k][1]);
            }
        }
        return false;
    }
    as->active = true;
    return true;
}

static void async_destroy(AsyncState *as)
{
    if (!as->active) return;
    while (as->spares) discard(&as->spare[--as->spares]);
    for (int i = 0; i < ASYNC_SLOTS; ++i) {
        AsyncSlot *sl = &as->slots[i];
        free_band_ring(sl->head_ring, ASYNC_EDGE_BANDS);
        free_band_ring(sl->mid_ring, ASYNC_BANDS);
        free_band_ring(sl->tail_ring, ASYNC_EDGE_BANDS);
        mem_free(sl->horiz);
        mem_free(sl->cur_buf);
        mem_free(sl->prev_buf);
        mem_free(sl->way_buf);
#if !defined(__AVX2__)
        mem_free(sl->seam);
        mem_free(sl->tall);
#endif
        for (int k = 0; k < MAX_POOL; ++k) {
            mem_free(sl->strip_buf[k][0]);
            mem_free(sl->strip_buf[k][1]);
        }
    }
    as->active = false;
}

static void let_go(AsyncState *as, FlateFlow *flow, Buffer *memory)
{
    if (flow || !memory->data || as->spares == ASYNC_SLOTS) flate_recycle(flow, memory);
    else {
        as->spare[as->spares++] = *memory;
        *memory = (Buffer){0};
    }
}

static bool async_retire_oldest(Image *s, AsyncState *as, FlateFlow *flow)
{
    AsyncSlot *sl = &as->slots[as->head];
    bool ok = receive_ticket(as->pool, &sl->tk);
    let_go(as, flow, &sl->memory);
    if (ok) {
        merge_band_range(s, sl->head_ring, ASYNC_EDGE_BANDS, sl->head_y0, sl->head_y1);
        merge_band_range(s, sl->mid_ring, ASYNC_BANDS, sl->mid_y0, sl->mid_y1);
        merge_band_range(s, sl->tail_ring, ASYNC_EDGE_BANDS, sl->tail_y0, sl->tail_y1);
    }
    as->head = (as->head + 1) % ASYNC_SLOTS;
    --as->count;
    return ok;
}

static bool async_retire_ready(Image *s, AsyncState *as, FlateFlow *flow)
{
    while (as->count > 0 && ready(as->pool, &as->slots[as->head].tk)) {
        if (!async_retire_oldest(s, as, flow)) return false;
    }
    return true;
}

static bool async_drain(Image *s, AsyncState *as, FlateFlow *flow)
{
    bool ok = true;
    while (as->count > 0) ok = async_retire_oldest(s, as, flow) && ok;
    return ok;
}
#endif

// =========================================================================
// General streaming row unfiltering & reduction (Indexed, 16-bit, sub-8,
// TIFF Predictor 2, CMYK8, ICC8) — AVX2 + AArch64 NEON + scalar
// =========================================================================

static void tiff16_gray_unfilter(const Byte *restrict src, uint16_t *restrict dst, int w)
{
    int i = 0;
    uint16_t carry = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    const __m256i bswap = _mm256_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6,
                                           9, 8, 11, 10, 13, 12, 15, 14);
    const __m128i splat7 = _mm_setr_epi8(14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15);
    __m128i vcarry = _mm_setzero_si128();
    for (; i + 16 <= w; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + (size_t)i * 2));
        v = _mm256_shuffle_epi8(v, bswap);
        v = _mm256_add_epi16(v, _mm256_slli_si256(v, 2));
        v = _mm256_add_epi16(v, _mm256_slli_si256(v, 4));
        v = _mm256_add_epi16(v, _mm256_slli_si256(v, 8));
        __m128i lo = _mm_add_epi16(_mm256_castsi256_si128(v), vcarry);
        __m128i mid = _mm_shuffle_epi8(lo, splat7);
        __m128i hi = _mm_add_epi16(_mm256_extracti128_si256(v, 1), mid);
        vcarry = _mm_shuffle_epi8(hi, splat7);
        _mm_storeu_si128((__m128i *)(dst + i), lo);
        _mm_storeu_si128((__m128i *)(dst + i + 8), hi);
    }
    carry = (uint16_t)_mm_extract_epi16(vcarry, 0);
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    const uint16x8_t z = vdupq_n_u16(0);
    uint16x8_t vcarry = z;
    for (; i + 8 <= w; i += 8) {
        uint16x8_t v = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8(src + (size_t)i * 2)));
        v = vaddq_u16(v, vextq_u16(z, v, 7));
        v = vaddq_u16(v, vextq_u16(z, v, 6));
        v = vaddq_u16(v, vextq_u16(z, v, 4));
        v = vaddq_u16(v, vcarry);
        vcarry = vdupq_laneq_u16(v, 7);
        vst1q_u16(dst + i, v);
    }
    carry = vgetq_lane_u16(vcarry, 0);
#endif
    for (; i < w; ++i) {
        uint16_t d = (uint16_t)(((unsigned)src[2 * i] << 8) | src[2 * i + 1]);
        carry = (uint16_t)(carry + d);
        dst[i] = carry;
    }
}

static void tiff16_rgb_unfilter(const Byte *restrict src, uint16_t *restrict dst, int w)
{
    uint16_t c0 = 0, c1 = 0, c2 = 0;
    for (int i = 0; i < w; ++i) {
        size_t o = (size_t)i * 6;
        c0 = (uint16_t)(c0 + (((unsigned)src[o] << 8) | src[o + 1]));
        c1 = (uint16_t)(c1 + (((unsigned)src[o + 2] << 8) | src[o + 3]));
        c2 = (uint16_t)(c2 + (((unsigned)src[o + 4] << 8) | src[o + 5]));
        dst[3 * i + 0] = c0;
        dst[3 * i + 1] = c1;
        dst[3 * i + 2] = c2;
    }
}

static void bswap16_row(const Byte *restrict src, uint16_t *restrict dst, int count)
{
    int i = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    const __m256i bswap = _mm256_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 1, 0, 3, 2, 5, 4, 7, 6,
                                           9, 8, 11, 10, 13, 12, 15, 14);
    for (; i + 16 <= count; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + (size_t)i * 2));
        _mm256_storeu_si256((__m256i *)(dst + i), _mm256_shuffle_epi8(v, bswap));
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    for (; i + 8 <= count; i += 8) {
        uint16x8_t v = vreinterpretq_u16_u8(vrev16q_u8(vld1q_u8(src + (size_t)i * 2)));
        vst1q_u16(dst + i, v);
    }
#endif
    for (; i < count; ++i) dst[i] = (uint16_t)(((unsigned)src[2 * i] << 8) | src[2 * i + 1]);
}

static uint64_t u16_gray_sum_simd(const uint16_t *p, int n)
{
    uint64_t total = 0;
    int i = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    while (i + 16 <= n) {
        int end = n;
        if (end - i > 65536) end = i + 65536;
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        for (; i + 16 <= end; i += 16) {
            __m256i x0 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p + i)));
            __m256i x1 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p + i + 8)));
            a0 = _mm256_add_epi32(a0, x0);
            a1 = _mm256_add_epi32(a1, x1);
        }
        __m256i sum = _mm256_add_epi32(a0, a1);
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        uint32_t tmp[4];
        _mm_storeu_si128((__m128i *)tmp, s128);
        total += (uint64_t)tmp[0] + tmp[1] + tmp[2] + tmp[3];
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    while (i + 16 <= n) {
        int end = n;
        if (end - i > 16384) end = i + 16384;
        uint32x4_t a0 = vdupq_n_u32(0), a1 = vdupq_n_u32(0);
        for (; i + 16 <= end; i += 16) {
            a0 = vpadalq_u16(a0, vld1q_u16(p + i));
            a1 = vpadalq_u16(a1, vld1q_u16(p + i + 8));
        }
        total += (uint64_t)vaddvq_u32(vaddq_u32(a0, a1));
    }
#endif
    for (; i < n; ++i) total += p[i];
    return total;
}

static void tiff8_unfilter(const Byte *restrict src, Byte *restrict dst, int w, int comps)
{
    if (comps == 1) {
        Byte a = 0;
        for (int i = 0; i < w; ++i) {
            a = (Byte)(a + src[i]);
            dst[i] = a;
        }
    } else if (comps == 3) {
        Byte a0 = 0, a1 = 0, a2 = 0;
        for (int i = 0; i < w; ++i) {
            a0 = (Byte)(a0 + src[3 * i + 0]);
            dst[3 * i + 0] = a0;
            a1 = (Byte)(a1 + src[3 * i + 1]);
            dst[3 * i + 1] = a1;
            a2 = (Byte)(a2 + src[3 * i + 2]);
            dst[3 * i + 2] = a2;
        }
    } else if (comps == 4) {
        Byte a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int i = 0; i < w; ++i) {
            a0 = (Byte)(a0 + src[4 * i + 0]);
            dst[4 * i + 0] = a0;
            a1 = (Byte)(a1 + src[4 * i + 1]);
            dst[4 * i + 1] = a1;
            a2 = (Byte)(a2 + src[4 * i + 2]);
            dst[4 * i + 2] = a2;
            a3 = (Byte)(a3 + src[4 * i + 3]);
            dst[4 * i + 3] = a3;
        }
    }
}

static void unpack_sub8_row(const Byte *restrict src, Byte *restrict dst, int count, int bpc, unsigned mult)
{
    int i = 0;
    if (bpc == 4) {
        for (; i + 2 <= count; i += 2) {
            Byte v = src[i >> 1];
            dst[i] = (Byte)((v >> 4) * mult);
            dst[i + 1] = (Byte)((v & 15u) * mult);
        }
        if (i < count) dst[i] = (Byte)((src[i >> 1] >> 4) * mult);
    } else if (bpc == 2) {
        for (; i + 4 <= count; i += 4) {
            Byte v = src[i >> 2];
            dst[i] = (Byte)(((v >> 6) & 3u) * mult);
            dst[i + 1] = (Byte)(((v >> 4) & 3u) * mult);
            dst[i + 2] = (Byte)(((v >> 2) & 3u) * mult);
            dst[i + 3] = (Byte)((v & 3u) * mult);
        }
        for (; i < count; ++i) {
            int sh = 6 - 2 * (i & 3);
            dst[i] = (Byte)(((src[i >> 2] >> sh) & 3u) * mult);
        }
    } else {
        for (; i + 8 <= count; i += 8) {
            Byte v = src[i >> 3];
            dst[i] = (Byte)(((v >> 7) & 1u) * mult);
            dst[i + 1] = (Byte)(((v >> 6) & 1u) * mult);
            dst[i + 2] = (Byte)(((v >> 5) & 1u) * mult);
            dst[i + 3] = (Byte)(((v >> 4) & 1u) * mult);
            dst[i + 4] = (Byte)(((v >> 3) & 1u) * mult);
            dst[i + 5] = (Byte)(((v >> 2) & 1u) * mult);
            dst[i + 6] = (Byte)(((v >> 1) & 1u) * mult);
            dst[i + 7] = (Byte)((v & 1u) * mult);
        }
        for (; i < count; ++i) {
            int sh = 7 - (i & 7);
            dst[i] = (Byte)(((src[i >> 3] >> sh) & 1u) * mult);
        }
    }
}

static void tiff_sub8_unfilter_unpack(const Byte *restrict src, Byte *restrict dst, int w, int comps, int bpc,
                                      unsigned mult)
{
    unsigned mask = (1u << bpc) - 1u;
    unsigned prev[4] = {0, 0, 0, 0};
    int idx = 0;
    for (int x = 0; x < w; ++x) {
        for (int c = 0; c < comps; ++c, ++idx) {
            size_t bit = (size_t)idx * (size_t)bpc;
            unsigned sh = (unsigned)(8 - bpc - (int)(bit & 7));
            unsigned raw = (src[bit >> 3] >> sh) & mask;
            unsigned val = (raw + prev[c]) & mask;
            prev[c] = val;
            dst[idx] = (Byte)(val * mult);
        }
    }
}

static bool reduce_row_indexed(Image *s, int row_idx, const Byte *src)
{
    if (row_idx >= s->height) return false;
    double r0 = s->top + s->sy * row_idx;
    double r1 = s->top + s->sy * (row_idx + 1);
    double top = fmax(r0, s->bounds.y0);
    double bot = fmin(r1, s->bounds.y1);
    if (bot <= top) return true;

    int y = (int)floor(top);
    advance_ring(s, y);
    bool complete = (r0 >= s->bounds.y0) && (r1 <= s->bounds.y1) && (r1 <= y + 1);
    const Footprint *cols = s->cols;
    int from = s->from, to = s->to;
    const StreamExtra *ex = s->extra;

    if (ex->pal_u8) {
        const uint64_t *pal64 = ex->pal64;
        const Byte(*pal8)[3] = ex->pal8;
        if (complete) {
            Band *b = &s->ring[y % s->ring_count];
            b->active = true;
            Sum64 *mid = b->mid, *left = b->left, *right = b->right;
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + first;
                if (c->left) {
                    const Byte *q = pal8[p[-1]];
                    left[x].r += q[0];
                    left[x].g += q[1];
                    left[x].b += q[2];
                }
                int rem = limit - first;
                if (rem > 0) {
                    uint64_t sr = 0, sg = 0, sb = 0;
                    while (rem > 0) {
                        int ch = rem > 4000 ? 4000 : rem;
                        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        int k = 0;
                        for (; k + 4 <= ch; k += 4) {
                            a0 += pal64[p[k]];
                            a1 += pal64[p[k + 1]];
                            a2 += pal64[p[k + 2]];
                            a3 += pal64[p[k + 3]];
                        }
                        uint64_t acc = a0 + a1 + a2 + a3;
                        for (; k < ch; ++k) acc += pal64[p[k]];
                        sr += acc >> 40;
                        sg += (acc >> 20) & 0xFFFFFu;
                        sb += acc & 0xFFFFFu;
                        p += ch;
                        rem -= ch;
                    }
                    mid[x].r += sr;
                    mid[x].g += sg;
                    mid[x].b += sb;
                }
                if (c->right) {
                    const Byte *q = pal8[p[0]];
                    right[x].r += q[0];
                    right[x].g += q[1];
                    right[x].b += q[2];
                }
            }
        } else {
            double split = fmin(y + 1, bot);
            double h0 = split - top, h1 = bot - split;
            Band *b0 = (h0 > 0 && y >= 0 && y < s->rows_count) ? &s->ring[y % s->ring_count] : NULL;
            Band *b1 = (h1 > 0 && y + 1 >= 0 && y + 1 < s->rows_count) ? &s->ring[(y + 1) % s->ring_count] : NULL;
            if (b0) b0->active = true;
            if (b1) b1->active = true;
            Color *v0 = b0 ? b0->vert : NULL;
            Color *v1 = b1 ? b1->vert : NULL;
            double sx = s->sx;
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + first;
                double vr = 0, vg = 0, vb = 0;
                if (c->left) {
                    const Byte *q = pal8[p[-1]];
                    vr += q[0] * c->left;
                    vg += q[1] * c->left;
                    vb += q[2] * c->left;
                }
                int rem = limit - first;
                if (rem > 0) {
                    uint64_t sr = 0, sg = 0, sb = 0;
                    while (rem > 0) {
                        int ch = rem > 4000 ? 4000 : rem;
                        uint64_t acc = 0;
                        for (int k = 0; k < ch; ++k) acc += pal64[p[k]];
                        sr += acc >> 40;
                        sg += (acc >> 20) & 0xFFFFFu;
                        sb += acc & 0xFFFFFu;
                        p += ch;
                        rem -= ch;
                    }
                    vr += (double)sr * sx;
                    vg += (double)sg * sx;
                    vb += (double)sb * sx;
                }
                if (c->right) {
                    const Byte *q = pal8[p[0]];
                    vr += q[0] * c->right;
                    vg += q[1] * c->right;
                    vb += q[2] * c->right;
                }
                if (v0) {
                    v0[x].r += vr * h0;
                    v0[x].g += vg * h0;
                    v0[x].b += vb * h0;
                }
                if (v1) {
                    v1[x].r += vr * h1;
                    v1[x].g += vg * h1;
                    v1[x].b += vb * h1;
                }
            }
        }
    } else {
        const uint16_t (*pal16)[3] = ex->pal16;
        if (complete) {
            Band *b = &s->ring[y % s->ring_count];
            b->active = true;
            Sum64 *mid = b->mid, *left = b->left, *right = b->right;
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + first;
                if (c->left) {
                    const uint16_t *q = pal16[p[-1]];
                    left[x].r += q[0];
                    left[x].g += q[1];
                    left[x].b += q[2];
                }
                int n = limit - first;
                if (n > 0) {
                    uint64_t sr = 0, sg = 0, sb = 0;
                    for (int k = 0; k < n; ++k) {
                        const uint16_t *q = pal16[p[k]];
                        sr += q[0];
                        sg += q[1];
                        sb += q[2];
                    }
                    mid[x].r += sr;
                    mid[x].g += sg;
                    mid[x].b += sb;
                    p += n;
                }
                if (c->right) {
                    const uint16_t *q = pal16[p[0]];
                    right[x].r += q[0];
                    right[x].g += q[1];
                    right[x].b += q[2];
                }
            }
        } else {
            double split = fmin(y + 1, bot);
            double sc = s->sample_scale;
            double h0 = (split - top) * sc, h1 = (bot - split) * sc;
            Band *b0 = (h0 > 0 && y >= 0 && y < s->rows_count) ? &s->ring[y % s->ring_count] : NULL;
            Band *b1 = (h1 > 0 && y + 1 >= 0 && y + 1 < s->rows_count) ? &s->ring[(y + 1) % s->ring_count] : NULL;
            if (b0) b0->active = true;
            if (b1) b1->active = true;
            Color *v0 = b0 ? b0->vert : NULL;
            Color *v1 = b1 ? b1->vert : NULL;
            double sx = s->sx;
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + first;
                double vr = 0, vg = 0, vb = 0;
                if (c->left) {
                    const uint16_t *q = pal16[p[-1]];
                    vr += q[0] * c->left;
                    vg += q[1] * c->left;
                    vb += q[2] * c->left;
                }
                int n = limit - first;
                if (n > 0) {
                    uint64_t sr = 0, sg = 0, sb = 0;
                    for (int k = 0; k < n; ++k) {
                        const uint16_t *q = pal16[p[k]];
                        sr += q[0];
                        sg += q[1];
                        sb += q[2];
                    }
                    vr += (double)sr * sx;
                    vg += (double)sg * sx;
                    vb += (double)sb * sx;
                    p += n;
                }
                if (c->right) {
                    const uint16_t *q = pal16[p[0]];
                    vr += q[0] * c->right;
                    vg += q[1] * c->right;
                    vb += q[2] * c->right;
                }
                if (v0) {
                    v0[x].r += vr * h0;
                    v0[x].g += vg * h0;
                    v0[x].b += vb * h0;
                }
                if (v1) {
                    v1[x].r += vr * h1;
                    v1[x].g += vg * h1;
                    v1[x].b += vb * h1;
                }
            }
        }
    }
    return true;
}

static bool reduce_row_u16(Image *s, int row_idx, const uint16_t *src)
{
    if (row_idx >= s->height) return false;
    double r0 = s->top + s->sy * row_idx;
    double r1 = s->top + s->sy * (row_idx + 1);
    double top = fmax(r0, s->bounds.y0);
    double bot = fmin(r1, s->bounds.y1);
    if (bot <= top) return true;

    int y = (int)floor(top);
    advance_ring(s, y);
    bool complete = (r0 >= s->bounds.y0) && (r1 <= s->bounds.y1) && (r1 <= y + 1);
    const Footprint *cols = s->cols;
    int from = s->from, to = s->to;

    if (complete) {
        Band *b = &s->ring[y % s->ring_count];
        b->active = true;
        Sum64 *mid = b->mid, *left = b->left, *right = b->right;
        if (s->comps == 1) {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const uint16_t *p = src + first;
                if (c->left) left[x].r += p[-1];
                int n = limit - first;
                if (n > 0) {
                    uint64_t sg;
                    if (n < 16) {
                        sg = p[0];
                        for (int k = 1; k < n; ++k) sg += p[k];
                    } else {
                        sg = u16_gray_sum_simd(p, n);
                    }
                    mid[x].r += sg;
                    p += n;
                }
                if (c->right) right[x].r += p[0];
            }
        } else {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const uint16_t *p = src + (size_t)first * 3;
                if (c->left) {
                    left[x].r += p[-3];
                    left[x].g += p[-2];
                    left[x].b += p[-1];
                }
                int n = limit - first;
                if (n > 0) {
                    uint64_t sr = 0, sg = 0, sb = 0;
                    for (int k = 0; k < n; ++k, p += 3) {
                        sr += p[0];
                        sg += p[1];
                        sb += p[2];
                    }
                    mid[x].r += sr;
                    mid[x].g += sg;
                    mid[x].b += sb;
                }
                if (c->right) {
                    right[x].r += p[0];
                    right[x].g += p[1];
                    right[x].b += p[2];
                }
            }
        }
    } else {
        double split = fmin(y + 1, bot);
        double sc = s->sample_scale;
        double h0 = (split - top) * sc, h1 = (bot - split) * sc;
        Band *b0 = (h0 > 0 && y >= 0 && y < s->rows_count) ? &s->ring[y % s->ring_count] : NULL;
        Band *b1 = (h1 > 0 && y + 1 >= 0 && y + 1 < s->rows_count) ? &s->ring[(y + 1) % s->ring_count] : NULL;
        if (b0) b0->active = true;
        if (b1) b1->active = true;
        Color *v0 = b0 ? b0->vert : NULL;
        Color *v1 = b1 ? b1->vert : NULL;
        double sx = s->sx;
        if (s->comps == 1) {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const uint16_t *p = src + first;
                double vg = 0;
                if (c->left) vg += p[-1] * c->left;
                int n = limit - first;
                if (n > 0) {
                    uint64_t sg = (n < 16) ? 0 : u16_gray_sum_simd(p, n);
                    if (n < 16) {
                        for (int k = 0; k < n; ++k) sg += p[k];
                    }
                    vg += (double)sg * sx;
                    p += n;
                }
                if (c->right) vg += p[0] * c->right;
                if (v0) v0[x].r += vg * h0;
                if (v1) v1[x].r += vg * h1;
            }
        } else {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const uint16_t *p = src + (size_t)first * 3;
                double vr = 0, vg = 0, vb = 0;
                if (c->left) {
                    vr += p[-3] * c->left;
                    vg += p[-2] * c->left;
                    vb += p[-1] * c->left;
                }
                int n = limit - first;
                if (n > 0) {
                    uint64_t sr = 0, sg = 0, sb = 0;
                    for (int k = 0; k < n; ++k, p += 3) {
                        sr += p[0];
                        sg += p[1];
                        sb += p[2];
                    }
                    vr += (double)sr * sx;
                    vg += (double)sg * sx;
                    vb += (double)sb * sx;
                }
                if (c->right) {
                    vr += p[0] * c->right;
                    vg += p[1] * c->right;
                    vb += p[2] * c->right;
                }
                if (v0) {
                    v0[x].r += vr * h0;
                    v0[x].g += vg * h0;
                    v0[x].b += vb * h0;
                }
                if (v1) {
                    v1[x].r += vr * h1;
                    v1[x].g += vg * h1;
                    v1[x].b += vb * h1;
                }
            }
        }
    }
    return true;
}

static bool reduce_row_ckey8(Image *s, int row_idx, const Byte *src)
{
    if (row_idx >= s->height) return false;
    double r0 = s->top + s->sy * row_idx;
    double r1 = s->top + s->sy * (row_idx + 1);
    double top = fmax(r0, s->bounds.y0);
    double bot = fmin(r1, s->bounds.y1);
    if (bot <= top) return true;

    int y = (int)floor(top);
    advance_ring(s, y);
    bool complete = (r0 >= s->bounds.y0) && (r1 <= s->bounds.y1) && (r1 <= y + 1);
    const Footprint *cols = s->cols;
    int from = s->from, to = s->to;
    const int lo0 = s->extra->ck_lo[0], hi0 = s->extra->ck_hi[0];
    const int lo1 = s->extra->ck_lo[1], hi1 = s->extra->ck_hi[1];
    const int lo2 = s->extra->ck_lo[2], hi2 = s->extra->ck_hi[2];

    if (complete) {
        Band *b = &s->ring[y % s->ring_count];
        b->active = true;
        Sum64 *mid = b->mid, *left = b->left, *right = b->right;
        uint64_t *cmid = b->cov_mid, *cleft = b->cov_left, *cright = b->cov_right;
        if (s->comps == 3) {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + (size_t)first * 3;
                if (c->left) {
                    int r = p[-3], g = p[-2], bv = p[-1];
                    if (!(r >= lo0 && r <= hi0 && g >= lo1 && g <= hi1 && bv >= lo2 && bv <= hi2)) {
                        left[x].r += (uint64_t)r;
                        left[x].g += (uint64_t)g;
                        left[x].b += (uint64_t)bv;
                        cleft[x] += 1;
                    }
                }
                int n = limit - first;
                if (n > 0) {
                    uint32_t sr = 0, sg = 0, sb = 0, sc = 0;
                    for (int k = 0; k < n; ++k, p += 3) {
                        int r = p[0], g = p[1], bv = p[2];
                        if (!(r >= lo0 && r <= hi0 && g >= lo1 && g <= hi1 && bv >= lo2 && bv <= hi2)) {
                            sr += (uint32_t)r;
                            sg += (uint32_t)g;
                            sb += (uint32_t)bv;
                            ++sc;
                        }
                    }
                    mid[x].r += sr;
                    mid[x].g += sg;
                    mid[x].b += sb;
                    cmid[x] += sc;
                }
                if (c->right) {
                    int r = p[0], g = p[1], bv = p[2];
                    if (!(r >= lo0 && r <= hi0 && g >= lo1 && g <= hi1 && bv >= lo2 && bv <= hi2)) {
                        right[x].r += (uint64_t)r;
                        right[x].g += (uint64_t)g;
                        right[x].b += (uint64_t)bv;
                        cright[x] += 1;
                    }
                }
            }
        } else {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + first;
                if (c->left) {
                    int g = p[-1];
                    if (g < lo0 || g > hi0) {
                        left[x].r += (uint64_t)g;
                        cleft[x] += 1;
                    }
                }
                int n = limit - first;
                if (n > 0) {
                    uint32_t sg = 0, sc = 0;
                    for (int k = 0; k < n; ++k) {
                        int g = p[k];
                        if (g < lo0 || g > hi0) {
                            sg += (uint32_t)g;
                            ++sc;
                        }
                    }
                    mid[x].r += sg;
                    cmid[x] += sc;
                    p += n;
                }
                if (c->right) {
                    int g = p[0];
                    if (g < lo0 || g > hi0) {
                        right[x].r += (uint64_t)g;
                        cright[x] += 1;
                    }
                }
            }
        }
    } else {
        double split = fmin(y + 1, bot);
        double h0 = split - top, h1 = bot - split;
        Band *b0 = (h0 > 0 && y >= 0 && y < s->rows_count) ? &s->ring[y % s->ring_count] : NULL;
        Band *b1 = (h1 > 0 && y + 1 >= 0 && y + 1 < s->rows_count) ? &s->ring[(y + 1) % s->ring_count] : NULL;
        if (b0) b0->active = true;
        if (b1) b1->active = true;
        Color *v0 = b0 ? b0->vert : NULL, *v1 = b1 ? b1->vert : NULL;
        double *cv0 = b0 ? b0->cov_vert : NULL, *cv1 = b1 ? b1->cov_vert : NULL;
        double sx = s->sx;
        if (s->comps == 3) {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + (size_t)first * 3;
                double vr = 0, vg = 0, vb = 0, vc = 0;
                if (c->left) {
                    int r = p[-3], g = p[-2], bv = p[-1];
                    if (!(r >= lo0 && r <= hi0 && g >= lo1 && g <= hi1 && bv >= lo2 && bv <= hi2)) {
                        vr += r * c->left;
                        vg += g * c->left;
                        vb += bv * c->left;
                        vc += c->left;
                    }
                }
                int n = limit - first;
                if (n > 0) {
                    uint32_t sr = 0, sg = 0, sb = 0, sc = 0;
                    for (int k = 0; k < n; ++k, p += 3) {
                        int r = p[0], g = p[1], bv = p[2];
                        if (!(r >= lo0 && r <= hi0 && g >= lo1 && g <= hi1 && bv >= lo2 && bv <= hi2)) {
                            sr += (uint32_t)r;
                            sg += (uint32_t)g;
                            sb += (uint32_t)bv;
                            ++sc;
                        }
                    }
                    vr += sr * sx;
                    vg += sg * sx;
                    vb += sb * sx;
                    vc += sc * sx;
                }
                if (c->right) {
                    int r = p[0], g = p[1], bv = p[2];
                    if (!(r >= lo0 && r <= hi0 && g >= lo1 && g <= hi1 && bv >= lo2 && bv <= hi2)) {
                        vr += r * c->right;
                        vg += g * c->right;
                        vb += bv * c->right;
                        vc += c->right;
                    }
                }
                if (v0) {
                    v0[x].r += vr * h0;
                    v0[x].g += vg * h0;
                    v0[x].b += vb * h0;
                    cv0[x] += vc * h0;
                }
                if (v1) {
                    v1[x].r += vr * h1;
                    v1[x].g += vg * h1;
                    v1[x].b += vb * h1;
                    cv1[x] += vc * h1;
                }
            }
        } else {
            for (int x = from; x < to; ++x) {
                const Footprint *c = &cols[x];
                int first = c->first, limit = c->limit;
                const Byte *p = src + first;
                double vg = 0, vc = 0;
                if (c->left) {
                    int g = p[-1];
                    if (g < lo0 || g > hi0) {
                        vg += g * c->left;
                        vc += c->left;
                    }
                }
                int n = limit - first;
                if (n > 0) {
                    uint32_t sg = 0, sc = 0;
                    for (int k = 0; k < n; ++k) {
                        int g = p[k];
                        if (g < lo0 || g > hi0) {
                            sg += (uint32_t)g;
                            ++sc;
                        }
                    }
                    vg += sg * sx;
                    vc += sc * sx;
                    p += n;
                }
                if (c->right) {
                    int g = p[0];
                    if (g < lo0 || g > hi0) {
                        vg += g * c->right;
                        vc += c->right;
                    }
                }
                if (v0) {
                    v0[x].r += vg * h0;
                    cv0[x] += vc * h0;
                }
                if (v1) {
                    v1[x].r += vg * h1;
                    cv1[x] += vc * h1;
                }
            }
        }
    }
    return true;
}

static bool process_general_row(Image *s, const Byte *raw_row)
{
    if (s->row >= s->height) return false;
    const Byte *unfilt = NULL;
    if (s->pred == 1) {
        unfilt = raw_row;
    } else if (s->pred >= 10) {
        int kind = raw_row[0];
        if (kind > 4) return false;
        memcpy(s->cur_buf, raw_row + 1, s->row_bytes);
        int bpp = (s->raw_comps * s->bpc + 7) / 8;
        if (bpp < 1) bpp = 1;
        if (!predict_row(s->cur_buf, s->row ? s->prev : NULL, s->row_bytes, bpp, kind)) return false;
        Byte *tmp = s->prev_buf;
        s->prev_buf = s->cur_buf;
        s->cur_buf = tmp;
        s->prev = s->prev_buf;
        unfilt = s->prev;
    } else if (s->pred == 2) {
        if (s->mode == SM_U16) {
            if (s->comps == 1) tiff16_gray_unfilter(raw_row, s->u16_buf, s->width);
            else tiff16_rgb_unfilter(raw_row, s->u16_buf, s->width);
            if (!reduce_row_u16(s, s->row, s->u16_buf)) return false;
            ++s->row;
            return true;
        } else if (s->bpc == 8) {
            tiff8_unfilter(raw_row, s->cur_buf, s->width, s->raw_comps);
            unfilt = s->cur_buf;
        } else {
            unsigned mult = (s->mode == SM_INDEXED) ? 1u : (255u / ((1u << s->bpc) - 1u));
            tiff_sub8_unfilter_unpack(raw_row, s->unpack_buf, s->width, s->raw_comps, s->bpc, mult);
            bool ok = (s->mode == SM_INDEXED) ? reduce_row_indexed(s, s->row, s->unpack_buf)
                                              : reduce_row_none(s, s->row, s->unpack_buf, true);
            if (!ok) return false;
            ++s->row;
            return true;
        }
    } else {
        return false;
    }

    bool ok = false;
    switch (s->mode) {
    case SM_INDEXED:
        if (s->bpc == 8) {
            ok = reduce_row_indexed(s, s->row, unfilt);
        } else {
            unpack_sub8_row(unfilt, s->unpack_buf, s->width, s->bpc, 1u);
            ok = reduce_row_indexed(s, s->row, s->unpack_buf);
        }
        break;
    case SM_U16:
        bswap16_row(unfilt, s->u16_buf, s->width * s->comps);
        ok = reduce_row_u16(s, s->row, s->u16_buf);
        break;
    case SM_SUB8: {
        unsigned mult = 255u / ((1u << s->bpc) - 1u);
        unpack_sub8_row(unfilt, s->unpack_buf, s->width * s->comps, s->bpc, mult);
        ok = reduce_row_none(s, s->row, s->unpack_buf, true);
        break;
    }
    case SM_CONVERT_8:
        if (s->is_cmyk) {
            codec_cmyk_row_u8(s->extra->press, unfilt, s->unpack_buf, s->width,
                              s->extra->has_cmyk_lut ? s->extra->cmyk_lut : NULL);
            ok = reduce_row_none(s, s->row, s->unpack_buf, true);
        } else if (s->icc) {
            memcpy(s->unpack_buf, unfilt, s->row_bytes);
            codec_icc_apply_u8_inplace(s->icc, s->unpack_buf, s->width);
            ok = reduce_row_none(s, s->row, s->unpack_buf, true);
        } else {
            ok = reduce_row_none(s, s->row, unfilt, true);
        }
        break;
    case SM_CKEY_8: ok = reduce_row_ckey8(s, s->row, unfilt); break;
    default: return false;
    }
    if (ok) ++s->row;
    return ok;
}

static bool receive_general(Image *s, Bytes b)
{
    if (s->used && b.len) {
        size_t n = s->bytes - s->used;
        if (n > b.len) n = b.len;
        memcpy(s->carry + s->used, b.data, n);
        s->used += n;
        b.data += n;
        b.len -= n;
        if (s->used == s->bytes) {
            if (!process_general_row(s, s->carry)) return false;
            s->used = 0;
        }
    }
    size_t full = b.len / s->bytes;
    if (full) {
        if ((size_t)(s->height - s->row) < full) return false;
        for (size_t r = 0; r < full; ++r) {
            if (!process_general_row(s, b.data + r * s->bytes)) return false;
        }
        size_t consumed = full * s->bytes;
        b.data += consumed;
        b.len -= consumed;
    }
    if (b.len) {
        if (s->row >= s->height) return false;
        memcpy(s->carry, b.data, b.len);
        s->used = b.len;
    }
    return true;
}

static bool receive(void *ctx, Bytes b)
{
    Image *s = ctx;
    if (s->mode != SM_RGB8) return receive_general(s, b);
    const Byte *chunk_start = b.data;
    const Byte *chunk_end = b.data + b.len;
    if (s->used && b.len) {
        size_t n = s->bytes - s->used;
        if (n > b.len) n = b.len;
        memcpy(s->carry + s->used, b.data, n);
        s->used += n;
        b.data += n;
        b.len -= n;
        if (s->used == s->bytes) {
            bool need = s->filter && (s->row + 1 < s->height) && (b.len == 0 || b.data[0] >= 2);
            if (!process_single_row(s, s->carry, need)) return false;
            s->used = 0;
        }
    }
    size_t full = b.len / s->bytes;
    if (full) {
        if ((size_t)(s->height - s->row) < full) return false;
        int n = (int)full;
        size_t consumed = full * s->bytes;
        bool tail_need = s->filter && (s->row + n < s->height) && (b.len == consumed || b.data[consumed] >= 2);
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
        if (s->filter && s->comps == 3 && s->strip_buf[0][0] && n >= 4) {
            if (!process_chunk_multi(s, b.data, n, tail_need, true)) return false;
        } else
#endif
        {
            for (int r = 0; r < n; ++r) {
                bool need = s->filter && ((r + 1 < n) ? (b.data[(size_t)(r + 1) * s->bytes] >= 2) : tail_need);
                if (!process_single_row(s, b.data + (size_t)r * s->bytes, need)) return false;
            }
        }
        b.data += consumed;
        b.len -= consumed;
    }
    if (b.len) {
        if (s->row >= s->height) return false;
        memcpy(s->carry, b.data, b.len);
        s->used = b.len;
    }
    if (s->filter && s->row < s->height && s->prev >= chunk_start && s->prev < chunk_end) {
        memcpy(s->prev_buf, s->prev, s->row_bytes);
        s->prev = s->prev_buf;
    }
    return true;
}

// Helper for JPEG parallel streaming reduction (usable in both SIMD and scalar builds).
static int jpeg_row_min_y(const Image *s, int r)
{
    double r0 = s->top + s->sy * r;
    double r1 = s->top + s->sy * (r + 1);
    double top = fmax(r0, s->bounds.y0);
    double bot = fmin(r1, s->bounds.y1);
    if (bot <= top) return -1;
    return (int)floor(top);
}

static void merge_single_band(Image *s, Band *src_b, int y)
{
    if (!src_b->active) return;
    size_t cn = (size_t)(s->to - s->from);
    advance_ring(s, y);
    Band *dst_b = &s->ring[y % s->ring_count];
    if (!dst_b->active) {
        dst_b->active = true;
        memcpy(dst_b->mid + s->from, src_b->mid + s->from, cn * sizeof *dst_b->mid);
        memcpy(dst_b->left + s->from, src_b->left + s->from, cn * sizeof *dst_b->left);
        memcpy(dst_b->right + s->from, src_b->right + s->from, cn * sizeof *dst_b->right);
        memcpy(dst_b->vert + s->from, src_b->vert + s->from, cn * sizeof *dst_b->vert);
    } else {
        for (int x = s->from; x < s->to; ++x) {
            dst_b->mid[x].r += src_b->mid[x].r;
            dst_b->mid[x].g += src_b->mid[x].g;
            dst_b->mid[x].b += src_b->mid[x].b;
            dst_b->left[x].r += src_b->left[x].r;
            dst_b->left[x].g += src_b->left[x].g;
            dst_b->left[x].b += src_b->left[x].b;
            dst_b->right[x].r += src_b->right[x].r;
            dst_b->right[x].g += src_b->right[x].g;
            dst_b->right[x].b += src_b->right[x].b;
            dst_b->vert[x].r += src_b->vert[x].r;
            dst_b->vert[x].g += src_b->vert[x].g;
            dst_b->vert[x].b += src_b->vert[x].b;
        }
    }
    memset(src_b->mid + s->from, 0, cn * sizeof *src_b->mid);
    memset(src_b->left + s->from, 0, cn * sizeof *src_b->left);
    memset(src_b->right + s->from, 0, cn * sizeof *src_b->right);
    memset(src_b->vert + s->from, 0, cn * sizeof *src_b->vert);
    src_b->active = false;
}

static bool jpeg_alloc_band(Band *b, int cols)
{
    *b = (Band){0};
    b->vert = mem_zero(cols, sizeof(Color));
    b->mid = mem_zero(cols, sizeof(Sum64));
    b->left = mem_zero(cols, sizeof(Sum64));
    b->right = mem_zero(cols, sizeof(Sum64));
    if (!b->vert || !b->mid || !b->left || !b->right) {
        mem_free(b->vert);
        mem_free(b->mid);
        mem_free(b->left);
        mem_free(b->right);
        *b = (Band){0};
        return false;
    }
    return true;
}

static void jpeg_free_band(Band *b)
{
    mem_free(b->vert);
    mem_free(b->mid);
    mem_free(b->left);
    mem_free(b->right);
    *b = (Band){0};
}

enum { JPEG_PAR_SLOTS = CODEC_JPEG_MAX_SLOTS, JPEG_SLOT_RING = 2 };

typedef struct {
    Image sub;
    Band ring[JPEG_SLOT_RING];
    Band head_band;
    int head_y;
    bool head_saved;
} JpegParSlot;

typedef struct {
    Image *s;
    JpegParSlot slots[JPEG_PAR_SLOTS];
    int nslots;
} JpegParCtx;

static inline Byte *jpeg_strip_prepare_row(const Image *s, Byte *rows, int i)
{
    size_t in_stride = (size_t)s->width * (size_t)s->raw_comps;
    Byte *row = rows + (size_t)i * in_stride;
    int vis_w = s->vis_x1 - s->vis_x0;
    if (vis_w > 0) {
        if (s->is_cmyk) {
            codec_cmyk_row_u8(s->extra->press, row + (size_t)s->vis_x0 * 4, row + (size_t)s->vis_x0 * 3, vis_w,
                              s->extra->has_cmyk_lut ? s->extra->cmyk_lut : NULL);
        } else if (s->icc) {
            codec_icc_apply_u8_inplace(s->icc, row + (size_t)s->vis_x0 * (size_t)s->comps, vis_w);
        }
    }
    return row;
}

static bool jpeg_seq_strip(void *ctx, int slot_id, int y0, int nrows, Byte *rows)
{
    (void)slot_id;
    Image *s = ctx;
    for (int i = 0; i < nrows; ++i) {
        Byte *row = jpeg_strip_prepare_row(s, rows, i);
        if (!reduce_row_none(s, y0 + i, row, true)) return false;
    }
    s->row += nrows;
    return true;
}

static bool jpeg_par_strip(void *ctx, int slot_id, int y0, int nrows, Byte *rows)
{
    JpegParCtx *pc = ctx;
    JpegParSlot *sl = &pc->slots[slot_id];
    Image *sub = &sl->sub;
    size_t cn = (size_t)(sub->to - sub->from);
    for (int i = 0; i < nrows; ++i) {
        int r = y0 + i;
        int my = jpeg_row_min_y(sub, r);
        if (my >= 0) {
            if (sl->head_y < 0) {
                sl->head_y = my;
                sub->ring_base = my;
            }
            while (sub->ring_base < my) {
                if (sub->ring_base == sl->head_y) {
                    Band *hb = &sub->ring[sl->head_y % JPEG_SLOT_RING];
                    if (hb->active) {
                        sl->head_band.active = true;
                        memcpy(sl->head_band.mid + sub->from, hb->mid + sub->from, cn * sizeof *hb->mid);
                        memcpy(sl->head_band.left + sub->from, hb->left + sub->from, cn * sizeof *hb->left);
                        memcpy(sl->head_band.right + sub->from, hb->right + sub->from, cn * sizeof *hb->right);
                        memcpy(sl->head_band.vert + sub->from, hb->vert + sub->from, cn * sizeof *hb->vert);
                        memset(hb->mid + sub->from, 0, cn * sizeof *hb->mid);
                        memset(hb->left + sub->from, 0, cn * sizeof *hb->left);
                        memset(hb->right + sub->from, 0, cn * sizeof *hb->right);
                        memset(hb->vert + sub->from, 0, cn * sizeof *hb->vert);
                        hb->active = false;
                        sl->head_saved = true;
                    }
                } else {
                    flush_band(sub, sub->ring_base);
                }
                ++sub->ring_base;
            }
        }
        Byte *row = jpeg_strip_prepare_row(sub, rows, i);
        if (!reduce_row_none(sub, r, row, false)) return false;
    }
    return true;
}

static bool jpeg_par_merge(void *ctx, int slot_id, int y0, int nrows)
{
    (void)y0;
    JpegParCtx *pc = ctx;
    Image *s = pc->s;
    JpegParSlot *sl = &pc->slots[slot_id];
    if (sl->sub.flushed_any) s->flushed_any = true;
    if (sl->head_y >= 0) {
        if (sl->head_saved) merge_single_band(s, &sl->head_band, sl->head_y);
        for (int k = 0; k < JPEG_SLOT_RING; ++k) {
            int y = sl->sub.ring_base + k;
            merge_single_band(s, &sl->sub.ring[y % JPEG_SLOT_RING], y);
        }
        sl->head_y = -1;
        sl->head_saved = false;
        sl->sub.ring_base = -1;
    }
    s->row += nrows;
    return true;
}

// =========================================================================
// Vertical-first SIMD box-filter reduction for streaming JPEGs (AVX2 + NEON)
// Accumulates full-width source rows vertically in contiguous u16/f32 vectors
// and performs horizontal footprint reduction only once per output row.
// =========================================================================

typedef struct {
    uint16_t *sum;
    float *edge;
    bool active, has_sum, has_edge;
} VBand;

static inline Byte channel255_f(float v) { return (Byte)(v <= 0.0f ? 0 : v < 255.0f ? v + 0.5f : 255); }

static void vband_add_u8_to_u16(uint16_t *restrict dst, const Byte *restrict src, size_t n)
{
    size_t i = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    for (; i + 16 <= n; i += 16) {
        __m256i s = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + i)));
        __m256i d = _mm256_loadu_si256((const __m256i *)(dst + i));
        _mm256_storeu_si256((__m256i *)(dst + i), _mm256_add_epi16(d, s));
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    for (; i + 16 <= n; i += 16) {
        uint8x16_t s = vld1q_u8(src + i);
        vst1q_u16(dst + i, vaddw_u8(vld1q_u16(dst + i), vget_low_u8(s)));
        vst1q_u16(dst + i + 8, vaddw_u8(vld1q_u16(dst + i + 8), vget_high_u8(s)));
    }
#endif
    for (; i < n; ++i) dst[i] = (uint16_t)(dst[i] + src[i]);
}

static void vband_madd_u8_to_f32(float *restrict dst, const Byte *restrict src, float w, size_t n)
{
    size_t i = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    __m256 vw = _mm256_set1_ps(w);
    for (; i + 8 <= n; i += 8) {
        __m256 s = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(src + i))));
        __m256 d = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(d, _mm256_mul_ps(s, vw)));
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    for (; i + 8 <= n; i += 8) {
        uint16x8_t u16 = vmovl_u8(vld1_u8(src + i));
        float32x4_t lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
        float32x4_t hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));
        vst1q_f32(dst + i, vmlaq_n_f32(vld1q_f32(dst + i), lo, w));
        vst1q_f32(dst + i + 4, vmlaq_n_f32(vld1q_f32(dst + i + 4), hi, w));
    }
#endif
    for (; i < n; ++i) dst[i] += (float)src[i] * w;
}

static void vband_combine_f32(float *restrict edge, const uint16_t *restrict sum, float sy, bool has_edge, size_t n)
{
    size_t i = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    __m256 vsy = _mm256_set1_ps(sy);
    if (has_edge) {
        for (; i + 8 <= n; i += 8) {
            __m256 s = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(sum + i))));
            _mm256_storeu_ps(edge + i, _mm256_add_ps(_mm256_loadu_ps(edge + i), _mm256_mul_ps(s, vsy)));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            __m256 s = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(sum + i))));
            _mm256_storeu_ps(edge + i, _mm256_mul_ps(s, vsy));
        }
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    if (has_edge) {
        for (; i + 8 <= n; i += 8) {
            uint16x8_t u16 = vld1q_u16(sum + i);
            float32x4_t lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
            float32x4_t hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));
            vst1q_f32(edge + i, vmlaq_n_f32(vld1q_f32(edge + i), lo, sy));
            vst1q_f32(edge + i + 4, vmlaq_n_f32(vld1q_f32(edge + i + 4), hi, sy));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            uint16x8_t u16 = vld1q_u16(sum + i);
            float32x4_t lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
            float32x4_t hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));
            vst1q_f32(edge + i, vmulq_n_f32(lo, sy));
            vst1q_f32(edge + i + 4, vmulq_n_f32(hi, sy));
        }
    }
#endif
    if (has_edge) {
        for (; i < n; ++i) edge[i] += (float)sum[i] * sy;
    } else {
        for (; i < n; ++i) edge[i] = (float)sum[i] * sy;
    }
}

static void vband_add_u16(uint16_t *restrict dst, const uint16_t *restrict src, size_t n)
{
    size_t i = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    for (; i + 16 <= n; i += 16) {
        __m256i d = _mm256_loadu_si256((const __m256i *)(dst + i));
        __m256i s = _mm256_loadu_si256((const __m256i *)(src + i));
        _mm256_storeu_si256((__m256i *)(dst + i), _mm256_add_epi16(d, s));
    }
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    for (; i + 8 <= n; i += 8) vst1q_u16(dst + i, vaddq_u16(vld1q_u16(dst + i), vld1q_u16(src + i)));
#endif
    for (; i < n; ++i) dst[i] = (uint16_t)(dst[i] + src[i]);
}

static void vband_add_f32(float *restrict dst, const float *restrict src, size_t n)
{
    size_t i = 0;
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
#endif
    for (; i < n; ++i) dst[i] += src[i];
}

static bool vband_alloc(VBand *vb, size_t n)
{
    *vb = (VBand){0};
    vb->sum = mem_zero(n, sizeof(uint16_t));
    vb->edge = mem_zero(n, sizeof(float));
    if (!vb->sum || !vb->edge) {
        mem_free(vb->sum);
        mem_free(vb->edge);
        *vb = (VBand){0};
        return false;
    }
    return true;
}

static void vband_free(VBand *vb)
{
    mem_free(vb->sum);
    mem_free(vb->edge);
    *vb = (VBand){0};
}

static void vband_flush(Image *s, VBand *vb, int y)
{
    if (!vb->active) return;
    size_t b0 = (size_t)s->vis_x0 * (size_t)s->comps;
    size_t bn = (size_t)(s->vis_x1 - s->vis_x0) * (size_t)s->comps;
    int rows = s->rows_count, cols = s->cols_count;
    if (y >= 0 && y < rows && bn > 0) {
        s->flushed_any = true;
        if (vb->has_sum) vband_combine_f32(vb->edge + b0, vb->sum + b0, (float)s->sy, vb->has_edge, bn);
        const float *ef = vb->edge;
        double area = fmax(0, fmin(y + 1, s->bounds.y1) - fmax(y, s->bounds.y0));
        int j = s->flip_y ? rows - 1 - y : y;
        float sx = (float)s->sx;
        int i0 = s->flip_x ? cols - 1 - s->from : s->from;
        size_t at0 = s->transpose ? (size_t)i0 * rows + j : (size_t)j * cols + i0;
        ptrdiff_t pstep = (s->transpose ? (ptrdiff_t)rows : 1) * (s->flip_x ? -3 : 3);
        Byte *p = s->im->data + at0 * 3;
        const Footprint *c_arr = s->cols;
        bool fast_opaque = (area == 1.0 && !s->invert[0] && !s->invert[1] && !s->invert[2] && !s->custom_decode);

        if (s->comps == 3 && fast_opaque) {
            for (int x = s->from; x < s->to; ++x, p += pstep) {
                const Footprint *c = &c_arr[x];
                const float *q = ef + (size_t)c->first * 3;
                float vr = 0.0f, vg = 0.0f, vbv = 0.0f;
                if (c->left) {
                    float cl = (float)c->left;
                    vr += q[-3] * cl;
                    vg += q[-2] * cl;
                    vbv += q[-1] * cl;
                }
                int cnt = c->limit - c->first;
                if (cnt > 0) {
                    float sr = q[0], sg = q[1], sb = q[2];
                    q += 3;
                    for (int k = 1; k < cnt; ++k, q += 3) {
                        sr += q[0];
                        sg += q[1];
                        sb += q[2];
                    }
                    vr += sr * sx;
                    vg += sg * sx;
                    vbv += sb * sx;
                }
                if (c->right) {
                    float cr = (float)c->right;
                    vr += q[0] * cr;
                    vg += q[1] * cr;
                    vbv += q[2] * cr;
                }
                if (c->area == 1.0) {
                    p[0] = channel255_f(vr);
                    p[1] = channel255_f(vg);
                    p[2] = channel255_f(vbv);
                } else {
                    float a = (float)(1.0 - c->area);
                    p[0] = channel255_f(vr + a * (float)p[0]);
                    p[1] = channel255_f(vg + a * (float)p[1]);
                    p[2] = channel255_f(vbv + a * (float)p[2]);
                }
            }
        } else if (s->comps == 3) {
            for (int x = s->from; x < s->to; ++x, p += pstep) {
                const Footprint *c = &c_arr[x];
                const float *q = ef + (size_t)c->first * 3;
                float vr = 0.0f, vg = 0.0f, vbv = 0.0f;
                if (c->left) {
                    float cl = (float)c->left;
                    vr += q[-3] * cl;
                    vg += q[-2] * cl;
                    vbv += q[-1] * cl;
                }
                int cnt = c->limit - c->first;
                if (cnt > 0) {
                    float sr = q[0], sg = q[1], sb = q[2];
                    q += 3;
                    for (int k = 1; k < cnt; ++k, q += 3) {
                        sr += q[0];
                        sg += q[1];
                        sb += q[2];
                    }
                    vr += sr * sx;
                    vg += sg * sx;
                    vbv += sb * sx;
                }
                if (c->right) {
                    float cr = (float)c->right;
                    vr += q[0] * cr;
                    vg += q[1] * cr;
                    vbv += q[2] * cr;
                }
                float weight = (float)(area * c->area);
                float a = 1.0f - weight;
                if (s->custom_decode) {
                    vr = 255.0f * (float)s->dec_lo[0] * weight + (float)s->dec_span[0] * vr;
                    vg = 255.0f * (float)s->dec_lo[1] * weight + (float)s->dec_span[1] * vg;
                    vbv = 255.0f * (float)s->dec_lo[2] * weight + (float)s->dec_span[2] * vbv;
                } else {
                    if (s->invert[0]) vr = 255.0f * weight - vr;
                    if (s->invert[1]) vg = 255.0f * weight - vg;
                    if (s->invert[2]) vbv = 255.0f * weight - vbv;
                }
                if (a == 0.0f) {
                    p[0] = channel255_f(vr);
                    p[1] = channel255_f(vg);
                    p[2] = channel255_f(vbv);
                } else {
                    p[0] = channel255_f(vr + a * (float)p[0]);
                    p[1] = channel255_f(vg + a * (float)p[1]);
                    p[2] = channel255_f(vbv + a * (float)p[2]);
                }
            }
        } else {
            for (int x = s->from; x < s->to; ++x, p += pstep) {
                const Footprint *c = &c_arr[x];
                const float *q = ef + c->first;
                float vg = 0.0f;
                if (c->left) vg += q[-1] * (float)c->left;
                int cnt = c->limit - c->first;
                if (cnt > 0) {
                    float sg = q[0];
                    for (int k = 1; k < cnt; ++k) sg += q[k];
                    vg += sg * sx;
                    q += cnt;
                }
                if (c->right) vg += q[0] * (float)c->right;
                float weight = (float)(area * c->area);
                float a = 1.0f - weight;
                if (s->custom_decode) vg = 255.0f * (float)s->dec_lo[0] * weight + (float)s->dec_span[0] * vg;
                else if (s->invert[0]) vg = 255.0f * weight - vg;
                if (a == 0.0f) {
                    Byte v = channel255_f(vg);
                    p[0] = v;
                    p[1] = v;
                    p[2] = v;
                } else {
                    p[0] = channel255_f(vg + a * (float)p[0]);
                    p[1] = channel255_f(vg + a * (float)p[1]);
                    p[2] = channel255_f(vg + a * (float)p[2]);
                }
            }
        }
    }
    if (vb->has_sum && bn > 0) memset(vb->sum + b0, 0, bn * sizeof(uint16_t));
    if ((vb->has_edge || vb->has_sum) && bn > 0) memset(vb->edge + b0, 0, bn * sizeof(float));
    vb->active = vb->has_sum = vb->has_edge = false;
}

static void vband_add_row(Image *s, VBand ring[2], int *ring_base, bool may_advance, int r, const Byte *src)
{
    double r0 = s->top + s->sy * r;
    double r1 = s->top + s->sy * (r + 1);
    double top = fmax(r0, s->bounds.y0);
    double bot = fmin(r1, s->bounds.y1);
    if (bot <= top) return;
    size_t b0 = (size_t)s->vis_x0 * (size_t)s->comps;
    size_t bn = (size_t)(s->vis_x1 - s->vis_x0) * (size_t)s->comps;
    if (bn == 0) return;
    int y = (int)floor(top);
    if (may_advance) {
        while (*ring_base < y) {
            vband_flush(s, &ring[*ring_base & 1], *ring_base);
            ++(*ring_base);
        }
    }
    bool complete = (r0 >= s->bounds.y0) && (r1 <= s->bounds.y1) && (r1 <= y + 1);
    if (complete) {
        VBand *vb = &ring[y & 1];
        vb->active = true;
        vb->has_sum = true;
        vband_add_u8_to_u16(vb->sum + b0, src + b0, bn);
    } else {
        double split = fmin(y + 1, bot);
        double h0 = split - top, h1 = bot - split;
        if (h0 > 0 && y >= 0 && y < s->rows_count) {
            VBand *vb0 = &ring[y & 1];
            vb0->active = true;
            vb0->has_edge = true;
            vband_madd_u8_to_f32(vb0->edge + b0, src + b0, (float)h0, bn);
        }
        if (h1 > 0 && y + 1 >= 0 && y + 1 < s->rows_count) {
            VBand *vb1 = &ring[(y + 1) & 1];
            vb1->active = true;
            vb1->has_edge = true;
            vband_madd_u8_to_f32(vb1->edge + b0, src + b0, (float)h1, bn);
        }
    }
}

static void vband_merge_into(Image *s, VBand main_ring[2], int *main_base, VBand *src_b, int y)
{
    if (!src_b->active) return;
    size_t b0 = (size_t)s->vis_x0 * (size_t)s->comps;
    size_t bn = (size_t)(s->vis_x1 - s->vis_x0) * (size_t)s->comps;
    while (*main_base < y) {
        vband_flush(s, &main_ring[*main_base & 1], *main_base);
        ++(*main_base);
    }
    VBand *dst_b = &main_ring[y & 1];
    if (!dst_b->active) {
        VBand tmp = *dst_b;
        *dst_b = *src_b;
        *src_b = tmp;
    } else {
        if (src_b->has_sum) {
            if (!dst_b->has_sum) {
                uint16_t *t = dst_b->sum;
                dst_b->sum = src_b->sum;
                src_b->sum = t;
                dst_b->has_sum = true;
            } else if (bn > 0) {
                vband_add_u16(dst_b->sum + b0, src_b->sum + b0, bn);
                memset(src_b->sum + b0, 0, bn * sizeof(uint16_t));
            }
        }
        if (src_b->has_edge) {
            if (!dst_b->has_edge) {
                float *t = dst_b->edge;
                dst_b->edge = src_b->edge;
                src_b->edge = t;
                dst_b->has_edge = true;
            } else if (bn > 0) {
                vband_add_f32(dst_b->edge + b0, src_b->edge + b0, bn);
                memset(src_b->edge + b0, 0, bn * sizeof(float));
            }
        }
        src_b->active = src_b->has_sum = src_b->has_edge = false;
    }
}

typedef struct {
    Image *s;
    VBand ring[2];
    int ring_base;
} JpegVSeqCtx;

static bool jpeg_vseq_strip(void *ctx, int slot_id, int y0, int nrows, Byte *rows)
{
    (void)slot_id;
    JpegVSeqCtx *vc = ctx;
    Image *s = vc->s;
    for (int i = 0; i < nrows; ++i) {
        int r = y0 + i;
        if (r >= s->height) return false;
        Byte *row = jpeg_strip_prepare_row(s, rows, i);
        vband_add_row(s, vc->ring, &vc->ring_base, true, r, row);
    }
    s->row += nrows;
    return true;
}

typedef struct {
    Image sub;
    VBand ring[2];
    VBand head_band;
    int ring_base, head_y;
    bool head_saved;
} JpegVParSlot;

typedef struct {
    Image *s;
    VBand main_ring[2];
    int main_base;
    JpegVParSlot slots[JPEG_PAR_SLOTS];
    int nslots;
} JpegVParCtx;

static bool jpeg_vpar_strip(void *ctx, int slot_id, int y0, int nrows, Byte *rows)
{
    JpegVParCtx *pc = ctx;
    JpegVParSlot *sl = &pc->slots[slot_id];
    Image *sub = &sl->sub;
    for (int i = 0; i < nrows; ++i) {
        int r = y0 + i;
        if (r >= sub->height) return false;
        int my = jpeg_row_min_y(sub, r);
        if (my >= 0) {
            if (sl->head_y < 0) {
                sl->head_y = my;
                sl->ring_base = my;
            }
            while (sl->ring_base < my) {
                if (sl->ring_base == sl->head_y) {
                    VBand *hb = &sl->ring[sl->head_y & 1];
                    if (hb->active) {
                        VBand tmp = sl->head_band;
                        sl->head_band = *hb;
                        *hb = tmp;
                        sl->head_saved = true;
                    }
                } else {
                    vband_flush(sub, &sl->ring[sl->ring_base & 1], sl->ring_base);
                }
                ++sl->ring_base;
            }
        }
        Byte *row = jpeg_strip_prepare_row(sub, rows, i);
        vband_add_row(sub, sl->ring, &sl->ring_base, false, r, row);
    }
    return true;
}

static bool jpeg_vpar_merge(void *ctx, int slot_id, int y0, int nrows)
{
    (void)y0;
    JpegVParCtx *pc = ctx;
    Image *s = pc->s;
    JpegVParSlot *sl = &pc->slots[slot_id];
    if (sl->sub.flushed_any) s->flushed_any = true;
    if (sl->head_y >= 0) {
        if (sl->head_saved) vband_merge_into(s, pc->main_ring, &pc->main_base, &sl->head_band, sl->head_y);
        for (int k = 0; k < 2; ++k) {
            int y = sl->ring_base + k;
            vband_merge_into(s, pc->main_ring, &pc->main_base, &sl->ring[y & 1], y);
        }
        sl->head_y = -1;
        sl->head_saved = false;
        sl->ring_base = -1;
    }
    s->row += nrows;
    return true;
}

// Stream a JPEG (raw DCTDecode or Flate-wrapped DCTDecode) directly into the
// exact integer box-filter reducer with scaled block-average IDCT and clipping.
static bool jpeg_rows(Image *s, Bytes data, int color_transform, Pool *pool)
{
    if (data.len < 4 || data.data[0] != 255 || data.data[1] != 216 ||
        (uint64_t)s->jpeg_orig_w * (uint64_t)s->jpeg_orig_h > (1ULL << 30))
        return false;

    JpegStreamOpts opts = {.scale_div = s->jpeg_scale,
                           .clip_x0 = s->vis_x0,
                           .clip_x1 = s->vis_x1,
                           .clip_y0 = s->vis_y0,
                           .clip_y1 = s->vis_y1,
                           .begun = &s->flushed_any};

    int nt = pool ? pool_threads(pool) : 1;
    bool use_par = nt >= 2 && codec_jpeg_large(data.len, s->width, s->height, s->raw_comps) && s->cols_count <= 4096;

    // Vertical-first SIMD reduction: exact u16 vertical sum + f32 boundary rows.
    // sy >= 0.005 guarantees <= 200 complete source rows per band (200 * 255 <= 65535).
    if (s->row_bytes <= 65536 && s->sy >= 0.005) {
        if (!use_par) {
            JpegVSeqCtx vc = {.s = s, .ring_base = s->ring_base};
            bool ok = vband_alloc(&vc.ring[0], s->row_bytes) && vband_alloc(&vc.ring[1], s->row_bytes);
            if (ok) {
                ok = codec_decode_jpeg_stream(data, s->jpeg_orig_w, s->jpeg_orig_h, s->raw_comps, color_transform,
                                              &opts, jpeg_vseq_strip, NULL, 1, &vc, pool);
                if (ok) {
                    vband_flush(s, &vc.ring[vc.ring_base & 1], vc.ring_base);
                    vband_flush(s, &vc.ring[(vc.ring_base + 1) & 1], vc.ring_base + 1);
                }
            }
            vband_free(&vc.ring[0]);
            vband_free(&vc.ring[1]);
            return ok;
        }
        JpegVParCtx *pc = mem_zero(1, sizeof *pc);
        if (!pc) return false;
        pc->s = s;
        pc->main_base = s->ring_base;
        pc->nslots = nt + 1;
        if (pc->nslots < 2) pc->nslots = 2;
        if (pc->nslots > JPEG_PAR_SLOTS) pc->nslots = JPEG_PAR_SLOTS;
        bool ok = vband_alloc(&pc->main_ring[0], s->row_bytes) && vband_alloc(&pc->main_ring[1], s->row_bytes);
        for (int i = 0; ok && i < pc->nslots; ++i) {
            JpegVParSlot *sl = &pc->slots[i];
            sl->sub = *s;
            sl->ring_base = -1;
            sl->head_y = -1;
            ok = vband_alloc(&sl->head_band, s->row_bytes) && vband_alloc(&sl->ring[0], s->row_bytes) &&
                 vband_alloc(&sl->ring[1], s->row_bytes);
        }
        if (ok) {
            ok = codec_decode_jpeg_stream(data, s->jpeg_orig_w, s->jpeg_orig_h, s->raw_comps, color_transform, &opts,
                                          jpeg_vpar_strip, jpeg_vpar_merge, pc->nslots, pc, pool);
            if (ok) {
                vband_flush(s, &pc->main_ring[pc->main_base & 1], pc->main_base);
                vband_flush(s, &pc->main_ring[(pc->main_base + 1) & 1], pc->main_base + 1);
            }
        }
        vband_free(&pc->main_ring[0]);
        vband_free(&pc->main_ring[1]);
        for (int i = 0; i < pc->nslots; ++i) {
            vband_free(&pc->slots[i].head_band);
            vband_free(&pc->slots[i].ring[0]);
            vband_free(&pc->slots[i].ring[1]);
        }
        mem_free(pc);
        return ok;
    }

    if (!use_par)
        return codec_decode_jpeg_stream(data, s->jpeg_orig_w, s->jpeg_orig_h, s->raw_comps, color_transform, &opts,
                                        jpeg_seq_strip, NULL, 1, s, pool);

    JpegParCtx *pc = mem_zero(1, sizeof *pc);
    if (!pc) return false;
    pc->s = s;
    pc->nslots = nt + 1;
    if (pc->nslots < 2) pc->nslots = 2;
    if (pc->nslots > JPEG_PAR_SLOTS) pc->nslots = JPEG_PAR_SLOTS;
    bool ok = true;
    for (int i = 0; ok && i < pc->nslots; ++i) {
        JpegParSlot *sl = &pc->slots[i];
        sl->sub = *s;
        sl->sub.ring = sl->ring;
        sl->sub.ring_count = JPEG_SLOT_RING;
        sl->sub.ring_base = -1;
        sl->head_y = -1;
        sl->sub.horizontal = NULL;
        ok = jpeg_alloc_band(&sl->head_band, s->cols_count);
        for (int k = 0; ok && k < JPEG_SLOT_RING; ++k) ok = jpeg_alloc_band(&sl->ring[k], s->cols_count);
    }
    if (ok) {
        ok = codec_decode_jpeg_stream(data, s->jpeg_orig_w, s->jpeg_orig_h, s->raw_comps, color_transform, &opts,
                                      jpeg_par_strip, jpeg_par_merge, pc->nslots, pc, pool);
    }
    for (int i = 0; i < pc->nslots; ++i) {
        JpegParSlot *sl = &pc->slots[i];
        jpeg_free_band(&sl->head_band);
        for (int k = 0; k < JPEG_SLOT_RING; ++k) jpeg_free_band(&sl->ring[k]);
    }
    mem_free(pc);
    return ok;
}

#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
static bool piece_job(void *ctx, int index, int slot)
{
    (void)index;
    (void)slot;
    AsyncSlot *sl = ctx;
    const bool ok = process_piece(&sl->sub, &sl->rows, sl->mid_count, sl->tail_need, sl->sub.kept != NULL);
    sl->mid_y0 = sl->sub.ring_base;  // the rows of the page before it are painted
    return ok;
}

static void extend_piece(AsyncSlot *sl, const Byte *at, int count)
{
    int k = 0;
    if (count <= 0) return;
    while (sl->rows.count[k]) ++k;
    sl->rows.at[k] = at;
    sl->rows.count[k] = count;
    sl->mid_count += count;
}

// Hand a piece to a worker. If it has more rows of the page than there are sums, the worker
// paints them itself. Only the first and the last ones also belong to other pieces.
static bool close_piece(Image *s, AsyncState *as, FlateFlow *flow, AsyncSlot *sl, bool tail_need)
{
    int y0 = -1, y1 = -1;
    rows_y_span(s, sl->first, sl->first + sl->mid_count, &y0, &y1);
    const bool many = y0 >= 0 && y1 - y0 >= ASYNC_BANDS;
    sl->tail_need = tail_need;
    sl->head_y0 = sl->head_y1 = many ? y0 : -1;
    sl->tail_y0 = -1;
    sl->mid_y1 = y1;
    sl->sub = *s;
    sl->sub.row = sl->first;
    sl->sub.prev = NULL;
    sl->sub.ring = sl->mid_ring;
    sl->sub.ring_count = ASYNC_BANDS;
    sl->sub.ring_base = y0;
    sl->sub.kept = many ? &sl->head_ring[y0 % ASYNC_EDGE_BANDS] : NULL;
    sl->sub.kept_y = y0;
    sl->sub.horizontal = sl->horiz;
    sl->sub.cur_buf = sl->cur_buf;
    sl->sub.prev_buf = sl->prev_buf;
    sl->sub.way_buf = sl->way_buf;
    sl->sub.tall = sl->tall;
    memcpy(sl->sub.strip_buf, sl->strip_buf, sizeof sl->strip_buf);
    as->tail = (as->tail + 1) % ASYNC_SLOTS;
    ++as->count;
    submit(as->pool, &sl->tk, piece_job, sl, 0, true);
    if (!tail_need) return true;
    // Whoever needs the last row waits for it.
    if (!async_drain(s, as, flow)) return false;
    memcpy(s->prev_buf, sl->sub.prev, s->row_bytes);
    s->prev = s->prev_buf;
    return true;
}

// A binary stream in pieces: each from a row that does not need the one above to the next
// such row in the chunk that follows, so all rows are restored by the workers.
// Without such rows they are restored here, chunk by chunk. Takes over the memory.
static bool stream_piece(Image *s, AsyncState *as, FlateFlow *flow, Bytes part, Buffer *memory)
{
    const Byte *rest = part.data;
    size_t left = part.len;
    int seam = 0;
    if (s->used) {
        const size_t n = s->bytes - s->used < left ? s->bytes - s->used : left;
        memcpy(s->carry + s->used, rest, n);
        s->used += n;
        rest += n;
        left -= n;
        seam = s->used == s->bytes;
        if (seam) s->used = 0;
    }
    const int n = (int)(left / s->bytes), rows = seam + n;
    // The rows of this chunk: one across its beginning, those in it, and a part of one.
    bool ok = rows <= s->height - s->row;
    int from = -1;
    for (int k = 0; ok && k < rows && from < 0; ++k) {
        const Byte kind = k < seam ? s->carry[0] : rest[(size_t)(k - seam) * s->bytes];
        if (kind > 4) ok = false;
        else if (kind <= 1 || s->row + k == 0) from = k;
    }
    const Byte *part_row = rest + (size_t)n * s->bytes;
    const size_t part_len = left - (size_t)n * s->bytes;
    const int before = from < 0 ? rows : from;  // rows that belong to the piece before
    if (ok && as->open && rows) {
        AsyncSlot *open = as->open;
        as->open = NULL;
        if (from < 0) ok = close_piece(s, as, flow, open, true);
        else {
            if (seam && before) {
                memcpy(open->seam + s->bytes, s->carry, s->bytes);
                extend_piece(open, open->seam + s->bytes, 1);
            }
            extend_piece(open, rest, before - (seam && before));
            s->row += before;
            ok = close_piece(s, as, flow, open, false);
        }
        if (ok && from >= 0) goto next;
    }
    if (ok && !as->open && before) {
        // The first row needs the one above, which was the last to be restored.
        const bool need = from < 0 && s->row + rows < s->height && (!part_len || part_row[0] >= 2);
        ok = process_piece(s, &(Rows){{s->carry, rest}, {seam, before - seam}}, before, need, true);
    }
next:
    if (ok && from >= 0) {
        if (as->count == ASYNC_SLOTS) ok = async_retire_oldest(s, as, flow);
        AsyncSlot *open = as->open = &as->slots[as->tail];
        open->first = s->row;
        open->mid_count = 0;
        open->rows = (Rows){0};
        open->memory = *memory;
        *memory = (Buffer){0};
        if (seam && !from) {
            memcpy(open->seam, s->carry, s->bytes);
            extend_piece(open, open->seam, 1);
        }
        const int skip = from > seam ? from - seam : 0;
        extend_piece(open, rest + (size_t)skip * s->bytes, n - skip);
        s->row += rows - from;
    }
    if (ok && part_len) {
        ok = s->row < s->height;
        memcpy(s->carry, part_row, part_len);
        s->used = part_len;
    }
    let_go(as, flow, memory);
    return ok;
}

static bool last_piece(Image *s, AsyncState *as, FlateFlow *flow, bool ok)
{
    AsyncSlot *open = as->open;
    as->open = NULL;
    if (open && ok) return close_piece(s, as, flow, open, false);
    if (open) let_go(as, flow, &open->memory);
    return ok;
}

static bool stream_pieces(Image *s, AsyncState *as, FlateFlow *flow, int count)
{
    bool ok = true;
    for (int i = 0; ok && i < count; ++i) {
        Bytes part = {0};
        Buffer memory = {0};
        ok = async_retire_ready(s, as, flow) && flate_borrow(flow, &part, &memory) &&
             stream_piece(s, as, flow, part, &memory);
    }
    return last_piece(s, as, flow, ok);
}

// Do some of the rows not need the one above, so that threads can share them?
static bool rows_apart(const Image *s, Bytes part)
{
    int n = 0, apart = 0;
    for (size_t at = s->bytes; at < part.len; at += s->bytes, ++n) apart += part.data[at] <= 1;
    return apart && apart >= n / 16;
}
#endif

// This thread unpacks a stream. Others restore its rows and add them up, in pieces if they can,
// or else chunk by chunk, always the one before the last that was unpacked.
typedef struct {
    Image *s;
    Pool *pool;
    bool begun, pieces, failed;
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    AsyncState as;
#endif
    Bytes part;
    Buffer memory;
    Ticket ticket;
} Behind;

static bool receive_part(void *ctx, int index, int slot)
{
    (void)index;
    (void)slot;
    Behind *b = ctx;
    return receive(b->s, b->part);
}

static bool hand_on(void *ctx, Bytes part, Buffer *memory)
{
    Behind *b = ctx;
    Buffer mine = *memory;
    *memory = (Buffer){0};
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    AsyncState *as = &b->as;
    if (!b->begun) b->pieces = rows_apart(b->s, part) && async_init(as, b->pool, b->s);
    b->begun = true;
    if (b->pieces) {
        bool ok = !b->failed && async_retire_ready(b->s, as, NULL);
        if (part.len && as->spares) *memory = as->spare[--as->spares];
        if (part.len && ok) ok = stream_piece(b->s, as, NULL, part, &mine);
        else if (part.len) discard(&mine);
        else {
            *memory = mine;
            ok = last_piece(b->s, as, NULL, ok);
            ok = async_drain(b->s, as, NULL) && ok;
            async_destroy(as);
        }
        b->failed = !ok;
        return ok;
    }
#endif
    const bool ok = !b->part.len || receive_ticket(b->pool, &b->ticket);
    b->part = ok ? part : (Bytes){0};
    *memory = part.len ? b->memory : mine;
    if (!part.len) discard(&b->memory);
    else b->memory = mine;
    if (b->part.len) submit(b->pool, &b->ticket, receive_part, b, 0, true);
    return ok;
}

// Keep PNG row prediction in stream order while workers inflate later
// chunks. A speculative split can fail late. Preserve the underlying
// pixels so the serial decoder can then restart from the original image.
static bool compressed_rows(Pool *pool, Image *s, Bytes input, size_t size)
{
    size_t canvas = (size_t)s->im->w * s->im->h * 3;
    int count = 0;
    size_t n_parts = input.len >> 21;
    if (n_parts < 2) n_parts = 2;
    bool allow_window = input.len >= (4u << 20) && canvas <= (64u << 20) && (size / n_parts) <= (16u << 20);
    Byte *saved = allow_window ? mem_new(canvas, 1) : NULL;
    FlateFlow *flow = saved ? flate_window(input, size, pool, &count) : NULL;
    if (flow) {
        memcpy(saved, s->im->data, canvas);
        bool ok = true;
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
        AsyncState as = {0};
        if (async_init(&as, pool, s)) {
#if !defined(__AVX2__)
            ok = stream_pieces(s, &as, flow, count);
#else
            for (int i = 0; i < count && ok; ++i) {
                if (!async_retire_ready(s, &as, flow)) {
                    ok = false;
                    break;
                }
                if (as.count == ASYNC_SLOTS && !async_retire_oldest(s, &as, flow)) {
                    ok = false;
                    break;
                }
                Bytes part = {0};
                Buffer memory = {0};
                if (!flate_borrow(flow, &part, &memory)) {
                    ok = false;
                    break;
                }
                // Dispatch the chunk's independent middle rows asynchronously to a pool worker.
                if (s->used && s->used + part.len < s->bytes) {
                    memcpy(s->carry + s->used, part.data, part.len);
                    s->used += part.len;
                    flate_recycle(flow, &memory);
                } else {
                    bool has_carry = s->used > 0;
                    size_t carry_take = has_carry ? (s->bytes - s->used) : 0;
                    const Byte *rem = part.data + carry_take;
                    size_t rem_len = part.len - carry_take;
                    size_t full = rem_len / s->bytes;
                    int n = (int)full;
                    size_t tail_bytes = rem_len - full * s->bytes;
                    int start_after = s->row + (has_carry ? 1 : 0);
                    int first_indep = -1, last_indep = n;
                    bool tail_need = false;
                    if (full && (size_t)(s->height - start_after) >= full) {
                        tail_need = (start_after + n < s->height) && (tail_bytes == 0 || rem[full * s->bytes] >= 2);
                        if (start_after == 0) first_indep = 0;
                        else {
                            for (int r = 0; r < n; ++r) {
                                Byte fk = rem[(size_t)r * s->bytes];
                                if (fk > 4) {
                                    first_indep = -2;
                                    break;
                                }
                                if (fk <= 1) {
                                    first_indep = r;
                                    break;
                                }
                            }
                        }
                        if (first_indep >= 0 && tail_need) {
                            last_indep = first_indep;
                            for (int r = n - 1; r >= first_indep; --r) {
                                Byte fk = rem[(size_t)r * s->bytes];
                                if (fk > 4) {
                                    first_indep = -2;
                                    break;
                                }
                                if (fk <= 1) {
                                    last_indep = r;
                                    break;
                                }
                            }
                        }
                    }
                    int mid_count = first_indep >= 0 ? (last_indep - first_indep) : 0;
                    int hy0 = -1, hy1 = -1, my0 = -1, my1 = -1, ty0 = -1, ty1 = -1;
                    bool can_async = false;
                    if (mid_count >= 8) {
                        rows_y_span(s, s->row, start_after + first_indep, &hy0, &hy1);
                        rows_y_span(s, start_after + first_indep, start_after + last_indep, &my0, &my1);
                        rows_y_span(s, start_after + last_indep, start_after + n, &ty0, &ty1);
                        can_async = (hy0 < 0 || hy1 - hy0 < ASYNC_EDGE_BANDS) && (my0 < 0 || my1 - my0 < ASYNC_BANDS) &&
                                    (ty0 < 0 || ty1 - ty0 < ASYNC_EDGE_BANDS);
                    }
                    if (!can_async) {
                        ok = async_drain(s, &as, flow) && receive(s, part);
                        flate_recycle(flow, &memory);
                    } else {
                        AsyncSlot *sl = &as.slots[as.tail];
                        sl->memory = memory;
                        sl->head_y0 = hy0;
                        sl->head_y1 = hy1;
                        sl->mid_y0 = my0;
                        sl->mid_y1 = my1;
                        sl->tail_y0 = ty0;
                        sl->tail_y1 = ty1;

                        // 1. Head rows (carry + 0..first_indep-1) on owner thread into sl->head_ring.
                        Image him = *s;
                        him.ring = sl->head_ring;
                        him.ring_count = ASYNC_EDGE_BANDS;
                        him.ring_base = hy0 >= 0 ? hy0 : 0;
                        if (has_carry) {
                            memcpy(s->carry + s->used, part.data, carry_take);
                            s->used = 0;
                            bool need_c = first_indep > 0;
                            ok = process_single_row_ex(&him, s->carry, need_c, false);
                        }
                        for (int r = 0; ok && r < first_indep; ++r) {
                            bool need_r = (r + 1 < first_indep) && (rem[(size_t)(r + 1) * s->bytes] >= 2);
                            ok = process_single_row_ex(&him, rem + (size_t)r * s->bytes, need_r, false);
                        }
                        s->prev_buf = him.prev_buf;
                        s->cur_buf = him.cur_buf;

                        // 2. Tail rows (last_indep..n-1) on owner thread into sl->tail_ring for next chunk's prev.
                        if (ok && last_indep < n) {
                            Image tim = *s;
                            tim.row = start_after + last_indep;
                            tim.prev = NULL;
                            tim.ring = sl->tail_ring;
                            tim.ring_count = ASYNC_EDGE_BANDS;
                            tim.ring_base = ty0 >= 0 ? ty0 : 0;
                            for (int r = last_indep; ok && r < n; ++r) {
                                bool need_r = (r + 1 < n) ? (rem[(size_t)(r + 1) * s->bytes] >= 2) : tail_need;
                                ok = process_single_row_ex(&tim, rem + (size_t)r * s->bytes, need_r, false);
                            }
                            s->prev_buf = tim.prev_buf;
                            s->cur_buf = tim.cur_buf;
                            if (ok && tail_need && tim.prev) {
                                if (tim.prev != s->prev_buf) memcpy(s->prev_buf, tim.prev, s->row_bytes);
                                s->prev = s->prev_buf;
                            } else {
                                s->prev = NULL;
                            }
                        } else if (ok) {
                            s->prev = NULL;
                        }
                        s->row = start_after + n;
                        if (ok && tail_bytes) {
                            if (s->row >= s->height) ok = false;
                            else {
                                memcpy(s->carry, rem + full * s->bytes, tail_bytes);
                                s->used = tail_bytes;
                            }
                        }
                        if (!ok) {
                            flate_recycle(flow, &memory);
                            break;
                        }
                        // 3. Submit independent middle rows to pool worker.
                        sl->sub = *s;
                        sl->sub.row = start_after + first_indep;
                        sl->sub.prev = NULL;
                        sl->sub.ring = sl->mid_ring;
                        sl->sub.ring_count = ASYNC_BANDS;
                        sl->sub.ring_base = my0 >= 0 ? my0 : 0;
                        sl->sub.horizontal = sl->horiz;
                        sl->sub.cur_buf = sl->cur_buf;
                        sl->sub.prev_buf = sl->prev_buf;
                        sl->sub.way_buf = sl->way_buf;
                        for (int k = 0; k < MAX_POOL; ++k) {
                            sl->sub.strip_buf[k][0] = sl->strip_buf[k][0];
                            sl->sub.strip_buf[k][1] = sl->strip_buf[k][1];
                        }
                        sl->mid_base = rem + (size_t)first_indep * s->bytes;
                        sl->mid_count = mid_count;
                        as.tail = (as.tail + 1) % ASYNC_SLOTS;
                        ++as.count;
                        submit(pool, &sl->tk, async_slot_job, sl, 0, true);
                    }
                }
            }
#endif
            ok = async_drain(s, &as, flow) && ok;
            async_destroy(&as);
        } else
#endif
        {
            for (int i = 0; i < count && ok; ++i) {
                Bytes part = {0};
                Buffer memory = {0};
                ok = flate_borrow(flow, &part, &memory) && receive(s, part);
                flate_recycle(flow, &memory);
            }
        }
        ok = flate_end(flow) && ok;
        if (ok) {
            mem_free(saved);
            return true;
        }
        memcpy(s->im->data, saved, canvas);
        s->row = 0;
        s->used = 0;
        s->prev = NULL;
        reset_bands(s);
    }
    mem_free(saved);
    bool ok;
    if (pool_mine(pool) && begin_brief(pool)) {
        Behind behind = {.s = s, .pool = pool};
        ok = flate_give(input, hand_on, &behind, size);
        (void)finish_stream(pool);
    } else ok = flate_send(input, receive, s, size);
    if (input.len >= (32u << 20)) mem_past(input.data, input.len);
    return ok;
}

// Any in-range linear Decode [lo, hi] subset of [0, 1] commutes with area
// filtering (no per-sample clamping occurs). Apply it once to the integral.
static bool linear_decode_ex(File *file, Obj decode, int comps, bool inverted[3], bool *custom_decode, double dec_lo[3],
                             double dec_span[3])
{
    double v[6];
    *custom_decode = false;
    for (int i = 0; i < 3; ++i) {
        inverted[i] = false;
        dec_lo[i] = 0.0;
        dec_span[i] = 1.0;
    }
    if (!decode.kind || word(decode, "null")) return true;
    if (decode.kind != ARRAY) return false;
    Lexer lx = elements(decode);
    int got = 0;
    while (got < 6) {
        Obj e = resolve(file, object(&lx));
        if (!e.kind) break;
        if (e.kind != NUMBER) return false;
        v[got++] = e.num;
    }
    if (got != comps * 2 || token(&lx).kind) return false;
    bool any_custom = false;
    for (int i = 0; i < comps; ++i) {
        double lo = v[2 * i], hi = v[2 * i + 1];
        if (!(lo >= 0.0 && lo <= 1.0 && hi >= 0.0 && hi <= 1.0)) return false;
        dec_lo[i] = lo;
        dec_span[i] = hi - lo;
        if (lo == 1.0 && hi == 0.0) inverted[i] = true;
        else if (!(lo == 0.0 && hi == 1.0)) any_custom = true;
    }
    if (comps == 1) {
        inverted[1] = inverted[2] = inverted[0];
        dec_lo[1] = dec_lo[2] = dec_lo[0];
        dec_span[1] = dec_span[2] = dec_span[0];
    }
    *custom_decode = any_custom;
    return true;
}

static bool parse_cmyk_decode_lut(File *file, Obj decode, Byte lut[4][256], bool *has_lut)
{
    *has_lut = false;
    if (!decode.kind || word(decode, "null")) return true;
    if (decode.kind != ARRAY) return false;
    double v[8];
    Lexer lx = elements(decode);
    int got = 0;
    while (got < 8) {
        Obj e = resolve(file, object(&lx));
        if (!e.kind) break;
        if (e.kind != NUMBER) return false;
        v[got++] = e.num;
    }
    if (got != 8 || token(&lx).kind) return false;
    bool ident = true;
    for (int c = 0; c < 4; ++c) {
        double lo = v[2 * c], hi = v[2 * c + 1];
        if (lo != 0.0 || hi != 1.0) ident = false;
        for (int k = 0; k < 256; ++k) {
            double x = lo + (hi - lo) * (k / 255.0);
            if (x < 0.0) x = 0.0;
            else if (x > 1.0) x = 1.0;
            lut[c][k] = (Byte)(x * 255.0 + 0.5);
        }
    }
    *has_lut = !ident;
    return true;
}

// Fewer bytes are unpacked as a whole. Then all threads can take part in what follows.
enum { STREAM_BYTES = 8 << 20 };

static bool try_stream_rgb8(File *file, Frame *im, const Placed *op, bool bare, bool *handled)
{
    *handled = false;
    Obj d = op->draw->resource;
    Matrix m = op->ctm;
    Box window;
    bool transpose = !m.a;
    double u = transpose ? m.b : m.a, v = transpose ? -m.c : -m.d;
    size_t w, h, bpc_val;
    // Both axes must contract by at least two, and the image must be large enough
    // that streaming beats Tier 2's cached decoded planes (small icons belong in Tier 2).
    if (!plain(op->draw->ink) || !axial(m) || !u || !v || !natural(get(file, d, "Width"), 1u << 22, &w) ||
        !natural(get(file, d, "Height"), 1u << 22, &h) || !w || !h || w * h < (1u << 16) || fabs(u) > .5 * w ||
        fabs(v) > .5 * h || w * h > (size_t)1 << 32 || picture_clip(op, &window))
        return false;
    Obj mask_obj = get(file, d, "Mask");
    bool has_mask_arr = mask_obj.kind == ARRAY;
    if ((mask_obj.kind && !word(mask_obj, "null") && !has_mask_arr) || (!bare && field(d, "SMask").kind) ||
        field(d, "Alternates").kind || word(get(file, d, "ImageMask"), "true") || field(d, "SMaskInData").kind ||
        field(d, "OC").kind || !natural(get(file, d, "BitsPerComponent"), 16, &bpc_val) ||
        (bpc_val != 1 && bpc_val != 2 && bpc_val != 4 && bpc_val != 8 && bpc_val != 16))
        return false;

    int bpc = (int)bpc_val;
    Obj filters = get(file, d, "Filter");
    Obj f0 = filters.kind == ARRAY ? resolve(file, item(filters, 0)) : filters;
    Obj f1 = filters.kind == ARRAY ? resolve(file, item(filters, 1)) : (Obj){0};
    Obj f2 = filters.kind == ARRAY ? resolve(file, item(filters, 2)) : (Obj){0};
    bool flate_dct = bpc == 8 && filters.kind == ARRAY && (name(f0, "FlateDecode") || name(f0, "Fl")) &&
                     (name(f1, "DCTDecode") || name(f1, "DCT")) && !f2.kind;
    bool dct_plain = bpc == 8 && (name(filters, "DCTDecode") || name(filters, "DCT") ||
                                  (filters.kind == ARRAY && (name(f0, "DCTDecode") || name(f0, "DCT")) && !f1.kind));
    int dct_ct = -1;
    if (dct_plain || flate_dct) {
        Obj dp = get(file, d, "DecodeParms");
        if (word(dp, "null")) dp = (Obj){0};
        Obj dct_dp = {0};
        if (flate_dct) {
            if (dp.kind) {
                if (dp.kind != ARRAY || item(dp, 2).kind) return false;
                Obj dp0 = resolve(file, item(dp, 0));
                Obj dp1 = resolve(file, item(dp, 1));
                if (!dp0.kind || !dp1.kind) return false;
                if (!word(dp0, "null")) {
                    if (dp0.kind != DICT) return false;
                    Obj pred0 = get(file, dp0, "Predictor");
                    if (pred0.kind && !word(pred0, "null") && (pred0.kind != NUMBER || pred0.num != 1)) return false;
                }
                if (!word(dp1, "null")) dct_dp = dp1;
            }
        } else {
            if (dp.kind == ARRAY && !item(dp, 1).kind && item(dp, 0).kind) dp = resolve(file, item(dp, 0));
            if (dp.kind && !word(dp, "null")) dct_dp = dp;
        }
        if (dct_dp.kind) {
            if (dct_dp.kind != DICT) return false;
            Obj cto = get(file, dct_dp, "ColorTransform");
            if (cto.kind && !word(cto, "null")) {
                if (cto.kind != NUMBER || !(cto.num == 0 || cto.num == 1)) return false;
                dct_ct = (int)cto.num;
            }
        }
    }
    bool is_jpeg = dct_plain || flate_dct;

    Obj cs = get(file, d, "ColorSpace");
    if (cs.kind == ARRAY && !item(cs, 1).kind && item(cs, 0).kind) cs = resolve(file, item(cs, 0));
    bool cs_rgb = name(cs, "DeviceRGB") || name(cs, "RGB");
    bool cs_gray = name(cs, "DeviceGray") || name(cs, "G");
    bool cs_cmyk = bpc == 8 && (name(cs, "DeviceCMYK") || name(cs, "CMYK"));
    Obj icc_cmyk_stm = {0};
    if (!cs_cmyk && bpc == 8 && cs.kind == ARRAY && name(resolve(file, item(cs, 0)), "ICCBased")) {
        Obj stm = resolve(file, item(cs, 1));
        size_t icc_n = 0;
        if (stm.kind == DICT && natural(get(file, stm, "N"), 4, &icc_n) && icc_n == 4) {
            Obj ro = get(file, stm, "Range");
            bool range_ok = !ro.kind || word(ro, "null");
            if (!range_ok && ro.kind == ARRAY) {
                double rv[8];
                Lexer rl = elements(ro);
                int got = 0;
                while (got < 8) {
                    Obj e = resolve(file, object(&rl));
                    if (!e.kind) break;
                    if (e.kind != NUMBER) {
                        got = -1;
                        break;
                    }
                    rv[got++] = e.num;
                }
                if (got == 8 && !token(&rl).kind) {
                    range_ok = true;
                    for (int c = 0; c < 4; ++c)
                        if (rv[2 * c] != 0.0 || rv[2 * c + 1] != 1.0) range_ok = false;
                }
            }
            if (range_ok) {
                cs_cmyk = true;
                icc_cmyk_stm = stm;
            }
        }
    }
    bool cs_idx = !is_jpeg && bpc <= 8 && cs.kind == ARRAY &&
                  (name(resolve(file, item(cs, 0)), "Indexed") || name(resolve(file, item(cs, 0)), "I"));
    if (!is_jpeg) {
        size_t n = cs_rgb ? 3 : cs_cmyk ? 4 : 1;
        if (cs.kind == ARRAY && !cs_cmyk && !cs_idx) (void)natural(get(file, resolve(file, item(cs, 1)), "N"), 4, &n);
        if ((w * n * bpc + 7) / 8 * h <= STREAM_BYTES) return false;
    }

    // Samples of one bit stay packed. Counting them is faster than adding up colours.
    if (bpc == 1 && w <= 32768 && h <= 32768 && w * h <= 1u << 29) return false;

    Image s = {.im = im, .transpose = transpose, .bpc = bpc, .pred = 1, .sample_scale = 1.0};
    Obj dec_obj = get(file, d, "Decode");
    IccNative *icc = NULL;
    StreamExtra *extra = NULL;

    if (cs_rgb || cs_gray) {
        s.comps = s.raw_comps = cs_rgb ? 3 : 1;
        if (!linear_decode_ex(file, dec_obj, s.comps, s.invert, &s.custom_decode, s.dec_lo, s.dec_span)) return false;
        if (has_mask_arr) {
            if (is_jpeg || bpc != 8) return false;
            extra = mem_zero(1, sizeof *extra);
            if (!extra) return false;
            Lexer lx = elements(mask_obj);
            int got = 0, mv[6];
            while (got < 6) {
                Obj e = resolve(file, object(&lx));
                if (!e.kind) break;
                if (e.kind != NUMBER || !isfinite(e.num)) {
                    mem_free(extra);
                    return false;
                }
                mv[got++] = e.num < -1.0 ? -1 : (e.num > 256.0 ? 256 : (int)e.num);
            }
            if (got != s.comps * 2 || token(&lx).kind) {
                mem_free(extra);
                return false;
            }
            for (int c = 0; c < s.comps; ++c) {
                extra->ck_lo[c] = mv[2 * c];
                extra->ck_hi[c] = mv[2 * c + 1];
            }
            s.has_ckey = true;
            s.mode = SM_CKEY_8;
            s.extra = extra;
        } else if (bpc == 8) s.mode = SM_RGB8;
        else if (bpc == 16) {
            s.mode = SM_U16;
            s.sample_scale = 255.0 / 65535.0;
        } else s.mode = SM_SUB8;
    } else if (has_mask_arr) {
        return false;
    } else if (cs_idx) {
        extra = mem_zero(1, sizeof *extra);
        if (!extra) return false;
        if (!codec_indexed_palette(file, cs, bpc, dec_obj, extra->pal16, extra->pal8, &extra->pal_u8)) {
            mem_free(extra);
            return false;
        }
        if (extra->pal_u8) {
            for (int k = 0; k < 256; ++k) {
                extra->pal64[k] = ((uint64_t)extra->pal8[k][0] << 40) | ((uint64_t)extra->pal8[k][1] << 20) |
                                  (uint64_t)extra->pal8[k][2];
            }
            s.sample_scale = 1.0;
        } else {
            s.sample_scale = 255.0 / 65535.0;
        }
        s.mode = SM_INDEXED;
        s.comps = 3;
        s.raw_comps = 1;
        s.extra = extra;
    } else if (cs_cmyk) {
        Press *pr = press_open(file, icc_cmyk_stm);
        if (!pr) return false;
        extra = mem_zero(1, sizeof *extra);
        if (!extra) return false;
        if (!parse_cmyk_decode_lut(file, dec_obj, extra->cmyk_lut, &extra->has_cmyk_lut)) {
            mem_free(extra);
            return false;
        }
        s.mode = is_jpeg ? SM_RGB8 : SM_CONVERT_8;
        s.comps = 3;
        s.raw_comps = 4;
        s.is_cmyk = true;
        extra->press = pr;
        s.extra = extra;
    } else if (bpc == 8 && cs.kind == ARRAY) {
        int icc_n = 0;
        icc = codec_icc_acquire(file, cs, &icc_n);
        if (!icc) return false;
        if (!linear_decode_ex(file, dec_obj, icc_n, s.invert, &s.custom_decode, s.dec_lo, s.dec_span) || s.invert[0] ||
            s.invert[1] || s.invert[2] || s.custom_decode) {
            codec_icc_release(icc);
            return false;
        }
        s.comps = s.raw_comps = icc_n;
        s.icc = icc;
        s.mode = is_jpeg ? SM_RGB8 : SM_CONVERT_8;
    } else {
        return false;
    }

    Bytes raw = {0};
    Buffer inner = {0};
    bool compressed = false;
    Obj params = {0};
    if (dct_plain) {
        if (!stream_payload(file, d, &raw)) {
            codec_icc_release(icc);
            mem_free(extra);
            return false;
        }
        if (codec_jpeg_unreasonable(raw, (int)w, (int)h, s.raw_comps)) {
            codec_icc_release(icc);
            mem_free(extra);
            *handled = true;
            return false;
        }
        if (!codec_jpeg_streamable(raw, (int)w, (int)h, s.raw_comps)) {
            codec_icc_release(icc);
            mem_free(extra);
            return false;
        }
    } else if (flate_dct) {
        if (!inflate_payload(file, d, &inner, 64u << 20)) {
            discard(&inner);
            codec_icc_release(icc);
            mem_free(extra);
            return false;
        }
        if (codec_jpeg_unreasonable(bytes(&inner), (int)w, (int)h, s.raw_comps)) {
            discard(&inner);
            codec_icc_release(icc);
            mem_free(extra);
            *handled = true;
            return false;
        }
        if (!codec_jpeg_streamable(bytes(&inner), (int)w, (int)h, s.raw_comps)) {
            discard(&inner);
            codec_icc_release(icc);
            mem_free(extra);
            return false;
        }
    } else if (!stream_bytes(file, d, &raw, &compressed, &params)) {
        codec_icc_release(icc);
        mem_free(extra);
        return false;
    }
    Obj pred = get(file, params, "Predictor");
    if (pred.kind && pred.num != 1) {
        Obj pcolors = get(file, params, "Colors");
        Obj pcols = get(file, params, "Columns");
        Obj pbpc = get(file, params, "BitsPerComponent");
        bool colors_ok = pcolors.kind ? pcolors.num == s.raw_comps : s.raw_comps == 1;
        bool cols_ok = pcols.kind ? pcols.num == w : w == 1;
        bool bpc_ok = pbpc.kind ? pbpc.num == bpc : bpc == 8;
        bool pred_png = (pred.num >= 10 && pred.num <= 15);
        bool pred_tiff = (pred.num == 2);
        if (!compressed || !(pred_png || pred_tiff) || !colors_ok || !cols_ok || !bpc_ok) {
            discard(&inner);
            codec_icc_release(icc);
            mem_free(extra);
            return false;
        }
        s.pred = (int)pred.num;
        if (pred_png) {
            s.filter = 1;
        } else if (pred_tiff && s.mode == SM_RGB8) {
            s.mode = SM_CONVERT_8;
        }
    }
    *handled = true;
    // Work in a logical frame whose axes follow source rows and
    // columns, including page rotations and reflected image matrices.
    int cols = s.transpose ? im->h : im->w, rows = s.transpose ? im->w : im->h;
    s.cols_count = cols;
    s.rows_count = rows;
    s.flip_x = u < 0;
    s.flip_y = v < 0;
    double ax = s.flip_x ? -1 : 1, ay = s.flip_y ? -1 : 1;
    Matrix logical = {s.transpose ? 0 : ax, s.transpose ? ay : 0, s.transpose ? ax : 0,
                      s.transpose ? 0 : ay, s.flip_x ? cols : 0,  s.flip_y ? rows : 0};
    m = concat(logical, m);
    window = intersect(mapped_box(logical, window), (Box){0, 0, cols, rows});
    Box bounds = intersect(mapped_box(m, (Box){0, 0, 1, 1}), window);
    if (!nonempty(bounds)) {
        discard(&inner);
        codec_icc_release(icc);
        mem_free(extra);
        return true;
    }
    s.width = (int)w;
    s.height = (int)h;
    s.jpeg_orig_w = (int)w;
    s.jpeg_orig_h = (int)h;
    s.jpeg_scale = 1;
    s.sx = m.a / (double)w;
    s.sy = -m.d / (double)h;
    s.top = m.f + m.d;
    if (is_jpeg) {
        double rmin = fmin((double)w / fabs(u), (double)h / fabs(v));
        // Keep >= 3x oversampling for 2x2 and 1x1 block-average IDCTs to preserve
        // sharp scanned text; exact 4x4 block-average IDCT stays tight from >= 3x shrink.
        int sd = (rmin >= 24.0) ? 8 : (rmin >= 12.0) ? 4 : (rmin >= 3.0) ? 2 : 1;
        while (sd > 1 && ((int)w < 16 * sd || (int)h < 16 * sd)) sd >>= 1;
        s.jpeg_scale = sd;
        s.width = ((int)w + sd - 1) / sd;
        s.height = ((int)h + sd - 1) / sd;
        s.sx = (m.a / (double)w) * (double)sd;
        s.sy = (-m.d / (double)h) * (double)sd;
    }
    s.bounds = bounds;
    s.from = (int)floor(bounds.x0);
    s.to = (int)ceil(bounds.x1);
    s.ring_base = (int)floor(bounds.y0);
    if (s.ring_base < 0) s.ring_base = 0;
    s.row_bytes = is_jpeg ? ((size_t)s.width * (size_t)s.comps) : ((w * (size_t)s.raw_comps * (size_t)bpc + 7) / 8);
    s.bytes = s.row_bytes + s.filter;
    size_t size = s.bytes * h;
    bool use_vband = is_jpeg && s.row_bytes <= 65536 && s.sy >= 0.005;
    s.ring_count = is_jpeg ? 2 : (s.mode == SM_RGB8 && cols <= 2048 ? 8 : 2);
    bool need_unpack = (s.mode == SM_SUB8) || (s.mode == SM_INDEXED && bpc < 8) ||
                       (s.mode == SM_CONVERT_8 && (s.is_cmyk || s.icc != NULL));
    size_t unpack_bytes = s.mode == SM_INDEXED ? w : w * (size_t)s.comps;
    if (!is_jpeg) {
        s.carry = mem_new(s.bytes + 64, 1);
        s.cur_buf = mem_new(s.row_bytes + 64, 1);
        s.prev_buf = mem_new(s.row_bytes + 64, 1);
        s.zero = (s.mode == SM_RGB8 && s.filter) ? mem_zero(s.row_bytes + 64, 1) : NULL;
        s.horizontal = (s.mode == SM_RGB8) ? mem_new(cols, sizeof *s.horizontal) : NULL;
        if (s.mode == SM_U16) s.u16_buf = mem_new(w * (size_t)s.comps + 16, sizeof(uint16_t));
        if (need_unpack) s.unpack_buf = mem_new(unpack_bytes + 64, 1);
    }
    s.cols = mem_new(cols, sizeof *s.cols);
    s.ring = use_vband ? NULL : mem_zero(s.ring_count, sizeof *s.ring);
    bool ok = (is_jpeg || (s.carry && s.cur_buf && s.prev_buf && (!(s.mode == SM_RGB8 && s.filter) || s.zero) &&
                           (s.mode != SM_RGB8 || s.horizontal) && (s.mode != SM_U16 || s.u16_buf) &&
                           (!need_unpack || s.unpack_buf))) &&
              s.cols && (use_vband || s.ring);
    if (ok && s.mode == SM_RGB8 && s.filter && s.comps == 3 && h >= 16 && w * h >= (1u << 18) &&
        s.row_bytes <= (256u << 10)) {
        for (int k = 0; k < MAX_POOL && ok; ++k) {
            s.strip_buf[k][0] = mem_new(s.row_bytes + 64, 1);
            s.strip_buf[k][1] = mem_new(s.row_bytes + 64, 1);
            ok = s.strip_buf[k][0] && s.strip_buf[k][1];
        }
        s.way_buf = mem_new(WAY_BYTES, 1);
        ok = ok && s.way_buf;
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
        if (narrow_columns(&s)) ok = (s.tall = mem_zero((size_t)s.ring_count, tall_size(&s) * sizeof *s.tall)) && ok;
#endif
    }
    for (int k = 0; ok && s.ring && k < s.ring_count; ++k) {
        s.ring[k].vert = mem_zero(cols, sizeof(Color));
        s.ring[k].mid = mem_zero(cols, sizeof(Sum64));
        s.ring[k].left = mem_zero(cols, sizeof(Sum64));
        s.ring[k].right = mem_zero(cols, sizeof(Sum64));
        ok = s.ring[k].vert && s.ring[k].mid && s.ring[k].left && s.ring[k].right;
        if (ok && s.has_ckey) {
            s.ring[k].cov_vert = mem_zero(cols, sizeof(double));
            s.ring[k].cov_mid = mem_zero(cols, sizeof(uint64_t));
            s.ring[k].cov_left = mem_zero(cols, sizeof(uint64_t));
            s.ring[k].cov_right = mem_zero(cols, sizeof(uint64_t));
            ok = s.ring[k].cov_vert && s.ring[k].cov_mid && s.ring[k].cov_left && s.ring[k].cov_right;
        }
    }
    if (ok) {
        int vx0 = s.width, vx1 = 0;
        for (int x = s.from; x < s.to; ++x) {
            s.cols[x] = column(x, bounds.x0, bounds.x1, m.e, s.sx, s.width);
            if (s.cols[x].area > 0) {
                int lo = s.cols[x].left ? s.cols[x].first - 1 : s.cols[x].first;
                int hi = s.cols[x].right ? s.cols[x].limit + 1 : s.cols[x].limit;
                if (lo < vx0) vx0 = lo;
                if (hi > vx1) vx1 = hi;
            }
        }
        if (vx0 < 0) vx0 = 0;
        if (vx1 > s.width) vx1 = s.width;
        if (vx1 < vx0) vx0 = vx1 = 0;
        s.vis_x0 = vx0;
        s.vis_x1 = vx1;
        int vy0 = (int)floor((bounds.y0 - s.top) / s.sy);
        int vy1 = (int)ceil((bounds.y1 - s.top) / s.sy);
        if (vy0 < 0) vy0 = 0;
        if (vy1 > s.height) vy1 = s.height;
        if (vy1 < vy0) vy0 = vy1 = 0;
        s.vis_y0 = vy0;
        s.vis_y1 = vy1;
        if (dct_plain) {
            ok = jpeg_rows(&s, raw, dct_ct, file_pool(file));
        } else if (flate_dct) {
            ok = jpeg_rows(&s, bytes(&inner), dct_ct, file_pool(file));
        } else if (compressed) {
            ok = compressed_rows(file_pool(file), &s, raw, size);
        } else if (raw.len == size) {
            size_t pos = 0;
            while (ok && pos < raw.len) {
                size_t chunk = raw.len - pos;
                if (chunk > (16u << 20)) chunk = 16u << 20;
                ok = receive(&s, (Bytes){raw.data + pos, chunk});
                if (raw.len >= (32u << 20)) mem_past(raw.data + pos, chunk);
                pos += chunk;
            }
        } else {
            ok = false;
        }
        ok = ok && (is_jpeg || (s.row == s.height && !s.used));
        if (ok && s.ring) flush_all(&s);
        else if (!ok && is_jpeg && !s.flushed_any) *handled = false;
    }
    discard(&inner);
    codec_icc_release(icc);
    mem_free(extra);
    if (s.ring) {
        for (int k = 0; k < s.ring_count; ++k) {
            mem_free(s.ring[k].vert);
            mem_free(s.ring[k].mid);
            mem_free(s.ring[k].left);
            mem_free(s.ring[k].right);
            mem_free(s.ring[k].cov_vert);
            mem_free(s.ring[k].cov_mid);
            mem_free(s.ring[k].cov_left);
            mem_free(s.ring[k].cov_right);
        }
    }
    for (int k = 0; k < MAX_POOL; ++k) {
        mem_free(s.strip_buf[k][0]);
        mem_free(s.strip_buf[k][1]);
    }
    mem_free(s.way_buf);
    mem_free(s.tall);
    mem_free(s.ring);
    mem_free(s.carry);
    mem_free(s.cur_buf);
    mem_free(s.prev_buf);
    mem_free(s.zero);
    mem_free(s.unpack_buf);
    mem_free(s.u16_buf);
    mem_free(s.cols);
    mem_free(s.horizontal);
    return ok;
}

// =========================================================================
// Tier 2: Exact General Image Rasterizer
//   - Axial & 90/270-degree transposed (fast row-coalesced exact box filter)
//   - SMask / explicit ImageMask of any size, each pixel seen through its mean
//   - Arbitrary rotated & skewed affine (exact convex polygon-vs-texel clipping)
//   - Arbitrary non-rectangular clip paths, all 16 blend modes, gs soft masks
// =========================================================================

typedef struct {
    double x, y;
} V2;
typedef struct {
    V2 v[12];
    int n;
} Poly;

static inline double poly_area(const Poly *p)
{
    if (p->n < 3) return 0;
    double sum = 0;
    V2 prev = p->v[p->n - 1];
    for (int i = 0; i < p->n; ++i) {
        V2 cur = p->v[i];
        sum += prev.x * cur.y - cur.x * prev.y;
        prev = cur;
    }
    return fabs(sum) * 0.5;
}

// Clip convex polygon against half-plane: axis==0 -> x, axis==1 -> y; sign==+1 -> >= val, sign==-1 -> <= val
static inline void poly_clip(const Poly *in, Poly *out, int axis, int sign, double val)
{
    int n = in->n;
    out->n = 0;
    if (n < 3) return;
    V2 a = in->v[n - 1];
    double da = sign * ((axis ? a.y : a.x) - val);
    for (int i = 0; i < n; ++i) {
        V2 b = in->v[i];
        double db = sign * ((axis ? b.y : b.x) - val);
        if ((da >= 0) != (db >= 0)) {
            double t = da / (da - db);
            out->v[out->n++] = (V2){a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)};
        }
        if (db >= 0) out->v[out->n++] = b;
        a = b;
        da = db;
    }
}

typedef struct {
    int i0;
    float w0, w1, ucov;
    uint16_t iw0, iw1;
} FastCol;
typedef struct {
    int i0, i1;
    float w0, w1;
    uint16_t iw0, iw1;
} BilinCol;
typedef struct Veil Veil;

typedef struct {
    const DecodedImage *img;
    const DecodedMask *mask;  // NULL if there is none
    Veil *veil;               // the same for upright pictures
    Frame *im;
    Fine *layer;               // what is seen goes here instead, at first nothing
    const float *extra_alpha;  // NULL or bw * bh clip * gs_smask coverage
    const Byte *clip_alpha;    // NULL or bw * bh 8-bit clip-only coverage
    int wx0, wy0, bw, bh;
    Box rect_bounds;
    Ink ink;
    // Transform info
    bool is_axial, is_transpose;
    double sx, sy, left, top;  // for axial: u = (X-left)*sx, v = (Y-top)*sy (swapped if transpose)
    // Precomputed horizontal footprints for enlarged pictures
    const FastCol *fast_cols;
    const BilinCol *bilin_cols;
    int ax_cmin, ax_cmax;
    int k_in0, k_in1;
    // For general affine: maps device (X, Y) -> normalized (s, tau) in [0, 1]^2
    double ia, ib, ic, id, ie, inf;
    double abs_det;  // |det(T_tex_to_dev)| = |det(m)|
    // Scratch row buffers per worker slot
    void *slot_rb[32];
} RenderJob;

static inline double row_clip_cov(const float *ealpha, const Byte *calpha, int k)
{
    if (ealpha) return ealpha[k];
    if (calpha) return calpha[k] * (1.0 / 255.0);
    return 1.0;
}

static inline bool row_any_byte(const Byte *p, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        if (v) return true;
    }
    for (; i < n; ++i)
        if (p[i]) return true;
    return false;
}

static inline bool row_any(const float *p, int n)
{
    for (int i = 0; i < n; ++i)
        if (p[i] > 0) return true;
    return false;
}

static inline bool row_all_255(const Byte *p, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        if (v != ~UINT64_C(0)) return false;
    }
    for (; i < n; ++i)
        if (p[i] != 255) return false;
    return true;
}

static inline double clamp01_i(double x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

static inline Byte mul255(Byte d, Byte s)
{
    uint32_t t = (uint32_t)d * (uint32_t)s + 128u;
    return (Byte)((t + (t >> 8)) >> 8);
}

static inline void composite_pixel(Byte *dst, Color rgb_premul, double alpha, double opacity, double clip_cov,
                                   Blend mode)
{
    if (alpha <= 0) return;
    double scale = opacity * clip_cov;
    if (scale <= 0) return;
    if (mode == NORMAL) {
        double a = alpha * scale;
        if (a > 1.0) a = 1.0;
        double inv = (1.0 - a) / 255.0;
        dst[0] = channel(rgb_premul.r * scale + inv * dst[0]);
        dst[1] = channel(rgb_premul.g * scale + inv * dst[1]);
        dst[2] = channel(rgb_premul.b * scale + inv * dst[2]);
    } else if (mode == MULTIPLY) {
        double a = alpha * scale;
        if (a > 1.0) a = 1.0;
        double inv = 1.0 - a;
        double sr = rgb_premul.r * scale, sg = rgb_premul.g * scale, sb = rgb_premul.b * scale;
        if (sr > a) sr = a;
        if (sg > a) sg = a;
        if (sb > a) sb = a;
        dst[0] = channel((dst[0] / 255.0) * (inv + sr));
        dst[1] = channel((dst[1] / 255.0) * (inv + sg));
        dst[2] = channel((dst[2] / 255.0) * (inv + sb));
    } else {
        Color bg = {dst[0] / 255.0, dst[1] / 255.0, dst[2] / 255.0};
        Color src = {clamp01_i(rgb_premul.r / alpha), clamp01_i(rgb_premul.g / alpha), clamp01_i(rgb_premul.b / alpha)};
        double a = clamp01_i(alpha * scale);
        Color out = blend_rgb(bg, src, a, mode);
        dst[0] = channel(out.r);
        dst[1] = channel(out.g);
        dst[2] = channel(out.b);
    }
}

// Colours up to 255 and an opacity up to 1, with the errors of rounding.
static inline Fine fine(Four c)
{
    typedef int32_t Whole __attribute__((vector_size(16)));
    Whole v = __builtin_convertvector(c * (Four){257, 257, 257, 65535} + .5f, Whole), over = v > 65535;
    return __builtin_convertvector((v & ~over) | (over & 65535), Fine);
}
static inline Four coarse(Fine v, float share)
{
    typedef int32_t Whole __attribute__((vector_size(16)));
    return __builtin_convertvector(__builtin_convertvector(v, Whole), Four) *
           ((Four){1 / 257.f, 1 / 257.f, 1 / 257.f, 1 / 65535.f} * share);
}

static inline void set_down(const RenderJob *j, int x, int y, Color c, double alpha, double cover)
{
    size_t at = (size_t)y * (size_t)j->im->w + (size_t)x;
    if (j->layer) {
        double share = j->ink.alpha * cover, k = 255 * share;
        j->layer[at] = fine((Four){(float)(c.r * k), (float)(c.g * k), (float)(c.b * k), (float)(alpha * share)});
    } else composite_pixel(j->im->data + 3 * at, c, alpha, j->ink.alpha, cover, j->ink.mode);
}

static inline void fetch_texel(const DecodedImage *img, Color ink_color, int i, int j, double *r, double *g, double *b,
                               double *a)
{
    if (img->bits) {
        const uint16_t *two = img->two[img->bits[(size_t)j * img->stride + ((size_t)i >> 3)] >> (7 - (i & 7)) & 1];
        *a = two[3] * (1 / 65535.);
        *r = img->stencil ? ink_color.r : two[0] * (1 / 65535.);
        *g = img->stencil ? ink_color.g : two[1] * (1 / 65535.);
        *b = img->stencil ? ink_color.b : two[2] * (1 / 65535.);
        return;
    }
    size_t idx = (size_t)j * (size_t)img->w + (size_t)i;
    *a = img->alpha ? img->alpha[idx] * (1.0 / 65535.0) : 1.0;
    if (img->stencil) {
        *r = ink_color.r;
        *g = ink_color.g;
        *b = ink_color.b;
    } else if (img->rgb8) {
        const Byte *p = img->rgb8 + idx * 3;
        *r = p[0] * (1.0 / 255.0);
        *g = p[1] * (1.0 / 255.0);
        *b = p[2] * (1.0 / 255.0);
    } else {
        const uint16_t *p = img->rgb + idx * 3;
        *r = p[0] * (1.0 / 65535.0);
        *g = p[1] * (1.0 / 65535.0);
        *b = p[2] * (1.0 / 65535.0);
    }
}

// At least 57 samples from one on, the first in the highest bit.
static inline uint64_t samples_at(const Byte *row, int at)
{
    uint64_t v;
    memcpy(&v, row + ((size_t)at >> 3), sizeof v);
    return __builtin_bswap64(v) << (at & 7);
}

// Whether samples of one bit in a rectangle are all the same: which, or -1.
static inline int alike(const Byte *bits, size_t stride, int i0, int i1, int j0, int j1)
{
    if (i1 - i0 >= 56) return -1;
    uint64_t any = 0, all = ~UINT64_C(0), those = ~UINT64_C(0) << (63 - (i1 - i0));
    const Byte *row = bits + (size_t)j0 * stride;
    for (int j = j0; j <= j1; ++j, row += stride) {
        uint64_t v = samples_at(row, i0);
        any |= v;
        all &= v;
    }
    return !(any & those) ? 0 : !(~all & those) ? 1 : -1;
}

typedef struct {
    double low, high, scale;
} AxisSpan;

static inline AxisSpan axis_span(int pixel, double lo, double hi, double origin, double inv_step, int extent)
{
    double from = fmax(pixel, lo), to = fmin(pixel + 1, hi);
    if (to <= from) return (AxisSpan){0, 0, 0};
    double a = (from - origin) * inv_step, b = (to - origin) * inv_step;
    double low = fmax(0, fmin(extent, fmin(a, b)));
    double high = fmax(0, fmin(extent, fmax(a, b)));
    return (AxisSpan){low, high, high > low ? 1.0 / fabs(inv_step) : 0};
}

static const float *row_alpha(const RenderJob *j, int row, int slot, const Byte **levels);

// Kernel A for samples of one bit, of a picture or of its mask. For every row
// of pixels the samples of one kind are added up per column, 16 columns at a
// time, then per pixel by the difference of two running totals. All whole rows
// of samples weigh the same. The weights add up to 65000 at most, so that a sum
// has room in 16 bits.

typedef struct {
    int low, high;
    float before, behind;
} Stretch;  // whole columns, parts beside them

typedef struct {
    const RenderJob *job;
    const Byte *bits;
    size_t stride;
    uint64_t flip;        // makes ones of the samples that count
    int w, rows;          // columns that show, all rows
    double origin, step;  // rows of pixels against rows of samples
    double across;        // from one column to the next, in pixels
    Four none, one;       // the colours of the others and of those that count
    Stretch *stretches;
    float *shares;     // how much of a pixel the picture takes, from left to right
    uint32_t *totals;  // w+2 for each thread
    uint16_t *sums;    // w+64 for each thread
    Byte *turned;
} BitJob;

static Stretch stretch(double from, double to)
{
    int low = (int)from, high = (int)to;
    if (low == high) return (Stretch){low + 1, low + 1, (float)(to - from), 0};
    return (Stretch){low + 1, high, (float)(low + 1 - from), (float)(to - high)};
}

static inline float counted(const uint32_t *total, const Stretch *s)
{
    const uint32_t *a = total + s->low, *b = total + s->high;
    return (float)(int32_t)(b[0] - a[0]) + s->before * (float)(int32_t)(a[0] - a[-1]) +
           s->behind * (float)(int32_t)(b[1] - b[0]);
}

static bool add_row(uint16_t *sum, const Byte *row, int w, uint64_t flip, unsigned weight)
{
    typedef uint16_t Lanes __attribute__((vector_size(32)));
    static const Lanes bit = {0x8000, 0x4000, 0x2000, 0x1000, 0x800, 0x400, 0x200, 0x100,
                              0x80,   0x40,   0x20,   0x10,   8,     4,     2,     1};
    const Lanes more = (Lanes){0} + (uint16_t)weight;
    bool any = false;
    for (int x = 0; x < w; x += 64) {
        uint64_t v = samples_at(row, x) ^ flip;
        if (w - x < 64) v &= ~UINT64_C(0) << (64 - (w - x));
        if (!v) continue;
        any = true;
        for (int k = 0; k < 64; k += 16) {
            Lanes old, own = ((Lanes){0} + (uint16_t)(v >> (48 - k))) & bit;
            memcpy(&old, sum + x + k, sizeof old);
            old += (Lanes)(own == bit) & more;
            memcpy(sum + x + k, &old, sizeof old);
        }
    }
    return any;
}

// The samples between two heights, as running totals.
static bool add_rows(const BitJob *b, int slot, double from, double to, double weight)
{
    uint16_t *sum = b->sums + (size_t)slot * ((size_t)b->w + 64);
    uint32_t *total = b->totals + (size_t)slot * ((size_t)b->w + 2), n = 0;
    memset(sum, 0, ((size_t)b->w + 64) * sizeof *sum);
    bool any = false;
    unsigned done = 0;
    for (int r = (int)from; r < to; ++r) {
        unsigned upto = (unsigned)((fmin(r + 1, to) - from) * weight + .5);
        any |= add_row(sum, b->bits + (size_t)r * b->stride, b->w, b->flip, upto - done);
        done = upto;
    }
    if (!any) return false;
    for (int i = 0; i < b->w; ++i) {
        total[i] = n;
        n += sum[i];
    }
    total[b->w] = total[b->w + 1] = n;
    return true;
}

// The weight of a whole row, and how much of a pixel a weight of one is.
static double weigh(AxisSpan v, double *share)
{
    double rows = v.high - v.low, weight = 65000 / rows;
    if (rows > 1) weight = floor(weight);
    *share = rows * v.scale / floor(rows * weight + .5);
    return weight;
}

typedef Byte Quad __attribute__((vector_size(4)));

// Four numbers of a byte as floats, and floats from 0 on as bytes. The sum of
// very many shares of white can come out a little above 255.
static inline Four widen(Quad v)
{
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    int32_t all;
    memcpy(&all, &v, sizeof all);
    return (Four)_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(all)));
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    uint32_t all;
    memcpy(&all, &v, sizeof all);
    return (Four)vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(all)))));
#else
    return (Four){v[0], v[1], v[2], v[3]};
#endif
}
static inline Quad narrow(Four v)
{
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
    __m128i all = _mm_cvttps_epi32((__m128)v);
    int32_t low = _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packs_epi32(all, all), all));
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    uint16x4_t all = vqmovn_u32(vcvtq_u32_f32((float32x4_t)v));
    uint32_t low = vget_lane_u32(vreinterpret_u32_u8(vqmovn_u16(vcombine_u16(all, all))), 0);
#else
    Quad low;
    for (int k = 0; k < 4; ++k) low[k] = (Byte)fminf(255, v[k]);
#endif
    Quad out;
    memcpy(&out, &low, sizeof out);
    return out;
}
static inline Quad quad(const Byte *p)
{
    Quad v;
    memcpy(&v, p, sizeof v);
    return v;
}
static inline Four four(const float *p)
{
    Four v;
    memcpy(&v, p, sizeof v);
    return v;
}

// Halves are rounded up, even if the last digits are lost.
static inline void lay_on(Byte *q, Four own, Blend mode)
{
    if (mode == NORMAL) {
        Four old = widen((Quad){q[0], q[1], q[2]});
        Quad v = narrow(old + own - old * own[3] + .5001f);
        memcpy(q, &v, 3);
    } else if (mode == MULTIPLY) {
        Four old = widen((Quad){q[0], q[1], q[2]});
        float a = own[3] > 1.f ? 1.f : own[3];
        Four inv = {1.f - a, 1.f - a, 1.f - a, 0.f};
        Four mul = own * (1.f / 255.f);
        if (mul[0] > a) mul[0] = a;
        if (mul[1] > a) mul[1] = a;
        if (mul[2] > a) mul[2] = a;
        Quad v = narrow(old * (inv + mul) + .5001f);
        memcpy(q, &v, 3);
    } else composite_pixel(q, (Color){own[0] / 255., own[1] / 255., own[2] / 255.}, own[3], 1, 1, mode);
}
static inline void lay(const RenderJob *j, size_t at, Four own)
{
    if (j->layer) j->layer[at] = fine(own);
    else lay_on(j->im->data + 3 * at, own, j->ink.mode);
}

// The columns of samples that each pixel of a row lies on.
typedef struct {
    int first, count;  // those that show at all
    int taps;          // the most that one pixel lies on
    int *from;         // the first one for each pixel,
    float *share;      // as many shares,
    float *cover;      // and all of these together
    bool all;          // every pixel is covered
} Columns;

static void drop_columns(Columns *c)
{
    mem_free(c->from);
    mem_free(c->share);
    mem_free(c->cover);
}

static bool look_up_columns(Columns *c, int x0, int n, double lo, double hi, double origin, double step, int extent)
{
    int last = 0;
    *c = (Columns){.first = extent, .taps = 1, .all = true};
    for (int x = 0; x < n; ++x) {
        AxisSpan u = axis_span(x0 + x, lo, hi, origin, step, extent);
        if (!(u.scale > 0)) continue;
        const int from = (int)u.low, to = (int)ceil(u.high);
        if (from < c->first) c->first = from;
        if (to > last) last = to;
        if (to - from > c->taps) c->taps = to - from;
    }
    c->count = last - c->first;
    if (c->count <= 0) return true;
    c->from = mem_zero((size_t)n, sizeof *c->from);
    c->cover = mem_zero((size_t)n, sizeof *c->cover);
    c->share = mem_zero((size_t)n * (size_t)c->taps, sizeof *c->share);
    if (!c->from || !c->cover || !c->share) return false;
    for (int x = 0; x < n; ++x) {
        AxisSpan u = axis_span(x0 + x, lo, hi, origin, step, extent);
        if (!(u.scale > 0)) {
            c->all = false;
            continue;
        }  // a pixel beside the picture
        const int from = (int)u.low;
        c->from[x] = from - c->first;
        c->cover[x] = (float)((u.high - u.low) * u.scale);
        if (!(c->cover[x] > 1 - 1e-6f)) c->all = false;
        for (int i = from; i < u.high; ++i)
            c->share[(size_t)x * (size_t)c->taps + (size_t)(i - from)] =
                (float)((fmin(i + 1, u.high) - fmax(i, u.low)) * u.scale);
    }
    return true;
}

// Kernel A for samples of 8 and of 16 bits. The rows of samples that a row of
// pixels lies on are added up, each by its share, and then their columns. A
// picture on its side is stood up before. Like all readers it reduces a mask
// by itself, and the colours under it as if it were not there.
typedef struct {
    const RenderJob *job;
    const DecodedImage *img;
    double top, step;  // rows of pixels against rows of samples
    Columns c;
    int wide;     // numbers for a sum: without opacity 3, else 4
    bool plain;   // nothing of the page is seen through the picture
    size_t room;  // for each thread
    float *sums;
} Shrink;
enum { SHRINK_ROWS = 8 };

// The columns from one on to another.
static void add_samples(const Shrink *b, float *restrict sum, int r, int from, int to, float share, bool begin)
{
    const DecodedImage *img = b->img;
    const size_t at = (size_t)r * (size_t)img->w + (size_t)(b->c.first + from), n = 3 * (size_t)(to - from);
    const uint16_t *a = img->alpha ? img->alpha + at : NULL;
    sum += b->wide * from;
    if (b->wide == 3) {
        const float k = img->rgb8 ? share : share / 257;
        const Byte *restrict p = img->rgb8 ? img->rgb8 + 3 * at : NULL;
        const uint16_t *restrict q = img->rgb8 ? NULL : img->rgb + 3 * at;
        if (p && begin)
            for (size_t i = 0; i < n; ++i) sum[i] = p[i] * k;
        else if (p)
            for (size_t i = 0; i < n; ++i) sum[i] += p[i] * k;
        else if (begin)
            for (size_t i = 0; i < n; ++i) sum[i] = q[i] * k;
        else
            for (size_t i = 0; i < n; ++i) sum[i] += q[i] * k;
        return;
    }
    if (begin) memset(sum, 0, 4 * (size_t)(to - from) * sizeof *sum);
    const Color ink = b->job->ink.color;
    const Four plain = {(float)(255 * ink.r), (float)(255 * ink.g), (float)(255 * ink.b), 1};
    for (int i = 0; i < to - from; ++i, sum += 4) {
        Four c = plain;
        float k = a ? share * (1 / 65535.f) * (float)a[i] : share;
        if (!(k > 0)) continue;
        // The last sample may be followed by nothing.
        if (img->stencil) {
        } else if (img->rgb8) {
            const Byte *p = img->rgb8 + 3 * (at + (size_t)i);
            Quad v = i + 1 < to - from ? quad(p) : (Quad){p[0], p[1], p[2]};
            v[3] = 1;
            c = widen(v);
        } else {
            const uint16_t *p = img->rgb + 3 * (at + (size_t)i);
            c = (Four){p[0], p[1], p[2], 257} * (1 / 257.f);
        }
        c = four(sum) + c * k;
        memcpy(sum, &c, sizeof c);
    }
}

// A row of pixels, how much of each can be seen, and which of them at all.
typedef struct {
    int y, from, to;
    float rows;
    const float *clip;
    const Byte *levels;
} Shown;

// With constants for the last two, so that the loop goes away.
static inline __attribute__((always_inline)) void shrink_across(const Shrink *b, const float *sum, const Shown *s,
                                                                int taps, int wide)
{
    const RenderJob *j = b->job;
    const float *clip = s->clip, rows = s->rows;
    const Byte *calpha = s->levels;
    size_t at = (size_t)s->y * (size_t)j->im->w + (size_t)(j->wx0 + s->from);
    const float *share = b->c.share + (size_t)s->from * (size_t)b->c.taps;
    const bool plain = b->plain && rows > 1 - 1e-6f && (!calpha || row_all_255(calpha + s->from, s->to - s->from));
    for (int x = s->from; x < s->to; ++x, ++at, share += b->c.taps) {
        const float *p = sum + (size_t)wide * (size_t)b->c.from[x];
        Four own = four(p) * share[0];
        for (int t = 1; t < taps; ++t) own += four(p + wide * t) * share[t];
        if (plain) {
            // The byte behind them is overwritten next.
            Quad v = narrow(own + .5001f);
            memcpy(j->im->data + 3 * at, &v, x + 1 < s->to ? 4 : 3);
            continue;
        }
        if (wide == 3) own[3] = b->c.cover[x] * rows;
        float more = (float)j->ink.alpha;
        if (clip) more *= clip[x];
        else if (calpha) more *= calpha[x] * (1 / 255.f);
        own *= more;
        if (own[3] > 0) lay(j, at, own);
    }
}

static inline bool shown_pixel(const Shrink *b, const Shown *s, int x)
{ return b->c.cover[x] > 0 && (s->clip ? s->clip[x] > 0 : !s->levels || s->levels[x]); }

static bool shrink_rows(void *arg, int band, int slot)
{
    const Shrink *b = arg;
    const RenderJob *j = b->job;
    float *sum = b->sums + (size_t)slot * b->room;
    for (int i = band * SHRINK_ROWS; i < j->bh && i < (band + 1) * SHRINK_ROWS; ++i) {
        if (j->clip_alpha && !row_any_byte(j->clip_alpha + (size_t)i * (size_t)j->bw, j->bw)) continue;
        AxisSpan v = axis_span(j->wy0 + i, j->rect_bounds.y0, j->rect_bounds.y1, b->top, b->step, b->img->h);
        if (!(v.scale > 0)) continue;
        Shown s = {.y = j->wy0 + i, .to = j->bw, .rows = (float)((v.high - v.low) * v.scale)};
        s.clip = row_alpha(j, i, slot, &s.levels);
        while (s.from < s.to && !shown_pixel(b, &s, s.from)) ++s.from;
        while (s.from < s.to && !shown_pixel(b, &s, s.to - 1)) --s.to;
        if (s.from == s.to) continue;
        const int taps = b->c.taps, first = (int)v.low, one = b->c.from[s.from], other = b->c.from[s.to - 1];
        const int from = one < other ? one : other, limit = (one > other ? one : other) + taps;
        const int to = limit < b->c.count ? limit : b->c.count;
        for (int r = first; r < v.high; ++r)
            add_samples(b, sum, r, from, to, (float)((fmin(r + 1, v.high) - fmax(r, v.low)) * v.scale), r == first);
        if (b->wide == 3 && taps == 2) shrink_across(b, sum, &s, 2, 3);
        else if (b->wide == 3 && taps == 3) shrink_across(b, sum, &s, 3, 3);
        else if (b->wide == 3) shrink_across(b, sum, &s, taps, 3);
        else if (taps == 2) shrink_across(b, sum, &s, 2, 4);
        else if (taps == 3) shrink_across(b, sum, &s, 3, 4);
        else shrink_across(b, sum, &s, taps, 4);
    }
    return true;
}

// Rows become columns, in blocks that fit into the cache.
typedef struct {
    const Byte *from;
    Byte *to;
    size_t size;
    int w, h;
} Turn;
enum { TURN = 32 };

static inline __attribute__((always_inline)) void turn_block(const Turn *t, int x0, int y0, size_t size)
{
    const int x1 = x0 + TURN < t->w ? x0 + TURN : t->w, y1 = y0 + TURN < t->h ? y0 + TURN : t->h;
    for (int x = x0; x < x1; ++x) {
        const Byte *p = t->from + ((size_t)y0 * (size_t)t->w + (size_t)x) * size;
        Byte *q = t->to + ((size_t)x * (size_t)t->h + (size_t)y0) * size;
        for (int y = y0; y < y1; ++y, p += (size_t)t->w * size, q += size) memcpy(q, p, size);
    }
}

static bool turn_rows(void *arg, int band, int slot)
{
    (void)slot;
    const Turn *t = arg;
    for (int y = 0; y < t->h; y += TURN) {
        if (t->size == 1) turn_block(t, band * TURN, y, 1);
        else if (t->size == 2) turn_block(t, band * TURN, y, 2);
        else if (t->size == 3) turn_block(t, band * TURN, y, 3);
        else turn_block(t, band * TURN, y, 6);
    }
    return true;
}

static void *turned(Pool *pool, const void *from, size_t size, int w, int h)
{
    Turn t = {from, mem_new((size_t)w * (size_t)h, size), size, w, h};
    if (t.to) parallel(pool, (w + TURN - 1) / TURN, turn_rows, &t);
    return t.to;
}

// A soft mask in the size of a picture that fills all its pixels.
typedef struct {
    const Byte *sample;
    int across, down, w, h;  // samples, pixels
    double top, step;
    Columns c;
    size_t room;
    float *sums;
    Byte *out;
} Sheer;

static inline __attribute__((always_inline)) void sheer_across(const Sheer *b, const float *sum, Byte *out, int taps)
{
    const float *share = b->c.share;
    for (int x = 0; x < b->w; ++x, share += b->c.taps) {
        const float *p = sum + b->c.from[x];
        float own = .5f;
        for (int t = 0; t < taps; ++t) own += p[t] * share[t];
        out[x] = (Byte)own;
    }
}

static bool sheer_rows(void *arg, int band, int slot)
{
    const Sheer *b = arg;
    float *restrict sum = b->sums + (size_t)slot * b->room;
    for (int y = band * SHRINK_ROWS; y < b->h && y < (band + 1) * SHRINK_ROWS; ++y) {
        AxisSpan v = axis_span(y, 0, b->h, b->top, b->step, b->down);
        if (!(v.scale > 0)) continue;
        const int first = (int)v.low, n = b->c.count;
        for (int r = first; r < v.high; ++r) {
            const Byte *restrict p = b->sample + (size_t)r * (size_t)b->across + (size_t)b->c.first;
            const float k = (float)((fmin(r + 1, v.high) - fmax(r, v.low)) * v.scale);
            if (r == first)
                for (int i = 0; i < n; ++i) sum[i] = p[i] * k;
            else
                for (int i = 0; i < n; ++i) sum[i] += p[i] * k;
        }
        Byte *out = b->out + (size_t)y * (size_t)b->w;
        if (b->c.taps == 2) sheer_across(b, sum, out, 2);
        else if (b->c.taps == 3) sheer_across(b, sum, out, 3);
        else sheer_across(b, sum, out, b->c.taps);
    }
    return true;
}

static bool draw_veil(Pool *pool, const Byte *sample, int w, int h, Matrix m, Cutout *s)
{
    const bool turn = !m.a;
    const double wide = turn ? m.b : m.a, high = turn ? m.c : m.d;
    const double x = (turn ? h : w) / (turn ? high : wide), y = (turn ? w : h) / (turn ? wide : high);
    Sheer b = {.sample = sample,
               .across = turn ? h : w,
               .down = turn ? w : h,
               .w = s->w,
               .h = s->h,
               .top = turn ? m.f : m.f + m.d,
               .step = turn ? y : -y};
    Byte *own = NULL;
    if ((double)w * h + (double)s->w * s->h < 1 << 16) pool = NULL;
    if (turn && !(b.sample = own = turned(pool, sample, 1, w, h))) return false;
    bool ok = look_up_columns(&b.c, 0, s->w, 0, s->w, turn ? m.e + m.c : m.e, turn ? -x : x, b.across);
    b.out = s->veil = mem_zero((size_t)s->w * (size_t)s->h, 1);
    if (ok && b.out && b.c.count > 0) {
        b.room = (size_t)(b.c.count + b.c.taps) + 4;
        b.sums = mem_zero(b.room * (size_t)pool_threads(pool), sizeof *b.sums);
        ok = b.sums && parallel(pool, (b.h + SHRINK_ROWS - 1) / SHRINK_ROWS, sheer_rows, &b);
        mem_free(b.sums);
    }
    drop_columns(&b.c);
    mem_free(own);
    return ok && b.out;
}

static bool render_shrunk(Pool *pool, const RenderJob *j)
{
    const bool turn = j->is_transpose;
    const double left = turn ? j->top : j->left, step = turn ? j->sy : j->sx;
    DecodedImage own = *j->img;
    bool ok = true;
    if (turn) {
        own.w = j->img->h;
        own.h = j->img->w;
        if (own.rgb8) own.rgb8 = turned(pool, own.rgb8, 3, j->img->w, j->img->h);
        else if (own.rgb) own.rgb = turned(pool, own.rgb, 6, j->img->w, j->img->h);
        if (own.alpha) own.alpha = turned(pool, own.alpha, 2, j->img->w, j->img->h);
        ok = !j->img->rgb8 == !own.rgb8 && (own.rgb8 || !j->img->rgb == !own.rgb) && !j->img->alpha == !own.alpha;
    }
    Shrink b = {.job = j,
                .img = &own,
                .top = turn ? j->left : j->top,
                .step = turn ? j->sx : j->sy,
                .wide = own.alpha || own.stencil ? 4 : 3};
    ok = ok && look_up_columns(&b.c, j->wx0, j->bw, j->rect_bounds.x0, j->rect_bounds.x1, left, step, own.w);
    if (ok && b.c.count > 0) {
        // The pixels at the end may look beyond the last column.
        b.room = (size_t)(b.c.count + b.c.taps) * (size_t)b.wide + 4;
        size_t slots = (size_t)pool_threads(pool);
        if (b.room * slots > 1 << 24) {
            pool = NULL;
            slots = 1;
        }
        b.sums = mem_zero(b.room * slots, sizeof *b.sums);
        b.plain = b.wide == 3 && b.c.all && !j->extra_alpha && !j->veil && j->ink.alpha == 1 && j->ink.mode == NORMAL &&
                  !j->layer;
        ok = b.sums && parallel(pool, (j->bh + SHRINK_ROWS - 1) / SHRINK_ROWS, shrink_rows, &b);
        mem_free(b.sums);
    }
    drop_columns(&b.c);
    if (turn) {
        mem_free(own.rgb8);
        if (!j->img->rgb8) mem_free(own.rgb);
        mem_free(own.alpha);
    }
    return ok;
}

static bool render_bits_row(void *arg, int index, int slot)
{
    const BitJob *b = arg;
    const RenderJob *j = b->job;
    int y = j->wy0 + index;
    AxisSpan v = axis_span(y, j->rect_bounds.y0, j->rect_bounds.y1, b->origin, b->step, b->rows);
    if (!(v.scale > 0)) return true;
    double share, weight = weigh(v, &share);
    bool any = add_rows(b, slot, v.low, v.high, weight);
    if (!any && !(b->none[3] > 0)) return true;
    const uint32_t *total = b->totals + (size_t)slot * ((size_t)b->w + 2);
    const Byte *calpha;
    const float *clip = row_alpha(j, index, slot, &calpha);
    const float cover = (float)((v.high - v.low) * v.scale), each = (float)(share * b->across), all = 1 - 1e-6f;
    const bool opaque = b->none[3] * b->one[3] == 1 && cover > all && !clip && !calpha && j->ink.mode == NORMAL &&
                        !j->layer;
    const Four half = b->none + .5001f, more = b->one - b->none;
    size_t at = (size_t)y * (size_t)j->im->w + (size_t)j->wx0;
    for (int x = 0; x < j->bw; ++x, ++at) {
        float ones = any ? counted(total, b->stretches + x) * each : 0;
        if (opaque && b->shares[x] > all) {
            Four own = half + more * ones;
            Byte *q = j->im->data + 3 * at;
            for (int k = 0; k < 3; ++k) q[k] = (Byte)own[k];
            continue;
        }
        Four own = b->none * (cover * b->shares[x] - ones) + b->one * ones;
        if (clip) own *= clip[x];
        else if (calpha) own *= calpha[x] * (1.f / 255.f);
        if (own[3] > 0) lay(j, at, own);
    }
    return true;
}

// Exchange the bits under a mask with those so many places above them.
static inline uint64_t exchange(uint64_t v, int places, uint64_t mask)
{
    uint64_t t = (v ^ (v >> places)) & mask;
    return v ^ t ^ (t << places);
}

// Turn rows of bits into columns, eight by eight: first the bits of each two by
// two, then these blocks two by two, then those.
static Byte *turned_bits(const Byte *bits, size_t *stride, size_t w, size_t h)
{
    const size_t from = *stride, to = (h + 7) / 8;
    Byte *out = mem_zero((w + 7) / 8 * 8 * to + 8, 1);
    for (size_t y = 0; out && y < h; y += 8)
        for (size_t x = 0; x < (w + 7) / 8; ++x) {
            uint64_t v = 0;
            for (size_t i = 0; i < 8; ++i) v = v << 8 | (y + i < h ? bits[(y + i) * from + x] : 0);
            if (!v) continue;
            v = exchange(v, 7, UINT64_C(0x00aa00aa00aa00aa));
            v = exchange(v, 14, UINT64_C(0x0000cccc0000cccc));
            v = exchange(v, 28, UINT64_C(0x00000000f0f0f0f0));
            for (size_t i = 0; i < 8; ++i) out[(8 * x + i) * to + y / 8] = (Byte)(v >> (56 - 8 * i));
        }
    *stride = to;
    return out;
}

// Just below the middle between two levels, stay below it in single precision.
static float level_of(double c)
{
    double level = 255 * clamp01_i(c);
    return (float)(floor(level + .5) < floor(level + .5001) ? level - .0002 : level);
}

static void bits_close(BitJob *b)
{
    mem_free(b->turned);
    mem_free(b->sums);
    mem_free(b->totals);
    mem_free(b->stretches);
    mem_free(b->shares);
}

static bool bits_open(BitJob *b, const RenderJob *j, const DecodedImage *img, int slots)
{
    const bool turn = j->is_transpose;
    const int w = img->w, h = img->h, extent = turn ? h : w;
    const double origin = turn ? j->top : j->left, step = turn ? j->sy : j->sx;
    *b = (BitJob){.job = j,
                  .bits = img->bits,
                  .stride = img->stride,
                  .rows = turn ? w : h,
                  .origin = turn ? j->left : j->top,
                  .step = turn ? j->sx : j->sy,
                  .across = 1 / fabs(step)};
    Four colors[2];
    for (int v = 0; v < 2; ++v) {
        const uint16_t *two = img->two[v];
        Color c = j->ink.color;
        if (!img->stencil) c = (Color){two[0] * (1 / 65535.), two[1] * (1 / 65535.), two[2] * (1 / 65535.)};
        colors[v] = (Four){level_of(c.r), level_of(c.g), level_of(c.b), 1} * (float)(two[3] / 65535. * j->ink.alpha);
    }
    // Count what is seen, or the darker colour: there is less of it.
    const Four *p = colors, *q = colors + 1;
    bool one = p[0][3] != q[0][3] ? p[0][3] < q[0][3] : p[0][0] + p[0][1] + p[0][2] > q[0][0] + q[0][1] + q[0][2];
    b->flip = one ? 0 : ~UINT64_C(0);
    b->none = colors[!one];
    b->one = colors[one];

    int first = extent, last = 0;
    for (int x = 0; x < j->bw; ++x) {
        AxisSpan u = axis_span(j->wx0 + x, j->rect_bounds.x0, j->rect_bounds.x1, origin, step, extent);
        if (!(u.scale > 0)) continue;
        if (u.low < first) first = (int)u.low;
        if (u.high > last) last = (int)ceil(u.high);
    }
    if (first >= last) first = last = 0;
    first &= ~63;
    b->w = last - first;
    if (turn) b->bits = b->turned = turned_bits(b->bits, &b->stride, (size_t)w, (size_t)h);
    b->sums = mem_new((size_t)slots * ((size_t)b->w + 64), sizeof *b->sums);
    b->totals = mem_new((size_t)slots * ((size_t)b->w + 2), sizeof *b->totals);
    b->stretches = mem_new((size_t)j->bw, sizeof *b->stretches);
    b->shares = mem_new((size_t)j->bw, sizeof *b->shares);
    if (!b->bits || !b->sums || !b->totals || !b->stretches || !b->shares) return false;
    b->bits += first / 8;
    for (int x = 0; x < j->bw; ++x) {
        AxisSpan u = axis_span(j->wx0 + x, j->rect_bounds.x0, j->rect_bounds.x1, origin, step, extent);
        b->stretches[x] = u.scale > 0 ? stretch(u.low - first, u.high - first) : (Stretch){1, 1, 0, 0};
        b->shares[x] = (float)((u.high - u.low) * u.scale);
    }
    return true;
}

static bool render_bits(Pool *pool, const RenderJob *j)
{
    int threads = pool_threads(pool);
    BitJob b;
    bool ok = bits_open(&b, j, j->img, threads < 1 ? 1 : threads) && parallel(pool, j->bh, render_bits_row, &b);
    bits_close(&b);
    return ok;
}

// The mask of an upright picture. Like every other viewer we reduce a picture
// and its mask each for itself, so that a pixel gets the mean colour of all its
// samples through the mean of the mask. Colours that the mask hides shine
// through a little beside those that it shows.
struct Veil {
    RenderJob job;  // with the scale of the mask
    DecodedImage view;
    BitJob bits;         // of a mask with samples of one bit
    BilinCol *cols;      // of the mask of a smooth picture
    Stretch *stretches;  // else which columns a pixel takes
    float *parts;        // and one over their number
    int first, w;
    float *sums;     // w+2 for each thread
    float *rows;     // two rows of pixels for each thread, without the clips and with them
    AxisSpan *last;  // which samples the first of them holds
};

static void veil_bits(const BitJob *b, AxisSpan v, int slot, float *out)
{
    double share, weight = weigh(v, &share);
    bool any = add_rows(b, slot, v.low, v.high, weight);
    const uint32_t *total = b->totals + (size_t)slot * ((size_t)b->w + 2);
    const float each = (float)(share * b->across / ((v.high - v.low) * v.scale)), none = b->none[3],
                more = b->one[3] - none;
    for (int x = 0; x < b->job->bw; ++x) {
        if (!(b->shares[x] > 0)) out[x] = 0;
        else out[x] = any ? none + more * counted(total, b->stretches + x) * each / b->shares[x] : none;
    }
}

static void veil_samples(const Veil *l, AxisSpan v, int slot, float *out)
{
    const DecodedImage *m = &l->view;
    float *sum = l->sums + (size_t)slot * ((size_t)l->w + 2);
    const double each = 1 / (65535 * (v.high - v.low));
    memset(sum, 0, ((size_t)l->w + 2) * sizeof *sum);
    if (!l->job.is_transpose)
        for (int r = (int)v.low; r < v.high; ++r) {
            const uint16_t *a = m->alpha + (size_t)r * (size_t)m->w + l->first;
            const float weight = (float)((fmin(r + 1, v.high) - fmax(r, v.low)) * each);
            for (int i = 0; i < l->w; ++i) sum[i] += weight * (float)a[i];
        }
    else
        for (int i = 0; i < l->w; ++i) {
            const uint16_t *a = m->alpha + (size_t)(l->first + i) * (size_t)m->w;
            double t = 0;
            for (int c = (int)v.low; c < v.high; ++c) t += (fmin(c + 1, v.high) - fmax(c, v.low)) * a[c];
            sum[i] = (float)(t * each);
        }
    for (int x = 0; x < l->job.bw; ++x) {
        const Stretch *s = l->stretches + x;
        float t = s->before * sum[s->low - 1] + s->behind * sum[s->high];
        for (int i = s->low; i < s->high; ++i) t += sum[i];
        out[x] = t * l->parts[x];
    }
}

// The same between the middles of the samples, where the picture is smooth too.
static void veil_smooth(const Veil *l, int y, int slot, float *out)
{
    const RenderJob *j = &l->job;
    const DecodedMask *m = j->mask;
    float *sum = l->sums + (size_t)slot * ((size_t)l->w + 2);
    double v = fmax(0, fmin(m->h - 1, (j->id * (y + .5) + j->inf) * m->h - .5));
    const size_t top = (size_t)v, next = top + 1 < (size_t)m->h ? top + 1 : top, first = (size_t)l->first;
    const float part = (float)(v - (double)top);
    for (int i = 0; i < l->w; ++i) {
        float up = (float)mask_sample(m, first + (size_t)i, top), down = (float)mask_sample(m, first + (size_t)i, next);
        sum[i] = (up + (down - up) * part) * (1 / 65535.f);
    }
    memset(out, 0, (size_t)j->bw * sizeof *out);
    for (int x = j->k_in0; x < j->k_in1; ++x)
        out[x] = sum[l->cols[x].i0] * l->cols[x].w0 + sum[l->cols[x].i1] * l->cols[x].w1;
}

// How much of the picture is seen in each pixel of a row, apart from its own
// edges and opacity: as parts, or in levels, or neither if all of it is.
static const float *row_alpha(const RenderJob *j, int row, int slot, const Byte **levels)
{
    const size_t start = (size_t)row * (size_t)j->bw, bw = (size_t)j->bw;
    const float *clip = j->extra_alpha ? j->extra_alpha + start : NULL;
    const Byte *level = j->clip_alpha ? j->clip_alpha + start : NULL;
    const Veil *l = j->veil;
    *levels = l ? NULL : level;
    if (!l) return clip;
    float *out = l->rows + 2 * (size_t)slot * bw, *cut = out + bw;
    if (l->cols) veil_smooth(l, j->wy0 + row, slot, out);
    else {
        const bool turn = j->is_transpose;
        AxisSpan v = axis_span(j->wy0 + row, j->rect_bounds.y0, j->rect_bounds.y1, turn ? l->job.left : l->job.top,
                               turn ? l->job.sx : l->job.sy, turn ? l->view.w : l->view.h),
                 *last = l->last + slot;
        // A part of one sample is like the whole of it.
        if (v.high > v.low && v.high <= floor(v.low) + 1) v.high = 1 + (v.low = floor(v.low));
        if (!(v.scale > 0)) memset(out, 0, bw * sizeof *out);
        else if (!(last->scale > 0) || v.low != last->low || v.high != last->high) {
            if (l->view.bits) veil_bits(&l->bits, v, slot, out);
            else veil_samples(l, v, slot, out);
        }
        *last = v;
    }
    if (clip)
        for (size_t x = 0; x < bw; ++x) cut[x] = out[x] * clip[x];
    else if (level)
        for (size_t x = 0; x < bw; ++x) cut[x] = out[x] * (float)level[x] * (1 / 255.f);
    return clip || level ? cut : out;
}

// A mask as a stencil.
static DecodedImage view_mask(const DecodedMask *mask)
{
    DecodedImage v = {
        .w = mask->w, .h = mask->h, .stencil = true, .alpha = mask->alpha, .bits = mask->bits, .stride = mask->stride};
    for (int i = 0; i < 2; ++i) v.two[i][3] = mask->two[i];
    return v;
}

static void veil_close(Veil *l)
{
    if (l->view.bits) bits_close(&l->bits);
    mem_free(l->cols);
    mem_free(l->stretches);
    mem_free(l->parts);
    mem_free(l->sums);
    mem_free(l->rows);
    mem_free(l->last);
}

static bool smooth_columns(Veil *l, int slots)
{
    const RenderJob *j = &l->job;
    const int w = l->view.w;
    int first = w, last = 0;
    l->cols = mem_new((size_t)j->bw, sizeof *l->cols);
    if (!l->cols) return false;
    for (int x = j->k_in0; x < j->k_in1; ++x) {
        double u = fmax(0, fmin(w - 1, (j->ia * (j->wx0 + x + .5) + j->ie) * w - .5));
        int i = (int)u;
        l->cols[x] = (BilinCol){.i0 = i, .i1 = i + 1 < w ? i + 1 : i, .w0 = (float)(i + 1 - u), .w1 = (float)(u - i)};
        if (i < first) first = i;
        if (l->cols[x].i1 >= last) last = l->cols[x].i1 + 1;
    }
    for (int x = j->k_in0; x < j->k_in1; ++x) {
        l->cols[x].i0 -= first;
        l->cols[x].i1 -= first;
    }
    l->first = first;
    l->w = last > first ? last - first : 0;
    l->sums = mem_new((size_t)slots * ((size_t)l->w + 2), sizeof *l->sums);
    return l->sums != NULL;
}

// The scale of the job is that of the mask.
static bool veil_open(Veil *l, const RenderJob *j, bool smooth, int slots)
{
    *l = (Veil){.job = *j, .view = view_mask(j->mask)};
    l->job.ink = (Ink){.alpha = 1};
    l->rows = mem_new(2 * (size_t)slots * (size_t)j->bw, sizeof *l->rows);
    l->last = mem_zero((size_t)slots, sizeof *l->last);
    if (!l->rows || !l->last) return false;
    if (smooth) return smooth_columns(l, slots);
    if (l->view.bits) return bits_open(&l->bits, &l->job, &l->view, slots);
    const bool turn = j->is_transpose;
    const int extent = turn ? l->view.h : l->view.w;
    const double origin = turn ? j->top : j->left, step = turn ? j->sy : j->sx;
    int first = extent, last = 0;
    l->stretches = mem_new((size_t)j->bw, sizeof *l->stretches);
    l->parts = mem_new((size_t)j->bw, sizeof *l->parts);
    if (!l->stretches || !l->parts) return false;
    for (int again = 0; again < 2; ++again) {
        for (int x = 0; x < j->bw; ++x) {
            AxisSpan u = axis_span(j->wx0 + x, j->rect_bounds.x0, j->rect_bounds.x1, origin, step, extent);
            if (again) {
                bool seen = u.high > u.low;
                l->stretches[x] = seen ? stretch(u.low - first, u.high - first) : (Stretch){1, 1, 0, 0};
                l->parts[x] = seen ? (float)(1 / (u.high - u.low)) : 0;
            } else if (u.high > u.low) {
                if (u.low < first) first = (int)u.low;
                if (u.high > last) last = (int)ceil(u.high);
            }
        }
        if (first >= last) first = last = 0;
    }
    l->first = first;
    l->w = last - first;
    l->sums = mem_new((size_t)slots * ((size_t)l->w + 2), sizeof *l->sums);
    return l->sums != NULL;
}

typedef struct {
    double xlo, xhi, x0, y0, slope, sign;
} SlabEdge;

static inline int slab_build_edges(const Poly *slab, double y_ref, SlabEdge es[12])
{
    int ne = 0, n = slab->n;
    V2 a = slab->v[n - 1];
    for (int i = 0; i < n; ++i) {
        V2 b = slab->v[i];
        double dx = b.x - a.x;
        if (fabs(dx) > 1e-15) {
            es[ne++] = (SlabEdge){.xlo = dx > 0 ? a.x : b.x,
                                  .xhi = dx > 0 ? b.x : a.x,
                                  .x0 = a.x,
                                  .y0 = a.y - y_ref,
                                  .slope = (b.y - a.y) / dx,
                                  .sign = dx > 0 ? 1.0 : -1.0};
        }
        a = b;
    }
    return ne;
}

// Exact Green's-theorem area of convex polygon `slab` intersected with vertical strip [uL, uR].
static inline double slab_strip_area(const SlabEdge *es, int ne, double uL, double uR)
{
    double sum = 0.0;
    for (int e = 0; e < ne; ++e) {
        double lo = es[e].xlo > uL ? es[e].xlo : uL;
        double hi = es[e].xhi < uR ? es[e].xhi : uR;
        if (hi > lo) {
            double um = 0.5 * (lo + hi);
            double ym = es[e].y0 + (um - es[e].x0) * es[e].slope;
            sum += es[e].sign * (hi - lo) * ym;
        }
    }
    return fabs(sum);
}

typedef struct {
    bool valid;
    V2 d[4];  // CCW offsets from pixel corner (px0, py0): d[0]=bottom, d[1]=right, d[2]=top, d[3]=left
    double r0_xy, r0_yx, r0_sgn;
    bool r0_hx;
    double r1_xy, r1_yx, r1_sgn;
    bool r1_hx;
    double l1_xy, l1_yx, l1_sgn;
    bool l1_hx;
    double l0_xy, l0_yx, l0_sgn;
    bool l0_hx;
} PgramTmpl;

static void pgram_init(PgramTmpl *pg, double ax, double bx, double cx, double dx)
{
    *pg = (PgramTmpl){0};
    V2 c[4] = {{0, 0}, {ax, bx}, {ax + cx, bx + dx}, {cx, dx}};
    int bot = 0;
    for (int i = 1; i < 4; ++i)
        if (c[i].y < c[bot].y) bot = i;
    V2 d0 = c[bot], d1 = c[(bot + 1) & 3], d2 = c[(bot + 2) & 3], d3 = c[(bot + 3) & 3];
    if ((d1.x - d0.x) * (d3.y - d0.y) - (d1.y - d0.y) * (d3.x - d0.x) < 0.0) {
        V2 tmp = d1;
        d1 = d3;
        d3 = tmp;
    }
    if (d1.y - d0.y <= 1e-9 || d2.y - d1.y <= 1e-9 || d3.y - d0.y <= 1e-9 || d2.y - d3.y <= 1e-9) return;
    pg->valid = true;
    pg->d[0] = d0;
    pg->d[1] = d1;
    pg->d[2] = d2;
    pg->d[3] = d3;
    // R0: d0 -> d1 (CCW up)
    double dx0 = d1.x - d0.x, dy0 = d1.y - d0.y;
    pg->r0_xy = dx0 / dy0;
    pg->r0_hx = fabs(dx0) > 1e-12;
    if (pg->r0_hx) {
        pg->r0_yx = dy0 / dx0;
        pg->r0_sgn = dx0 > 0 ? 1.0 : -1.0;
    }
    // R1: d1 -> d2 (CCW up)
    double dx1 = d2.x - d1.x, dy1 = d2.y - d1.y;
    pg->r1_xy = dx1 / dy1;
    pg->r1_hx = fabs(dx1) > 1e-12;
    if (pg->r1_hx) {
        pg->r1_yx = dy1 / dx1;
        pg->r1_sgn = dx1 > 0 ? 1.0 : -1.0;
    }
    // L1: d2 -> d3 (CCW down; bottom endpoint is d3, top is d2)
    double dxl1 = d3.x - d2.x, dyl1 = d3.y - d2.y;
    pg->l1_xy = dxl1 / dyl1;
    pg->l1_hx = fabs(dxl1) > 1e-12;
    if (pg->l1_hx) {
        pg->l1_yx = dyl1 / dxl1;
        pg->l1_sgn = dxl1 > 0 ? 1.0 : -1.0;
    }
    // L0: d3 -> d0 (CCW down; bottom endpoint is d0, top is d3)
    double dxl0 = d0.x - d3.x, dyl0 = d0.y - d3.y;
    pg->l0_xy = dxl0 / dyl0;
    pg->l0_hx = fabs(dxl0) > 1e-12;
    if (pg->l0_hx) {
        pg->l0_yx = dyl0 / dxl0;
        pg->l0_sgn = dxl0 > 0 ? 1.0 : -1.0;
    }
}

// Clip a CCW parallelogram (v0..v3) to horizontal band [yA, yB] directly into
// SlabEdge[5] with ZERO poly_clip and ZERO divisions.
static inline int pgram_band_edges(const PgramTmpl *pg, V2 v0, V2 v1, V2 v2, V2 v3, double yA, double yB,
                                   SlabEdge es[5], double *out_ul, double *out_ur, double *out_xl_bot,
                                   double *out_xr_bot, double *out_xl_top, double *out_xr_top)
{
    int ne = 0;
    double ul = 1e30, ur = -1e30;
    double ya, yb, xa, xb;
    // R0: [v0.y, v1.y]
    ya = yA > v0.y ? yA : v0.y;
    yb = yB < v1.y ? yB : v1.y;
    if (yb > ya) {
        xa = v0.x + (ya - v0.y) * pg->r0_xy;
        xb = v0.x + (yb - v0.y) * pg->r0_xy;
        double lo = xa < xb ? xa : xb, hi = xa < xb ? xb : xa;
        if (lo < ul) ul = lo;
        if (hi > ur) ur = hi;
        if (pg->r0_hx) es[ne++] = (SlabEdge){lo, hi, xa, ya - yA, pg->r0_yx, pg->r0_sgn};
    }
    // R1: [v1.y, v2.y]
    ya = yA > v1.y ? yA : v1.y;
    yb = yB < v2.y ? yB : v2.y;
    if (yb > ya) {
        xa = v1.x + (ya - v1.y) * pg->r1_xy;
        xb = v1.x + (yb - v1.y) * pg->r1_xy;
        double lo = xa < xb ? xa : xb, hi = xa < xb ? xb : xa;
        if (lo < ul) ul = lo;
        if (hi > ur) ur = hi;
        if (pg->r1_hx) es[ne++] = (SlabEdge){lo, hi, xa, ya - yA, pg->r1_yx, pg->r1_sgn};
    }
    // L1: [v3.y, v2.y]
    ya = yA > v3.y ? yA : v3.y;
    yb = yB < v2.y ? yB : v2.y;
    if (yb > ya) {
        xa = v3.x + (ya - v3.y) * pg->l1_xy;
        xb = v3.x + (yb - v3.y) * pg->l1_xy;
        double lo = xa < xb ? xa : xb, hi = xa < xb ? xb : xa;
        if (lo < ul) ul = lo;
        if (hi > ur) ur = hi;
        if (pg->l1_hx) es[ne++] = (SlabEdge){lo, hi, xa, ya - yA, pg->l1_yx, pg->l1_sgn};
    }
    // L0: [v0.y, v3.y]
    ya = yA > v0.y ? yA : v0.y;
    yb = yB < v3.y ? yB : v3.y;
    if (yb > ya) {
        xa = v0.x + (ya - v0.y) * pg->l0_xy;
        xb = v0.x + (yb - v0.y) * pg->l0_xy;
        double lo = xa < xb ? xa : xb, hi = xa < xb ? xb : xa;
        if (lo < ul) ul = lo;
        if (hi > ur) ur = hi;
        if (pg->l0_hx) es[ne++] = (SlabEdge){lo, hi, xa, ya - yA, pg->l0_yx, pg->l0_sgn};
    }
    double xl_t = 0.0, xr_t = 0.0;
    if (v2.y > yB) {
        xl_t = (yB <= v3.y) ? (v0.x + (yB - v0.y) * pg->l0_xy) : (v3.x + (yB - v3.y) * pg->l1_xy);
        xr_t = (yB <= v1.y) ? (v0.x + (yB - v0.y) * pg->r0_xy) : (v1.x + (yB - v1.y) * pg->r1_xy);
        if (xr_t > xl_t) es[ne++] = (SlabEdge){xl_t, xr_t, xl_t, yB - yA, 0.0, -1.0};
    }
    if (out_xl_bot && v0.y <= yA && v2.y > yB) {
        *out_xl_bot = (yA <= v3.y) ? (v0.x + (yA - v0.y) * pg->l0_xy) : (v3.x + (yA - v3.y) * pg->l1_xy);
        *out_xr_bot = (yA <= v1.y) ? (v0.x + (yA - v0.y) * pg->r0_xy) : (v1.x + (yA - v1.y) * pg->r1_xy);
        *out_xl_top = xl_t;
        *out_xr_top = xr_t;
    }
    *out_ul = ul;
    *out_ur = ur;
    return ne;
}

// Kernel C: General Affine (Rotated / Skewed — exact area of a convex polygon within each texel)
// Scans that were put straight are slanted a little, and most of such a page is
// paper. From pixel x on, how many lie on samples of one kind: up to 32, or none.
typedef struct {
    const Byte *bits;
    size_t stride;
    double w, h;
    int most;
} Paper;

static Paper paper_of(const RenderJob *j, const Byte *bits, size_t stride, int w, int h)
{
    const double step = fabs(j->ia) * w;
    int most = step > 0 && 50 / step < 32 ? (int)(50 / step) & ~7 : 32;
    return (Paper){bits, stride, w, h, most};
}

static int alike_pixels(const RenderJob *j, const Paper *p, int x, int y, int room, int *which)
{
    for (int n = p->most < room ? p->most : room & ~7; n >= 8; n = n > 8 ? 8 : 0) {
        const double a = n * j->ia, b = n * j->ib, s = j->ia * x + j->ic * y + j->ie,
                     t = j->ib * x + j->id * y + j->inf;
        const double s0 = (s + (a < 0 ? a : 0) + (j->ic < 0 ? j->ic : 0)) * p->w,
                     s1 = (s + (a > 0 ? a : 0) + (j->ic > 0 ? j->ic : 0)) * p->w;
        const double t0 = (t + (b < 0 ? b : 0) + (j->id < 0 ? j->id : 0)) * p->h,
                     t1 = (t + (b > 0 ? b : 0) + (j->id > 0 ? j->id : 0)) * p->h;
        if (!(s0 >= 0 && s1 <= p->w && t0 >= 0 && t1 <= p->h)) continue;
        const int i1 = (int)s1, j1 = (int)t1;
        *which = alike(p->bits, p->stride, (int)s0, i1 < p->w ? i1 : i1 - 1, (int)t0, j1 < p->h ? j1 : j1 - 1);
        if (*which >= 0) return n;
    }
    return 0;
}

// What a pixel gets of samples: the colours times opacity, the opacity, and what
// a mask with the same samples lets through.
typedef struct {
    double r, g, b, a, hole;
} Mix;

static inline void mix_sample(const DecodedImage *img, const DecodedMask *hole, Color ink, int row, int col,
                              double weight, Mix *m)
{
    const size_t at = (size_t)row * (size_t)img->w + (size_t)col;
    if (img->stencil || img->bits || img->alpha) {
        double r, g, b, a;
        fetch_texel(img, ink, col, row, &r, &g, &b, &a);
        a *= weight;
        m->r += a * r;
        m->g += a * g;
        m->b += a * b;
        m->a += a;
    } else if (img->rgb8) {
        const Byte *c = img->rgb8 + 3 * at;
        const double each = weight * (1 / 255.);
        m->r += c[0] * each;
        m->g += c[1] * each;
        m->b += c[2] * each;
        m->a += weight;
    } else {
        const uint16_t *c = img->rgb + 3 * at;
        const double each = weight * (1 / 65535.);
        m->r += c[0] * each;
        m->g += c[1] * each;
        m->b += c[2] * each;
        m->a += weight;
    }
    if (hole) m->hole += mask_sample(hole, (size_t)col, (size_t)row) * (weight * (1 / 65535.));
}

// The same for samples side by side that weigh the same.
static inline void mix_samples(const DecodedImage *img, const DecodedMask *hole, Color ink, int row, int from, int to,
                               double weight, Mix *m)
{
    if (img->stencil || img->bits || img->alpha) {
        for (int i = from; i < to; ++i) mix_sample(img, NULL, ink, row, i, weight, m);
    } else {
        const size_t at = (size_t)row * (size_t)img->w + (size_t)from, n = (size_t)(to - from);
        const double each = weight * (img->rgb8 ? 1 / 255. : 1 / 65535.);
        uint64_t r = 0, g = 0, b = 0;
        if (img->rgb8)
            for (const Byte *c = img->rgb8 + 3 * at, *end = c + 3 * n; c < end; c += 3) {
                r += c[0];
                g += c[1];
                b += c[2];
            }
        else
            for (const uint16_t *c = img->rgb + 3 * at, *end = c + 3 * n; c < end; c += 3) {
                r += c[0];
                g += c[1];
                b += c[2];
            }
        m->r += (double)r * each;
        m->g += (double)g * each;
        m->b += (double)b * each;
        m->a += (double)n * weight;
    }
    if (hole) {
        uint64_t a = 0;
        for (int i = from; i < to; ++i) a += mask_sample(hole, (size_t)i, (size_t)row);
        m->hole += (double)a * (weight / 65535);
    }
}

// Add up the samples under a pixel by the area that it takes of each. The pixel
// is given in the unit square of the picture: its first corner, its outline cut
// to the picture, not needed if the whole pixel is in it, and the box of that.
static inline __attribute__((always_inline)) Mix polygon_sum(const RenderJob *j, const DecodedImage *img,
                                                             const DecodedMask *hole, const PgramTmpl *pg, V2 at,
                                                             const Poly *q, Box seen, double area, bool whole)
{
    Mix sum = {0};
    int W = img->w, H = img->h;
    double det = j->abs_det;
    const Color ink = j->ink.color;
    int i0 = (int)floor(seen.x0 * W), i1 = (int)ceil(seen.x1 * W) - 1;
    int j0 = (int)floor(seen.y0 * H), j1 = (int)ceil(seen.y1 * H) - 1;
    if (i0 < 0) i0 = 0;
    if (i1 >= W) i1 = W - 1;
    if (j0 < 0) j0 = 0;
    if (j1 >= H) j1 = H - 1;
    if (i0 > i1) i1 = i0;
    if (j0 > j1) j1 = j0;

    if ((i0 == i1 && j0 == j1) || (img->bits && !hole && alike(img->bits, img->stride, i0, i1, j0, j1) >= 0)) {
        mix_sample(img, hole, ink, j0, i0, area, &sum);
        return sum;
    }

    double wscale = det / ((double)W * (double)H);
    bool use_pg = whole && pg->valid;
    V2 pv0 = {0}, pv1 = {0}, pv2 = {0}, pv3 = {0};
    Poly quv = {0};
    if (use_pg) {
        V2 o = {at.x * W, at.y * H};
        pv0 = (V2){o.x + pg->d[0].x, o.y + pg->d[0].y};
        pv1 = (V2){o.x + pg->d[1].x, o.y + pg->d[1].y};
        pv2 = (V2){o.x + pg->d[2].x, o.y + pg->d[2].y};
        pv3 = (V2){o.x + pg->d[3].x, o.y + pg->d[3].y};
    } else {
        quv.n = q->n;
        for (int vi = 0; vi < q->n; ++vi) quv.v[vi] = (V2){q->v[vi].x * W, q->v[vi].y * H};
    }

    for (int r = j0; r <= j1; ++r) {
        double ul, ur;
        int c0, c1, in0, in1;
        SlabEdge es[12];
        int ne;
        if (use_pg) {
            double xl_b = 0.0, xr_b = -1.0, xl_t = 0.0, xr_t = -1.0;
            ne = pgram_band_edges(pg, pv0, pv1, pv2, pv3, (double)r, (double)(r + 1), es, &ul, &ur, &xl_b, &xr_b, &xl_t,
                                  &xr_t);
            if (ur <= ul || ne == 0) continue;
            c0 = (int)floor(ul);
            c1 = (int)ceil(ur) - 1;
            if (c0 < 0) c0 = 0;
            if (c1 >= W) c1 = W - 1;
            in0 = c1 + 1;
            in1 = c0;
            if (xl_b <= xr_b && xl_t <= xr_t) {
                double a_in = xl_b > xl_t ? xl_b : xl_t;
                double b_in = xr_b < xr_t ? xr_b : xr_t;
                if (b_in > a_in) {
                    in0 = (int)ceil(a_in);
                    in1 = (int)floor(b_in);
                    if (in0 < c0) in0 = c0;
                    if (in1 > c1 + 1) in1 = c1 + 1;
                }
            }
        } else {
            Poly slab, tmp;
            poly_clip(&quv, &tmp, 1, 1, (double)r);
            poly_clip(&tmp, &slab, 1, -1, (double)(r + 1));
            if (slab.n < 3) continue;
            ul = ur = slab.v[0].x;
            double ul_top = 1e30, ur_top = -1e30, ul_bot = 1e30, ur_bot = -1e30;
            for (int vi = 0; vi < slab.n; ++vi) {
                double vx = slab.v[vi].x, vy = slab.v[vi].y;
                if (vx < ul) ul = vx;
                if (vx > ur) ur = vx;
                if (fabs(vy - r) <= 1e-9) {
                    if (vx < ul_top) ul_top = vx;
                    if (vx > ur_top) ur_top = vx;
                }
                if (fabs(vy - (r + 1)) <= 1e-9) {
                    if (vx < ul_bot) ul_bot = vx;
                    if (vx > ur_bot) ur_bot = vx;
                }
            }
            c0 = (int)floor(ul);
            c1 = (int)ceil(ur) - 1;
            if (c0 < 0) c0 = 0;
            if (c1 >= W) c1 = W - 1;
            in0 = c1 + 1;
            in1 = c0;
            if (ul_top <= ur_top && ul_bot <= ur_bot) {
                double a_in = fmax(ul_top, ul_bot), b_in = fmin(ur_top, ur_bot);
                if (b_in > a_in) {
                    in0 = (int)ceil(a_in);
                    in1 = (int)floor(b_in);
                    if (in0 < c0) in0 = c0;
                    if (in1 > c1 + 1) in1 = c1 + 1;
                }
            }
            ne = (in0 > c0 || in1 <= c1) ? slab_build_edges(&slab, (double)r, es) : 0;
        }
        if (in1 > in0) mix_samples(img, hole, ink, r, in0, in1, wscale, &sum);
        for (int i = c0; i <= c1; ++i) {
            if (i == in0 && in1 > in0) {
                i = in1 - 1;
                continue;
            }
            double cell = slab_strip_area(es, ne, (double)i, (double)(i + 1));
            if (cell > 0) mix_sample(img, hole, ink, r, i, cell * wscale, &sum);
        }
    }
    return sum;
}

static bool affine_pixels(RenderJob *j, int row_idx, int from, int to)
{
    int y = j->wy0 + row_idx;
    Box b = j->rect_bounds;
    double py0 = fmax(y, b.y0), py1 = fmin(y + 1, b.y1);
    if (py1 <= py0) return true;

    const DecodedImage *img = j->img;
    const DecodedImage mask = j->mask ? view_mask(j->mask) : (DecodedImage){0};
    const float *ealpha = j->extra_alpha ? j->extra_alpha + (size_t)row_idx * (size_t)j->bw : NULL;
    const Byte *calpha = j->clip_alpha ? j->clip_alpha + (size_t)row_idx * (size_t)j->bw : NULL;
    double dy_px = py1 - py0;
    const bool same = mask.w == img->w && mask.h == img->h && !img->bits;
    PgramTmpl pg = {0}, pg_mask = {0};
    pgram_init(&pg, j->ia * img->w, j->ib * img->h, j->ic * dy_px * img->w, j->id * dy_px * img->h);
    if (mask.w && !same)
        pgram_init(&pg_mask, j->ia * mask.w, j->ib * mask.h, j->ic * dy_px * mask.w, j->id * dy_px * mask.h);
    const bool solid = !ealpha && !calpha && !j->layer && j->ink.alpha == 1 && j->ink.mode == NORMAL;
    const DecodedImage *sheet = mask.w ? &mask : img;
    const Paper paper = paper_of(j, sheet->bits, sheet->stride, sheet->w, sheet->h);
    int look = dy_px == 1 && sheet->bits && paper.most ? from
                                                       : to;  // the pixel from which on it is worth looking for paper

    double wide = 0;
    V2 corner[4] = {{0, 0}};
    Box span = {0};
    for (int k = from; k < to; ++k) {
        if (k >= look) {
            int which = 0, n = j->wx0 + k >= b.x0
                                   ? alike_pixels(j, &paper, j->wx0 + k, y, (int)fmin(to, b.x1 - j->wx0) - k, &which)
                                   : 0;
            if (mask.w && n && mask.two[which][3]) n = 0;
            if (!n) look = k + 8;
            else {
                const uint16_t *two = mask.w ? NULL : img->two[which];
                const Color ink = j->ink.color;
                if (two && two[3]) {
                    const double a = two[3] * (1 / 65535.), v = a * (1 / 65535.);
                    const Color c = img->stencil ? (Color){a * ink.r, a * ink.g, a * ink.b}
                                                 : (Color){v * two[0], v * two[1], v * two[2]};
                    if (solid && two[3] == 65535) {
                        set_down(j, j->wx0 + k, y, c, a, 1);
                        Byte *q = j->im->data + 3 * ((size_t)y * (size_t)j->im->w + (size_t)(j->wx0 + k));
                        for (int i = 3; i < 3 * n; ++i) q[i] = q[i - 3];
                    } else
                        for (int i = k; i < k + n; ++i)
                            set_down(j, j->wx0 + i, y, c, a, row_clip_cov(ealpha, calpha, i));
                }
                k += n - 1;
                continue;
            }
        }
        double clip_cov = row_clip_cov(ealpha, calpha, k);
        if (clip_cov <= 0) continue;
        int x = j->wx0 + k;
        double px0 = fmax(x, b.x0), px1 = fmin(x + 1, b.x1);
        if (px1 <= px0) continue;

        // The corners of the pixel in the unit square of the picture, from the first one
        if (px1 - px0 != wide) {
            wide = px1 - px0;
            corner[1] = (V2){j->ia * wide, j->ib * wide};
            corner[3] = (V2){j->ic * dy_px, j->id * dy_px};
            corner[2] = (V2){corner[1].x + corner[3].x, corner[1].y + corner[3].y};
            span = (Box){0, 0, 0, 0};
            for (int i = 1; i < 4; ++i)
                span = (Box){fmin(span.x0, corner[i].x), fmin(span.y0, corner[i].y), fmax(span.x1, corner[i].x),
                             fmax(span.y1, corner[i].y)};
        }
        const V2 at = {j->ia * px0 + j->ic * py0 + j->ie, j->ib * px0 + j->id * py0 + j->inf};
        Box seen = {at.x + span.x0, at.y + span.y0, at.x + span.x1, at.y + span.y1};
        if (seen.x1 <= 0 || seen.x0 >= 1 || seen.y1 <= 0 || seen.y0 >= 1) continue;
        const bool inside = seen.x0 >= 0 && seen.x1 <= 1 && seen.y0 >= 0 && seen.y1 <= 1, whole = inside && wide == 1;
        Poly q, t;
        q.n = 0;
        if (!whole || !pg.valid || (mask.w && !same && !pg_mask.valid)) {
            q.n = 4;
            for (int i = 0; i < 4; ++i) q.v[i] = (V2){at.x + corner[i].x, at.y + corner[i].y};
        }
        if (!inside) {
            poly_clip(&q, &t, 0, 1, 0.0);
            poly_clip(&t, &q, 0, -1, 1.0);
            poly_clip(&q, &t, 1, 1, 0.0);
            poly_clip(&t, &q, 1, -1, 1.0);
            if (q.n < 3) continue;
            seen = (Box){q.v[0].x, q.v[0].y, q.v[0].x, q.v[0].y};
            for (int i = 1; i < q.n; ++i)
                seen = (Box){fmin(seen.x0, q.v[i].x), fmin(seen.y0, q.v[i].y), fmax(seen.x1, q.v[i].x),
                             fmax(seen.y1, q.v[i].y)};
            if (!nonempty(seen)) continue;
        }
        const double area = inside ? wide * dy_px : poly_area(&q) * j->abs_det;
        // As in an upright picture, the mean of the mask counts.
        double hole = 0;
        if (mask.w && !same) {
            hole = polygon_sum(j, &mask, NULL, &pg_mask, at, &q, seen, area, whole).a;
            if (!(hole > 0)) continue;
        }
        Mix sum = polygon_sum(j, img, same ? j->mask : NULL, &pg, at, &q, seen, area, whole);
        if (mask.w) clip_cov = area > 0 ? clip_cov * fmin(1, (same ? sum.hole : hole) / area) : 0;
        set_down(j, x, y, (Color){sum.r, sum.g, sum.b}, sum.a, clip_cov);
    }
    return true;
}

static bool render_affine_row(void *arg, int row, int slot)
{
    (void)slot;
    RenderJob *j = arg;
    return affine_pixels(j, row, 0, j->bw);
}

// Kernel C without a mask, a block of pixels at a time. By Green's theorem the
// integral of the samples over a pixel is that of their running totals, added up
// from the left, along its border by height. Pixels side by side share a border,
// and from one column of samples to the next the totals are a straight line.
typedef double Total __attribute__((vector_size(32), aligned(8)));  // r, g, b by opacity, and opacity
typedef struct {
    double u, v, du, dv, per;
} Side;                                        // of a pixel, seen downwards
enum { SLANT_BLOCK = 64, SLANT_ROOM = 4096 };  // pixels, samples

typedef struct {
    RenderJob *job;
    double u, v, ux, uy, vx, vy;  // the page's corner among the samples, and what a pixel right or down adds
    Side right, down;             // the upper and the left side of a pixel
    double upper, beside;         // what their integrals weigh
    int x0, y0, x1, y1;           // the pixels that no clip cuts
    int size, across;             // pixels of a block, blocks side by side
    int wide, high;               // samples under a block, at most
    Total two[2];                 // what samples of one bit add
    Total *totals;                // for each thread
    bool plain;
} SlantJob;

static Side side(double du, double dv)
{
    if (dv < 0) return (Side){du, dv, -du, -dv, -1 / dv};
    return (Side){0, 0, du, dv, dv > 0 ? 1 / dv : 0};
}

// The mean of the totals of a row between two places.
static inline Total mean_total(const Total *t, double a, double b)
{
    int i = (int)a, k = (int)b;
    if (i == k) return t[i] + (t[i + 1] - t[i]) * (.5 * (a + b) - i);
    if (i > k) {
        double c = a;
        int n = i;
        a = b;
        b = c;
        i = k;
        k = n;
    }
    Total first = t[i] + (t[i + 1] - t[i]) * (a - i), last = t[k] + (t[k + 1] - t[k]) * (b - k);
    Total sum = (first + t[i + 1]) * (i + 1 - a) + (t[k] + last) * (b - k);
    for (++i; i < k; ++i) sum += t[i] + t[i + 1];
    return sum * (.5 / (b - a));
}

// The integral of the totals along a side by height, downwards.
static inline Total along(const Total *t, size_t next, double u, double v, const Side *s)
{
    u += s->u;
    v += s->v;
    const double end = v + s->dv;
    double from = v, a = u;
    int r = (int)v;
    Total sum = {0};
    for (t += (size_t)r * next; r + 1 < end; ++r, t += next) {
        double part = (r + 1 - v) * s->per, b = u + s->du * (part < 1 ? part : 1);
        sum += mean_total(t, a, b) * (r + 1 - from);
        from = r + 1;
        a = b;
    }
    return sum + mean_total(t, a, u + s->du) * (end - from);
}

// The running totals of w samples of a row from a column on. Beside the picture nothing is added.
static void add_up(const SlantJob *b, int left, int y, int w, Total *t)
{
    const DecodedImage *img = b->job->img;
    int from = left < 0 ? -left : 0, to = img->w - left < w ? img->w - left : w, i = 0;
    Total sum = {0};
    if (y < 0 || y >= img->h || from >= to) from = to = w;
    while (i <= from) t[i++] = sum;
    if (img->bits)
        while (i <= to) {
            uint64_t v = samples_at(img->bits + (size_t)y * img->stride, left + i - 1);
            for (int n = 0; n < 56 && i <= to; ++n, v <<= 1) t[i++] = sum += b->two[v >> 63];
        }
    else if (img->rgb8 && !img->alpha)
        for (; i <= to; ++i) {
            const Byte *p = img->rgb8 + 3 * ((size_t)y * (size_t)img->w + (size_t)(left + i - 1));
            Quad c = {p[0], p[1], p[2], 255};
            t[i] = sum += __builtin_convertvector(c, Total);
        }
    else
        for (; i <= to; ++i) {
            if (!img->alpha || img->alpha[(size_t)y * (size_t)img->w + (size_t)(left + i - 1)]) {
                double c[4];
                fetch_texel(img, b->job->ink.color, left + i - 1, y, c, c + 1, c + 2, c + 3);
                sum += (Total){c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]};
            }
            t[i] = sum;
        }
    while (i <= w) t[i++] = sum;
}

// What the samples of one bit in a stretch of a row are: zeros, ones, or -1 for both.
static int one_kind(const Byte *row, int from, int to)
{
    uint64_t any = 0, all = ~UINT64_C(0);
    for (; from < to; from += 56) {
        uint64_t v = samples_at(row, from), those = ~UINT64_C(0) << (to - from < 56 ? 64 - (to - from) : 8);
        any |= v & those;
        all &= v | ~those;
    }
    return !any ? 0 : !~all ? 1 : -1;
}

// Halves are rounded up, even if the last digits are lost.
static inline void lay_total(const SlantJob *b, Byte *q, Total own, int x, int y)
{
    const RenderJob *j = b->job;
    own += (Total){1e-10, 1e-10, 1e-10, 0};
    if (b->plain && own[3] > 1 - 1e-9) {
        typedef int32_t Levels __attribute__((vector_size(16)));
        Levels c = __builtin_convertvector(own * 255 + .5, Levels);
        for (int i = 0; i < 3; ++i) q[i] = (Byte)c[i];
    } else if (own[3] > 1e-9) {
        const size_t at = (size_t)(y - j->wy0) * (size_t)j->bw;
        double clip = row_clip_cov(j->extra_alpha ? j->extra_alpha + at : NULL,
                                   j->clip_alpha ? j->clip_alpha + at : NULL, x - j->wx0);
        set_down(j, x, y, (Color){own[0], own[1], own[2]}, own[3], clip);
    }
}

// A stretch of pixels over samples of one kind.
static void lay_same(const SlantJob *b, Byte *q, Total own, int x, int y, int n)
{
    if (!(own[3] > 0)) return;
    const bool copy = b->plain && own[3] > 1 - 1e-9;
    for (int i = 0; i < (copy ? 1 : n); ++i) lay_total(b, q ? q + 3 * i : NULL, own, x + i, y);
    for (int i = 1; copy && i < n; i *= 2) memcpy(q + 3 * i, q, 3 * (size_t)(n - i < i ? n - i : i));
}

static bool render_slant_block(void *arg, int index, int slot)
{
    const SlantJob *b = arg;
    const DecodedImage *img = b->job->img;
    const int x0 = b->x0 + index % b->across * b->size, y0 = b->y0 + index / b->across * b->size;
    const int nx = b->x1 - x0 < b->size ? b->x1 - x0 : b->size, ny = b->y1 - y0 < b->size ? b->y1 - y0 : b->size;
    const double ru = nx * b->ux, rv = nx * b->vx, du = ny * b->uy, dv = ny * b->vy;
    double u = b->u + x0 * b->ux + y0 * b->uy, v = b->v + x0 * b->vx + y0 * b->vy;
    const double u0 = u + (ru < 0 ? ru : 0) + (du < 0 ? du : 0), u1 = u + (ru > 0 ? ru : 0) + (du > 0 ? du : 0);
    const double v0 = v + (rv < 0 ? rv : 0) + (dv < 0 ? dv : 0), v1 = v + (rv > 0 ? rv : 0) + (dv > 0 ? dv : 0);
    if (!(u1 > 0 && v1 > 0 && u0 < img->w && v0 < img->h)) return true;
    // One sample more on all sides, so that no rounding leads out of the room.
    const int left = (int)floor(u0) - 1, top = (int)floor(v0) - 1;
    const int w = (int)floor(u1) + 2 - left, h = (int)floor(v1) + 2 - top;
    if (w >= b->wide || h > b->high) return false;
    const size_t next = (size_t)b->wide;
    Total *t = b->totals + (size_t)slot * next * (size_t)b->high;
    u -= left;
    v -= top;

    // Rows of pixels over samples of one colour need no totals.
    signed char kinds[SLANT_ROOM], same[SLANT_BLOCK];
    bool needed[SLANT_ROOM] = {false};
    const bool bits = img->bits && left >= 0 && top >= 0 && left + w <= img->w && top + h <= img->h;
    for (int r = 0; bits && r < h; ++r)
        kinds[r] = (signed char)one_kind(img->bits + (size_t)(top + r) * img->stride, left, left + w);
    for (int y = 0; y < ny; ++y) {
        double low = v + y * b->vy + (rv < 0 ? rv : 0) + (b->vy < 0 ? b->vy : 0);
        double high = v + y * b->vy + (rv > 0 ? rv : 0) + (b->vy > 0 ? b->vy : 0);
        const int first = (int)(low - 1e-6), last = (int)(high + 1e-6);
        same[y] = bits ? kinds[first] : -1;
        for (int r = first; same[y] >= 0 && r <= last; ++r)
            if (kinds[r] != same[y]) same[y] = -1;
        for (int r = first; same[y] < 0 && r <= last; ++r) needed[r] = true;
    }
    for (int r = 0; r < h; ++r)
        if (needed[r]) add_up(b, left, top + r, w, t + (size_t)r * next);

    Total sides[2][SLANT_BLOCK] = {{{0}}}, *above = sides[0], *below = sides[1];
    bool known = false;
    for (int y = 0; y < ny; ++y) {
        Byte *q = pixel_at(b->job->im, x0, y0 + y);
        if (same[y] >= 0) {
            known = false;
            lay_same(b, q, b->two[same[y]], x0, y0 + y, nx);
            continue;
        }
        const double ou = u + y * b->uy, ov = v + y * b->vy;
        if (b->right.dv > 0) {
            for (int x = 0; !known && x < nx; ++x) above[x] = along(t, next, ou + x * b->ux, ov + x * b->vx, &b->right);
            for (int x = 0; x < nx; ++x)
                below[x] = along(t, next, ou + b->uy + x * b->ux, ov + b->vy + x * b->vx, &b->right);
        }
        Total before = along(t, next, ou, ov, &b->down);
        for (int x = 0; x < nx; ++x) {
            Total after = along(t, next, ou + (x + 1) * b->ux, ov + (x + 1) * b->vx, &b->down);
            lay_total(b, q ? q + 3 * x : NULL, (above[x] - below[x]) * b->upper + (after - before) * b->beside, x0 + x,
                      y0 + y);
            before = after;
        }
        Total *other = above;
        above = below;
        below = other;
        known = true;
    }
    return true;
}

// The pixels that are only partly inside a clip.
static bool render_cut_row(void *arg, int index, int slot)
{
    (void)slot;
    const SlantJob *b = arg;
    RenderJob *j = b->job;
    const int y = j->wy0 + index;
    if (y < b->y0 || y >= b->y1) return affine_pixels(j, index, 0, j->bw);
    return affine_pixels(j, index, 0, b->x0 - j->wx0) && affine_pixels(j, index, b->x1 - j->wx0, j->bw);
}

static bool set_slant(SlantJob *b, RenderJob *j)
{
    const DecodedImage *img = j->img;
    const Box r = j->rect_bounds;
    b->job = j;
    b->u = j->ie * img->w;
    b->ux = j->ia * img->w;
    b->uy = j->ic * img->w;
    b->v = j->inf * img->h;
    b->vx = j->ib * img->h;
    b->vy = j->id * img->h;
    const double du = fabs(b->ux) + fabs(b->uy), dv = fabs(b->vx) + fabs(b->vy);
    // A sample that is as large as a page is one colour, and rounding would show.
    if (j->mask || !(du > 1e-6 && dv > 1e-6 && du < SLANT_ROOM / 16 && dv < SLANT_ROOM / 16)) return false;
    for (b->size = SLANT_BLOCK;; b->size /= 2) {
        b->wide = (int)(b->size * du) + 6;
        b->high = (int)(b->size * dv) + 6;
        if (b->wide * b->high <= SLANT_ROOM || b->size == 1) break;
    }
    b->right = side(b->ux, b->vx);
    b->down = side(b->uy, b->vy);
    const double share = (img->rgb8 && !img->alpha ? 1 / 255. : 1) / (b->ux * b->vy - b->vx * b->uy);
    b->upper = b->vx < 0 ? -share : share;
    b->beside = b->vy < 0 ? -share : share;
    b->plain = j->ink.mode == NORMAL && j->ink.alpha == 1 && !j->extra_alpha && !j->clip_alpha && !j->layer;
    for (int k = 0; k < 2; ++k) {
        const uint16_t *c = img->two[k];
        const double a = c[3] * (1 / 65535.);
        b->two[k] = img->stencil ? (Total){j->ink.color.r * a, j->ink.color.g * a, j->ink.color.b * a, a}
                                 : (Total){c[0] * (a / 65535), c[1] * (a / 65535), c[2] * (a / 65535), a};
    }
    b->x0 = r.x0 > j->wx0 ? j->wx0 + 1 : j->wx0;
    b->y0 = r.y0 > j->wy0 ? j->wy0 + 1 : j->wy0;
    b->x1 = r.x1 < j->wx0 + j->bw ? j->wx0 + j->bw - 1 : j->wx0 + j->bw;
    b->y1 = r.y1 < j->wy0 + j->bh ? j->wy0 + j->bh - 1 : j->wy0 + j->bh;
    return b->x1 > b->x0 && b->y1 > b->y0;
}

static bool render_affine(Pool *pool, RenderJob *j)
{
    SlantJob b;
    int threads = pool_threads(pool);
    b.totals = set_slant(&b, j) ? mem_new((size_t)threads * (size_t)b.wide, (size_t)b.high * sizeof *b.totals) : NULL;
    if (!b.totals) return parallel(pool, j->bh, render_affine_row, j);
    b.across = (b.x1 - b.x0 + b.size - 1) / b.size;
    bool ok = parallel(pool, b.across * ((b.y1 - b.y0 + b.size - 1) / b.size), render_slant_block, &b);
    if (b.x1 - b.x0 < j->bw || b.y1 - b.y0 < j->bh) ok = ok && parallel(pool, j->bh, render_cut_row, &b);
    mem_free(b.totals);
    return ok;
}

// Kernel D: Bilinear interpolation for enlarged images with /Interpolate true
static void render_bilinear_pixel(const RenderJob *j, int y, double py0, double py1, int k, double clip_cov)
{
    Box b = j->rect_bounds;
    const DecodedImage *img = j->img;
    const DecodedMask *mask = j->mask;
    int W = img->w, H = img->h;
    int MW = mask ? mask->w : 0, MH = mask ? mask->h : 0;
    Color ink = j->ink.color;
    double det = j->abs_det;
    int x = j->wx0 + k;
    double px0 = fmax(x, b.x0), px1 = fmin(x + 1, b.x1);
    if (px1 <= px0) return;

    Poly p, t1, q;
    p.n = 4;
    p.v[0] = (V2){j->ia * px0 + j->ic * py0 + j->ie, j->ib * px0 + j->id * py0 + j->inf};
    p.v[1] = (V2){j->ia * px1 + j->ic * py0 + j->ie, j->ib * px1 + j->id * py0 + j->inf};
    p.v[2] = (V2){j->ia * px1 + j->ic * py1 + j->ie, j->ib * px1 + j->id * py1 + j->inf};
    p.v[3] = (V2){j->ia * px0 + j->ic * py1 + j->ie, j->ib * px0 + j->id * py1 + j->inf};

    double smin = fmin(fmin(p.v[0].x, p.v[1].x), fmin(p.v[2].x, p.v[3].x));
    double smax = fmax(fmax(p.v[0].x, p.v[1].x), fmax(p.v[2].x, p.v[3].x));
    double tmin = fmin(fmin(p.v[0].y, p.v[1].y), fmin(p.v[2].y, p.v[3].y));
    double tmax = fmax(fmax(p.v[0].y, p.v[1].y), fmax(p.v[2].y, p.v[3].y));
    if (smax <= 0 || smin >= 1 || tmax <= 0 || tmin >= 1) return;

    double cov, sc, tc;
    if (smin >= 0 && smax <= 1 && tmin >= 0 && tmax <= 1) {
        cov = (px1 - px0) * (py1 - py0);
        double xc = 0.5 * (px0 + px1), yc = 0.5 * (py0 + py1);
        sc = j->ia * xc + j->ic * yc + j->ie;
        tc = j->ib * xc + j->id * yc + j->inf;
    } else {
        poly_clip(&p, &t1, 0, 1, 0.0);
        poly_clip(&t1, &q, 0, -1, 1.0);
        poly_clip(&q, &t1, 1, 1, 0.0);
        poly_clip(&t1, &q, 1, -1, 1.0);
        if (q.n < 3) return;
        cov = poly_area(&q) * det;
        if (cov <= 0) return;
        sc = tc = 0;
        for (int vi = 0; vi < q.n; ++vi) {
            sc += q.v[vi].x;
            tc += q.v[vi].y;
        }
        sc /= q.n;
        tc /= q.n;
    }

    double u = sc * W - 0.5, v = tc * H - 0.5;
    if (u < 0) u = 0;
    if (u > W - 1) u = W - 1;
    if (v < 0) v = 0;
    if (v > H - 1) v = H - 1;
    int i0 = (int)floor(u), j0 = (int)floor(v);
    int i1 = i0 + 1 < W ? i0 + 1 : i0;
    int j1 = j0 + 1 < H ? j0 + 1 : j0;
    double fu = u - i0, fv = v - j0;
    double w00 = (1 - fu) * (1 - fv), w10 = fu * (1 - fv);
    double w01 = (1 - fu) * fv, w11 = fu * fv;
    double r00, g00, b00, a00, r10, g10, b10, a10, r01, g01, b01, a01, r11, g11, b11, a11;
    fetch_texel(img, ink, i0, j0, &r00, &g00, &b00, &a00);
    fetch_texel(img, ink, i1, j0, &r10, &g10, &b10, &a10);
    fetch_texel(img, ink, i0, j1, &r01, &g01, &b01, &a01);
    fetch_texel(img, ink, i1, j1, &r11, &g11, &b11, &a11);
    double a = w00 * a00 + w10 * a10 + w01 * a01 + w11 * a11;
    Color rgb = {w00 * a00 * r00 + w10 * a10 * r10 + w01 * a01 * r01 + w11 * a11 * r11,
                 w00 * a00 * g00 + w10 * a10 * g10 + w01 * a01 * g01 + w11 * a11 * g11,
                 w00 * a00 * b00 + w10 * a10 * b10 + w01 * a01 * b01 + w11 * a11 * b11};
    if (mask) {
        double mu = sc * MW - 0.5, mv = tc * MH - 0.5;
        if (mu < 0) mu = 0;
        if (mu > MW - 1) mu = MW - 1;
        if (mv < 0) mv = 0;
        if (mv > MH - 1) mv = MH - 1;
        int mi0 = (int)floor(mu), mj0 = (int)floor(mv);
        int mi1 = mi0 + 1 < MW ? mi0 + 1 : mi0;
        int mj1 = mj0 + 1 < MH ? mj0 + 1 : mj0;
        double mfu = mu - mi0, mfv = mv - mj0;
        double ma = ((1 - mfu) * (1 - mfv) * mask_sample(mask, (size_t)mi0, (size_t)mj0) +
                     mfu * (1 - mfv) * mask_sample(mask, (size_t)mi1, (size_t)mj0) +
                     (1 - mfu) * mfv * mask_sample(mask, (size_t)mi0, (size_t)mj1) +
                     mfu * mfv * mask_sample(mask, (size_t)mi1, (size_t)mj1)) *
                    (1.0 / 65535.0);
        rgb.r *= ma;
        rgb.g *= ma;
        rgb.b *= ma;
        a *= ma;
    }
    rgb.r *= cov;
    rgb.g *= cov;
    rgb.b *= cov;
    a *= cov;
    set_down(j, x, y, rgb, a, clip_cov);
}

static bool render_bilinear_row(void *arg, int row_idx, int slot)
{
    (void)slot;
    RenderJob *j = arg;
    int y = j->wy0 + row_idx;
    Box b = j->rect_bounds;
    double py0 = fmax(y, b.y0), py1 = fmin(y + 1, b.y1);
    if (py1 <= py0) return true;
    const float *ealpha = j->extra_alpha ? j->extra_alpha + (size_t)row_idx * (size_t)j->bw : NULL;
    const Byte *calpha = j->clip_alpha ? j->clip_alpha + (size_t)row_idx * (size_t)j->bw : NULL;
    for (int k = 0; k < j->bw; ++k) {
        double clip_cov = row_clip_cov(ealpha, calpha, k);
        if (clip_cov <= 0) continue;
        render_bilinear_pixel(j, y, py0, py1, k, clip_cov);
    }
    return true;
}

// One or two rows of a picture of one bit by their weights, as below. Two samples,
// one above the other, can only be of four kinds.
static void load_packed_rows(const DecodedImage *img, int from, int n, int row, int count, const float *wy, Four *rb)
{
    Four kind[4];
    for (int v = 0; v < 4; ++v) {
        const uint16_t *a = img->two[v & 1], *b = img->two[v >> 1];
        const float wa = wy[0] * (float)a[3] / 65535.f, wb = count > 1 ? wy[1] * (float)b[3] / 65535.f : 0;
        kind[v] = (Four){a[0] * wa + b[0] * wb, a[1] * wa + b[1] * wb, a[2] * wa + b[2] * wb, 257 * (wa + wb)} *
                  (1 / 257.f);
    }
    const Byte *upper = img->bits + (size_t)row * img->stride, *lower = count > 1 ? upper + img->stride : upper;
    for (int i = 0; i < n;) {
        uint64_t u = samples_at(upper, from + i), v = samples_at(lower, from + i);
        for (int end = n - i < 56 ? n : i + 56; i < end; ++i, u <<= 1, v <<= 1) rb[i] = kind[u >> 63 | v >> 63 << 1];
    }
}

// Vertically combine 1..4 source rows into premultiplied Four ({r*a*255, g*a*255, b*a*255, a}).
static void load_vertical_row(const DecodedImage *img, int cmin, int cmax, int j0, int j1, const float *wy, Four *rb)
{
    int W = img->w, n = cmax - cmin;
    int cnt = j1 - j0;
    if (img->bits) {
        load_packed_rows(img, cmin, n, j0, cnt, wy, rb);
    } else if (cnt == 1) {
        float w0 = wy[0];
        size_t base = (size_t)j0 * (size_t)W + (size_t)cmin;
        if (!img->alpha) {
            if (img->rgb8) {
                const Byte *p = img->rgb8 + base * 3;
                for (int i = 0; i < n; ++i, p += 3)
                    rb[i] = (Four){(float)p[0] * w0, (float)p[1] * w0, (float)p[2] * w0, w0};
            } else {
                const uint16_t *p = img->rgb + base * 3;
                float k0 = w0 * (255.0f / 65535.0f);
                for (int i = 0; i < n; ++i, p += 3)
                    rb[i] = (Four){(float)p[0] * k0, (float)p[1] * k0, (float)p[2] * k0, w0};
            }
        } else if (img->rgb8) {
            const Byte *p = img->rgb8 + base * 3;
            const uint16_t *a = img->alpha + base;
            float ka = w0 * (1.0f / 65535.0f);
            for (int i = 0; i < n; ++i, p += 3) {
                float af = (float)a[i] * ka;
                rb[i] = (Four){(float)p[0] * af, (float)p[1] * af, (float)p[2] * af, af};
            }
        } else {
            const uint16_t *p = img->rgb + base * 3;
            const uint16_t *a = img->alpha + base;
            float ka = w0 * (1.0f / 65535.0f);
            float kc = 255.0f / 65535.0f;
            for (int i = 0; i < n; ++i, p += 3) {
                float af = (float)a[i] * ka, k = af * kc;
                rb[i] = (Four){(float)p[0] * k, (float)p[1] * k, (float)p[2] * k, af};
            }
        }
    } else if (cnt == 2) {
        float w0 = wy[0], w1 = wy[1], ws = w0 + w1;
        size_t base0 = (size_t)j0 * (size_t)W + (size_t)cmin;
        size_t base1 = (size_t)(j0 + 1) * (size_t)W + (size_t)cmin;
        if (!img->alpha) {
            if (img->rgb8) {
                const Byte *p0 = img->rgb8 + base0 * 3, *p1 = img->rgb8 + base1 * 3;
                for (int i = 0; i < n; ++i, p0 += 3, p1 += 3)
                    rb[i] = (Four){p0[0] * w0 + p1[0] * w1, p0[1] * w0 + p1[1] * w1, p0[2] * w0 + p1[2] * w1, ws};
            } else {
                const uint16_t *p0 = img->rgb + base0 * 3, *p1 = img->rgb + base1 * 3;
                float k0 = w0 * (255.0f / 65535.0f), k1 = w1 * (255.0f / 65535.0f);
                for (int i = 0; i < n; ++i, p0 += 3, p1 += 3)
                    rb[i] = (Four){p0[0] * k0 + p1[0] * k1, p0[1] * k0 + p1[1] * k1, p0[2] * k0 + p1[2] * k1, ws};
            }
        } else if (img->rgb8) {
            const Byte *p0 = img->rgb8 + base0 * 3, *p1 = img->rgb8 + base1 * 3;
            const uint16_t *a0 = img->alpha + base0, *a1 = img->alpha + base1;
            float ka0 = w0 * (1.0f / 65535.0f), ka1 = w1 * (1.0f / 65535.0f);
            for (int i = 0; i < n; ++i, p0 += 3, p1 += 3) {
                float f0 = (float)a0[i] * ka0, f1 = (float)a1[i] * ka1;
                rb[i] = (Four){p0[0] * f0 + p1[0] * f1, p0[1] * f0 + p1[1] * f1, p0[2] * f0 + p1[2] * f1, f0 + f1};
            }
        } else {
            const uint16_t *p0 = img->rgb + base0 * 3, *p1 = img->rgb + base1 * 3;
            const uint16_t *a0 = img->alpha + base0, *a1 = img->alpha + base1;
            float ka0 = w0 * (1.0f / 65535.0f), ka1 = w1 * (1.0f / 65535.0f);
            float kc = 255.0f / 65535.0f;
            for (int i = 0; i < n; ++i, p0 += 3, p1 += 3) {
                float f0 = (float)a0[i] * ka0, f1 = (float)a1[i] * ka1;
                float k0 = f0 * kc, k1 = f1 * kc;
                rb[i] = (Four){p0[0] * k0 + p1[0] * k1, p0[1] * k0 + p1[1] * k1, p0[2] * k0 + p1[2] * k1, f0 + f1};
            }
        }
    } else {
        for (int i = 0; i < n; ++i) rb[i] = (Four){0, 0, 0, 0};
        for (int r = j0; r < j1; ++r) {
            float wr = wy[r - j0];
            if (wr <= 0.0f) continue;
            size_t base = (size_t)r * (size_t)W + (size_t)cmin;
            if (!img->alpha) {
                if (img->rgb8) {
                    const Byte *p = img->rgb8 + base * 3;
                    for (int i = 0; i < n; ++i, p += 3)
                        rb[i] += (Four){(float)p[0] * wr, (float)p[1] * wr, (float)p[2] * wr, wr};
                } else {
                    const uint16_t *p = img->rgb + base * 3;
                    float kr = wr * (255.0f / 65535.0f);
                    for (int i = 0; i < n; ++i, p += 3)
                        rb[i] += (Four){(float)p[0] * kr, (float)p[1] * kr, (float)p[2] * kr, wr};
                }
            } else if (img->rgb8) {
                const Byte *p = img->rgb8 + base * 3;
                const uint16_t *a = img->alpha + base;
                float ka = wr * (1.0f / 65535.0f);
                for (int i = 0; i < n; ++i, p += 3) {
                    float af = (float)a[i] * ka;
                    rb[i] += (Four){(float)p[0] * af, (float)p[1] * af, (float)p[2] * af, af};
                }
            } else {
                const uint16_t *p = img->rgb + base * 3;
                const uint16_t *a = img->alpha + base;
                float ka = wr * (1.0f / 65535.0f), kc = 255.0f / 65535.0f;
                for (int i = 0; i < n; ++i, p += 3) {
                    float af = (float)a[i] * ka, k = af * kc;
                    rb[i] += (Four){(float)p[0] * k, (float)p[1] * k, (float)p[2] * k, af};
                }
            }
        }
    }
    rb[n] = (Four){0, 0, 0, 0};
}

enum { IMG_BAND = 16, STACK_RB = 2048 };

static bool render_axial_enlarge_band(void *arg, int band, int slot)
{
    const RenderJob *j = arg;
    const DecodedImage *img = j->img;
    int W = img->w, H = img->h;
    int cmin = j->ax_cmin, cmax = j->ax_cmax;
    if (cmax <= cmin) return true;
    int r0_idx = band * IMG_BAND;
    int r1_idx = r0_idx + IMG_BAND < j->bh ? r0_idx + IMG_BAND : j->bh;
    union {
        Four f[STACK_RB];
        uint16_t u[STACK_RB * 3];
    } stack_rb;
    bool use_stack = (cmax - cmin + 1 <= STACK_RB);
    Four *rb = use_stack ? stack_rb.f : (Four *)j->slot_rb[slot];
    uint16_t *vrow_buf = use_stack ? stack_rb.u : (uint16_t *)j->slot_rb[slot];
    if (!rb) return false;
    const FastCol *fc = j->fast_cols;
    Box b = j->rect_bounds;
    float opacity = (float)j->ink.alpha;
    bool is_mul = j->ink.mode == MULTIPLY;
    bool opaque_src = !img->alpha && opacity >= 1.0f - 1e-6f;
    int last_r0 = -1, cached_rb_r0 = -1;
    float cached_rb_wy = -1.0f;
    const Byte *prev_out = NULL;
    int k_full0 = 0, k_full1 = j->bw;
    while (k_full0 < k_full1 && fc[k_full0].ucov < 1.0f - 1e-6f) ++k_full0;
    while (k_full1 > k_full0 && fc[k_full1 - 1].ucov < 1.0f - 1e-6f) --k_full1;

    for (int row_idx = r0_idx; row_idx < r1_idx; ++row_idx) {
        int y = j->wy0 + row_idx;
        if (y + 1 <= b.y0 || y >= b.y1) continue;
        const Byte *calpha;
        const float *ealpha = row_alpha(j, row_idx, slot, &calpha);
        if (calpha && !row_any_byte(calpha, j->bw)) continue;
        if (j->veil && !row_any(ealpha, j->bw)) continue;
        bool whole = opaque_src && !j->layer && !ealpha && (!calpha || row_all_255(calpha, j->bw));
        bool plain_out = whole && !is_mul, mul_opaque = whole && is_mul;
        AxisSpan v = axis_span(y, b.y0, b.y1, j->top, j->sy, H);
        if (v.scale <= 0.0) continue;
        int j0 = (int)floor(v.low), j1 = (int)ceil(v.high);
        if (j0 < 0) j0 = 0;
        if (j1 > H) j1 = H;
        if (j1 <= j0) continue;
        Byte *dst_row = pixel_at(j->im, j->wx0, y);
        float wy[4];
        int cnt = j1 - j0;
        if (cnt > 4) cnt = 4;
        float vcov = 0.0f;
        for (int r = 0; r < cnt; ++r) {
            wy[r] = (float)(v.scale * (fmin(j0 + r + 1, v.high) - fmax(j0 + r, v.low)));
            vcov += wy[r];
        }
        bool full_v = (cnt == 1 && vcov >= 1.0f - 1e-6f);
        if (plain_out && full_v && last_r0 == j0 && prev_out && (img->rgb8 || cached_rb_r0 == j0)) {
            if (k_full0 < k_full1)
                memcpy(dst_row + (size_t)k_full0 * 3, prev_out + (size_t)k_full0 * 3, (size_t)(k_full1 - k_full0) * 3);
            if (k_full0 > 0 || k_full1 < j->bw) {
                const Byte *src8 = img->rgb8 ? img->rgb8 + ((size_t)j0 * (size_t)W + (size_t)cmin) * 3 : NULL;
                for (int pass = 0; pass < 2; ++pass) {
                    int ka = pass == 0 ? 0 : k_full1;
                    int kb = pass == 0 ? k_full0 : j->bw;
                    for (int k = ka; k < kb; ++k) {
                        const FastCol *c = &fc[k];
                        if (c->ucov <= 0.0f) continue;
                        Byte *dst = dst_row + (size_t)k * 3;
                        float inv = 1.0f - c->ucov;
                        if (src8) {
                            const Byte *p = src8 + (size_t)c->i0 * 3;
                            float r_v = p[0] * c->w0 + (c->w1 > 0.0f ? p[3] * c->w1 : 0.0f);
                            float g_v = p[1] * c->w0 + (c->w1 > 0.0f ? p[4] * c->w1 : 0.0f);
                            float b_v = p[2] * c->w0 + (c->w1 > 0.0f ? p[5] * c->w1 : 0.0f);
                            dst[0] = channel255_f(r_v + inv * dst[0]);
                            dst[1] = channel255_f(g_v + inv * dst[1]);
                            dst[2] = channel255_f(b_v + inv * dst[2]);
                        } else {
                            Four px = c->w1 > 0.0f ? rb[c->i0] * c->w0 + rb[c->i0 + 1] * c->w1 : rb[c->i0] * c->w0;
                            dst[0] = channel255_f(px[0] + inv * dst[0]);
                            dst[1] = channel255_f(px[1] + inv * dst[1]);
                            dst[2] = channel255_f(px[2] + inv * dst[2]);
                        }
                    }
                }
            }
            continue;
        }
        if (plain_out && full_v && img->rgb8) {
            const Byte *src = img->rgb8 + ((size_t)j0 * (size_t)W + (size_t)cmin) * 3;
            Byte *dst = dst_row;
            for (int k = 0; k < j->bw; ++k, dst += 3) {
                const FastCol *c = &fc[k];
                if (c->ucov <= 0.0f) continue;
                const Byte *p = src + (size_t)c->i0 * 3;
                if (c->ucov >= 1.0f - 1e-6f) {
                    if (!c->iw1) {
                        dst[0] = p[0];
                        dst[1] = p[1];
                        dst[2] = p[2];
                    } else {
                        uint32_t a = c->iw0, b1 = c->iw1;
                        dst[0] = (Byte)((p[0] * a + p[3] * b1 + 16384u) >> 15);
                        dst[1] = (Byte)((p[1] * a + p[4] * b1 + 16384u) >> 15);
                        dst[2] = (Byte)((p[2] * a + p[5] * b1 + 16384u) >> 15);
                    }
                } else {
                    float r_v = p[0] * c->w0 + (c->w1 > 0.0f ? p[3] * c->w1 : 0.0f);
                    float g_v = p[1] * c->w0 + (c->w1 > 0.0f ? p[4] * c->w1 : 0.0f);
                    float b_v = p[2] * c->w0 + (c->w1 > 0.0f ? p[5] * c->w1 : 0.0f);
                    float inv = 1.0f - c->ucov;
                    dst[0] = channel255_f(r_v + inv * dst[0]);
                    dst[1] = channel255_f(g_v + inv * dst[1]);
                    dst[2] = channel255_f(b_v + inv * dst[2]);
                }
            }
            last_r0 = j0;
            prev_out = dst_row;
            continue;
        }
        if (plain_out && cnt == 2 && vcov >= 1.0f - 1e-6f && img->rgb8) {
            uint32_t iy0 = (uint32_t)(wy[0] * 256.0f + 0.5f);
            if (iy0 > 256u) iy0 = 256u;
            uint32_t iy1 = 256u - iy0;
            const Byte *p0 = img->rgb8 + ((size_t)j0 * (size_t)W + (size_t)cmin) * 3;
            const Byte *p1 = p0 + (size_t)W * 3;
            uint16_t *vrow = vrow_buf;
            cached_rb_r0 = -1;
            int n3 = (cmax - cmin) * 3;
            for (int i = 0; i < n3; ++i) vrow[i] = (uint16_t)(p0[i] * iy0 + p1[i] * iy1);
            Byte *dst = dst_row;
            for (int k = 0; k < j->bw; ++k, dst += 3) {
                const FastCol *c = &fc[k];
                if (c->ucov <= 0.0f) continue;
                const uint16_t *vr = vrow + (size_t)c->i0 * 3;
                if (c->ucov >= 1.0f - 1e-6f) {
                    if (!c->iw1) {
                        dst[0] = (Byte)((vr[0] + 128u) >> 8);
                        dst[1] = (Byte)((vr[1] + 128u) >> 8);
                        dst[2] = (Byte)((vr[2] + 128u) >> 8);
                    } else {
                        uint32_t a = c->iw0, b1 = c->iw1;
                        dst[0] = (Byte)(((uint32_t)vr[0] * a + (uint32_t)vr[3] * b1 + (1u << 22)) >> 23);
                        dst[1] = (Byte)(((uint32_t)vr[1] * a + (uint32_t)vr[4] * b1 + (1u << 22)) >> 23);
                        dst[2] = (Byte)(((uint32_t)vr[2] * a + (uint32_t)vr[5] * b1 + (1u << 22)) >> 23);
                    }
                } else {
                    float r_v = (vr[0] * c->w0 + (c->w1 > 0.0f ? vr[3] * c->w1 : 0.0f)) * (1.0f / 256.0f);
                    float g_v = (vr[1] * c->w0 + (c->w1 > 0.0f ? vr[4] * c->w1 : 0.0f)) * (1.0f / 256.0f);
                    float b_v = (vr[2] * c->w0 + (c->w1 > 0.0f ? vr[5] * c->w1 : 0.0f)) * (1.0f / 256.0f);
                    float inv = 1.0f - c->ucov;
                    dst[0] = channel255_f(r_v + inv * dst[0]);
                    dst[1] = channel255_f(g_v + inv * dst[1]);
                    dst[2] = channel255_f(b_v + inv * dst[2]);
                }
            }
            continue;
        }
        if (mul_opaque && full_v && img->rgb8) {
            const Byte *src = img->rgb8 + ((size_t)j0 * (size_t)W + (size_t)cmin) * 3;
            Byte *dst = dst_row;
            for (int k = 0; k < j->bw; ++k, dst += 3) {
                const FastCol *c = &fc[k];
                if (c->ucov <= 0.0f) continue;
                const Byte *p = src + (size_t)c->i0 * 3;
                if (c->ucov >= 1.0f - 1e-6f) {
                    if (!c->iw1) {
                        dst[0] = mul255(dst[0], p[0]);
                        dst[1] = mul255(dst[1], p[1]);
                        dst[2] = mul255(dst[2], p[2]);
                    } else {
                        uint32_t a = c->iw0, b1 = c->iw1;
                        dst[0] = mul255(dst[0], (Byte)((p[0] * a + p[3] * b1 + 16384u) >> 15));
                        dst[1] = mul255(dst[1], (Byte)((p[1] * a + p[4] * b1 + 16384u) >> 15));
                        dst[2] = mul255(dst[2], (Byte)((p[2] * a + p[5] * b1 + 16384u) >> 15));
                    }
                } else {
                    float a = c->ucov, inv = 1.0f - a;
                    float r_v = p[0] * c->w0 + (c->w1 > 0.0f ? p[3] * c->w1 : 0.0f);
                    float g_v = p[1] * c->w0 + (c->w1 > 0.0f ? p[4] * c->w1 : 0.0f);
                    float b_v = p[2] * c->w0 + (c->w1 > 0.0f ? p[5] * c->w1 : 0.0f);
                    dst[0] = channel255_f(dst[0] * (inv + fminf(a, r_v * (1.0f / 255.0f))));
                    dst[1] = channel255_f(dst[1] * (inv + fminf(a, g_v * (1.0f / 255.0f))));
                    dst[2] = channel255_f(dst[2] * (inv + fminf(a, b_v * (1.0f / 255.0f))));
                }
            }
            continue;
        }
        if (!(cnt == 1 && cached_rb_r0 == j0 && cached_rb_wy == wy[0])) {
            load_vertical_row(img, cmin, cmax, j0, j0 + cnt, wy, rb);
            if (cnt == 1) {
                cached_rb_r0 = j0;
                cached_rb_wy = wy[0];
            } else {
                cached_rb_r0 = -1;
            }
        }
        Byte *dst = dst_row;
        Fine *layer = j->layer ? j->layer + (size_t)y * (size_t)j->im->w + (size_t)j->wx0 : NULL;
        if (plain_out && vcov >= 1.0f - 1e-6f) {
            for (int k = 0; k < j->bw; ++k, dst += 3) {
                const FastCol *c = &fc[k];
                if (c->ucov <= 0.0f) continue;
                Four px = c->w1 > 0.0f ? rb[c->i0] * c->w0 + rb[c->i0 + 1] * c->w1 : rb[c->i0] * c->w0;
                if (c->ucov >= 1.0f - 1e-6f) {
                    dst[0] = channel255_f(px[0]);
                    dst[1] = channel255_f(px[1]);
                    dst[2] = channel255_f(px[2]);
                } else {
                    float inv = 1.0f - c->ucov;
                    dst[0] = channel255_f(px[0] + inv * dst[0]);
                    dst[1] = channel255_f(px[1] + inv * dst[1]);
                    dst[2] = channel255_f(px[2] + inv * dst[2]);
                }
            }
            if (full_v) {
                last_r0 = j0;
                prev_out = dst_row;
            }
        } else if (!is_mul) {
            for (int k = 0; k < j->bw; ++k) {
                const FastCol *c = &fc[k];
                if (c->ucov <= 0.0f) continue;
                float scale = opacity;
                if (calpha) {
                    Byte ca = calpha[k];
                    if (!ca) continue;
                    if (ca != 255) scale *= ca * (1.0f / 255.0f);
                } else if (ealpha) {
                    float ea = ealpha[k];
                    if (ea <= 0.0f) continue;
                    scale *= ea;
                }
                Four px = c->w1 > 0.0f ? rb[c->i0] * c->w0 + rb[c->i0 + 1] * c->w1 : rb[c->i0] * c->w0;
                if (scale != 1.0f) px *= scale;
                if (layer) {
                    layer[k] = fine(px);
                    continue;
                }
                float a = px[3];
                Byte *d = dst + 3 * k;
                if (a >= 1.0f - 1e-6f) {
                    d[0] = channel255_f(px[0]);
                    d[1] = channel255_f(px[1]);
                    d[2] = channel255_f(px[2]);
                } else if (a > 0.0f) {
                    float inv = 1.0f - a;
                    d[0] = channel255_f(px[0] + inv * d[0]);
                    d[1] = channel255_f(px[1] + inv * d[1]);
                    d[2] = channel255_f(px[2] + inv * d[2]);
                }
            }
        } else {
            for (int k = 0; k < j->bw; ++k, dst += 3) {
                const FastCol *c = &fc[k];
                if (c->ucov <= 0.0f) continue;
                float scale = opacity;
                if (calpha) {
                    Byte ca = calpha[k];
                    if (!ca) continue;
                    if (ca != 255) scale *= ca * (1.0f / 255.0f);
                } else if (ealpha) {
                    float ea = ealpha[k];
                    if (ea <= 0.0f) continue;
                    scale *= ea;
                }
                Four px = c->w1 > 0.0f ? rb[c->i0] * c->w0 + rb[c->i0 + 1] * c->w1 : rb[c->i0] * c->w0;
                if (scale != 1.0f) px *= scale;
                float a = px[3];
                if (a > 1.0f) a = 1.0f;
                if (a > 0.0f) {
                    float inv = 1.0f - a;
                    dst[0] = channel255_f(dst[0] * (inv + fminf(a, px[0] * (1.0f / 255.0f))));
                    dst[1] = channel255_f(dst[1] * (inv + fminf(a, px[1] * (1.0f / 255.0f))));
                    dst[2] = channel255_f(dst[2] * (inv + fminf(a, px[2] * (1.0f / 255.0f))));
                }
            }
        }
    }
    return true;
}

static bool render_bilinear_axial_band(void *arg, int band, int slot)
{
    RenderJob *j = arg;
    const DecodedImage *img = j->img;
    int W = img->w, H = img->h;
    int cmin = j->ax_cmin, cmax = j->ax_cmax;
    int r0_idx = band * IMG_BAND;
    int r1_idx = r0_idx + IMG_BAND < j->bh ? r0_idx + IMG_BAND : j->bh;
    union {
        Four f[STACK_RB];
        uint16_t u[STACK_RB * 3];
    } stack_rb;
    bool use_stack = (cmax - cmin + 1 <= STACK_RB);
    Four *rb = use_stack ? stack_rb.f : (Four *)j->slot_rb[slot];
    uint16_t *vrow_buf = use_stack ? stack_rb.u : (uint16_t *)j->slot_rb[slot];
    if (cmax > cmin && !rb) return false;
    const BilinCol *bc = j->bilin_cols;
    Box b = j->rect_bounds;
    float opacity = (float)j->ink.alpha;
    bool is_mul = j->ink.mode == MULTIPLY;
    bool opaque_src = !img->alpha && opacity >= 1.0f - 1e-6f && !j->layer &&
                      (!img->bits || (img->two[0][3] & img->two[1][3]) == 65535);
    int k0 = j->k_in0, k1 = j->k_in1;

    for (int row_idx = r0_idx; row_idx < r1_idx; ++row_idx) {
        int y = j->wy0 + row_idx;
        double py0 = fmax(y, b.y0), py1 = fmin(y + 1, b.y1);
        if (py1 <= py0) continue;
        const Byte *calpha = j->clip_alpha ? j->clip_alpha + (size_t)row_idx * (size_t)j->bw : NULL;
        if (calpha && !row_any_byte(calpha, j->bw)) continue;
        double t0 = j->id * py0 + j->inf, t1 = j->id * py1 + j->inf;
        bool v_inside = (py0 == y && py1 == y + 1 && fmin(t0, t1) >= 0.0 && fmax(t0, t1) <= 1.0);
        if (!v_inside || k0 >= k1 || cmax <= cmin) {
            render_bilinear_row(j, row_idx, slot);
            continue;
        }
        const float *ealpha = j->extra_alpha ? j->extra_alpha + (size_t)row_idx * (size_t)j->bw : NULL;
        for (int k = 0; k < k0; ++k) {
            double cc = row_clip_cov(ealpha, calpha, k);
            if (cc > 0) render_bilinear_pixel(j, y, py0, py1, k, cc);
        }
        for (int k = k1; k < j->bw; ++k) {
            double cc = row_clip_cov(ealpha, calpha, k);
            if (cc > 0) render_bilinear_pixel(j, y, py0, py1, k, cc);
        }
        if (j->veil) ealpha = row_alpha(j, row_idx, slot, &calpha);
        double tc = j->id * (y + 0.5) + j->inf;
        double v = tc * H - 0.5;
        if (v < 0.0) v = 0.0;
        if (v > H - 1) v = H - 1;
        int j0 = (int)floor(v);
        int j1 = j0 + 1 < H ? j0 + 1 : j0;
        float fv = (float)(v - j0);
        Byte *dst = pixel_at(j->im, j->wx0 + k0, y);
        Fine *layer = j->layer ? j->layer + (size_t)y * (size_t)j->im->w + (size_t)j->wx0 : NULL;
        bool row_plain = opaque_src && !ealpha && (!calpha || row_all_255(calpha + k0, k1 - k0));
        if (row_plain && img->rgb8) {
            const Byte *p0 = img->rgb8 + ((size_t)j0 * (size_t)W + (size_t)cmin) * 3;
            if (j0 == j1) {
                if (!is_mul) {
                    for (int k = k0; k < k1; ++k, dst += 3) {
                        const BilinCol *c = &bc[k];
                        const Byte *q0 = p0 + (size_t)c->i0 * 3;
                        const Byte *q1 = p0 + (size_t)c->i1 * 3;
                        uint32_t a = c->iw0, b1 = c->iw1;
                        dst[0] = (Byte)((q0[0] * a + q1[0] * b1 + 16384u) >> 15);
                        dst[1] = (Byte)((q0[1] * a + q1[1] * b1 + 16384u) >> 15);
                        dst[2] = (Byte)((q0[2] * a + q1[2] * b1 + 16384u) >> 15);
                    }
                } else {
                    for (int k = k0; k < k1; ++k, dst += 3) {
                        const BilinCol *c = &bc[k];
                        const Byte *q0 = p0 + (size_t)c->i0 * 3;
                        const Byte *q1 = p0 + (size_t)c->i1 * 3;
                        uint32_t a = c->iw0, b1 = c->iw1;
                        dst[0] = mul255(dst[0], (Byte)((q0[0] * a + q1[0] * b1 + 16384u) >> 15));
                        dst[1] = mul255(dst[1], (Byte)((q0[1] * a + q1[1] * b1 + 16384u) >> 15));
                        dst[2] = mul255(dst[2], (Byte)((q0[2] * a + q1[2] * b1 + 16384u) >> 15));
                    }
                }
            } else {
                uint32_t iy1 = (uint32_t)(fv * 256.0f + 0.5f);
                if (iy1 > 256u) iy1 = 256u;
                uint32_t iy0 = 256u - iy1;
                const Byte *p1 = img->rgb8 + ((size_t)j1 * (size_t)W + (size_t)cmin) * 3;
                uint16_t *vrow = vrow_buf;
                int n3 = (cmax - cmin) * 3;
                for (int i = 0; i < n3; ++i) vrow[i] = (uint16_t)(p0[i] * iy0 + p1[i] * iy1);
                if (!is_mul) {
                    for (int k = k0; k < k1; ++k, dst += 3) {
                        const BilinCol *c = &bc[k];
                        const uint16_t *q0 = vrow + (size_t)c->i0 * 3;
                        const uint16_t *q1 = vrow + (size_t)c->i1 * 3;
                        uint32_t a = c->iw0, b1 = c->iw1;
                        dst[0] = (Byte)(((uint32_t)q0[0] * a + (uint32_t)q1[0] * b1 + (1u << 22)) >> 23);
                        dst[1] = (Byte)(((uint32_t)q0[1] * a + (uint32_t)q1[1] * b1 + (1u << 22)) >> 23);
                        dst[2] = (Byte)(((uint32_t)q0[2] * a + (uint32_t)q1[2] * b1 + (1u << 22)) >> 23);
                    }
                } else {
                    for (int k = k0; k < k1; ++k, dst += 3) {
                        const BilinCol *c = &bc[k];
                        const uint16_t *q0 = vrow + (size_t)c->i0 * 3;
                        const uint16_t *q1 = vrow + (size_t)c->i1 * 3;
                        uint32_t a = c->iw0, b1 = c->iw1;
                        dst[0] =
                            mul255(dst[0], (Byte)(((uint32_t)q0[0] * a + (uint32_t)q1[0] * b1 + (1u << 22)) >> 23));
                        dst[1] =
                            mul255(dst[1], (Byte)(((uint32_t)q0[1] * a + (uint32_t)q1[1] * b1 + (1u << 22)) >> 23));
                        dst[2] =
                            mul255(dst[2], (Byte)(((uint32_t)q0[2] * a + (uint32_t)q1[2] * b1 + (1u << 22)) >> 23));
                    }
                }
            }
            continue;
        }
        if (j0 == j1) {
            float w1[1] = {1.0f};
            load_vertical_row(img, cmin, cmax, j0, j0 + 1, w1, rb);
        } else {
            float w2[2] = {1.0f - fv, fv};
            load_vertical_row(img, cmin, cmax, j0, j0 + 2, w2, rb);
        }
        if (row_plain && !is_mul) {
            for (int k = k0; k < k1; ++k, dst += 3) {
                const BilinCol *c = &bc[k];
                Four px = rb[c->i0] * c->w0 + rb[c->i1] * c->w1;
                dst[0] = channel255_f(px[0]);
                dst[1] = channel255_f(px[1]);
                dst[2] = channel255_f(px[2]);
            }
        } else if (!is_mul && opaque_src && calpha) {
            for (int k = k0; k < k1; ++k, dst += 3) {
                Byte ca = calpha[k];
                if (!ca) continue;
                const BilinCol *c = &bc[k];
                Four px = rb[c->i0] * c->w0 + rb[c->i1] * c->w1;
                if (ca == 255) {
                    dst[0] = channel255_f(px[0]);
                    dst[1] = channel255_f(px[1]);
                    dst[2] = channel255_f(px[2]);
                } else {
                    float a = ca * (1.0f / 255.0f), inv = 1.0f - a;
                    dst[0] = channel255_f(px[0] * a + inv * dst[0]);
                    dst[1] = channel255_f(px[1] * a + inv * dst[1]);
                    dst[2] = channel255_f(px[2] * a + inv * dst[2]);
                }
            }
        } else if (!is_mul) {
            for (int k = k0; k < k1; ++k) {
                float scale = opacity;
                if (calpha) {
                    Byte ca = calpha[k];
                    if (!ca) continue;
                    if (ca != 255) scale *= ca * (1.0f / 255.0f);
                } else if (ealpha) {
                    float ea = ealpha[k];
                    if (ea <= 0.0f) continue;
                    scale *= ea;
                }
                const BilinCol *c = &bc[k];
                Four px = rb[c->i0] * c->w0 + rb[c->i1] * c->w1;
                if (scale != 1.0f) px *= scale;
                if (layer) {
                    layer[k] = fine(px);
                    continue;
                }
                float a = px[3];
                Byte *d = dst + 3 * (k - k0);
                if (a >= 1.0f - 1e-6f) {
                    d[0] = channel255_f(px[0]);
                    d[1] = channel255_f(px[1]);
                    d[2] = channel255_f(px[2]);
                } else if (a > 0.0f) {
                    float inv = 1.0f - a;
                    d[0] = channel255_f(px[0] + inv * d[0]);
                    d[1] = channel255_f(px[1] + inv * d[1]);
                    d[2] = channel255_f(px[2] + inv * d[2]);
                }
            }
        } else {
            for (int k = k0; k < k1; ++k, dst += 3) {
                float scale = opacity;
                if (calpha) {
                    Byte ca = calpha[k];
                    if (!ca) continue;
                    if (ca != 255) scale *= ca * (1.0f / 255.0f);
                } else if (ealpha) {
                    float ea = ealpha[k];
                    if (ea <= 0.0f) continue;
                    scale *= ea;
                }
                const BilinCol *c = &bc[k];
                Four px = rb[c->i0] * c->w0 + rb[c->i1] * c->w1;
                if (scale != 1.0f) px *= scale;
                float a = px[3];
                if (a > 1.0f) a = 1.0f;
                if (a > 0.0f) {
                    float inv = 1.0f - a;
                    dst[0] = channel255_f(dst[0] * (inv + fminf(a, px[0] * (1.0f / 255.0f))));
                    dst[1] = channel255_f(dst[1] * (inv + fminf(a, px[1] * (1.0f / 255.0f))));
                    dst[2] = channel255_f(dst[2] * (inv + fminf(a, px[2] * (1.0f / 255.0f))));
                }
            }
        }
    }
    return true;
}

typedef struct {
    Byte *tmp, *calpha;
    float *ealpha;
    const float *lut;
    size_t npix;
    bool first;
} ClipBufJob;

enum { CLIP_CHUNK = 1 << 16 };

static bool clip_zero_job(void *ctx, int idx, int slot)
{
    (void)slot;
    const ClipBufJob *j = ctx;
    size_t i0 = (size_t)idx * CLIP_CHUNK;
    size_t n = j->npix - i0 < CLIP_CHUNK ? j->npix - i0 : CLIP_CHUNK;
    memset(j->tmp + i0 * 3, 0, n * 3);
    return true;
}

static bool clip_merge_job(void *ctx, int idx, int slot)
{
    (void)slot;
    const ClipBufJob *j = ctx;
    size_t i0 = (size_t)idx * CLIP_CHUNK;
    size_t i1 = i0 + (j->npix - i0 < CLIP_CHUNK ? j->npix - i0 : CLIP_CHUNK);
    const Byte *tmp = j->tmp;
    if (j->calpha) {
        Byte *ca = j->calpha;
        if (j->first) {
            for (size_t i = i0; i < i1; ++i) ca[i] = tmp[3 * i];
        } else {
            for (size_t i = i0; i < i1; ++i) ca[i] = (Byte)((ca[i] * tmp[3 * i] + 127u) / 255u);
        }
    } else if (j->lut) {
        float *ea = j->ealpha;
        const float *lut = j->lut;
        if (j->first) {
            for (size_t i = i0; i < i1; ++i) {
                const Byte *q = tmp + 3 * i;
                ea[i] = lut[(30 * q[0] + 59 * q[1] + 11 * q[2] + 50) / 100];
            }
        } else {
            for (size_t i = i0; i < i1; ++i) {
                const Byte *q = tmp + 3 * i;
                ea[i] *= lut[(30 * q[0] + 59 * q[1] + 11 * q[2] + 50) / 100];
            }
        }
    } else {
        float *ea = j->ealpha;
        if (j->first) {
            for (size_t i = i0; i < i1; ++i) ea[i] = tmp[3 * i] * (1.0f / 255.0f);
        } else {
            for (size_t i = i0; i < i1; ++i) ea[i] *= tmp[3 * i] * (1.0f / 255.0f);
        }
    }
    return true;
}

// Multiply by what the clips that are no boxes leave of each pixel in a window.
static bool cut_by_clips(Pool *pool, const Placed *op, int x0, int y0, Frame *tmp, Byte *calpha, float *ealpha,
                         bool *first)
{
    size_t npix = (size_t)tmp->w * (size_t)tmp->h;
    Pool *cpool = npix < CLIP_CHUNK ? NULL : pool;
    int nchunks = (int)((npix + CLIP_CHUNK - 1) / CLIP_CHUNK);
    for (const Clip *c = op->draw->clip; c; c = c->parent) {
        Matrix cm = concat(op->base, c->ctm);
        Box b;
        if (axial(cm) && path_box(c->path, &b)) continue;
        cm.e -= x0;
        cm.f -= y0;
        Draw cd = {.kind = FILL, .even = c->even, .path = c->path, .ink = {.alpha = 1, .color = {1, 1, 1}}};
        Placed cp = {&cd, cm, IDENTITY, {0, 0, tmp->w, tmp->h}};
        ClipBufJob cj = {.tmp = tmp->data, .calpha = calpha, .ealpha = ealpha, .npix = npix, .first = *first};
        if (!parallel(cpool, nchunks, clip_zero_job, &cj) || !paint(pool, tmp, &cp, 1, false) ||
            !parallel(cpool, nchunks, clip_merge_job, &cj))
            return false;
        *first = false;
    }
    return true;
}

bool image_cover(Pool *pool, const Placed *op, int x0, int y0, int w, int h, Byte *cover)
{
    Frame tmp = {.w = w, .h = h, .data = mem_new((size_t)w * (size_t)h, 3)};
    bool first = true;
    bool ok = tmp.data && cut_by_clips(pool, op, x0, y0, &tmp, cover, NULL, &first);
    if (ok && first) memset(cover, 255, (size_t)w * (size_t)h);
    mem_free(tmp.data);
    return ok;
}

static bool render_decoded_ex(File *file, Frame *im, Fine *layer, const Placed *op, const DecodedImage *img,
                              const DecodedMask *mask, bool allow_pool)
{
    if (img->empty) return true;
    Matrix m = op->ctm;
    Ink ink = op->draw->ink;
    // As in fills and in all viewers, 0.9 becomes the level 229 and 0.5 becomes 128.
    ink.color = (Color){(float)ink.color.r, (float)ink.color.g, (float)ink.color.b};
    if ((img->stencil && ink.pattern) || !matrix_ok(m) ||
        fabs(m.a) + fabs(m.b) + fabs(m.c) + fabs(m.d) + fabs(m.e) + fabs(m.f) > 1e12)
        return false;
    double det = determinant(m);
    if (fabs(det) < 1e-12) return false;

    Box rect_bounds;
    int others = picture_clip(op, &rect_bounds);
    if (others < 0) return false;
    bool has_complex_clip = others > 0;
    rect_bounds = intersect(rect_bounds, (Box){0, 0, im->w, im->h});
    Box clip_hull = rect_bounds;
    for (const Clip *c = has_complex_clip ? op->draw->clip : NULL; c; c = c->parent) {
        Matrix cm = concat(op->base, c->ctm);
        Box b, cb = {INFINITY, INFINITY, -INFINITY, -INFINITY};
        if (axial(cm) && path_box(c->path, &b)) continue;
        for (int vi = 0; vi < c->path.n; ++vi) {
            Point p = map(cm, c->path.v[vi].p.x, c->path.v[vi].p.y);
            if (!isfinite(p.x) || !isfinite(p.y)) return false;
            if (p.x < cb.x0) cb.x0 = p.x;
            if (p.x > cb.x1) cb.x1 = p.x;
            if (p.y < cb.y0) cb.y0 = p.y;
            if (p.y > cb.y1) cb.y1 = p.y;
        }
        clip_hull = c->path.n ? intersect(clip_hull, cb) : (Box){0};
    }
    Box bbox = intersect(clip_hull, mapped_box(m, (Box){0, 0, 1, 1}));
    if (!nonempty(bbox)) return true;

    int wx0 = (int)floor(bbox.x0), wy0 = (int)floor(bbox.y0);
    int wx1 = (int)ceil(bbox.x1), wy1 = (int)ceil(bbox.y1);
    if (wx0 < 0) wx0 = 0;
    if (wy0 < 0) wy0 = 0;
    if (wx1 > im->w) wx1 = im->w;
    if (wy1 > im->h) wy1 = im->h;
    int bw = wx1 - wx0, bh = wy1 - wy0;
    if (bw <= 0 || bh <= 0) return true;

    // Waking the other threads costs more than a small picture. A pixel of a slanted
    // one takes longer, and far longer under a mask: there samples are cut into polygons.
    double work = (double)bw * bh * (axial(m) ? 1 : mask && mask->w ? 32 : 4) + (double)img->w * img->h;
    if (mask) work += (double)mask->w * mask->h;
    Pool *pool = (!allow_pool || work < 1 << 15) ? NULL : file_pool(file);
    float *extra_alpha = NULL;
    Byte *clip_alpha = NULL;
    if (has_complex_clip || ink.mask) {
        size_t npix = (size_t)bw * (size_t)bh;
        if (npix > (16u << 20)) return false;
        Byte *tmp_buf = mem_new(npix, 3);
        if (ink.mask) extra_alpha = mem_new(npix, sizeof *extra_alpha);
        else clip_alpha = mem_new(npix, 1);
        if (!tmp_buf || (ink.mask ? !extra_alpha : !clip_alpha)) {
            mem_free(extra_alpha);
            mem_free(clip_alpha);
            mem_free(tmp_buf);
            return false;
        }
        Pool *cpool = npix < CLIP_CHUNK ? NULL : pool;
        int nchunks = (int)((npix + CLIP_CHUNK - 1) / CLIP_CHUNK);
        Frame tmp = {.w = bw, .h = bh, .data = tmp_buf};
        bool first = true;
        bool cok = cut_by_clips(pool, op, wx0, wy0, &tmp, clip_alpha, extra_alpha, &first);
        if (cok && ink.mask) {
            float lut[256];
            Matrix mbase = op->base;
            mbase.e -= wx0;
            mbase.f -= wy0;
            ClipBufJob cj = {.tmp = tmp_buf, .ealpha = extra_alpha, .lut = lut, .npix = npix, .first = first};
            cok = parallel(cpool, nchunks, clip_zero_job, &cj) && blend_mask(file, &tmp, ink, mbase, lut) &&
                  parallel(cpool, nchunks, clip_merge_job, &cj);
        }
        mem_free(tmp_buf);
        if (!cok) {
            mem_free(extra_alpha);
            mem_free(clip_alpha);
            return false;
        }
    }

    RenderJob job = {.img = img,
                     .mask = (mask && mask->w) ? mask : NULL,
                     .im = im,
                     .layer = layer,
                     .extra_alpha = extra_alpha,
                     .clip_alpha = clip_alpha,
                     .wx0 = wx0,
                     .wy0 = wy0,
                     .bw = bw,
                     .bh = bh,
                     .rect_bounds = rect_bounds,
                     .ink = ink,
                     .is_axial = axial(m),
                     .is_transpose = (m.a == 0 && m.d == 0),
                     .abs_det = fabs(det)};

    // Prepare inverse transform T_dev_to_unit (used by bilinear and affine kernels)
    Matrix t2d = {m.a, m.b, -m.c, -m.d, m.e + m.c, m.f + m.d};
    Matrix d2t = {0};
    bool have_inv = invert(t2d, &d2t);
    if (have_inv) {
        job.ia = d2t.a;
        job.ib = d2t.b;
        job.ic = d2t.c;
        job.id = d2t.d;
        job.ie = d2t.e;
        job.inf = d2t.f;
    }

    // Enlarged image with /Interpolate true uses smooth bilinear interpolation
    // (reduced images always use exact box/polygon area integration).
    bool use_bilinear = false;
    if (img->interpolate && !img->stencil && have_inv) {
        double scale_x = hypot(d2t.a, d2t.b) * img->w;
        double scale_y = hypot(d2t.c, d2t.d) * img->h;
        if (scale_x < 0.75 && scale_y < 0.75 &&
            (!job.mask || (hypot(d2t.a, d2t.b) * job.mask->w < 1.0 && hypot(d2t.c, d2t.d) * job.mask->h < 1.0)))
            use_bilinear = true;
    }

    bool ok = false;
    Veil veil = {0};
    if (use_bilinear) {
        if (job.is_axial && !job.is_transpose && !img->stencil && (img->rgb8 || img->rgb || img->bits) &&
            (layer || ink.mode == NORMAL || ink.mode == MULTIPLY)) {
            BilinCol stack_bc[128];
            BilinCol *heap_bc = NULL;
            BilinCol *bc = bw <= 128 ? stack_bc : (heap_bc = mem_new((size_t)bw, sizeof *heap_bc));
            if (bc) {
                int k_in0 = bw, k_in1 = 0, cmin = img->w, cmax = 0;
                for (int k = 0; k < bw; ++k) {
                    int x = wx0 + k;
                    if (x < rect_bounds.x0 || x + 1 > rect_bounds.x1) continue;
                    double s0 = job.ia * x + job.ie, s1 = job.ia * (x + 1) + job.ie;
                    if (fmin(s0, s1) < 0.0 || fmax(s0, s1) > 1.0) continue;
                    if (k < k_in0) k_in0 = k;
                    if (k + 1 > k_in1) k_in1 = k + 1;
                    double u = (job.ia * (x + 0.5) + job.ie) * img->w - 0.5;
                    if (u < 0.0) u = 0.0;
                    if (u > img->w - 1) u = img->w - 1;
                    int i0 = (int)floor(u), i1 = i0 + 1 < img->w ? i0 + 1 : i0;
                    float fu = (float)(u - i0);
                    uint16_t iw0 = (uint16_t)((1.0f - fu) * 32768.0f + 0.5f);
                    if (iw0 > 32768u) iw0 = 32768u;
                    bc[k] = (BilinCol){
                        .i0 = i0, .i1 = i1, .w0 = 1.0f - fu, .w1 = fu, .iw0 = iw0, .iw1 = (uint16_t)(32768u - iw0)};
                    if (i0 < cmin) cmin = i0;
                    if (i1 + 1 > cmax) cmax = i1 + 1;
                }
                if (k_in0 < k_in1 && cmin < cmax) {
                    for (int k = k_in0; k < k_in1; ++k) {
                        bc[k].i0 -= cmin;
                        bc[k].i1 -= cmin;
                    }
                    job.bilin_cols = bc;
                    job.ax_cmin = cmin;
                    job.ax_cmax = cmax;
                    job.k_in0 = k_in0;
                    job.k_in1 = k_in1;
                    int slots = pool ? pool_threads(pool) : 1;
                    if (slots < 1) slots = 1;
                    if (slots > 32) slots = 32;
                    bool rb_ok = true;
                    if (cmax - cmin + 1 > STACK_RB) {
                        for (int s = 0; s < slots; ++s) {
                            job.slot_rb[s] = mem_new((size_t)(cmax - cmin + 1), sizeof(Four));
                            if (!job.slot_rb[s]) rb_ok = false;
                        }
                    }
                    if (rb_ok && job.mask) {
                        rb_ok = veil_open(&veil, &job, true, slots);
                        job.veil = &veil;
                    }
                    if (rb_ok) ok = parallel(pool, (bh + IMG_BAND - 1) / IMG_BAND, render_bilinear_axial_band, &job);
                    for (int s = 0; s < 32; ++s) mem_free(job.slot_rb[s]);
                } else {
                    ok = parallel(pool, bh, render_bilinear_row, &job);
                }
                mem_free(heap_bc);
            } else {
                ok = parallel(pool, bh, render_bilinear_row, &job);
            }
        } else {
            ok = parallel(pool, bh, render_bilinear_row, &job);
        }
    } else if (job.is_axial) {
        double ua = job.is_transpose ? m.b : m.a;
        double vd = job.is_transpose ? m.c : m.d;
        if (fabs(ua) < 1e-8 || fabs(vd) < 1e-8) {
            mem_free(extra_alpha);
            mem_free(clip_alpha);
            return false;
        }
        job.left = job.is_transpose ? m.f : m.e;
        job.top = job.is_transpose ? (m.e + m.c) : (m.f + m.d);
        if (job.mask) {
            int slots = pool_threads(pool);
            job.sx = job.mask->w / ua;
            job.sy = -job.mask->h / vd;
            if (!veil_open(&veil, &job, false, slots < 1 ? 1 : slots)) {
                veil_close(&veil);
                mem_free(extra_alpha);
                mem_free(clip_alpha);
                return false;
            }
            job.veil = &veil;
        }
        job.sx = img->w / ua;
        job.sy = -img->h / vd;

        if (img->bits) {
            ok = render_bits(pool, &job);
        } else {
            bool fast_enlarge = !job.is_transpose && !img->stencil && (img->rgb8 || img->rgb) &&
                                (layer || ink.mode == NORMAL || ink.mode == MULTIPLY) && fabs(job.sx) <= 1.000001 &&
                                fabs(job.sy) <= 2.0;
            if (fast_enlarge) {
                FastCol stack_fc[128];
                FastCol *heap_fc = NULL;
                FastCol *fc = bw <= 128 ? stack_fc : (heap_fc = mem_new((size_t)bw, sizeof *heap_fc));
                bool fc_ok = fc != NULL;
                int cmin = img->w, cmax = 0;
                for (int k = 0; fc_ok && k < bw; ++k) {
                    int x = wx0 + k;
                    AxisSpan u = axis_span(x, rect_bounds.x0, rect_bounds.x1, job.left, job.sx, img->w);
                    if (u.scale <= 0.0) {
                        fc[k] = (FastCol){0};
                        continue;
                    }
                    int i0 = (int)floor(u.low), i1 = (int)ceil(u.high);
                    if (i0 < 0) i0 = 0;
                    if (i1 > img->w) i1 = img->w;
                    if (i1 <= i0) {
                        fc[k] = (FastCol){0};
                        continue;
                    }
                    if (i1 - i0 > 2) {
                        fc_ok = false;
                        break;
                    }
                    if (i1 == i0 + 1) {
                        float w0 = (float)((u.high - u.low) * u.scale);
                        fc[k] = (FastCol){.i0 = i0, .w0 = w0, .w1 = 0.0f, .ucov = w0, .iw0 = 32768, .iw1 = 0};
                    } else {
                        float w0 = (float)((i0 + 1 - u.low) * u.scale);
                        float w1 = (float)((u.high - (i0 + 1)) * u.scale);
                        float ucov = w0 + w1;
                        uint16_t iw0 = (uint16_t)(w0 * 32768.0f + 0.5f);
                        if (iw0 > 32768) iw0 = 32768;
                        fc[k] = (FastCol){
                            .i0 = i0, .w0 = w0, .w1 = w1, .ucov = ucov, .iw0 = iw0, .iw1 = (uint16_t)(32768 - iw0)};
                    }
                    if (i0 < cmin) cmin = i0;
                    if (i1 > cmax) cmax = i1;
                }
                if (fc_ok) {
                    if (cmin < cmax) {
                        for (int k = 0; k < bw; ++k)
                            if (fc[k].ucov > 0.0f) fc[k].i0 -= cmin;
                        job.fast_cols = fc;
                        job.ax_cmin = cmin;
                        job.ax_cmax = cmax;
                        int slots = pool ? pool_threads(pool) : 1;
                        if (slots < 1) slots = 1;
                        if (slots > 32) slots = 32;
                        bool rb_ok = true;
                        if (cmax - cmin + 1 > STACK_RB) {
                            for (int s = 0; s < slots; ++s) {
                                job.slot_rb[s] = mem_new((size_t)(cmax - cmin + 1), sizeof(Four));
                                if (!job.slot_rb[s]) rb_ok = false;
                            }
                        }
                        if (rb_ok) ok = parallel(pool, (bh + IMG_BAND - 1) / IMG_BAND, render_axial_enlarge_band, &job);
                        for (int s = 0; s < 32; ++s) mem_free(job.slot_rb[s]);
                    } else {
                        ok = true;
                    }
                    mem_free(heap_fc);
                    if (ok) {
                        veil_close(&veil);
                        mem_free(extra_alpha);
                        mem_free(clip_alpha);
                        return true;
                    }
                } else {
                    mem_free(heap_fc);
                }
            }
            ok = render_shrunk(pool, &job);
        }
    } else {
        if (!have_inv) {
            mem_free(extra_alpha);
            mem_free(clip_alpha);
            return false;
        }
        // Work bound for pathological huge rotated reductions
        double scale_x = hypot(d2t.a, d2t.b) * fmax(img->w, job.mask ? job.mask->w : 0);
        double scale_y = hypot(d2t.c, d2t.d) * fmax(img->h, job.mask ? job.mask->h : 0);
        if ((scale_x + 2.0) * (scale_y + 2.0) * (double)bw * (double)bh > 4e9) {
            mem_free(extra_alpha);
            mem_free(clip_alpha);
            return false;
        }
        ok = render_affine(pool, &job);
    }

    veil_close(&veil);
    mem_free(extra_alpha);
    mem_free(clip_alpha);
    return ok;
}

static bool render_decoded(File *file, Frame *im, const Placed *op, const DecodedImage *img, const DecodedMask *mask)
{ return render_decoded_ex(file, im, NULL, op, img, mask, true); }

static bool all_opaque(const DecodedImage *img, const DecodedMask *mask)
{
    return !img->alpha && !img->stencil && !(mask && mask->w) &&
           (!img->bits || (img->two[0][3] == 65535 && img->two[1][3] == 65535));
}

// Colours and mask of a picture that fills all pixels, or nothing.
static bool veiled_cutout(File *file, const Placed *op, Cutout *s)
{
    const Obj d = resolve(file, op->draw->resource);
    const Matrix m = op->ctm;
    Buffer samples = {0};
    size_t across, down;
    int w, h;
    if (!field(d, "SMask").kind || field(d, "Mask").kind || field(d, "SMaskInData").kind ||
        !natural(get(file, d, "Width"), 32768, &across) || !natural(get(file, d, "Height"), 32768, &down))
        return false;
    // What is to be smoothed is done with its mask.
    const bool larger = across < .75 * (fabs(m.a) + fabs(m.b)) && down < .75 * (fabs(m.c) + fabs(m.d));
    if ((larger && word(get(file, d, "Interpolate"), "true")) || !load_veil(file, d, &samples, &w, &h)) return false;
    Frame im = {.w = s->w, .h = s->h, .data = mem_zero((size_t)s->w * (size_t)s->h, 3)};
    DecodedImage own = {0};
    bool handled = false, ok = im.data && try_stream_rgb8(file, &im, op, true, &handled);
    if (!handled)
        ok = im.data && load_colors(file, d, &own) && all_opaque(&own, NULL) && !own.empty &&
             render_decoded(file, &im, op, &own, NULL);
    decoded_image_free(&own);
    ok = ok && (!samples.len || draw_veil(file_pool(file), samples.data, w, h, m, s));
    discard(&samples);
    if (ok) s->rgb = im.data;
    else {
        mem_free(im.data);
        mem_free(s->veil);
        s->veil = NULL;
    }
    return ok;
}

// Draw a picture alone, without clips. Its samples may have been decoded before.
bool image_cutout(File *file, const Placed *op, const DecodedImage *img, const DecodedMask *mask, Cutout *s)
{
    Obj d = op->draw->resource;
    Frame im = {.w = s->w, .h = s->h};
    const size_t area = (size_t)s->w * (size_t)s->h;
    // Then what is not transparent itself leaves nothing of the page.
    const bool whole = axial(op->ctm) && contains(mapped_box(op->ctm, (Box){0, 0, 1, 1}), (Box){0, 0, s->w, s->h});
    if (!img && whole && veiled_cutout(file, op, s)) return true;
    DecodedImage own = {0};
    DecodedMask hole = {0};
    bool ok = true;
    if (!img) {
        bool handled = false;
        if (whole && !field(d, "Mask").kind) {
            im.data = mem_zero(area, 3);
            ok = im.data && try_stream_rgb8(file, &im, op, false, &handled);
        }
        if (!handled) ok = load_decoded_image_direct(file, d, &own, &hole);
        else if (ok) s->rgb = im.data;
        if (handled || !ok) {
            if (!ok) mem_free(im.data);
            return ok;
        }
        img = &own;
        mask = &hole;
    }
    if (whole && all_opaque(img, mask) && !img->empty) {
        if (!im.data) im.data = mem_zero(area, 3);
        ok = im.data && render_decoded(file, &im, op, img, mask);
        if (ok) s->rgb = im.data;
        else mem_free(im.data);
    } else {
        mem_free(im.data);
        im.data = NULL;
        Fine *layer = mem_zero(area, sizeof *layer);
        ok = layer && render_decoded_ex(file, &im, layer, op, img, mask, true);
        if (ok) s->mixed = layer;
        else mem_free(layer);
    }
    decoded_image_free(&own);
    decoded_mask_free(&hole);
    return ok;
}

typedef struct {
    Frame *im;
    const Cutout *s;
    const Byte *cover;
    int x, y, from, to;
    float alpha;
    Blend mode;
} Laid;

// Colours by their opacity over a row of the page.
static void lay_veiled(Byte *restrict q, const Byte *restrict c, const Byte *restrict veil, size_t n)
{
    enum { PART = 32 };
    for (size_t i = 0; i < n; i += PART) {
        const size_t m = n - i < PART ? n - i : PART;
        uint16_t a[3 * PART];
        unsigned any = 0, all = 255;
        for (size_t k = 0; k < m; ++k) {
            any |= veil[i + k];
            all &= veil[i + k];
        }
        if (!any) continue;
        if (all == 255) {
            memcpy(q + 3 * i, c + 3 * i, 3 * m);
            continue;
        }
        for (size_t k = 0; k < m; ++k) a[3 * k] = a[3 * k + 1] = a[3 * k + 2] = veil[i + k];
        // (v+(v>>8))>>8 of v = x+128 is x/255, rounded
        for (size_t k = 0; k < 3 * m; ++k) {
            const uint16_t v = (uint16_t)(q[3 * i + k] * (255 - a[k]) + c[3 * i + k] * a[k] + 128);
            q[3 * i + k] = (Byte)((v + (v >> 8)) >> 8);
        }
    }
}

static bool lay_row(void *arg, int index, int slot)
{
    (void)slot;
    const Laid *l = arg;
    const Cutout *s = l->s;
    const size_t at = (size_t)index * (size_t)s->w, n = (size_t)(l->to - l->from);
    const Byte *cover = l->cover ? l->cover + at : NULL, *c = s->rgb ? s->rgb + 3 * at : NULL,
               *veil = s->veil ? s->veil + at : NULL;
    const Fine *v = s->mixed ? s->mixed + at : NULL;
    Byte *q = l->im->data + 3 * ((size_t)(l->y + index) * (size_t)l->im->w + (size_t)(l->x + l->from));
    const bool plainly = l->alpha == 1 && l->mode == NORMAL;
    if (c && plainly && !cover) {
        if (veil) lay_veiled(q, c + 3 * l->from, veil + l->from, n);
        else memcpy(q, c + 3 * l->from, 3 * n);
        return true;
    }
    for (int x = l->from; x < l->to; ++x, q += 3) {
        float share = l->alpha;
        if (cover) {
            if (!cover[x]) continue;
            share *= (float)cover[x] * (1 / 255.f);
        }
        if (veil) {
            if (!veil[x]) continue;
            share *= (float)veil[x] * (1 / 255.f);
        }
        if (v) {
            Four own = coarse(v[x], share);
            if (own[3] > 0) lay_on(q, own, l->mode);
        } else if (plainly && share == 1) memcpy(q, c + 3 * x, 3);
        else lay_on(q, (Four){(float)c[3 * x], (float)c[3 * x + 1], (float)c[3 * x + 2], 1} * share, l->mode);
    }
    return true;
}

// With the first pixel at x and y. The cover has as many pixels as the cutout.
void image_lay(Pool *pool, Frame *im, const Cutout *s, int x, int y, const Byte *cover, double alpha, Blend mode)
{
    Laid l = {im, s, cover, x, y, x < 0 ? -x : 0, x + s->w > im->w ? im->w - x : s->w, (float)alpha, mode};
    const bool easy = s->rgb && !cover && alpha == 1 && mode == NORMAL;
    if ((size_t)s->w * (size_t)s->h < (easy ? 1u << 20 : 1u << 16)) pool = NULL;
    if (l.from < l.to && y >= 0 && y + s->h <= im->h) parallel(pool, s->h, lay_row, &l);
}

// Document-local zero-copy LRU cache of recently unpacked pictures (up to 64
// entries / 8 MiB total). Avoids re-decoding and copying repeated icons or
// pattern tiles; its keys point into the mapped PDF which outlives the pool.
enum { PIC_CACHE_SLOTS = 64, PIC_CACHE_MAX_BYTES = 8u << 20 };

typedef struct {
    uint64_t key;
    uint64_t stamp;
    size_t bytes;
    DecodedImage img;
    DecodedMask mask;
} PictureEntry;

typedef struct {
    const File *file;
    uint64_t keys[PIC_CACHE_SLOTS];
    PictureEntry entries[PIC_CACHE_SLOTS];
    size_t total_bytes;
    uint64_t clock;
    int used;
} PictureCache;

static inline uint64_t picture_key(Obj d)
{
    if (d.kind == REF && d.id > 0)
        return ((uint64_t)(uint32_t)d.id << 1) | ((uint64_t)(uint32_t)d.generation << 33) | 1u;
    return (uint64_t)(uintptr_t)d.raw.data & ~UINT64_C(1);
}

static size_t decoded_mem_bytes(const DecodedImage *img, const DecodedMask *mask)
{
    size_t n = 0;
    if (img->rgb) n += (size_t)img->w * (size_t)img->h * 6;
    if (img->rgb8) n += (size_t)img->w * (size_t)img->h * 3;
    if (img->alpha) n += (size_t)img->w * (size_t)img->h * 2;
    if (img->bits) n += img->stride * (size_t)img->h + 8;
    if (mask && mask->alpha) n += (size_t)mask->w * (size_t)mask->h * 2;
    if (mask && mask->bits) n += mask->stride * (size_t)mask->h + 8;
    return n;
}

#ifndef EMIPDF_NO_CACHE
static void clear_picture_cache(PictureCache *pc)
{
    for (int i = 0; i < pc->used; ++i) {
        if (pc->keys[i]) {
            decoded_image_free(&pc->entries[i].img);
            decoded_mask_free(&pc->entries[i].mask);
            pc->keys[i] = 0;
            pc->entries[i] = (PictureEntry){0};
        }
    }
    pc->total_bytes = 0;
    pc->used = 0;
}

static void drop_picture_cache(void *p)
{
    PictureCache *pc = p;
    clear_picture_cache(pc);
    mem_free(pc);
}
#endif

static const PictureEntry *find_picture(const File *file, Keepsake *keep, uint64_t key)
{
#ifdef EMIPDF_NO_CACHE
    (void)file;
    (void)keep;
    (void)key;
    return NULL;
#else
    if (!keep || !keep->data || !key) return NULL;
    PictureCache *pc = keep->data;
    if (pc->file != file) return NULL;
    int n = pc->used;
    const uint64_t *keys = pc->keys;
    for (int i = 0; i < n; ++i) {
        if (keys[i] == key) {
            pc->entries[i].stamp = ++pc->clock;
            return &pc->entries[i];
        }
    }
    return NULL;
#endif
}

const DecodedImage *image_kept(File *file, Obj d, const DecodedMask **mask)
{
    const PictureEntry *hit = find_picture(file, pool_keepsake(file_pool(file), KEEP_PICTURE), picture_key(d));
    *mask = hit ? &hit->mask : NULL;
    return hit ? &hit->img : NULL;
}

static void keep_picture(const File *file, Keepsake *keep, uint64_t key, DecodedImage *img, DecodedMask *mask)
{
#ifdef EMIPDF_NO_CACHE
    (void)file;
    (void)keep;
    (void)key;
    (void)img;
    (void)mask;
#else
    if (!keep || !key) return;
    size_t bytes = decoded_mem_bytes(img, mask);
    if (bytes > PIC_CACHE_MAX_BYTES) return;
    PictureCache *pc = keep->data;
    if (!pc) {
        pc = mem_zero(1, sizeof *pc);
        if (!pc) return;
        pc->file = file;
        *keep = (Keepsake){pc, drop_picture_cache};
    } else if (pc->file != file) {
        clear_picture_cache(pc);
        pc->file = file;
    }
    while (pc->total_bytes + bytes > PIC_CACHE_MAX_BYTES) {
        int victim = -1;
        for (int i = 0; i < pc->used; ++i) {
            if (pc->keys[i] && (victim < 0 || pc->entries[i].stamp < pc->entries[victim].stamp)) victim = i;
        }
        if (victim < 0) break;
        pc->total_bytes -= pc->entries[victim].bytes;
        decoded_image_free(&pc->entries[victim].img);
        decoded_mask_free(&pc->entries[victim].mask);
        pc->keys[victim] = 0;
        pc->entries[victim] = (PictureEntry){0};
    }
    int slot = -1;
    if (pc->used < PIC_CACHE_SLOTS) {
        for (int i = 0; i < pc->used; ++i) {
            if (!pc->keys[i]) {
                slot = i;
                break;
            }
        }
        if (slot < 0) slot = pc->used++;
    } else {
        for (int i = 0; i < PIC_CACHE_SLOTS; ++i) {
            if (!pc->keys[i]) {
                slot = i;
                break;
            }
            if (slot < 0 || pc->entries[i].stamp < pc->entries[slot].stamp) slot = i;
        }
    }
    if (pc->keys[slot]) {
        pc->total_bytes -= pc->entries[slot].bytes;
        decoded_image_free(&pc->entries[slot].img);
        decoded_mask_free(&pc->entries[slot].mask);
    }
    pc->keys[slot] = key;
    pc->entries[slot] = (PictureEntry){.key = key, .stamp = ++pc->clock, .bytes = bytes, .img = *img, .mask = *mask};
    pc->total_bytes += bytes;
    *img = (DecodedImage){0};
    *mask = (DecodedMask){0};
#endif
}

// A picture in JPEG 2000 that is not small. fallback.c decodes it without the
// detail that is finer than the page.
static bool wavelets(File *file, Obj picture)
{
    size_t w, h;
    Obj filter = get(file, picture, "Filter"), last = filter;
    for (int i = 0; filter.kind == ARRAY && i < 9; ++i) {
        Obj next = resolve(file, item(filter, i));
        if (!next.kind) break;
        last = next;
    }
    return name(last, "JPXDecode") && natural(get(file, picture, "Width"), 65536, &w) &&
           natural(get(file, picture, "Height"), 65536, &h) && w * h > 1u << 18;
}

bool image_layer(File *file, Frame *im, const Placed *placed)
{
    Placed whole = *placed, *op = &whole;
    Box seen;
    if (picture_clip(op, &seen) < 0) return false;
    Box page = {0, 0, im->w, im->h};
    if (!nonempty(intersect(seen, page))) return true;
    op->ctm = picture_place(op->ctm, page, op->draw);
    // Inline images: decode via decode_inline_image and render with full Tier 2 pipeline
    if (op->draw->samples) {
        if (op->draw->ink.pattern && op->draw->samples->stencil) return picture_layer(file, im, op);
        DecodedImage img = {0};
        bool ok = decode_inline_image(file, op->draw->samples, &img) && render_decoded(file, im, op, &img, NULL);
        decoded_image_free(&img);
        return ok;
    }

    Obj d = op->draw->resource;
    // Check document-local zero-copy picture cache BEFORE try_stream_rgb8 so
    // repeated small icons skip all PDF dictionary parsing on cache hit.
    Keepsake *keep = pool_keepsake(file_pool(file), KEEP_PICTURE);
    uint64_t pkey = picture_key(d);
    const PictureEntry *hit = find_picture(file, keep, pkey);
    if (hit) {
        if (op->draw->ink.pattern && hit->img.stencil) return picture_layer(file, im, op);
        if (render_decoded(file, im, op, &hit->img, &hit->mask)) return true;
    }

    // Stencil ImageMask filled with a Pattern delegates directly without wasting decode work.
    if (op->draw->ink.pattern && word(get(file, d, "ImageMask"), "true")) return picture_layer(file, im, op);

    // Fast streaming Tier 1 path for large axial reduced RGB8 images (photographs, scans and the like)
    bool handled = false;
    bool stream_ok = try_stream_rgb8(file, im, op, false, &handled);
    if (handled) return stream_ok;

    if (wavelets(file, d) && picture_layer(file, im, op)) return true;

    // General Tier 2 path (all color spaces, depths, filters, masks, clips, rotations, blends)
    DecodedImage img = {0};
    DecodedMask mask = {0};
    bool ok = load_decoded_image_direct(file, d, &img, &mask) && render_decoded(file, im, op, &img, &mask);
    if (ok) keep_picture(file, keep, pkey, &img, &mask);
    decoded_image_free(&img);
    decoded_mask_free(&mask);
    if (ok) return true;
    // Never pass definitely impossible/hostile JPEG streams to fallback.
    Obj fl = get(file, d, "Filter");
    if (name(fl, "DCTDecode") || name(fl, "DCT") ||
        (fl.kind == ARRAY && (name(item(fl, 0), "DCTDecode") || name(item(fl, 0), "DCT")) && !item(fl, 1).kind)) {
        size_t jw = 0, jh = 0;
        Bytes jraw = {0};
        if (natural(get(file, d, "Width"), 65536, &jw) && natural(get(file, d, "Height"), 65536, &jh) &&
            stream_payload(file, d, &jraw) && codec_jpeg_unreasonable(jraw, (int)jw, (int)jh, 3))
            return false;
    }
    // Larger pictures, other colour spaces and codecs are up to fallback.c.
    return picture_layer(file, im, op);
}

enum { WAVE_MAX_OPS = 512, WAVE_MAX_PICS = 64, WAVE_MAX_PIXELS = 1u << 20 };

typedef struct {
    Placed op;
    int wx0, wy0, wx1, wy1;
    int pic_idx;  // >= 0: wave_pics index, -1: inline image, -2: empty/clipped out
} WaveOp;

typedef struct {
    uint64_t key;
    const DecodedImage *img;
    const DecodedMask *mask;
    DecodedImage owned_img;
    DecodedMask owned_mask;
    bool owned;
} WavePic;

typedef struct {
    File *file;
    Frame *im;
    const WaveOp *ops;
    const WavePic *pics;
    bool *ok;
} WaveJob;

static bool image_wave_job(void *arg, int idx, int slot)
{
    (void)slot;
    const WaveJob *wj = arg;
    const WaveOp *wop = &wj->ops[idx];
    if (wop->pic_idx == -2) {
        wj->ok[idx] = true;
        return true;
    }
    if (wop->pic_idx < 0) {
        DecodedImage img = {0};
        bool ok = decode_inline_image(wj->file, wop->op.draw->samples, &img) &&
                  render_decoded_ex(wj->file, wj->im, NULL, &wop->op, &img, NULL, false);
        decoded_image_free(&img);
        wj->ok[idx] = ok;
        return true;
    }
    const WavePic *wp = &wj->pics[wop->pic_idx];
    wj->ok[idx] = render_decoded_ex(wj->file, wj->im, NULL, &wop->op, wp->img, wp->mask, false);
    return true;
}

int image_run(File *file, Frame *im, const Placed *ops, int count)
{
    Pool *pool = file_pool(file);
    if (!pool || pool_threads(pool) <= 1 || count < 4 || im->w <= 0 || im->h <= 0 ||
        (size_t)im->w * (size_t)im->h <= (1u << 20))
        return 0;

    WaveOp wave[WAVE_MAX_OPS];
    uint64_t occ[64] = {0};
    int limit = count < WAVE_MAX_OPS ? count : WAVE_MAX_OPS;
    int nwave = 0, active = 0;
    size_t total_px = 0;

    // Pass 1: find longest contiguous prefix of pairwise-disjoint eligible images
    for (int k = 0; k < limit; ++k) {
        const Draw *d = ops[k].draw;
        if (d->kind != IMAGE || d->ink.pattern || d->ink.mask) break;
        if (d->samples) {
            if (d->samples->n != 1 && d->samples->n != 3) break;
        }
        Placed op = ops[k];
        Box page = {0, 0, im->w, im->h}, rect_bounds;
        Matrix m = op.ctm = picture_place(op.ctm, page, d);
        if (!matrix_ok(m) || fabs(m.a) + fabs(m.b) + fabs(m.c) + fabs(m.d) + fabs(m.e) + fabs(m.f) > 1e12 ||
            fabs(determinant(m)) < 1e-12 || picture_clip(&op, &rect_bounds))
            break;
        rect_bounds = intersect(rect_bounds, page);
        Box bbox = intersect(rect_bounds, mapped_box(m, (Box){0, 0, 1, 1}));
        if (!nonempty(bbox)) {
            wave[nwave++] = (WaveOp){.op = op, .pic_idx = -2};
            continue;
        }
        int wx0 = (int)floor(bbox.x0), wy0 = (int)floor(bbox.y0);
        int wx1 = (int)ceil(bbox.x1), wy1 = (int)ceil(bbox.y1);
        if (wx0 < 0) wx0 = 0;
        if (wy0 < 0) wy0 = 0;
        if (wx1 > im->w) wx1 = im->w;
        if (wy1 > im->h) wy1 = im->h;
        if (wx1 <= wx0 || wy1 <= wy0) {
            wave[nwave++] = (WaveOp){.op = op, .pic_idx = -2};
            continue;
        }
        size_t px = (size_t)(wx1 - wx0) * (size_t)(wy1 - wy0);
        if (px > WAVE_MAX_PIXELS) break;
        int gx0 = (int)((int64_t)wx0 * 64 / im->w);
        int gx1 = (int)((int64_t)(wx1 - 1) * 64 / im->w);
        int gy0 = (int)((int64_t)wy0 * 64 / im->h);
        int gy1 = (int)((int64_t)(wy1 - 1) * 64 / im->h);
        if (gx0 < 0) gx0 = 0;
        if (gx1 > 63) gx1 = 63;
        if (gy0 < 0) gy0 = 0;
        if (gy1 > 63) gy1 = 63;
        uint64_t xmask = (gx1 - gx0 >= 63) ? ~UINT64_C(0) : (((UINT64_C(1) << (gx1 - gx0 + 1)) - 1u) << gx0);
        bool coarse = false;
        for (int gy = gy0; gy <= gy1; ++gy) {
            if (occ[gy] & xmask) {
                coarse = true;
                break;
            }
        }
        if (coarse) {
            bool overlap = false;
            for (int j = 0; j < nwave; ++j) {
                if (wave[j].pic_idx == -2) continue;
                if (wx0 < wave[j].wx1 && wave[j].wx0 < wx1 && wy0 < wave[j].wy1 && wave[j].wy0 < wy1) {
                    overlap = true;
                    break;
                }
            }
            if (overlap) break;
        }
        for (int gy = gy0; gy <= gy1; ++gy) occ[gy] |= xmask;
        wave[nwave++] =
            (WaveOp){.op = op, .wx0 = wx0, .wy0 = wy0, .wx1 = wx1, .wy1 = wy1, .pic_idx = d->samples ? -1 : 0};
        ++active;
        total_px += px;
    }

    if (active < 2 || total_px < (1u << 14)) return 0;

    // Pass 2: resolve unique XObjects on the main thread without mutating PictureCache
    WavePic pics[WAVE_MAX_PICS];
    int npics = 0;
    Keepsake *keep = pool_keepsake(pool, KEEP_PICTURE);
    for (int k = 0; k < nwave; ++k) {
        if (wave[k].pic_idx < 0) continue;
        Obj res = wave[k].op.draw->resource;
        uint64_t pkey = picture_key(res);
        int found = -1;
        for (int j = 0; j < npics; ++j) {
            if (pics[j].key == pkey) {
                found = j;
                break;
            }
        }
        if (found >= 0) {
            wave[k].pic_idx = found;
            continue;
        }
        if (npics >= WAVE_MAX_PICS) {
            nwave = k;
            break;
        }
        const PictureEntry *hit = find_picture(file, keep, pkey);
        if (hit) {
            pics[npics] = (WavePic){.key = pkey, .img = &hit->img, .mask = &hit->mask, .owned = false};
            wave[k].pic_idx = npics++;
            continue;
        }
        // Leave large minified uncached photos for try_stream_rgb8, and JPX for wavelets().
        if (wavelets(file, res)) {
            nwave = k;
            break;
        }
        if (axial(wave[k].op.ctm)) {
            Matrix m = wave[k].op.ctm;
            bool tr = !m.a;
            double u = tr ? m.b : m.a, v = tr ? -m.c : -m.d;
            size_t rw = 0, rh = 0;
            if (natural(get(file, res, "Width"), 1u << 22, &rw) && natural(get(file, res, "Height"), 1u << 22, &rh) &&
                rw * rh >= (1u << 16) && fabs(u) <= 0.5 * rw && fabs(v) <= 0.5 * rh) {
                nwave = k;
                break;
            }
        }
        pics[npics] = (WavePic){.key = pkey, .owned = true};
        if (!load_decoded_image_direct(file, res, &pics[npics].owned_img, &pics[npics].owned_mask)) {
            decoded_image_free(&pics[npics].owned_img);
            decoded_mask_free(&pics[npics].owned_mask);
            nwave = k;
            break;
        }
        pics[npics].img = &pics[npics].owned_img;
        pics[npics].mask = &pics[npics].owned_mask;
        wave[k].pic_idx = npics++;
    }

    int ready_active = 0;
    for (int k = 0; k < nwave; ++k)
        if (wave[k].pic_idx != -2) ++ready_active;
    if (ready_active < 2) {
        for (int j = 0; j < npics; ++j) {
            if (pics[j].owned) {
                keep_picture(file, keep, pics[j].key, &pics[j].owned_img, &pics[j].owned_mask);
                decoded_image_free(&pics[j].owned_img);
                decoded_mask_free(&pics[j].owned_mask);
            }
        }
        return 0;
    }

    bool op_ok[WAVE_MAX_OPS];
    WaveJob wj = {.file = file, .im = im, .ops = wave, .pics = pics, .ok = op_ok};
    bool par_ok = parallel(pool, nwave, image_wave_job, &wj);

    for (int j = 0; j < npics; ++j) {
        if (pics[j].owned) {
            keep_picture(file, keep, pics[j].key, &pics[j].owned_img, &pics[j].owned_mask);
            decoded_image_free(&pics[j].owned_img);
            decoded_mask_free(&pics[j].owned_mask);
        }
    }
    if (!par_ok) return -1;
    for (int k = 0; k < nwave; ++k) {
        if (!op_ok[k] && !image_layer(file, im, ops + k)) return -1;
    }
    return nwave;
}

// The backgrounds of web pages are patterns that repeat a picture. Its copies
// do not cover each other, so every column and every row of the page can look
// up which samples it shows, whatever the size of a copy.
typedef struct {
    int sample;
    float part;
} Tap;
typedef struct {
    int *first;
    Tap *tap;
    int n, cap;
} Taps;
enum { TAPS = 1 << 20, KEPT_LINES = 4, REPEAT_ROWS = 32 };

static bool add_tap(Taps *t, int sample, double part)
{
    if (t->n == t->cap) {
        int cap = t->cap ? 2 * t->cap : 1024;
        Tap *v = cap <= TAPS ? mem_resize(t->tap, (size_t)cap, sizeof *v) : NULL;
        if (!v) return false;
        t->tap = v;
        t->cap = cap;
    }
    t->tap[t->n++] = (Tap){sample, (float)part};
    return true;
}

// What count pixels after the first one show, between lo and hi, of a line of n
// samples that has this size, begins at the origin and again after each period.
static bool look_up(Taps *t, int from, int count, double lo, double hi, double origin, double size, double period,
                    int n, bool mirrored, bool smooth)
{
    t->first = mem_new((size_t)count + 1, sizeof *t->first);
    if (!t->first) return false;
    for (int k = 0; k < count; ++k) {
        double a = fmax(lo, from + k), b = fmin(hi, from + k + 1);
        t->first[k] = t->n;
        for (double i = floor((a - origin) / period); origin + i * period < b; ++i) {
            double left = origin + i * period, s = fmax(a, left), e = fmin(b, left + size);
            if (e - s < 1e-6) continue;
            double u = (s - left) * n / size, v = (e - left) * n / size;
            if (mirrored) {
                double w = n - u;
                u = n - v;
                v = w;
            }
            u = fmax(0, u);
            v = fmin(n, v);
            if (smooth) {
                double c = fmax(0, fmin(n - 1, .5 * (u + v) - .5));
                int j = (int)c;
                if (!add_tap(t, j, (e - s) * (1 - (c - j))) || (c > j && !add_tap(t, j + 1, (e - s) * (c - j))))
                    return false;
            } else
                for (int j = (int)u; j < v; ++j)
                    if (!add_tap(t, j, (fmin(j + 1, v) - fmax(j, u)) * size / n)) return false;
        }
    }
    t->first[count] = t->n;
    return true;
}

typedef struct {
    Frame *im;
    const DecodedImage *img;
    Taps x, y;
    int x0, y0, w, h;
    float alpha;
    Four *room[32];  // for each thread
} Repeat;

static inline Four repeat_sample(const DecodedImage *img, size_t i)
{
    Four c = img->rgb8 ? (Four){img->rgb8[3 * i], img->rgb8[3 * i + 1], img->rgb8[3 * i + 2], 1}
                       : (Four){img->rgb[3 * i], img->rgb[3 * i + 1], img->rgb[3 * i + 2], 257} * (1.f / 257);
    return img->alpha ? c * (img->alpha[i] * (1.f / 65535)) : c;
}

// A line of samples as the columns of the page show it.
static void repeat_across(const Repeat *r, int sample, Four *out)
{
    size_t row = (size_t)sample * r->img->w;
    const Tap *t = r->x.tap;
    for (int k = 0, i = 0; k < r->w; ++k) {
        Four sum = {0};
        for (; i < r->x.first[k + 1]; ++i) sum += repeat_sample(r->img, row + t[i].sample) * t[i].part;
        out[k] = sum;
    }
}

static bool repeat_down(void *arg, int band, int slot)
{
    Repeat *r = arg;
    size_t w = (size_t)r->w;
    if (!r->room[slot]) r->room[slot] = mem_new(w * (KEPT_LINES + 1), sizeof(Four));
    Four *room = r->room[slot], *sum = room + w * KEPT_LINES;
    if (!room) return false;
    int kept[KEPT_LINES] = {-1, -1, -1, -1};
    for (int y = band * REPEAT_ROWS; y < r->h && y < (band + 1) * REPEAT_ROWS; ++y) {
        int first = r->y.first[y], end = r->y.first[y + 1];
        for (int i = first; i < end; ++i) {
            Tap t = r->y.tap[i];
            Four *line = room + w * (size_t)(t.sample % KEPT_LINES);
            if (kept[t.sample % KEPT_LINES] != t.sample) repeat_across(r, t.sample, line);
            kept[t.sample % KEPT_LINES] = t.sample;
            float part = t.part * r->alpha;
            if (i == first)
                for (size_t k = 0; k < w; ++k) sum[k] = line[k] * part;
            else
                for (size_t k = 0; k < w; ++k) sum[k] += line[k] * part;
        }
        Byte *q = r->im->data + 3 * ((size_t)(r->y0 + y) * r->im->w + r->x0);
        for (size_t k = 0; first < end && k < w; ++k, q += 3) {
            Four c = sum[k];
            float rest = c[3] < 1 - 1e-4f ? 1 - c[3] : 0;
            q[0] = (Byte)(c[0] + rest * q[0] + .5f);
            q[1] = (Byte)(c[1] + rest * q[1] + .5f);
            q[2] = (Byte)(c[2] + rest * q[2] + .5f);
        }
    }
    return true;
}

bool image_repeat(File *file, Frame *im, const Program *p, Matrix world, Box clip, double alpha)
{
    const Draw *d = p->first;
    if (!p->complete || !d || d->next || d->kind != IMAGE || d->samples || d->clip || !plain(d->ink) ||
        !matrix_ok(world) || !(p->dx > 0 && p->dy > 0))
        return false;
    Matrix m = concat(world, d->ctm);
    double period[2] = {fabs(world.a) * p->dx, fabs(world.d) * p->dy};
    Box unit = {0, 0, 1, 1}, at = mapped_box(m, unit), cell = mapped_box(world, p->box);
    double w = at.x1 - at.x0, h = at.y1 - at.y0;
    if (world.b || world.c || m.b || m.c || !matrix_ok(m) || !(w >= 1 && h >= 1) || at.x0 < cell.x0 - .01 ||
        at.x1 > cell.x1 + .01 || at.y0 < cell.y0 - .01 || at.y1 > cell.y1 + .01 || w > period[0] + .01 ||
        h > period[1] + .01)
        return false;
    clip = intersect(clip, (Box){0, 0, im->w, im->h});
    if (!nonempty(clip)) return true;

    Keepsake *keep = pool_keepsake(file_pool(file), KEEP_PICTURE);
    uint64_t key = picture_key(d->resource);
    const PictureEntry *hit = find_picture(file, keep, key);
    DecodedImage own = {0};
    DecodedMask mask = {0};
    bool ok = hit || load_decoded_image_direct(file, d->resource, &own, &mask);
    const DecodedImage *img = hit ? &hit->img : &own;
    if ((hit ? hit->mask.w : mask.w) || img->stencil || img->bits || img->empty || (!img->rgb8 && !img->rgb))
        ok = false;
    Repeat r = {.im = im, .img = img, .alpha = (float)alpha, .x0 = (int)clip.x0, .y0 = (int)clip.y0};
    r.w = (int)ceil(clip.x1) - r.x0;
    r.h = (int)ceil(clip.y1) - r.y0;
    // Only pictures that are enlarged are smoothed.
    bool smooth = ok && img->interpolate && img->w < .75 * w && img->h < .75 * h;
    ok = ok &&
         look_up(&r.x, r.x0, r.w, clip.x0, clip.x1, at.x0, fmin(w, period[0]), period[0], img->w, m.a < 0, smooth) &&
         look_up(&r.y, r.y0, r.h, clip.y0, clip.y1, at.y0, fmin(h, period[1]), period[1], img->h, m.d > 0, smooth) &&
         parallel((size_t)r.w * r.h < 1 << 14 ? NULL : file_pool(file), (r.h + REPEAT_ROWS - 1) / REPEAT_ROWS,
                  repeat_down, &r);
    for (int i = 0; i < 32; ++i) mem_free(r.room[i]);
    mem_free(r.x.first);
    mem_free(r.x.tap);
    mem_free(r.y.first);
    mem_free(r.y.tap);
    if (!hit && own.w) keep_picture(file, keep, key, &own, &mask);
    decoded_image_free(&own);
    decoded_mask_free(&mask);
    return ok;
}

// Decoding is independent of the placed matrix, ink and backdrop. Keep
// up to 64 planes (8 MiB LRU for image_cached, up to 64 MiB pinned for
// image_prepare_plane during a single page's parallel strip pass).
enum { PLANE_CACHE_SLOTS = 64, PLANE_CACHE_MAX_BYTES = 8u << 20, PLANE_PREPARE_MAX_BYTES = 64u << 20 };
struct ImagePlane {
    Obj key;
    const Samples *samples;
    uint64_t stamp;
    size_t bytes;
    DecodedImage pixels;
    DecodedMask mask;
};
struct PlaneCache {
    ImagePlane plane[PLANE_CACHE_SLOTS];
    size_t total_bytes;
    uint64_t clock;
};

static void free_plane(ImagePlane *p)
{
    decoded_image_free(&p->pixels);
    decoded_mask_free(&p->mask);
    p->key = (Obj){0};
    p->samples = NULL;
    p->bytes = 0;
    p->stamp = 0;
}

void image_cache_drop(PlaneCache *cache)
{
    if (!cache) return;
    for (int i = 0; i < PLANE_CACHE_SLOTS; ++i) free_plane(cache->plane + i);
    mem_free(cache);
}

const ImagePlane *image_prepare_plane(File *file, const Placed *op, PlaneCache **cache, bool *opaque)
{
    if (opaque) *opaque = false;
    if (!*cache && !(*cache = mem_zero(1, sizeof **cache))) return NULL;
    PlaneCache *c = *cache;
    const Samples *smp = op->draw->samples;
    Obj key = smp ? (Obj){0} : op->draw->resource;
    if (!smp && (!key.raw.data && !key.id)) return NULL;
    for (int i = 0; i < PLANE_CACHE_SLOTS; ++i) {
        ImagePlane *p = c->plane + i;
        if (smp) {
            if (p->samples == smp) {
                if (opaque) *opaque = !p->pixels.alpha && !p->pixels.stencil && !p->pixels.bits && !p->mask.w;
                return p;
            }
        } else if (!p->samples && (p->key.raw.data || p->key.id) && p->key.id == key.id &&
                   p->key.generation == key.generation && p->key.raw.data == key.raw.data) {
            if (opaque) *opaque = !p->pixels.alpha && !p->pixels.stencil && !p->pixels.bits && !p->mask.w;
            return p;
        }
    }
    int slot = -1;
    for (int i = 0; i < PLANE_CACHE_SLOTS; ++i) {
        if (!c->plane[i].samples && !c->plane[i].key.raw.data && !c->plane[i].key.id) {
            slot = i;
            break;
        }
    }
    if (slot < 0) return NULL;
    DecodedImage pix = {0};
    DecodedMask msk = {0};
    bool ok = false;
    if (smp) {
        ok = decode_inline_image(file, smp, &pix);
    } else {
        size_t w, h;
        if (!wavelets(file, key) && natural(get(file, key, "Width"), 32768, &w) &&
            natural(get(file, key, "Height"), 32768, &h) && w * h <= (1u << 23))
            ok = load_decoded_image_direct(file, key, &pix, &msk);
    }
    if (!ok) {
        decoded_image_free(&pix);
        decoded_mask_free(&msk);
        return NULL;
    }
    size_t bytes = decoded_mem_bytes(&pix, &msk);
    if (bytes > PLANE_PREPARE_MAX_BYTES || c->total_bytes > PLANE_PREPARE_MAX_BYTES - bytes) {
        decoded_image_free(&pix);
        decoded_mask_free(&msk);
        return NULL;
    }
    c->plane[slot] =
        (ImagePlane){.key = key, .samples = smp, .stamp = ++c->clock, .bytes = bytes, .pixels = pix, .mask = msk};
    c->total_bytes += bytes;
    if (opaque) *opaque = !pix.alpha && !pix.stencil && !pix.bits && !msk.w;
    return &c->plane[slot];
}

bool image_draw_plane(Frame *im, const Placed *op, const ImagePlane *plane)
{
    if (!plane) return false;
    return render_decoded_ex(NULL, im, NULL, op, &plane->pixels, &plane->mask, false);
}

bool image_cached(File *file, Frame *im, const Placed *op, PlaneCache **cache)
{
    Obj key = op->draw->resource;
    if (op->draw->samples || !key.id || !key.raw.data) return image_layer(file, im, op);
    if (!*cache && !(*cache = mem_zero(1, sizeof **cache))) return false;
    PlaneCache *c = *cache;
    for (int i = 0; i < PLANE_CACHE_SLOTS; ++i) {
        ImagePlane *p = c->plane + i;
        if (!p->samples && p->key.id == key.id && p->key.generation == key.generation &&
            p->key.raw.data == key.raw.data) {
            p->stamp = ++c->clock;
            return render_decoded(file, im, op, &p->pixels, &p->mask);
        }
    }
    size_t w, h;
    if (!natural(get(file, key, "Width"), 32768, &w) || !natural(get(file, key, "Height"), 32768, &h) ||
        w * h > (1u << 18))
        return image_layer(file, im, op);
    DecodedImage pix = {0};
    DecodedMask msk = {0};
    if (!load_decoded_image(file, key, &pix, &msk)) {
        decoded_image_free(&pix);
        decoded_mask_free(&msk);
        return picture_layer(file, im, op);
    }
    bool ok = render_decoded(file, im, op, &pix, &msk);
    size_t bytes = decoded_mem_bytes(&pix, &msk);
    if (ok && bytes <= (2u << 20)) {
        while (c->total_bytes + bytes > PLANE_CACHE_MAX_BYTES) {
            int victim = -1;
            for (int i = 0; i < PLANE_CACHE_SLOTS; ++i) {
                bool used = c->plane[i].key.raw.data || c->plane[i].key.id || c->plane[i].samples;
                if (used && (victim < 0 || c->plane[i].stamp < c->plane[victim].stamp)) victim = i;
            }
            if (victim < 0) break;
            c->total_bytes -= c->plane[victim].bytes;
            free_plane(c->plane + victim);
        }
        int slot = -1;
        for (int i = 0; i < PLANE_CACHE_SLOTS; ++i) {
            bool used = c->plane[i].key.raw.data || c->plane[i].key.id || c->plane[i].samples;
            if (!used) {
                slot = i;
                break;
            }
            if (slot < 0 || c->plane[i].stamp < c->plane[slot].stamp) slot = i;
        }
        if (c->plane[slot].key.raw.data || c->plane[slot].key.id || c->plane[slot].samples) {
            c->total_bytes -= c->plane[slot].bytes;
            free_plane(c->plane + slot);
        }
        c->plane[slot] = (ImagePlane){.key = key, .stamp = ++c->clock, .bytes = bytes, .pixels = pix, .mask = msk};
        c->total_bytes += bytes;
    } else {
        decoded_image_free(&pix);
        decoded_mask_free(&msk);
    }
    return ok;
}
