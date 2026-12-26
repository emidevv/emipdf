// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include "fast.h"

// The hierarchy of adjacent digit products follows the SIMD decimal
// technique described by Wojciech Muła and used by simdjson.
// Read two short unsigned decimals in parallel, falling back to the
// scalar PDF number reader on any other spelling. Neither SIMD path
// advances the lexer until all bytes in the pair have been validated.
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define VECTOR_DECIMALS 1
#if defined(__AVX2__)
#include <immintrin.h>
#else
#include <arm_neon.h>

static inline uint32x4_t decimal_groups(const Byte *p, const signed char *selector)
{
    static const uint8_t tens[16] = {10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1, 10, 1};
    static const uint32_t groups[4] = {10000, 1, 10000, 1};
    uint8x16_t d = vsubq_u8(vld1q_u8(p), vdupq_n_u8('0'));
    d = vqtbl1q_u8(d, vld1q_u8((const Byte *)selector));
    d = vmulq_u8(d, vld1q_u8(tens));
#ifdef __ARM_FEATURE_DOTPROD
    // With alternating digits already scaled by ten, these weights
    // give one four-digit value per lane in a single dot product.
    const uint8x16_t weights = {100, 100, 1, 1, 100, 100, 1, 1, 100, 100, 1, 1, 100, 100, 1, 1};
    uint32x4_t quad = vdotq_u32(vdupq_n_u32(0), d, weights);
#else
    const uint16x8_t hundreds = {100, 1, 100, 1, 100, 1, 100, 1};
    uint32x4_t quad = vpaddlq_u16(vmulq_u16(vpaddlq_u8(d), hundreds));
#endif
    return vmulq_u32(quad, vld1q_u32(groups));
}
#endif

// Align fixed-point decimal digits on either side of the decimal point.
// Negative table selectors supply zero padding on both edges.
#define MAP(a, b)         \
    {a - 8,               \
     a - 7,               \
     a - 6,               \
     a - 5,               \
     a - 4,               \
     a - 3,               \
     a - 2,               \
     a - 1,               \
     b >= 1 ? a + 1 : -1, \
     b >= 2 ? a + 2 : -1, \
     b >= 3 ? a + 3 : -1, \
     b >= 4 ? a + 4 : -1, \
     b >= 5 ? a + 5 : -1, \
     b >= 6 ? a + 6 : -1, \
     b >= 7 ? a + 7 : -1, \
     b >= 8 ? a + 8 : -1}
#define MAPROW(a) {MAP(a, 0), MAP(a, 1), MAP(a, 2), MAP(a, 3), MAP(a, 4), MAP(a, 5), MAP(a, 6), MAP(a, 7), MAP(a, 8)}
static const signed char selectors[8][9][16] = {MAPROW(0), MAPROW(1), MAPROW(2), MAPROW(3),
                                                MAPROW(4), MAPROW(5), MAPROW(6), MAPROW(7)};
#undef MAPROW
#undef MAP

static inline void aligned_pair(double *values, const Byte *p, const Byte *q, const signed char *ml,
                                const signed char *mr)
{
#if defined(__AVX2__)
    __m256i v = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)p));
    __m256i mask = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)mr), _mm_loadu_si128((const __m128i *)ml));
    __m256i both = _mm256_inserti128_si256(v, _mm_loadu_si128((const __m128i *)q), 1);
    __m256i d = _mm256_shuffle_epi8(_mm256_sub_epi8(both, _mm256_set1_epi8('0')), mask);
    __m256i groups = _mm256_maddubs_epi16(d, _mm256_set1_epi16(0x10a));
    groups = _mm256_madd_epi16(groups, _mm256_set1_epi32(0x10064));
    // Each group of four decimal digits fits even in a signed halfword.
    __m256i pieces = _mm256_packs_epi32(groups, _mm256_setzero_si256());
    __m256i fields = _mm256_madd_epi16(pieces, _mm256_set1_epi32((1 << 16) | 10000));
    __m128i parts = _mm_unpacklo_epi32(_mm256_castsi256_si128(fields), _mm256_extracti128_si256(fields, 1));
    __m128d scale = _mm_set1_pd(1e8);
    __m128d num = _mm_add_pd(_mm_mul_pd(_mm_cvtepi32_pd(parts), scale), _mm_cvtepi32_pd(_mm_srli_si128(parts, 8)));
    _mm_storeu_pd(values, _mm_div_pd(num, scale));
#else
    uint32x4_t l = decimal_groups(p, ml);
    uint32x4_t r = decimal_groups(q, mr);
    uint32x4_t fields = vpaddq_u32(l, r);
    // The 15-digit mantissas fit exactly in both uint64_t and double.
    uint64x2_t parts = vreinterpretq_u64_u32(fields);
    uint64x2_t values64 = vmlal_n_u32(vshrq_n_u64(parts, 32), vmovn_u64(parts), 100000000);
    vst1q_f64(values, vdivq_f64(vcvtq_f64_u64(values64), vdupq_n_f64(1e8)));
#endif
}

static inline bool vector_pair(Lexer *s, double *left, double *right)
{
    const Byte *p = s->p;
    if (s->end == p || s->end - p < 34) return false;
    p += *p == ' ' || *p == '\n';
#if defined(__AVX2__)
    // Adding the bias maps exactly '0'..'9' to the top ten signed bytes.
    __m256i v = _mm256_loadu_si256((const __m256i *)p);
    __m256i d = _mm256_add_epi8(v, _mm256_set1_epi8(118 - '0'));
    unsigned digits = (unsigned)_mm256_movemask_epi8(_mm256_cmpgt_epi8(d, _mm256_set1_epi8(117)));
    unsigned other = ~digits;
#else
    static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t bits = vld1q_u8(weights), zero = vdupq_n_u8('0'), nine = vdupq_n_u8(9);
    uint8x16_t lo = vcgtq_u8(vsubq_u8(vld1q_u8(p), zero), nine);
    uint8x16_t hi = vcgtq_u8(vsubq_u8(vld1q_u8(p + 16), zero), nine);
    uint8x16_t m = vpaddq_u8(vandq_u8(lo, bits), vandq_u8(hi, bits));
    m = vpaddq_u8(m, m);
    m = vpaddq_u8(m, m);
    unsigned other = vgetq_lane_u32(vreinterpretq_u32_u8(m), 0);
#endif
    // Delimiters in a decimal pair must be dot, whitespace, dot,
    // whitespace. Pin the scan to byte 31 even when a token is missing.
    unsigned a = __builtin_ctz(other | 0x80000000u);
    other &= other - 1;
    unsigned x = __builtin_ctz(other | 0x80000000u);
    other &= other - 1;
    unsigned b = __builtin_ctz(other | 0x80000000u);
    other &= other - 1;
    unsigned y = __builtin_ctz(other | 0x80000000u);
    if (p[a] != '.' || p[b] != '.') return false;
    // Up to seven digits before and eight after the decimal point. All
    // intermediate integer mantissas stay below 10^15 and fit in binary64.
    unsigned fa = x - a - 1, fb = y - b - 1, bi = b - x - 1;
    if (a - 1 >= 7 || bi - 1 >= 7 || fa > 8 || fb > 8 || x > 15 || y - x > 16 || !white(p[x]) || !white(p[y]))
        return false;
    double values[2];
    aligned_pair(values, p, p + x + 1, selectors[a][fa], selectors[bi][fb]);
    *left = values[0];
    *right = values[1];
    s->p = p + y;
    return true;
}
#endif

static inline bool quick_pair(Lexer *s, double *left, double *right)
{
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (vector_pair(s, left, right)) return true;
#endif
    return quick_number(s, left) && quick_number(s, right);
}

// A trained byte range is either one punctuation/literal value or
// all decimal digits. The unsigned difference is zero for a literal
// and at most nine for a digit. Subtract the permitted width with
// saturation and accumulate all violations, including tail bytes.
static inline bool match_ranges(const Byte *p, const Byte *low, const Byte *width, int n)
{
#if defined(VECTOR_DECIMALS) && defined(__AVX2__)
    __m256i any = _mm256_setzero_si256();
    for (int i = 0;; i += 32) {
        if (i + 32 > n) i = n - 32;
        __m256i v = _mm256_loadu_si256((const __m256i *)(p + i));
        __m256i a = _mm256_loadu_si256((const __m256i *)(low + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(width + i));
        any = _mm256_or_si256(any, _mm256_subs_epu8(_mm256_sub_epi8(v, a), b));
        if (i + 32 == n) break;
    }
    return _mm256_testz_si256(any, any) != 0;
#elif defined(VECTOR_DECIMALS)
    uint8x16_t any = vdupq_n_u8(0);
    // Both readers train only on records of at least 32 bytes.
    for (int i = 0;; i += 32) {
        if (i + 32 > n) i = n - 32;
        uint8x16_t a = vsubq_u8(vld1q_u8(p + i), vld1q_u8(low + i));
        uint8x16_t b = vsubq_u8(vld1q_u8(p + i + 16), vld1q_u8(low + i + 16));
        a = vqsubq_u8(a, vld1q_u8(width + i));
        b = vqsubq_u8(b, vld1q_u8(width + i + 16));
        any = vorrq_u8(any, vorrq_u8(a, b));
        if (i + 32 == n) break;
    }
    return vmaxvq_u8(any) == 0;
#else
    for (int i = 0; i < n; ++i)
        if ((Byte)(p[i] - low[i]) > width[i]) return false;
    return true;
#endif
}
