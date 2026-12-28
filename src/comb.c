// SPDX-License-Identifier: AGPL-3.0-or-later
#include "comb.h"
#include <string.h>
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#define FAST_X86
#include <immintrin.h>
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#define FAST_ARM
#include <arm_neon.h>
#endif

// Means of colours are kept with 128 steps for each of 8 bits. With 16 of them every sixteenth
// would lie just between two and be rounded up.
enum { MORE = 3, STEP = 128 };

static inline int16_t part(int v, int weight) { return (int16_t)((v * weight + 0x4000) >> 15); }

// Adds a part of a row, whose steps are divided by 2^more, to a sum, or begins one.
static void add_row(int16_t *sum, const int16_t *row, int n, int weight, int more, bool first)
{
#if defined(FAST_X86)
    const __m256i w = _mm256_set1_epi16((short)weight);
    const __m128i up = _mm_cvtsi32_si128(more);
    for (int i = 0; i < n; i += 16) {
        __m256i v = _mm256_mulhrs_epi16(_mm256_sll_epi16(_mm256_loadu_si256((const __m256i *)(row + i)), up), w);
        if (!first) v = _mm256_adds_epi16(v, _mm256_loadu_si256((const __m256i *)(sum + i)));
        _mm256_storeu_si256((__m256i *)(sum + i), v);
    }
#elif defined(FAST_ARM)
    const int16x8_t up = vdupq_n_s16((int16_t)more);
    for (int i = 0; i < n; i += 8) {
        int16x8_t v = vqrdmulhq_n_s16(vshlq_s16(vld1q_s16(row + i), up), (int16_t)weight);
        vst1q_s16(sum + i, first ? v : vqaddq_s16(v, vld1q_s16(sum + i)));
    }
#else
    for (int i = 0; i < n; ++i) {
        int v = part(row[i] << more, weight) + (first ? 0 : sum[i]);
        sum[i] = (int16_t)(v > INT16_MAX ? INT16_MAX : v);
    }
#endif
}

// The same for single bits: those that differ from off count as one.
static void add_bits(int16_t *sum, const Byte *row, int n, int weight, bool off, bool first)
{
#if defined(FAST_X86)
    const __m256i w = _mm256_set1_epi16((short)weight);
    const __m256i pick =
        _mm256_setr_epi16(128, 64, 32, 16, 8, 4, 2, 1, -32768, 16384, 8192, 4096, 2048, 1024, 512, 256);
#elif defined(FAST_ARM)
    static const uint8_t bits[8] = {128, 64, 32, 16, 8, 4, 2, 1};
    const uint8x8_t pick = vld1_u8(bits);
    const int16x8_t w = vdupq_n_s16((int16_t)weight);
#endif
    for (int i = 0; i < n; i += 16) {
        // The last byte may be the last of all.
        unsigned v = row[i >> 3] | (i + 8 < n ? (unsigned)row[(i >> 3) + 1] << 8 : off ? 0xff00u : 0);
        if (off) v ^= 0xffff;
        if (!v && !first) continue;
#if defined(FAST_X86)
        __m256i on = _mm256_and_si256(_mm256_set1_epi16((short)v), pick);
        __m256i add = _mm256_and_si256(_mm256_cmpeq_epi16(on, pick), w);
        if (!first) add = _mm256_adds_epi16(add, _mm256_loadu_si256((const __m256i *)(sum + i)));
        _mm256_storeu_si256((__m256i *)(sum + i), add);
#elif defined(FAST_ARM)
        for (int k = 0; k < 2; ++k) {
            int16x8_t on = vmovl_s8(vreinterpret_s8_u8(vtst_u8(vdup_n_u8((uint8_t)(v >> 8 * k)), pick)));
            int16x8_t add = vandq_s16(on, w);
            vst1q_s16(sum + i + 8 * k, first ? add : vqaddq_s16(add, vld1q_s16(sum + i + 8 * k)));
        }
#else
        for (int k = 0; k < 16; ++k) {
            int s = (v >> (k ^ 7) & 1 ? weight : 0) + (first ? 0 : sum[i + k]);
            sum[i + k] = (int16_t)(s > INT16_MAX ? INT16_MAX : s);
        }
#endif
    }
}

// Sums of products for four pixels at a time, from here on. more: as above
#if defined(FAST_X86)
static inline __attribute__((always_inline)) __m256i products(const int16_t *row, const Comb *c, int i)
{
    const int16_t *w = c->weight + (size_t)i * c->taps, *a = row + c->first[i], *b = row + c->first[i + 1];
    __m256i sum = _mm256_setzero_si256();
    for (int k = 0; k < c->taps; k += 8) {
        __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(a + k))),
                                            _mm_loadu_si128((const __m128i *)(b + k)), 1);
        __m256i u = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(w + k))),
                                            _mm_loadu_si128((const __m128i *)(w + k + c->taps)), 1);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(v, u));
    }
    return sum;
}
static inline __m128i four(const int16_t *a, const int16_t *b)
{ return _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)a), _mm_loadl_epi64((const __m128i *)b)); }
static inline __m256i rounded(__m256i v, int more)
{ return _mm256_sra_epi32(_mm256_add_epi32(v, _mm256_set1_epi32(0x4000 >> more)), _mm_cvtsi32_si128(15 - more)); }
#elif defined(FAST_ARM)
static inline __attribute__((always_inline)) int32x4_t products(const int16_t *row, const Comb *c, int i)
{
    const int16_t *w = c->weight + (size_t)i * c->taps, *a = row + c->first[i];
    int32x4_t sum = vmull_s16(vld1_s16(a), vld1_s16(w));
    for (int k = 4; k < c->taps; k += 4) sum = vmlal_s16(sum, vld1_s16(a + k), vld1_s16(w + k));
    return sum;
}
static inline int16x4_t rounded(int32x4_t v, int more)
{ return more ? vqrshrn_n_s32(v, 15 - MORE) : vqrshrn_n_s32(v, 15); }
#else
static inline int16_t product(const int16_t *row, const Comb *c, int i, int more)
{
    const int16_t *w = c->weight + (size_t)i * c->taps, *a = row + c->first[i];
    int sum = 0x4000 >> more;
    for (int k = 0; k < c->taps; ++k) sum += a[k] * w[k];
    return (int16_t)(sum >> (15 - more));
}
#endif

// The pixels from a to b, both multiples of 4
static void comb_one(int16_t *out, const int16_t *row, const Comb *c, int a, int b, int more)
{
    for (int i = a; i < b; i += 4) {
#if defined(FAST_X86)
        __m256i v;
        if (c->taps == 4) {
            const int *f = c->first + i;
            v = _mm256_inserti128_si256(_mm256_castsi128_si256(four(row + f[0], row + f[1])),
                                        four(row + f[2], row + f[3]), 1);
            v = _mm256_madd_epi16(v, _mm256_loadu_si256((const __m256i *)(c->weight + 4 * (size_t)i)));
            v = _mm256_hadd_epi32(v, v);
        } else {
            // 0 and 1 beside 2 and 3
            __m256i u = _mm256_hadd_epi32(products(row, c, i), products(row, c, i + 2));
            v = _mm256_permute4x64_epi64(_mm256_hadd_epi32(u, u), 0xd8);
            v = _mm256_shuffle_epi32(v, 0xd8);
            __m128i w = _mm256_castsi256_si128(rounded(v, more));
            _mm_storel_epi64((__m128i *)(out + i), _mm_packs_epi32(w, w));
            continue;
        }
        v = rounded(v, more);
        __m128i w = _mm_unpacklo_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        _mm_storel_epi64((__m128i *)(out + i), _mm_packs_epi32(w, w));
#elif defined(FAST_ARM)
        int32x4_t u = vpaddq_s32(products(row, c, i), products(row, c, i + 1)),
                  v = vpaddq_s32(products(row, c, i + 2), products(row, c, i + 3));
        vst1_s16(out + i, rounded(vpaddq_s32(u, v), more));
#else
        for (int k = 0; k < 4; ++k) out[i + k] = product(row, c, i + k, more);
#endif
    }
}

// Three rows at once. There are four numbers for a pixel.
static void comb_three(int16_t *out, const int16_t *const row[3], const Comb *c, int a, int b, int more)
{
    for (int i = a; i < b; i += 4) {
#if defined(FAST_X86)
        __m256i v[2];
        for (int k = 0; k < 2; ++k) {
            int j = i + 2 * k;
            if (c->taps == 4) {
                const int *f = c->first + j;
                __m256i w = _mm256_permute4x64_epi64(
                    _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(c->weight + 4 * (size_t)j))), 0x50);
                __m256i p = _mm256_inserti128_si256(_mm256_castsi128_si256(four(row[0] + f[0], row[1] + f[0])),
                                                    four(row[0] + f[1], row[1] + f[1]), 1);
                __m256i q =
                    _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadl_epi64((const __m128i *)(row[2] + f[0]))),
                                            _mm_loadl_epi64((const __m128i *)(row[2] + f[1])), 1);
                v[k] = _mm256_hadd_epi32(_mm256_madd_epi16(p, w), _mm256_madd_epi16(q, w));
            } else
                v[k] = _mm256_hadd_epi32(_mm256_hadd_epi32(products(row[0], c, j), products(row[1], c, j)),
                                         _mm256_hadd_epi32(products(row[2], c, j), _mm256_setzero_si256()));
            v[k] = rounded(v[k], more);
        }
        _mm256_storeu_si256((__m256i *)(out + 4 * (size_t)i),
                            _mm256_permute4x64_epi64(_mm256_packs_epi32(v[0], v[1]), 0xd8));
#elif defined(FAST_ARM)
        for (int k = i; k < i + 4; ++k) {
            int32x4_t u = vpaddq_s32(products(row[0], c, k), products(row[1], c, k)), v = products(row[2], c, k);
            vst1_s16(out + 4 * (size_t)k, rounded(vpaddq_s32(u, vpaddq_s32(v, v)), more));
        }
#else
        for (int k = i; k < i + 4; ++k)
            for (int j = 0; j < 3; ++j) out[4 * (size_t)k + j] = product(row[j], c, k, more);
#endif
    }
}

// Pixels of the page, three bytes for each. The complement of an opacity is minus one for a full
// one, which leaves nothing of what was there.
static void blend(Byte *page, const int16_t *color, const int16_t *opacity, int n)
{
    int i = 0;
#if defined(FAST_X86)
    const __m128i spread = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1),
                  close = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    const __m256i each = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7,
                                          6, 7, 6, 7, 6, 7),
                  half = _mm256_set1_epi16(STEP / 2);
    for (; i + 4 <= n; i += 4, page += 12) {
        uint64_t a;
        memcpy(&a, opacity + i, 8);
        if (!a) continue;
        __m256i v = _mm256_loadu_si256((const __m256i *)(color + 4 * (size_t)i));
        if (a != UINT64_C(0x7fff7fff7fff7fff)) {
            uint64_t p[2] = {0};
            memcpy(p, page, 12);
            __m256i old = _mm256_slli_epi16(
                _mm256_cvtepu8_epi16(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)p), spread)), 7);
            __m256i w = _mm256_shuffle_epi8(_mm256_set1_epi64x((long long)~a), each);
            v = _mm256_sub_epi16(old, _mm256_mulhrs_epi16(_mm256_sub_epi16(v, old), w));
        }
        v = _mm256_srai_epi16(_mm256_add_epi16(v, half), 7);
        __m128i b =
            _mm_shuffle_epi8(_mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)), close);
        _mm_storel_epi64((__m128i *)page, b);
        uint32_t last = (uint32_t)_mm_extract_epi32(b, 2);
        memcpy(page + 8, &last, 4);
    }
#elif defined(FAST_ARM)
    for (; i + 8 <= n; i += 8, page += 24) {
        int16x8_t w = vld1q_s16(opacity + i);
        if (!vmaxvq_u16(vreinterpretq_u16_s16(w))) continue;
        const int16x8_t none = vmvnq_s16(w);
        int16x8x4_t v = vld4q_s16(color + 4 * (size_t)i);
        uint8x8x3_t p;
        bool all = vminvq_s16(w) == INT16_MAX;
        if (!all) p = vld3_u8(page);
        for (int k = 0; k < 3; ++k) {
            int16x8_t c = v.val[k];
            if (!all) {
                int16x8_t old = vreinterpretq_s16_u16(vshll_n_u8(p.val[k], 7));
                c = vsubq_s16(old, vqrdmulhq_s16(vsubq_s16(c, old), none));
            }
            p.val[k] = vqrshrun_n_s16(c, 7);
        }
        vst3_u8(page, p);
    }
#endif
    for (; i < n; ++i, page += 3)
        for (int k = 0; opacity[i] && k < 3; ++k) {
            int old = page[k] * STEP;
            page[k] = (Byte)((old - part(color[4 * (size_t)i + k] - old, ~opacity[i]) + STEP / 2) >> 7);
        }
}

// ---- Strips of the page ---------------------------------------------------------

enum { FULL = INT16_MAX, ROOM = 32, SKIP = 40 };

typedef struct {
    const RowPicture *p;
    int strips;
    size_t size;  // what a thread needs, in samples
    int16_t **memory;
} Work;

typedef struct {
    const RowPicture *p;
    int parts;             // rows of colours: 1 or 3
    int slot, next, only;  // next: the row to come. only: the one that all of color is made of, or -1
    int more;              // for the rows of sum_rows()
    JpxRows *rows;
    const int16_t *line[2][3];  // the last two rows
    int16_t *copy[2][3], *sum[3], *wide, *soft, *opacity, *gray, *color;
    Byte *column;
} Strip;

static size_t row_room(int n) { return ((size_t)n + ROOM + 15) & ~(size_t)15; }

static int16_t *cut(int16_t **memory, int n)
{
    int16_t *row = *memory;
    *memory += row_room(n);
    return row;
}

static size_t strip_size(const RowPicture *p)
{ return 9 * row_room(p->x.hi) + 2 * row_room(p->mask.x.hi) + row_room(p->x.n) * 2 + row_room(4 * p->x.n) * 2; }

static void set_strip(Strip *s, const RowPicture *p, int slot, int16_t *memory)
{
    *s = (Strip){.p = p, .parts = p->colors ? 3 : p->parts, .slot = slot, .only = -1};
    for (int c = 0; c < 3; ++c) {
        s->copy[0][c] = cut(&memory, p->x.hi);
        s->copy[1][c] = cut(&memory, p->x.hi);
        s->sum[c] = cut(&memory, p->x.hi);
    }
    s->wide = cut(&memory, p->mask.x.hi);
    s->soft = cut(&memory, p->mask.x.hi);
    s->opacity = cut(&memory, p->x.n);
    s->gray = cut(&memory, p->x.n);
    s->color = cut(&memory, 4 * p->x.n);
    s->column = (Byte *)memory;
}

// A row of samples. It is good until the next one is asked for, or the one after that if twice.
static const int16_t *const *line_at(Strip *s, int y)
{
    const RowPicture *p = s->p;
    // A new reader has to go through some twenty rows of wavelets first.
    if (!s->rows || y - s->next > SKIP) {
        s->rows = jpx_rows(p->jpx, s->slot, y);
        s->next = y;
    }
    if (!s->rows) return NULL;
    for (; s->next <= y; ++s->next) {
        const int16_t *in[JPX_PARTS], **line = s->line[s->next & 1];
        int16_t *const *copy = s->copy[s->next & 1];
        jpx_next(s->rows, in);
        if (p->colors && s->next == y) p->colors(p->space, in, copy, p->x.lo, p->x.hi);
        for (int c = 0; c < s->parts; ++c)
            line[c] = p->colors ? copy[c] : p->twice ? memcpy(copy[c], in[c], (size_t)p->x.hi * sizeof **copy) : in[c];
    }
    return s->line[y & 1];
}

// The means of the samples above each other from column a to b. No other weight is beside a full one.
static bool sum_rows(Strip *s, int row, int a, int b, const int16_t *out[3])
{
    s->more = 0;
    const Comb *y = &s->p->y;
    const int16_t *weight = y->weight + (size_t)row * y->taps;
    bool first = true;
    for (int k = 0; k < y->taps; ++k) {
        if (!weight[k]) continue;
        const int16_t *const *line = line_at(s, y->first[row] + k);
        if (!line) return false;
        for (int c = 0; c < s->parts; ++c) {
            out[c] = weight[k] == FULL ? line[c] : s->sum[c];
            if (weight[k] != FULL) add_row(s->sum[c] + a, line[c] + a, b - a, weight[k], MORE, first);
        }
        if (weight[k] == FULL) s->more = MORE;
        first = false;
    }
    return !first;
}

static bool mask_row(Strip *s, int row, int16_t *out)
{
    const RowPicture *p = s->p;
    const Comb *x = &p->mask.x, *y = &p->mask.y;
    const int16_t *weight = y->weight + (size_t)row * y->taps;
    int lo = x->lo & ~15, n = x->hi - lo;
    bool first = true;
    for (int k = 0; k < y->taps; ++k) {
        if (!weight[k]) continue;
        const Byte *in = p->mask.data + (size_t)(y->first[row] + k) * p->mask.stride;
        if (p->mask.opacity) {
            for (int i = lo; i < x->hi; ++i) s->wide[i] = p->mask.opacity[in[i]];
            add_row(s->soft + lo, s->wide + lo, n, weight[k], 0, first);
        } else add_bits(s->soft + lo, in + (lo >> 3), n, weight[k], p->mask.off, first);
        first = false;
    }
    if (!first) comb_one(out, s->soft, x, 0, (p->x.n + 3) & ~3, 0);
    return !first;
}

static inline bool any(const int16_t *four)
{
    uint64_t v;
    memcpy(&v, four, sizeof v);
    return v != 0;
}

// How much is seen of the pixels of a row, NULL if there is nothing
static const int16_t *opacity_row(Strip *s, int row)
{
    const RowPicture *p = s->p;
    int n = p->x.n, cover = p->y.cover[row];
    int16_t *o = s->opacity;
    if (!cover) return NULL;
    if (!p->mask.data && !p->inside && cover == FULL) return p->x.cover;
    if (!p->mask.data) memcpy(o, p->x.cover, (size_t)n * sizeof *o);
    else {
        if (!mask_row(s, row, o)) return NULL;
        for (int i = 0; i < n; ++i) o[i] = part(o[i], p->x.cover[i]);
    }
    for (int i = n; i & 3; ++i) o[i] = 0;
    if (cover != FULL)
        for (int i = 0; i < n; ++i) o[i] = part(o[i], cover);
    if (p->inside) {
        bool turned = p->across != 3;
        const uint64_t *in = p->inside + (size_t)row * (turned ? 1 : n);
        for (int i = 0; i < n; ++i, in += turned ? p->y.n : 1)
            if (~*in) o[i] = part(o[i], __builtin_popcountll(*in) * 512);
    }
    // Take off what the rounding has left of a whole pixel.
    for (int i = 0; i < n; ++i) o[i] = o[i] > FULL - 16 ? FULL : o[i];
    return o;
}

static void across(Strip *s, const int16_t *const in[3], int a, int b)
{
    const RowPicture *p = s->p;
    if (s->parts == 3) {
        comb_three(s->color, in, &p->x, a, b, s->more);
        return;
    }
    comb_one(s->gray, in[0], &p->x, a, b, s->more);
    for (int i = a; i < b; ++i)
        for (int c = 0; c < 4; ++c) s->color[4 * (size_t)i + c] = s->gray[i];
}

static void put_row(const Strip *s, const int16_t *o, int row, int a, int b)
{
    const RowPicture *p = s->p;
    for (int k = 0; k < 2 && p->page[k]; ++k) {
        Byte *page = p->page[k] + row * p->down + a * p->across;
        if (p->across == 3) {
            blend(page, s->color + 4 * (size_t)a, o + a, b - a);
            continue;
        }
        for (int i = 0; i < b - a; ++i) memcpy(s->column + 3 * (size_t)i, page + i * p->across, 3);
        blend(s->column, s->color + 4 * (size_t)a, o + a, b - a);
        for (int i = 0; i < b - a; ++i)
            if (o[a + i]) memcpy(page + i * p->across, s->column + 3 * (size_t)i, 3);
    }
}

static bool lay_pixels(Strip *s, int row)
{
    const RowPicture *p = s->p;
    const int16_t *o = opacity_row(s, row);
    if (!o) return true;
    int a = 0, b = (p->x.n + 3) & ~3;
    while (a < b && !any(o + a)) a += 4;
    if (a == b) return true;
    while (!any(o + b - 4)) b -= 4;
    // In an enlarged picture many rows of pixels are the same.
    const Comb *y = &p->y;
    int only = -1;
    for (int k = 0; k < y->taps; ++k)
        if (y->weight[(size_t)row * y->taps + k] == FULL) only = y->first[row] + k;
    bool whole = !p->mask.data && !p->inside;
    if (!whole || only < 0 || only != s->only) {
        const int16_t *in[3];
        int u = p->x.first[a], v = p->x.first[b - 1];
        if (!sum_rows(s, row, (u < v ? u : v) & ~15, (u < v ? v : u) + p->x.taps, in)) return false;
        for (int i = a, from = a; i < b; from = i += 4) {
            while (i < b && any(o + i)) i += 4;
            if (i > from) across(s, in, from, i);
        }
        s->only = whole ? only : -1;
    }
    put_row(s, o, row, a, b < p->x.n ? b : p->x.n);
    return true;
}

static bool lay_strip(void *arg, int index, int slot)
{
    const Work *w = arg;
    const Comb *y = &w->p->y;
    int a = (int)((int64_t)y->n * index / w->strips), b = (int)((int64_t)y->n * (index + 1) / w->strips);
    if (!w->memory[slot]) w->memory[slot] = mem_new(w->size, sizeof(int16_t));
    if (!w->memory[slot]) return false;
    Strip s;
    set_strip(&s, w->p, slot, w->memory[slot]);
    // The samples come from the top down, also those of a picture that stands on its head.
    bool up = y->first[0] > y->first[y->n - 1];
    for (int i = a; i < b; ++i)
        if (!lay_pixels(&s, up ? a + b - 1 - i : i)) return false;
    return true;
}

bool lay_rows(Pool *pool, const RowPicture *p)
{
    if (p->y.hi <= p->y.lo || p->x.hi <= p->x.lo) return true;
    int threads = pool_threads(pool);
    Work w = {.p = p, .size = strip_size(p), .strips = jpx_strips(p->jpx, p->y.hi - p->y.lo, 3. * p->x.n * p->y.n)};
    if (w.strips > p->y.n) w.strips = p->y.n;
    w.memory = mem_zero((size_t)threads, sizeof *w.memory);
    bool ok = w.memory && parallel(pool, w.strips, lay_strip, &w);
    for (int i = 0; w.memory && i < threads; ++i) mem_free(w.memory[i]);
    mem_free(w.memory);
    return ok;
}
