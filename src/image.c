// SPDX-License-Identifier: AGPL-3.0-or-later
#include "image.h"
#include "codec.h"
#include "press.h"
#include "blend.h"
#include "filters.h"
#include "flate.h"
#include "jbig2.h"
#include "native_fitz.h"
#include <limits.h>
#include <pthread.h>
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

typedef int32_t Whole __attribute__((vector_size(16)));
typedef double Total __attribute__((vector_size(32), aligned(8)));  // r, g, b by opacity, and opacity

// What row_samples() makes of a row: grays or colours of a byte or of 16 bits, or places in a palette.
typedef enum { SM_BYTES, SM_DEEP, SM_PLACES } StreamMode;

typedef struct {
    uint64_t pal64[256];
    Byte pal8[256][3];
    uint16_t pal16[256][3];
    bool pal_u8;
    bool has_cmyk_lut;
    Byte cmyk_lut[4][256];
    struct Press *press;
    int key[16];  // the samples of each component that are not seen: from, till
    ColorGrid *grid;
} StreamExtra;

typedef struct {
    Frame *im;
    bool transpose, flip_x, flip_y, invert[3], custom_decode, is_cmyk, has_ckey, flushed_any;
    StreamMode mode;
    int comps, raw_comps, bpc, pred, width, height, row, filter, from, to, cols_count, rows_count;
    int left, restored;  // rows that lie together from the next one on, and those of them without predictors
    int jpeg_orig_w, jpeg_orig_h, jpeg_scale;
    int vis_x0, vis_x1, vis_y0, vis_y1;
    int ring_count, ring_base;
    double sx, sy, top, sample_scale;
    double dec_lo[3], dec_span[3];
    Box bounds;
    size_t row_bytes, bytes, used;
    const Byte *opacity;  // attached gray samples, one weight per source pixel
    Byte *carry, *cur_buf, *prev_buf, *unpack_buf, *seen;
    uint16_t *u16_buf, *color_buf;
    void *pile;  // see add_pile()
    const Byte *prev;
    Footprint *cols;
    Band *ring, *kept;  // kept: the sum for row kept_y of the page, to which others add
    Band split;         // a row that belongs to two rows of the page
    int kept_y;
    IccNative *icc;
    StreamExtra *extra;
    uint16_t *cover;  // of a picture that stands alone: how much of each pixel it takes
    struct Lengthy *lengthy;
    struct Slant *slant;
    // What the rows are read from.
    Bytes data;
    Payload packing;
    bool jpeg, hostile, aligned, black;  // the last two of a fax
    size_t early;   // how a code of LZW data grows
    int transform;  // of the colors of a JPEG picture, or -1
} Image;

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

// How the sums for a pixel become a color.
typedef struct {
    double down, both;  // what a sample takes of a pixel
    double area;        // how much of the row of pixels the picture takes
} Shares;

// A slanted picture with more samples than can be kept. They become cells that lie like them and are still much
// smaller than a pixel. Lines go through each finished row of cells, and every pixel gets the piece of a line
// that lies in it. As these are whole numbers, it does not matter in what order threads add them.
enum { PIECES = 1 << 14 };

typedef struct Cells {
    struct Cells *next;
    Total *before;  // the sum of all samples in the cells to the left of each, and of what they could be at most
    Whole *piece;   // for the pixels, not yet added to them
    int *pixel, count;
} Cells;

typedef struct Slant {
    Matrix m;           // from the cells to the pixels
    int w, h;           // how many pixels there are,
    int across, lines;  // cells in a row, and lines through it
    Whole *sum;
    Cells *spare;
    bool failed;
    pthread_mutex_t lock;
} Slant;

static void free_cells(Cells *r)
{
    mem_free(r->before);
    mem_free(r->piece);
    mem_free(r->pixel);
    mem_free(r);
}

static Cells *take_cells(Slant *k)
{
    pthread_mutex_lock(&k->lock);
    Cells *r = k->spare;
    if (r) k->spare = r->next;
    pthread_mutex_unlock(&k->lock);
    if (r) return r;
    const size_t n = (size_t)k->across, most = PIECES + (size_t)k->w + (size_t)k->h + 3;
    if ((r = mem_zero(1, sizeof *r))) {
        r->before = mem_zero(n + 2, sizeof *r->before);
        r->piece = mem_new(most, sizeof *r->piece);
        r->pixel = mem_new(most, sizeof *r->pixel);
        if (r->before && r->piece && r->pixel) return r;
        free_cells(r);
    }
    pthread_mutex_lock(&k->lock);
    k->failed = true;
    pthread_mutex_unlock(&k->lock);
    return NULL;
}

static void add_pieces(Slant *k, Cells *r)
{
    pthread_mutex_lock(&k->lock);
    for (int i = 0; i < r->count; ++i) k->sum[r->pixel[i]] += r->piece[i];
    pthread_mutex_unlock(&k->lock);
    r->count = 0;
}

// The part of a line in which it has gone from start by its steps to somewhere between 0 and size.
static void keep_within(double *from, double *till, double start, double step, double size)
{
    if (!step) {
        if (start < 0 || start >= size) *till = *from;
        return;
    }
    const double a = -start / step, b = (size - start) / step;
    *from = fmax(*from, fmin(a, b));
    *till = fmin(*till, fmax(a, b));
}

// Cuts the line at the height y, in rows of cells, into pieces for the pixels.
static void cut_line(const Slant *k, Cells *r, double y, double unit)
{
    const Matrix m = k->m;
    const double x0 = m.c * y + m.e, y0 = m.d * y + m.f;
    double from = 0, till = k->across;
    keep_within(&from, &till, x0, m.a, k->w);
    keep_within(&from, &till, y0, m.b, k->h);
    if (from >= till) return;
    int px = (int)floor(x0 + m.a * from), py = (int)floor(y0 + m.b * from), i = (int)from;
    const int right = m.a < 0 ? -1 : 1, down = m.b < 0 ? -1 : 1;
    const double wide = 1 / fabs(m.a), high = 1 / fabs(m.b);
    double next_x = m.a ? (px + (m.a > 0) - x0) / m.a : INFINITY, next_y = m.b ? (py + (m.b > 0) - y0) / m.b : INFINITY;
    Total part = (r->before[i + 1] - r->before[i]) * (from - i);
    for (;;) {
        const double next = next_x < next_y ? next_x : next_y, t = next < till ? next : till;
        const int j = t > 0 ? (int)t : 0;
        const Total last = (r->before[j + 1] - r->before[j]) * (t - j);
        if (px >= 0 && px < k->w && py >= 0 && py < k->h) {
            r->pixel[r->count] = py * k->w + px;
            r->piece[r->count++] = __builtin_convertvector((r->before[j] - r->before[i] + last - part) * unit, Whole);
        }
        if (t >= till) return;
        if (next_x <= next_y) {
            px += right;
            next_x += wide;
        } else {
            py += down;
            next_y += high;
        }
        i = j;
        part = last;
    }
}

// Shares out the finished row y of cells.
static void add_cells(const Image *s, const Band *b, int y)
{
    Slant *k = s->slant;
    Cells *r = take_cells(k);
    if (!r) return;
    const int n = k->across;
    const double most = 255 / s->sample_scale, cell = s->sx * s->sy;
    const double rows = fmin(s->height, (y + 1 - s->top) / s->sy) - fmax(0, (y - s->top) / s->sy);
    // A pixel with nothing but the picture adds up to 2^30.
    const double unit = 0x1p30 * fabs(determinant(k->m)) * cell / (most * k->lines);
    Total sum = {0};
    for (int i = 0; i < n; ++i) {
        const Sum64 *v = &b->mid[i];
        const double count = s->has_ckey ? (double)b->cov_mid[i] : (s->cols[i].limit - s->cols[i].first) * rows;
        sum += (Total){(double)(int64_t)v->r, (double)(int64_t)v->g, (double)(int64_t)v->b, count * most};
        r->before[i + 1] = sum;
    }
    r->before[n + 1] = sum;
    for (int i = 0; i < k->lines; ++i) {
        cut_line(k, r, y + (i + .5) / k->lines, unit);
        if (r->count > PIECES) add_pieces(k, r);
    }
    add_pieces(k, r);
    pthread_mutex_lock(&k->lock);
    r->next = k->spare;
    k->spare = r;
    pthread_mutex_unlock(&k->lock);
}

static inline __attribute__((always_inline)) void lay_pixels(const Image *s, const Band *b, Byte *p, uint16_t *cover,
                                                             ptrdiff_t step, Shares k, bool gray, bool key)
{
    const double ksx = s->sx * s->sy;
    for (int x = s->from; x < s->to; ++x, p += step, cover = cover ? cover + step / 3 : NULL) {
        const Footprint *c = &s->cols[x];
        const Sum64 *mid = &b->mid[x], *left = &b->left[x], *right = &b->right[x];
        double weight = k.area * c->area;
        if (key) {
            weight = b->cov_vert[x] + (double)b->cov_mid[x] * ksx +
                     ((double)b->cov_left[x] * c->left + (double)b->cov_right[x] * c->right) * s->sy;
            weight = fmin(1, s->opacity ? weight / 255 : weight);
        }
        if (cover) *cover = 0;
        if (weight <= 0) continue;
        double v[3] = {b->vert[x].r + mid->r * k.both};
        if (!gray) {
            v[1] = b->vert[x].g + mid->g * k.both;
            v[2] = b->vert[x].b + mid->b * k.both;
        }
        if (c->left || c->right) {
            v[0] += (left->r * c->left + right->r * c->right) * k.down;
            v[1] += (left->g * c->left + right->g * c->right) * k.down;
            v[2] += (left->b * c->left + right->b * c->right) * k.down;
        }
        for (int i = 0; i < (gray ? 1 : 3); ++i) {
            if (s->custom_decode) v[i] = 255 * s->dec_lo[i] * weight + s->dec_span[i] * v[i];
            else if (s->invert[i]) v[i] = 255 * weight - v[i];
        }
        if (gray) v[1] = v[2] = v[0];
        if (cover) *cover = (uint16_t)(weight * 65535 + .5);
        for (int i = 0; i < 3; ++i) p[i] = channel255(cover ? v[i] / weight : v[i] + (1 - weight) * p[i]);
    }
}

static void clear_band(const Image *s, Band *b)
{
    const size_t at = (size_t)s->from, n = (size_t)(s->to - s->from);
    memset(b->mid + at, 0, n * sizeof *b->mid);
    if (b->cov_mid) memset(b->cov_mid + at, 0, n * sizeof *b->cov_mid);
    if (b->vert) {
        memset(b->vert + at, 0, n * sizeof *b->vert);
        memset(b->left + at, 0, n * sizeof *b->left);
        memset(b->right + at, 0, n * sizeof *b->right);
    }
    if (b->cov_vert) {
        memset(b->cov_vert + at, 0, n * sizeof *b->cov_vert);
        memset(b->cov_left + at, 0, n * sizeof *b->cov_left);
        memset(b->cov_right + at, 0, n * sizeof *b->cov_right);
    }
    b->active = false;
}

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
    if (s->slant && y >= 0 && y < rows) {
        s->flushed_any = true;
        add_cells(s, b, y);
    } else if (y >= 0 && y < rows) {
        s->flushed_any = true;
        double area = fmax(0, fmin(y + 1, s->bounds.y1) - fmax(y, s->bounds.y0));
        int j = s->flip_y ? rows - 1 - y : y;
        double sx = s->sx, sy = s->sy, ksx = sx * sy;
        int i0 = s->flip_x ? cols - 1 - s->from : s->from;
        size_t at0 = s->transpose ? (size_t)i0 * rows + j : (size_t)j * cols + i0;
        ptrdiff_t pstep = (s->transpose ? (ptrdiff_t)rows : 1) * (s->flip_x ? -3 : 3);
        Byte *p = s->im->data + at0 * 3;
        uint16_t *cover = s->cover ? s->cover + at0 : NULL;
        const Color *vert = b->vert;
        const Sum64 *mid = b->mid, *left = b->left, *right = b->right;
        const Shares k = {sy * s->sample_scale, sx * (sy * s->sample_scale), area};
        if (s->has_ckey) {
            if (s->comps == 1) lay_pixels(s, b, p, cover, pstep, k, true, true);
            else lay_pixels(s, b, p, cover, pstep, k, false, true);
        } else if (s->comps == 1) lay_pixels(s, b, p, cover, pstep, k, true, false);
        else if (area != 1 || s->invert[0] || s->invert[1] || s->invert[2] || s->custom_decode || s->sample_scale != 1 || cover)
            lay_pixels(s, b, p, cover, pstep, k, false, false);
        else
            for (int x = s->from; x < s->to; ++x, p += pstep) {
                const Footprint *c = &s->cols[x];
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
    }
    clear_band(s, b);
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

// The samples of a slanted picture lie in one cell each.
static bool open_band(Band *b, const Image *s)
{
    const size_t cols = (size_t)s->cols_count;
    const bool key = s->has_ckey, parts = !s->slant;
    b->mid = mem_zero(cols, sizeof *b->mid);
    b->vert = parts ? mem_zero(cols, sizeof *b->vert) : NULL;
    b->left = parts ? mem_zero(cols, sizeof *b->left) : NULL;
    b->right = parts ? mem_zero(cols, sizeof *b->right) : NULL;
    b->cov_mid = key ? mem_zero(cols, sizeof *b->cov_mid) : NULL;
    b->cov_vert = key && parts ? mem_zero(cols, sizeof *b->cov_vert) : NULL;
    b->cov_left = key && parts ? mem_zero(cols, sizeof *b->cov_left) : NULL;
    b->cov_right = key && parts ? mem_zero(cols, sizeof *b->cov_right) : NULL;
    return b->mid && (!parts || (b->vert && b->left && b->right)) && (!key || b->cov_mid) &&
           (!key || !parts || (b->cov_vert && b->cov_left && b->cov_right));
}

static void close_band(Band *b)
{
    mem_free(b->vert);
    mem_free(b->mid);
    mem_free(b->left);
    mem_free(b->right);
    mem_free(b->cov_vert);
    mem_free(b->cov_mid);
    mem_free(b->cov_left);
    mem_free(b->cov_right);
    *b = (Band){0};
}

static void add_sums(uint64_t *to, uint64_t *from, size_t n)
{
    for (size_t i = 0; i < n; ++i) to[i] += from[i];
    memset(from, 0, n * sizeof *from);
}

static void add_shares(double *to, double *from, size_t n)
{
    for (size_t i = 0; i < n; ++i) to[i] += from[i];
    memset(from, 0, n * sizeof *from);
}

// What others have added up for row y of the page, in the order of the rows. Leaves their sums empty.
static void merge_band(Image *s, Band *from, int y)
{
    if (!from->active) return;
    advance_ring(s, y);
    Band *to = &s->ring[y % s->ring_count];
    const size_t at = (size_t)s->from, n = (size_t)(s->to - s->from);
    add_sums((uint64_t *)(to->mid + at), (uint64_t *)(from->mid + at), 3 * n);
    if (from->cov_mid) add_sums(to->cov_mid + at, from->cov_mid + at, n);
    if (from->vert) {
        add_shares((double *)(to->vert + at), (double *)(from->vert + at), 3 * n);
        add_sums((uint64_t *)(to->left + at), (uint64_t *)(from->left + at), 3 * n);
        add_sums((uint64_t *)(to->right + at), (uint64_t *)(from->right + at), 3 * n);
    }
    if (from->cov_vert) {
        add_shares(to->cov_vert + at, from->cov_vert + at, n);
        add_sums(to->cov_left + at, from->cov_left + at, n);
        add_sums(to->cov_right + at, from->cov_right + at, n);
    }
    to->active = true;
    from->active = false;
}

// The first and the last row of the page that a row of the picture lies in, or -1.
static int first_row_of(const Image *s, int r)
{
    const double from = fmax(s->top + s->sy * r, s->bounds.y0), till = fmin(s->top + s->sy * (r + 1), s->bounds.y1);
    return till <= from ? -1 : (int)floor(from);
}

static int last_row_of(const Image *s, int r)
{
    const double from = fmax(s->top + s->sy * r, s->bounds.y0), till = fmin(s->top + s->sy * (r + 1), s->bounds.y1);
    if (till <= from) return -1;
    const int y = (int)floor(from);
    return till > y + 1 ? y + 1 : y;
}

// Red, green and blue of n pixels.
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

static void add_columns(const Image *s, Band *b, const Byte *row)
{
    for (int x = s->from; x < s->to; ++x) {
        const Footprint *c = &s->cols[x];
        if (c->left) add_pixel(&b->left[x], row + (size_t)c->first * 3 - 3);
        add_sum(&b->mid[x], column_pixels(s, row, c));
        if (c->right) add_pixel(&b->right[x], row + (size_t)c->limit * 3);
    }
}
#endif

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

typedef enum { GRAYS, COLORS, DEEP_GRAYS, DEEP_COLORS, PLACES, DEEP_PLACES } SampleKind;

static inline SampleKind sample_kind(const Image *s)
{
    if (s->mode == SM_PLACES) return s->extra->pal_u8 ? PLACES : DEEP_PLACES;
    if (s->mode == SM_DEEP) return s->comps == 3 ? DEEP_COLORS : DEEP_GRAYS;
    return s->comps == 3 ? COLORS : GRAYS;
}

// Adds up n samples of a row, or those of them that are seen.
static inline __attribute__((always_inline)) void sum_samples(SampleKind kind, const StreamExtra *e, const void *row,
                                                              const Byte *seen, int from, int n, Sum64 *to, uint64_t *count)
{
    const size_t at = (size_t)from * (kind == COLORS || kind == DEEP_COLORS ? 3 : 1);
    const Byte *p = (const Byte *)row + at;
    const uint16_t *q = (const uint16_t *)row + at;
    uint64_t r = 0, g = 0, b = 0;
    if (seen) {
        for (int i = 0; i < n; ++i) {
            const uint64_t k = seen[from + i];
            const uint16_t *deep = kind == DEEP_COLORS ? q + 3 * i : kind == DEEP_PLACES ? e->pal16[p[i]] : NULL;
            const Byte *byte = kind == COLORS ? p + 3 * i : kind == PLACES ? e->pal8[p[i]] : NULL;
            *count += k;
            r += k * (kind == GRAYS ? p[i] : kind == DEEP_GRAYS ? q[i] : byte ? byte[0] : deep[0]);
            if (kind == GRAYS || kind == DEEP_GRAYS) continue;
            g += k * (byte ? byte[1] : deep[1]);
            b += k * (byte ? byte[2] : deep[2]);
        }
    } else if (kind == GRAYS) {
        for (int part; n > 0; n -= part, p += part) {
            uint32_t sum = 0;
            part = n < 1 << 24 ? n : 1 << 24;
            for (int i = 0; i < part; ++i) sum += p[i];
            r += sum;
        }
    } else if (kind == COLORS) {
        uint32_t sum[3] = {0};
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
        if (n >= 6) rgb_none_sum_simd(p, n, sum, sum + 1, sum + 2);
        else
#endif
            for (int i = 0; i < n; ++i, p += 3) {
                sum[0] += p[0];
                sum[1] += p[1];
                sum[2] += p[2];
            }
        r = sum[0];
        g = sum[1];
        b = sum[2];
    } else if (kind == DEEP_GRAYS) {
        if (n >= 16) r = u16_gray_sum_simd(q, n);
        else
            for (int i = 0; i < n; ++i) r += q[i];
    } else if (kind == DEEP_COLORS) {
        for (int i = 0; i < n; ++i, q += 3) {
            r += q[0];
            g += q[1];
            b += q[2];
        }
    } else if (kind == PLACES) {
        // Three sums of 20 bits in one number, which so many samples cannot fill.
        for (int part; n > 0; n -= part, p += part) {
            part = n < 4000 ? n : 4000;
            uint64_t sum[4] = {0};
            int i = 0;
            for (; i + 4 <= part; i += 4)
                for (int k = 0; k < 4; ++k) sum[k] += e->pal64[p[i + k]];
            for (; i < part; ++i) sum[0] += e->pal64[p[i]];
            sum[0] += sum[1] + sum[2] + sum[3];
            r += sum[0] >> 40;
            g += sum[0] >> 20 & 0xFFFFF;
            b += sum[0] & 0xFFFFF;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const uint16_t *v = e->pal16[p[i]];
            r += v[0];
            g += v[1];
            b += v[2];
        }
    }
    to->r += r;
    to->g += g;
    to->b += b;
}

// Adds a row, or so much of the height of one, to row y of the page.
static void share_band(Image *s, const Band *from, int y, double height)
{
    if (height <= 0 || y < 0 || y >= s->rows_count) return;
    Band *to = &s->ring[y % s->ring_count];
    const double scaled = height * s->sample_scale;
    to->active = true;
    for (int x = s->from; x < s->to; ++x) {
        const Footprint *c = &s->cols[x];
        const Sum64 *left = &from->left[x], *mid = &from->mid[x], *right = &from->right[x];
        to->vert[x].r += ((double)left->r * c->left + (double)mid->r * s->sx + (double)right->r * c->right) * scaled;
        if (s->comps == 3) {
            to->vert[x].g += ((double)left->g * c->left + (double)mid->g * s->sx + (double)right->g * c->right) * scaled;
            to->vert[x].b += ((double)left->b * c->left + (double)mid->b * s->sx + (double)right->b * c->right) * scaled;
        }
        if (from->cov_mid)
            to->cov_vert[x] += ((double)from->cov_left[x] * c->left + (double)from->cov_mid[x] * s->sx +
                                (double)from->cov_right[x] * c->right) * height;
    }
}

static inline __attribute__((always_inline)) void sum_columns_of(SampleKind kind, const Image *s, const void *row,
                                                                 const Byte *seen, Band *b)
{
    const StreamExtra *e = s->extra;
    for (int x = s->from; x < s->to; ++x) {
        const Footprint *c = &s->cols[x];
        if (c->left) sum_samples(kind, e, row, seen, c->first - 1, 1, b->left + x, seen ? b->cov_left + x : NULL);
        if (c->limit > c->first)
            sum_samples(kind, e, row, seen, c->first, c->limit - c->first, b->mid + x, seen ? b->cov_mid + x : NULL);
        if (c->right) sum_samples(kind, e, row, seen, c->limit, 1, b->right + x, seen ? b->cov_right + x : NULL);
    }
}

// Adds row r of the picture to the one or two rows of the page in which it lies.
static bool sum_row(Image *s, int r, const void *row, bool may_advance_ring)
{
    if (r >= s->height) return false;
    const double start = s->top + s->sy * r, end = s->top + s->sy * (r + 1);
    const double top = fmax(start, s->bounds.y0), bottom = fmin(end, s->bounds.y1);
    if (bottom <= top) return true;
    const int y = (int)floor(top);
    if (may_advance_ring) advance_ring(s, y);
    const bool complete = start >= s->bounds.y0 && end <= s->bounds.y1 && end <= y + 1;
    Band *b = complete ? &s->ring[y % s->ring_count] : &s->split;
    const Byte *seen = s->opacity ? s->opacity + (size_t)r * s->width : s->has_ckey ? s->seen : NULL;
    b->active = true;
#define ADD(kind)                                                   \
    case kind:                                                      \
        if (seen) sum_columns_of(kind, s, row, seen, b);            \
        else sum_columns_of(kind, s, row, NULL, b);                 \
        break
    switch (sample_kind(s)) {
        ADD(GRAYS);
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    case COLORS:
        if (seen) sum_columns_of(COLORS, s, row, seen, b);
        else add_columns(s, b, row);
        break;
#else
        ADD(COLORS);
#endif
        ADD(DEEP_GRAYS);
        ADD(DEEP_COLORS);
        ADD(PLACES);
        ADD(DEEP_PLACES);
    }
#undef ADD
    if (!complete) {
        const double split = fmin(y + 1, bottom);
        share_band(s, b, y, split - top);
        share_band(s, b, y + 1, bottom - split);
        clear_band(s, b);
    }
    return true;
}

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

// Samples of 1, 2 or 4 bits as bytes, times a factor.
static void unpack_sub8_row(const Byte *restrict src, Byte *restrict dst, int count, int bpc, unsigned mult)
{
    const size_t n = (size_t)count, bits = (size_t)bpc, each = 8 / bits, whole = n / each;
    const Byte k = (Byte)mult;
    if (bpc == 4)
        for (size_t i = 0; i < whole; ++i) {
            dst[2 * i] = (Byte)((src[i] >> 4) * k);
            dst[2 * i + 1] = (Byte)((src[i] & 15) * k);
        }
    else if (bpc == 2)
        for (size_t i = 0; i < whole; ++i) {
            dst[4 * i] = (Byte)((src[i] >> 6) * k);
            dst[4 * i + 1] = (Byte)((src[i] >> 4 & 3) * k);
            dst[4 * i + 2] = (Byte)((src[i] >> 2 & 3) * k);
            dst[4 * i + 3] = (Byte)((src[i] & 3) * k);
        }
    else
        for (size_t i = 0; i < whole; ++i) {
            // Copies of the byte, each nine bits further, have one of its bits each at the top of a byte.
            const uint64_t v = (src[i] * 0x8040201008040201 >> 7 & 0x0101010101010101) * k;
            memcpy(dst + 8 * i, &v, 8);
        }
    for (size_t i = whole * each; i < n; ++i) dst[i] = (Byte)((src[whole] >> (8 - bits * (i % each + 1)) & ((1 << bits) - 1)) * k);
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

// Which pixels of a row have a sample that the key does not hide.
static void mark_seen(const Image *s, const void *row, Byte *seen)
{
    const int n = s->raw_comps, *key = s->extra->key;
    memset(seen, 0, (size_t)s->width);
    for (int c = 0; c < n; ++c) {
        const int low = key[2 * c], high = key[2 * c + 1];
        const Byte *byte = (const Byte *)row + c;
        const uint16_t *deep = (const uint16_t *)row + c;
        if (s->bpc == 16)
            for (int x = 0; x < s->width; ++x) seen[x] |= deep[x * n] < low || deep[x * n] > high;
        else
            for (int x = 0; x < s->width; ++x) seen[x] |= byte[x * n] < low || byte[x * n] > high;
    }
}

// Undoes the predictor of TIFF, and gives the samples that it has unpacked while doing so.
static const void *undo_differences(Image *s, const Byte **raw, unsigned scale)
{
    const int n = s->raw_comps;
    if (s->bpc < 8 && n <= 4) {
        tiff_sub8_unfilter_unpack(*raw, s->unpack_buf, s->width, n, s->bpc, scale);
        return s->unpack_buf;
    }
    if (s->bpc == 16 && (n == 1 || n == 3)) {
        if (n == 1) tiff16_gray_unfilter(*raw, s->u16_buf, s->width);
        else tiff16_rgb_unfilter(*raw, s->u16_buf, s->width);
        return s->u16_buf;
    }
    if (s->bpc == 8 && (n == 1 || n == 3 || n == 4)) tiff8_unfilter(*raw, s->cur_buf, s->width, n);
    else {
        Buffer row = {.data = memcpy(s->cur_buf, *raw, s->row_bytes), .len = s->row_bytes};
        (void)tiff_rows(&row, (size_t)s->width, (size_t)n, (unsigned)s->bpc);
    }
    *raw = s->cur_buf;
    return NULL;
}

static int pixel_bytes(const Image *s) { return (s->raw_comps * s->bpc + 7) / 8; }

// The next row without its PNG predictor, or NULL if there is something wrong. Some rows are restored at once,
// where they lie.
static const Byte *plain_row(Image *s, const Byte *raw)
{
    if (s->row >= s->height) return NULL;
    if (!s->filter) return raw;
    if (!s->restored) {
        const int some = s->bytes < 8192 ? (int)(65536 / s->bytes) : 8, n = s->left < some ? s->left : some;
        if (raw[0] > 1 && s->row && !s->prev) return NULL;
        if (!predict_rows((Byte *)raw, s->bytes, (size_t)n, s->row ? s->prev : NULL, s->row_bytes, pixel_bytes(s))) return NULL;
        s->restored = n;
    }
    --s->restored;
    --s->left;
    return s->prev = raw + 1;
}

// The samples of a plain row as grays, colours or places in a palette: 16 bits or a byte for each.
static const void *row_samples(Image *s, const Byte *raw)
{
    const StreamExtra *e = s->extra;
    const int count = s->width * s->raw_comps;
    const unsigned scale = s->bpc < 8 && s->mode != SM_PLACES ? 255u / ((1u << s->bpc) - 1u) : 1;
    const void *row = s->pred == 2 ? undo_differences(s, &raw, scale) : NULL;
    if (row) {
    } else if (s->bpc == 16) {
        bswap16_row(raw, s->u16_buf, count);
        row = s->u16_buf;
    } else if (s->bpc < 8) {
        unpack_sub8_row(raw, s->unpack_buf, count, s->bpc, scale);
        row = s->unpack_buf;
    } else row = raw;
    if (s->has_ckey && !s->opacity) mark_seen(s, row, s->seen);
    if (e && e->grid) {
        codec_grid_row(e->grid, row, s->bpc == 16, s->width, s->color_buf);
        return s->color_buf;
    }
    if (!s->is_cmyk && !s->icc) return row;
    if (s->bpc == 16) {
        for (int i = 0; i < count; ++i) s->unpack_buf[i] = (Byte)((s->u16_buf[i] + 128) / 257);
        row = s->unpack_buf;
    }
    if (s->is_cmyk) codec_cmyk_row_u8(e->press, row, s->unpack_buf, s->width, e->has_cmyk_lut ? e->cmyk_lut : NULL);
    else {
        if (row == raw) memcpy(s->unpack_buf, raw, s->row_bytes);
        codec_icc_apply_u8_inplace(s->icc, s->unpack_buf, s->width);
    }
    return s->unpack_buf;
}

static bool process_general_row(Image *s, const Byte *raw)
{
    const Byte *row = plain_row(s, raw);
    if (!row || (first_row_of(s, s->row) >= 0 && !sum_row(s, s->row, row_samples(s, row), true))) return false;
    ++s->row;
    return true;
}

// How many of the next rows, count at most, lie in row y of the page and in no other.
static int rows_within(const Image *s, int y, int count)
{
    const double top = fmax(y, s->bounds.y0), end = fmin(y + 1, s->bounds.y1);
    if (s->top + s->sy * s->row < top) return 0;
    int n = (int)fmin(count, fmax(0, floor((end - s->top) / s->sy - s->row) + 1));
    while (n && s->top + s->sy * (s->row + n) > end) --n;
    return n;
}

// Rows that lie in the same row of the page are first added down, each sample for itself, and their sums then
// shared out once. Those of bytes have 16 bits, but not if the rows are short: then more of them count more.
enum { SHORT_ROW = 128, LOW_ROWS = 257, WIDE_ROWS = 65537 };

static bool wide_pile(const Image *s) { return s->mode == SM_DEEP || s->row_bytes <= SHORT_ROW; }

// A palette gives the sums of whole rows faster.
static bool has_pile(const Image *s)
{ return !s->has_ckey && (s->mode != SM_PLACES || s->row_bytes <= SHORT_ROW); }

static size_t pile_size(const Image *s)
{ return has_pile(s) ? (size_t)s->width * (size_t)s->comps * (wide_pile(s) ? sizeof(uint32_t) : sizeof(uint16_t)) : 0; }

static void lay_on_pile(const Image *s, const void *row)
{
    const size_t n = (size_t)s->width * (size_t)s->comps;
    const Byte *restrict byte = row;
    const uint16_t *restrict deep = row;
    uint16_t *restrict low = s->pile;
    uint32_t *restrict wide = s->pile;
    if (!wide_pile(s))
        for (size_t i = 0; i < n; ++i) low[i] = (uint16_t)(low[i] + byte[i]);
    else if (s->mode == SM_DEEP)
        for (size_t i = 0; i < n; ++i) wide[i] += deep[i];
    else if (s->mode != SM_PLACES)
        for (size_t i = 0; i < n; ++i) wide[i] += byte[i];
    else
        for (size_t i = 0; i < n; ++i)
            wide[i] += s->extra->pal_u8 ? s->extra->pal8[byte[i / 3]][i % 3] : s->extra->pal16[byte[i / 3]][i % 3];
}

// Adds the pixels from one to another of the pile.
static inline __attribute__((always_inline)) void take_from_pile(Sum64 *to, const void *pile, int from, int till, bool is_wide,
                                                                 int comps)
{
    const uint16_t *low = (const uint16_t *)pile + (ptrdiff_t)from * comps;
    const uint32_t *wide = (const uint32_t *)pile + (ptrdiff_t)from * comps;
    uint64_t r = 0, g = 0, b = 0;
    for (int i = from; i < till; ++i, low += comps, wide += comps) {
        r += is_wide ? wide[0] : low[0];
        if (comps == 1) continue;
        g += is_wide ? wide[1] : low[1];
        b += is_wide ? wide[2] : low[2];
    }
    to->r += r;
    to->g += g;
    to->b += b;
}

static inline __attribute__((always_inline)) void share_pile(const Image *s, Band *b, bool is_wide, int comps)
{
    for (int x = s->from; x < s->to; ++x) {
        const Footprint *c = &s->cols[x];
        take_from_pile(&b->mid[x], s->pile, c->first, c->limit, is_wide, comps);
        if (c->left) take_from_pile(&b->left[x], s->pile, c->first - 1, c->first, is_wide, comps);
        if (c->right) take_from_pile(&b->right[x], s->pile, c->limit, c->limit + 1, is_wide, comps);
    }
}

// There are 256 rows of a byte. Many of them are counted, and only then looked at.
static bool count_on_pile(Image *s, const Byte *raw, int count)
{
    uint32_t times[256] = {0}, *pile = s->pile, sums[24] = {0};
    const int n = s->width * s->comps;
    for (int r = 0; r < count; ++r, raw += s->bytes, ++s->row) {
        const Byte *row = plain_row(s, raw);
        if (!row) return false;
        ++times[*row];
    }
    for (int v = 0; v < 256; ++v) {
        if (!times[v]) continue;
        memset(pile, 0, pile_size(s));
        lay_on_pile(s, row_samples(s, &(Byte){(Byte)v}));
        for (int i = 0; i < n; ++i) sums[i] += times[v] * pile[i];
    }
    memcpy(pile, sums, pile_size(s));
    return true;
}

// Adds up the next rows, which lie in row y of the page and in no other.
static bool add_pile(Image *s, const Byte *raw, int count, int y)
{
    if (s->row_bytes == 1 && count > 256) {
        if (!count_on_pile(s, raw, count)) return false;
    } else {
        memset(s->pile, 0, pile_size(s));
        for (int r = 0; r < count; ++r, raw += s->bytes, ++s->row) {
            const Byte *row = plain_row(s, raw);
            if (!row) return false;
            lay_on_pile(s, row_samples(s, row));
        }
    }
    advance_ring(s, y);
    Band *b = &s->ring[y % s->ring_count];
    b->active = true;
    if (s->comps == 1) wide_pile(s) ? share_pile(s, b, true, 1) : share_pile(s, b, false, 1);
    else wide_pile(s) ? share_pile(s, b, true, 3) : share_pile(s, b, false, 3);
    return true;
}

// Restores rows that lie together and adds them up. What is complete goes to the page.
static bool reduce_run(Image *s, const Byte *raw, int count)
{
    const int most = wide_pile(s) ? WIDE_ROWS : LOW_ROWS;
    s->left = count;
    s->restored = 0;
    while (count) {
        const int y = s->pile ? first_row_of(s, s->row) : -1, n = y < 0 ? 0 : rows_within(s, y, count < most ? count : most);
        if (n > 1 ? !add_pile(s, raw, n, y) : !process_general_row(s, raw)) return false;
        raw += (size_t)(n > 1 ? n : 1) * s->bytes;
        count -= n > 1 ? n : 1;
    }
    return true;
}

// The same for the next rows of a picture. The last one is kept if the one behind it needs it.
static bool reduce_rows(Image *s, const Rows *rows, int count, bool tail_need)
{
    for (int k = 0, done = 0; done < count; done += rows->count[k++])
        if (!reduce_run(s, rows->at[k], rows->count[k])) return false;
    if (!tail_need) s->prev = NULL;
    else if (s->prev != s->prev_buf) s->prev = memcpy(s->prev_buf, s->prev, s->row_bytes);
    return true;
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
        if (!sum_row(s, y0 + i, row, true)) return false;
    }
    s->row += nrows;
    return true;
}

static bool jpeg_par_strip(void *ctx, int slot_id, int y0, int nrows, Byte *rows)
{
    JpegParCtx *pc = ctx;
    JpegParSlot *sl = &pc->slots[slot_id];
    Image *sub = &sl->sub;
    for (int i = 0; i < nrows; ++i) {
        int r = y0 + i;
        int my = first_row_of(sub, r);
        if (my >= 0) {
            if (sl->head_y < 0) {
                sl->head_y = my;
                sub->ring_base = my;
            }
            while (sub->ring_base < my) {
                if (sub->ring_base == sl->head_y) {
                    Band *hb = &sub->ring[sl->head_y % JPEG_SLOT_RING];
                    if (hb->active) {
                        const Band empty = sl->head_band;
                        sl->head_band = *hb;
                        *hb = empty;
                        sl->head_saved = true;
                    }
                } else {
                    flush_band(sub, sub->ring_base);
                }
                ++sub->ring_base;
            }
        }
        Byte *row = jpeg_strip_prepare_row(sub, rows, i);
        if (!sum_row(sub, r, row, false)) return false;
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
        if (sl->head_saved) merge_band(s, &sl->head_band, sl->head_y);
        for (int k = 0; k < JPEG_SLOT_RING; ++k) {
            int y = sl->sub.ring_base + k;
            merge_band(s, &sl->sub.ring[y % JPEG_SLOT_RING], y);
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
        int my = first_row_of(sub, r);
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

// Whether rows are added up down the picture before they are shared out to the pixels.
static bool down_first(const Image *s) { return !s->cover && !s->slant && s->row_bytes <= 65536 && s->sy >= 0.005; }

// Stream a JPEG (raw DCTDecode or Flate-wrapped DCTDecode) directly into the
// exact integer box-filter reducer with scaled block-average IDCT and clipping.
static bool jpeg_rows(Image *s, Bytes data, int color_transform, Pool *pool)
{
    if (data.len < 4 || data.data[0] != 255 || data.data[1] != 216) return false;

    JpegStreamOpts opts = {.scale_div = s->jpeg_scale,
                           .clip_x0 = s->vis_x0,
                           .clip_x1 = s->vis_x1,
                           .clip_y0 = s->vis_y0,
                           .clip_y1 = s->vis_y1,
                           .begun = &s->flushed_any};

    int nt = pool ? pool_threads(pool) : 1;
    bool use_par = nt >= 2 && codec_jpeg_large(data.len, s->width, s->height, s->raw_comps) &&
                   s->cols_count <= (s->slant ? 1 << 15 : 1 << 12);

    // Vertical-first SIMD reduction: exact u16 vertical sum + f32 boundary rows.
    // sy >= 0.005 guarantees <= 200 complete source rows per band (200 * 255 <= 65535).
    if (down_first(s)) {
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
        sl->sub.split = (Band){0};
        ok = open_band(&sl->head_band, s) && open_band(&sl->sub.split, s);
        for (int k = 0; ok && k < JPEG_SLOT_RING; ++k) ok = open_band(&sl->ring[k], s);
    }
    if (ok) {
        ok = codec_decode_jpeg_stream(data, s->jpeg_orig_w, s->jpeg_orig_h, s->raw_comps, color_transform, &opts,
                                      jpeg_par_strip, jpeg_par_merge, pc->nslots, pc, pool);
    }
    for (int i = 0; i < pc->nslots; ++i) {
        JpegParSlot *sl = &pc->slots[i];
        close_band(&sl->head_band);
        close_band(&sl->sub.split);
        for (int k = 0; k < JPEG_SLOT_RING; ++k) close_band(&sl->ring[k]);
    }
    mem_free(pc);
    return ok;
}

// A large picture is read in pieces. A piece has the rows of one chunk of data, from the first one that does
// not need the row above to the next such row in the chunk behind. Threads restore its rows, add them up and
// paint the rows of the page that belong to it alone. Only the first and the last ones it shares with others.
enum { MOST_PIECES = 16, PIECE_BANDS = 4, CREW_BYTES = 96 << 20, HELD_BYTES = 192 << 20 };

typedef struct Piece Piece;
struct Piece {
    Ticket ticket;
    Image sub;  // the picture, with a desk of its own
    Rows rows;
    int first, count;
    int last_y;             // the last row of the page
    Band kept;              // the sums for the first one
    bool tail_need;
    Byte *seam;  // two rows that lie across the ends of chunks
    Bytes chunk;
    Buffer memory;
};

typedef struct {
    Image *s;
    Pool *pool;
    FlateFlow *flow;  // these two take back the memory of chunks, or
    FilterFlow *words;
    bool mapped;      // they are parts of the file
    Piece *piece, *open;  // the open one waits for the next chunk
    int size, head, tail, count;
    size_t held;                // the memory of the pieces that are not done
    Buffer spare[MOST_PIECES];  // memory for a decoder that has no flow
    int spares;
} Crew;

static int most_comps(const Image *s) { return s->raw_comps > s->comps ? s->raw_comps : s->comps; }

// The buffers in which row_samples() works.
static bool open_buffers(Image *s, size_t width)
{
    const size_t samples = width * (size_t)most_comps(s) + 64;
    s->unpack_buf = mem_new(samples, 1);
    s->u16_buf = s->bpc == 16 ? mem_new(samples, sizeof *s->u16_buf) : NULL;
    s->color_buf = s->extra && s->extra->grid ? mem_new(width, 3 * sizeof *s->color_buf) : NULL;
    s->seen = s->has_ckey ? mem_new(width, 1) : NULL;
    return s->unpack_buf && (s->u16_buf || s->bpc != 16) && (s->color_buf || !s->extra || !s->extra->grid) &&
           (s->seen || !s->has_ckey);
}

static void close_buffers(Image *s)
{
    mem_free(s->unpack_buf);
    mem_free(s->u16_buf);
    mem_free(s->color_buf);
    mem_free(s->seen);
}

// What a thread needs for the rows that it restores and adds up.
static size_t desk_rows(const Image *s)
{
    const size_t samples = (size_t)s->width * (size_t)most_comps(s), size = s->mode == SM_DEEP ? 2 : 1;
    return 4 * s->row_bytes + samples * size + pile_size(s);
}

// The memory in which a thread restores rows and adds them up.
static bool open_desk(Image *s, int bands)
{
    const size_t row = s->row_bytes + 64, w = (size_t)s->width;
    s->ring_count = bands;
    s->ring = mem_zero((size_t)bands, sizeof *s->ring);
    bool ok = s->ring != NULL;
    for (int k = 0; ok && k < bands; ++k) ok = open_band(s->ring + k, s);
    s->cur_buf = mem_new(row, 1);
    s->prev_buf = mem_new(row, 1);
    ok = open_buffers(s, w) && open_band(&s->split, s) && ok && s->cur_buf && s->prev_buf;
    if (has_pile(s)) ok = (s->pile = mem_new(pile_size(s) + 16, 1)) && ok;
    return ok;
}

static void close_desk(Image *s)
{
    for (int k = 0; s->ring && k < s->ring_count; ++k) close_band(s->ring + k);
    close_band(&s->split);
    close_buffers(s);
    mem_free(s->ring);
    mem_free(s->cur_buf);
    mem_free(s->prev_buf);
    mem_free(s->pile);
}

static bool open_piece_desk(Piece *p, const Image *s)
{
    p->sub = *s;
    p->sub.ring = NULL;
    p->sub.split = (Band){0};
    p->sub.cur_buf = p->sub.prev_buf = p->sub.unpack_buf = p->sub.seen = NULL;
    p->sub.u16_buf = p->sub.color_buf = NULL;
    p->sub.pile = NULL;
    p->sub.kept = &p->kept;
    p->seam = mem_new(2 * s->bytes + 64, 1);
    return open_desk(&p->sub, PIECE_BANDS) && open_band(&p->kept, s) && p->seam;
}

static void let_go(Crew *c, Bytes chunk, Buffer *memory)
{
    if (c->mapped && chunk.len) mem_past(chunk.data, chunk.len);
    if (c->words) filter_recycle(c->words, memory);
    else if (c->flow || !memory->data || c->spares == MOST_PIECES) flate_recycle(c->flow, memory);
    else {
        c->spare[c->spares++] = *memory;
        *memory = (Buffer){0};
    }
}

static void dismiss(Crew *c)
{
    for (int i = 0; i < c->size; ++i) {
        Piece *p = c->piece + i;
        close_desk(&p->sub);
        close_band(&p->kept);
        mem_free(p->seam);
        discard(&p->memory);
    }
    while (c->spares) discard(&c->spare[--c->spares]);
    mem_free(c->piece);
    c->piece = NULL;
    c->size = 0;
}

// Without a crew this thread does everything.
static void hire(Crew *c)
{
    const Image *s = c->s;
    const int threads = pool_threads(c->pool);
    int size = threads + 2;
    const size_t desk = desk_rows(s) + (PIECE_BANDS + 2) * (size_t)s->cols_count * 4 * sizeof(Sum64);
    if (size > MOST_PIECES) size = MOST_PIECES;
    if ((size_t)size > CREW_BYTES / desk) size = (int)(CREW_BYTES / desk);
    if (threads < 2 || size < 2 || s->lengthy || !(c->piece = mem_zero((size_t)size, sizeof *c->piece))) return;
    c->size = size;
    for (int i = 0; i < size; ++i)
        if (!open_piece_desk(c->piece + i, s)) {
            dismiss(c);
            return;
        }
}

static bool piece_job(void *ctx, int index, int slot)
{
    (void)index;
    (void)slot;
    Piece *p = ctx;
    return reduce_rows(&p->sub, &p->rows, p->count, p->tail_need);
}

// The oldest piece is done. What it shares with others goes to the sums of the picture.
static bool retire(Crew *c)
{
    Piece *p = c->piece + c->head;
    const bool ok = receive_ticket(c->pool, &p->ticket);
    c->held -= p->memory.cap;
    let_go(c, p->chunk, &p->memory);
    if (ok) {
        merge_band(c->s, &p->kept, p->sub.kept_y);
        for (int y = p->sub.ring_base; y <= p->last_y; ++y) merge_band(c->s, p->sub.ring + y % PIECE_BANDS, y);
    }
    c->head = (c->head + 1) % c->size;
    --c->count;
    return ok;
}

// Hands the open piece to a thread.
static bool close_piece(Crew *c, bool tail_need)
{
    Piece *p = c->open;
    Image *s = &p->sub;
    c->open = NULL;
    p->tail_need = tail_need;
    s->row = p->first;
    s->prev = NULL;
    int r = p->first, end = p->first + p->count;
    while (r < end && first_row_of(s, r) < 0) ++r;
    while (r < end && last_row_of(s, end - 1) < 0) --end;
    s->ring_base = s->kept_y = r < end ? first_row_of(s, r) : 0;
    p->last_y = r < end ? last_row_of(s, end - 1) : -1;
    c->tail = (c->tail + 1) % c->size;
    ++c->count;
    submit(c->pool, &p->ticket, piece_job, p, 0, true);
    return true;
}

static void extend(Piece *p, const Byte *raw, int count)
{
    int k = 0;
    if (count <= 0) return;
    while (p->rows.count[k]) ++k;
    p->rows.at[k] = raw;
    p->rows.count[k] = count;
    p->count += count;
}

// If all rows of a chunk need the one above, this thread restores them where they lie, and the others
// can share the rest of the work.
static bool restore_rows(Crew *c, const Rows *rows, int count)
{
    Image *s = c->s;
    if (!s->prev) {
        Piece *before = c->open;
        if (!before || !close_piece(c, true) || !receive_ticket(c->pool, &before->ticket)) return false;
        memcpy(s->prev_buf, before->sub.prev, s->row_bytes);
        s->prev = s->prev_buf;
    }
    const Byte *above = s->prev;
    for (int k = 0, done = 0; done < count; done += rows->count[k++]) {
        if (!rows->count[k]) continue;
        if (!predict_rows((Byte *)rows->at[k], s->bytes, (size_t)rows->count[k], above, s->row_bytes, pixel_bytes(s))) return false;
        above = rows->at[k] + (size_t)(rows->count[k] - 1) * s->bytes + 1;
    }
    memcpy(s->prev_buf, above, s->row_bytes);
    return true;
}

// Rows of one chunk, the first of them perhaps across its beginning. Those in front of the first one that
// stands alone belong to the piece before.
static bool share_rows(Crew *c, const Rows *rows, int count, Bytes *chunk, Buffer *memory)
{
    Image *s = c->s;
    const int seam = rows->count[0];
    int from = 0;
    for (; from < count && s->filter && s->row + from; ++from) {
        const Byte kind = row_in(rows, from, s->bytes)[0];
        if (kind > 4) return false;
        if (kind <= 1) break;
    }
    if (from == count) {
        if (!restore_rows(c, rows, count)) return false;
        from = 0;
    } else s->prev = NULL;
    Piece *open = c->open;
    if (open) {
        if (from && seam) extend(open, memcpy(open->seam + s->bytes, rows->at[0], s->bytes), 1);
        if (from) extend(open, rows->at[1], from - seam);
        s->row += from;
        if (!close_piece(c, false)) return false;
    } else if (from) return false;
    while (c->count && (c->count == c->size || c->held > HELD_BYTES))
        if (!retire(c)) return false;
    Piece *p = c->open = c->piece + c->tail;
    p->first = s->row;
    p->count = 0;
    p->rows = (Rows){0};
    p->chunk = *chunk;
    p->memory = *memory;
    c->held += memory->cap;
    *chunk = (Bytes){0};
    *memory = (Buffer){0};
    if (seam && !from) extend(p, memcpy(p->seam, rows->at[0], s->bytes), 1);
    const int skip = from > seam ? from - seam : 0;
    extend(p, rows->at[1] + (size_t)skip * s->bytes, rows->count[1] - skip);
    s->row += count - from;
    return true;
}

// Rows so long that not even two threads can have some of them are read in stretches by this one.
enum { LENGTHY = CREW_BYTES / 2, STRETCH_PIXELS = 1 << 16 };

typedef struct Lengthy {
    Image part;           // a stretch, as if it were a picture with one row and without a predictor
    Byte *hold;           // its bytes, behind those of the eight pixels to the left
    Byte *above;          // as many zeros and the row above, which this row replaces bit by bit
    Byte corner[16];      // what was above the pixel to the left
    size_t group, size;   // the bytes of eight pixels and of a whole stretch
    size_t at, have;      // the bytes of the row in front of the stretch, and those in hold
    int kind;             // the predictor of the row, or -1 as long as it is unknown
    int x;                // the first column of the page that needs more samples
    Band sum;
} Lengthy;

static bool open_lengthy(Image *s)
{
    Lengthy *l = s->lengthy = mem_zero(1, sizeof *l);
    if (!l) return false;
    l->part = *s;
    l->part.pred = 1;
    l->part.filter = 0;
    l->group = (size_t)(s->raw_comps * s->bpc);
    l->size = l->group * (STRETCH_PIXELS / 8);
    l->kind = -1;
    l->x = s->from;
    l->hold = mem_zero(l->group + l->size + 64, 1);
    if (s->filter && s->height > 1) l->above = mem_zero(l->group + s->row_bytes, 1);
    s->ring = mem_zero(2, sizeof *s->ring);
    s->ring_count = s->ring ? 2 : 0;
    return s->ring && open_band(s->ring, s) && open_band(s->ring + 1, s) && open_band(&l->sum, s) &&
           open_buffers(&l->part, STRETCH_PIXELS) && l->hold &&
           (l->above || !s->filter || s->height == 1);
}

static void close_lengthy(Image *s)
{
    Lengthy *l = s->lengthy;
    if (!l) return;
    mem_free(l->hold);
    mem_free(l->above);
    close_buffers(&l->part);
    close_band(&l->sum);
    mem_free(l);
    s->lengthy = NULL;
}

// Adds n samples from the one at the given place on to the sums of their columns.
static void add_stretch(Image *s, const void *row, int at, int n)
{
    Lengthy *l = s->lengthy;
    Band *b = &l->sum;
    const SampleKind kind = sample_kind(s);
    const Byte *seen = s->has_ckey ? l->part.seen : NULL;
    const int end = at + n;
    for (int x = l->x; x < s->to; l->x = ++x) {
        const Footprint *c = &s->cols[x];
        const int from = c->first > at ? c->first : at, till = c->limit < end ? c->limit : end;
        if (c->left && c->first > at && c->first <= end)
            sum_samples(kind, s->extra, row, seen, c->first - 1 - at, 1, b->left + x, seen ? b->cov_left + x : NULL);
        if (till > from) sum_samples(kind, s->extra, row, seen, from - at, till - from, b->mid + x, seen ? b->cov_mid + x : NULL);
        if (c->right && c->limit >= at && c->limit < end)
            sum_samples(kind, s->extra, row, seen, c->limit - at, 1, b->right + x, seen ? b->cov_right + x : NULL);
        if (c->limit + (c->right > 0) > end) return;
    }
}

static void end_lengthy_row(Image *s)
{
    Lengthy *l = s->lengthy;
    const double top = fmax(s->top + s->sy * s->row, s->bounds.y0), bottom = fmin(s->top + s->sy * (s->row + 1), s->bounds.y1);
    const int y = first_row_of(s, s->row);
    if (y >= 0 && rows_within(s, y, 1)) {
        l->sum.active = true;
        merge_band(s, &l->sum, y);
    } else if (y >= 0) {
        const double split = fmin(y + 1, bottom);
        advance_ring(s, y);
        share_band(s, &l->sum, y, split - top);
        share_band(s, &l->sum, y + 1, bottom - split);
        clear_band(s, &l->sum);
    }
    memset(l->hold, 0, l->group);
    memset(l->corner, 0, sizeof l->corner);
    l->at = 0;
    l->kind = -1;
    l->x = s->from;
    ++s->row;
}

// Undoes the predictor for the n bytes in hold. Those to the left of them are done already.
static bool restore_stretch(Image *s, size_t n)
{
    Lengthy *l = s->lengthy;
    Byte *fresh = l->hold + l->group;
    if (s->pred == 2) {
        Buffer row = {.data = l->hold, .len = l->group + n};
        const size_t columns = 8 + (l->at + n == s->row_bytes ? (size_t)s->width - l->at / l->group * 8 : n / l->group * 8);
        return tiff_rows(&row, columns, (size_t)s->raw_comps, (unsigned)s->bpc);
    }
    if (!s->filter) return true;
    const size_t step = (l->group + 7) / 8;
    Byte *old = l->above ? l->above + l->group + l->at : NULL, *const left = fresh - step;
    if (old && l->kind >= 2) {
        // The pixel to the left goes through it once more and has to come out unchanged.
        memcpy(old - step, l->corner, step);
        for (size_t i = 0; i < step; ++i) left[i] -= l->kind == 3 ? l->corner[i] >> 1 : l->corner[i];
    }
    if (!predict_row(left, old ? old - step : NULL, step + n, (int)step, l->kind)) return false;
    if (old) {
        memcpy(l->corner, old + n - step, step);
        memcpy(old, fresh, n);
    }
    return true;
}

static bool end_stretch(Image *s)
{
    Lengthy *l = s->lengthy;
    const size_t n = l->have, first = l->at / l->group * 8;
    const bool last = l->at + n == s->row_bytes;
    if (!restore_stretch(s, n)) return false;
    l->part.width = last ? s->width - (int)first : STRETCH_PIXELS;
    l->part.row_bytes = n;
    if (first_row_of(s, s->row) >= 0)
        add_stretch(s, row_samples(&l->part, l->hold + l->group), (int)first, l->part.width);
    l->at += n;
    l->have = 0;
    if (last) {
        end_lengthy_row(s);
        return true;
    }
    memcpy(l->hold, l->hold + n, l->group);
    if (s->pred == 2) {
        // Of the eight pixels to the left only the last one counts for the next.
        const size_t bits = 7 * l->group;
        memset(l->hold, 0, bits / 8);
        l->hold[bits / 8] &= (Byte)(0xFF >> bits % 8);
    }
    return true;
}

static bool take_stretches(Image *s, Bytes chunk)
{
    Lengthy *l = s->lengthy;
    const Byte *p = chunk.data, *end = p + chunk.len;
    while (p < end) {
        if (s->row == s->height) return true;
        if (s->filter && l->kind < 0) {
            l->kind = *p++;
            if (l->kind > 4) return false;
            continue;
        }
        const size_t rest = s->row_bytes - l->at, size = rest < l->size ? rest : l->size;
        const size_t n = size - l->have < (size_t)(end - p) ? size - l->have : (size_t)(end - p);
        memcpy(l->hold + l->group + l->have, p, n);
        p += n;
        l->have += n;
        if (l->have == size && !end_stretch(s)) return false;
    }
    return true;
}

// Takes the next bytes of the data, and the memory in which they lie.
static bool take_chunk(Crew *c, Bytes chunk, Buffer *memory)
{
    Image *s = c->s;
    const Byte *raw = chunk.data;
    const size_t missing = (size_t)(s->height - s->row) * s->bytes - s->used;
    size_t left = chunk.len < missing ? chunk.len : missing;
    bool seam = false, ok = true;
    if (s->lengthy) {
        ok = take_stretches(s, chunk);
        let_go(c, chunk, memory);
        return ok;
    }
    while (ok && c->count && ready(c->pool, &c->piece[c->head].ticket)) ok = retire(c);
    if (s->used) {
        const size_t n = s->bytes - s->used < left ? s->bytes - s->used : left;
        memcpy(s->carry + s->used, raw, n);
        s->used += n;
        raw += n;
        left -= n;
        seam = s->used == s->bytes;
        if (seam) s->used = 0;
    }
    const size_t whole = left / s->bytes, part = left % s->bytes;
    const int count = ok ? (int)whole + seam : 0;
    const Rows rows = {{s->carry, raw}, {seam, count - seam}};
    const Byte *behind = raw + whole * s->bytes;
    if (count && c->size) ok = share_rows(c, &rows, count, &chunk, memory);
    else if (count) ok = reduce_rows(s, &rows, count, s->filter && s->row + count < s->height && (!part || behind[0] >= 2));
    if (ok && part) {
        memcpy(s->carry, behind, part);
        s->used = part;
    }
    let_go(c, chunk, memory);
    return ok;
}

static bool take_over_chunk(void *ctx, Bytes chunk, Buffer *memory)
{
    Crew *c = ctx;
    Buffer mine = *memory;
    if (!chunk.len) return true;
    *memory = (Buffer){0};
    const bool ok = take_chunk(c, chunk, &mine);
    if (c->spares) *memory = c->spare[--c->spares];
    return ok;
}

// The rows of a picture from its data, which have one filter left or none. A little more behind the last row
// is ignored.
static bool stream_rows(Image *s, Pool *pool)
{
    enum { FLOW = 4 << 20, SLICE = 8 << 20, HUGE = 32 << 20 };
    const Bytes data = s->data;
    const size_t size = s->bytes * (size_t)s->height, most = size + size / 8 + 65536;
    const bool plain = stream_plain(&s->packing);
    const Packing kind = plain ? BY_FLATE : s->packing.filter[0].kind;
    if (plain && data.len < size) return false;
    FlateFlow *flow = !plain && kind == BY_FLATE && data.len >= FLOW ? flate_window(data, most, pool) : NULL;
    const bool brief = !flow && pool_mine(pool) && begin_brief(pool);
    Crew c = {.s = s, .pool = flow || brief ? pool : NULL, .flow = flow, .mapped = plain && size >= HUGE};
    if (kind == BY_LZW || kind == BY_RUNS)
        c.words = filter_flow(kind == BY_RUNS ? RUN_FILTER : LZW_FILTER, data, most, s->early, c.pool);
    bool ok = c.words || kind == BY_FLATE || kind == BY_FAX || kind == BY_JBIG2;
    hire(&c);
    size_t have = 0;
    for (bool more = flow || c.words; ok && more;) {
        Bytes chunk = {0};
        Buffer memory = {0};
        ok = flow ? flate_borrow(flow, &chunk, &memory) : filter_next(c.words, &chunk, &memory);
        more = ok && chunk.len;
        if (more) ok = take_chunk(&c, chunk, &memory);
        else let_go(&c, chunk, &memory);
        // Runs and words have no checksum: when all rows are there, their end may be missing.
        have += chunk.len;
        more = more && (flow || have < size);
    }
    if (kind == BY_FAX) ok = t6_give(data, s->width, s->height, s->aligned, s->black, take_over_chunk, &c);
    else if (kind == BY_JBIG2) ok = jbig2_give(data, s->width, s->height, take_over_chunk, &c);
    else if (!plain && !flow && !c.words) ok = ok && flate_give(data, take_over_chunk, &c, most);
    for (size_t at = 0; plain && ok && at < size; at += SLICE) {
        Buffer none = {0};
        ok = take_chunk(&c, (Bytes){data.data + at, size - at < SLICE ? size - at : SLICE}, &none);
    }
    if (c.open && ok) ok = close_piece(&c, false);
    while (c.count) ok = retire(&c) && ok;
    dismiss(&c);
    filter_end(c.words);
    if (flow) ok = flate_end(flow) && ok;
    if (brief) (void)finish_stream(pool);
    if (!plain && !flow && data.len >= HUGE) mem_past(data.data, data.len);
    return ok;
}

static bool absent(Obj v) { return !v.kind || word(v, "null"); }

// A list of exactly n numbers, which may be references.
static bool read_numbers(File *file, Obj list, double *v, int n)
{
    if (list.kind != ARRAY) return false;
    Lexer lx = elements(list);
    for (int i = 0; i < n; ++i) {
        const Obj e = resolve(file, object(&lx));
        if (e.kind != NUMBER || !isfinite(e.num)) return false;
        v[i] = e.num;
    }
    return !token(&lx).kind;
}

// Any /Decode that stays from 0 to 1 can be applied to the means instead of the samples.
static bool linear_decode(File *file, Obj decode, Image *s)
{
    double v[6] = {0, 1, 0, 1, 0, 1};
    const int n = s->comps == 1 ? 2 : 6;
    if (!absent(decode) && !read_numbers(file, decode, v, n)) return false;
    for (int i = 0; i < n; ++i)
        if (v[i] < 0 || v[i] > 1) return false;
    for (int i = 0; i < 3; ++i) {
        const double *at = v + (n == 2 ? 0 : 2 * i);
        s->invert[i] = at[0] == 1 && at[1] == 0;
        s->dec_lo[i] = at[0];
        s->dec_span[i] = at[1] - at[0];
        if (!s->invert[i] && (at[0] != 0 || at[1] != 1)) s->custom_decode = true;
    }
    return true;
}

static bool cmyk_decode_lut(File *file, Obj decode, StreamExtra *extra)
{
    double v[8];
    if (absent(decode)) return true;
    if (!read_numbers(file, decode, v, 8)) return false;
    for (int c = 0; c < 4; ++c) {
        const double lo = v[2 * c], hi = v[2 * c + 1];
        if (lo != 0 || hi != 1) extra->has_cmyk_lut = true;
        for (int k = 0; k < 256; ++k) extra->cmyk_lut[c][k] = channel255(fmax(0, fmin(1, lo + (hi - lo) * (k / 255.0))) * 255);
    }
    return true;
}

// Whether a /Decode or a /Range has the usual values for n components, as it does if there is none.
static bool zero_to_one(File *file, Obj list, int n)
{
    double v[8];
    if (absent(list)) return true;
    if (!read_numbers(file, list, v, 2 * n)) return false;
    for (int i = 0; i < 2 * n; ++i)
        if (v[i] != (i & 1)) return false;
    return true;
}

// Whether a space has nothing but four inks from 0 to 1, and their profile if there is one.
static bool four_inks(File *file, Obj space, Obj *profile)
{
    *profile = (Obj){0};
    if (name(space, "DeviceCMYK") || name(space, "CMYK")) return true;
    if (space.kind != ARRAY || !name(resolve(file, item(space, 0)), "ICCBased")) return false;
    const Obj d = resolve(file, item(space, 1));
    size_t n = 0;
    if (d.kind != DICT || !natural(get(file, d, "N"), 4, &n) || n != 4) return false;
    *profile = d;
    return zero_to_one(file, get(file, d, "Range"), 4);
}

static Obj color_space(File *file, Obj d)
{
    const Obj space = get(file, d, "ColorSpace");
    return space.kind == ARRAY && !item(space, 1).kind && item(space, 0).kind ? resolve(file, item(space, 0)) : space;
}

// How many components the samples of a picture have, as far as its colour space tells.
static size_t components(File *file, Obj d)
{
    const Obj space = color_space(file, d), family = space.kind == ARRAY ? resolve(file, item(space, 0)) : space;
    size_t n = 1;
    if (name(family, "DeviceRGB") || name(family, "RGB") || name(family, "CalRGB") || name(family, "Lab")) n = 3;
    else if (name(family, "DeviceCMYK") || name(family, "CMYK")) n = 4;
    else if (name(family, "ICCBased")) (void)natural(get(file, resolve(file, item(space, 1)), "N"), 4, &n);
    else if (name(family, "DeviceN")) {
        const Obj names = resolve(file, item(space, 1));
        for (n = 0; n < 32 && names.kind == ARRAY && item(names, (int)n).kind;) ++n;
    }
    return n;
}

// More samples or a larger mask than the codec keeps.
static bool beyond_codec(File *file, Obj d)
{
    size_t w, h, bits = 1;
    if (d.kind != DICT || !natural(get(file, d, "Width"), 1u << 30, &w) || !natural(get(file, d, "Height"), 1u << 30, &h))
        return false;
    (void)natural(get(file, d, "BitsPerComponent"), 16, &bits);
    return !codec_takes(w, h, components(file, d) * bits);
}

// A list of the samples that are not seen.
static bool open_key(File *file, Obj key, Image *s)
{
    double v[16];
    if (s->jpeg || !read_numbers(file, key, v, 2 * s->raw_comps)) return false;
    // Samples of less than eight bits are unpacked to 255 for all, but for places in a palette.
    const int scale = s->bpc < 8 && s->mode != SM_PLACES ? 255 / ((1 << s->bpc) - 1) : 1;
    for (int i = 0; i < 2 * s->raw_comps; ++i) s->extra->key[i] = scale * (int)fmax(-1, fmin(65536, v[i]));
    return s->has_ckey = true;
}

// How the samples become colours. veil: the picture is a mask, which has only grays.
static bool open_colors(File *file, Obj d, bool veil, Image *s)
{
    const Obj space = color_space(file, d), decode = get(file, d, "Decode");
    // A soft mask replaces even a colour key, also when the rows and
    // the mask are reduced separately (ISO 32000-1, 11.6).
    const Obj key = veil || get(file, d, "SMask").kind == DICT ? (Obj){0} : get(file, d, "Mask");
    const bool rgb = name(space, "DeviceRGB") || name(space, "RGB");
    const bool gray = name(space, "DeviceGray") || name(space, "G") || (veil && absent(space));
    const size_t n = components(file, d);
    StreamExtra *e = s->extra = mem_zero(1, sizeof *e);
    Obj profile;
    if (!e || (veil && !gray)) return false;
    s->mode = SM_BYTES;
    s->comps = s->raw_comps = gray ? 1 : 3;
    if ((rgb || gray) && linear_decode(file, decode, s)) {
        if (s->bpc == 16) s->mode = SM_DEEP;
    } else if (four_inks(file, space, &profile)) {
        s->raw_comps = 4;
        s->is_cmyk = true;
        if (!(e->press = press_open(file, profile)) || !cmyk_decode_lut(file, decode, e)) return false;
    } else if (space.kind == ARRAY && n <= 4 && zero_to_one(file, decode, (int)n) &&
               (s->icc = codec_icc_acquire(file, space, &s->comps)))
        s->raw_comps = s->comps;
    else if (s->jpeg || veil) return false;
    else if (s->bpc <= 8 && codec_palette(file, space, s->bpc, decode, e->pal16, e->pal8, &e->pal_u8)) {
        s->mode = SM_PLACES;
        s->comps = 3;
        s->raw_comps = 1;
        for (int k = 0; e->pal_u8 && k < 256; ++k)
            e->pal64[k] = (uint64_t)e->pal8[k][0] << 40 | (uint64_t)e->pal8[k][1] << 20 | e->pal8[k][2];
    } else {
        s->mode = SM_DEEP;
        s->comps = 3;
        if (!(e->grid = codec_grid_open(file, space, s->bpc, decode, beyond_codec(file, d), &s->raw_comps))) return false;
    }
    if (s->mode == SM_DEEP || (s->mode == SM_PLACES && !e->pal_u8)) s->sample_scale = 255.0 / 65535.0;
    return key.kind != ARRAY || open_key(file, key, s);
}

static bool open_predictor(File *file, Obj params, Image *s)
{
    const Obj kind = get(file, params, "Predictor");
    if (!kind.kind || kind.num == 1) return true;
    const Obj colors = get(file, params, "Colors"), columns = get(file, params, "Columns"),
              bits = get(file, params, "BitsPerComponent");
    if ((kind.num != 2 && !(kind.num >= 10 && kind.num <= 15)) ||
        (colors.kind ? colors.num : 1) != s->raw_comps || (columns.kind ? columns.num : 1) != s->width ||
        (bits.kind ? bits.num : 8) != s->bpc)
        return false;
    s->pred = (int)kind.num;
    s->filter = s->pred >= 10;
    return true;
}

// Finds out how the rows of a picture can be read one after the other. The samples of a mask, one of eight
// bits or a stencil, are how much it lets through. close_rows() has to follow in any case.
static bool open_rows(File *file, Obj d, bool veil, Image *s)
{
    size_t w, h, bits = 1;
    const bool stencil = word(get(file, d, "ImageMask"), "true");
    const Obj depth = get(file, d, "BitsPerComponent");
    *s = (Image){.pred = 1, .sample_scale = 1, .early = 1};
    if (!natural(get(file, d, "Width"), 1u << 30, &w) || !natural(get(file, d, "Height"), 1u << 30, &h) || !w || !h ||
        field(d, "Alternates").kind || field(d, "SMaskInData").kind || (stencil && depth.kind && depth.num != 1) ||
        (!stencil && !natural(depth, 16, &bits)) || !bits || (bits & (bits - 1)) || !stream_open(file, d, &s->packing))
        return false;
    Payload *packing = &s->packing;
    const int last = packing->count - 1;
    const Packing kind = last < 0 ? BY_FLATE : packing->filter[last].kind;
    const Obj params = last < 0 ? (Obj){0} : packing->filter[last].params;
    s->width = (int)w;
    s->height = (int)h;
    s->bpc = (int)bits;
    s->jpeg = bits == 8 && kind == BY_DCT;
    if (!open_colors(file, d, veil, s)) return false;
    if (stencil) s->invert[0] = !s->invert[0];
    if (s->jpeg) {
        if (!jpeg_transform(file, params, &s->transform) || !stream_front(file, packing)) return false;
        s->data = packing->data;
        s->hostile = codec_jpeg_unreasonable(s->data, s->width, s->height, s->raw_comps);
        s->row_bytes = s->bytes = w * (size_t)s->comps;
        return !s->hostile && codec_jpeg_streamable(s->data, s->width, s->height, s->raw_comps);
    }
    // What is compressed stays so. Digits in front of it, or alone, are decoded as a whole.
    const bool fax = kind == BY_FAX && bits * (size_t)s->raw_comps == 1 &&
                     codec_group_4(file, params, s->width, s->height, &s->aligned, &s->black);
    const bool scan = kind == BY_JBIG2 && bits * (size_t)s->raw_comps == 1 && absent(get(file, params, "JBIG2Globals"));
    const bool pressed = last >= 0 && (kind <= BY_LZW || kind == BY_RUNS || fax || scan);
    const Obj early = get(file, params, "EarlyChange");
    if ((kind > BY_RUNS && !fax && !scan) || (kind <= BY_LZW && !open_predictor(file, params, s)) ||
        (kind == BY_LZW && !absent(early) && !natural(early, 1, &s->early)) ||
        !stream_strip(file, packing, pressed, (size_t)1 << 30) ||
        (scan && !jbig2_flows(packing->data, s->width, s->height)))
        return false;
    s->data = packing->data;
    s->row_bytes = (w * (size_t)s->raw_comps * bits + 7) / 8;
    s->bytes = s->row_bytes + (size_t)s->filter;
    return s->bytes <= ((size_t)1 << 34) / h;
}

static void close_rows(Image *s)
{
    stream_close(&s->packing);
    codec_icc_release(s->icc);
    if (s->extra) codec_grid_close(s->extra->grid);
    mem_free(s->extra);
}

// Paints the picture that open_rows() has found into the window. The samples have to contract, or at least
// not to grow.
static bool read_rows(File *file, Image *s, Frame *im, Matrix m, Box window)
{
    // Work in a logical frame whose axes follow source rows and
    // columns, including page rotations and reflected image matrices.
    s->im = im;
    s->transpose = !m.a;
    const double u = s->transpose ? m.b : m.a, v = s->transpose ? -m.c : -m.d;
    const int cols = s->transpose ? im->h : im->w, rows = s->transpose ? im->w : im->h, w = s->width, h = s->height;
    s->cols_count = cols;
    s->rows_count = rows;
    s->flip_x = u < 0;
    s->flip_y = v < 0;
    double ax = s->flip_x ? -1 : 1, ay = s->flip_y ? -1 : 1;
    Matrix logical = {s->transpose ? 0 : ax, s->transpose ? ay : 0, s->transpose ? ax : 0,
                      s->transpose ? 0 : ay, s->flip_x ? cols : 0,  s->flip_y ? rows : 0};
    m = concat(logical, m);
    window = intersect(mapped_box(logical, window), (Box){0, 0, cols, rows});
    const Box bounds = s->bounds = intersect(mapped_box(m, (Box){0, 0, 1, 1}), window);
    if (!nonempty(bounds)) return true;
    s->jpeg_orig_w = w;
    s->jpeg_orig_h = h;
    s->jpeg_scale = 1;
    s->sx = m.a / w;
    s->sy = -m.d / h;
    s->top = m.f + m.d;
    if (s->slant) s->bounds = window;  // the last cells may have fewer samples
    if (s->jpeg) {
        double rmin = fmin(w / fabs(u), h / fabs(v));
        // Keep >= 3x oversampling for 2x2 and 1x1 block-average IDCTs to preserve
        // sharp scanned text; exact 4x4 block-average IDCT stays tight from >= 3x shrink.
        int sd = (rmin >= 24.0) ? 8 : (rmin >= 12.0) ? 4 : (rmin >= 3.0) ? 2 : 1;
        if (s->slant) sd = (int)(fmin(rmin, 8) + .5);  // a cell is made of whole averages
        while (sd > 1 && (w < 16 * sd || h < 16 * sd)) sd >>= 1;
        s->jpeg_scale = sd;
        s->width = (w + sd - 1) / sd;
        s->height = (h + sd - 1) / sd;
        s->sx *= sd;
        s->sy *= sd;
        s->row_bytes = s->bytes = (size_t)s->width * (size_t)s->comps;
    }
    s->from = (int)floor(bounds.x0);
    s->to = (int)ceil(bounds.x1);
    s->ring_base = (int)floor(bounds.y0);
    const bool own_bands = s->jpeg && down_first(s);
    s->ring_count = 2;
    s->cols = mem_new((size_t)cols, sizeof *s->cols);
    bool ok = s->cols != NULL;
    if (s->jpeg) {
        s->ring = own_bands ? NULL : mem_zero((size_t)s->ring_count, sizeof *s->ring);
        ok = ok && (own_bands || (s->ring && open_band(&s->split, s)));
        for (int k = 0; ok && s->ring && k < s->ring_count; ++k) ok = open_band(s->ring + k, s);
    } else if (desk_rows(s) > LENGTHY) ok = open_lengthy(s) && ok;
    else {
        s->carry = mem_new(s->bytes + 64, 1);
        ok = open_desk(s, s->ring_count) && s->carry && ok;
    }
    if (ok) {
        s->vis_x0 = s->width;
        s->vis_x1 = 0;
        for (int x = s->from; x < s->to; ++x) {
            const Footprint c = s->cols[x] = column(x, s->bounds.x0, s->bounds.x1, m.e, s->sx, s->width);
            const int first = c.left ? c.first - 1 : c.first, limit = c.right ? c.limit + 1 : c.limit;
            if (c.area > 0 && first < s->vis_x0) s->vis_x0 = first;
            if (c.area > 0 && limit > s->vis_x1) s->vis_x1 = limit;
        }
        if (s->vis_x1 < s->vis_x0) s->vis_x0 = s->vis_x1 = 0;
        s->vis_y0 = (int)fmin(s->height, fmax(0, floor((bounds.y0 - s->top) / s->sy)));
        s->vis_y1 = (int)fmax(s->vis_y0, fmin(s->height, ceil((bounds.y1 - s->top) / s->sy)));
        if (s->jpeg) ok = jpeg_rows(s, s->data, s->transform, file_pool(file));
        else ok = stream_rows(s, file_pool(file)) && s->row == s->height && !s->used;
        if (ok && s->ring) flush_all(s);
    }
    close_lengthy(s);
    close_desk(s);
    mem_free(s->carry);
    mem_free(s->cols);
    return ok;
}

// Fewer bytes are unpacked as a whole. Then all threads can take part in what follows.
enum { STREAM_BYTES = 8 << 20 };

static bool worth_streaming(File *file, Obj d, size_t w, size_t h)
{
    Payload packing;
    size_t bits;
    if (!natural(get(file, d, "BitsPerComponent"), 16, &bits)) return false;
    if (bits == 8 && stream_open(file, d, &packing)) {
        const bool jpeg = stream_codec(&packing) == BY_DCT;
        stream_close(&packing);
        if (jpeg) return true;
    }
    // Samples of one bit stay packed. Counting them is faster than adding up colours.
    if (bits == 1 && w <= 32768 && h <= 32768 && w * h <= 1u << 29) return false;
    return (double)w * h * components(file, d) * bits > 8. * STREAM_BYTES;
}

// Paints a large upright picture from its rows, if nothing hides or changes it. handled: nobody else can.
static bool stream_picture(File *file, Frame *im, const Placed *op, bool bare, bool *handled)
{
    *handled = false;
    const Obj d = op->draw->resource, key = get(file, d, "Mask");
    const Matrix m = op->ctm;
    const double u = m.a ? m.a : m.b, v = m.a ? m.d : m.c;
    Box window;
    size_t w, h;
    // Both axes must contract by at least two, and the image must be large enough
    // that streaming beats Tier 2's cached decoded planes (small icons belong in Tier 2).
    if (!plain(op->draw->ink) || !axial(m) || !u || !v || !natural(get(file, d, "Width"), 1u << 30, &w) ||
        !natural(get(file, d, "Height"), 1u << 30, &h) || w * h < 1u << 16 || fabs(u) > .5 * w || fabs(v) > .5 * h ||
        picture_clip(op, &window) || (!absent(key) && key.kind != ARRAY) || (!bare && field(d, "SMask").kind) ||
        word(get(file, d, "ImageMask"), "true") || !worth_streaming(file, d, w, h))
        return false;
    Image s;
    const bool open = open_rows(file, d, false, &s), ok = open && read_rows(file, &s, im, m, window);
    *handled = ok || s.hostile || (open && (!s.jpeg || s.flushed_any));
    close_rows(&s);
    return ok;
}

// =========================================================================
// Tier 2: Exact General Image Rasterizer
//   - Axial & 90/270-degree transposed (fast row-coalesced exact box filter)
//   - SMask / explicit ImageMask, filtered with the colour on matching upright grids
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
    bool smooth;               // from the middle of a sample to that of the next one, where samples are larger than pixels
    double sx, sy, left, top;  // for axial: u = (X-left)*sx, v = (Y-top)*sy (swapped if transpose)
    // For general affine: maps device (X, Y) -> normalized (s, tau) in [0, 1]^2
    double ia, ib, ic, id, ie, inf;
    double wide, high;  // a pixel, in parts of the picture
    double abs_det;     // |det(T_tex_to_dev)| = |det(m)|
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
    Whole v = __builtin_convertvector(c * (Four){257, 257, 257, 65535} + .5f, Whole), over = v > 65535;
    return __builtin_convertvector((v & ~over) | (over & 65535), Fine);
}
static inline Four coarse(Fine v, float share)
{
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

// How many pixels a sample needs at least to be smoothed. With fewer it makes no difference.
#define ENLARGED 1.001

// The same for a smoothed picture. A pixel has a mix of the two samples whose middles are around the middle
// of what is covered of it, and all together that part of them.
static inline AxisSpan smooth_span(AxisSpan s, int extent)
{
    const double at = fmax(0, fmin(extent - 1, (s.low + s.high - 1) / 2));
    return s.scale > ENLARGED ? (AxisSpan){at, at + 1, (s.high - s.low) * s.scale} : s;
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

enum { PART = 32 };                    // pixels side by side that are painted at a time
static const float WHOLE = 1 - 1e-6f;  // more of a pixel is all of it

// Colours by a factor, of 65536, and more of them, of 256 for a level.
static void scale_and_add(Byte *restrict q, const uint16_t *restrict times, const uint16_t *restrict more, int n)
{
    for (int k = 0; k < n; ++k) {
        const uint16_t old = (uint16_t)(q[k] << 8), left = (uint16_t)((uint32_t)old * times[k] >> 16);
        q[k] = (Byte)((uint16_t)(left + more[k]) >> 8);
    }
}

// Lay colours on some pixels, and also on those below them in so many rows.
static void lay_part(Byte *q, ptrdiff_t line, const Four *own, int n, int rows, Blend mode)
{
    bool any = false;
    for (int k = 0; k < n; ++k) any |= own[k][3] > 0;
    if (!any) return;
    if (mode != NORMAL && mode != MULTIPLY) {
        for (; rows--; q += line)
            for (int k = 0; k < n; ++k)
                if (own[k][3] > 0) lay_on(q + 3 * k, own[k], mode);
        return;
    }
    // Each pixel takes three numbers. The fourth is overwritten next.
    uint16_t times[3 * PART + 1], more[3 * PART + 1];
    for (int k = 0; k < n; ++k) {
        const float a = own[k][3] > WHOLE ? 1 : own[k][3], half = a < 1 || mode == MULTIPLY ? 129 : 128;
        const Four most = {255 * a, 255 * a, 255 * a, 255 * a};
        const Whole less = own[k] < most;
        const Four add = (Four)(((Whole)own[k] & less) | ((Whole)most & ~less));
        const Four left = mode == MULTIPLY ? 1 - a + add * (1 / 255.f) : (Four){1 - a, 1 - a, 1 - a};
        // A half to round, and one more of 256 for the digits of a product that are cut off
        const Whole factor = __builtin_convertvector(left * 65535 + .5f, Whole),
                    sum = __builtin_convertvector((mode == MULTIPLY ? (Four){0} : add * 256) + half, Whole);
        const Fine two[2] = {__builtin_convertvector(factor, Fine), __builtin_convertvector(sum, Fine)};
        memcpy(times + 3 * k, two, sizeof *two);
        memcpy(more + 3 * k, two + 1, sizeof *two);
    }
    for (; rows--; q += line) scale_and_add(q, times, more, 3 * n);
}

// The columns of samples that each pixel of a row lies on.
typedef struct {
    int first, count;  // those that show at all
    int taps;          // the most that one pixel lies on
    int *from;         // the first one for each pixel,
    float *share;      // as many shares,
    float *cover;      // and all of these together
    int full, end;     // from the first to the last pixel that is covered
} Columns;

static void drop_columns(Columns *c)
{
    mem_free(c->from);
    mem_free(c->share);
    mem_free(c->cover);
}

static bool look_up_columns(Columns *c, int x0, int n, double lo, double hi, double origin, double step, int extent,
                            bool smooth)
{
    int last = 0;
    *c = (Columns){.first = extent, .taps = 1, .end = n};
    for (int x = 0; x < n; ++x) {
        AxisSpan u = axis_span(x0 + x, lo, hi, origin, step, extent);
        if (smooth) u = smooth_span(u, extent);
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
        if (smooth) u = smooth_span(u, extent);
        if (!(u.scale > 0)) continue;  // a pixel beside the picture
        const int from = (int)u.low;
        c->from[x] = from - c->first;
        c->cover[x] = (float)((u.high - u.low) * u.scale);
        for (int i = from; i < u.high; ++i)
            c->share[(size_t)x * (size_t)c->taps + (size_t)(i - from)] =
                (float)((fmin(i + 1, u.high) - fmax(i, u.low)) * u.scale);
    }
    while (c->full < c->end && !(c->cover[c->full] > WHOLE)) ++c->full;
    while (c->full < c->end && !(c->cover[c->end - 1] > WHOLE)) --c->end;
    return true;
}

// Kernel A for samples of 8 and of 16 bits. The rows of samples that a row of
// pixels lies on are added up, each by its share, and then their columns. A
// picture on its side is stood up before. Like all readers it reduces a mask
// by itself, and the colours under it as if it were not there.
typedef struct {
    const RenderJob *job;
    const DecodedImage *img;
    Columns c;
    int top;      // of the rows of samples that there are
    int rows;     // of pixels for a task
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
    const size_t at = (size_t)(r - b->top) * (size_t)img->w + (size_t)(b->c.first + from), n = 3 * (size_t)(to - from);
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

// Some rows of pixels that are alike, how much of each pixel can be seen, and which of them at all.
typedef struct {
    int y, count, from, to;
    float rows;
    const float *clip;
    const Byte *levels;
} Shown;

// With constants for the last two, so that the loop goes away.
static inline __attribute__((always_inline)) void shrink_across(const Shrink *b, const float *sum, const Shown *s,
                                                                bool plain, int taps, int wide)
{
    const RenderJob *j = b->job;
    const float *share = b->c.share + (size_t)s->from * (size_t)b->c.taps;
    const ptrdiff_t across = j->im->w;
    for (int x = s->from; x < s->to; x += PART) {
        const int n = s->to - x < PART ? s->to - x : PART;
        const size_t at = (size_t)s->y * (size_t)across + (size_t)(j->wx0 + x);
        Byte *q = j->im->data ? j->im->data + 3 * at : NULL;
        Four own[PART];
        for (int k = 0; k < n; ++k, share += b->c.taps) {
            const float *p = sum + (size_t)wide * (size_t)b->c.from[x + k];
            Four c = four(p) * share[0];
            for (int t = 1; t < taps; ++t) c += four(p + wide * t) * share[t];
            if (plain) {
                // The byte behind them is overwritten next.
                Quad v = narrow(c + .5001f);
                memcpy(q + 3 * k, &v, k + 1 < n ? 4 : 3);
                continue;
            }
            if (wide == 3) c[3] = b->c.cover[x + k] * s->rows;
            float more = (float)j->ink.alpha;
            if (s->clip) more *= s->clip[x + k];
            else if (s->levels) more *= s->levels[x + k] * (1 / 255.f);
            own[k] = c * more;
        }
        if (plain) continue;
        if (!j->layer) lay_part(q, 3 * across, own, n, s->count, j->ink.mode);
        else
            for (int r = 0; r < s->count; ++r)
                for (int k = 0; k < n; ++k)
                    if (own[k][3] > 0) j->layer[at + (size_t)(across * r + k)] = fine(own[k]);
    }
    if (!plain || s->from >= s->to) return;
    Byte *q = pixel_at(j->im, j->wx0 + s->from, s->y);
    for (int r = 1; r < s->count; ++r) memcpy(q + 3 * across * r, q, 3 * (size_t)(s->to - s->from));
}

static void lay_shrunk(const Shrink *b, const float *sum, Shown s, int from, int to, bool plain)
{
    const int taps = b->c.taps;
    if (from > s.from) s.from = from;
    if (to < s.to) s.to = to;
    if (b->wide == 3 && taps == 2) shrink_across(b, sum, &s, plain, 2, 3);
    else if (b->wide == 3 && taps == 3) shrink_across(b, sum, &s, plain, 3, 3);
    else if (b->wide == 3) shrink_across(b, sum, &s, plain, taps, 3);
    else if (taps == 2) shrink_across(b, sum, &s, false, 2, 4);
    else if (taps == 3) shrink_across(b, sum, &s, false, 3, 4);
    else shrink_across(b, sum, &s, false, taps, 4);
}

static inline bool shown_pixel(const Shrink *b, const Shown *s, int x)
{ return b->c.cover[x] > 0 && (s->clip ? s->clip[x] > 0 : !s->levels || s->levels[x]); }

// The rows of samples that a row of pixels shows. A part of one is like the whole of it.
static AxisSpan row_span(const RenderJob *j, int y, int w, int h)
{
    const bool turn = j->is_transpose;
    const int extent = turn ? w : h;
    AxisSpan v = axis_span(y, j->rect_bounds.y0, j->rect_bounds.y1, turn ? j->left : j->top, turn ? j->sx : j->sy, extent);
    if (j->smooth) v = smooth_span(v, extent);
    const double low = floor(v.low);
    return v.high > v.low && v.high <= low + 1 ? (AxisSpan){low, low + 1, (float)((v.high - v.low) * v.scale)} : v;
}

// How many rows of pixels show the same, from one on, at most so many.
static int rows_alike(const RenderJob *j, int y, int most);

static bool shrink_rows(void *arg, int band, int slot)
{
    const Shrink *b = arg;
    const RenderJob *j = b->job;
    const Columns *c = &b->c;
    float *sum = b->sums + (size_t)slot * b->room;
    const int end = (band + 1) * b->rows < j->bh ? (band + 1) * b->rows : j->bh;
    for (int i = band * b->rows, count; i < end; i += count) {
        count = 1;
        if (j->clip_alpha && !row_any_byte(j->clip_alpha + (size_t)i * (size_t)j->bw, j->bw)) continue;
        const AxisSpan v = row_span(j, j->wy0 + i, j->img->w, j->img->h);
        if (!(v.scale > 0)) continue;
        count = rows_alike(j, j->wy0 + i, end - i);
        Shown s = {.y = j->wy0 + i, .count = count, .to = j->bw, .rows = (float)((v.high - v.low) * v.scale)};
        s.clip = row_alpha(j, i, slot, &s.levels);
        while (s.from < s.to && !shown_pixel(b, &s, s.from)) ++s.from;
        while (s.from < s.to && !shown_pixel(b, &s, s.to - 1)) --s.to;
        if (s.from == s.to) continue;
        const int first = (int)v.low, one = c->from[s.from], other = c->from[s.to - 1];
        const int from = one < other ? one : other, limit = (one > other ? one : other) + c->taps;
        const int to = limit < c->count ? limit : c->count;
        for (int r = first; r < v.high; ++r)
            add_samples(b, sum, r, from, to, (float)((fmin(r + 1, v.high) - fmax(r, v.low)) * v.scale), r == first);
        const bool plain = b->plain && s.rows > WHOLE && c->full < c->end &&
                           (!s.levels || row_all_255(s.levels + s.from, s.to - s.from));
        lay_shrunk(b, sum, s, 0, plain ? c->full : j->bw, false);
        if (!plain) continue;
        lay_shrunk(b, sum, s, c->full, c->end, true);
        lay_shrunk(b, sum, s, c->end, j->bw, false);
    }
    return true;
}

// Rows become columns, in blocks that fit into the cache.
typedef struct {
    const Byte *from;
    Byte *to;
    size_t size, across;  // of a sample, and samples in a row
    int w, h;
} Turn;
enum { TURN = 32 };

static inline __attribute__((always_inline)) void turn_block(const Turn *t, int x0, int y0, size_t size)
{
    const int x1 = x0 + TURN < t->w ? x0 + TURN : t->w, y1 = y0 + TURN < t->h ? y0 + TURN : t->h;
    for (int x = x0; x < x1; ++x) {
        const Byte *p = t->from + ((size_t)y0 * t->across + (size_t)x) * size;
        Byte *q = t->to + ((size_t)x * (size_t)t->h + (size_t)y0) * size;
        for (int y = y0; y < y1; ++y, p += t->across * size, q += size) memcpy(q, p, size);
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

typedef struct {
    int x, y, w, h;
} Part;
static void *turned(Pool *pool, const void *from, size_t size, int across, Part p)
{
    const Byte *first = (const Byte *)from + ((size_t)p.y * (size_t)across + (size_t)p.x) * size;
    Turn t = {first, mem_new((size_t)p.w * (size_t)p.h, size), size, (size_t)across, p.w, p.h};
    if (t.to) parallel(pool, (p.w + TURN - 1) / TURN, turn_rows, &t);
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
    if (turn && !(b.sample = own = turned(pool, sample, 1, w, (Part){0, 0, w, h}))) return false;
    bool ok = look_up_columns(&b.c, 0, s->w, 0, s->w, turn ? m.e + m.c : m.e, turn ? -x : x, b.across, false);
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

// Of a picture on its side only the rows and columns that are asked for are stood up.
static bool stand_up(Pool *pool, Shrink *b, DecodedImage *own)
{
    const RenderJob *j = b->job;
    const DecodedImage *img = j->img;
    int first = img->w, end = 0;
    for (int y = j->wy0; y < j->wy0 + j->bh; ++y) {
        const AxisSpan v = row_span(j, y, img->w, img->h);
        if (!(v.scale > 0)) continue;
        if (v.low < first) first = (int)v.low;
        if (v.high > end) end = (int)ceil(v.high);
    }
    if (first >= end) b->c.count = 0;
    if (b->c.count <= 0) return true;
    const Part p = {first, b->c.first, end - first, b->c.count};
    b->top = first;
    b->c.first = 0;
    own->w = p.h;
    own->h = p.w;
    if (own->rgb8) own->rgb8 = turned(pool, img->rgb8, 3, img->w, p);
    else if (own->rgb) own->rgb = turned(pool, img->rgb, 6, img->w, p);
    if (own->alpha) own->alpha = turned(pool, img->alpha, 2, img->w, p);
    return !img->rgb8 == !own->rgb8 && (own->rgb8 || !img->rgb == !own->rgb) && !img->alpha == !own->alpha;
}

static bool render_shrunk(Pool *pool, const RenderJob *j)
{
    const bool turn = j->is_transpose;
    const double left = turn ? j->top : j->left, step = turn ? j->sy : j->sx;
    DecodedImage own = *j->img;
    // Where a sample has many rows of pixels, those of a task show the same.
    const bool large = fabs(turn ? j->sx : j->sy) < .25;
    Shrink b = {.job = j, .img = &own, .rows = large ? 4 * SHRINK_ROWS : SHRINK_ROWS, .wide = own.alpha || own.stencil ? 4 : 3};
    bool ok = look_up_columns(&b.c, j->wx0, j->bw, j->rect_bounds.x0, j->rect_bounds.x1, left, step,
                              turn ? own.h : own.w, j->smooth);
    if (ok && turn) ok = stand_up(pool, &b, &own);
    if (ok && b.c.count > 0) {
        // The pixels at the end may look beyond the last column.
        b.room = (size_t)(b.c.count + b.c.taps) * (size_t)b.wide + 4;
        size_t slots = (size_t)pool_threads(pool);
        if (b.room * slots > 1 << 24) {
            pool = NULL;
            slots = 1;
        }
        b.sums = mem_zero(b.room * slots, sizeof *b.sums);
        b.plain = b.wide == 3 && !j->extra_alpha && !j->veil && j->ink.alpha == 1 && j->ink.mode == NORMAL && !j->layer;
        ok = b.sums && parallel(pool, (j->bh + b.rows - 1) / b.rows, shrink_rows, &b);
        mem_free(b.sums);
    }
    drop_columns(&b.c);
    if (own.rgb8 != j->img->rgb8) mem_free(own.rgb8);
    if (own.rgb != j->img->rgb) mem_free(own.rgb);
    if (own.alpha != j->img->alpha) mem_free(own.alpha);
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
    AxisSpan v = row_span(&l->job, j->wy0 + row, l->view.w, l->view.h), *last = l->last + slot;
    if (!(v.scale > 0)) memset(out, 0, bw * sizeof *out);
    else if (!(last->scale > 0) || v.low != last->low || v.high != last->high) {
        if (l->view.bits) veil_bits(&l->bits, v, slot, out);
        else veil_samples(l, v, slot, out);
    }
    *last = v;
    if (clip)
        for (size_t x = 0; x < bw; ++x) cut[x] = out[x] * clip[x];
    else if (level)
        for (size_t x = 0; x < bw; ++x) cut[x] = out[x] * (float)level[x] * (1 / 255.f);
    return clip || level ? cut : out;
}

static int rows_alike(const RenderJob *j, int y, int most)
{
    int n = 1;
    if (j->extra_alpha || j->clip_alpha) return n;
    for (const Veil *l = NULL;; l = j->veil) {
        const RenderJob *k = l ? &l->job : j;
        const int w = l ? l->view.w : j->img->w, h = l ? l->view.h : j->img->h;
        const AxisSpan v = row_span(k, y, w, h);
        for (n = 1; n < most; ++n) {
            const AxisSpan u = row_span(k, y + n, w, h);
            if (u.low != v.low || u.high != v.high || u.scale != v.scale) break;
        }
        most = n;
        if (l || !j->veil) return n;
    }
}

// A mask as a stencil.
static DecodedImage view_mask(const DecodedMask *mask)
{
    DecodedImage v = {
        .w = mask->w, .h = mask->h, .stencil = true, .interpolate = mask->interpolate,
        .alpha = mask->alpha, .bits = mask->bits, .stride = mask->stride};
    for (int i = 0; i < 2; ++i) v.two[i][3] = mask->two[i];
    return v;
}

static void veil_close(Veil *l)
{
    if (l->view.bits) bits_close(&l->bits);
    mem_free(l->stretches);
    mem_free(l->parts);
    mem_free(l->sums);
    mem_free(l->rows);
    mem_free(l->last);
}

// The scale of the job is that of the mask.
static bool veil_open(Veil *l, const RenderJob *j, int slots)
{
    *l = (Veil){.job = *j, .view = view_mask(j->mask)};
    l->job.ink = (Ink){.alpha = 1};
    l->job.smooth = l->view.interpolate;
    l->rows = mem_new(2 * (size_t)slots * (size_t)j->bw, sizeof *l->rows);
    l->last = mem_zero((size_t)slots, sizeof *l->last);
    if (!l->rows || !l->last) return false;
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
            if (l->job.smooth) u = smooth_span(u, extent);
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

// A copy of a picture with fewer samples, each the mean of those it stands for. Those that a
// border cuts count for both sides.
typedef struct {
    const DecodedImage *img;
    DecodedImage *to;
    double across, down;  // samples for one
} Reduce;

static inline Four sample_four(const DecodedImage *img, int x, int y)
{
    double c[4];
    fetch_texel(img, (Color){1, 1, 1}, x, y, c, c + 1, c + 2, c + 3);
    return (Four){(float)(c[0] * c[3]), (float)(c[1] * c[3]), (float)(c[2] * c[3]), (float)c[3]};
}

// The sum of the whole samples from x to end in a row
static inline Four samples_sum(const DecodedImage *img, int x, int end, int y)
{
    Four sum = {0};
    if (img->bits) {
        const Byte *row = img->bits + (size_t)y * img->stride;
        int ones = 0, n = end - x;
        for (; x < end; x += 56)
            ones += __builtin_popcountll(samples_at(row, x) & ~UINT64_C(0) << (end - x < 56 ? 64 - (end - x) : 8));
        const Four count = {(float)(n - ones), (float)ones};
        for (int k = 0; k < 2; ++k) {
            const float a = img->two[k][3] / 65535.f, share = count[k] * a / 65535;
            if (img->stencil) sum += count[k] * (Four){a, a, a, a};
            else sum += (Four){share * img->two[k][0], share * img->two[k][1], share * img->two[k][2], count[k] * a};
        }
    } else if (img->rgb8 && !img->alpha) {
        uint32_t c[3] = {0};
        const Byte *p = img->rgb8 + 3 * ((size_t)y * (size_t)img->w + (size_t)x);
        for (int i = x; i < end; ++i, p += 3) {
            c[0] += p[0];
            c[1] += p[1];
            c[2] += p[2];
        }
        sum = (Four){(float)c[0] / 255, (float)c[1] / 255, (float)c[2] / 255, (float)(end - x)};
    } else
        for (; x < end; ++x) sum += sample_four(img, x, y);
    return sum;
}

static bool reduce_job(void *arg, int row, int slot)
{
    (void)slot;
    const Reduce *r = arg;
    const DecodedImage *img = r->img;
    DecodedImage *to = r->to;
    const int w = to->w;
    Four *sum = mem_zero((size_t)w, sizeof *sum);
    if (!sum) return false;
    const double top = row * r->down, bottom = row + 1 < to->h ? top + r->down : img->h;
    for (int y = (int)top; y < bottom; ++y) {
        const float share = (float)(fmin(y + 1, bottom) - fmax(y, top));
        Four rest = {0};
        for (int i = 0, x = 0; i < w; ++i) {
            const double end = i + 1 < w ? (i + 1) * r->across : img->w;
            const int whole = (int)end;
            Four own = rest + samples_sum(img, x, whole, y);
            rest = (Four){0};
            x = whole;
            if (end > whole) {
                const Four cut = sample_four(img, x++, y);
                own += cut * (float)(end - whole);
                rest = cut * (float)(whole + 1 - end);
            }
            sum[i] += own * share;
        }
    }
    const float each = (float)(1 / (r->across * r->down));
    const size_t at = (size_t)row * (size_t)w;
    for (int i = 0; i < w; ++i) {
        const Four v = sum[i] * each;
        if (to->rgb8) {
            for (int c = 0; c < 3; ++c) to->rgb8[3 * (at + (size_t)i) + (size_t)c] = (Byte)(fminf(v[c], 1) * 255 + .5f);
            continue;
        }
        to->alpha[at + (size_t)i] = (uint16_t)(fminf(v[3], 1) * 65535 + .5f);
        for (int c = 0; to->rgb && c < 3; ++c)
            to->rgb[3 * (at + (size_t)i) + (size_t)c] = v[3] > 0 ? (uint16_t)(fminf(v[c] / v[3], 1) * 65535 + .5f) : 0;
    }
    mem_free(sum);
    return true;
}

static bool all_opaque(const DecodedImage *img, const DecodedMask *mask)
{
    return !img->alpha && !img->stencil && !(mask && mask->w) &&
           (!img->bits || (img->two[0][3] == 65535 && img->two[1][3] == 65535));
}

static bool reduced(Pool *pool, const DecodedImage *img, int w, int h, DecodedImage *to)
{
    const size_t count = (size_t)w * (size_t)h;
    *to = (DecodedImage){.w = w, .h = h, .stencil = img->stencil};
    if (all_opaque(img, NULL)) to->rgb8 = mem_new(count, 3);
    else to->alpha = mem_new(count, sizeof *to->alpha);
    if (to->alpha && !img->stencil) to->rgb = mem_new(3 * count, sizeof *to->rgb);
    Reduce r = {img, to, (double)img->w / w, (double)img->h / h};
    if ((to->rgb8 || (to->alpha && (img->stencil || to->rgb))) && parallel(pool, h, reduce_job, &r)) return true;
    decoded_image_free(to);
    return false;
}

// Turned pictures take their time sample by sample. Where there are many on a pixel, a copy does in
// which at least four of them are left each way, once so many samples have been read that it is worth it.
// across and down: samples on a pixel.
static const DecodedImage *copied(Pool *pool, const DecodedImage *img, SmallCopies *copies, double across, double down)
{
    enum { LEFT = 4, WORTH = 1 << 18, MOST = 64 << 20 };
    if (!copies) return img;
    int kx = 1, ky = 1;
    while (across >= 2 * LEFT * kx) kx *= 2;
    while (down >= 2 * LEFT * ky) ky *= 2;
    if (kx * ky < 4) return img;
    const int w = (img->w + kx - 1) / kx, h = (img->h + ky - 1) / ky;
    SmallCopy *first = atomic_load(&copies->first), *c = first;
    while (c && (c->img.w != w || c->img.h != h)) c = c->next;
    if (c) return &c->img;
    const size_t samples = (size_t)img->w * (size_t)img->h;
    if (atomic_fetch_add(&copies->read, samples) + samples < WORTH) return img;
    const size_t bytes = (size_t)w * (size_t)h * (all_opaque(img, NULL) ? 3 : img->stencil ? 2 : 8);
    bool ok = atomic_fetch_add(&copied_bytes, bytes) + bytes <= MOST && (c = mem_new(1, sizeof *c));
    if (!ok || !reduced(pool, img, w, h, &c->img)) {
        atomic_fetch_sub(&copied_bytes, bytes);
        mem_free(c);
        return img;
    }
    c->bytes = bytes;
    c->next = first;
    while (!atomic_compare_exchange_weak(&copies->first, &c->next, c)) {}
    return &c->img;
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

// Kernel D: slanted pictures that are smoothed. A pixel has the mean of a window of samples around the middle of
// what is covered of it. That is as large as the pixel, or as a sample where these are larger and smoothed.
static inline AxisSpan window(double middle, double size, int extent, bool smooth)
{
    size = fmin(extent, smooth ? fmax(1, size) : size);
    const double low = fmax(0, fmin(extent - size, middle * extent - size / 2));
    return (AxisSpan){low, fmin(extent, low + size), 1 / size};
}

// How much of a window sample i takes.
static inline double share(AxisSpan s, int i)
{
    const double low = i > s.low ? i : s.low, high = i + 1 < s.high ? i + 1 : s.high;
    return (high - low) * s.scale;
}

static double mean_opacity(const DecodedMask *m, AxisSpan u, AxisSpan v)
{
    double sum = 0;
    for (int y = (int)v.low; y < v.high; ++y) {
        double row = 0;
        for (int x = (int)u.low; x < u.high; ++x) row += share(u, x) * mask_sample(m, (size_t)x, (size_t)y);
        sum += share(v, y) * row;
    }
    return sum * (1 / 65535.);
}

// The colour is multiplied by the opacity.
static Color mean_color(const DecodedImage *img, Color ink, AxisSpan u, AxisSpan v, double *opacity)
{
    Color sum = {0};
    double all = 0;
    for (int y = (int)v.low; y < v.high; ++y) {
        const double down = share(v, y);
        for (int x = (int)u.low; x < u.high; ++x) {
            double r, g, b, a;
            fetch_texel(img, ink, x, y, &r, &g, &b, &a);
            a *= share(u, x) * down;
            sum.r += a * r;
            sum.g += a * g;
            sum.b += a * b;
            all += a;
        }
    }
    *opacity = all;
    return sum;
}

static void render_smooth_pixel(const RenderJob *j, int y, double py0, double py1, int k, double clip_cov)
{
    Box b = j->rect_bounds;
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
        cov = poly_area(&q) * j->abs_det;
        if (cov <= 0) return;
        sc = tc = 0;
        for (int vi = 0; vi < q.n; ++vi) {
            sc += q.v[vi].x;
            tc += q.v[vi].y;
        }
        sc /= q.n;
        tc /= q.n;
    }

    const DecodedImage *img = j->img;
    const DecodedMask *mask = j->mask;
    double a;
    Color rgb = mean_color(img, j->ink.color, window(sc, j->wide * img->w, img->w, img->interpolate),
                           window(tc, j->high * img->h, img->h, img->interpolate), &a);
    if (mask)
        cov *= mean_opacity(mask, window(sc, j->wide * mask->w, mask->w, mask->interpolate),
                            window(tc, j->high * mask->h, mask->h, mask->interpolate));
    rgb.r *= cov;
    rgb.g *= cov;
    rgb.b *= cov;
    set_down(j, x, y, rgb, a * cov, clip_cov);
}

static bool render_smooth_row(void *arg, int row_idx, int slot)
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
        render_smooth_pixel(j, y, py0, py1, k, clip_cov);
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

// Whether a picture that is wide by high pixels is smoothed one way at least. If it is upright, its single bits
// are unpacked for that.
static bool smoothed(const DecodedImage *img, double wide, double high)
{
    return img->interpolate && (fabs(wide) > ENLARGED * img->w || fabs(high) > ENLARGED * img->h) &&
           (!img->bits || (double)img->w * img->h <= 1 << 25);
}

// The same for a slanted picture or its mask, if a pixel does not take too many samples then.
static bool slant_smoothed(const RenderJob *j)
{
    const DecodedImage view = j->mask ? view_mask(j->mask) : (DecodedImage){0};
    const double taken = (j->wide * j->img->w + 2) * (j->high * j->img->h + 2) + (j->wide * view.w + 2) * (j->high * view.h + 2);
    return (smoothed(j->img, 1 / j->wide, 1 / j->high) || smoothed(&view, 1 / j->wide, 1 / j->high)) &&
           taken * j->bw * j->bh < 1 << 28;
}

// Unpacks what is seen of an upright picture with single bits, and a little around it. That takes the place of the whole.
static bool unpacked(Pool *pool, RenderJob *j, const DecodedImage *img, DecodedImage *own)
{
    enum { AROUND = 2 };
    DecodedImage part = *img;
    for (int k = 0; k < 2; ++k) {
        const bool down = j->is_transpose != k;  // where the rows of the picture go, or its columns
        const double step = k ? j->sy : j->sx, a = ((down ? j->wy0 : j->wx0) - (k ? j->top : j->left)) * step;
        const double b = a + (down ? j->bh : j->bw) * step;
        int *extent = k ? &part.h : &part.w;
        const int first = (int)fmax(0, floor(fmin(a, b)) - AROUND) & (k ? ~0 : ~7);
        const int last = (int)fmin(*extent, ceil(fmax(a, b)) + AROUND);
        if (last <= first) return false;
        *extent = last - first;
        part.bits += k ? (size_t)first * img->stride : (size_t)first / 8;
        *(k ? &j->top : &j->left) += first / step;
    }
    return reduced(pool, &part, part.w, part.h, own);
}

// A picture whose sides are upright, with its mask, which has a scale of its own.
static bool render_upright(Pool *pool, RenderJob *j, Matrix m)
{
    const bool turn = j->is_transpose;
    const double wide = turn ? m.b : m.a, high = turn ? m.c : m.d;
    if (fabs(wide) < 1e-8 || fabs(high) < 1e-8) return false;
    const double left = turn ? m.f : m.e, top = turn ? m.e + m.c : m.f + m.d;
    DecodedImage own = {0}, hole = {0};
    DecodedMask mask = {0};
    Veil veil = {0};
    bool ok = true;
    // On matching grids filter colour times opacity. Otherwise a completely
    // hidden sample can darken its visible neighbour. Borrow the planes for
    // this draw only, since the same image can also be drawn at an angle.
    DecodedImage paired;
    RenderJob together;
    if (j->mask && j->mask->w == j->img->w && j->mask->h == j->img->h &&
        j->mask->interpolate == j->img->interpolate && !j->img->alpha && !j->img->bits && !j->img->stencil) {
        const DecodedImage view = view_mask(j->mask);
        if (view.alpha || (view.bits && reduced(pool, &view, view.w, view.h, &hole))) {
            paired = *j->img;
            paired.alpha = view.alpha ? view.alpha : hole.alpha;
            together = *j;
            together.img = &paired;
            together.mask = NULL;
            j = &together;
        }
    }
    if (j->mask) {
        mask = *j->mask;
        j->mask = &mask;
        j->left = left;
        j->top = top;
        j->sx = mask.w / wide;
        j->sy = -mask.h / high;
        const DecodedImage view = view_mask(&mask);
        mask.interpolate = smoothed(&view, wide, high);
        if (mask.interpolate && mask.bits) {
            ok = unpacked(pool, j, &view, &hole);
            mask = (DecodedMask){.w = hole.w, .h = hole.h, .interpolate = true, .alpha = hole.alpha};
        }
        const int slots = pool_threads(pool);
        ok = ok && veil_open(&veil, j, slots < 1 ? 1 : slots);
        j->veil = &veil;
    }
    j->left = left;
    j->top = top;
    j->sx = j->img->w / wide;
    j->sy = -j->img->h / high;
    j->smooth = smoothed(j->img, wide, high);
    // Single bits cannot be mixed. And of bytes, rows of pixels that show the same are only made once.
    const bool large = fabs(turn ? j->sx : j->sy) <= .25 && fabs(j->sx * j->sy) <= .25;
    if (ok && (j->smooth || large) && j->img->bits) {
        ok = unpacked(pool, j, j->img, &own);
        j->img = &own;
    }
    if (ok) ok = j->img->bits ? render_bits(pool, j) : render_shrunk(pool, j);
    veil_close(&veil);
    decoded_image_free(&own);
    decoded_image_free(&hole);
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
        job.wide = hypot(d2t.a, d2t.c);
        job.high = hypot(d2t.b, d2t.d);
    }

    bool ok = false;
    if (job.is_axial) ok = render_upright(pool, &job, m);
    else if (have_inv && slant_smoothed(&job)) ok = parallel(pool, bh, render_smooth_row, &job);
    else if (have_inv) {
        // How much of the picture a pixel takes each way, at least
        const double area = fabs(determinant(d2t));
        const double across = area / (fabs(d2t.b) + fabs(d2t.d)), down = area / (fabs(d2t.a) + fabs(d2t.c));
        DecodedMask veiled;
        job.img = copied(pool, img, img->copies, across * img->w, down * img->h);
        if (job.mask) {
            const DecodedImage view = view_mask(mask);
            const DecodedImage *few = copied(pool, &view, mask->copies, across * mask->w, down * mask->h);
            veiled = few == &view ? *mask : (DecodedMask){.w = few->w, .h = few->h, .alpha = few->alpha};
            job.mask = &veiled;
        }
        // Work bound for pathological huge rotated reductions
        double scale_x = hypot(d2t.a, d2t.b) * fmax(job.img->w, job.mask ? job.mask->w : 0);
        double scale_y = hypot(d2t.c, d2t.d) * fmax(job.img->h, job.mask ? job.mask->h : 0);
        ok = (scale_x + 2.0) * (scale_y + 2.0) * (double)bw * (double)bh <= 4e9 && render_affine(pool, &job);
    }

    mem_free(extra_alpha);
    mem_free(clip_alpha);
    return ok;
}

static bool render_decoded(File *file, Frame *im, const Placed *op, const DecodedImage *img, const DecodedMask *mask)
{ return render_decoded_ex(file, im, NULL, op, img, mask, true); }

// One axis of a picture that is read into fewer samples than it has.
typedef struct {
    int count;            // how many
    double scale, shift;  // the whole picture lies in them from shift to shift + scale
    double from, till;    // the part of the picture that they show: 0 to 1 is all of it
    double start, end;    // where that is on the page, if the picture is upright
} Axis;

// The most samples to keep of a picture.
enum { MOST_SAMPLES = 32 << 20 };

// The picture goes on the page from a to b, of which the part from low to high is seen. The samples are the
// pixels. Nothing is more exact.
static bool axis_of_pixels(Axis *x, double a, double b, double low, double high)
{
    const double first = floor(fmax(low, fmin(a, b))), last = ceil(fmin(high, fmax(a, b)));
    x->start = a < b ? first : last;
    x->end = a < b ? last : first;
    x->count = (int)(last - first);
    x->scale = fabs(b - a);
    x->shift = a < b ? a - first : last - a;
    x->from = -x->shift / x->scale;
    x->till = (x->count - x->shift) / x->scale;
    return x->count > 0;
}

// The whole picture would have so many samples. Beside those that are seen there are two more for what is
// smoothed.
static bool axis_of_cells(Axis *x, double cells, double from, double till, double a, double b)
{
    const double first = fmax(0, floor(from * cells) - 2), last = fmin(ceil(cells), ceil(till * cells) + 2);
    x->count = (int)(last - first);
    x->scale = cells;
    x->shift = -first;
    x->from = first / cells;
    x->till = last / cells;
    x->start = a + (b - a) * x->from;
    x->end = a + (b - a) * x->till;
    return x->count > 0;
}

// What is seen of a picture, or a little more than that. The whole picture goes from 0 to 1.
static Box seen_part(Matrix m, Box seen)
{
    Matrix back;
    return invert(m, &back) ? intersect(mapped_box(back, seen), (Box){0, 0, 1, 1}) : (Box){0};
}

// Chooses the samples to keep of an upright picture that has w by h.
static bool upright_axes(Matrix m, Box part, Box s, double w, double h, Axis *x, Axis *y)
{
    const bool turned = !m.a;
    const double left = turned ? m.f : m.e, right = left + (turned ? m.b : m.a);
    const double bottom = turned ? m.e : m.f, top = bottom + (turned ? m.c : m.d);
    if (turned) s = (Box){s.y0, s.x0, s.y1, s.x1};
    return (fabs(right - left) <= w ? axis_of_pixels(x, left, right, s.x0, s.x1)
                                    : axis_of_cells(x, w, part.x0, part.x1, left, right)) &&
           (fabs(top - bottom) <= h ? axis_of_pixels(y, top, bottom, s.y0, s.y1)
                                    : axis_of_cells(y, h, 1 - part.y1, 1 - part.y0, top, bottom));
}

// The place of the samples that are kept.
static Matrix place_of(Matrix m, const Axis *x, const Axis *y)
{
    if (!axial(m)) return concat(m, (Matrix){x->till - x->from, 0, 0, y->till - y->from, x->from, 1 - y->till});
    if (m.a) return (Matrix){x->end - x->start, 0, 0, y->start - y->end, x->start, y->end};
    return (Matrix){0, x->end - x->start, y->start - y->end, 0, y->end, x->start};
}

// Whether a slanted picture has too many samples to keep them, or to look at all that may lie in a pixel.
static bool too_many(Matrix m, Box part, Box box, double w, double h)
{
    const double across = w / hypot(m.a, m.b), down = h / hypot(m.c, m.d);
    return w * (part.x1 - part.x0) * h * (part.y1 - part.y0) > MOST_SAMPLES ||
           (across + 2) * (down + 2) * (box.x1 - box.x0) * (box.y1 - box.y0) > 0x1p28;
}

// How many of the samples in a pixel make a cell, if a pixel has at least so many cells.
static double cell_size(double samples, double cells) { return fmax(1, exp2(floor(log2(samples / cells)))); }

// Chooses the cells for a slanted picture that has w by h samples, and how it goes on the pixels of a box. They
// have 1, 2, 4 or more samples across and down, so that none is cut. Where a sample has its own cell, those of
// the other axis can be finer.
static bool slanted_axes(Matrix m, Box part, Box box, double w, double h, Axis *x, Axis *y, Slant *k)
{
    enum { CELLS = 16, FINE = 64, MOST = 1 << 29 };
    const double across = w / hypot(m.a, m.b), down = h / hypot(m.c, m.d);
    const double seen = w * (part.x1 - part.x0) * h * (part.y1 - part.y0);
    double i = cell_size(across, CELLS), j = cell_size(down, CELLS);
    if (j == 1) i = cell_size(across, FINE);
    else if (i == 1) j = cell_size(down, FINE);
    while (seen > i * j * MOST) *(across / i > down / j ? &i : &j) *= 2;
    if (!axis_of_cells(x, w / i, part.x0, part.x1, 0, 1) || !axis_of_cells(y, h / j, 1 - part.y1, 1 - part.y0, 0, 1))
        return false;
    m = concat(place_of(m, x, y), (Matrix){1. / x->count, 0, 0, -1. / y->count, 0, 1});
    m.e -= box.x0;
    m.f -= box.y0;
    k->m = m;
    k->w = (int)(box.x1 - box.x0);
    k->h = (int)(box.y1 - box.y0);
    k->across = x->count;
    // So many lines for a pixel, or fewer if there are very many pixels.
    const double lines = fmin(128, fmax(32, 0x1p24 / ((double)k->w * k->h)));
    k->lines = (int)fmax(1, ceil(lines * fabs(determinant(m)) / hypot(m.a, m.b)));
    return true;
}

// How much of a pixel the unit square takes that m puts on the page. back: the inverse of m.
static double covered(Matrix m, Matrix back, int x, int y)
{
    const Point at = map(back, x + .5, y + .5);
    const double u = (fabs(back.a) + fabs(back.c)) / 2, v = (fabs(back.b) + fabs(back.d)) / 2;
    if (at.x >= u && at.x <= 1 - u && at.y >= v && at.y <= 1 - v) return 1;
    Poly p = {.n = 4}, q;
    for (int i = 0; i < 4; ++i) {
        const Point corner = map(m, i == 1 || i == 2, i > 1);
        p.v[i] = (V2){corner.x - x, corner.y - y};
    }
    poly_clip(&p, &q, 0, 1, 0);
    poly_clip(&q, &p, 0, -1, 1);
    poly_clip(&p, &q, 1, 1, 0);
    poly_clip(&q, &p, 1, -1, 1);
    return poly_area(&p);
}

// The pixels of a slanted picture. Each has the mean of what lies in it.
static bool finish_slant(const Image *s, Matrix m, Byte *rgb, uint16_t *cover)
{
    const Slant *k = s->slant;
    Matrix back;
    if (k->failed || !invert(m, &back)) return false;
    for (int y = 0; y < k->h; ++y)
        for (int x = 0; x < k->w; ++x, rgb += 3, ++cover) {
            const Whole v = k->sum[(size_t)y * (size_t)k->w + (size_t)x];
            if (v[3] <= 0) continue;
            const double area = covered(m, back, x, y);
            for (int c = 0; c < 3; ++c) {
                const int i = s->comps == 3 ? c : 0;
                double mean = (double)v[i] / v[3];
                if (s->custom_decode) mean = s->dec_lo[i] + s->dec_span[i] * mean;
                else if (s->invert[i]) mean = 1 - mean;
                rgb[c] = channel255(255 * mean);
            }
            *cover = (uint16_t)(65535 * (s->has_ckey ? fmin(area, v[3] * 0x1p-30) : area) + .5);
        }
    return true;
}

static void close_slant(Slant *k)
{
    for (Cells *r = k->spare, *next; r; r = next) {
        next = r->next;
        free_cells(r);
    }
    mem_free(k->sum);
    pthread_mutex_destroy(&k->lock);
}

// The part of a vast picture that is seen: its pixels, or its samples if they are larger. A mask or a stencil
// has an opacity in each. place: where that part is.
static bool load_part(File *file, Obj d, bool veil, Matrix m, Box seen, DecodedImage *img, Matrix *place,
                      const Byte *opacity)
{
    Image s;
    Axis x, y;
    Slant slant = {0};
    pthread_mutex_init(&slant.lock, NULL);
    *img = (DecodedImage){0};
    bool ok = open_rows(file, d, veil, &s);
    if (ok && opacity) {
        // Use the colour-key accumulator with weights from 0 to 255 instead of 0 or 1.
        ok = axial(m) && !s.jpeg && !s.has_ckey && desk_rows(&s) <= LENGTHY;
        s.opacity = opacity;
        s.has_ckey = true;
        s.sample_scale /= 255;
    }
    Box part = seen_part(m, seen), box = intersect(seen, mapped_box(m, (Box){0, 0, 1, 1}));
    box = (Box){floor(box.x0), floor(box.y0), ceil(box.x1), ceil(box.y1)};
    const bool slanted = ok && !axial(m) && too_many(m, part, box, s.width, s.height);
    if (!ok) {
    } else if (axial(m)) ok = upright_axes(m, part, seen, s.width, s.height, &x, &y);
    else if (slanted) ok = slanted_axes(m, part, box, s.width, s.height, &x, &y, &slant);
    else ok = axis_of_cells(&x, s.width, part.x0, part.x1, 0, 1) && axis_of_cells(&y, s.height, 1 - part.y1, 1 - part.y0, 0, 1);
    if (ok) {
        Frame im = {.w = x.count, .h = y.count};
        img->w = slanted ? slant.w : x.count;
        img->h = slanted ? slant.h : y.count;
        const size_t count = (size_t)img->w * (size_t)img->h;
        img->rgb8 = im.data = mem_zero(count, 3);
        img->alpha = mem_zero(count, sizeof *img->alpha);
        img->interpolate = !slanted && word(get(file, d, "Interpolate"), "true");
        *place = place_of(m, &x, &y);
        ok = img->rgb8 && img->alpha;
        if (slanted) {
            *place = (Matrix){slant.w, 0, 0, -slant.h, box.x0, box.y1};
            im.data = NULL;
            s.slant = &slant;
            ok = ok && (slant.sum = mem_zero(count, sizeof *slant.sum));
        } else s.cover = img->alpha;
        ok = ok && read_rows(file, &s, &im, (Matrix){x.scale, 0, 0, -y.scale, x.shift, y.shift + y.scale},
                             (Box){0, 0, x.count, y.count});
        if (slanted) {
            m.e -= box.x0;
            m.f -= box.y0;
            ok = ok && finish_slant(&s, m, img->rgb8, img->alpha);
        }
        if (ok && veil) {
            for (size_t i = 0; i < count; ++i) img->alpha[i] = (uint16_t)((img->alpha[i] * img->rgb8[3 * i] + 127u) / 255);
            img->stencil = true;
            mem_free(img->rgb8);
            img->rgb8 = NULL;
        }
    }
    close_slant(&slant);
    close_rows(&s);
    if (!ok) decoded_image_free(img);
    return ok;
}

// Paints a picture without its mask, or the mask, into a layer of its own.
static bool draw_alone(File *file, Obj d, bool veil, Matrix m, int w, int h, Fine *layer)
{
    const Draw draw = {.kind = IMAGE, .resource = d, .ink = {.alpha = 1}};
    Placed op = {&draw, m, IDENTITY, {0, 0, w, h}};
    Frame im = {.w = w, .h = h};
    DecodedImage img = {0};
    DecodedMask mask = {0};
    bool ok = beyond_codec(file, d) ? load_part(file, d, veil, m, op.bounds, &img, &op.ctm, NULL)
              : veil        ? load_mask(file, d, &mask)
                            : load_colors(file, d, &img) && all_opaque(&img, NULL);
    if (ok && mask.w) img = view_mask(&mask);
    if (ok && veil && !img.w) // it hides nothing
        for (size_t i = 0; i < (size_t)w * (size_t)h; ++i) layer[i] = (Fine){0, 0, 0, 65535};
    else ok = ok && render_decoded_ex(file, &im, layer, &op, &img, NULL, true);
    if (mask.w) decoded_mask_free(&mask);
    else decoded_image_free(&img);
    return ok;
}

static Obj mask_of(File *file, Obj d)
{
    const Obj soft = get(file, d, "SMask"), hard = get(file, d, "Mask");
    return absent(soft) && hard.kind == DICT ? hard : soft;
}

// Whether a picture or its mask has too many samples to keep them.
static bool vast(File *file, Obj d) { return beyond_codec(file, d) || beyond_codec(file, mask_of(file, d)); }

// What the page can show of a vast picture. Through another clip it is the same.
typedef struct {
    uint64_t key;
    int w, h;         // of the page
    Matrix m, place;  // of the picture, and of the samples that are kept
    DecodedImage img;
} View;

// A vast picture is first read into fewer samples. view: those that are kept, or where to keep them, or NULL.
static bool reduced_picture(File *file, Frame *im, const Placed *op, View *view)
{
    const Obj d = op->draw->resource, soft = mask_of(file, d);
    const bool stencil = word(get(file, d, "ImageMask"), "true"), masked = !absent(soft);
    Box seen;
    if (!vast(file, d) || picture_clip(op, &seen) < 0) return false;
    const Box page = {0, 0, im->w, im->h};
    seen = intersect(seen, page);
    if (!nonempty(seen_part(op->ctm, seen))) return true;
    Placed part = *op;
    if (view && view->img.w) {
        part.ctm = view->place;
        return render_decoded(file, im, &part, &view->img, NULL);
    }
    if (view) seen = page;
    DecodedImage img = {0};
    bool ok = true;
    Buffer opacity = {0};
    int mw, mh;
    if (!masked) ok = load_part(file, d, stencil, op->ctm, seen, &img, &part.ctm, NULL);
    else if (!stencil && axial(op->ctm) && load_veil(file, d, &opacity, true, &mw, &mh) &&
             load_part(file, d, false, op->ctm, seen, &img, &part.ctm, opacity.data)) {
        discard(&opacity);
    } else {
        discard(&opacity);
        // Each pixel shows the mean of the colours in it through the mean of the mask.
        if (stencil || field(resolve(file, soft), "Matte").kind) return false;
        const Box box = intersect(seen, mapped_box(op->ctm, (Box){0, 0, 1, 1}));
        const int left = (int)floor(box.x0), top = (int)floor(box.y0), w = (int)ceil(box.x1) - left, h = (int)ceil(box.y1) - top;
        const size_t count = (size_t)w * (size_t)h;
        const Matrix m = {op->ctm.a, op->ctm.b, op->ctm.c, op->ctm.d, op->ctm.e - left, op->ctm.f - top};
        Fine *color = mem_zero(count, sizeof *color), *veil = mem_zero(count, sizeof *veil);
        img = (DecodedImage){.w = w, .h = h, .rgb = mem_new(count, 3 * sizeof *img.rgb)};
        img.alpha = mem_new(count, sizeof *img.alpha);
        ok = color && veil && img.rgb && img.alpha && draw_alone(file, d, false, m, w, h, color) &&
             draw_alone(file, soft, true, m, w, h, veil);
        for (size_t i = 0; ok && i < count; ++i) {
            const uint32_t a = color[i][3];
            for (int c = 0; c < 3; ++c) img.rgb[3 * i + (size_t)c] = color[i][c] < a ? (uint16_t)(color[i][c] * 65535u / a) : 65535;
            img.alpha[i] = veil[i][3] < a ? veil[i][3] : (uint16_t)a;
        }
        mem_free(color);
        mem_free(veil);
        part.ctm = (Matrix){w, 0, 0, -h, left, top + h};
    }
    ok = ok && render_decoded(file, im, &part, &img, NULL);
    if (ok && view) {
        view->place = part.ctm;
        view->img = img;
    } else decoded_image_free(&img);
    return ok;
}

// Whether an upright picture or mask may have to be smoothed.
static bool maybe_smoothed(File *file, Obj d, Matrix m)
{
    size_t w, h;
    return !natural(get(file, d, "Width"), 32768, &w) || !natural(get(file, d, "Height"), 32768, &h) ||
           (word(get(file, d, "Interpolate"), "true") &&
            (fabs(m.a) + fabs(m.b) > ENLARGED * w || fabs(m.c) + fabs(m.d) > ENLARGED * h));
}

// Colours and mask of a picture that fills all pixels, or nothing.
static bool veiled_cutout(File *file, const Placed *op, Cutout *s)
{
    const Obj d = resolve(file, op->draw->resource), soft = get(file, d, "SMask");
    const Matrix m = op->ctm;
    Buffer samples = {0};
    int w, h;
    if (!soft.kind || field(d, "Mask").kind || field(d, "SMaskInData").kind || maybe_smoothed(file, d, m) ||
        maybe_smoothed(file, soft, m) || !load_veil(file, d, &samples, false, &w, &h))
        return false;
    Frame im = {.w = s->w, .h = s->h, .data = mem_zero((size_t)s->w * (size_t)s->h, 3)};
    DecodedImage own = {0};
    bool handled = false, ok = im.data && stream_picture(file, &im, op, true, &handled);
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
            ok = im.data && stream_picture(file, &im, op, false, &handled);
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
    const size_t at = (size_t)index * (size_t)s->w;
    const Byte *cover = l->cover ? l->cover + at : NULL, *c = s->rgb ? s->rgb + 3 * at : NULL,
               *veil = s->veil ? s->veil + at : NULL;
    const Fine *v = s->mixed ? s->mixed + at : NULL;
    Byte *q = l->im->data + 3 * ((size_t)(l->y + index) * (size_t)l->im->w + (size_t)(l->x + l->from));
    if (c && l->alpha == 1 && l->mode == NORMAL && !cover) {
        const size_t n = (size_t)(l->to - l->from);
        if (veil) lay_veiled(q, c + 3 * l->from, veil + l->from, n);
        else memcpy(q, c + 3 * l->from, 3 * n);
        return true;
    }
    for (int x = l->from; x < l->to;) {
        Four own[PART];
        int n = 0;
        for (; n < PART && x < l->to; ++n, ++x) {
            float share = l->alpha;
            if (cover) share *= (float)cover[x] * (1 / 255.f);
            if (veil) share *= (float)veil[x] * (1 / 255.f);
            own[n] = v ? coarse(v[x], share) : (Four){(float)c[3 * x], (float)c[3 * x + 1], (float)c[3 * x + 2], 1} * share;
        }
        lay_part(q, 0, own, n, 1, l->mode);
        q += 3 * n;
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
// Large ones have a store of their own, for those that are drawn more than once.
enum { PIC_CACHE_SLOTS = 64, PIC_CACHE_MAX_BYTES = 8u << 20, LARGE_BYTES = 128 << 20, DRAWN = 32 };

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
    // How often the last ones were drawn that are not here
    struct {
        uint64_t key;
        int times;
    } drawn[DRAWN];
    unsigned next;
    View view;  // of the last vast one that was drawn again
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
    decoded_image_free(&pc->view.img);
    pc->view = (View){0};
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
            allow_copies(&pc->entries[i].img, &pc->entries[i].mask);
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

#ifndef EMIPDF_NO_CACHE
static PictureCache *open_store(const File *file, Keepsake *keep)
{
    PictureCache *pc = keep->data;
    if (!pc) {
        pc = mem_zero(1, sizeof *pc);
        if (!pc) return NULL;
        pc->file = file;
        *keep = (Keepsake){pc, drop_picture_cache};
    } else if (pc->file != file) {
        clear_picture_cache(pc);
        memset(pc->drawn, 0, sizeof pc->drawn);
        pc->file = file;
    }
    return pc;
}
#endif

// How often a picture has been drawn that is not kept, or NULL without a store.
static int *times_drawn(const File *file, Keepsake *keep, uint64_t key)
{
#ifdef EMIPDF_NO_CACHE
    (void)file;
    (void)keep;
    (void)key;
    return NULL;
#else
    PictureCache *pc = keep && key ? open_store(file, keep) : NULL;
    if (!pc) return NULL;
    int i = 0;
    while (i < DRAWN && pc->drawn[i].key != key) ++i;
    if (i == DRAWN) {
        i = (int)(pc->next++ % DRAWN);
        pc->drawn[i].key = key;
        pc->drawn[i].times = 0;
    }
    return &pc->drawn[i].times;
#endif
}

static View *open_view(const File *file, Keepsake *keep, uint64_t key, const Frame *im, Matrix m)
{
#ifdef EMIPDF_NO_CACHE
    (void)file;
    (void)keep;
    (void)key;
    (void)im;
    (void)m;
    return NULL;
#else
    enum { MOST = 16 << 20 };  // pixels of the page
    PictureCache *pc = (size_t)im->w * (size_t)im->h <= MOST ? open_store(file, keep) : NULL;
    View *v = pc ? &pc->view : NULL;
    if (v && (v->key != key || v->w != im->w || v->h != im->h || memcmp(&v->m, &m, sizeof m))) {
        decoded_image_free(&v->img);
        *v = (View){.key = key, .w = im->w, .h = im->h, .m = m};
    }
    return v;
#endif
}

static void keep_picture(const File *file, Keepsake *keep, size_t most, uint64_t key, DecodedImage *img,
                         DecodedMask *mask)
{
#ifdef EMIPDF_NO_CACHE
    (void)file;
    (void)keep;
    (void)most;
    (void)key;
    (void)img;
    (void)mask;
#else
    if (!keep || !key) return;
    size_t bytes = decoded_mem_bytes(img, mask);
    if (bytes > most) return;
    PictureCache *pc = open_store(file, keep);
    if (!pc) return;
    while (pc->total_bytes + bytes > most) {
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
    return picture_codec(file, picture) == BY_JPX && natural(get(file, picture, "Width"), 65536, &w) &&
           natural(get(file, picture, "Height"), 65536, &h) && w * h > 1u << 18;
}

// A JPEG picture that can only be a trap: no library shall see it.
static bool hopeless(File *file, Obj d)
{
    size_t w, h;
    Payload s;
    if (!natural(get(file, d, "Width"), 65536, &w) || !natural(get(file, d, "Height"), 65536, &h) ||
        !stream_open(file, d, &s))
        return false;
    const bool so = stream_codec(&s) == BY_DCT && stream_front(file, &s) &&
                    codec_jpeg_unreasonable(s.data, (int)w, (int)h, 3);
    stream_close(&s);
    return so;
}

// Another page is NULL as soon as it has the picture, too.
static bool lay_picture(File *file, Frame *im, Frame **other, const Placed *placed)
{
    Placed whole = *placed, *op = &whole;
    Box seen;
    if (picture_clip(op, &seen) < 0) return false;
    Box page = {0, 0, im->w, im->h};
    if (!nonempty(intersect(seen, page))) return true;
    op->ctm = picture_place(op->ctm, page, op->draw);
    // Inline images: decode via decode_inline_image and render with full Tier 2 pipeline
    if (op->draw->samples) {
        if (op->draw->ink.pattern && op->draw->samples->stencil) return picture_layer(file, im, NULL, op);
        DecodedImage img = {0};
        bool ok = decode_inline_image(file, op->draw->samples, &img) && render_decoded(file, im, op, &img, NULL);
        decoded_image_free(&img);
        return ok;
    }

    Obj d = op->draw->resource;
    // Check document-local zero-copy picture cache BEFORE stream_picture so
    // repeated small icons skip all PDF dictionary parsing on cache hit.
    Keepsake *keep = pool_keepsake(file_pool(file), KEEP_PICTURE);
    uint64_t pkey = picture_key(d);
    const PictureEntry *hit = find_picture(file, keep, pkey);
    Keepsake *large = pool_keepsake(file_pool(file), KEEP_LARGE);
    if (!hit) hit = find_picture(file, large, pkey);
    if (hit) {
        if (op->draw->ink.pattern && hit->img.stencil) return picture_layer(file, im, NULL, op);
        if (render_decoded(file, im, op, &hit->img, &hit->mask)) return true;
    }
    int *times = hit ? NULL : times_drawn(file, large, pkey);
    const bool again = times && ++*times > 1;

    // Stencil ImageMask filled with a Pattern delegates directly without wasting decode work.
    if (op->draw->ink.pattern && word(get(file, d, "ImageMask"), "true")) return picture_layer(file, im, NULL, op);

    // Fast streaming Tier 1 path for large axial reduced RGB8 images (photographs, scans and the like)
    View *view = again && vast(file, d) ? open_view(file, large, pkey, im, op->ctm) : NULL;
    const bool stay = view || (again && picture_codec(file, d) != BY_DCT);
    bool handled = false, stream_ok = !stay && stream_picture(file, im, op, false, &handled);
    if (handled) return stream_ok;

    if (reduced_picture(file, im, op, view)) return true;
    // What comes again in JPEG 2000 is decoded as a whole, once, and kept.
    if (!again && wavelets(file, d) && picture_layer(file, im, *other, op)) {
        *other = NULL;
        return true;
    }

    // General Tier 2 path (all color spaces, depths, filters, masks, clips, rotations, blends)
    DecodedImage img = {0};
    DecodedMask mask = {0};
    bool ok = load_decoded_image_direct(file, d, &img, &mask) && render_decoded(file, im, op, &img, &mask);
    if (ok && again) {
        keep_picture(file, large, LARGE_BYTES, pkey, &img, &mask);
        if (img.w) *times = INT_MIN;  // too large, do not try again
    } else if (ok) keep_picture(file, keep, PIC_CACHE_MAX_BYTES, pkey, &img, &mask);
    decoded_image_free(&img);
    decoded_mask_free(&mask);
    if (ok) return true;
    stream_ok = stay && stream_picture(file, im, op, false, &handled);
    if (handled) return stream_ok;
    if (hopeless(file, d)) return false;
    // Larger pictures, other colour spaces and codecs are up to fallback.c.
    return picture_layer(file, im, NULL, op);
}

bool image_layer(File *file, Frame *im, const Placed *op)
{
    Frame *none = NULL;
    return lay_picture(file, im, &none, op);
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

int image_run(File *file, Frame *im, const Placed *ops, int count, const Box *waiting, int nwaiting)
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
        // The caller checked the first picture against earlier marks. Leave
        // a later picture that may overlap one of them for the same check.
        if (k && nwaiting) {
            const Box area = {wx0 - 1., wy0 - 1., wx1 + 1., wy1 + 1.};
            int j = 0;
            while (j < nwaiting && !nonempty(intersect(area, waiting[j]))) ++j;
            if (j < nwaiting) break;
        }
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
        // Leave large minified uncached photos for stream_picture, and JPX for wavelets().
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
                keep_picture(file, keep, PIC_CACHE_MAX_BYTES, pics[j].key, &pics[j].owned_img, &pics[j].owned_mask);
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
            keep_picture(file, keep, PIC_CACHE_MAX_BYTES, pics[j].key, &pics[j].owned_img, &pics[j].owned_mask);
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
    ok = ok &&
         look_up(&r.x, r.x0, r.w, clip.x0, clip.x1, at.x0, fmin(w, period[0]), period[0], img->w, m.a < 0,
                 img->interpolate && img->w < w) &&
         look_up(&r.y, r.y0, r.h, clip.y0, clip.y1, at.y0, fmin(h, period[1]), period[1], img->h, m.d > 0,
                 img->interpolate && img->h < h) &&
         parallel((size_t)r.w * r.h < 1 << 14 ? NULL : file_pool(file), (r.h + REPEAT_ROWS - 1) / REPEAT_ROWS,
                  repeat_down, &r);
    for (int i = 0; i < 32; ++i) mem_free(r.room[i]);
    mem_free(r.x.first);
    mem_free(r.x.tap);
    mem_free(r.y.first);
    mem_free(r.y.tap);
    if (!hit && own.w) keep_picture(file, keep, PIC_CACHE_MAX_BYTES, key, &own, &mask);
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

static bool image_cached(File *file, Frame *im, const Placed *op, PlaneCache **cache)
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
        return picture_layer(file, im, NULL, op);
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

bool image_papers(File *file, Frame *im, Frame *other, const Placed *op, PlaneCache **cache)
{
    // JPEG 2000 takes long to read.
    if (!op->draw->samples && wavelets(file, op->draw->resource))
        return lay_picture(file, im, &other, op) && (!other || image_layer(file, other, op));
    return image_cached(file, im, op, cache) && image_cached(file, other, op, cache);
}
