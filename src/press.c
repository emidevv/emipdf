// SPDX-License-Identifier: AGPL-3.0-or-later
#include "press.h"
#include "tint.h"
#include "engine.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <string.h>
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#include <immintrin.h>
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#include <arm_neon.h>
#endif

// A table of a profile, lut8Type or lut16Type in ICC.1:2001-04, 6.5.7 and 6.5.8: a curve for each
// value that goes in, a grid whose last one varies fastest, and a curve for each that comes out.
typedef struct {
    const Byte *data;
    size_t grid, out;  // where they begin, in entries
    int inputs, outputs, side;
    int before, after;  // entries of a curve
    bool wide;          // of 16 bits
} Table;

// The node of a colour is worked out when something needs it for the first time. To set up the
// library's colour engine takes longer than most pages do, so only unusual profiles get one.
struct Press {
    const _Atomic uint64_t *node;  // as in press_device, or zero as long as nobody needed it
    Bytes data;                    // the table, or for the engine the whole profile
    Table table;
    double black;  // how light the darkest print is
    Engine engine;
    pthread_mutex_t lock;  // of the engine
    _Atomic uint64_t own[];
};

static unsigned big16(const Byte *p) { return p[0] * 256u + p[1]; }
static uint32_t big32(const Byte *p) { return (uint32_t)big16(p) << 16 | big16(p + 2); }

// ---- Tables ---------------------------------------------------------------

static bool table_open(Table *t, Bytes tag, int inputs, int outputs)
{
    const Byte *p = tag.data;
    if (tag.len < 52 || p[8] != inputs || p[9] != outputs || p[10] < 2) return false;
    bool wide = !memcmp(p, "mft2", 4);
    if (!wide && memcmp(p, "mft1", 4)) return false;
    // The matrix acts on XYZ only.
    for (int i = 0; inputs == 3 && i < 9; ++i)
        if (big32(p + 12 + 4 * i) != (i % 4 ? 0u : 65536u)) return false;
    size_t head = wide ? 52 : 48, room = (tag.len - head) / (wide ? 2 : 1), cells = (size_t)outputs;
    *t = (Table){.data = p + head,
                 .inputs = inputs,
                 .outputs = outputs,
                 .side = p[10],
                 .wide = wide,
                 .before = wide ? (int)big16(p + 48) : 256,
                 .after = wide ? (int)big16(p + 50) : 256};
    if (t->before < 2 || t->before > 4096 || t->after < 2 || t->after > 4096) return false;
    for (int j = 0; j < inputs; ++j) {
        if (cells > room / (size_t)t->side) return false;
        cells *= (size_t)t->side;
    }
    t->grid = (size_t)(inputs * t->before);
    t->out = t->grid + cells;
    return t->out + (size_t)(outputs * t->after) <= room;
}

static inline double entry(const Table *t, size_t i)
{ return t->wide ? big16(t->data + 2 * i) * (1 / 65535.) : t->data[i] * (1 / 255.); }

static double curve(const Table *t, size_t at, int count, double x)
{
    double u = (x > 0 ? x < 1 ? x : 1 : 0) * (count - 1);
    int i = u < count - 1 ? (int)u : count - 2;
    double a = entry(t, at + (size_t)i);
    return a + (u - i) * (entry(t, at + (size_t)i + 1) - a);
}

// Linear along the first of four inks, and in a simplex of the other three.
static void table_value(const Table *t, const double *in, double *out)
{
    double f[4];
    size_t step[4], at = t->grid, stride = (size_t)t->outputs;
    const int n = t->inputs, first = n - 3;
    for (int j = n - 1; j >= 0; --j) {
        double u = curve(t, (size_t)(j * t->before), t->before, in[j]) * (t->side - 1);
        int i = u < t->side - 1 ? (int)u : t->side - 2;
        f[j] = u - i;
        step[j] = stride;
        at += (size_t)i * stride;
        stride *= (size_t)t->side;
    }
    for (int j = first + 1; j < n; ++j)
        for (int k = j; k > first && f[k] > f[k - 1]; --k) {
            double a = f[k];
            f[k] = f[k - 1];
            f[k - 1] = a;
            size_t s = step[k];
            step[k] = step[k - 1];
            step[k - 1] = s;
        }
    for (int c = 0; c < t->outputs; ++c) {
        double sum = 0;
        for (int side = 0; side <= first; ++side) {
            size_t i = at + (size_t)c + (side ? step[0] : 0);
            double weight = !first ? 1 : side ? f[0] : 1 - f[0], last = 1;
            for (int j = first; j < n; ++j) {
                sum += weight * (last - f[j]) * entry(t, i);
                last = f[j];
                i += step[j];
            }
            sum += weight * last * entry(t, i);
        }
        out[c] = curve(t, t->out + (size_t)(c * t->after), t->after, sum);
    }
}

// ---- From inks to the screen ----------------------------------------------

static double cube(double x) { return x > 6. / 29 ? x * x * x : 108. / 841 * (x - 4. / 29); }

// The profile's Lab for a set of inks. Tables of 16 bits write 100 and 255 as 0xff00.
static void inks_lab(const Table *t, const double *ink, double *lab)
{
    double v[3], unit = t->wide ? 65535. / 65280 : 1;
    table_value(t, ink, v);
    lab[0] = 100 * unit * v[0];
    for (int j = 1; j < 3; ++j) lab[j] = 255 * unit * v[j] - 128;
}

// How light the darkest print is: the way from black to inks and back again. This and what
// press_work() does with it is black point compensation after Adobe Systems (2006).
static double darkest(const Table *from_lab, const Table *to_lab)
{
    double zero = from_lab->wide ? 32768 / 65535. : 128 / 255., ink[4], lab[3];
    table_value(from_lab, (double[]){0, zero, zero}, ink);
    inks_lab(to_lab, ink, lab);
    double light = lab[0] > 0 ? lab[0] < 50 ? lab[0] : 50 : 0;
    return cube((light + 16) / 116);
}

static uint16_t screen_value(double x)
{
    x = x > 0 ? x < 1 ? x : 1 : 0;
    return (uint16_t)(65535 * (x <= .0031308 ? 12.92 * x : 1.055 * pow(x, 1 / 2.4) - .055) + .5);
}

static uint64_t press_work(const Press *p, int node)
{
    // From the white of the profiles' connection space, D50, to the primaries of IEC 61966-2-1.
    static const double white[3] = {.9642, 1, .8249}, matrix[3][3] = {{3.1338561, -1.6168667, -.4906146},
                                                                      {-.9787684, 1.9161415, .0334540},
                                                                      {.0719453, -.2289914, 1.4052427}};
    uint16_t part[4], rgb[3];
    double ink[4], lab[3], xyz[3];
    press_inks(node, part);
    for (int j = 0; j < 4; ++j) ink[j] = part[j] / 65535.;
    inks_lab(&p->table, ink, lab);
    double y = (lab[0] + 16) / 116, root[3] = {y + lab[1] / 500, y, y - lab[2] / 200};
    for (int j = 0; j < 3; ++j) xyz[j] = white[j] * (cube(root[j]) - p->black) / (1 - p->black);
    for (int j = 0; j < 3; ++j)
        rgb[j] = screen_value(matrix[j][0] * xyz[0] + matrix[j][1] * xyz[1] + matrix[j][2] * xyz[2]);
    return press_pack(node, rgb);
}

static __attribute__((noinline)) uint64_t press_fill(Press *p, int node)
{
    uint64_t v;
    if (p->engine.transform) {
        pthread_mutex_lock(&p->lock);
        v = engine_node(&p->engine, node);
        pthread_mutex_unlock(&p->lock);
    } else v = press_work(p, node);
    atomic_store_explicit(p->own + node, v, memory_order_relaxed);
    return v;
}

_Static_assert(PRESS_SIDE == 17, "fast indexing assumes PRESS_SIDE == 17");

typedef float Mixture __attribute__((vector_size(16)));

static inline Mixture press_node(Press *p, int i)
{
    typedef uint16_t Quad __attribute__((vector_size(8)));
    uint64_t v = atomic_load_explicit(p->node + i, memory_order_relaxed);
    if (!v) v = press_fill(p, i);
    Quad q;
    memcpy(&q, &v, sizeof q);
    return __builtin_convertvector(q, Mixture);
}

static inline Mixture press_dev_node(int i)
{
    typedef uint16_t Quad __attribute__((vector_size(8)));
    Quad q;
    memcpy(&q, &press_device[i], sizeof q);
    return __builtin_convertvector(q, Mixture);
}

static inline Byte press_clamp_u8(float v) { return v <= 0.0f ? 0 : (v >= 255.0f ? 255 : (Byte)v); }

static inline uint16_t press_clamp_u16(float v) { return v <= 0.0f ? 0 : (v >= 65535.0f ? 65535 : (uint16_t)v); }

// Linear along the first ink, and in a simplex of the others, as in the library's own grids.
// The colour lies at the fractions f after the node.
static inline Mixture press_mix(Press *p, int node, float f[4])
{
    int step[4] = {PRESS_SIDE * PRESS_SIDE * PRESS_SIDE, PRESS_SIDE * PRESS_SIDE, PRESS_SIDE, 1};
    for (int k = 0; k < 3; ++k) {
        int j = 1 + (k & 1);
        if (f[j] < f[j + 1]) {
            float a = f[j];
            f[j] = f[j + 1];
            f[j + 1] = a;
            int s = step[j];
            step[j] = step[j + 1];
            step[j + 1] = s;
        }
    }
    Mixture sum = {0};
    for (int c = 0; c < 2; ++c) {
        float w = c ? f[0] : 1 - f[0];
        if (!(w > 0)) continue;
        int i = node + c * step[0];
        float last = 1;
        for (int j = 1; j < 4; ++j) {
            if (last > f[j]) sum += w * (last - f[j]) * press_node(p, i);
            last = f[j];
            i += step[j];
        }
        if (last > 0) sum += w * last * press_node(p, i);
    }
    return sum;
}

void press_color(Press *p, const double *ink, double *rgb)
{
    float f[4];
    int node = 0;
    for (int j = 0; j < 4; ++j) {
        double x = (ink[j] > 0 ? ink[j] < 1 ? ink[j] : 1 : 0) * (PRESS_SIDE - 1);
        f[j] = (float)(x - (int)x);
        node = node * PRESS_SIDE + (int)x;
    }
    Mixture sum = press_mix(p, node, f);
    for (int j = 0; j < 3; ++j) rgb[j] = sum[j] * (1 / 65535.);
}

void press_row(Press *p, const Byte *ink, uint16_t *rgb, int count)
{
    if (p->node == (const _Atomic uint64_t *)press_device) {
        const float s1f = 1.0f / 255.0f;
        const float s2f = s1f / 255.0f;
        const Mixture half = {0.5f, 0.5f, 0.5f, 0.0f};
        int prev_node = -1, prev_s1 = 0, prev_s2 = 0;
        Mixture c_n00 = {0}, c_d01 = {0}, c_d02 = {0}, c_d03 = {0};
        Mixture c_dn0 = {0}, c_dd1 = {0}, c_dd2 = {0}, c_dd3 = {0};
        uint32_t prev_ink = 0;
        for (int x = 0; x < count; ++x, ink += 4, rgb += 3) {
            uint32_t cur_ink;
            memcpy(&cur_ink, ink, 4);
            if (x && cur_ink == prev_ink) {
                rgb[0] = rgb[-3];
                rgb[1] = rgb[-2];
                rgb[2] = rgb[-1];
                continue;
            }
            prev_ink = cur_ink;
            // Exact for PRESS_SIDE == 17: 16*k = 255*q + u with q in [0,15], u in [0,255].
            int q0 = ink[0] >> 4, u0 = ((ink[0] & 15) << 4) + q0;
            int q1 = ink[1] >> 4, u1 = ((ink[1] & 15) << 4) + q1;
            int q2 = ink[2] >> 4, u2 = ((ink[2] & 15) << 4) + q2;
            int q3 = ink[3] >> 4, u3 = ((ink[3] & 15) << 4) + q3;
            int node = ((q0 * 17 + q1) * 17 + q2) * 17 + q3;
            int s1 = 289, s2 = 17, s3 = 1;
            if (u1 < u2) {
                int t = u1;
                u1 = u2;
                u2 = t;
                t = s1;
                s1 = s2;
                s2 = t;
            }
            if (u2 < u3) {
                int t = u2;
                u2 = u3;
                u3 = t;
                t = s2;
                s2 = s3;
                s3 = t;
            }
            if (u1 < u2) {
                int t = u1;
                u1 = u2;
                u2 = t;
                t = s1;
                s1 = s2;
                s2 = t;
            }
            if (node != prev_node || s1 != prev_s1 || s2 != prev_s2) {
                prev_node = node;
                prev_s1 = s1;
                prev_s2 = s2;
                int i0 = node, i1 = i0 + s1, i2 = i1 + s2, i3 = i2 + s3;
                Mixture n00 = press_dev_node(i0), n01 = press_dev_node(i1);
                Mixture n02 = press_dev_node(i2), n03 = press_dev_node(i3);
                Mixture n10 = press_dev_node(i0 + 4913), n11 = press_dev_node(i1 + 4913);
                Mixture n12 = press_dev_node(i2 + 4913), n13 = press_dev_node(i3 + 4913);
                Mixture d01 = n01 - n00, d02 = n02 - n01, d03 = n03 - n02;
                Mixture d11 = n11 - n10, d12 = n12 - n11, d13 = n13 - n12;
                c_n00 = n00 + half;
                c_d01 = d01 * s1f;
                c_d02 = d02 * s1f;
                c_d03 = d03 * s1f;
                c_dn0 = (n10 - n00) * s1f;
                c_dd1 = (d11 - d01) * s2f;
                c_dd2 = (d12 - d02) * s2f;
                c_dd3 = (d13 - d03) * s2f;
            }
            float f0 = (float)u0, f1 = (float)u1, f2 = (float)u2, f3 = (float)u3;
            Mixture v0 = c_n00 + c_d01 * f1 + c_d02 * f2 + c_d03 * f3;
            Mixture dv = c_dn0 + c_dd1 * f1 + c_dd2 * f2 + c_dd3 * f3;
            Mixture sum = v0 + dv * f0;
            rgb[0] = press_clamp_u16(sum[0]);
            rgb[1] = press_clamp_u16(sum[1]);
            rgb[2] = press_clamp_u16(sum[2]);
        }
        return;
    }
    uint32_t prev_ink = 0;
    for (int x = 0; x < count; ++x, ink += 4, rgb += 3) {
        uint32_t cur_ink;
        memcpy(&cur_ink, ink, 4);
        if (x && cur_ink == prev_ink) {
            rgb[0] = rgb[-3];
            rgb[1] = rgb[-2];
            rgb[2] = rgb[-1];
            continue;
        }
        prev_ink = cur_ink;
        float f[4];
        int node = 0;
        for (int j = 0; j < 4; ++j) {
            int q = ink[j] >> 4, u = ((ink[j] & 15) << 4) + q;
            f[j] = (float)u * (1.f / 255.f);
            node = node * PRESS_SIDE + q;
        }
        Mixture sum = press_mix(p, node, f);
        rgb[0] = press_clamp_u16(sum[0] + 0.5f);
        rgb[1] = press_clamp_u16(sum[1] + 0.5f);
        rgb[2] = press_clamp_u16(sum[2] + 0.5f);
    }
}

#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
// Exact for PRESS_SIDE == 17: 16*k = 255*q + u with q in [0,15], u in [0,255].
// Packs (u << 10) | step so descending sort moves both fraction and stride together.
static inline void press_simplex_idx(uint32_t px, int *i0, int *i1, int *i2, int *i3, int *w0, int *w1, int *w2,
                                     int *w3, int *u0_out)
{
    unsigned c0 = px & 255u, c1 = (px >> 8) & 255u, c2 = (px >> 16) & 255u, c3 = px >> 24;
    int q0 = (int)(c0 >> 4), u0 = (int)(((c0 & 15u) << 4) + (unsigned)q0);
    int q1 = (int)(c1 >> 4), u1 = (int)(((c1 & 15u) << 4) + (unsigned)q1);
    int q2 = (int)(c2 >> 4), u2 = (int)(((c2 & 15u) << 4) + (unsigned)q2);
    int q3 = (int)(c3 >> 4), u3 = (int)(((c3 & 15u) << 4) + (unsigned)q3);
    int node = ((q0 * 17 + q1) * 17 + q2) * 17 + q3;
    int a = (u1 << 10) | 289, b = (u2 << 10) | 17, c = (u3 << 10) | 1;
    int t;
    t = a > b ? a : b;
    b = a > b ? b : a;
    a = t;
    t = b > c ? b : c;
    c = b > c ? c : b;
    b = t;
    t = a > b ? a : b;
    b = a > b ? b : a;
    a = t;
    int s1 = a & 1023, s2 = b & 1023;
    u1 = a >> 10;
    u2 = b >> 10;
    u3 = c >> 10;
    *i0 = node;
    *i1 = node + s1;
    *i2 = node + s1 + s2;
    *i3 = node + 307;
    *w0 = 255 - u1;
    *w1 = u1 - u2;
    *w2 = u2 - u3;
    *w3 = u3;
    *u0_out = u0;
}

static inline uint32_t press_load_ink(const Byte *ink, const Byte decode_lut[4][256], uint32_t xor_mask)
{
    if (!decode_lut) {
        uint32_t px;
        memcpy(&px, ink, 4);
        return px ^ xor_mask;
    }
    return (uint32_t)decode_lut[0][ink[0]] | ((uint32_t)decode_lut[1][ink[1]] << 8) |
           ((uint32_t)decode_lut[2][ink[2]] << 16) | ((uint32_t)decode_lut[3][ink[3]] << 24);
}

static bool press_lut_to_xor(const Byte decode_lut[4][256], uint32_t *mask)
{
    uint32_t m = 0;
    for (int c = 0; c < 4; ++c) {
        Byte b0 = decode_lut[c][0], b255 = decode_lut[c][255];
        Byte xo = (b0 == 0 && b255 == 255) ? 0x00 : (b0 == 255 && b255 == 0) ? 0xFF : 1;
        if (xo == 1) return false;
        for (int k = 1; k < 255; ++k)
            if (decode_lut[c][k] != (Byte)(k ^ xo)) return false;
        m |= (uint32_t)xo << (8 * c);
    }
    *mask = m;
    return true;
}
#endif

#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
static inline void press_dev_u8_one(uint32_t px, Byte *rgb)
{
    int i0, i1, i2, i3, w0, w1, w2, w3, u0;
    press_simplex_idx(px, &i0, &i1, &i2, &i3, &w0, &w1, &w2, &w3, &u0);
    __m128i p0 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[i0]),
                                    _mm_loadl_epi64((const __m128i *)&press_device[i0 + 4913]));
    __m128i p1 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[i1]),
                                    _mm_loadl_epi64((const __m128i *)&press_device[i1 + 4913]));
    __m128i p2 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[i2]),
                                    _mm_loadl_epi64((const __m128i *)&press_device[i2 + 4913]));
    __m128i p3 = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[i3]),
                                    _mm_loadl_epi64((const __m128i *)&press_device[i3 + 4913]));
    __m128i acc = _mm_mulhi_epu16(p0, _mm_set1_epi16((int16_t)(uint16_t)(w0 * 257u)));
    acc = _mm_add_epi16(acc, _mm_mulhi_epu16(p1, _mm_set1_epi16((int16_t)(uint16_t)(w1 * 257u))));
    acc = _mm_add_epi16(acc, _mm_mulhi_epu16(p2, _mm_set1_epi16((int16_t)(uint16_t)(w2 * 257u))));
    acc = _mm_add_epi16(acc, _mm_mulhi_epu16(p3, _mm_set1_epi16((int16_t)(uint16_t)(w3 * 257u))));
    __m128i res =
        _mm_add_epi16(_mm_mulhi_epu16(acc, _mm_set1_epi16((int16_t)(uint16_t)((255 - u0) * 257u))),
                      _mm_mulhi_epu16(_mm_srli_si128(acc, 8), _mm_set1_epi16((int16_t)(uint16_t)(u0 * 257u))));
    res = _mm_srli_epi16(_mm_add_epi16(_mm_sub_epi16(res, _mm_srli_epi16(res, 8)), _mm_set1_epi16(131)), 8);
    uint32_t out = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(res, _mm_setzero_si128()));
    rgb[0] = (Byte)out;
    rgb[1] = (Byte)(out >> 8);
    rgb[2] = (Byte)(out >> 16);
}

static void press_dev_part(const Byte *ink, Byte *rgb, int count, const Byte decode_lut[4][256], uint32_t xor_mask)
{
    const __m128i zero = _mm_setzero_si128();
    const __m128i bias = _mm_set1_epi16(131);
    int x = 0;
    for (; x + 2 <= count; x += 2, ink += 8, rgb += 6) {
        uint32_t pa = press_load_ink(ink, decode_lut, xor_mask);
        uint32_t pb = press_load_ink(ink + 4, decode_lut, xor_mask);
        int ai0, ai1, ai2, ai3, aw0, aw1, aw2, aw3, au0;
        int bi0, bi1, bi2, bi3, bw0, bw1, bw2, bw3, bu0;
        press_simplex_idx(pa, &ai0, &ai1, &ai2, &ai3, &aw0, &aw1, &aw2, &aw3, &au0);
        press_simplex_idx(pb, &bi0, &bi1, &bi2, &bi3, &bw0, &bw1, &bw2, &bw3, &bu0);
        __m256i p0 = _mm256_set_m128i(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[bi0]),
                                                         _mm_loadl_epi64((const __m128i *)&press_device[bi0 + 4913])),
                                      _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[ai0]),
                                                         _mm_loadl_epi64((const __m128i *)&press_device[ai0 + 4913])));
        __m256i p1 = _mm256_set_m128i(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[bi1]),
                                                         _mm_loadl_epi64((const __m128i *)&press_device[bi1 + 4913])),
                                      _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[ai1]),
                                                         _mm_loadl_epi64((const __m128i *)&press_device[ai1 + 4913])));
        __m256i p2 = _mm256_set_m128i(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[bi2]),
                                                         _mm_loadl_epi64((const __m128i *)&press_device[bi2 + 4913])),
                                      _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[ai2]),
                                                         _mm_loadl_epi64((const __m128i *)&press_device[ai2 + 4913])));
        __m256i p3 = _mm256_set_m128i(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[bi3]),
                                                         _mm_loadl_epi64((const __m128i *)&press_device[bi3 + 4913])),
                                      _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)&press_device[ai3]),
                                                         _mm_loadl_epi64((const __m128i *)&press_device[ai3 + 4913])));
        __m256i W0 = _mm256_set_m128i(_mm_set1_epi16((int16_t)(uint16_t)(bw0 * 257u)),
                                      _mm_set1_epi16((int16_t)(uint16_t)(aw0 * 257u)));
        __m256i W1 = _mm256_set_m128i(_mm_set1_epi16((int16_t)(uint16_t)(bw1 * 257u)),
                                      _mm_set1_epi16((int16_t)(uint16_t)(aw1 * 257u)));
        __m256i W2 = _mm256_set_m128i(_mm_set1_epi16((int16_t)(uint16_t)(bw2 * 257u)),
                                      _mm_set1_epi16((int16_t)(uint16_t)(aw2 * 257u)));
        __m256i W3 = _mm256_set_m128i(_mm_set1_epi16((int16_t)(uint16_t)(bw3 * 257u)),
                                      _mm_set1_epi16((int16_t)(uint16_t)(aw3 * 257u)));
        __m256i acc = _mm256_mulhi_epu16(p0, W0);
        acc = _mm256_add_epi16(acc, _mm256_mulhi_epu16(p1, W1));
        acc = _mm256_add_epi16(acc, _mm256_mulhi_epu16(p2, W2));
        acc = _mm256_add_epi16(acc, _mm256_mulhi_epu16(p3, W3));
        __m256i K0 = _mm256_set_m128i(_mm_set1_epi16((int16_t)(uint16_t)((255 - bu0) * 257u)),
                                      _mm_set1_epi16((int16_t)(uint16_t)((255 - au0) * 257u)));
        __m256i K1 = _mm256_set_m128i(_mm_set1_epi16((int16_t)(uint16_t)(bu0 * 257u)),
                                      _mm_set1_epi16((int16_t)(uint16_t)(au0 * 257u)));
        __m256i res2 = _mm256_add_epi16(_mm256_mulhi_epu16(acc, K0), _mm256_mulhi_epu16(_mm256_srli_si256(acc, 8), K1));
        __m128i r = _mm_unpacklo_epi64(_mm256_castsi256_si128(res2), _mm256_extracti128_si256(res2, 1));
        r = _mm_srli_epi16(_mm_add_epi16(_mm_sub_epi16(r, _mm_srli_epi16(r, 8)), bias), 8);
        uint64_t out = (uint64_t)_mm_cvtsi128_si64(_mm_packus_epi16(r, zero));
        rgb[0] = (Byte)out;
        rgb[1] = (Byte)(out >> 8);
        rgb[2] = (Byte)(out >> 16);
        rgb[3] = (Byte)(out >> 32);
        rgb[4] = (Byte)(out >> 40);
        rgb[5] = (Byte)(out >> 48);
    }
    if (x < count) press_dev_u8_one(press_load_ink(ink, decode_lut, xor_mask), rgb);
}
#elif defined(__aarch64__) && !defined(EMIPDF_SCALAR)
static inline uint16x4_t press_dev_neon(int i) { return vreinterpret_u16_u64(vld1_u64(&press_device[i])); }

static void press_dev_part(const Byte *ink, Byte *rgb, int count, const Byte decode_lut[4][256], uint32_t xor_mask)
{
    const uint32x4_t v32768 = vdupq_n_u32(32768);
    for (int x = 0; x < count; ++x, ink += 4, rgb += 3) {
        uint32_t px = press_load_ink(ink, decode_lut, xor_mask);
        int i0, i1, i2, i3, w0, w1, w2, w3, u0;
        press_simplex_idx(px, &i0, &i1, &i2, &i3, &w0, &w1, &w2, &w3, &u0);
        uint32x4_t v0 = vmull_n_u16(press_dev_neon(i0), (uint16_t)w0);
        v0 = vmlal_n_u16(v0, press_dev_neon(i1), (uint16_t)w1);
        v0 = vmlal_n_u16(v0, press_dev_neon(i2), (uint16_t)w2);
        v0 = vmlal_n_u16(v0, press_dev_neon(i3), (uint16_t)w3);
        uint32x4_t v1 = vmull_n_u16(press_dev_neon(i0 + 4913), (uint16_t)w0);
        v1 = vmlal_n_u16(v1, press_dev_neon(i1 + 4913), (uint16_t)w1);
        v1 = vmlal_n_u16(v1, press_dev_neon(i2 + 4913), (uint16_t)w2);
        v1 = vmlal_n_u16(v1, press_dev_neon(i3 + 4913), (uint16_t)w3);
        uint16x4_t a0 = vrshrn_n_u32(v0, 8), a1 = vrshrn_n_u32(v1, 8);
        uint32x4_t s = vmlal_n_u16(vmull_n_u16(a0, (uint16_t)(255 - u0)), a1, (uint16_t)u0);
        s = vshrq_n_u32(vaddq_u32(vaddq_u32(s, vshrq_n_u32(s, 8)), v32768), 16);
        rgb[0] = (Byte)vgetq_lane_u32(s, 0);
        rgb[1] = (Byte)vgetq_lane_u32(s, 1);
        rgb[2] = (Byte)vgetq_lane_u32(s, 2);
    }
}
#endif

#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
static void press_dev_row_u8_simd(const Byte *ink, Byte *rgb, int count, const Byte decode_lut[4][256])
{
    enum { PART = 64 };
    uint32_t xor_mask = 0;
    if (decode_lut && count >= 32 && press_lut_to_xor(decode_lut, &xor_mask)) decode_lut = NULL;
    for (int n; count > 0; count -= n, ink += 4 * n, rgb += 3 * n) {
        n = count < PART ? count : PART;
        // Many pictures have areas of one color.
        const bool flat = !memcmp(ink, ink + 4, 4 * ((size_t)n - 1));
        press_dev_part(ink, rgb, flat ? 1 : n, decode_lut, xor_mask);
        for (int i = 3; flat && i < 3 * n; ++i) rgb[i] = rgb[i - 3];
    }
}
#endif

void press_row_u8(Press *p, const Byte *ink, Byte *rgb, int count, const Byte decode_lut[4][256])
{
    if (p->node == (const _Atomic uint64_t *)press_device) {
#if (defined(__AVX2__) || defined(__aarch64__)) && !defined(EMIPDF_SCALAR)
        press_dev_row_u8_simd(ink, rgb, count, decode_lut);
        return;
#else
        const float s0 = 1.0f / 257.0f;
        const float s1f = s0 / 255.0f;
        const float s2f = s1f / 255.0f;
        const Mixture half = {0.5f, 0.5f, 0.5f, 0.0f};
        int prev_node = -1, prev_s1 = 0, prev_s2 = 0;
        Mixture c_n00 = {0}, c_d01 = {0}, c_d02 = {0}, c_d03 = {0};
        Mixture c_dn0 = {0}, c_dd1 = {0}, c_dd2 = {0}, c_dd3 = {0};
        uint32_t prev_ink = 0;
        for (int x = 0; x < count; ++x, ink += 4, rgb += 3) {
            uint32_t cur_ink;
            memcpy(&cur_ink, ink, 4);
            if (x && cur_ink == prev_ink) {
                rgb[0] = rgb[-3];
                rgb[1] = rgb[-2];
                rgb[2] = rgb[-1];
                continue;
            }
            prev_ink = cur_ink;
            unsigned c0 = decode_lut ? decode_lut[0][ink[0]] : ink[0];
            unsigned c1 = decode_lut ? decode_lut[1][ink[1]] : ink[1];
            unsigned c2 = decode_lut ? decode_lut[2][ink[2]] : ink[2];
            unsigned c3 = decode_lut ? decode_lut[3][ink[3]] : ink[3];
            int q0 = (int)(c0 >> 4), u0 = (int)(((c0 & 15u) << 4) + (unsigned)q0);
            int q1 = (int)(c1 >> 4), u1 = (int)(((c1 & 15u) << 4) + (unsigned)q1);
            int q2 = (int)(c2 >> 4), u2 = (int)(((c2 & 15u) << 4) + (unsigned)q2);
            int q3 = (int)(c3 >> 4), u3 = (int)(((c3 & 15u) << 4) + (unsigned)q3);
            int node = ((q0 * 17 + q1) * 17 + q2) * 17 + q3;
            int s1 = 289, s2 = 17, s3 = 1;
            if (u1 < u2) {
                int t = u1;
                u1 = u2;
                u2 = t;
                t = s1;
                s1 = s2;
                s2 = t;
            }
            if (u2 < u3) {
                int t = u2;
                u2 = u3;
                u3 = t;
                t = s2;
                s2 = s3;
                s3 = t;
            }
            if (u1 < u2) {
                int t = u1;
                u1 = u2;
                u2 = t;
                t = s1;
                s1 = s2;
                s2 = t;
            }
            if (node != prev_node || s1 != prev_s1 || s2 != prev_s2) {
                prev_node = node;
                prev_s1 = s1;
                prev_s2 = s2;
                int i0 = node, i1 = i0 + s1, i2 = i1 + s2, i3 = i2 + s3;
                Mixture n00 = press_dev_node(i0), n01 = press_dev_node(i1);
                Mixture n02 = press_dev_node(i2), n03 = press_dev_node(i3);
                Mixture n10 = press_dev_node(i0 + 4913), n11 = press_dev_node(i1 + 4913);
                Mixture n12 = press_dev_node(i2 + 4913), n13 = press_dev_node(i3 + 4913);
                Mixture d01 = n01 - n00, d02 = n02 - n01, d03 = n03 - n02;
                Mixture d11 = n11 - n10, d12 = n12 - n11, d13 = n13 - n12;
                c_n00 = n00 * s0 + half;
                c_d01 = d01 * s1f;
                c_d02 = d02 * s1f;
                c_d03 = d03 * s1f;
                c_dn0 = (n10 - n00) * s1f;
                c_dd1 = (d11 - d01) * s2f;
                c_dd2 = (d12 - d02) * s2f;
                c_dd3 = (d13 - d03) * s2f;
            }
            float f0 = (float)u0, f1 = (float)u1, f2 = (float)u2, f3 = (float)u3;
            Mixture v0 = c_n00 + c_d01 * f1 + c_d02 * f2 + c_d03 * f3;
            Mixture dv = c_dn0 + c_dd1 * f1 + c_dd2 * f2 + c_dd3 * f3;
            Mixture sum = v0 + dv * f0;
            rgb[0] = press_clamp_u8(sum[0]);
            rgb[1] = press_clamp_u8(sum[1]);
            rgb[2] = press_clamp_u8(sum[2]);
        }
        return;
#endif
    }
    uint32_t prev_ink = 0;
    for (int x = 0; x < count; ++x, ink += 4, rgb += 3) {
        uint32_t cur_ink;
        memcpy(&cur_ink, ink, 4);
        if (x && cur_ink == prev_ink) {
            rgb[0] = rgb[-3];
            rgb[1] = rgb[-2];
            rgb[2] = rgb[-1];
            continue;
        }
        prev_ink = cur_ink;
        float f[4];
        int node = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned c = decode_lut ? decode_lut[j][ink[j]] : ink[j];
            int q = (int)(c >> 4), u = (int)(((c & 15u) << 4) + (unsigned)q);
            f[j] = (float)u * (1.f / 255.f);
            node = node * PRESS_SIDE + q;
        }
        Mixture sum = press_mix(p, node, f);
        rgb[0] = press_clamp_u8(sum[0] * (1.f / 257.f) + 0.5f);
        rgb[1] = press_clamp_u8(sum[1] * (1.f / 257.f) + 0.5f);
        rgb[2] = press_clamp_u8(sum[2] * (1.f / 257.f) + 0.5f);
    }
}

// ---- Profiles -------------------------------------------------------------

enum { LONGEST = 4 << 20, HEAD = 132, ENTRY = 12, MOST_TAGS = 1024 };

// Where the tables end that a conversion to the screen needs, or the head as long as it is not there.
static size_t profile_need(Bytes icc)
{
    if (icc.len < HEAD) return HEAD;
    size_t count = big32(icc.data + 128), need = HEAD + ENTRY * count;
    if (count > MOST_TAGS) return LONGEST;
    for (size_t i = 0; i < count && HEAD + ENTRY * count <= icc.len; ++i) {
        const Byte *t = icc.data + HEAD + ENTRY * i;
        if (memcmp(t, "A2B0", 4) && memcmp(t, "A2B1", 4) && memcmp(t, "B2A0", 4)) continue;
        size_t end = (size_t)big32(t + 4) + big32(t + 8);
        if (end > need) need = end;
    }
    return need < LONGEST ? need : LONGEST;
}

// More than half of a profile can be tables for other purposes. These stay packed.
static bool profile_read(File *file, Obj profile, Buffer *icc)
{
    Payload s;
    bool more = true;
    if (!stream_open(file, profile, &s)) return false;
    if (!stream_flate(&s)) {
        stream_close(&s);
        return decode_front(file, profile, icc, LONGEST);
    }
    const Passage passage = {s.data, true};
    Pieces *p = pieces_open(&passage, 1);
    bool ok = p;
    size_t used = 0, need;
    while (ok && more && (need = profile_need(bytes(icc))) > icc->len)
        ok = pieces_next(p, icc, &used, need - icc->len + 4096, &more);
    pieces_close(p);
    stream_close(&s);
    return ok;
}

static Bytes profile_tag(Bytes icc, const char *key)
{
    size_t count = big32(icc.data + 128);
    for (size_t i = 0; i < count && HEAD + ENTRY * (i + 1) <= icc.len; ++i) {
        const Byte *t = icc.data + HEAD + ENTRY * i;
        size_t at = big32(t + 4), len = big32(t + 8);
        if (!memcmp(t, key, 4)) return at <= icc.len && len <= icc.len - at ? (Bytes){icc.data + at, len} : (Bytes){0};
    }
    return (Bytes){0};
}

// An ordinary printer's profile of version 2. Only its table for the screen has to stay.
static bool printer(Press *p, Bytes icc)
{
    if (icc.len < HEAD || icc.data[8] != 2 || memcmp(icc.data + 12, "prtrCMYKLab ", 12)) return false;
    Bytes back = profile_tag(icc, "B2A0");
    p->data = profile_tag(icc, "A2B1");
    if (!p->data.len) p->data = profile_tag(icc, "A2B0");
    Table from_lab;
    if (!table_open(&p->table, p->data, 4, 3) || !table_open(&from_lab, back, 3, 4)) return false;
    p->black = darkest(&from_lab, &p->table);
    return true;
}

// Like the draft, whose data belong to somebody else.
static Press *press_new(const Press *draft)
{
    Press *p = mem_zero(1, sizeof *p + PRESS_NODES * sizeof *p->own);
    Byte *copy = p ? mem_new(draft->data.len, 1) : NULL;
    if (copy) {
        memcpy(copy, draft->data.data, draft->data.len);
        p->node = p->own;
        p->data = (Bytes){copy, draft->data.len};
        p->table = draft->table;
        p->black = draft->black;
        if (p->table.data) p->table.data = copy + (draft->table.data - draft->data.data);
        if (p->table.data || (!pthread_mutex_init(&p->lock, NULL) &&
                              engine_open(&p->engine, p->data, (Bytes){press_screen, press_screen_size})))
            return p;
    }
    mem_free(copy);
    mem_free(p);
    return NULL;
}

// The same profile is often in a file more than once. One that finds no room gets its colours
// from the library, and these are not quite the same: there is room for more than a file needs.
static Press *press_load(File *file, Obj profile)
{
    enum { KEPT = 64 };
    static Press *kept[KEPT];
    static int count;
    Buffer icc = {0};
    Press draft = {0}, *p = NULL;
    if (!profile_read(file, profile, &icc) || !printer(&draft, bytes(&icc))) {
        discard(&icc);
        bool ok = decode_front(file, profile, &icc, LONGEST) && icc.len >= HEAD && !memcmp(icc.data + 16, "CMYK", 4);
        draft = (Press){.data = ok ? bytes(&icc) : (Bytes){0}};
    }
    for (int i = 0; i < count && !p; ++i)
        if (kept[i]->data.len == draft.data.len && kept[i]->black == draft.black &&
            !memcmp(kept[i]->data.data, draft.data.data, draft.data.len))
            p = kept[i];
    if (!p && draft.data.len && count < KEPT && (p = press_new(&draft))) kept[count++] = p;
    discard(&icc);
    return p;
}

Press *press_open(File *file, Obj profile)
{
    static Press device = {.node = (const _Atomic uint64_t *)press_device}, none;
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    if (!profile.kind) {
        void **inks = file ? file_inks(file) : NULL;
        if (inks && !*inks) {
            // As in the library, the first output intent counts.
            Obj first = resolve(file, item(get(file, catalog(file), "OutputIntents"), 0));
            Obj own = get(file, first, "DestOutputProfile");
            Press *p = get(file, own, "N").num == 4 ? press_open(file, own) : NULL;
            *inks = p ? p : &device;
        }
        return inks ? *inks : &device;
    }
    pthread_mutex_lock(&lock);
    Press *p = file_profile(file, profile, NULL);
    if (!p) {
        p = press_load(file, profile);
        file_profile(file, profile, p ? p : &none);
    }
    pthread_mutex_unlock(&lock);
    return p == &none ? NULL : p;
}

// For gradient.c, which tests link without this file.
__attribute__((constructor)) static void install(void)
{
    ink_open = press_open;
    ink_color = press_color;
}
