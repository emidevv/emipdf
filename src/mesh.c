// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Meshes (types 4 to 7), and the painters for shadings of every type.
// gradient.c turns values into colours, shade.c knows types 1 to 3 and the
// area that clips leave of a pixel.
//
// The last section defines four public functions of MuPDF, among them
// fz_paint_shade and pdf_load_shading, and the linker takes them instead of the
// archive's. So shadings look the same on the pages that MuPDF draws. It works
// with the static archives of the Makefile only. A build with a shared
// libmupdf.so still links, but there MuPDF keeps its own shadings.
#include "mesh.h"
#include "blend.h"
#include "func.h"
#include "shade.h"
#include "region.h"
#include "flate.h"
#include <stdio.h>
#include <pthread.h>
#include <string.h>

// Positions count in samples, 8 by 8 in a pixel, whose centres have whole
// coordinates. Colours are sums over the samples of a pixel. No edge of a
// triangle is blended by itself, so that shared edges cannot make cracks.
enum {
    TILE = 8,
    AA = 8,
    WIDE = 32,
    PATCH = 4,
    KNOTS = 25,
    SPAN = 7,
    MAX_LAYERS = 32,
    MAX_SHEETS = 6,
    MAX_COVERS = 64,
    MAX_VERTICES = 1 << 26,
    MAX_CELLS = 1 << 24,
    MAX_BINS = 1 << 25,
    CARRIED = 4
};

// ---- Vectors ------------------------------------------------------------

typedef float V4 __attribute__((vector_size(16)));
typedef float V8 __attribute__((vector_size(32)));
typedef double D4 __attribute__((vector_size(32)));
typedef int32_t I4 __attribute__((vector_size(16)));
typedef int32_t I8 __attribute__((vector_size(32)));
typedef int64_t L4 __attribute__((vector_size(32)));
typedef uint64_t U4 __attribute__((vector_size(32)));
typedef uint16_t H4 __attribute__((vector_size(8)));
typedef uint16_t H16 __attribute__((vector_size(32)));
typedef uint8_t B4 __attribute__((vector_size(4)));
typedef uint8_t B8 __attribute__((vector_size(8)));
typedef uint8_t B16 __attribute__((vector_size(16)));
typedef uint8_t B32 __attribute__((vector_size(32)));

// Lane by lane. C has no ?: for vectors, and compilers miss the pattern.
#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#include <immintrin.h>
static inline V4 low_of(V4 a, V4 b) { return (V4)_mm_min_ps((__m128)a, (__m128)b); }
static inline V4 high_of(V4 a, V4 b) { return (V4)_mm_max_ps((__m128)a, (__m128)b); }
static inline V8 low8(V8 a, V8 b) { return (V8)_mm256_min_ps((__m256)a, (__m256)b); }
static inline V8 high8(V8 a, V8 b) { return (V8)_mm256_max_ps((__m256)a, (__m256)b); }
static inline V8 ceiling(V8 v) { return (V8)_mm256_ceil_ps((__m256)v); }
#else
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
#include <arm_neon.h>
static inline V4 low_of(V4 a, V4 b) { return (V4)vminq_f32((float32x4_t)a, (float32x4_t)b); }
static inline V4 high_of(V4 a, V4 b) { return (V4)vmaxq_f32((float32x4_t)a, (float32x4_t)b); }
static inline V4 ceiling4(V4 v) { return (V4)vrndpq_f32((float32x4_t)v); }
#else
static inline V4 pick(I4 m, V4 a, V4 b) { return (V4)(((I4)a & m) | ((I4)b & ~m)); }
static inline V4 low_of(V4 a, V4 b) { return pick(a < b, a, b); }
static inline V4 high_of(V4 a, V4 b) { return pick(a > b, a, b); }
static inline V4 ceiling4(V4 v) { return (V4){ceilf(v[0]), ceilf(v[1]), ceilf(v[2]), ceilf(v[3])}; }
#endif
#define HALVES(name)                                              \
    V4 name##0 = __builtin_shufflevector(name, name, 0, 1, 2, 3), \
       name##1 = __builtin_shufflevector(name, name, 4, 5, 6, 7)
#define JOINED(a, b) __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7)
static inline V8 low8(V8 a, V8 b)
{
    HALVES(a);
    HALVES(b);
    return JOINED(low_of(a0, b0), low_of(a1, b1));
}
static inline V8 high8(V8 a, V8 b)
{
    HALVES(a);
    HALVES(b);
    return JOINED(high_of(a0, b0), high_of(a1, b1));
}
static inline V8 ceiling(V8 v)
{
    HALVES(v);
    return JOINED(ceiling4(v0), ceiling4(v1));
}
#undef HALVES
#undef JOINED
#endif
static inline V8 between(V8 v, float lo, float hi) { return low8(high8(v, (V8){0} + lo), (V8){0} + hi); }
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
// Round upward directly to sample columns, saturating negative x at
// zero. A tile contains only 256 columns, so all eight rows fit.
static inline int16x8_t sample_columns(V8 x)
{
    V4 l = __builtin_shufflevector(x, x, 0, 1, 2, 3);
    V4 r = __builtin_shufflevector(x, x, 4, 5, 6, 7);
    uint16x8_t v = vqmovn_high_u32(vqmovn_u32(vcvtpq_u32_f32(l)), vcvtpq_u32_f32(r));
    return vreinterpretq_s16_u16(vminq_u16(v, vdupq_n_u16(WIDE * AA)));
}

static inline uint8x8_t right_samples(int16x8_t columns, int16x8_t origin)
{
    // Shifts of eight or more produce zero. Saturate before narrowing
    // to keep distant columns on the correct side of the pixel.
    int8x8_t n = vqmovn_s16(vsubq_s16(columns, origin));
    return vshl_u8(vdup_n_u8(255), vmax_s8(n, vdup_n_s8(0)));
}
#else
static inline float lowest(V8 v)
{
    V4 a = low_of(__builtin_shufflevector(v, v, 0, 1, 2, 3), __builtin_shufflevector(v, v, 4, 5, 6, 7));
    a = low_of(a, __builtin_shufflevector(a, a, 2, 3, 0, 1));
    return low_of(a, __builtin_shufflevector(a, a, 1, 0, 3, 2))[0];
}
static inline float highest(V8 v)
{
    V4 a = high_of(__builtin_shufflevector(v, v, 0, 1, 2, 3), __builtin_shufflevector(v, v, 4, 5, 6, 7));
    a = high_of(a, __builtin_shufflevector(a, a, 2, 3, 0, 1));
    return high_of(a, __builtin_shufflevector(a, a, 1, 0, 3, 2))[0];
}
static inline I8 eighth(I8 v)  // limited to 0..8
{
    v &= v > 0;
    I8 in = v < 8;
    return (v & in) | (8 & ~in);
}
#endif

static inline float least(float a, float b) { return a < b ? a : b; }
static inline float most_of(float a, float b) { return a > b ? a : b; }

static inline float unit(float v) { return v > 0 ? v < 1 ? v : 1 : 0; }

// ---- Meshes -------------------------------------------------------------
//
// Types 4 to 7 become vertices and swatches of a few cells each, which have at
// most 25 vertices: 4 by 4 of a lattice, or of the lattice that a curved patch
// is cut into, 11 in a row of a zigzag of triangles or of a lattice that is no
// wider, or up to 8 triangles around one point. If all vertices
// of a swatch lie in one plane of colours, as they mostly do where cells are
// small, its outline is filled in one go.

typedef struct {
    int16_t x0, y0, x1, y1;
} Area;  // pixels, the last ones included
typedef struct {
    float x, y;
    uint16_t c[4];
} Node;  // in samples from the corner of the window
typedef struct {
    int node, down;      // the first vertex, and the way to the next row of cells
    int band;            // equal for the swatches of the same rows of one lattice
    Byte right, nx, ny;  // the way to the next vertex in a row, and cells
    int cut;             // the number of a box that hides the rest of the mesh, or 0
} Swatch;                // with right = 0 `down` is the centre of nx triangles

// A curve that can be integrated fast.
typedef struct {
    double sum[4], color[4], slope[4];
} Strand;

// What may touch each tile, with the pixels that it may touch there.
typedef struct {
    int index;
    Byte x0, y0, x1, y1;
} Entry;
typedef struct {
    int count, tx, ty;
    Area *area;  // of each swatch on the page, only until they are sorted
    Area all;    // of all of them
    int *first;  // entry of each tile
    Entry *list;
} Spread;

typedef struct {
    Matrix ctm;
    int x0, y0, w, h;  // the window, in pixels of the page
    Node *nodes;
    int node_count, node_room;
    Swatch *swatches;
    int swatch_room;
    Box *cuts;  // pixels of the page
    int cut_count, cut_room;
    Spread spread;
    V4 lo, k;                           // from the 16 bits of a vertex to what it carries
    enum { PLAIN, CURVED, BENT } kind;  // RGB, the input of a function, or colorants
    Tint tint;
    Curve curve;
    Strand *strand;
    float steep;  // the most that the curve changes
    Arena arena;
} Mesh;

// ---- What a tile shows of a mesh ----------------------------------------
//
// Painting goes from the last triangle to the first, so that each of them only
// has to fill the samples that are still open. What is hidden costs a look at
// the pixels of its box. What is seen of a mesh in a pixel becomes a few parts,
// each a set of samples with the sum of their colours.

typedef struct {
    V4 sum;
    uint64_t mask;
    int next;
} Part;  // sum[3] counts the samples
typedef struct {
    int left;             // pixels with open samples
    uint32_t full[WIDE];  // a bit for each of the others
    uint64_t open[WIDE * WIDE + 8];
    Part part[WIDE * WIDE];
    Part *more;
    int used, room;
    struct {
        int at;
        uint64_t open;
    } rim[4 * WIDE];                      // pixels that the edge of a cut crosses
    uint32_t hidden[WIDE], inside[WIDE];  // and what was full before
    int rims;
    const Mesh *mesh;  // it turns what it carries into colours, or NULL
    bool single;       // nobody asks which samples have which colour
    bool failed;
} Cover;

#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
// Let the common plain-colour case inline into the span loops without
// reserving the stack and registers of the colour function evaluator.
__attribute__((noinline))
#endif
static V4 mesh_color(const Mesh *g, V4 v, V4 gx, V4 gy, uint64_t mask, V4 lo, V4 hi, bool *failed);

// Only the pixels of a box count, from the corner of the tile on.
static void cover_start(Cover *t, int x0, int y0, int x1, int y1)
{
    t->left = t->used = 0;
    t->failed = false;
    if (x0 < 0) x0 = 0;
    if (x1 > WIDE) x1 = WIDE;
    for (int y = 0; y < WIDE; ++y) {
        uint32_t in = y >= y0 && y < y1 && x0 < x1 ? (UINT32_MAX << x0) & (UINT32_MAX >> (WIDE - x1)) : 0;
        t->full[y] = ~in;
        t->left += __builtin_popcount(in);
        for (int x = 0; x < WIDE; ++x) t->open[y * WIDE + x] = in >> x & 1 ? UINT64_MAX : 0;
    }
    for (int i = 0; i < WIDE * WIDE; ++i) t->part[i] = (Part){.next = -1};
}

static void add_part(Cover *t, int at, uint64_t todo, V4 sum, float n)
{
    t->open[at] ^= todo;
    if (!t->open[at]) {
        t->full[at / WIDE] |= UINT32_C(1) << (at % WIDE);
        --t->left;
    }
    Part *p = t->part + at;
    int which = -1;  // of the others
    if (!p->mask) {
        *p = (Part){sum, todo, -1};
        return;
    }
    if (t->single) {
        p->sum += sum;
        p->mask |= todo;
        return;
    }
    for (;;) {
        // Neighbours on one sheet hardly differ. Their mean stands for both.
        V4 d = sum * p->sum[3] - p->sum * n, most = (V4){0} + p->sum[3] * n * (6 / 255.f);
        I4 far = (d > most) | (-d > most);
        if (!(far[0] | far[1] | far[2])) {
            p->sum += sum;
            p->mask |= todo;
            return;
        }
        if (p->next < 0) break;
        which = p->next;
        p = t->more + which;
    }
    if (t->used == t->room) {
        int room = t->room ? 2 * t->room : 1024;
        Part *v = mem_resize(t->more, (size_t)room, sizeof *v);
        if (!v) {
            t->failed = true;
            return;
        }
        t->more = v;
        t->room = room;
        if (which >= 0) p = v + which;
    }
    p->next = t->used;
    t->more[t->used++] = (Part){sum, todo, -1};
}

// The samples of a pixel to the left of an edge, or above it. Their number is
// the area there, to a 64th. Those of one line are taken evenly spread.
static uint64_t samples_before(double at, bool above)
{
    static const Byte some[8] = {0, 0x01, 0x11, 0x15, 0x55, 0x57, 0x77, 0x7f};
    const uint64_t each = UINT64_C(0x0101010101010101);
    if (!(at > 0)) return 0;
    int n = at < 1 ? (int)(64 * at + .5) : 64, whole = n / 8;
    if (n == 64) return UINT64_MAX;
    uint64_t part = some[n % 8], full = (UINT64_C(1) << whole) - 1;
    if (above) return ((UINT64_C(1) << (8 * whole)) - 1) | part << (8 * whole);
    part = (part * UINT64_C(0x0002040810204081)) & each;  // from a row to a column
    return full * each | part << whole;
}

// Leave open only what a box shows, and undo that. The tile starts at x0, y0.
static void cut_begin(Cover *t, Box b, int x0, int y0)
{
    uint64_t column[WIDE], line[WIDE];
    uint32_t in = 0, edge = 0;
    for (int i = 0; i < WIDE; ++i) {
        column[i] = samples_before(b.x1 - x0 - i, false) & ~samples_before(b.x0 - x0 - i, false);
        line[i] = samples_before(b.y1 - y0 - i, true) & ~samples_before(b.y0 - y0 - i, true);
        in |= (uint32_t)(column[i] != 0) << i;
        edge |= (uint32_t)(column[i] && ~column[i]) << i;
    }
    t->rims = 0;
    for (int y = 0; y < WIDE; ++y) {
        t->hidden[y] = t->full[y];
        t->inside[y] = line[y] ? in : 0;
        t->full[y] |= ~t->inside[y];
        for (uint32_t todo = ~t->full[y] & (~line[y] ? in : edge); todo; todo &= todo - 1) {
            int x = __builtin_ctz(todo), at = y * WIDE + x;
            t->rim[t->rims].at = at;
            t->rim[t->rims++].open = t->open[at];
            t->open[at] &= column[x] & line[y];
            if (!t->open[at]) t->full[y] |= UINT32_C(1) << x;
        }
    }
}

static void cut_end(Cover *t, Box b, int x0, int y0)
{
    for (int y = 0; y < WIDE; ++y) t->full[y] = (t->full[y] & t->inside[y]) | (t->hidden[y] & ~t->inside[y]);
    for (int i = 0; i < t->rims; ++i) {
        int at = t->rim[i].at, x = at % WIDE, y = at / WIDE;
        uint64_t shown = samples_before(b.x1 - x0 - x, false) & ~samples_before(b.x0 - x0 - x, false) &
                         samples_before(b.y1 - y0 - y, true) & ~samples_before(b.y0 - y0 - y, true);
        t->open[at] |= t->rim[i].open & ~shown;
        if (t->open[at]) t->full[y] &= ~(UINT32_C(1) << x);
        else t->full[y] |= UINT32_C(1) << x;
    }
    t->left = 0;
    for (int y = 0; y < WIDE; ++y) t->left += __builtin_popcount(~t->full[y]);
}

typedef struct {
    V4 at, gx, gy;
} Slope;  // colour at the corner of the tile, and by sample

// Give the samples b of a pixel to a plane of colours between lo and hi.
static inline void fill_pixel(Cover *t, const Slope *s, V4 lo, V4 hi, int x, int y, uint64_t b)
{
    // The sum over the samples, from the sums of their places.
    float n = 64, dx = 224, dy = 224;
    if (~b) {
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
        // A byte holds a sample row. Its population gives both the
        // count and the y moment. Sum the x positions by half-row.
        // Both moments are at most 8*(0+1+...+7) = 224.
        const uint8x8_t row = {0, 1, 2, 3, 4, 5, 6, 7};
        const uint8x16_t low = {0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6};
        const uint8x16_t high = {0, 4, 5, 9, 6, 10, 11, 15, 7, 11, 12, 16, 13, 17, 18, 22};
        uint8x8_t bits = vcreate_u8(b), count = vcnt_u8(bits);
        uint8x8_t left = vqtbl1_u8(low, vand_u8(bits, vdup_n_u8(15)));
        uint8x8_t right = vqtbl1_u8(high, vshr_n_u8(bits, 4));
        n = (float)vaddv_u8(count);
        dx = (float)vaddv_u8(vadd_u8(left, right));
        dy = (float)vaddv_u8(vmul_u8(count, row));
#else
        n = (float)__builtin_popcountll(b);
        dx = (float)(__builtin_popcountll(b & UINT64_C(0xaaaaaaaaaaaaaaaa)) +
                     2 * __builtin_popcountll(b & UINT64_C(0xcccccccccccccccc)) +
                     4 * __builtin_popcountll(b & UINT64_C(0xf0f0f0f0f0f0f0f0)));
        dy = (float)(__builtin_popcountll(b & UINT64_C(0xff00ff00ff00ff00)) +
                     2 * __builtin_popcountll(b & UINT64_C(0xffff0000ffff0000)) +
                     4 * __builtin_popcountll(b & UINT64_C(0xffffffff00000000)));
#endif
    }
    V4 sum = s->at * n + s->gx * (n * (float)(x * AA) + dx) + s->gy * (n * (float)(y * AA) + dy);
    if (t->mesh) sum = mesh_color(t->mesh, sum / n, s->gx, s->gy, b, lo, hi, &t->failed) * n;
    else sum = low_of(high_of(sum, lo * n), hi * n);
    add_part(t, y * WIDE + x, b, sum, n);
}

// Toggle the samples to the right of a side in every row that it crosses. All
// numbers count from the corner of the tile, so that two cells get the same
// samples from the side they share. The window has 63 columns that count.
static inline void toggle(U4 *rows, int top, int bottom, int left, const float *a, const float *b)
{
    if (a[1] > b[1]) {
        const float *t = a;
        a = b;
        b = t;
    }
    float lo = ceilf(a[1]), hi = ceilf(b[1]);
    int from = lo > (float)top ? (int)lo : top, to = hi < (float)bottom ? (int)hi : bottom;
    if (from >= to) return;
    float k = (b[0] - a[0]) / (b[1] - a[1]);
    const I8 step = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int y = from & ~7; y < to; y += 8) {
        I8 r = step + y;
        V8 x = a[0] + (__builtin_convertvector(r, V8) - a[1]) * k - (float)left;
        I8 n = __builtin_convertvector(ceiling(between(x, 0, 63)), I8);
        I8 in = (r >= from) & (r < to);
        L4 n0 = __builtin_convertvector(__builtin_shufflevector(n, n, 0, 1, 2, 3), L4);
        L4 n1 = __builtin_convertvector(__builtin_shufflevector(n, n, 4, 5, 6, 7), L4);
        L4 in0 = __builtin_convertvector(__builtin_shufflevector(in, in, 0, 1, 2, 3), L4);
        L4 in1 = __builtin_convertvector(__builtin_shufflevector(in, in, 4, 5, 6, 7), L4);
        U4 ones = ~(U4){0}, *q = rows + (y - top) / 4;
        q[0] ^= (ones << (U4)n0) & (U4)in0;
        q[1] ^= (ones << (U4)n1) & (U4)in1;
    }
}

// From eight rows of samples to the 8 by 8 samples of each of eight pixels.
static inline void per_pixel(const U4 *rows, uint64_t *out)
{
    U4 v[2];
    for (int i = 0; i < 2; ++i) {
        B32 b = (B32)rows[i];
        b = __builtin_shufflevector(b, b, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 16, 24, 17, 25, 18, 26,
                                    19, 27, 20, 28, 21, 29, 22, 30, 23, 31);
        U4 u = (U4)b;
        b = (B32)__builtin_shufflevector(u, u, 0, 2, 1, 3);
        v[i] = (U4)__builtin_shufflevector(b, b, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 16, 17, 24, 25,
                                           18, 19, 26, 27, 20, 21, 28, 29, 22, 23, 30, 31);
    }
    I8 p = (I8)v[0], q = (I8)v[1];
    U4 a = (U4)__builtin_shufflevector(p, q, 0, 8, 1, 9, 4, 12, 5, 13);
    U4 b = (U4)__builtin_shufflevector(p, q, 2, 10, 3, 11, 6, 14, 7, 15);
    U4 lo = __builtin_shufflevector(a, b, 0, 1, 4, 5), hi = __builtin_shufflevector(a, b, 2, 3, 6, 7);
    memcpy(out, &lo, sizeof lo);
    memcpy(out + 4, &hi, sizeof hi);
}

// Is there an open pixel in the samples of a box?
static inline bool wanted(const Cover *t, float x0, float y0, float x1, float y1)
{
    const float side = WIDE * AA;
    if (!(x1 > 0 && y1 > 0 && x0 < side && y0 < side)) return false;
    int l = x0 > 0 ? (int)x0 / AA : 0, r = x1 < side ? (int)x1 / AA : WIDE - 1;
    int u = y0 > 0 ? (int)y0 / AA : 0, d = y1 < side ? (int)y1 / AA : WIDE - 1;
    uint32_t want = (UINT32_C(0xffffffff) << l) & (UINT32_C(0xffffffff) >> (WIDE - 1 - r)), open = 0;
    for (int y = u; y <= d; ++y) open |= want & ~t->full[y];
    return open != 0;
}

// Fill an outline where the tile is open, with colours from lo to hi.
static void fill_outline(Cover *t, const float (*p)[2], int corners, const Slope *s, V4 lo, V4 hi)
{
    float x0 = p[0][0], x1 = x0, y0 = p[0][1], y1 = y0;
    for (int i = 1; i < corners; ++i) {
        x0 = least(x0, p[i][0]);
        x1 = most_of(x1, p[i][0]);
        y0 = least(y0, p[i][1]);
        y1 = most_of(y1, p[i][1]);
    }
    const float side = WIDE * AA;
    if (!(x1 > 0 && y1 > 0 && x0 < side && y0 < side)) return;
    int sx0 = x0 > 0 ? (int)ceilf(x0) : 0, sx1 = x1 < side ? (int)ceilf(x1) : WIDE * AA;
    int sy0 = y0 > 0 ? (int)ceilf(y0) : 0, sy1 = y1 < side ? (int)ceilf(y1) : WIDE * AA;
    if (sx0 >= sx1 || sy0 >= sy1) return;
    int px0 = sx0 / AA, px1 = (sx1 - 1) / AA, py0 = sy0 / AA, py1 = (sy1 - 1) / AA;
    uint32_t want = (UINT32_C(0xffffffff) << px0) & (UINT32_C(0xffffffff) >> (WIDE - 1 - px1));
    while (py0 <= py1 && !(want & ~t->full[py0])) ++py0;
    while (py0 <= py1 && !(want & ~t->full[py1])) --py1;
    if (py0 > py1) return;
    U4 rows[2 * WIDE];
    for (int left = px0; left <= px1; left += SPAN) {
        int wide = px1 - left + 1 < SPAN ? px1 - left + 1 : SPAN;
        for (int i = 0; i < 2 * (py1 - py0 + 1); ++i) rows[i] = (U4){0};
        for (int i = 0; i < corners; ++i) {
            const float *a = p[i], *b = p[i + 1 < corners ? i + 1 : 0];
            if (least(a[0], b[0]) < (float)(left * AA + AA * SPAN))
                toggle(rows, py0 * AA, (py1 + 1) * AA, left * AA, a, b);
        }
        for (int y = py0; y <= py1; ++y)
            if (want & ~t->full[y]) {
                uint64_t todo[8];
                const uint64_t *open = t->open + y * WIDE + left;
                per_pixel(rows + 2 * (y - py0), todo);
                for (int i = 0; i < wide; ++i)
                    if ((todo[i] &= open[i]) && !(t->full[y] >> (left + i) & 1))
                        fill_pixel(t, s, lo, hi, left + i, y, todo[i]);
            }
    }
}

// The same for a convex outline, which has one stretch of samples in a row.
static void fill_convex(Cover *t, const float (*p)[2], int corners, const Slope *s, V4 lo, V4 hi)
{
    float x0 = p[0][0], x1 = x0, y0 = p[0][1], y1 = y0;
    for (int i = 1; i < corners; ++i) {
        x0 = least(x0, p[i][0]);
        x1 = most_of(x1, p[i][0]);
        y0 = least(y0, p[i][1]);
        y1 = most_of(y1, p[i][1]);
    }
    const float side = WIDE * AA, far = 1e9f;
    if (!(x1 > 0 && y1 > 0 && x0 < side && y0 < side)) return;
    int sy0 = y0 > 0 ? (int)ceilf(y0) : 0, sy1 = y1 < side ? (int)ceilf(y1) : WIDE * AA;
    if (sy0 >= sy1) return;
    int px0 = x0 > 0 ? (int)x0 / AA : 0, px1 = x1 < side ? (int)x1 / AA : WIDE - 1;
    uint32_t want = (UINT32_MAX << px0) & (UINT32_MAX >> (WIDE - 1 - px1));
    float a[4][3];  // the upper end of each side, and its slope
    V8 end[4];
    for (int i = 0; i < corners; ++i) {
        const float *u = p[i], *v = p[i + 1 < corners ? i + 1 : 0];
        if (u[1] > v[1]) {
            const float *w = u;
            u = v;
            v = w;
        }
        a[i][0] = u[0];
        a[i][1] = u[1];
        a[i][2] = v[1] > u[1] ? (v[0] - u[0]) / (v[1] - u[1]) : 0;
        end[i] = (V8){0} + v[1];
    }
    for (int y = sy0 / AA; y <= (sy1 - 1) / AA; ++y) {
        uint32_t todo = want & ~t->full[y];
        if (!todo) continue;
        const I8 step = {0, 1, 2, 3, 4, 5, 6, 7};
        V8 row = __builtin_convertvector(step + y * AA, V8), left = (V8){0} + far, right = (V8){0} - far;
        for (int i = 0; i < corners; ++i) {
            I8 in = (row >= a[i][1]) & (row < end[i]);
            V8 x = a[i][0] + (row - a[i][1]) * a[i][2];
            left = low8(left, (V8)(((I8)x & in) | ((I8)((V8){0} + far) & ~in)));
            right = high8(right, (V8)(((I8)x & in) | ((I8)((V8){0} - far) & ~in)));
        }
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
        int16x8_t l = sample_columns(left), r = sample_columns(right);
        int from = vminvq_s16(l), to = vmaxvq_s16(r);
#else
        left = ceiling(between(left, 0, side));
        right = ceiling(between(right, 0, side));
        int from = (int)lowest(left), to = (int)highest(right);
#endif
        if (from >= to) continue;
        todo &= (UINT32_MAX << (from / AA)) & (UINT32_MAX >> (WIDE - 1 - (to - 1) / AA));
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
        int full0 = (vmaxvq_s16(l) + AA - 1) / AA, full1 = vminvq_s16(r) / AA;
#else
        int full0 = ((int)highest(left) + AA - 1) / AA, full1 = (int)lowest(right) / AA;
        I8 l = __builtin_convertvector(left, I8), r = __builtin_convertvector(right, I8);
#endif
        for (; todo; todo &= todo - 1) {
            int x = __builtin_ctz(todo);
            uint64_t b = UINT64_MAX;
            if (x < full0 || x >= full1) {
                // Of each row the samples from l on, without those from r on.
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
                int16x8_t origin = vdupq_n_s16((int16_t)(x * AA));
                uint8x8_t bytes = vbic_u8(right_samples(l, origin), right_samples(r, origin));
#else
                const I8 ones = (I8){0} - 1;
                B8 bytes = __builtin_convertvector((ones << eighth(l - x * AA)) & ~(ones << eighth(r - x * AA)), B8);
#endif
                memcpy(&b, &bytes, sizeof b);
            }
            if (b &= t->open[y * WIDE + x]) fill_pixel(t, s, lo, hi, x, y, b);
        }
    }
}

static inline float cross(const float *o, const float *a, const float *b)
{ return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); }

// The affine colours with differences cu, cv along two directions u, v.
static inline Slope slope(const float *o, V4 c, float ux, float uy, float vx, float vy, V4 cu, V4 cv)
{
    float det = ux * vy - uy * vx, k = fabsf(det) > 1e-6f ? 1 / det : 0;
    Slope s;
    s.gx = cu * (vy * k) - cv * (uy * k);
    s.gy = cv * (ux * k) - cu * (vx * k);
    s.at = c - s.gx * o[0] - s.gy * o[1];
    return s;
}

static void fill_triangle(Cover *t, const float *p, const float *q, const float *r, V4 a, V4 b, V4 c)
{
    float v[3][2] = {{p[0], p[1]}, {q[0], q[1]}, {r[0], r[1]}};
    if (!wanted(t, least(least(p[0], q[0]), r[0]), least(least(p[1], q[1]), r[1]), most_of(most_of(p[0], q[0]), r[0]),
                most_of(most_of(p[1], q[1]), r[1])))
        return;
    Slope s = slope(p, a, q[0] - p[0], q[1] - p[1], r[0] - p[0], r[1] - p[1], b - a, c - a);
    fill_convex(t, (const float (*)[2])v, 3, &s, low_of(low_of(a, b), c), high_of(high_of(a, b), c));
}

// Can one plane stand for values that are off by so much from it? For plain
// colours the limit is given. The input of a function may be off if that moves
// the colours by less than half a sample.
static inline bool flat_enough(const Cover *t, const Slope *s, V4 off, float limit)
{
    if (t->mesh && t->mesh->kind == CURVED)
        return off[0] <= .4f * (fabsf(s->gx[0]) + fabsf(s->gy[0])) || off[0] * t->mesh->steep < .8f / 255;
    return off[0] < limit && off[1] < limit && off[2] < limit && (!t->mesh || off[3] < limit);
}

// A cell between two rows: a, b above and c, d below. The triangle b c d
// comes after a b c. If they turn the same way and one plane has the colours
// of all four corners, more or less where it is smaller than a pixel, the
// cell is filled in one go.
static void paint_cell(Cover *t, const float *a, const float *b, const float *c, const float *d, V4 ca, V4 cb, V4 cc,
                       V4 cd)
{
    if (!wanted(t, least(least(a[0], b[0]), least(c[0], d[0])), least(least(a[1], b[1]), least(c[1], d[1])),
                most_of(most_of(a[0], b[0]), most_of(c[0], d[0])), most_of(most_of(a[1], b[1]), most_of(c[1], d[1]))))
        return;
    float turn = cross(a, b, c), other = cross(d, c, b);
    if (turn * other >= 0) {
        float o[2] = {(a[0] + b[0] + c[0] + d[0]) * .25f, (a[1] + b[1] + c[1] + d[1]) * .25f};
        float ux = (b[0] - a[0] + d[0] - c[0]) * .5f, uy = (b[1] - a[1] + d[1] - c[1]) * .5f;
        float vx = (c[0] - a[0] + d[0] - b[0]) * .5f, vy = (c[1] - a[1] + d[1] - b[1]) * .5f;
        Slope s =
            slope(o, (ca + cb + cc + cd) * .25f, ux, uy, vx, vy, (cb - ca + cd - cc) * .5f, (cc - ca + cd - cb) * .5f);
        V4 off = s.gx * (a[0] - b[0] - c[0] + d[0]) + s.gy * (a[1] - b[1] - c[1] + d[1]) - (ca - cb - cc + cd);
        float area = fabsf(ux * vy - uy * vx);
        if (flat_enough(t, &s, high_of(off, -off), area > AA * AA ? 6 / 255.f : 24 / 255.f)) {
            float v[4][2] = {{a[0], a[1]}, {b[0], b[1]}, {d[0], d[1]}, {c[0], c[1]}};
            V4 lo = low_of(low_of(ca, cb), low_of(cc, cd)), hi = high_of(high_of(ca, cb), high_of(cc, cd));
            // The corners b and c can still be dents.
            float left = cross(b, d, a), right = cross(c, a, d);
            if (left * turn >= 0 && right * turn >= 0 && left * other >= 0 && right * other >= 0)
                fill_convex(t, (const float (*)[2])v, 4, &s, lo, hi);
            else fill_outline(t, (const float (*)[2])v, 4, &s, lo, hi);
            return;
        }
    }
    fill_triangle(t, b, c, d, cb, cc, cd);
    fill_triangle(t, a, b, c, ca, cb, cc);
}

typedef struct {
    int column, nx, ny;  // first cell, and cells
    bool fan;            // the first point is the centre, the others follow
    bool crossed;        // others in its band may cover it, or it covers them
    int index, turns;    // which ways its cells turn, as two bits
    float x0, y0, x1, y1;
    float p[KNOTS][2];  // row by row, nx+1 of them in each
    V4 c[KNOTS];
} Patch;

// Paint `wide` by `deep` cells that all turn the same way in one go: what their
// outline contains, if all rows run in about one direction, so that each lies
// beside the one before, and if one plane has the colours of all knots, to
// little more than what rounding to 8 bits does to them.
static bool paint_block(Cover *t, const Patch *q, int x, int y, int wide, int deep)
{
    const int row = q->nx + 1, first = y * row + x, last = first + deep * row;
    const float *a = q->p[first], *b = q->p[first + wide], *c = q->p[last], *d = q->p[last + wide];
    const V4 *top = q->c + first, *low = q->c + last;
    float ux = (b[0] - a[0] + d[0] - c[0]) * .5f, uy = (b[1] - a[1] + d[1] - c[1]) * .5f;
    float vx = (c[0] - a[0] + d[0] - b[0]) * .5f, vy = (c[1] - a[1] + d[1] - b[1]) * .5f;
    float o[2] = {(a[0] + b[0] + c[0] + d[0]) * .25f, (a[1] + b[1] + c[1] + d[1]) * .25f};
    V4 ca = top[0], cb = top[wide], cc = low[0], cd = low[wide], lo = ca, hi = ca, off = {0};
    Slope s =
        slope(o, (ca + cb + cc + cd) * .25f, ux, uy, vx, vy, (cb - ca + cd - cc) * .5f, (cc - ca + cd - cb) * .5f);
    bool along = true;
    for (int j = first; j <= last; j += row)
        for (int i = 0; i <= wide; ++i) {
            const float *k = q->p[j + i];
            V4 v = q->c[j + i], e = s.at + s.gx * k[0] + s.gy * k[1] - v;
            off = high_of(off, high_of(e, -e));
            lo = low_of(lo, v);
            hi = high_of(hi, v);
            along = along && (i == wide || (k[2] - k[0]) * ux + (k[3] - k[1]) * uy > 0);
        }
    if (!along || !flat_enough(t, &s, off, .8f / 255)) return false;
    float v[KNOTS][2];
    int n = 0;
    for (int i = 0; i < wide; ++i, ++n) memcpy(v[n], q->p[first + i], sizeof v[n]);
    for (int i = 0; i < deep; ++i, ++n) memcpy(v[n], q->p[first + i * row + wide], sizeof v[n]);
    for (int i = wide; i > 0; --i, ++n) memcpy(v[n], q->p[last + i], sizeof v[n]);
    for (int i = deep; i > 0; --i, ++n) memcpy(v[n], q->p[first + i * row], sizeof v[n]);
    fill_outline(t, (const float (*)[2])v, n, &s, lo, hi);
    return true;
}

// The same for any cells: halve them until this works, or few are left.
static void paint_cells(Cover *t, const Patch *q, int x, int y, int wide, int deep)
{
    if (wide * deep > 1 && paint_block(t, q, x, y, wide, deep)) return;
    if (wide > 2 || deep > 2) {
        int a = wide >= deep ? wide / 2 : 0, b = a ? 0 : deep / 2;
        paint_cells(t, q, x + a, y + b, wide - a, deep - b);
        paint_cells(t, q, x, y, a ? a : wide, b ? b : deep);
        return;
    }
    for (int j = y + deep - 1; j >= y; --j)
        for (int i = x + wide - 1; i >= x; --i) {
            int k = j * (q->nx + 1) + i, m = k + q->nx + 1;
            paint_cell(t, q->p[k], q->p[k + 1], q->p[m], q->p[m + 1], q->c[k], q->c[k + 1], q->c[m], q->c[m + 1]);
        }
}

// Cells of several pixels gain nothing from being painted together.
static void paint_patch(Cover *t, const Patch *q)
{
    float size = fabsf(cross(q->p[0], q->p[q->nx], q->p[q->ny * (q->nx + 1)]));
    if (size > (float)(q->nx * q->ny) * (6 * AA * AA))
        for (int j = q->ny - 1; j >= 0; --j)
            for (int i = q->nx - 1; i >= 0; --i) paint_cells(t, q, i, j, 1, 1);
    else paint_cells(t, q, 0, 0, q->nx, q->ny);
}

// Triangles around one point, the last one on top. If they all turn the same
// way, by less than half a circle, and lie in one plane of colours, they are
// one outline.
static void paint_fan(Cover *t, const Patch *q)
{
    const float (*p)[2] = q->p;
    const V4 *c = q->c;
    int n = q->nx;
    if (n > 2) {
        float x0 = p[0][0], x1 = x0, y0 = p[0][1], y1 = y0, turn = cross(p[0], p[1], p[2]);
        Slope s = slope(p[0], c[0], p[1][0] - p[0][0], p[1][1] - p[0][1], p[n + 1][0] - p[0][0], p[n + 1][1] - p[0][1],
                        c[1] - c[0], c[n + 1] - c[0]);
        V4 lo = c[0], hi = lo, off = {0};
        bool simple = true;
        for (int i = 1; i <= n + 1; ++i) {
            x0 = least(x0, p[i][0]);
            x1 = most_of(x1, p[i][0]);
            y0 = least(y0, p[i][1]);
            y1 = most_of(y1, p[i][1]);
            V4 e = s.at + s.gx * p[i][0] + s.gy * p[i][1] - c[i];
            off = high_of(off, high_of(e, -e));
            lo = low_of(lo, c[i]);
            hi = high_of(hi, c[i]);
            simple = simple &&
                     (i == 1 || (cross(p[0], p[1], p[i]) * turn > 0 && cross(p[0], p[i - 1], p[i]) * turn > 0));
        }
        if (!wanted(t, x0, y0, x1, y1)) return;
        if (simple && flat_enough(t, &s, off, .8f / 255)) {
            fill_outline(t, p, n + 2, &s, lo, hi);
            return;
        }
    }
    for (int i = n; i > 0; --i) fill_triangle(t, p[0], p[i], p[i + 1], c[0], c[i], c[i + 1]);
}

// ---- Colours of a mesh ---------------------------------------------------

// The colour of a curve at s from 0 to 1, or its integral up to there.
static inline D4 curve_at(const Mesh *g, double s, bool integral)
{
    const Curve *c = &g->curve;
    int k = (int)(s * c->buckets), i = c->bucket[k], last = c->bucket[k < c->buckets ? k + 1 : k];
    while (i < last) {
        int mid = (i + last + 1) / 2;
        if (c->at[mid] <= s) i = mid;
        else last = mid - 1;
    }
    const Strand *p = g->strand + i;
    double x = s - c->at[i];
    D4 sum, color, slope;
    memcpy(&color, p->color, sizeof color);
    memcpy(&slope, p->slope, sizeof slope);
    if (!integral) return color + x * slope;
    memcpy(&sum, p->sum, sizeof sum);
    return sum + x * (color + (.5 * x) * slope);
}

// The mean colour of samples whose values have the mean v and change by gx and
// gy from one to the next, between lo and hi.
static V4 mesh_color(const Mesh *g, V4 v, V4 gx, V4 gy, uint64_t b, V4 lo, V4 hi, bool *failed)
{
    if (g->kind == CURVED) {
        double m = v[0] > 0 ? v[0] < 1 ? v[0] : 1 : 0;
        // Where colours hardly change, the one in the middle will do.
        if (AA / 2 * (fabsf(gx[0]) + fabsf(gy[0])) * g->steep < 4.f / 255) {
            D4 c = curve_at(g, m, false);
            return (V4){(float)c[0], (float)c[1], (float)c[2], 1};
        }
        // The places have a certain variance. The values are taken as evenly
        // spread in an interval with the variance that this gives them.
        float xx = 5.25f, yy = 5.25f, xy = 0;
        if (~b) {
            const uint64_t x1 = b & UINT64_C(0xaaaaaaaaaaaaaaaa), x2 = b & UINT64_C(0xcccccccccccccccc),
                           x4 = b & UINT64_C(0xf0f0f0f0f0f0f0f0), y1 = b & UINT64_C(0xff00ff00ff00ff00),
                           y2 = b & UINT64_C(0xffff0000ffff0000), y4 = b & UINT64_C(0xffffffff00000000);
#define BITS(x) __builtin_popcountll(x)
            float n = 1 / (float)BITS(b);
            float mx = (float)(BITS(x1) + 2 * BITS(x2) + 4 * BITS(x4)) * n,
                  my = (float)(BITS(y1) + 2 * BITS(y2) + 4 * BITS(y4)) * n;
            xx = (float)(BITS(x1) + 4 * BITS(x2) + 16 * BITS(x4) + 4 * BITS(x1 & x2) + 8 * BITS(x1 & x4) +
                         16 * BITS(x2 & x4)) *
                     n -
                 mx * mx;
            yy = (float)(BITS(y1) + 4 * BITS(y2) + 16 * BITS(y4) + 4 * BITS(y1 & y2) + 8 * BITS(y1 & y4) +
                         16 * BITS(y2 & y4)) *
                     n -
                 my * my;
            xy = (float)(BITS(x1 & y1) + 2 * (BITS(x1 & y2) + BITS(x2 & y1)) +
                         4 * (BITS(x1 & y4) + BITS(x2 & y2) + BITS(x4 & y1)) + 8 * (BITS(x2 & y4) + BITS(x4 & y2)) +
                         16 * BITS(x4 & y4)) *
                     n -
                 mx * my;
#undef BITS
        }
        float spread = 3 * (gx[0] * gx[0] * xx + gy[0] * gy[0] * yy + 2 * gx[0] * gy[0] * xy),
              h = spread > 0 ? sqrtf(spread) : 0;
        double a = fmax(0, most_of(v[0] - h, lo[0])), z = fmin(1, least(v[0] + h, hi[0]));
        D4 mean = z - a > 1e-7 ? (curve_at(g, z, true) - curve_at(g, a, true)) / (z - a) : curve_at(g, m, false);
        return (V4){(float)mean[0], (float)mean[1], (float)mean[2], 1};
    }
    // Colorants: in the middle, or in four places if they change much.
    V4 step = high_of(gx, -gx) + high_of(gy, -gy), sum = {0};
    bool even = step[0] < .003f && step[1] < .003f && step[2] < .003f && step[3] < .003f;
    float reach = 2.2913f * sqrtf((float)__builtin_popcountll(b) / 64);
    for (int i = 0; i < (even ? 1 : 4); ++i) {
        V4 u = v;
        if (!even) u = low_of(high_of(v + gx * (i & 1 ? reach : -reach) + gy * (i & 2 ? reach : -reach), lo), hi);
        float rgb[4] = {0};
        if (!tint_try(&g->tint, (double[]){u[0], u[1], u[2], u[3]}, rgb)) *failed = true;
        sum += (V4){rgb[0], rgb[1], rgb[2], 1};
    }
    return even ? sum : sum * .25f;
}

// ---- Reading a mesh -----------------------------------------------------

enum { GROUP = 4096 };
typedef struct {
    Mesh *mesh;
    Bytes data;
    int type, coord, component, flag, parts;
    int columns;    // type 5
    size_t stride;  // bits from one vertex to the next, types 4 and 5
    double offset[2 + MAX_PARTS], scale[2 + MAX_PARTS];
    double lo, hi;  // the input of the function
    bool convert;   // more colorants than a vertex carries
} Input;

// A field of up to 32 bits. Eight more bytes can be read behind the data.
static inline uint32_t field_at(const Byte *p, uint64_t bit, int n)
{
    uint64_t v;
    memcpy(&v, p + (bit >> 3), sizeof v);
    return (uint32_t)(__builtin_bswap64(v) << (bit & 7) >> (64 - n));
}

static inline Point sample_point(const Mesh *g, double x, double y)
{
    Point p = map(g->ctm, x, y);
    double far = 1e9;  // counted in samples from the corner of the window
    p.x = (p.x - g->x0) * AA - .5;
    p.y = (p.y - g->y0) * AA - .5;
    return (Point){p.x > -far ? p.x < far ? p.x : far : -far, p.y > -far ? p.y < far ? p.y : far : -far};
}

// The colour of a vertex at a place in the data, as numbers of 16 bits.
static bool read_color(const Input *in, uint64_t bit, uint16_t *c)
{
    if (in->convert) {
        double v[MAX_PARTS] = {0};
        float rgb[3];
        for (int i = 0; i < in->parts; ++i, bit += (uint64_t)in->component)
            v[i] = in->offset[2 + i] + in->scale[2 + i] * field_at(in->data.data, bit, in->component);
        bool ok = tint_try(&in->mesh->tint, v, rgb);
        for (int j = 0; j < 3; ++j) c[j] = (uint16_t)(65535 * unit(rgb[j]) + .5f);
        c[3] = 0;
        return ok;
    }
    for (int i = 0; i < in->parts; ++i, bit += (uint64_t)in->component)
        c[i] = (uint16_t)field_at(in->data.data, bit, in->component);
    if (in->parts == 1) c[1] = c[2] = c[0];
    for (int i = in->parts > 3 ? 4 : 3; i < 4; ++i) c[i] = 0;
    return true;
}

static bool vertex_job(void *ctx, int job, int slot)
{
    (void)slot;
    Input *in = ctx;
    Mesh *g = in->mesh;
    int from = job * GROUP, to = from + GROUP < g->node_count ? from + GROUP : g->node_count;
    const Byte *p = in->data.data;
    const Matrix m = g->ctm;
    // The same as sample_point(), for all vertices of the batch.
    double ax = m.a * in->scale[0] * AA, cx = m.c * in->scale[1] * AA, ay = m.b * in->scale[0] * AA,
           cy = m.d * in->scale[1] * AA;
    Point o = map(m, in->offset[0], in->offset[1]);
    double ex = (o.x - g->x0) * AA - .5, ey = (o.y - g->y0) * AA - .5;
    int coord = in->coord, deep = in->component;
    bool colors = !in->convert && in->parts == 3, near = true;
    for (int i = from; i < to; ++i) {
        Node *q = g->nodes + i;
        uint64_t bit = (uint64_t)i * in->stride + (uint64_t)in->flag;
        double x = field_at(p, bit, coord), y = field_at(p, bit + (uint64_t)coord, coord);
        double sx = ax * x + cx * y + ex, sy = ay * x + cy * y + ey;
        near = near && fabs(sx) < 1e9 && fabs(sy) < 1e9;
        q->x = (float)sx;
        q->y = (float)sy;
        bit += 2 * (uint64_t)coord;
        if (colors) {
            q->c[0] = (uint16_t)field_at(p, bit, deep);
            q->c[1] = (uint16_t)field_at(p, bit + (uint64_t)deep, deep);
            q->c[2] = (uint16_t)field_at(p, bit + 2 * (uint64_t)deep, deep);
            q->c[3] = 0;
        } else if (!read_color(in, bit, q->c)) return false;
    }
    for (int i = from; !near && i < to; ++i) {
        uint64_t bit = (uint64_t)i * in->stride + (uint64_t)in->flag;
        Point q = sample_point(g, in->offset[0] + in->scale[0] * field_at(p, bit, coord),
                               in->offset[1] + in->scale[1] * field_at(p, bit + (uint64_t)coord, coord));
        g->nodes[i].x = (float)q.x;
        g->nodes[i].y = (float)q.y;
    }
    return true;
}

static bool add_swatch(Mesh *g, Swatch p)
{
    Spread *s = &g->spread;
    if (s->count == g->swatch_room) {
        int room = g->swatch_room ? 2 * g->swatch_room : 1024;
        Swatch *v = room > MAX_VERTICES ? NULL : mem_resize(g->swatches, (size_t)room, sizeof *v);
        if (!v) return false;
        g->swatches = v;
        g->swatch_room = room;
    }
    g->swatches[s->count++] = p;
    return true;
}

// Cut nx by ny cells of a lattice whose first vertex is `node`.
static bool add_lattice(Mesh *g, int node, int down, int nx, int ny)
{
    int band = g->spread.count ? g->swatches[g->spread.count - 1].band + 1 : 0;
    int wide = nx < PATCH ? nx : PATCH, deep = KNOTS / (wide + 1) - 1;
    for (int y = 0; y < ny; y += deep, ++band)
        for (int x = 0; x < nx; x += wide)
            if (!add_swatch(g, (Swatch){node + y * down + x, down, band, 1, (Byte)(nx - x < wide ? nx - x : wide),
                                        (Byte)(ny - y < deep ? ny - y : deep), 0}))
                return false;
    return true;
}

static bool lattice(Input *in, Pool *pool)
{
    Mesh *g = in->mesh;
    in->stride = (size_t)(2 * in->coord + in->parts * in->component + 7) / 8 * 8;
    size_t row = (size_t)in->columns * in->stride / 8, rows = in->data.len / row;
    if (rows > (size_t)(MAX_VERTICES / in->columns)) return false;
    if (rows < 2) return true;
    g->node_count = (int)rows * in->columns;
    g->nodes = mem_new((size_t)g->node_count, sizeof *g->nodes);
    if (g->nodes) mem_dense(g->nodes);
    return g->nodes && parallel(pool, (g->node_count + GROUP - 1) / GROUP, vertex_job, in) &&
           add_lattice(g, 0, in->columns, in->columns - 1, (int)rows - 1);
}

// Triangles one after another that belong together. Each of them ends with a
// new vertex and the one before. The third is two back in a zigzag, or stays.
typedef struct {
    int apex, last, n;
    bool turns;
} Run;

static bool end_run(Mesh *g, Run *r)
{
    int band = g->spread.count, first = r->last - r->n - 1, pairs = r->turns ? r->n / 2 : 0;
    bool ok = true;
    if (pairs) ok = add_swatch(g, (Swatch){first, 1, band, 2, (Byte)pairs, 1, 0});
    if (ok && r->turns && r->n % 2) ok = add_swatch(g, (Swatch){r->last - 1, r->last - 2, band + 1, 0, 1, 1, 0});
    else if (ok && !r->turns && r->n) ok = add_swatch(g, (Swatch){r->last - r->n, r->apex, band, 0, (Byte)r->n, 1, 0});
    r->n = 0;
    return ok;
}

// Type 4: one record per vertex, padded to whole bytes. A zero flag starts a
// new triangle with three records. Another flag chooses which edge of the
// previous triangle to keep.
static bool free_form(Input *in, Pool *pool)
{
    Mesh *g = in->mesh;
    in->stride = (size_t)(in->flag + 2 * in->coord + in->parts * in->component + 7) / 8 * 8;
    size_t bytes = in->stride / 8, count = in->data.len / bytes;
    if (count > MAX_VERTICES) return false;
    g->node_count = (int)count;
    g->nodes = mem_new(count + 1, sizeof *g->nodes);
    if (g->nodes) mem_dense(g->nodes);
    if (!g->nodes || !parallel(pool, (g->node_count + GROUP - 1) / GROUP, vertex_job, in)) return false;
    int pending = 0, apex = -1;  // -1: there is no triangle to go on from
    Run r = {0};
    for (int i = 0; i < g->node_count; ++i) {
        if (pending) {
            if (--pending) continue;
            apex = i - 2;
        } else {
            unsigned flag = in->data.data[(size_t)i * bytes] >> (8 - in->flag) & 3;
            if (!flag || apex < 0) {
                pending = 2;
                continue;
            }
            if (flag == 1) apex = i - 2;
        }
        bool on = r.n && r.n < (r.turns ? KNOTS - 3 : 2 * PATCH) && r.last == i - 1;
        if (on && apex == i - 2 && (r.turns || (r.n == 1 && r.apex == i - 3))) r.turns = true;
        else if (on && apex == r.apex && (!r.turns || r.n == 1)) r.turns = false;
        else {
            if (!end_run(g, &r)) return false;
            r = (Run){.apex = apex};
        }
        r.last = i;
        ++r.n;
    }
    return end_run(g, &r);
}

// Number of straight pieces for the four cubics that run along one side of
// the net, so that none is off by more than a fraction of a pixel. A cubic
// deviates from n chords by at most 6 D/(8 n^2), D its second difference.
static int straight_pieces(const Point *p, int step, int across)
{
    double most = 0;
    for (int i = 0; i < 4; ++i, p += across)
        for (int k = 0; k < 2; ++k) {
            const Point *q = p + k * step;
            double x = q[0].x - 2 * q[step].x + q[2 * step].x, y = q[0].y - 2 * q[step].y + q[2 * step].y;
            most = fmax(most, x * x + y * y);
        }
    return (int)fmin(256, ceil(sqrt(.75 * sqrt(most) / (.05 * AA))));
}

// Into how many cells along u and along v a tensor patch is cut, so that none of them is
// off by more than a fraction of a pixel. False if nothing of the patch can be seen.
static bool patch_cells(const Mesh *g, const Point p[16], const V4 c[4], int *nu, int *nv)
{
    double x0 = INFINITY, y0 = INFINITY, x1 = -INFINITY, y1 = -INFINITY, twist = 0, bend = 0;
    for (int i = 0; i < 16; ++i) {
        x0 = fmin(x0, p[i].x);
        x1 = fmax(x1, p[i].x);
        y0 = fmin(y0, p[i].y);
        y1 = fmax(y1, p[i].y);
    }
    if (x1 < 0 || y1 < 0 || x0 >= (double)g->w * AA || y0 >= (double)g->h * AA) return false;
    *nu = straight_pieces(p, 4, 1);
    *nv = straight_pieces(p, 1, 4);
    // The two triangles of a cell cannot follow a surface that is twisted.
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const Point *q = p + 4 * i + j;
            double x = q[0].x - q[1].x - q[4].x + q[5].x, y = q[0].y - q[1].y - q[4].y + q[5].y;
            twist = fmax(twist, x * x + y * y);
        }
    V4 warp = (c[0] - c[1] + c[2] - c[3]) * g->k;
    for (int i = 0; i < CARRIED; ++i) bend = fmax(bend, fabs(warp[i]));
    double cells = fmin(65536, fmax(9 * sqrt(twist) / (4 * .05 * AA), fmin(1, bend) * 128));
    if (fmax(x1 - x0, y1 - y0) < 4 * AA) cells = fmin(cells, 16);
    if (*nu < 1) *nu = 1;
    if (*nv < 1) *nv = 1;
    while ((double)*nu * *nv < cells) ++*(*nu < *nv ? nu : nv);
    return true;
}

// Cut a tensor patch into a lattice. Points are p[4*i+j] with weights
// B_i(u) B_j(v), colours belong to (u,v) = (0,0) (0,1) (1,1) (1,0). Where the
// patch folds, the largest v is on top, then the largest u: rows run along u
// and follow each other in v, and later cells win.
static bool patch(Mesh *g, const Point p[16], const V4 c[4], int nu, int nv)
{
    int count = (nu + 1) * (nv + 1);
    if (count > MAX_VERTICES - g->node_count) return false;
    if (g->node_count + count > g->node_room) {
        int room = g->node_room ? 2 * g->node_room : 1024;
        while (room < g->node_count + count) room *= 2;
        Node *v = mem_resize(g->nodes, (size_t)room, sizeof *v);
        if (!v) return false;
        g->nodes = v;
        g->node_room = room;
    }
    Node *out = g->nodes + g->node_count;
    for (int j = 0; j <= nv; ++j) {
        double v = (double)j / nv, w = 1 - v;
        double bv[4] = {w * w * w, 3 * w * w * v, 3 * w * v * v, v * v * v};
        Point q[4];
        for (int i = 0; i < 4; ++i) {
            q[i] = (Point){0, 0};
            for (int k = 0; k < 4; ++k) {
                q[i].x += bv[k] * p[4 * i + k].x;
                q[i].y += bv[k] * p[4 * i + k].y;
            }
        }
        V4 from = c[0] * (float)w + c[1] * (float)v + .5f, to = c[3] * (float)w + c[2] * (float)v + .5f;
        for (int i = 0; i <= nu; ++i, ++out) {
            double u = (double)i / nu, t = 1 - u;
            double bu[4] = {t * t * t, 3 * t * t * u, 3 * t * u * u, u * u * u};
            out->x = (float)(bu[0] * q[0].x + bu[1] * q[1].x + bu[2] * q[2].x + bu[3] * q[3].x);
            out->y = (float)(bu[0] * q[0].y + bu[1] * q[1].y + bu[2] * q[2].y + bu[3] * q[3].y);
            V4 color = from + (to - from) * (float)u;
            H4 whole = __builtin_convertvector(__builtin_convertvector(color, I4), H4);
            memcpy(out->c, &whole, sizeof whole);
        }
    }
    if (!add_lattice(g, g->node_count, nu + 1, nu, nv)) return false;
    g->node_count += count;
    return true;
}

// Types 6 and 7. The twelve points of the border come first, in a circle. A
// flag takes one side with its two colours from the patch before. Each patch
// gets this share of the cells it needs. `needed` counts them, and once they
// are too many together the patches are only counted.
static bool read_patches(Input *in, float wide, double share, double *needed)
{
    static const int ring[16] = {0, 1, 2, 3, 7, 11, 15, 14, 13, 12, 8, 4, 5, 6, 10, 9};
    const int points = in->type == 6 ? 12 : 16;
    Mesh *g = in->mesh;
    Point p[16] = {{0, 0}};
    V4 c[4] = {{0}};
    uint64_t at = 0, end = (uint64_t)in->data.len * 8;
    uint64_t place = 2 * (uint64_t)in->coord, tone = (uint64_t)in->parts * (uint64_t)in->component;
    for (bool first = true; at + (uint64_t)in->flag <= end; first = false) {
        unsigned flag = field_at(in->data.data, at, in->flag) & 3;
        at += (uint64_t)in->flag;
        int have = 0, colors = 0;
        if (flag && !first) {
            Point q[4];
            for (int i = 0; i < 4; ++i) q[i] = p[ring[(3 * flag + (unsigned)i) % 12]];
            for (int i = 0; i < 4; ++i) p[ring[i]] = q[i];
            V4 s = c[flag], t = c[(flag + 1) % 4];
            c[0] = s;
            c[1] = t;
            have = 4;
            colors = 2;
        }
        if (at + (uint64_t)(points - have) * place + (uint64_t)(4 - colors) * tone > end) break;
        for (int i = have; i < points; ++i, at += place)
            p[ring[i]] = sample_point(g, in->offset[0] + in->scale[0] * field_at(in->data.data, at, in->coord),
                                      in->offset[1] +
                                          in->scale[1] * field_at(in->data.data, at + (uint64_t)in->coord, in->coord));
        for (int i = colors; i < 4; ++i, at += tone) {
            uint16_t v[4] = {0};
            if (!read_color(in, at, v)) return false;
            c[i] = (V4){v[0], v[1], v[2], v[3]} * wide;
        }
        at = (at + 7) / 8 * 8;
        if (in->type == 6) {
            // The inner points for which the tensor patch is the Coons patch.
            for (int k = 0; k < 4; ++k) {
                int i = k & 2 ? 2 : 1, j = k & 1 ? 2 : 1, a = i == 1 ? 0 : 3, z = 3 - a, m = j == 1 ? 0 : 3, y = 3 - m;
#define INNER(t)                                                                                      \
    p[4 * i + j].t = (-4 * p[4 * a + m].t + 6 * (p[4 * a + j].t + p[4 * i + m].t) -                   \
                      2 * (p[4 * a + y].t + p[4 * z + m].t) + 3 * (p[4 * z + j].t + p[4 * i + y].t) - \
                      p[4 * z + y].t) /                                                               \
                     9
                INNER(x);
                INNER(y);
#undef INNER
            }
        }
        int nu, nv;
        if (!patch_cells(g, p, c, &nu, &nv)) continue;
        *needed += (double)nu * nv;
        if (share < 1) {
            nu = (int)fmax(1, nu * sqrt(share) + .5);
            nv = (int)fmax(1, nv * sqrt(share) + .5);
        } else if (*needed > MAX_CELLS) continue;
        if (!patch(g, p, c, nu, nv)) return false;
    }
    return true;
}

static bool patches(Input *in)
{
    Mesh *g = in->mesh;
    // Between the corners colours need all 16 bits.
    const float wide = in->convert ? 1 : 65535.f / (float)((1u << in->component) - 1);
    g->k = g->k / wide;
    double needed = 0;
    if (!read_patches(in, wide, 1, &needed)) return false;
    if (needed <= MAX_CELLS) return true;
    const double share = MAX_CELLS / needed;
    g->node_count = g->spread.count = 0;
    return read_patches(in, wide, share, &needed);
}

static void spread_drop(Spread *s)
{
    mem_free(s->area);
    mem_free(s->first);
    mem_free(s->list);
}

static void mesh_drop(Mesh *g)
{
    mem_free(g->nodes);
    mem_free(g->swatches);
    mem_free(g->cuts);
    mem_free(g->strand);
    spread_drop(&g->spread);
    reset(&g->arena);
}

static bool width_ok(double n, int most)
{ return (n == 1 || n == 2 || n == 4 || n == 8 || n == 12 || n == 16 || n == 24 || n == 32) && n <= most; }

// What the data of a mesh are made of. False if that makes no sense.
static bool mesh_format(Input *in, File *file, Obj d, const Tint *t)
{
    double coord = get(file, d, "BitsPerCoordinate").num, component = get(file, d, "BitsPerComponent").num;
    double flag = get(file, d, "BitsPerFlag").num, decode[4 + 2 * MAX_PARTS];
    size_t columns = 0, type;
    if (!natural(get(file, d, "ShadingType"), 7, &type)) return false;
    *in = (Input){.type = (int)type};
    if (in->type < 4 || !width_ok(coord, 32) || !width_ok(component, 16)) return false;
    if (in->type != 5 ? !(flag >= 2 && width_ok(flag, 8))
                      : !natural(get(file, d, "VerticesPerRow"), 65536, &columns) || columns < 2)
        return false;
    in->coord = (int)coord;
    in->component = (int)component;
    in->flag = in->type != 5 ? (int)flag : 0;
    in->columns = (int)columns;
    in->parts = t->fn ? 1 : t->parts;
    in->convert = in->parts > CARRIED;
    if (number_list(file, get(file, d, "Decode"), decode, 4 + 2 * in->parts) != 4 + 2 * in->parts) return false;
    for (int i = 0; i < 2 + in->parts; ++i) {
        in->offset[i] = decode[2 * i];
        in->scale[i] = (decode[2 * i + 1] - decode[2 * i]) /
                       (double)((UINT64_C(1) << (i < 2 ? in->coord : in->component)) - 1);
    }
    in->lo = decode[4];
    in->hi = decode[5];
    return true;
}

// What the 16 bits of a vertex mean, and how colours come from that.
static bool mesh_tones(Mesh *g, const Input *in, Pool *pool)
{
    float top = (float)((1u << in->component) - 1);
    bool within = g->tint.linear;
    g->lo = g->k = (V4){0};
    for (int i = 0; i < CARRIED; ++i) {
        int from = in->parts == 1 && i < 3 ? 0 : i;
        if (from >= in->parts || in->convert) continue;
        double a = in->offset[2 + from], b = a + in->scale[2 + from] * top;
        g->lo[i] = (float)a;
        g->k[i] = (float)in->scale[2 + from];
        within = within && a >= 0 && a <= 1 && b >= 0 && b <= 1 + 1e-9;
    }
    g->kind = g->tint.fn ? CURVED : within || in->convert ? PLAIN : BENT;
    if (in->convert) g->k = (V4){0} + 1.f / 65535;
    if (g->kind == PLAIN) {
        g->lo[3] = 1;
        g->k[3] = 0;
    }
    if (g->kind != CURVED) return true;
    // From here on the input of the function runs from 0 to 1.
    g->lo = (V4){0};
    g->k = (V4){0} + 1 / top;
    const Curve *c = &g->curve;
    tint_translate(&g->tint, &g->arena);
    if (!curve_build(&g->curve, &g->arena, &g->tint, in->lo, in->hi, pool)) return false;
    if (!(g->strand = mem_new((size_t)c->n + 1, sizeof *g->strand))) return false;
    for (int i = 0; i <= c->n; ++i) {
        double w = i < c->n ? c->at[i + 1] - c->at[i] : 0;
        g->strand[i] = (Strand){{0}, {0}, {0}};
        for (int j = 0; j < 3; ++j) {
            double a = i < c->n ? c->piece[i].lo[j] : c->end[1][j], b = i < c->n ? c->piece[i].hi[j] : a;
            g->strand[i].sum[j] = c->sum[i][j];
            g->strand[i].color[j] = a;
            g->strand[i].slope[j] = w > 0 ? (b - a) / w : 0;
            float jump = i ? fabsf(c->piece[i < c->n ? i : i - 1].lo[j] - c->piece[i - 1].hi[j]) : 0;
            g->steep = most_of(g->steep, i < c->n && jump > .004f ? INFINITY : (float)fabs(g->strand[i].slope[j]));
        }
    }
    return true;
}

// The pixels that each swatch may touch.
static bool survey_job(void *ctx, int job, int slot)
{
    (void)slot;
    Mesh *g = ctx;
    int from = job * GROUP, to = from + GROUP < g->spread.count ? from + GROUP : g->spread.count;
    const float w = (float)(g->w * AA), h = (float)(g->h * AA);
    for (int i = from; i < to; ++i) {
        const Swatch *p = g->swatches + i;
        const Node *q = g->nodes + (p->right ? p->node : p->down);
        V4 lo = {q->x, q->y, 0, 0}, hi = lo;
        for (int y = 0; y <= p->ny - !p->right; ++y) {
            q = g->nodes + p->node + (ptrdiff_t)y * p->down;
            int step = p->right ? p->right : 1;
            for (int x = 0; x <= p->nx; ++x, q += step) {
                V4 v = {q->x, q->y, 0, 0};
                lo = low_of(lo, v);
                hi = high_of(hi, v);
            }
        }
        Area *a = g->spread.area + i;
        if (!(hi[0] > 0 && hi[1] > 0 && lo[0] < w && lo[1] < h)) {
            *a = (Area){1, 1, 0, 0};
            continue;
        }
        a->x0 = lo[0] > 0 ? (int16_t)((int)lo[0] / AA) : 0;
        a->y0 = lo[1] > 0 ? (int16_t)((int)lo[1] / AA) : 0;
        a->x1 = (int16_t)(hi[0] < w ? (int)hi[0] / AA : g->w - 1);
        a->y1 = (int16_t)(hi[1] < h ? (int)hi[1] / AA : g->h - 1);
        if (!p->cut) continue;
        Box b = g->cuts[p->cut - 1];
        if (b.x0 > a->x0) a->x0 = (int16_t)fmin(b.x0, g->w);
        if (b.y0 > a->y0) a->y0 = (int16_t)fmin(b.y0, g->h);
        if (b.x1 < a->x1 + 1) a->x1 = (int16_t)(ceil(fmax(b.x1, 0)) - 1);
        if (b.y1 < a->y1 + 1) a->y1 = (int16_t)(ceil(fmax(b.y1, 0)) - 1);
        if (a->x0 > a->x1 || a->y0 > a->y1) *a = (Area){1, 1, 0, 0};
    }
    return true;
}

// Count, then place. first[i+1] ends up as the start of tile i+1.
static bool spread_sort(Spread *s, int w, int h)
{
    s->tx = (w + WIDE - 1) / WIDE;
    s->ty = (h + WIDE - 1) / WIDE;
    size_t tiles = (size_t)s->tx * (size_t)s->ty, total = 0;
    s->all = (Area){INT16_MAX, INT16_MAX, -1, -1};
    if (!(s->first = mem_zero(tiles + 2, sizeof *s->first))) return false;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < s->count; ++i) {
            Area a = s->area[i];
            if (a.x0 > a.x1) continue;
            for (int y = a.y0 / WIDE; y <= a.y1 / WIDE; ++y)
                for (int x = a.x0 / WIDE; x <= a.x1 / WIDE; ++x) {
                    int *n = s->first + (size_t)y * (size_t)s->tx + (size_t)x + (pass ? 1 : 2);
                    if (!pass) {
                        ++*n;
                        ++total;
                        continue;
                    }
                    int l = a.x0 - x * WIDE, u = a.y0 - y * WIDE, r = a.x1 - x * WIDE, d = a.y1 - y * WIDE;
                    s->list[(*n)++] = (Entry){i, (Byte)(l > 0 ? l : 0), (Byte)(u > 0 ? u : 0),
                                              (Byte)(r < WIDE ? r : WIDE - 1), (Byte)(d < WIDE ? d : WIDE - 1)};
                }
            if (pass) continue;
            if (a.x0 < s->all.x0) s->all.x0 = a.x0;
            if (a.y0 < s->all.y0) s->all.y0 = a.y0;
            if (a.x1 > s->all.x1) s->all.x1 = a.x1;
            if (a.y1 > s->all.y1) s->all.y1 = a.y1;
        }
        if (pass) break;
        if (total > MAX_BINS || !(s->list = mem_new(total + 1, sizeof *s->list))) return false;
        for (size_t i = 0; i < tiles; ++i) s->first[i + 2] += s->first[i + 1];
    }
    mem_free(s->area);
    s->area = NULL;
    return true;
}

// Read a mesh for a window of pixels.
static bool mesh_read(Mesh *g, File *file, Obj d, Matrix m, int x0, int y0, int x1, int y1)
{
    *g = (Mesh){.ctm = m, .x0 = x0, .y0 = y0, .w = x1 - x0, .h = y1 - y0};
    Input in;
    if (!matrix_ok(m) || g->w < 1 || g->h < 1 || g->w > INT16_MAX || g->h > INT16_MAX ||
        !tint_load(&g->tint, &g->arena, file, d, 0) || !mesh_format(&in, file, d, &g->tint))
        return false;
    Pool *pool = file_pool(file);
    if (!mesh_tones(g, &in, pool)) return false;
    in.mesh = g;
    static const Byte more[8];
    Buffer data = {0};
    bool ok = decode_stream(file, d, &data, (size_t)1 << 30);
    Bytes raw;
    if (ok && stream_payload(file, d, &raw)) mem_past(raw.data, raw.len);
    in.data.len = data.len;
    ok = ok && append(&data, more, sizeof more, ((size_t)1 << 30) + sizeof more);
    in.data.data = data.data;
    if (ok) ok = in.type == 4 ? free_form(&in, pool) : in.type == 5 ? lattice(&in, pool) : patches(&in);
    discard(&data);
    return ok;
}

// Find what touches each tile of the window.
static bool mesh_sort(Mesh *g, Pool *pool)
{
    Spread *s = &g->spread;
    s->area = mem_new((size_t)s->count + 1, sizeof *s->area);
    return s->area && parallel(pool, (s->count + GROUP - 1) / GROUP, survey_job, g) && spread_sort(s, g->w, g->h);
}

static bool mesh_load(Mesh *g, File *file, Obj d, Matrix m, int x0, int y0, int x1, int y1)
{ return mesh_read(g, file, d, m, x0, y0, x1, y1) && mesh_sort(g, file_pool(file)); }

// The pixels with samples in the triangles, as a box on the page.
static Box mesh_box(const Mesh *g)
{
    Area a = g->spread.all;
    return a.x1 < 0 ? (Box){0} : (Box){g->x0 + a.x0, g->y0 + a.y0, g->x0 + a.x1 + 1, g->y0 + a.y1 + 1};
}

// ---- Fine lattices ------------------------------------------------------
//
// A lattice of a million vertices and more folds over itself, and most of it
// is hidden. The commonest kind, with 16 bits for a coordinate and 8 for each
// of three colours, is read once, front to back of the stream, into eight bytes
// for each vertex that has to stay. Every second row and column can go if the
// vertices in between lie on the straight line between their neighbours, to a
// twentieth of a pixel and one step of colour. Each of them is looked at. One
// that does not, near the page, makes the reader start again and keep them all.
// It is painted like any other mesh.

enum { FINE = 1 << 14 };
typedef struct {
    uint16_t x, y;
    Byte c[4];
} Knot;
typedef struct {
    int w, h;           // the page
    int columns, rows;  // vertices in the file
    int step;           // every how many of them are kept
    int nx, ny, room;   // knots kept in a row, rows, and rows allocated
    Knot *knots;
    double x[3], y[3];      // from raw coordinates to samples of the page
    V4 lo, k;               // from raw colours to colours
    unsigned slack, shade;  // raw distance that does not matter
    int across, down;       // patches
    Spread spread;          // of patches
} Sheet;

// ---- Reading -------------------------------------------------------------

typedef struct {
    int row, column;
    Knot k;
} Bend;  // a vertex off the straight line
enum { BENDS = 1 << 16 };
static inline Point sample_of(const Sheet *s, double x, double y)
{ return (Point){s->x[0] * x + s->x[1] * y + s->x[2], s->y[0] * x + s->y[1] * y + s->y[2]}; }

static inline bool beside(const Sheet *s, Box b)
{ return b.x1 < 0 || b.y1 < 0 || b.x0 > (double)s->w * AA || b.y0 > (double)s->h * AA; }

static inline B16 load16(const void *p)
{
    B16 v;
    memcpy(&v, p, sizeof v);
    return v;
}
static inline B32 load32(const void *p)
{
    B32 v;
    memcpy(&v, p, sizeof v);
    return v;
}

// Seven bytes of a vertex to eight in the order of this machine.
static void unpack_row(Knot *q, const Byte *p, int n)
{
    int i = 0;
    for (; i + 3 <= n; i += 2) {
        B16 v = load16(p + 7 * i), zero = {0};
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        v = __builtin_shufflevector(v, zero, 0, 1, 2, 3, 4, 5, 6, 16, 7, 8, 9, 10, 11, 12, 13, 16);
#else
        v = __builtin_shufflevector(v, zero, 1, 0, 3, 2, 4, 5, 6, 16, 8, 7, 10, 9, 11, 12, 13, 16);
#endif
        memcpy(q + i, &v, sizeof v);
    }
    for (; i < n; ++i) {
        const Byte *r = p + 7 * i;
        q[i] = (Knot){(uint16_t)(r[0] << 8 | r[1]), (uint16_t)(r[2] << 8 | r[3]), {r[4], r[5], r[6], 0}};
    }
}

// How far four knots are from the middle of two others: 16 bits for each
// coordinate, 8 for each colour. All ones where it is too far.
static inline B32 off_line(B32 v, B32 a, B32 b, H16 slack, B32 shade)
{
    const B32 place = {255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0,
                       255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0};
#if defined(__aarch64__) && !defined(EMIPDF_SCALAR)
    // Halving sums give the exact floor even when both inputs are large.
    H16 far;
    B32 other;
    for (int i = 0; i < 32; i += 16) {
        uint8x16_t x = load16((const Byte *)&v + i);
        uint8x16_t l = load16((const Byte *)&a + i), r = load16((const Byte *)&b + i);
        uint16x8_t mid = vhaddq_u16(vreinterpretq_u16_u8(l), vreinterpretq_u16_u8(r));
        uint16x8_t xy = vabdq_u16(vreinterpretq_u16_u8(x), mid);
        uint8x16_t rgb = vabdq_u8(x, vhaddq_u8(l, r));
        memcpy((Byte *)&far + i, &xy, 16);
        memcpy((Byte *)&other + i, &rgb, 16);
    }
#else
    H16 p = (H16)a, q = (H16)b, m = (p & q) + ((p ^ q) >> 1), w = (H16)v, up = (H16)(w > m);
    H16 far = ((w - m) & up) | ((m - w) & ~up);
    B32 n = (a & b) + (((a ^ b) >> 1) & 127), over = (B32)(v > n);
    B32 other = ((v - n) & over) | ((n - v) & ~over);
#endif
    return ((B32)(far > slack) & place) | ((B32)(other > shade) & ~place);
}

static inline bool any(B32 v)
{
    U4 u = (U4)v;
    return (u[0] | u[1] | u[2] | u[3]) != 0;
}

static bool straight(const Sheet *s, const Knot *v, const Knot *a, const Knot *b, int n)
{
    unsigned slack = s->slack, shade = s->shade;
    H16 far = (H16){0} + (uint16_t)slack;
    B32 tone = (B32){0} + (uint8_t)shade, bad = {0};
    int i = 0;
    for (; i + 4 <= n; i += 4) bad |= off_line(load32(v + i), load32(a + i), load32(b + i), far, tone);
    if (i < n) {
        Knot last[3][4] = {{{0}}};
        memcpy(last[0], v + i, (size_t)(n - i) * sizeof *v);
        memcpy(last[1], a + i, (size_t)(n - i) * sizeof *v);
        memcpy(last[2], b + i, (size_t)(n - i) * sizeof *v);
        bad |= off_line(load32(last[0]), load32(last[1]), load32(last[2]), far, tone);
    }
    return !any(bad);
}

static inline bool apart(unsigned v, unsigned a, unsigned b, unsigned slack)
{
    unsigned m = (a + b) / 2;
    return (v > m ? v - m : m - v) > slack;
}

// Note the vertices of a row that are off the line, of every second column from
// one on. It is too late if one of them is on the page.
static bool note_bends(const Sheet *s, Buffer *bends, const Knot *v, const Knot *a, const Knot *b, int n, int row,
                       int column)
{
    for (int i = 0; i < n; ++i) {
        bool off = apart(v[i].x, a[i].x, b[i].x, s->slack) || apart(v[i].y, a[i].y, b[i].y, s->slack);
        for (int j = 0; j < 3; ++j) off = off || apart(v[i].c[j], a[i].c[j], b[i].c[j], s->shade);
        if (!off) continue;
        Point p = sample_of(s, v[i].x, v[i].y);
        Bend k = {row, column + 2 * i, v[i]};
        if (!beside(s, (Box){p.x, p.y, p.x, p.y}) || !append(bends, &k, sizeof k, BENDS * sizeof k)) return false;
    }
    return true;
}

// Cells around a bend differ from what is kept, but only within the box of the
// knots around them and the bend itself. Is that beside the page?
static bool bends_hidden(const Sheet *s, const Buffer *bends)
{
    const Bend *k = (const Bend *)(const void *)bends->data;
    for (size_t i = 0; i < bends->len / sizeof *k; ++i) {
        Point p = sample_of(s, k[i].k.x, k[i].k.y);
        Box b = {p.x, p.y, p.x, p.y};
        for (int y = k[i].row / 2 - 2; y <= k[i].row / 2 + 3; ++y)
            for (int x = k[i].column / 2 - 2; x <= k[i].column / 2 + 3; ++x) {
                if (x < 0 || y < 0 || x >= s->nx || y >= s->ny) continue;
                const Knot *q = s->knots + (size_t)y * (size_t)s->nx + x;
                p = sample_of(s, q->x, q->y);
                b = (Box){fmin(b.x0, p.x), fmin(b.y0, p.y), fmax(b.x1, p.x), fmax(b.y1, p.y)};
            }
        if (!beside(s, b)) return false;
    }
    return true;
}

// Vertices with even and with odd columns, from the seven bytes of each.
static void split_row(Knot *even, Knot *odd, const Byte *p, int n)
{
    int j = 0;
    for (; 2 * j + 9 <= n; j += 4) {
        U4 v[2];
        for (int i = 0; i < 2; ++i) {
            B16 a = load16(p + 14 * j + 28 * i), b = load16(p + 14 * j + 28 * i + 14);
            B32 u = __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
                                            20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31),
                zero = {0};
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            u = __builtin_shufflevector(u, zero, 0, 1, 2, 3, 4, 5, 6, 32, 7, 8, 9, 10, 11, 12, 13, 32, 16, 17, 18, 19,
                                        20, 21, 22, 48, 23, 24, 25, 26, 27, 28, 29, 48);
#else
            u = __builtin_shufflevector(u, zero, 1, 0, 3, 2, 4, 5, 6, 32, 8, 7, 10, 9, 11, 12, 13, 32, 17, 16, 19, 18,
                                        20, 21, 22, 48, 24, 23, 26, 25, 27, 28, 29, 48);
#endif
            v[i] = (U4)u;
        }
        U4 e = __builtin_shufflevector(v[0], v[1], 0, 2, 4, 6), o = __builtin_shufflevector(v[0], v[1], 1, 3, 5, 7);
        memcpy(even + j, &e, sizeof e);
        memcpy(odd + j, &o, sizeof o);
    }
    for (; 2 * j < n; ++j) {
        unpack_row(even + j, p + 14 * j, 1);
        if (2 * j + 1 < n) unpack_row(odd + j, p + 14 * j + 7, 1);
    }
}

// ---- Inflating ------------------------------------------------------------
//
// Coordinates and colours hardly repeat, so nearly every code in the stream of
// a fine lattice is a literal. The stream is cut at every half megabyte or so, at
// the next place that reads like the start of a block, as pugz (Kerbiriou and
// Chikhi, 2019) and rapidgzip (Knespel and Brunst, 2023) do. A thread inflates
// two of these pieces in turns, since it could only wait for the length of one
// code before it reads the next. A copy that reaches back before its piece is
// noted and done again once the piece before is there. If a piece does not end
// where the next one begins, or the check sum is wrong, flate.c reads it all.

enum {
    LIT_BITS = 11,
    DIST_BITS = 9,
    HISTORY = 32768,
    SKEIN = 1 << 19,
    NOTES = 1 << 16,
    SKEIN_USUAL = SKEIN + SKEIN / 8,
    SKEIN_MOST = 1 << 26,
    LITERAL = 1 << 15
};
enum { GOING, BLOCK_ENDS, WRONG };

// An entry of a table has the bits of a code, then its symbol from bit 6, and
// says if that is a literal. Zero is for codes that are longer than the table.
typedef struct {
    uint16_t count[16], sorted[288];
} Canon;
typedef struct {
    uint16_t lit[1 << LIT_BITS], dist[1 << DIST_BITS];
    Canon lits, dists;
} Codes;
typedef struct {
    const Byte *p, *end;
    uint64_t buf;
    int n;
    size_t over;
} Tap;  // n bits are in buf

typedef struct {
    int to;
    uint16_t length, distance;
} Note;
typedef struct {
    size_t from, stop, end;  // bits: where it starts, where the next one does, and where it ended
    Byte *data;              // HISTORY bytes, then the output
    const Byte *out;
    size_t len, cap;
    Note *notes;
    int noted;
    bool last, lent;  // lent: the memory belongs to the reel
    uint32_t sum;
} Skein;

typedef struct {
    Byte mark[4 * HISTORY];
    size_t base, used;
} Stain;  // which bytes wait for the piece before
typedef struct {
    Bytes in;
    Tap t;
    Byte *start, *o, *full;  // the output, its next byte, and where more room is needed
    Skein *p;
    Codes *codes;
    Stain *stain;
    bool open, last;  // in a block; the last one
} Drain;

static inline uint64_t load64(const Byte *p)
{
    uint64_t v;
    memcpy(&v, p, sizeof v);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap64(v);
#endif
    return v;
}

static inline void refill(Tap *t)
{
    if (t->end - t->p >= 8) {
        t->buf |= load64(t->p) << t->n;
        t->p += (63 - t->n) >> 3;
        t->n |= 56;
    } else
        for (; t->n <= 56; t->n += 8) {
            // Zeros follow the end, and are counted.
            if (t->p < t->end) t->buf |= (uint64_t)*t->p++ << t->n;
            else ++t->over;
        }
}

static inline unsigned draw_bits(Tap *t, int n)
{
    unsigned v = (unsigned)t->buf & ((1u << n) - 1);
    t->buf >>= n;
    t->n -= n;
    return v;
}

static Tap tap_at(Bytes in, size_t bit)
{
    Tap t = {.p = in.data + (bit >> 3), .end = in.data + in.len};
    refill(&t);
    (void)draw_bits(&t, (int)(bit & 7));
    return t;
}

static inline size_t at_bit(const Tap *t, Bytes in) { return ((size_t)(t->p - in.data) + t->over) * 8 - (size_t)t->n; }

static bool canon(Canon *c, const Byte *len, int n, bool none)
{
    unsigned at[16], left = 1;
    memset(c->count, 0, sizeof c->count);
    for (int i = 0; i < n; ++i) ++c->count[len[i]];
    if (c->count[0] == n) {
        c->count[0] = 0;
        return none;
    }
    c->count[0] = 0;
    at[1] = 0;
    for (int i = 1; i < 16; ++i) {
        left <<= 1;
        if (c->count[i] > left) return false;
        left -= c->count[i];
        if (i < 15) at[i + 1] = at[i] + c->count[i];
    }
    for (int i = 0; i < n; ++i)
        if (len[i]) c->sorted[at[len[i]]++] = (uint16_t)i;
    // Only a single code of one bit may leave the other one unused.
    return !left || (at[15] == 1 && c->count[1] == 1);
}

static inline unsigned entry(const Canon *c, int i, int bits, unsigned literal)
{
    unsigned symbol = c->sorted[i];
    return symbol << 6 | (unsigned)bits | (symbol < 256 ? literal : 0);
}

static void fill_table(uint16_t *t, int root, const Canon *c, unsigned literal)
{
    unsigned r = 0;  // the code, first bit lowest
    int k = 0;
    t[0] = t[1] = 0;
    for (int i = 1; i <= root; ++i) {
        if (i > 1) memcpy(t + (1u << (i - 1)), t, sizeof *t << (i - 1));
        for (int j = 0; j < c->count[i]; ++j) {
            t[r] = (uint16_t)entry(c, k++, i, literal);
            unsigned b = 1u << (i - 1);
            for (; r & b; b >>= 1) r ^= b;
            r |= b;
        }
    }
}

// One bit after the other.
static unsigned long_code(const Canon *c, uint64_t buf, unsigned literal)
{
    int code = 0, first = 0, index = 0;
    for (int i = 1; i < 16; ++i, buf >>= 1) {
        code |= (int)(buf & 1);
        int count = c->count[i];
        if (code - count < first) return entry(c, index + code - first, i, literal);
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    return 0;
}

// The lengths of the codes of a dynamic block, after its first three bits.
static bool code_lengths(Tap *t, Byte *lens, int *lits, int *dists)
{
    static const Byte order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    Byte len[19] = {0};
    Canon c;
    uint16_t table[128];
    refill(t);
    int nl = (int)draw_bits(t, 5) + 257, nd = (int)draw_bits(t, 5) + 1, nc = (int)draw_bits(t, 4) + 4;
    if (nl > 286 || nd > 30) return false;
    for (int i = 0; i < nc; ++i) {
        if (i == 14) refill(t);
        len[order[i]] = (Byte)draw_bits(t, 3);
    }
    if (!canon(&c, len, 19, false)) return false;
    fill_table(table, 7, &c, 0);
    for (int i = 0; i < nl + nd;) {
        refill(t);
        for (int k = 0; k < 4 && i < nl + nd; ++k) {
            unsigned e = table[t->buf & 127], s = e >> 6;
            if (!e) return false;
            (void)draw_bits(t, (int)(e & 63));
            if (s < 16) {
                lens[i++] = (Byte)s;
                continue;
            }
            if (s == 16 && !i) return false;
            int n = s == 16 ? (int)draw_bits(t, 2) + 3 : s == 17 ? (int)draw_bits(t, 3) + 3 : (int)draw_bits(t, 7) + 11;
            if (n > nl + nd - i) return false;
            memset(lens + i, s == 16 ? lens[i - 1] : 0, (size_t)n);
            i += n;
        }
    }
    *lits = nl;
    *dists = nd;
    return lens[256] != 0;
}

// What four lengths of three bits take of 128, for a quick look.
#define TAKEN(s) (s), (s) + 64, (s) + 32, (s) + 16, (s) + 8, (s) + 4, (s) + 2, (s) + 1
#define TAKEN_2(s)                                                                                               \
    TAKEN(s), TAKEN((s) + 64), TAKEN((s) + 32), TAKEN((s) + 16), TAKEN((s) + 8), TAKEN((s) + 4), TAKEN((s) + 2), \
        TAKEN((s) + 1)
#define TAKEN_3(s)                                                                                           \
    TAKEN_2(s), TAKEN_2((s) + 64), TAKEN_2((s) + 32), TAKEN_2((s) + 16), TAKEN_2((s) + 8), TAKEN_2((s) + 4), \
        TAKEN_2((s) + 2), TAKEN_2((s) + 1)
static const uint16_t taken[4096] = {TAKEN_3(0), TAKEN_3(64), TAKEN_3(32), TAKEN_3(16),
                                     TAKEN_3(8), TAKEN_3(4),  TAKEN_3(2),  TAKEN_3(1)};

// The next bit from where a dynamic block can start, or 0.
static size_t block_after(Bytes in, size_t bit, size_t end)
{
    Byte lens[320];
    Canon c;
    int nl, nd;
    for (; bit < end && (bit >> 3) + 24 <= in.len; bit += 40) {
        // Forty places at once: 0, 0, 1, then twice five bits that are below 30.
        uint64_t v = load64(in.data + (bit >> 3)) >> (bit & 7);
        uint64_t may = v >> 2 & ~(v >> 1) & ~v & ~(v >> 4 & v >> 5 & v >> 6 & v >> 7) &
                       ~(v >> 9 & v >> 10 & v >> 11 & v >> 12) & ((UINT64_C(1) << 40) - 1);
        for (; may; may &= may - 1) {
            size_t at = bit + (size_t)__builtin_ctzll(may);
            unsigned n = (unsigned)(load64(in.data + ((at + 13) >> 3)) >> ((at + 13) & 7) & 15);
            uint64_t w = load64(in.data + ((at + 17) >> 3)) >> ((at + 17) & 7) & ((UINT64_C(1) << 3 * (n + 4)) - 1);
            if (taken[w & 4095] + taken[w >> 12 & 4095] + taken[w >> 24 & 4095] + taken[w >> 36 & 4095] +
                    taken[w >> 48 & 4095] !=
                128)
                continue;
            Tap t = tap_at(in, at + 3);
            if (code_lengths(&t, lens, &nl, &nd) && canon(&c, lens, nl, false) && canon(&c, lens + nl, nd, true))
                return at;
        }
    }
    return 0;
}

static bool more_room(Drain *d, size_t n)
{
    Skein *p = d->p;
    if (at_bit(&d->t, d->in) > d->in.len * 8) return false;
    p->len = d->start ? (size_t)(d->o - d->start) : 0;
    if (p->len + n + 300 > p->cap) {
        size_t cap = 2 * p->cap;
        while (cap < p->len + n + 300) cap *= 2;
        Byte *v = cap > SKEIN_MOST ? NULL : mem_resize(p->lent ? NULL : p->data, HISTORY + cap + 64, 1);
        if (!v) return false;
        if (p->lent) memcpy(v + HISTORY, p->data + HISTORY, p->len);
        p->lent = false;
        p->data = v;
        p->cap = cap;
    }
    d->start = p->data + HISTORY;
    d->o = d->start + p->len;
    d->full = d->start + p->cap - 300;
    return true;
}

// Read on to the next block that has codes, or to the end of the piece.
static bool next_block(Drain *d, bool begin)
{
    Byte lens[320];
    d->open = false;
    for (;; begin = false) {
        size_t bit = at_bit(&d->t, d->in);
        if (bit > d->in.len * 8) return false;
        if (!begin) {
            d->p->end = bit;
            d->p->len = (size_t)(d->o - d->start);
            if (d->last) return d->p->last = true;
            if (d->p->stop && bit >= d->p->stop) return bit == d->p->stop;
        }
        refill(&d->t);
        d->last = draw_bits(&d->t, 1);
        unsigned kind = draw_bits(&d->t, 2);
        if (kind == 3) return false;
        if (kind) {
            int nl = 288, nd = 32;
            if (kind == 1) {
                memset(lens, 8, 144);
                memset(lens + 144, 9, 112);
                memset(lens + 256, 7, 24);
                memset(lens + 280, 8, 8);
                memset(lens + 288, 5, 32);
            } else if (!code_lengths(&d->t, lens, &nl, &nd)) return false;
            Codes *c = d->codes;
            if (!canon(&c->lits, lens, nl, false) || !canon(&c->dists, lens + nl, nd, true)) return false;
            fill_table(c->lit, LIT_BITS, &c->lits, LITERAL);
            fill_table(c->dist, DIST_BITS, &c->dists, 0);
            return d->open = true;
        }
        (void)draw_bits(&d->t, d->t.n & 7);
        size_t at = at_bit(&d->t, d->in) / 8;
        if (at + 4 > d->in.len) return false;
        const Byte *q = d->in.data + at;
        unsigned n = q[0] | (unsigned)q[1] << 8, m = q[2] | (unsigned)q[3] << 8;
        if ((n ^ m) != 65535 || n > d->in.len - at - 4 || !more_room(d, n)) return false;
        memcpy(d->o, q + 4, n);
        d->o += n;
        d->t = tap_at(d->in, (at + 4 + n) * 8);
    }
}

// A copy of what waits for the piece before has to wait as well. Marks are only
// needed for the last HISTORY bytes, and move down when their room is used up.
static bool stained(Stain *s, Skein *p, size_t at, unsigned length, unsigned distance)
{
    uint64_t wet = distance > at, v;
    if (!wet && at - distance < s->used)
        for (unsigned i = 0; i < length; i += 8) {
            memcpy(&v, s->mark + (at - distance - s->base) + i, 8);
            wet |= v;
        }
    if (!wet) return true;
    if (p->noted == NOTES || (!p->notes && !(p->notes = mem_new(NOTES, sizeof *p->notes)))) return false;
    p->notes[p->noted++] = (Note){(int)at, (uint16_t)length, (uint16_t)(distance - 1)};
    if (at + length - s->base + HISTORY > sizeof s->mark) {
        size_t base = at - HISTORY, kept = s->used > base ? s->used - base : 0;
        memmove(s->mark, s->mark + (base - s->base), kept);
        memset(s->mark + kept, 0, sizeof s->mark - kept);
        s->base = base;
    }
    memset(s->mark + (at - s->base), 1, length);
    s->used = at + length;
    return true;
}

// Everything that is not a literal with a short code. The state is passed so
// that it can stay in registers around this.
static inline __attribute__((always_inline)) int one_code(const Drain *d, Tap *at_t, Byte **at_o)
{
    static const uint16_t length_from[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                             31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const Byte length_bits[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                         2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const uint16_t distance_from[30] = {1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
                                               33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
                                               1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const Byte distance_bits[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                           6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    Tap t = *at_t;
    Byte *o = *at_o;
    const Codes *c = d->codes;
    refill(&t);
    unsigned e = c->lit[t.buf & ((1 << LIT_BITS) - 1)];
    if (!e && !(e = long_code(&c->lits, t.buf, LITERAL))) return WRONG;
    (void)draw_bits(&t, (int)(e & 63));
    unsigned symbol = e >> 6 & 511;
    if (symbol <= 256) {
        if (symbol < 256) *o++ = (Byte)symbol;
        *at_t = t;
        *at_o = o;
        return symbol < 256 ? GOING : BLOCK_ENDS;
    }
    if (symbol > 285) return WRONG;
    unsigned length = length_from[symbol - 257] + draw_bits(&t, length_bits[symbol - 257]);
    // 48 bits at most until here and in what follows. The buffer had 56.
    e = c->dist[t.buf & ((1 << DIST_BITS) - 1)];
    if (!e && !(e = long_code(&c->dists, t.buf, 0))) return WRONG;
    (void)draw_bits(&t, (int)(e & 63));
    symbol = e >> 6;
    if (symbol > 29) return WRONG;
    unsigned distance = distance_from[symbol] + draw_bits(&t, distance_bits[symbol]);
    size_t at = (size_t)(o - d->start);
    if (!d->p->from) {
        if (distance > at) return WRONG;
    } else if (at < d->stain->used + HISTORY && !stained(d->stain, d->p, at, length, distance)) return WRONG;
    Byte *from = o - distance;
    if (length <= 7 && distance >= 7) {
        uint64_t v;  // seven bytes of it count
        memcpy(&v, from, 8);
        memcpy(o, &v, 8);
    } else if (distance >= 16)
        for (unsigned i = 0; i < length; i += 16) memcpy(o + i, from + i, 16);
    else
        for (unsigned i = 0; i < length; ++i) o[i] = from[i];
    *at_o = o + length;
    *at_t = t;
    return GOING;
}

#define LIT_MASK ((1u << LIT_BITS) - 1)

// Five codes of the table fit in 56 bits. The sum of five entries has the sum
// of their bits below bit 6.
static bool drain(Drain *d)
{
    while (d->open) {
        if (d->o >= d->full && !more_room(d, 1024)) return false;
        Tap t = d->t;  // copies that no pointer reaches stay in registers
        Byte *o = d->o, *full = d->full;
        const uint16_t *lit = d->codes->lit;
        int what = GOING;
        while (o < full && what == GOING) {
            refill(&t);
            unsigned e = lit[t.buf & LIT_MASK], used = 0;
            int i = 0;
            for (; i < 5 && e & LITERAL; ++i) {
                *o++ = (Byte)(e >> 6);
                t.buf >>= e & 63;
                used += e;
                e = lit[t.buf & LIT_MASK];
            }
            t.n -= (int)(used & 63);
            if (i < 5) what = one_code(d, &t, &o);
        }
        d->t = t;
        d->o = o;
        if (what == WRONG || (what == BLOCK_ENDS && !next_block(d, false))) return false;
    }
    return true;
}

static bool drain_two(Drain *d, Drain *q)
{
    while (d->open && q->open) {
        if ((d->o >= d->full && !more_room(d, 1024)) || (q->o >= q->full && !more_room(q, 1024))) return false;
        Tap a = d->t, b = q->t;
        Byte *o = d->o, *u = q->o, *full = d->full, *brim = q->full;
        const uint16_t *lit = d->codes->lit, *tab = q->codes->lit;
        int what = GOING, other = GOING;
        while (o < full && u < brim) {
            unsigned m = 0, n = 0, x, y;
            refill(&a);
            refill(&b);
            x = lit[a.buf & LIT_MASK];
            y = tab[b.buf & LIT_MASK];
#define BOTH(i)                     \
    if (!(x & LITERAL)) goto first; \
    o[i] = (Byte)(x >> 6);          \
    a.buf >>= x & 63;               \
    m += x;                         \
    x = lit[a.buf & LIT_MASK];      \
    if (!(y & LITERAL)) {           \
        o += i + 1;                 \
        u += i;                     \
        goto second;                \
    }                               \
    u[i] = (Byte)(y >> 6);          \
    b.buf >>= y & 63;               \
    n += y;                         \
    y = tab[b.buf & LIT_MASK];
            int k = 0;
            BOTH(0)
            k = 1;
            BOTH(1)
            k = 2;
            BOTH(2)
            k = 3;
            BOTH(3)
            k = 4;
            BOTH(4)
#undef BOTH
            o += 5;
            u += 5;
            a.n -= (int)(m & 63);
            b.n -= (int)(n & 63);
            continue;
first:
            o += k;
            u += k;
            a.n -= (int)(m & 63);
            b.n -= (int)(n & 63);
            if ((what = one_code(d, &a, &o)) != GOING) break;
            continue;
second:
            a.n -= (int)(m & 63);
            b.n -= (int)(n & 63);
            if ((other = one_code(q, &b, &u)) != GOING) break;
        }
        d->t = a;
        d->o = o;
        q->t = b;
        q->o = u;
        if (what == WRONG || other == WRONG || (what == BLOCK_ENDS && !next_block(d, false)) ||
            (other == BLOCK_ENDS && !next_block(q, false)))
            return false;
    }
    return true;
}
#undef LIT_MASK

// Adler-32 from zero. Accumulate 32-byte rows, tracking the sum
// before each row separately from the weights within each row.
static uint32_t adler(const Byte *p, size_t n)
{
    uint32_t s = 0, w = 0;
    while (n >= 32) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(EMIPDF_SCALAR)
        // Sum groups of four bytes, and their weights within the row.
        // Even 4096 bytes of 255 plus the incoming sums fit in uint32_t.
        const uint8x16_t left = {32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17};
        const uint8x16_t right = {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
        uint8x16_t one = vdupq_n_u8(1);
        uint32x4_t a = {0}, b = {0}, u = {0}, v = {0}, before = {0};
        size_t rows = n / 32 < 128 ? n / 32 : 128;
        for (size_t i = 0; i < rows; ++i) {
            uint8x16_t x = vld1q_u8(p + 32 * i), y = vld1q_u8(p + 32 * i + 16);
            before += a + b;
            a = vdotq_u32(a, x, one);
            b = vdotq_u32(b, y, one);
            u = vdotq_u32(u, x, left);
            v = vdotq_u32(v, y, right);
        }
        uint32_t sa = vaddvq_u32(a + b), sb = vaddvq_u32(before), sc = vaddvq_u32(u + v);
#else
        typedef uint16_t H32 __attribute__((vector_size(64)));
        size_t rows = n / 32 < 20 ? n / 32 : 20;
        H32 a = {0}, b = {0};
        for (size_t i = 0; i < rows; ++i) {
            b += a;
            a += __builtin_convertvector(load32(p + 32 * i), H32);
        }
        uint32_t sa = 0, sb = 0, sc = 0;
        for (unsigned i = 0; i < 32; ++i) {
            sa += a[i];
            sb += b[i];
            sc += (32 - i) * a[i];
        }
#endif
        w = (w + (uint32_t)rows * 32 * s + 32 * sb + sc) % 65521;
        s = (s + sa) % 65521;
        p += 32 * rows;
        n -= 32 * rows;
    }
    for (; n; --n) {
        s += *p++;
        w += s;
    }
    return (w % 65521) << 16 | s % 65521;
}

// ---- Reading streams into knots --------------------------------------------
//
// A thread inflates two pieces of a stream, or makes knots of the rows in them.
// Whoever is done puts what has come out in line, in the order of the stream,
// and takes what is to be done next, so that nobody waits for a slower core.

typedef struct {
    Sheet *sheet;
    Bytes raw;
    bool packed;
    Buffer own;  // of the data, if they are not in the file
} Spool;

typedef struct {  // what one thread needs
    Codes codes[2];
    Stain stain[2];
    Knot *row, *odd, *above;  // a row, and thin ones
    Byte *whole;              // a row that the end of a piece cuts
} Needle;

typedef struct {  // a stream
    Sheet *s;
    Bytes in;      // all of it, or what follows its first two bytes
    Buffer plain;  // it may have been inflated by flate.c
    Buffer bends;
    bool packed;
    size_t *cut;         // where the pieces start, in bits
    int cuts, next;      // pieces, and the next one to inflate
    int row, top;        // the first row left over, and the first one that has not been read
    size_t bytes, kept;  // of a row, and of the rows left over
    uint32_t low, high;  // the check sum
} Reel;

typedef struct {  // two pieces, or the last one
    Reel *l;
    int next, count;
    bool end, done, bent;  // the end of the stream; inflated, and later read; not on a line
    Skein skein[2];
    size_t at[4];         // where each starts, counted from the start of `rest`
    Byte *rest;           // rows left over by the batch before
    int row, top, turns;  // the row at the start of `rest`; the first one to read and how often
    Buffer bends;
} Batch;

enum { RING = 32 };
typedef struct {
    pthread_mutex_t lock;  // for all that follows and for what is not in work
    pthread_cond_t news;
    // Batches are counted from 0. Those from `first` on are read, from `read`
    // on they could be, from `inflated` on they are inflated, and from `last` on
    // they have not been begun. Those from `limit` on are of no use.
    int first, read, inflated, last, limit;
    Batch ring[RING];
    int size, threads;
    Reel *l, *bad;  // the next one to begin, and the one of batch `limit`
    bool bent;
    Needle *needle;
    Byte *tail, *store;  // the last bytes of the piece before; memory for the pieces
} Loom;

static bool cut_job(void *ctx, int job, int slot)
{
    (void)slot;
    Reel *l = ctx;
    l->cut[job + 1] = block_after(l->in, (size_t)(job + 1) * SKEIN * 8, (size_t)(job + 2) * SKEIN * 8);
    return true;
}

static bool inflate_pieces(Batch *b, Needle *n)
{
    const Reel *l = b->l;
    Drain d[2] = {{.in = l->in}, {.in = l->in}};
    for (int i = 0; i < b->count; ++i) {
        Skein *p = b->skein + i;
        int to = b->next + i;
        if (!l->packed) {
            p->out = l->in.data + l->cut[to] / 8;
            p->len = (to + 1 < l->cuts ? l->cut[to + 1] / 8 : l->in.len) - l->cut[to] / 8;
            continue;
        }
        p->from = l->cut[to];
        p->stop = to + 1 < l->cuts ? l->cut[to + 1] : 0;
        p->noted = 0;
        p->last = false;
        p->len = 0;
        d[i].p = p;
        d[i].t = tap_at(l->in, p->from);
        d[i].codes = n->codes + i;
        d[i].stain = n->stain + i;
        memset(n->stain + i, 0, sizeof *n->stain);
        if (!more_room(d + i, 1) || !next_block(d + i, true)) return false;
    }
    if (!l->packed) return true;
    if (b->count == 2 && !drain_two(d, d + 1)) return false;
    for (int i = 0; i < b->count; ++i)
        if (!drain(d + i)) return false;
    size_t from = d[0].p->from / 8;
    mem_past(l->in.data + from, d[b->count - 1].p->end / 8 - from);
    return true;
}

// The bytes of a row, put together if a piece ends in it.
static const Byte *row_at(const Batch *b, int row, Byte *whole)
{
    size_t from = (size_t)(row - b->row) * b->l->bytes, to = from + b->l->bytes;
    int i = 0;
    while (b->at[i + 1] <= from) ++i;
    const Byte *p = (i ? b->skein[i - 1].out : b->rest) + (from - b->at[i]);
    if (to <= b->at[i + 1]) return p;
    for (Byte *q = whole; from < to; ++i) {
        size_t n = (to < b->at[i + 1] ? to : b->at[i + 1]) - from;
        memcpy(q, (i ? b->skein[i - 1].out : b->rest) + (from - b->at[i]), n);
        q += n;
        from += n;
    }
    return whole;
}

// Read a row and leave out its odd columns. The last column always stays. The
// others have to lie on the line, unless nobody asks.
static bool thin(Batch *b, Needle *n, Knot *q, int row, bool ask)
{
    const Sheet *s = b->l->s;
    const Byte *p = row_at(b, row, n->whole);
    int columns = s->columns, all = (columns - 1) / 2, done = 0;
    bool good = true;
    for (int i = 0; i < columns; i += 1024) {
        int m = columns - i < 1024 ? columns - i : 1024, now = i + m == columns ? all : (i + m) / 2 - 1;
        split_row(q + i / 2, n->row + i / 2, p + 7 * (size_t)i, m);
        if (ask) good = straight(s, n->row + done, q + done, q + done + 1, now - done) && good;
        done = now;
    }
    if (columns % 2 == 0) q[columns / 2] = n->row[columns / 2 - 1];
    return good || note_bends(s, &b->bends, n->row, q, q + 1, all, row, 1);
}

static bool read_rows(Batch *b, Needle *n)
{
    const Sheet *s = b->l->s;
    size_t nx = (size_t)s->nx;
    if (s->step == 1) {
        for (int r = b->top; r < b->top + b->turns; ++r)
            unpack_row(s->knots + (size_t)r * nx, row_at(b, r, n->whole), s->columns);
        return true;
    }
    int r = b->top;  // an odd one, that is only looked at
    const Knot *above = s->knots + (size_t)(r / 2) * nx;
    if (r > 1 && b->turns) {
        // Another thread may still be reading the row above.
        (void)thin(b, n, n->above, r - 1, false);
        above = n->above;
    }
    for (; r < b->top + 2 * b->turns; r += 2) {
        Knot *q = s->knots + (size_t)(r / 2 + 1) * nx;
        if (!thin(b, n, n->odd, r, true) || !thin(b, n, q, r + 1, true) ||
            (!straight(s, n->odd, above, q, s->nx) && !note_bends(s, &b->bends, n->odd, above, q, s->nx, r, 0)))
            return !(b->bent = true);
        above = q;
    }
    return true;
}

// `likely` is how many there will be in the end, as far as one can tell.
static bool knot_room(Sheet *s, int rows, double likely)
{
    if (rows <= s->room) return true;
    int room = s->room ? 2 * s->room : likely < 1e6 ? (int)likely : 1000000;
    while (room < rows) room = room < 8 ? 16 : 2 * room;
    Knot *p = (size_t)room * (size_t)s->nx > MAX_VERTICES * 2u
                  ? NULL
                  : mem_resize(s->knots, (size_t)room * (size_t)s->nx, sizeof *p);
    if (!p) return false;
    if (!s->knots) mem_dense(p);
    s->knots = p;
    s->room = room;
    return true;
}

// Put the pieces of a batch in line and do what waited for the one before.
static bool join(Batch *b, Byte *tail)
{
    const Reel *l = b->l;
    b->row = l->row;
    b->at[0] = 0;
    b->at[1] = l->kept;
    for (int i = 0; i < b->count; ++i) {
        Skein *p = b->skein + i;
        int k = b->next + i;
        if (l->packed) {
            // A last block belongs to the last piece and to no other.
            if (p->last != (k + 1 == l->cuts)) return false;
            if (k) memcpy(p->data, i ? p[-1].data + p[-1].len : tail, HISTORY);
            p->out = p->data + HISTORY;
            for (int j = 0; j < p->noted; ++j) {
                Note n = p->notes[j];
                Byte *to = p->data + HISTORY + n.to;
                for (int z = 0; z < n.length; ++z) to[z] = to[z - n.distance - 1];
            }
            if (i + 1 == b->count) memcpy(tail, p->data + p->len, HISTORY);
        }
        b->at[i + 2] = b->at[i + 1] + p->len;
    }
    return true;
}

// Which rows of a batch can be read. What is left goes to the next batch, with
// the row before it.
static bool plan(Batch *b, Needle *n, Byte *rest)
{
    Reel *l = b->l;
    Sheet *s = l->s;
    size_t total = b->at[b->count + 1];
    int bottom = b->row + (int)(total / l->bytes);
    b->top = l->top;
    if (s->step == 2 && !b->top && bottom) {
        if (!thin(b, n, s->knots, 0, true)) return !(b->bent = true);
        b->top = 1;
    }
    b->turns = (bottom - b->top) / s->step;
    int next = b->top + b->turns * s->step;
    s->ny = s->step == 1 ? next : (next + 1) / 2;
    s->rows = bottom;
    if (b->end)
        return next == bottom || thin(b, n, s->knots + (size_t)s->ny++ * (size_t)s->nx, next, true) ||
               !(b->bent = true);
    l->top = next;
    l->row = next - (s->step == 2 && next);
    size_t from = (size_t)(l->row - b->row) * l->bytes;  // less than three rows
    l->kept = total - from;
    for (int i = 0; from < total; ++i) {
        if (b->at[i + 1] <= from) continue;
        size_t k = b->at[i + 1] - from;
        memcpy(rest, (i ? b->skein[i - 1].out : b->rest) + (from - b->at[i]), k);
        rest += k;
        from += k;
    }
    return true;
}

// The rows of a batch, and all before them, have become knots.
static bool settle(Batch *b)
{
    Reel *l = b->l;
    if (!l->packed) {
        size_t from = l->cut[b->next] / 8;
        mem_past(l->in.data + from, (b->end ? l->in.len : l->cut[b->next + b->count] / 8) - from);
    }
    for (int i = 0; l->packed && i < b->count; ++i) {
        uint32_t n = (uint32_t)(b->skein[i].len % 65521), sum = b->skein[i].sum;
        l->high = (l->high + n * l->low % 65521 + (sum >> 16)) % 65521;
        l->low = (l->low + (sum & 65535)) % 65521;
    }
    if (b->bends.len && !append(&l->bends, b->bends.data, b->bends.len, BENDS * sizeof(Bend))) return !(b->bent = true);
    if (!b->end) return true;
    if (l->packed) {
        size_t z = (b->skein[b->count - 1].end + 7) / 8;
        const Byte *p = l->in.data + z;
        if (z + 4 > l->in.len ||
            ((uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]) != (l->high << 16 | l->low))
            return false;
    }
    if (!bends_hidden(l->s, &l->bends)) return !(b->bent = true);
    return l->s->rows >= 2;
}

static void give_up(Loom *m, int which)
{
    const Batch *b = m->ring + which % m->size;
    if (which >= m->limit) return;
    m->limit = which;
    m->bad = b->l;
    m->bent = b->bent;
}

// Settle what has been read and put in line what has been inflated.
static void move_on(Loom *m, Needle *n)
{
    while (m->first < m->read && m->first < m->limit && m->ring[m->first % m->size].done) {
        if (settle(m->ring + m->first % m->size)) ++m->first;
        else give_up(m, m->first);
    }
    while (m->inflated < m->last && m->inflated < m->limit) {
        Batch *b = m->ring + m->inflated % m->size;
        // The one after it has to be free for what is left over.
        if (!b->done || (!b->end && m->inflated + 1 - m->first >= m->size)) return;
        Reel *l = b->l;
        size_t full = l->kept;
        for (int i = 0; i < b->count; ++i) full += b->skein[i].len;
        full /= l->bytes;
        double rows = ((double)l->row + (double)full) / l->s->step;
        // Knots can only move while nobody writes any.
        if (rows + 2 > l->s->room && m->first < m->inflated) return;
        if (rows > MAX_VERTICES || !knot_room(l->s, (int)rows + 2, 1.25 * rows * l->cuts / (b->next + b->count) + 8) ||
            !join(b, m->tail) || !plan(b, n, m->ring[(m->inflated + 1) % m->size].rest)) {
            give_up(m, m->inflated);
            return;
        }
        b->done = false;
        ++m->inflated;
    }
}

static bool loom_job(void *ctx, int job, int slot)
{
    Loom *m = ctx;
    Needle *n = m->needle + slot;
    (void)job;
    pthread_mutex_lock(&m->lock);
    for (;;) {
        move_on(m, n);
        if (m->first >= m->limit) break;
        // Rows come first, since they make room.
        bool rows = m->read < m->inflated && m->read < m->limit;
        if (!rows && (m->last >= m->limit || m->last - m->first >= m->size)) {
            pthread_cond_wait(&m->news, &m->lock);
            continue;
        }
        int which = rows ? m->read++ : m->last++;
        Batch *b = m->ring + which % m->size;
        if (!rows) {
            Reel *l = m->l;
            b->l = l;
            b->next = l->next;
            b->count = l->cuts - l->next < 2 ? l->cuts - l->next : 2;
            b->end = (l->next += b->count) == l->cuts;
            b->done = b->bent = false;
            b->bends.len = 0;
            if (b->end) ++m->l;
        }
        pthread_mutex_unlock(&m->lock);
        bool ok = rows ? read_rows(b, n) : inflate_pieces(b, n);
        for (int i = 0; rows && b->l->packed && i < b->count; ++i)
            b->skein[i].sum = adler(b->skein[i].out, b->skein[i].len);
        pthread_mutex_lock(&m->lock);
        b->done = true;
        if (!ok) give_up(m, which);
        pthread_cond_broadcast(&m->news);
    }
    pthread_cond_broadcast(&m->news);
    pthread_mutex_unlock(&m->lock);
    return true;
}

// Read all streams, or up to one that cannot be read in this way.
static Reel *run(Loom *m, Reel *l, Reel *end, Pool *pool)
{
    m->first = m->read = m->inflated = m->last = m->limit = 0;
    m->l = l;
    m->bad = end;
    m->bent = false;
    for (; l < end; ++l) {
        Sheet *s = l->s;
        mem_free(s->knots);
        s->knots = NULL;
        s->rows = s->ny = s->room = 0;
        s->nx = s->step == 1 ? s->columns : s->columns / 2 + 1;
        l->next = l->row = l->top = 0;
        l->kept = l->bends.len = 0;
        l->low = 1;
        l->high = 0;
        m->limit += (l->cuts + 1) / 2;
    }
    (void)parallel(pool, m->threads, loom_job, m);
    return m->bad;
}

static bool reel_cut(Reel *l, Pool *pool)
{
    l->cuts = (int)(l->in.len / SKEIN);
    if (l->cuts < 1) l->cuts = 1;
    mem_free(l->cut);
    l->cut = mem_zero((size_t)l->cuts, sizeof *l->cut);
    if (!l->cut) return false;
    if (!l->packed)
        for (int i = 1; i < l->cuts; ++i) l->cut[i] = (size_t)i * SKEIN * 8;
    else {
        if (!parallel(pool, l->cuts - 1, cut_job, l)) return false;
        int n = 1;
        for (int i = 1; i < l->cuts; ++i)
            if (l->cut[i]) l->cut[n++] = l->cut[i];
        l->cuts = n;
    }
    return true;
}

// Read streams into the knots of their sheets.
static bool read_sheets(const Spool *spool, int n, Pool *pool)
{
    Reel reel[MAX_SHEETS] = {{0}};
    size_t columns = 0, pieces = 0, room = HISTORY + SKEIN_USUAL + 64;
    Loom *m = mem_zero(1, sizeof *m);
    bool locks = m && !pthread_mutex_init(&m->lock, NULL);
    if (locks && pthread_cond_init(&m->news, NULL)) {
        pthread_mutex_destroy(&m->lock);
        locks = false;
    }
    bool ok = locks;
    for (int i = 0; ok && i < n; ++i) {
        Reel *l = reel + i;
        l->s = spool[i].sheet;
        l->in = spool[i].raw;
        l->packed = spool[i].packed;
        l->bytes = 7 * (size_t)l->s->columns;
        if ((size_t)l->s->columns > columns) columns = (size_t)l->s->columns;
        if (l->packed) {
            const Byte *b = l->in.data;
            ok = l->in.len > 6 && (b[0] & 15) == 8 && !((b[0] << 8 | b[1]) % 31) && !(b[1] & 32);
            l->in.data += 2;
            l->in.len -= 2;
        }
        ok = ok && reel_cut(l, pool);
        pieces += (size_t)l->cuts + 1;
    }
    if (ok) {
        m->threads = pool_threads(pool);
        m->size = 2 * m->threads < RING ? 2 * m->threads : RING;
        if ((size_t)m->size > pieces / 2) m->size = (int)(pieces / 2);
        if (m->size < 2) m->size = 2;
        m->needle = mem_zero((size_t)m->threads, sizeof *m->needle);
        m->tail = mem_new(HISTORY, 1);
        m->store = mem_new(2 * (size_t)m->size, room);
        ok = m->needle && m->tail && m->store;
        if (ok) mem_dense(m->store);
    }
    for (int i = 0; ok && i < m->threads; ++i) {
        Needle *q = m->needle + i;
        q->row = mem_new(columns + 4, sizeof *q->row);
        q->odd = mem_new(columns / 2 + 8, sizeof *q->odd);
        q->above = mem_new(columns / 2 + 8, sizeof *q->above);
        q->whole = mem_new(7 * columns, 1);
        ok = q->row && q->odd && q->above && q->whole;
    }
    for (int i = 0; ok && i < m->size; ++i) {
        Batch *b = m->ring + i;
        ok = (b->rest = mem_new(3 * 7 * columns, 1)) != NULL;
        for (int k = 0; k < 2; ++k)
            b->skein[k] = (Skein){.data = m->store + (size_t)(2 * i + k) * room, .cap = SKEIN_USUAL, .lent = true};
    }
    for (Reel *l = reel; ok && (l = run(m, l, reel + n, pool)) < reel + n;) {
        // Something is wrong with this stream. Those before it are done.
        if (m->bent && l->s->step == 2) {
            l->s->step = 1;
            continue;
        }
        ok = l->packed && flate((Bytes){l->in.data - 2, l->in.len + 2}, &l->plain, (size_t)1 << 30, pool);
        l->packed = false;
        l->in = bytes(&l->plain);
        ok = ok && reel_cut(l, pool);
    }
    for (int i = 0; i < n; ++i) {
        mem_free(reel[i].cut);
        discard(&reel[i].plain);
        discard(&reel[i].bends);
    }
    for (int i = 0; m && i < m->size; ++i) {
        Batch *b = m->ring + i;
        for (int k = 0; k < 2; ++k) {
            if (!b->skein[k].lent) mem_free(b->skein[k].data);
            mem_free(b->skein[k].notes);
        }
        mem_free(b->rest);
        discard(&b->bends);
    }
    for (int i = 0; m && m->needle && i < m->threads; ++i) {
        Needle *q = m->needle + i;
        mem_free(q->row);
        mem_free(q->odd);
        mem_free(q->above);
        mem_free(q->whole);
    }
    if (locks) {
        pthread_cond_destroy(&m->news);
        pthread_mutex_destroy(&m->lock);
    }
    if (m) {
        mem_free(m->needle);
        mem_free(m->tail);
        mem_free(m->store);
    }
    mem_free(m);
    return ok;
}

static void sheet_drop(Sheet *s)
{
    mem_free(s->knots);
    spread_drop(&s->spread);
}

// Whole bytes, two for a coordinate and one for a plain colour, enough of them.
static bool sheet_open(Sheet *s, Spool *p, File *file, Obj d, Matrix m, int w, int h)
{
    double decode[10];
    size_t columns;
    *s = (Sheet){.w = w, .h = h};
    if (get(file, d, "ShadingType").num != 5 || get(file, d, "BitsPerCoordinate").num != 16 ||
        get(file, d, "BitsPerComponent").num != 8 || field(d, "Function").kind || field(d, "BBox").kind ||
        !name(get(file, d, "ColorSpace"), "DeviceRGB") || number_list(file, get(file, d, "Decode"), decode, 10) != 10 ||
        !natural(get(file, d, "VerticesPerRow"), 65536, &columns) || columns < 4)
        return false;
    s->columns = (int)columns;
    for (int j = 0; j < 3; ++j) {
        double lo = decode[4 + 2 * j], hi = decode[5 + 2 * j];
        if (!(lo >= 0 && lo <= 1 && hi >= 0 && hi <= 1)) return false;
        s->lo[j] = (float)lo;
        s->k[j] = (float)((hi - lo) / 255);
    }
    s->lo[3] = 1;
    double kx = (decode[1] - decode[0]) / 65535, ky = (decode[3] - decode[2]) / 65535;
    Point o = map(m, decode[0], decode[2]);
    double x[3] = {m.a * kx * AA, m.c * ky * AA, o.x * AA - .5}, y[3] = {m.b * kx * AA, m.d * ky * AA, o.y * AA - .5};
    memcpy(s->x, x, sizeof x);
    memcpy(s->y, y, sizeof y);
    double reach = fmax(fabs(x[0]) + fabs(x[1]), fabs(y[0]) + fabs(y[1]));
    if (!(reach * 65535 + fabs(x[2]) + fabs(y[2]) < 1e8)) return false;
    double slack = .05 * AA / fmax(reach, 1e-9), tone = 0;
    for (int j = 0; j < 3; ++j) tone = fmax(tone, fabs(s->k[j]));
    tone = 1.01 / 255 / fmax(tone, 1e-9);
    s->slack = (unsigned)fmin(slack, 65535);
    s->shade = (unsigned)fmin(tone, 255);
    s->step = s->slack && s->shade ? 2 : 1;
    Payload data;
    if (!stream_open(file, d, &data)) return false;
    if (!stream_front(file, &data) || (data.count && !stream_flate(&data)) || data.data.len < FINE) {
        stream_close(&data);
        return false;
    }
    *p = (Spool){s, data.data, data.count, data.own};
    return true;
}

// ---- Where the patches are ----------------------------------------------

static bool survey_row(void *ctx, int row, int slot)
{
    (void)slot;
    const Sheet *s = ctx;
    for (; row >= s->down; ++s) row -= s->down;  // the sheets follow each other
    int top = row * PATCH, deep = s->ny - 1 - top < PATCH ? s->ny - 1 - top : PATCH;
    const Knot *knot = s->knots + (size_t)top * (size_t)s->nx;
    Area *area = s->spread.area + (size_t)row * (size_t)s->across;
    for (int i = 0; i < s->across; ++i) {
        int left = i * PATCH, wide = s->nx - 1 - left < PATCH ? s->nx - 1 - left : PATCH;
        unsigned x0 = 65535, y0 = 65535, x1 = 0, y1 = 0;
        for (int b = 0; b <= deep; ++b)
            for (int a = 0; a <= wide; ++a) {
                const Knot *k = knot + (size_t)b * (size_t)s->nx + left + a;
                x0 = k->x < x0 ? k->x : x0;
                x1 = k->x > x1 ? k->x : x1;
                y0 = k->y < y0 ? k->y : y0;
                y1 = k->y > y1 ? k->y : y1;
            }
        double lx = s->x[2] + fmin(s->x[0] * x0, s->x[0] * x1) + fmin(s->x[1] * y0, s->x[1] * y1);
        double hx = s->x[2] + fmax(s->x[0] * x0, s->x[0] * x1) + fmax(s->x[1] * y0, s->x[1] * y1);
        double ly = s->y[2] + fmin(s->y[0] * x0, s->y[0] * x1) + fmin(s->y[1] * y0, s->y[1] * y1);
        double hy = s->y[2] + fmax(s->y[0] * x0, s->y[0] * x1) + fmax(s->y[1] * y0, s->y[1] * y1);
        lx = fmax(0, floor(lx / AA));
        ly = fmax(0, floor(ly / AA));
        hx = fmin(s->w - 1, floor(hx / AA));
        hy = fmin(s->h - 1, floor(hy / AA));
        area[i] = lx <= hx && ly <= hy ? (Area){(int16_t)lx, (int16_t)ly, (int16_t)hx, (int16_t)hy}
                                       : (Area){1, 1, 0, 0};
    }
    return true;
}

static bool sort_job(void *ctx, int job, int slot)
{
    (void)slot;
    Sheet *s = (Sheet *)ctx + job;
    return spread_sort(&s->spread, s->w, s->h);
}

static bool sort_sheets(Sheet *sheets, int n, Pool *pool)
{
    int rows = 0;
    for (Sheet *s = sheets; s < sheets + n; ++s) {
        s->across = (s->nx - 1 + PATCH - 1) / PATCH;
        s->down = (s->ny - 1 + PATCH - 1) / PATCH;
        rows += s->down;
        s->spread.count = s->across * s->down;
        s->spread.area = mem_new((size_t)s->spread.count, sizeof *s->spread.area);
        if (!s->spread.area) return false;
    }
    return parallel(pool, rows, survey_row, sheets) && parallel(pool, n, sort_job, sheets);
}

// ---- Painting a tile ------------------------------------------------------

// Bring the knots of a patch to the tile. Returns which ways its cells turn.
static int open_patch(const Sheet *s, Patch *q, int index, int tx, int ty)
{
    const float ex = (float)(s->x[2] - tx * (double)(WIDE * AA)), ey = (float)(s->y[2] - ty * (double)(WIDE * AA));
    int row = index / s->across * PATCH, column = index % s->across * PATCH, turns = 0;
    q->fan = false;
    q->nx = s->nx - 1 - column < PATCH ? s->nx - 1 - column : PATCH;
    q->ny = s->ny - 1 - row < PATCH ? s->ny - 1 - row : PATCH;
    const float ax = (float)s->x[0], cx = (float)s->x[1], ay = (float)s->y[0], cy = (float)s->y[1];
    for (int j = 0; j <= q->ny; ++j) {
        const Knot *k = s->knots + (size_t)(row + j) * (size_t)s->nx + column;
        for (int i = 0; i <= q->nx; ++i) {
            float x = k[i].x, y = k[i].y;
            float *p = q->p[j * (q->nx + 1) + i];
            p[0] = ax * x + cx * y + ex;
            p[1] = ay * x + cy * y + ey;
            B4 b;
            memcpy(&b, k[i].c, sizeof b);
            q->c[j * (q->nx + 1) + i] = s->lo + s->k * __builtin_convertvector(b, V4);
        }
        for (int i = 0; j && i < q->nx; ++i) {
            float (*v)[2] = q->p + j * (q->nx + 1) + i, (*u)[2] = v - q->nx - 1;
            float a = cross(u[0], u[1], v[0]), b = cross(v[1], v[0], u[1]);
            turns |= (a > 0 || b > 0) | (a < 0 || b < 0) << 1;
        }
    }
    q->index = index;
    return q->turns = turns;
}

// Bring the vertices of a swatch to the tile. Returns which ways its cells turn.
static int open_swatch(const Mesh *g, Patch *q, int index, int tx, int ty)
{
    const Swatch *w = g->swatches + index;
    const float ex = (float)(tx * WIDE * AA), ey = (float)(ty * WIDE * AA);
    int turns = 0, step = w->right ? w->right : 1;
    q->nx = w->nx;
    q->ny = w->ny;
    q->fan = !w->right;
    for (int j = 0; j <= (q->fan ? 0 : q->ny); ++j) {
        const Node *k = g->nodes + w->node + (ptrdiff_t)j * w->down;
        for (int i = q->fan ? -1 : 0; i <= q->nx; ++i) {
            const Node *n = i < 0 ? g->nodes + w->down : k + i * step;
            int at = q->fan ? i + 1 : j * (q->nx + 1) + i;
            float *p = q->p[at];
            p[0] = n->x - ex;
            p[1] = n->y - ey;
            H4 raw;
            memcpy(&raw, n->c, sizeof raw);
            q->c[at] = g->lo + g->k * __builtin_convertvector(raw, V4);
        }
        for (int i = 0; j && i < q->nx; ++i) {
            float (*v)[2] = q->p + j * (q->nx + 1) + i, (*u)[2] = v - q->nx - 1;
            float a = cross(u[0], u[1], v[0]), b = cross(v[1], v[0], u[1]);
            turns |= (a > 0 || b > 0) | (a < 0 || b < 0) << 1;
        }
    }
    q->index = index;
    return q->turns = turns;
}

typedef struct {
    Patch *v;
    int room;
} Bundle;

// All patches of one row of patches go together. Where the sheet turns over
// within them, or comes back after an excursion, only the order of the single
// rows of the file tells what is on top. Find the patches that this concerns.
static void find_crossed(Patch *q, int n)
{
    for (int j = 0; j < n; ++j) {
        Patch *p = q + j;
        p->crossed = p->turns == 3 || n > 64;
        if (n > 64) continue;
        p->x0 = p->y0 = INFINITY;
        p->x1 = p->y1 = -INFINITY;
        for (int i = 0; i < (p->nx + 1) * (p->ny + 1); ++i) {
            p->x0 = least(p->x0, p->p[i][0]);
            p->x1 = most_of(p->x1, p->p[i][0]);
            p->y0 = least(p->y0, p->p[i][1]);
            p->y1 = most_of(p->y1, p->p[i][1]);
        }
    }
    for (int j = 0; n <= 64 && j < n; ++j)
        for (int i = 0; i < j; ++i) {
            Patch *a = q + j, *b = q + i;
            if (a->x0 >= b->x1 || b->x0 >= a->x1 || a->y0 >= b->y1 || b->y0 >= a->y1) continue;
            bool beside = (a->index - b->index == 1 || b->index - a->index == 1) && a->turns == b->turns;
            if (!beside) a->crossed = b->crossed = true;
        }
}

// The patches of one row, last ones on top.
static void paint_bundle(Cover *t, const Mesh *g, const Sheet *sheet, Patch *all, int n, int row, bool any_order)
{
    if (all->fan) {
        paint_fan(t, all);
        return;
    }
    if (any_order) {
        // Nothing covers its neighbour here.
        for (int j = 0; j < n; ++j) paint_patch(t, all + j);
        return;
    }
    find_crossed(all, n);
    for (int j = 0; j < n; ++j)
        if (!all[j].crossed) paint_patch(t, all + j);
    int cuts = g ? 1 : sheet->step, deep = all->ny;
    for (int r = deep - 1; r >= 0; --r) {
        int fine = cuts > 1 && row * PATCH + r == sheet->ny - 2 && sheet->rows % 2 == 0 ? 1 : cuts;
        for (int k = fine - 1; k >= 0; --k)
            for (int j = 0; j < n; ++j) {
                Patch *q = all + j;
                if (!q->crossed) continue;
                for (int x = q->nx - 1; x >= 0; --x) {
                    int wide = q->nx + 1;
                    float (*u)[2] = q->p + r * wide + x, (*v)[2] = u + wide;
                    V4 *cu = q->c + r * wide + x, *cv = cu + wide;
                    if (fine == 1) {
                        paint_cell(t, u[0], u[1], v[0], v[1], cu[0], cu[1], cv[0], cv[1]);
                        continue;
                    }
                    float m[2][2];
                    V4 cm[2];
                    for (int z = 0; z < 2; ++z) {
                        m[z][0] = (u[z][0] + v[z][0]) * .5f;
                        m[z][1] = (u[z][1] + v[z][1]) * .5f;
                        cm[z] = (cu[z] + cv[z]) * .5f;
                    }
                    if (k) paint_cell(t, m[0], m[1], v[0], v[1], cm[0], cm[1], cv[0], cv[1]);
                    else paint_cell(t, u[0], u[1], m[0], m[1], cu[0], cu[1], cm[0], cm[1]);
                }
            }
    }
}

// Paint what a mesh or a sheet has in a tile into a cover that has been started.
static bool cover_tile(const Mesh *g, const Sheet *sheet, Cover *t, Bundle *b, int tx, int ty)
{
    const Spread *s = g ? &g->spread : &sheet->spread;
    int tile = ty * s->tx + tx;
    t->mesh = g && g->kind != PLAIN ? g : NULL;
    for (int i = s->first[tile + 1] - 1, end = s->first[tile]; i >= end && t->left;) {
        int row = -1, n = 0, turns = 0, before = 0;
        bool apart = false;
        for (; i >= end; --i) {
            const Entry e = s->list[i];
            if (g && i > 16) {
                // They can be anywhere in memory.
                __builtin_prefetch(g->swatches + s->list[i - 16].index);
                __builtin_prefetch(g->nodes + g->swatches[s->list[i - 8].index].node);
            }
            uint32_t want = (UINT32_MAX << e.x0) & (UINT32_MAX >> (WIDE - 1 - e.x1)), open = 0;
            for (int y = e.y0; y <= e.y1; ++y) open |= want & ~t->full[y];
            if (!open) continue;
            int band = g ? g->swatches[e.index].band : e.index / sheet->across;
            if (n && band != row) break;
            row = band;
            if (n == b->room) {
                int room = b->room ? 2 * b->room : 32;
                Patch *v = mem_resize(b->v, (size_t)room, sizeof *v);
                if (!v) return false;
                b->v = v;
                b->room = room;
            }
            turns |= g ? open_swatch(g, b->v + n, e.index, tx, ty) : open_patch(sheet, b->v + n, e.index, tx, ty);
            if (n && before != e.index + 1) apart = true;
            before = e.index;
            ++n;
            if (b->v[n - 1].fan) {
                --i;
                break;
            }
        }
        if (!n) continue;
        const Box *cut = g && g->swatches[b->v[0].index].cut ? g->cuts + g->swatches[b->v[0].index].cut - 1 : NULL;
        if (cut) cut_begin(t, *cut, tx * WIDE, ty * WIDE);
        paint_bundle(t, g, sheet, b->v, n, row, turns != 3 && !apart);
        if (cut) cut_end(t, *cut, tx * WIDE, ty * WIDE);
    }
    return !t->failed;
}

// ---- Painting one source through a region -------------------------------

// The target is the opaque page, or premultiplied samples of a page or group
// whose backdrop is not settled yet, or a pixmap that belongs to MuPDF.
typedef struct {
    Byte *at;  // NULL if the target is something else
    ptrdiff_t stride;
    int n, colors, alpha;  // bytes of a pixel, 0, 1 or 3 colours first, alpha last
} Plane;
typedef struct {
    Frame *im;
    BlendPixel *canvas;
    int w, h;
    Plane plane;
} Target;

typedef struct {
    Frame light;
    float lut[256];
    int x0, y0;
} Soft;

typedef struct {
    Sweep sweep;
    float (*row)[4];
    Cover *cover;
    Bundle bundle;
} Scratch;
typedef struct {
    Target to;
    const Region *region;
    const Field *field;  // the source: one of these, or a plain colour
    const Mesh *mesh;
    float color[3];
    bool under;  // the colour is a background of the shading
    double alpha;
    Blend mode;
    const Soft *soft;
    Scratch *scratch;
    int deep;
    bool uniform_row;
} Brush;

// The same as channel() for three colours.
static inline void put_pixel(Byte *p, V4 c)
{
    c = low_of(high_of(c, (V4){0}), (V4){1, 1, 1, 1});
    I4 v = __builtin_convertvector(__builtin_convertvector(c, D4) * 255 + .5, I4);
    p[0] = (Byte)v[0];
    p[1] = (Byte)v[1];
    p[2] = (Byte)v[2];
}

// Inks between the colours and the alpha are knocked out.
static inline void plane_over(const Plane *t, Byte *p, BlendPixel s)
{
    float rest = (1 - s.a) / 255;
    int i = t->colors;
    if (i == 3) {
        p[0] = channel(s.r + rest * p[0]);
        p[1] = channel(s.g + rest * p[1]);
        p[2] = channel(s.b + rest * p[2]);
    } else if (i) p[0] = channel(.3f * s.r + .59f * s.g + .11f * s.b + rest * p[0]);
    for (; i < t->n - t->alpha; ++i) p[i] = channel(rest * p[i]);
    if (t->alpha) p[i] = channel(s.a + rest * p[i]);
}

static void compose(const Brush *b, int y, int x0, int x1, const float *cover, const float (*row)[4])
{
    size_t at = (size_t)y * (size_t)b->to.w + (size_t)x0;
    Byte *q = b->to.im ? b->to.im->data + 3 * at : NULL;
    if (q && b->mode == NORMAL && !b->soft && !b->under && b->alpha == 1.0 && row) {
        int n = x1 - x0;
        if (b->uniform_row) {
            V4 v;
            memcpy(&v, row[0], sizeof v);
            if (!(v[3] > 0)) return;
            if (v[3] >= 1.f - 1e-6f) {
                Byte solid[48];
                put_pixel(solid, v);
                bool gray = solid[0] == solid[1] && solid[0] == solid[2];
                if (!gray)
                    for (int k = 3; k < 48; k *= 2) memcpy(solid + k, solid, (size_t)k);
                int i = 0;
                while (i < n) {
                    if (cover[i] >= 1.f - 1e-6f) {
                        int j = i + 1;
                        while (j < n && cover[j] >= 1.f - 1e-6f) ++j;
                        int run = j - i;
                        Byte *dst = q + 3 * i;
                        if (gray) memset(dst, solid[0], (size_t)run * 3);
                        else {
                            while (run >= 16) {
                                memcpy(dst, solid, 48);
                                dst += 48;
                                run -= 16;
                            }
                            if (run) memcpy(dst, solid, (size_t)run * 3);
                        }
                        i = j;
                    } else {
                        float k = cover[i];
                        if (k > 0) {
                            V4 d = (V4){q[3 * i], q[3 * i + 1], q[3 * i + 2], 255} / 255.f;
                            put_pixel(q + 3 * i, v * k + d * (1 - k));
                        }
                        ++i;
                    }
                }
                return;
            }
        }
        for (int i = 0; i < n; ++i) {
            float k = cover[i];
            if (!(k > 0)) continue;
            V4 v;
            memcpy(&v, row[i], sizeof v);
            if (!(v[3] > 0)) continue;
            if (k >= 1.f - 1e-6f && v[3] >= 1.f - 1e-6f) {
                put_pixel(q + 3 * i, v);
                continue;
            }
            v *= k;
            V4 d = (V4){q[3 * i], q[3 * i + 1], q[3 * i + 2], 255} / 255.f;
            put_pixel(q + 3 * i, v + d * (1 - v[3]));
        }
        return;
    }
    BlendPixel *c = b->to.canvas ? b->to.canvas + at : NULL;
    const Plane *plane = &b->to.plane;
    const Byte *light = b->soft ? b->soft->light.data + 3 * ((size_t)(y - b->soft->y0) * (size_t)b->soft->light.w +
                                                             (size_t)(x0 - b->soft->x0))
                                : NULL;
    const V4 under = {b->color[0], b->color[1], b->color[2], 1};
    const bool bare = q && !light && !plane->at && b->mode == NORMAL;
    for (int i = 0; i < x1 - x0; ++i) {
        float k = cover[i] * (float)b->alpha;
        if (light) {
            const Byte *v = light + 3 * i;
            k *= b->soft->lut[(30 * v[0] + 59 * v[1] + 11 * v[2] + 50) / 100];
        }
        if (!(k > 0)) continue;
        V4 v = {0}, d;
        if (row) memcpy(&v, row[i], sizeof v);
        if (b->under) {
            v += under * (1 - v[3]);
            v[3] = 1;
        }
        v *= k;
        if (bare && v[3] == 1) {
            put_pixel(q + 3 * i, v);
            continue;
        }
        if (!(v[3] > 0)) continue;
        BlendPixel s;
        memcpy(&s, &v, sizeof s);
        if (plane->at) {
            plane_over(plane, plane->at + y * plane->stride + (ptrdiff_t)(x0 + i) * plane->n, s);
            continue;
        }
        if (c) memcpy(&d, c + i, sizeof d);
        else d = (V4){q[3 * i], q[3 * i + 1], q[3 * i + 2], 255} / 255.f;
        if (b->mode == NORMAL) d = v + d * (1 - v[3]);
        else {
            BlendPixel p;
            memcpy(&p, &d, sizeof p);
            p = blend_over(p, s, b->mode);
            memcpy(&d, &p, sizeof d);
        }
        if (c) memcpy(c + i, &d, sizeof d);
        else put_pixel(q + 3 * i, d);
    }
}

// The mean colours of a row of tiles of a mesh, whose first one starts at the
// row `top` of the page, premultiplied by the share that is covered.
static bool mesh_band(const Brush *b, Scratch *s, int top, float (*row)[4])
{
    const Region *r = b->region;
    const Mesh *g = b->mesh;
    Cover *t = s->cover;
    int width = r->x1 - r->x0;
    for (int tx = (r->x0 - g->x0) / WIDE; g->x0 + tx * WIDE < r->x1; ++tx) {
        int left = g->x0 + tx * WIDE;
        cover_start(t, r->x0 - left, r->y0 - top, r->x1 - left, r->y1 - top);
        t->single = true;
        if (!cover_tile(g, NULL, t, &s->bundle, tx, (top - g->y0) / WIDE)) return false;
        int from = left < r->x0 ? r->x0 - left : 0, to = left + WIDE < r->x1 ? WIDE : r->x1 - left;
        for (int y = 0; y < WIDE; ++y)
            for (int x = from; x < to; ++x) {
                V4 mean = t->part[y * WIDE + x].sum * (1.f / (AA * AA));
                memcpy(row[y * width + left + x - r->x0], &mean, sizeof mean);
            }
    }
    return true;
}

// Bands of adaptive height, or of the height of a tile of the mesh.
static bool brush_band(void *arg, int index, int slot)
{
    const Brush *b = arg;
    const Region *r = b->region;
    Scratch *s = b->scratch + slot;
    int deep = b->deep, origin = b->mesh ? b->mesh->y0 : 0;
    int top = origin + ((r->y0 - origin) / deep + index) * deep, width = r->x1 - r->x0;
    int y0 = top > r->y0 ? top : r->y0, y1 = top + deep < r->y1 ? top + deep : r->y1;
    bool source = b->field || b->mesh;
    if (source && !s->row) s->row = mem_new((size_t)width * (size_t)(b->mesh ? deep : 1), sizeof *s->row);
    if (b->mesh && !s->cover) s->cover = mem_zero(1, sizeof *s->cover);
    if ((source && !s->row) || (b->mesh && (!s->cover || !mesh_band(b, s, top, s->row)))) return false;
    if (!sweep_begin(r, &s->sweep, y0)) return false;
    for (int y = y0; y < y1; ++y) {
        if (!sweep_row(r, &s->sweep, y)) return false;
        const float *cover = s->sweep.cover;
        int from = s->sweep.from, to = s->sweep.to;
        while (from < to && !(cover[from] > 0)) ++from;
        while (from < to && !(cover[to - 1] > 0)) --to;
        if (from >= to) continue;
        float (*row)[4] = source ? s->row + (size_t)(b->mesh ? (y - top) * width : 0) + from : NULL;
        if (b->field && !field_row(b->field, slot, y, r->x0 + from, r->x0 + to, cover + from, row)) return false;
        compose(b, y, r->x0 + from, r->x0 + to, cover + from, (const float (*)[4])row);
    }
    return true;
}

static bool brush_paint(File *file, Brush *b)
{
    const Region *r = b->region;
    if (r->x0 >= r->x1 || r->y0 >= r->y1) return true;
    // Small marks are not worth waking the other threads. A circular shading takes many times as
    // long as a straight one, above all in an outline.
    const int type = b->field ? b->field->type : 0;
    const bool cheap = type == 2 || (type == 3 && !r->outlines);
    const int64_t area = (int64_t)(r->x1 - r->x0) * (r->y1 - r->y0);
    const int64_t least = type == 2 && !r->outlines ? 65536 : cheap || (!b->field && !b->mesh) ? 16384 : 1024;
    Pool *pool = area < least ? NULL : file_pool(file);
    int threads = pool ? pool_threads(pool) : 1, deep = b->mesh ? WIDE : TILE, origin = b->mesh ? b->mesh->y0 : 0;
    // Rows that cost little go in deeper bands. What a function costs differs from row to row.
    if (cheap || (!b->mesh && !b->field)) {
        const int rows = r->y1 - r->y0, w = r->x1 - r->x0, by_area = (32768 + w - 1) / w,
                  by_rows = rows / (threads * 6);
        const int most = by_area > by_rows ? by_area : by_rows;
        if (most > deep) deep = most > 64 ? 64 : most;
    }
    b->deep = deep;
    b->uniform_row = b->field && b->field->type == 2 &&
                     (b->field->inverse.a * b->field->delta.x + b->field->inverse.b * b->field->delta.y == 0.);
    b->scratch = mem_zero((size_t)threads, sizeof *b->scratch);
    bool ok = b->scratch && parallel(pool, (r->y1 - origin + deep - 1) / deep - (r->y0 - origin) / deep, brush_band, b);
    for (int i = 0; b->scratch && i < threads; ++i) {
        Scratch *s = b->scratch + i;
        sweep_drop(&s->sweep);
        mem_free(s->row);
        if (s->cover) mem_free(s->cover->more);
        mem_free(s->cover);
        mem_free(s->bundle.v);
    }
    mem_free(b->scratch);
    return ok;
}

// What cuts a shading off takes whole pixels if it is a box, but its own ends do not.
static bool region_clip(Region *r, Path path, Matrix m, bool even)
{
    Box b;
    if (!matrix_ok(m) || !axial(m) || !path_box(path, &b)) return region_outline(r, path, m, even);
    r->box = intersect(r->box, clip_area(m, b));
    return true;
}

// The clips in force for a paint, and for a pattern the shape it fills.
static bool region_clips(Region *r, const Placed *op, bool shape)
{
    const Draw *d = op->draw;
    int budget = 1 << 14;
    for (const Clip *c = d->clip; c; c = c->parent)
        if (--budget < 0 || !region_clip(r, c->path, concat(op->base, c->ctm), c->even)) return false;
    if (!shape) return true;
    if (d->kind == FILL) return region_clip(r, d->path, op->ctm, d->even);
    if (d->kind != STROKE) return false;
    Builder outline = {0};
    bool ok = stroke_outline(&outline, d->path, op->ctm, d->pen, .03) &&
              (!outline.n || region_outline(r, view_path(&outline), IDENTITY, false));
    if (!outline.n) r->box = (Box){0};
    clear_path(&outline);
    return ok;
}

static bool region_bounds(File *file, Region *r, Obj shading, Matrix ctm)
{
    Obj v = get(file, shading, "BBox");
    if (!v.kind) return true;
    double b[4];
    if (number_list(file, v, b, 4) != 4) return false;
    Vertex q[4] = {{{b[0], b[1]}, MOVE}, {{b[2], b[1]}, LINE}, {{b[2], b[3]}, LINE}, {{b[0], b[3]}, LINE}};
    return region_clip(r, (Path){q, 4}, ctm, false);
}

// Two inputs for a shading that has only one parameter, a function whose plane
// is squeezed to a line, or a mesh whose numbers have no bits: nothing can be
// painted.
static bool impossible(File *file, Obj d, double type, Matrix ctm)
{
    Matrix m, inverse;
    if (type == 1) return read_matrix(get(file, d, "Matrix"), &m) && matrix_ok(m) && !invert(concat(ctm, m), &inverse);
    Obj bits = get(file, d, "BitsPerCoordinate");
    if (type >= 4 && bits.kind == NUMBER && !bits.num) return true;
    Obj fn = get(file, d, "Function"), domain = get(file, fn, "Domain");
    return fn.kind == DICT && domain.kind == ARRAY && item(domain, 2).kind;
}

// Paint a shading through a closed region. Only a pattern has a background.
// The operator sh ignores it.
// `made` can hold the shading, loaded for any other place.
static bool paint_source(File *file, Brush *b, Region *r, Obj d, Matrix ctm, bool pattern, const Field *made)
{
    Frame size = {.w = b->to.w, .h = b->to.h};
    Arena arena = {0};
    Field field = {0};
    Mesh mesh = {0};
    double type = get(file, d, "ShadingType").num;
    Obj back = pattern ? get(file, d, "Background") : (Obj){0};
    bool ok = true;
    if (back.kind) {
        Tint t;
        double v[MAX_PARTS];
        ok = tint_load(&t, &arena, file, d,
                       type == 1  ? 2
                       : type < 4 ? 1
                                  : 0) &&
             number_list(file, back, v, t.parts) == t.parts;
        t.fn = NULL;
        ok = ok && tint_try(&t, v, b->color);
        b->under = true;
    }
    if (ok && impossible(file, d, type, ctm)) ok = !b->under || brush_paint(file, b);
    else if (ok) {
        if (type >= 4) {
            ok = mesh_load(&mesh, file, d, ctm, r->x0, r->y0, r->x1, r->y1);
            b->mesh = &mesh;
            if (ok && !b->under) {
                r->box = intersect(r->box, mesh_box(&mesh));
                ok = region_close(r, &size);
            }
        } else {
            if (made && made->type) {
                field = *made;
                field.ctm = ctm;
                ok = invert(ctm, &field.inverse);
            } else ok = field_load(&field, &arena, file, d, ctm);
            b->field = &field;
            if (ok && !b->under) ok = field_ends(&field, r) && region_close(r, &size);
        }
        if (ok && b->field) field_ahead(&field, &arena, file_pool(file), r);
        if (ok) ok = brush_paint(file, b);
    }
    b->field = NULL;
    b->mesh = NULL;
    field_drop(&field);
    mesh_drop(&mesh);
    reset(&arena);
    return ok;
}

static bool soft_mask(File *file, Soft *s, Ink ink, Matrix base, int x0, int y0, int w, int h);

// Many marks of a page often share a shading. What the last mark used stays
// until another shading comes. A mesh is loaded for the whole page then, so that
// it has to come at the same place twice before.
typedef struct {
    Obj dict;
    double type;
    int uses;
    bool simple;  // no background and no box
    Matrix ctm;
    Field field;
    Mesh mesh;
    Arena arena;
} Last;

static void last_drop(Last *l)
{
    field_drop(&l->field);
    mesh_drop(&l->mesh);
    reset(&l->arena);
    *l = (Last){0};
}

// Give the brush a source that is at hand.
static bool last_source(Last *l, File *file, Brush *b, Obj d, Matrix ctm, Field *field)
{
    if (!l->uses || d.raw.data != l->dict.raw.data || d.raw.len != l->dict.raw.len || d.id != l->dict.id) {
        last_drop(l);
        l->dict = d;
        l->type = get(file, d, "ShadingType").num;
        l->simple = l->type >= 2 && l->type <= 7 && !get(file, d, "BBox").kind && !get(file, d, "Background").kind &&
                    !impossible(file, d, l->type, ctm);
    }
    bool moved = memcmp(&l->ctm, &ctm, sizeof ctm) != 0;
    l->ctm = ctm;
    if (++l->uses < 3 || !l->simple) return false;
    if (l->type < 4) {
        if (!l->field.type) l->simple = field_load(&l->field, &l->arena, file, d, ctm);
        *field = l->field;
        field->ctm = ctm;
        if (l->simple && invert(ctm, &field->inverse)) b->field = field;
        return b->field != NULL;
    }
    if (moved) {
        mesh_drop(&l->mesh);
        l->mesh = (Mesh){0};
        return false;
    }
    if (!l->mesh.w) l->simple = mesh_load(&l->mesh, file, d, ctm, 0, 0, b->to.w, b->to.h);
    if (l->simple) b->mesh = &l->mesh;
    return l->simple;
}

static bool paint_shading(File *file, Target to, const Placed *op, Obj d, Matrix ctm, bool pattern, Last *last)
{
    Ink ink = op->draw->ink;
    Region r = {.box = op->bounds};
    Frame size = {.w = to.w, .h = to.h};
    Soft soft = {0};
    Brush b = {.to = to, .region = &r, .alpha = ink.alpha, .mode = ink.mode};
    Field field = {0};
    Arena arena = {0};
    bool ready = last && last_source(last, file, &b, d, ctm, &field);
    bool ok = region_clips(&r, op, pattern) && (ready || region_bounds(file, &r, d, ctm)) && region_close(&r, &size);
    if (ok && r.x0 < r.x1) {
        if (ready) {
            if (b.mesh) r.box = intersect(r.box, mesh_box(b.mesh));
            else ok = field_ends(&field, &r);
            ok = ok && region_close(&r, &size);
        }
        if (ok && r.x0 < r.x1) {
            if (ink.mask) {
                ok = soft_mask(file, &soft, ink, op->base, r.x0, r.y0, r.x1 - r.x0, r.y1 - r.y0);
                b.soft = &soft;
            }
            if (ok && ready && b.field) field_ahead(&field, &arena, file_pool(file), &r);
            if (ok && ready) ok = brush_paint(file, &b);
            else if (ok) ok = paint_source(file, &b, &r, d, ctm, pattern, NULL);
        }
    }
    reset(&arena);
    mem_free(soft.light.data);
    region_drop(&r);
    return ok;
}

bool shade_layer(File *file, Frame *im, const Placed *op)
{
    return paint_shading(file, (Target){.im = im, .w = im->w, .h = im->h}, op, op->draw->resource, op->ctm, false,
                         NULL);
}

bool shade_window(File *file, BlendPixel *out, int w, int h, const Placed *op, Obj shading, Matrix ctm, bool pattern)
{ return paint_shading(file, (Target){.canvas = out, .w = w, .h = h}, op, shading, ctm, pattern, NULL); }

struct ShadeStrip {
    Region region;
    Field field;  // of type 0 if there is nothing but the colour below
    Obj of;
    float color[3];
    bool under, shared;  // shared: another one drops the field
};

void shade_strip_drop(ShadeStrip *s)
{
    if (!s) return;
    if (!s->shared) field_drop(&s->field);
    region_drop(&s->region);
}

static bool strip_prepare(ShadeStrip *s, File *file, Arena *arena, const Placed *op, Obj d, Matrix ctm, bool pattern,
                          int w, int h, const ShadeStrip *like)
{
    const Frame size = {.w = w, .h = h};
    const double type = get(file, d, "ShadingType").num;
    const Obj back = pattern ? get(file, d, "Background") : (Obj){0};
    Region *r = &s->region;
    if (!(type == 1 || type == 2 || type == 3) || w <= 0 || h <= 0) return false;
    r->box = op->bounds;
    if (!region_clips(r, op, pattern) || !region_bounds(file, r, d, ctm) || !region_close(r, &size)) return false;
    if (r->x0 >= r->x1 || r->y0 >= r->y1) return true;
    if (back.kind) {
        Tint t;
        double v[MAX_PARTS];
        if (!tint_load(&t, arena, file, d, type == 1 ? 2 : 1) || number_list(file, back, v, t.parts) != t.parts)
            return false;
        t.fn = NULL;
        if (!tint_try(&t, v, s->color)) return false;
        s->under = true;
    }
    if (impossible(file, d, type, ctm)) {
        if (!s->under) r->x1 = r->x0;
        return true;
    }
    s->shared = like && like->of.raw.data == d.raw.data && like->of.raw.len == d.raw.len && like->of.id == d.id &&
                field_again(&s->field, &like->field, file, ctm);
    if (!s->shared && !field_load(&s->field, arena, file, d, ctm)) return false;
    if (!s->under && (!field_ends(&s->field, r) || !region_close(r, &size))) return false;
    field_ahead(&s->field, arena, file_pool(file), r);
    return true;
}

// A page can have thousands of them at a time, each with the sides of all its clips. Few are left in a small box.
static void keep_only(Buffer *b)
{
    Byte *p = b->len ? mem_resize(b->data, b->len, 1) : NULL;
    if (!b->len) discard(b);
    if (!p) return;
    b->data = p;
    b->cap = b->len;
}

ShadeStrip *shade_strip_prepare(File *file, Arena *arena, const Placed *op, Obj d, Matrix ctm, bool pattern, int w,
                                int h, const ShadeStrip *last[LAST_SHADES])
{
    ShadeStrip *s = take(arena, 1, sizeof *s);
    if (!s) return NULL;
    *s = (ShadeStrip){.of = d};
    const ShadeStrip **place = last + (uintptr_t)d.raw.data / 16 % LAST_SHADES;
    if (strip_prepare(s, file, arena, op, d, ctm, pattern, w, h, *place)) {
        if (s->field.type) *place = s;
        keep_only(&s->region.sides);
        keep_only(&s->region.level);
        return s;
    }
    shade_strip_drop(s);
    return NULL;
}

bool shade_strip_paint(const ShadeStrip *s, BlendPixel *out, int slot, int wx, int wy, int ww, int wh)
{
    const Region *r = &s->region;
    const int x0 = wx > r->x0 ? wx : r->x0, x1 = wx + ww < r->x1 ? wx + ww : r->x1, y0 = wy > r->y0 ? wy : r->y0,
              y1 = wy + wh < r->y1 ? wy + wh : r->y1;
    const V4 under = {s->color[0], s->color[1], s->color[2], 1};
    memset(out, 0, (size_t)ww * (size_t)wh * sizeof *out);
    if (x0 >= x1 || y0 >= y1) return true;
    Sweep sweep = {0};
    float (*row)[4] = mem_new((size_t)(x1 - x0), sizeof *row);
    bool ok = row && sweep_begin(r, &sweep, y0);
    for (int y = y0; ok && y < y1 && (ok = sweep_row(r, &sweep, y)); ++y) {
        const float *cover = sweep.cover - r->x0;
        int from = x0 > r->x0 + sweep.from ? x0 : r->x0 + sweep.from, to = x1 < r->x0 + sweep.to ? x1 : r->x0 + sweep.to;
        while (from < to && !(cover[from] > 0)) ++from;
        while (from < to && !(cover[to - 1] > 0)) --to;
        if (from >= to) continue;
        if (!s->field.type) memset(row, 0, (size_t)(to - from) * sizeof *row);
        else if (!(ok = field_row(&s->field, slot, y, from, to, cover + from, row))) break;
        BlendPixel *line = out + (size_t)(y - wy) * (size_t)ww + (from - wx);
        for (int i = 0; i < to - from; ++i) {
            V4 v;
            memcpy(&v, row[i], sizeof v);
            if (s->under) v += under * (1 - v[3]);
            v *= cover[from + i];
            memcpy(line + i, &v, sizeof v);
        }
    }
    sweep_drop(&sweep);
    mem_free(row);
    return ok;
}

// Path coordinates follow the current transform. The matrix of a pattern is
// relative to the space of the program that the pattern is used in.
bool shade_pattern(File *file, Frame *im, const Placed *op)
{
    const Program *p = op->draw->ink.pattern;
    return paint_shading(file, (Target){.im = im, .w = im->w, .h = im->h}, op, p->shading, concat(op->base, p->matrix),
                         true, NULL);
}

// The luminosity or alpha of a mask group at every pixel. blend.c knows the
// groups of plain paths. Groups with shadings are drawn here, on the colour
// that /BC gives, or black.
static bool soft_mask(File *file, Soft *s, Ink ink, Matrix base, int x0, int y0, int w, int h)
{
    s->x0 = x0;
    s->y0 = y0;
    base.e -= x0;
    base.f -= y0;
    s->light = (Frame){.w = w, .h = h, .data = mem_zero((size_t)w * (size_t)h, 3)};
    if (!s->light.data) return false;
    bool shaded = false;
    for (const Draw *d = ink.mask->first; d; d = d->next) shaded |= d->kind == SHADING || d->ink.pattern;
    if (!shaded) return blend_mask(file, &s->light, ink, base, s->lut);
    const Program *p = ink.mask;
    if (ink.mask_options) return false;
    Matrix m = concat(base, concat(ink.mask_ctm, p->matrix));
    if (!p->group || p->knockout || !matrix_ok(m) || !axial(m)) return false;
    for (int i = 0; i < 256; ++i) s->lut[i] = (float)i / 255;
    Box box = intersect(mapped_box(m, p->box), (Box){0, 0, w, h});
    if (!nonempty(box)) return true;
    for (const Draw *d = p->first; d; d = d->next) {
        Placed op = {d, concat(m, d->ctm), m, box};
        if (d->ink.mode != NORMAL || d->ink.mask || !matrix_ok(op.ctm)) return false;
        bool ok = d->kind == SHADING                     ? shade_layer(file, &s->light, &op)
                  : d->kind != FILL && d->kind != STROKE ? false
                  : !d->ink.pattern ? paint(file_pool(file), &s->light, &op, 1, false)
                                    : d->ink.pattern->shading.kind && shade_pattern(file, &s->light, &op);
        if (!ok) return false;
    }
    return true;
}

// ---- Stacks of meshes ---------------------------------------------------

// Meshes on top of each other are composed in every sample, so the edge that
// two of them share, or a mesh and the mask that repeats it, leaves no trace.

typedef struct {
    int color, mask;
    Box bounds, mask_bounds;
    Blend mode;
    double alpha;
} Layer;

static bool is_mesh(File *file, Obj d)
{
    double type = get(file, d, "ShadingType").num;
    return type >= 4 && type <= 7 && !field(d, "BBox").kind;
}

// The clips and the blending of a layer, and the mesh that masks it, if any.
static bool layer_open(Layer *layer, const Placed *op, Obj *mask, Matrix *at)
{
    const Draw *d = op->draw;
    Box clip;
    *mask = (Obj){0};
    if (d->kind != SHADING || d->ink.mask_options || !rectangular_clip(op, &clip)) return false;
    *layer = (Layer){.mask = -1, .bounds = clip, .mode = d->ink.mode, .alpha = d->ink.alpha};
    const Program *p = d->ink.mask;
    if (!p) return true;
    const Draw *mark = p->first;
    if (!p->group || !mark || mark->next || mark->kind != SHADING || mark->clip || !plain(mark->ink)) return false;
    Matrix m = concat(op->base, concat(d->ink.mask_ctm, p->matrix));
    if (!matrix_ok(m) || !axial(m)) return false;
    layer->mask_bounds = mapped_box(m, p->box);
    *mask = mark->resource;
    *at = concat(m, mark->ctm);
    return true;
}

static inline bool inside(Box b, double x, double y) { return x >= b.x0 && x < b.x1 && y >= b.y0 && y < b.y1; }

// ---- Mixing the layers of a pixel ---------------------------------------

typedef struct {
    Matrix ctm;
    Obj dict;
    Mesh mesh;
    int sheet;  // the number of the sheet that has it, or -1
} Grid;
typedef struct {
    Target to;
    bool finish;
    const BlendPixel *backdrop;
    int tx, ty, ngrids, nsheets, nlayers;
    int left, top, wide;  // the tiles where something is
    Grid grids[MAX_LAYERS];
    Sheet sheets[MAX_SHEETS];
    Layer layers[MAX_LAYERS];
    size_t covers;  // for each thread, at most MAX_COVERS
    Cover *cover;
    Bundle *bundle;  // one for each thread
} Fabric;

// What one tile shows. Meshes that lie over each other, each hiding what is
// under it, make one layer here and share a cover.
typedef struct {
    Cover *cover;
    bool bare[MAX_COVERS];     // nothing in this tile
    Layer layers[MAX_LAYERS];  // with the numbers of covers instead of grids
    int nlayers, ncovers;
    int at;  // the pixel
    uint64_t inside[MAX_LAYERS];
    const V4 *color[MAX_COVERS];
    V4 mean[MAX_COVERS], under, sum;
} Mix;

// All layers over one backdrop, premultiplied. A bit of `off` hides a layer.
static V4 layers_over(const Layer *layers, int n, const V4 *const *color, V4 c, unsigned off)
{
    for (int k = 0; k < n; ++k) {
        const Layer *l = layers + k;
        const V4 *q = color[l->color], *m = l->mask < 0 ? NULL : color[l->mask];
        if (!q || off >> k & 1 || (l->mask >= 0 && !m)) continue;
        float a = (float)l->alpha;
        if (m) a *= .3f * (*m)[0] + .59f * (*m)[1] + .11f * (*m)[2];
        if (a <= 0) continue;
        V4 s = *q * a;
        if (c[3] <= 0) c = s;
        else if (l->mode == NORMAL) c = s + c * (1 - a);
        else if (l->mode == MULTIPLY) c = s * (1 - c[3]) + c * (1 - a) + s * c;
        else {
            BlendPixel p = blend_over((BlendPixel){c[0], c[1], c[2], c[3]}, (BlendPixel){s[0], s[1], s[2], a}, l->mode);
            c = (V4){p.r, p.g, p.b, p.a};
        }
    }
    return c;
}

// Split the samples of a pixel by the clips of the layers, then by the parts
// of each mesh, and mix every combination that occurs.
static void mix(Mix *m, int level, uint64_t samples, unsigned off)
{
    if (!samples) return;
    if (level < m->nlayers) {
        mix(m, level + 1, samples & m->inside[level], off);
        mix(m, level + 1, samples & ~m->inside[level], off | 1u << level);
        return;
    }
    int k = level - m->nlayers;
    if (k == m->ncovers) {
        V4 c = layers_over(m->layers, m->nlayers, m->color, m->under, off);
        m->sum += (float)__builtin_popcountll(samples) * (c + (1 - c[3]));
        return;
    }
    const Cover *t = m->cover + k;
    for (const Part *p = t->part + m->at; !m->bare[k] && p->mask; p = t->more + p->next) {
        uint64_t in = samples & p->mask;
        if (in) {
            m->mean[k] = p->sum / p->sum[3];
            m->color[k] = m->mean + k;
            mix(m, level + 1, in, off);
            samples &= ~p->mask;
        }
        if (p->next < 0) break;
    }
    m->color[k] = NULL;
    mix(m, level + 1, samples, off);
}

// The samples of a pixel in a box, as bits.
static uint64_t samples_in(Box b, int x, int y)
{
    uint64_t bitmap = 0;
    for (int j = 0; j < AA; ++j)
        for (int i = 0; i < AA; ++i)
            if (inside(b, x + (i + .5) / AA, y + (j + .5) / AA)) bitmap |= UINT64_C(1) << (j * AA + i);
    return bitmap;
}

// What is under the meshes at a pixel.
static inline V4 ground(const Fabric *f, size_t at)
{
    const Byte *p = f->to.im->data + 3 * at;
    V4 c = {p[0], p[1], p[2], 255};
    if (!f->finish) return c / 255.f;
    if (!f->backdrop) return (V4){0};
    memcpy(&c, f->backdrop + at, sizeof c);
    return c;
}

// Paint a mesh into a cover, below what is there already.
static bool cover_grid(const Fabric *f, const Grid *g, Mix *m, int which, bool single, int job, int slot)
{
    int tx = job % f->tx, ty = job / f->tx;
    const Sheet *sheet = g->sheet < 0 ? NULL : f->sheets + g->sheet;
    const Spread *s = sheet ? &sheet->spread : &g->mesh.spread;
    if (s->first[job] == s->first[job + 1]) return true;
    if (m->bare[which]) {
        cover_start(m->cover + which, 0, 0, f->to.w - tx * WIDE, f->to.h - ty * WIDE);
        m->cover[which].single = single;
        m->bare[which] = false;
    }
    return cover_tile(sheet ? NULL : &g->mesh, sheet, m->cover + which, f->bundle + slot, tx, ty);
}

static bool fabric_tile(void *ctx, int job, int slot)
{
    const Fabric *f = ctx;
    job = (f->top + job / f->wide) * f->tx + f->left + job % f->wide;
    int tx = job % f->tx, ty = job / f->tx, x0 = tx * WIDE, y0 = ty * WIDE, w = f->to.w, h = f->to.h;
    int wide = w - x0 < WIDE ? w - x0 : WIDE, high = h - y0 < WIDE ? h - y0 : WIDE;
    Mix m = {.cover = f->cover + (size_t)slot * f->covers};
    const Box tile = {x0, y0, x0 + wide, y0 + high};
    int own[MAX_LAYERS], of[MAX_LAYERS];  // the cover of a grid, and the layer here of each layer
    bool whole = true, solid = false;     // no clip crosses the tile
    for (int k = 0; k < f->ngrids; ++k) own[k] = -1;
    for (int k = 0; k < f->nlayers; ++k) {
        const Layer *l = f->layers + k;
        bool in = contains(l->bounds, tile) && (l->mask < 0 || contains(l->mask_bounds, tile)), over = solid;
        solid = in && l->mode == NORMAL && l->alpha >= 1 && l->mask < 0;
        whole = whole && in;
        if (solid && over) {
            of[k] = m.nlayers - 1;
            continue;
        }
        of[k] = m.nlayers;
        m.layers[m.nlayers++] = *l;
    }
    for (int k = 0; k < f->nlayers; ++k) {
        Layer *l = m.layers + of[k];
        if (k && of[k] == of[k - 1]) continue;
        int *color = own + l->color, *mask = l->mask < 0 ? NULL : own + l->mask;
        if (k + 1 < f->nlayers && of[k + 1] == of[k]) l->color = m.ncovers++;
        else l->color = *color = *color < 0 ? m.ncovers++ : *color;
        if (mask) l->mask = *mask = *mask < 0 ? m.ncovers++ : *mask;
    }
    // With one layer that needs no blend mode only the mean counts.
    const Layer *low = m.layers;
    bool single = whole && m.nlayers == 1 && low->mode == NORMAL && low->mask < 0;
    for (int k = 0; k < m.ncovers; ++k) m.bare[k] = true;
    for (int k = f->nlayers - 1; k >= 0; --k) {
        const Layer *l = f->layers + k, *to = m.layers + of[k];
        bool shared = to->color != own[l->color];
        if ((shared || m.bare[to->color]) && !cover_grid(f, f->grids + l->color, &m, to->color, single, job, slot))
            return false;
        if (l->mask >= 0 && m.bare[to->mask] && !cover_grid(f, f->grids + l->mask, &m, to->mask, false, job, slot))
            return false;
    }
    if (single && m.bare[0] && !f->finish) return true;
    for (int k = 0; k < m.nlayers; ++k) m.inside[k] = UINT64_MAX;
    for (int y = 0; y < high; ++y)
        for (int x = 0; x < wide; ++x) {
            size_t at = (size_t)(y0 + y) * (size_t)w + (size_t)(x0 + x);
            Byte *dst = f->to.im->data + 3 * at;
            m.at = y * WIDE + x;
            if (single) {
                if (!f->finish && !m.cover->part[m.at].mask) continue;
                V4 c = m.bare[0] ? (V4){0} : m.cover->part[m.at].sum * ((float)low->alpha / (AA * AA));
                if (c[3] < 1) {
                    V4 g = ground(f, at);
                    c += (g + (1 - g[3])) * (1 - c[3]);
                }
                put_pixel(dst, c);
                continue;
            }
            m.under = ground(f, at);
            m.sum = (V4){0};
            for (int k = 0; !whole && k < m.nlayers; ++k) {
                const Layer *l = m.layers + k;
                m.inside[k] = samples_in(l->bounds, x0 + x, y0 + y);
                if (l->mask >= 0) m.inside[k] &= samples_in(l->mask_bounds, x0 + x, y0 + y);
            }
            bool plain = whole;  // one colour of each mesh in the whole pixel
            for (int k = 0; plain && k < m.ncovers; ++k) {
                m.color[k] = NULL;
                if (m.bare[k]) continue;
                const Part *p = m.cover[k].part + m.at;
                plain = !~p->mask;
                m.mean[k] = p->sum * (1.f / (AA * AA));
                m.color[k] = m.mean + k;
            }
            if (plain) {
                V4 c = layers_over(m.layers, m.nlayers, m.color, m.under, 0);
                put_pixel(dst, c + (1 - c[3]));
                continue;
            }
            mix(&m, 0, UINT64_MAX, 0);
            put_pixel(dst, m.sum / (AA * AA));
        }
    return true;
}

static int fabric_grid(Fabric *f, Spool *spool, File *file, Obj d, Matrix m)
{
    if (!d.id || !matrix_ok(m) || !is_mesh(file, d)) return -1;
    for (int i = 0; i < f->ngrids; ++i)
        if (d.raw.data == f->grids[i].dict.raw.data && !memcmp(&m, &f->grids[i].ctm, sizeof m)) return i;
    if (f->ngrids == MAX_LAYERS) return -1;
    Grid *g = f->grids + f->ngrids;
    *g = (Grid){.ctm = m, .dict = d, .sheet = -1};
    if (f->nsheets < MAX_SHEETS && sheet_open(f->sheets + f->nsheets, spool + f->nsheets, file, d, m, f->to.w, f->to.h))
        g->sheet = f->nsheets++;
    return f->ngrids++;
}

// Paint nothing but meshes, over what is there, or for `finish` over the
// backdrop or white.
static bool fabric_paint(File *file, Frame *im, const Placed *ops, int count, bool finish, const BlendPixel *backdrop)
{
    if (count > MAX_LAYERS) return false;
    Fabric *f = mem_zero(1, sizeof *f);
    if (!f) return false;
    Spool spool[MAX_SHEETS] = {{0}};
    f->to = (Target){.im = im, .w = im->w, .h = im->h};
    f->finish = finish;
    f->backdrop = backdrop;
    f->tx = (im->w + WIDE - 1) / WIDE;
    f->ty = (im->h + WIDE - 1) / WIDE;
    Pool *pool = file_pool(file);
    size_t threads = (size_t)pool_threads(pool);
    bool ok = true;
    for (int i = 0; ok && i < count; ++i) {
        Layer *l = f->layers + f->nlayers++;
        Obj mask;
        Matrix m;
        ok = layer_open(l, ops + i, &mask, &m);
        if (ok && mask.kind) ok = (l->mask = fabric_grid(f, spool, file, mask, m)) >= 0;
        if (ok) ok = (l->color = fabric_grid(f, spool, file, ops[i].draw->resource, ops[i].ctm)) >= 0;
    }
    if (ok && f->nsheets && !(read_sheets(spool, f->nsheets, pool) && sort_sheets(f->sheets, f->nsheets, pool)))
        for (int i = 0; i < f->ngrids; ++i) f->grids[i].sheet = -1;
    for (int i = 0; i < f->nsheets; ++i) discard(&spool[i].own);
    // Many large meshes are better loaded one after another.
    size_t vertices = 0;
    for (int i = 0; ok && i < f->ngrids; ++i) {
        Grid *g = f->grids + i;
        if (g->sheet < 0) ok = mesh_load(&g->mesh, file, g->dict, g->ctm, 0, 0, im->w, im->h);
        vertices += (size_t)g->mesh.node_count;
        ok = ok && (i < MAX_SHEETS || vertices < 1u << 23);
    }
    f->covers = (size_t)(f->nlayers + f->ngrids);
    if (ok) {
        f->cover = mem_zero(threads * f->covers, sizeof *f->cover);
        f->bundle = mem_zero(threads, sizeof *f->bundle);
        ok = f->cover && f->bundle;
        Area a = {0, 0, (int16_t)(im->w - 1), (int16_t)(im->h - 1)};
        for (int i = 0; !finish && i < f->ngrids; ++i) {
            const Grid *g = f->grids + i;
            Area b = g->sheet < 0 ? g->mesh.spread.all : f->sheets[g->sheet].spread.all;
            if (!i) {
                a = b;
                continue;
            }
            if (b.x0 < a.x0) a.x0 = b.x0;
            if (b.y0 < a.y0) a.y0 = b.y0;
            if (b.x1 > a.x1) a.x1 = b.x1;
            if (b.y1 > a.y1) a.y1 = b.y1;
        }
        f->left = a.x0 / WIDE;
        f->top = a.y0 / WIDE;
        f->wide = a.x1 / WIDE - f->left + 1;
        int tiles = f->wide * (a.y1 / WIDE - f->top + 1);
        // Small marks are not worth waking the other threads.
        if (ok && a.x1 >= a.x0) ok = parallel(tiles < 16 ? NULL : pool, tiles, fabric_tile, f);
    }
    for (size_t i = 0; f->cover && i < threads * f->covers; ++i) mem_free(f->cover[i].more);
    for (size_t i = 0; f->bundle && i < threads; ++i) mem_free(f->bundle[i].v);
    for (int i = 0; i < f->nsheets; ++i) sheet_drop(f->sheets + i);
    for (int i = 0; i < f->ngrids; ++i) mesh_drop(&f->grids[i].mesh);
    mem_free(f->cover);
    mem_free(f->bundle);
    mem_free(f);
    return ok;
}

// ---- What is left of a page after its first mesh ------------------------

static bool paint_solid(File *file, Target to, const Placed *op)
{
    Ink ink = op->draw->ink;
    Region r = {.box = op->bounds};
    Soft soft = {0};
    Frame size = {.w = to.w, .h = to.h};
    Brush b = {.to = to,
               .region = &r,
               .alpha = ink.alpha,
               .mode = ink.mode,
               .under = true,
               .color = {(float)ink.color.r, (float)ink.color.g, (float)ink.color.b}};
    bool ok = region_clips(&r, op, true) && region_close(&r, &size);
    if (ok && r.x0 < r.x1) {
        if (ink.mask) {
            ok = soft_mask(file, &soft, ink, op->base, r.x0, r.y0, r.x1 - r.x0, r.y1 - r.y0);
            b.soft = &soft;
        }
        if (ok) ok = brush_paint(file, &b);
    }
    mem_free(soft.light.data);
    region_drop(&r);
    return ok;
}

// Put a mesh with plain colours on top of others.
static bool heap_join(Mesh *g, const Mesh *one, const Box *clip)
{
    if (clip) {
        if (g->cut_count == g->cut_room) {
            int room = g->cut_room ? 2 * g->cut_room : 64;
            Box *v = mem_resize(g->cuts, (size_t)room, sizeof *v);
            if (!v) return false;
            g->cuts = v;
            g->cut_room = room;
        }
        g->cuts[g->cut_count++] = *clip;
    }
    int nodes = g->node_count, band = g->spread.count ? g->swatches[g->spread.count - 1].band + 1 : 0;
    if (nodes + one->node_count > g->node_room) {
        int room = g->node_room ? g->node_room : 4096;
        while (room < nodes + one->node_count) room *= 2;
        Node *v = mem_resize(g->nodes, (size_t)room, sizeof *v);
        if (!v) return false;
        g->nodes = v;
        g->node_room = room;
    }
    for (int i = 0; i < one->node_count; ++i) {
        Node n = one->nodes[i];
        H4 raw;
        memcpy(&raw, n.c, sizeof raw);
        V4 c = (one->lo + one->k * __builtin_convertvector(raw, V4)) * 65535 + .5f;
        c[3] = 0;
        raw = __builtin_convertvector(__builtin_convertvector(c, I4), H4);
        memcpy(n.c, &raw, sizeof raw);
        g->nodes[nodes + i] = n;
    }
    g->node_count = nodes + one->node_count;
    for (int i = 0; i < one->spread.count; ++i) {
        Swatch w = one->swatches[i];
        w.node += nodes;
        if (!w.right) w.down += nodes;  // the centre of a fan
        w.band += band;
        w.cut = clip ? g->cut_count : 0;
        if (!add_swatch(g, w)) return false;
    }
    return true;
}

// Opaque meshes that follow each other are one mesh, in which the later ones
// hide what is under them. It is painted once, front to back, and has no seam
// where two of them meet.
enum { HEAP = 1 << 20 };  // vertices, then they are painted
typedef struct {
    File *file;
    Target to;
    Mesh mesh;  // 16 bits for each of three colours
    int threads;
    Cover **cover;  // of each thread
    Bundle *bundle;
} Heap;

static void heap_empty(Heap *h)
{
    mesh_drop(&h->mesh);
    h->mesh = (Mesh){
        .w = h->to.w, .h = h->to.h, .lo = {0, 0, 0, 1}, .k = {1.f / 65535, 1.f / 65535, 1.f / 65535, 0}, .kind = PLAIN};
}

static void heap_drop(Heap *h)
{
    heap_empty(h);
    for (int i = 0; h->cover && i < h->threads; ++i) {
        if (h->cover[i]) mem_free(h->cover[i]->more);
        mem_free(h->cover[i]);
    }
    for (int i = 0; h->bundle && i < h->threads; ++i) mem_free(h->bundle[i].v);
    mem_free(h->cover);
    mem_free(h->bundle);
}

static bool heap_tile(void *ctx, int job, int slot)
{
    const Heap *h = ctx;
    const Mesh *g = &h->mesh;
    const Spread *s = &g->spread;
    const Area a = s->all;
    int wide = a.x1 / WIDE - a.x0 / WIDE + 1, tx = a.x0 / WIDE + job % wide, ty = a.y0 / WIDE + job / wide,
        tile = ty * s->tx + tx;
    if (s->first[tile] == s->first[tile + 1]) return true;
    if (!h->cover[slot] && !(h->cover[slot] = mem_zero(1, sizeof(Cover)))) return false;
    Cover *t = h->cover[slot];
    int x0 = tx * WIDE, y0 = ty * WIDE;
    cover_start(t, 0, 0, g->w - x0, g->h - y0);
    t->single = true;
    if (!cover_tile(g, NULL, t, h->bundle + slot, tx, ty)) return false;
    for (int y = 0; y < WIDE && y0 + y < g->h; ++y)
        for (int x = 0; x < WIDE && x0 + x < g->w; ++x) {
            const Part *p = t->part + y * WIDE + x;
            if (!p->mask) continue;
            size_t at = (size_t)(y0 + y) * (size_t)g->w + (size_t)(x0 + x);
            V4 c = p->sum * (1.f / (AA * AA)), d;
            if (h->to.canvas) {
                memcpy(&d, h->to.canvas + at, sizeof d);
                c += d * (1 - c[3]);
                memcpy(h->to.canvas + at, &c, sizeof c);
            } else {
                Byte *q = h->to.im->data + 3 * at;
                if (~p->mask) c += (V4){q[0], q[1], q[2], 255} * ((1 - c[3]) / 255);
                put_pixel(q, c);
            }
        }
    return true;
}

static bool heap_paint(Heap *h)
{
    Mesh *g = &h->mesh;
    if (!g->spread.count) return true;
    Pool *pool = file_pool(h->file);
    if (!h->cover) {
        h->threads = pool_threads(pool);
        h->cover = mem_zero((size_t)h->threads, sizeof *h->cover);
        h->bundle = mem_zero((size_t)h->threads, sizeof *h->bundle);
        if (!h->cover || !h->bundle) return false;
    }
    bool ok = mesh_sort(g, pool);
    Area a = g->spread.all;
    // Small marks are not worth waking the other threads.
    if (ok && a.x1 >= 0) {
        int wide = a.x1 / WIDE - a.x0 / WIDE + 1, high = a.y1 / WIDE - a.y0 / WIDE + 1;
        ok = parallel(wide * high < 16 ? NULL : pool, wide * high, heap_tile, h);
    }
    heap_empty(h);
    return ok;
}

// Lay a mesh onto the heap: 1. If it has to be painted in another way: 0.
static int heap_add(Heap *h, const Placed *op)
{
    const Draw *d = op->draw;
    Box clip;
    if (d->kind != SHADING || !plain(d->ink) || !is_mesh(h->file, d->resource) || !rectangular_clip(op, &clip))
        return 0;
    Mesh one, *g = &h->mesh;
    int done = 0;
    if (mesh_read(&one, h->file, d->resource, op->ctm, 0, 0, h->to.w, h->to.h) && one.kind == PLAIN) {
        V4 lo = {INFINITY, INFINITY}, hi = -lo;
        for (int i = 0; i < one.node_count; ++i) {
            V4 v = {one.nodes[i].x, one.nodes[i].y};
            lo = low_of(lo, v);
            hi = high_of(hi, v);
        }
        // From the places of samples to pixels, within a hundredth of one.
        Box page = {0, 0, h->to.w, h->to.h};
        Box box = intersect(page, (Box){(lo[0] + .5) / AA + .01, (lo[1] + .5) / AA + .01, (hi[0] + .5) / AA - .01,
                                        (hi[1] + .5) / AA - .01});
        if (!one.node_count || !nonempty(box) || !nonempty(intersect(clip, box))) done = 1;
        else if (g->node_count + one.node_count > HEAP && !heap_paint(h)) done = -1;
        else done = heap_join(g, &one, contains(clip, box) ? NULL : &clip) ? 1 : -1;
    }
    mesh_drop(&one);
    return done;
}

static bool paint_one(File *file, Target to, const Placed *op, Last *last)
{
    const Draw *d = op->draw;
    if (d->kind == SHADING) return paint_shading(file, to, op, d->resource, op->ctm, false, last);
    if (d->kind != FILL && d->kind != STROKE) return false;
    const Program *p = d->ink.pattern;
    if (!p) return paint_solid(file, to, op);
    return p->shading.kind && paint_shading(file, to, op, p->shading, concat(op->base, p->matrix), true, last);
}

static bool paint_marks(File *file, Target to, const Placed *ops, int count)
{
    Last last = {0};
    Heap heap = {.file = file, .to = to};
    heap_empty(&heap);
    bool ok = true;
    for (int i = 0; ok && i < count; ++i) {
        int laid = heap_add(&heap, ops + i);
        if (!laid) ok = heap_paint(&heap) && paint_one(file, to, ops + i, &last);
        else ok = laid > 0;
    }
    ok = ok && heap_paint(&heap);
    heap_drop(&heap);
    last_drop(&last);
    return ok;
}

typedef struct {
    Frame *im;
    BlendPixel *canvas;
    const BlendPixel *backdrop;
    int band;
} CanvasJob;

static bool canvas_clear_im(void *ctx, int job, int slot)
{
    (void)slot;
    const CanvasJob *j = ctx;
    int y0 = job * j->band, y1 = y0 + j->band < j->im->h ? y0 + j->band : j->im->h;
    memset(j->im->data + (size_t)y0 * (size_t)j->im->w * 3, 255, (size_t)(y1 - y0) * (size_t)j->im->w * 3);
    return true;
}

static bool canvas_init_band(void *ctx, int job, int slot)
{
    (void)slot;
    const CanvasJob *j = ctx;
    int y0 = job * j->band, y1 = y0 + j->band < j->im->h ? y0 + j->band : j->im->h;
    size_t off = (size_t)y0 * (size_t)j->im->w, cnt = (size_t)(y1 - y0) * (size_t)j->im->w;
    if (j->backdrop) memcpy(j->canvas + off, j->backdrop + off, cnt * sizeof *j->canvas);
    else memset(j->canvas + off, 0, cnt * sizeof *j->canvas);
    return true;
}

static bool canvas_finish_band(void *ctx, int job, int slot)
{
    (void)slot;
    const CanvasJob *j = ctx;
    int y0 = job * j->band, y1 = y0 + j->band < j->im->h ? y0 + j->band : j->im->h;
    size_t off = (size_t)y0 * (size_t)j->im->w, end = (size_t)y1 * (size_t)j->im->w;
    const BlendPixel *c = j->canvas;
    Byte *dst = j->im->data;
    for (size_t i = off; i < end; ++i) {
        float white = 1 - c[i].a;
        dst[3 * i] = channel(c[i].r + white);
        dst[3 * i + 1] = channel(c[i].g + white);
        dst[3 * i + 2] = channel(c[i].b + white);
    }
    return true;
}

bool mesh_layers(File *file, Frame *im, const Placed *ops, int count, bool finish, const BlendPixel *backdrop)
{
    if (count < 1) return false;
    bool stack = count <= MAX_LAYERS, shaded = false, direct = finish && !backdrop;
    for (int i = 0; i < count; ++i) {
        const Draw *d = ops[i].draw;
        if (d->kind != SHADING && d->kind != FILL && d->kind != STROKE) return false;
        shaded = shaded || d->kind == SHADING || (d->ink.pattern && d->ink.pattern->shading.kind);
        stack = stack && d->kind == SHADING && is_mesh(file, d->resource);
        if (d->ink.mode != NORMAL && d->ink.mode != MULTIPLY) direct = false;
    }
    if (!shaded) return false;  // others draw plain paths faster
    if (stack && fabric_paint(file, im, ops, count, finish, backdrop)) return true;
    size_t n = (size_t)im->w * (size_t)im->h;
    if (!finish) return paint_marks(file, (Target){.im = im, .w = im->w, .h = im->h}, ops, count);
    Pool *pool = n >= (1u << 16) ? file_pool(file) : NULL;
    if (direct) {
        int chunks = pool ? pool_threads(pool) : 1;
        if (chunks > 8) chunks = 8;
        int cband = (im->h + chunks - 1) / chunks;
        if (cband < 64) cband = 64;
        CanvasJob cj = {.im = im, .band = cband};
        int nc = (im->h + cband - 1) / cband;
        if (!parallel(nc > 1 ? pool : NULL, nc, canvas_clear_im, &cj)) return false;
        return paint_marks(file, (Target){.im = im, .w = im->w, .h = im->h}, ops, count);
    }
    int band = 64, nbands = (im->h + band - 1) / band;
    if (n > (1u << 24)) return false;
    BlendPixel *canvas = mem_new(n, sizeof *canvas);
    if (!canvas) return false;
    CanvasJob cj = {.im = im, .canvas = canvas, .backdrop = backdrop, .band = band};
    bool ok = parallel(pool, nbands, canvas_init_band, &cj) &&
              paint_marks(file, (Target){.canvas = canvas, .w = im->w, .h = im->h}, ops, count) &&
              parallel(pool, nbands, canvas_finish_band, &cj);
    mem_free(canvas);
    return ok;
}

// ---- Colour tables ------------------------------------------------------

#include "native_fitz.h"
#include <mupdf/pdf.h>

// Ask MuPDF for the colours of a profile, or of DeviceCMYK, on a grid.
static bool fitz_table(Bytes icc, int n, int grid, float *rgb)
{
    fz_alloc_context allocator;
    fz_context *ctx = native_fitz(&allocator);
    if (!ctx) return false;
    fz_buffer *buf = NULL;
    fz_colorspace *space = NULL;
    bool ok = false;
    fz_var(buf);
    fz_var(space);
    fz_try(ctx)
    {
        if (icc.len) {
            buf = fz_new_buffer_from_copied_data(ctx, icc.data, icc.len);
            space = fz_new_icc_colorspace(ctx,
                                          n == 1   ? FZ_COLORSPACE_GRAY
                                          : n == 3 ? FZ_COLORSPACE_RGB
                                                   : FZ_COLORSPACE_CMYK,
                                          0, NULL, buf);
        } else space = fz_keep_colorspace(ctx, fz_device_cmyk(ctx));
        if (fz_colorspace_n(ctx, space) != n) fz_throw(ctx, FZ_ERROR_FORMAT, "components of a profile");
        size_t count = 1;
        for (int i = 0; i < n; ++i) count *= (size_t)grid;
        for (size_t i = 0; i < count; ++i) {
            float v[4];
            size_t rest = i;
            for (int j = 0; j < n; ++j) {
                v[j] = (float)(rest % (size_t)grid) / (float)(grid - 1);
                rest /= (size_t)grid;
            }
            fz_convert_color(ctx, space, v, fz_device_rgb(ctx), rgb + 3 * i, NULL, fz_default_color_params);
        }
        ok = true;
    }
    fz_always(ctx)
    {
        fz_drop_colorspace(ctx, space);
        fz_drop_buffer(ctx, buf);
    }
    fz_catch(ctx) fz_report_error(ctx);
    fz_drop_context(ctx);
    return ok;
}

__attribute__((constructor)) static void install(void) { profile_table = fitz_table; }

// ---- Shadings on the pages that MuPDF draws -----------------------------
//
// A page with something that the engine does not support goes to MuPDF as a
// whole. MuPDF draws a shading as a coarse mesh with 256 colours. To have the
// same shadings on every page, this file defines the four public functions
// that load and paint a shading for MuPDF. They are all that its archive
// members pdf-shade.o and draw-mesh.o export, so the linker leaves these two
// out.
//
// A shading comes as objects of MuPDF's parser. They are written out as a
// small PDF file in memory, with streams decoded, which the reader of the
// engine opens like any other file.
//
// Nothing may get lost here, since no other painter follows. If the engine
// cannot read the function or the colour space, or finds no value at a point,
// the file in memory is written again with a table of colours that MuPDF has
// evaluated. Only a shading that MuPDF cannot evaluate, or whose vertices or
// coordinates make no sense, is an error, and one that the caller gets to see.

typedef struct {
    fz_shade base;  // what MuPDF looks at: bbox and matrix
    fz_buffer *bytes;
    pdf_obj *origin;
    File *file;
    Obj dict;
    bool pattern;
    bool sampled;  // its colours come from a table
    Field field;   // types 2 and 3, with their colours
    Arena arena;
} Shade;

enum { TABLE_ID = 3, SHADE_ID, SHADE_STREAMS = 256, SHADE_DEPTH = 24, SHADE_VALUES = 1 << 22, TABLE_INPUTS = 8 };
typedef struct {
    fz_context *ctx;
    fz_buffer *out;
    pdf_obj *stream[SHADE_STREAMS];
    int n, left;       // streams met so far, values still allowed
    fz_buffer *table;  // samples of the colours, or NULL
    int inputs, side;  // of the table: values that go in, samples for each of them
    bool mixed;        // the values are colour components, not input of a function
    bool backed;       // there is a background
    float range[2 * TABLE_INPUTS], back[3];
} Export;

static void export_name(Export *e, const char *s)
{
    fz_append_byte(e->ctx, e->out, '/');
    for (; *s; ++s) {
        Byte c = (Byte)*s;
        if (c > 32 && c < 127 && c != '#' && !delim(c)) fz_append_byte(e->ctx, e->out, c);
        else fz_append_printf(e->ctx, e->out, "#%02x", c);
    }
    fz_append_byte(e->ctx, e->out, ' ');
}

// MuPDF keeps floats. The shortest decimal that gives the same float is the
// one in the file, unless that has more than six digits. It matters where two
// circles touch each other.
static void export_number(Export *e, float value)
{
    char text[96];
    double real = value;
    for (int digits = 6; digits < 9; ++digits) {
        snprintf(text, sizeof text, "%.*g", digits, (double)value);
        if (strtof(text, NULL) == value) {
            real = strtod(text, NULL);
            break;
        }
    }
    snprintf(text, sizeof text, "%.17f ", real);
    fz_append_string(e->ctx, e->out, text);
}

static void export_value(Export *e, pdf_obj *v, int depth);

// Only what this engine reads of shadings, functions and colour spaces.
static void export_entries(Export *e, pdf_obj *d, int depth)
{
    static const char *const known[] = {"ShadingType",
                                        "ColorSpace",
                                        "Background",
                                        "BBox",
                                        "Function",
                                        "Coords",
                                        "Domain",
                                        "Extend",
                                        "Matrix",
                                        "BitsPerCoordinate",
                                        "BitsPerComponent",
                                        "BitsPerFlag",
                                        "Decode",
                                        "VerticesPerRow",
                                        "FunctionType",
                                        "Range",
                                        "C0",
                                        "C1",
                                        "N",
                                        "Functions",
                                        "Bounds",
                                        "Encode",
                                        "Size",
                                        "BitsPerSample",
                                        "Order",
                                        "Alternate",
                                        "WhitePoint",
                                        "BlackPoint",
                                        "Gamma"};
    fz_context *ctx = e->ctx;
    for (int i = 0, n = pdf_dict_len(ctx, d); i < n; ++i) {
        const char *key = pdf_to_name(ctx, pdf_dict_get_key(ctx, d, i));
        for (size_t k = 0; k < sizeof known / sizeof *known; ++k)
            if (!strcmp(key, known[k])) {
                export_name(e, key);
                export_value(e, pdf_dict_get_val(ctx, d, i), depth + 1);
                break;
            }
    }
}

static void export_value(Export *e, pdf_obj *v, int depth)
{
    fz_context *ctx = e->ctx;
    if (--e->left < 0 || depth > SHADE_DEPTH) fz_throw(ctx, FZ_ERROR_LIMIT, "shading is nested too deeply");
    if (pdf_is_stream(ctx, v)) {
        int i = 0, id = pdf_to_num(ctx, v);
        while (i < e->n && pdf_to_num(ctx, e->stream[i]) != id) ++i;
        if (i == SHADE_STREAMS) fz_throw(ctx, FZ_ERROR_LIMIT, "too many streams in a shading");
        if (i == e->n) e->stream[e->n++] = v;
        fz_append_printf(ctx, e->out, "%d 0 R ", SHADE_ID + i);
    } else if (pdf_is_dict(ctx, v)) {
        fz_append_string(ctx, e->out, "<<");
        export_entries(e, v, depth);
        fz_append_string(ctx, e->out, ">> ");
    } else if (pdf_is_array(ctx, v)) {
        // The attributes of a DeviceN space do not change its colours.
        int n = pdf_array_len(ctx, v);
        if (n > 4 && pdf_name_eq(ctx, pdf_array_get(ctx, v, 0), PDF_NAME(DeviceN))) n = 4;
        fz_append_byte(ctx, e->out, '[');
        for (int i = 0; i < n; ++i) export_value(e, pdf_array_get(ctx, v, i), depth + 1);
        fz_append_string(ctx, e->out, "] ");
    } else if (pdf_is_name(ctx, v)) export_name(e, pdf_to_name(ctx, v));
    else if (pdf_is_int(ctx, v)) fz_append_printf(ctx, e->out, "%ld ", (long)pdf_to_int64(ctx, v));
    else if (pdf_is_number(ctx, v)) export_number(e, pdf_to_real(ctx, v));
    else if (pdf_is_string(ctx, v)) {
        size_t n;
        const char *s = pdf_to_string(ctx, v, &n);
        fz_append_byte(ctx, e->out, '<');
        for (size_t i = 0; i < n; ++i) fz_append_printf(ctx, e->out, "%02x", (Byte)s[i]);
        fz_append_string(ctx, e->out, "> ");
    } else if (pdf_is_bool(ctx, v)) fz_append_string(ctx, e->out, pdf_to_bool(ctx, v) ? "true " : "false ");
    else fz_append_string(ctx, e->out, "null ");
}

// How long the programs of a function are. A few functions that name each other often
// can stand for billions, so only the first ones are looked at.
static size_t program_length(fz_context *ctx, pdf_obj *fn, int depth, int *left)
{
    size_t sum = 0;
    if (depth > SHADE_DEPTH || --*left < 0) return 0;
    if (pdf_is_array(ctx, fn)) {
        for (int i = 0, n = pdf_array_len(ctx, fn); i < n && *left > 0; ++i)
            sum += program_length(ctx, pdf_array_get(ctx, fn, i), depth + 1, left);
    } else if (pdf_dict_get_int(ctx, fn, PDF_NAME(FunctionType)) == 4) {
        fz_buffer *text = pdf_load_stream(ctx, fn);
        sum = fz_buffer_storage(ctx, text, NULL);
        fz_drop_buffer(ctx, text);
        *left -= (int)(sum < 1 << 24 ? sum >> 12 : 1 << 12);
    } else sum = program_length(ctx, pdf_dict_get(ctx, fn, PDF_NAME(Functions)), depth + 1, left);
    return sum;
}

// Let MuPDF turn everything that a shading can ask for into RGB: the inputs of
// its function, or the components at the vertices of a mesh. MuPDF itself
// draws with 256 colours along one input and 33 by 33 for two.
static void sample_colors(Export *e, pdf_obj *d)
{
    static const int sides[TABLE_INPUTS] = {4097, 129, 33, 17, 9, 6, 5, 4};
    fz_context *ctx = e->ctx;
    pdf_function *fn[FZ_MAX_COLORS] = {0};
    fz_colorspace *space = NULL;
    fz_var(space);
    fz_try(ctx)
    {
        int type = pdf_dict_get_int(ctx, d, PDF_NAME(ShadingType)), count = 0;
        pdf_obj *f = pdf_dict_get(ctx, d, PDF_NAME(Function)), *back = pdf_dict_get(ctx, d, PDF_NAME(Background));
        pdf_obj *limits = pdf_dict_get(ctx, d, type < 4 ? PDF_NAME(Domain) : PDF_NAME(Decode));
        space = pdf_load_colorspace(ctx, pdf_dict_get(ctx, d, PDF_NAME(ColorSpace)));
        int parts = fz_colorspace_n(ctx, space);
        e->mixed = !f && type >= 4;
        e->inputs = e->mixed ? parts : type == 1 ? 2 : 1;
        if (e->inputs > TABLE_INPUTS) fz_throw(ctx, FZ_ERROR_LIMIT, "too many colorants in a mesh");
        for (int i = 0; i < 2 * e->inputs; ++i) {
            int at = i + (type < 4 ? 0 : 4), n = pdf_array_len(ctx, limits);
            e->range[i] = at < n && n >= (type < 4 ? 2 : 6) ? pdf_array_get_real(ctx, limits, at) : (float)(i & 1);
        }
        for (int i = 0; i < e->inputs && !e->mixed; ++i) {
            float a = e->range[2 * i], b = e->range[2 * i + 1];
            e->range[2 * i] = fminf(a, b);
            e->range[2 * i + 1] = fmaxf(a, b);
        }
        e->side = sides[e->inputs - 1];
        if (!e->mixed) {
            bool many = pdf_is_array(ctx, f);
            count = many ? pdf_array_len(ctx, f) : 1;
            if (count > FZ_MAX_COLORS) fz_throw(ctx, FZ_ERROR_LIMIT, "too many functions in a shading");
            for (int i = 0; i < count; ++i)
                fn[i] = pdf_load_function(ctx, many ? pdf_array_get(ctx, f, i) : f, e->inputs, many ? 1 : parts);
            // Long programs get fewer samples.
            int left = 4096;
            double most = 5e8 / (1000. + (double)program_length(ctx, f, 0, &left));
            e->side = e->inputs == 1 ? (int)fmax(257, fmin(e->side, most)) : (int)fmax(33, fmin(1025, sqrt(most)));
        }
        if (back) {
            float v[FZ_MAX_COLORS] = {0};
            for (int i = 0; i < parts; ++i) v[i] = pdf_array_get_real(ctx, back, i);
            fz_convert_color(ctx, space, v, fz_device_rgb(ctx), e->back, NULL, fz_default_color_params);
            e->backed = true;
        }
        size_t total = 1;
        for (int i = 0; i < e->inputs; ++i) total *= (size_t)e->side;
        e->table = fz_new_buffer(ctx, 6 * total);
        for (size_t i = 0; i < total; ++i) {
            float in[TABLE_INPUTS], v[2 * FZ_MAX_COLORS] = {0}, rgb[3];
            size_t rest = i;
            for (int j = 0; j < e->inputs; ++j, rest /= (size_t)e->side) {
                float lo = e->range[2 * j], hi = e->range[2 * j + 1];
                in[j] = lo + (hi - lo) * (float)(rest % (size_t)e->side) / (float)(e->side - 1);
            }
            if (count == 1) pdf_eval_function(ctx, fn[0], in, e->inputs, v, parts);
            else
                for (int j = 0; j < count; ++j) pdf_eval_function(ctx, fn[j], in, e->inputs, v + j, 1);
            fz_convert_color(ctx, space, e->mixed ? in : v, fz_device_rgb(ctx), rgb, NULL, fz_default_color_params);
            for (int j = 0; j < 3; ++j) {
                int k = (int)(65535 * unit(rgb[j]) + .5f);
                fz_append_byte(ctx, e->table, k >> 8);
                fz_append_byte(ctx, e->table, k & 255);
            }
        }
    }
    fz_always(ctx)
    {
        for (int i = 0; i < FZ_MAX_COLORS; ++i) pdf_drop_function(ctx, fn[i]);
        fz_drop_colorspace(ctx, space);
    }
    fz_catch(ctx) fz_rethrow(ctx);
}

// A width that the format allows, or a byte.
static int export_width(int n, int most) { return width_ok(n, most) ? n : 8; }

// The entries of a shading whose colours are in the table, as MuPDF reads
// them: numbers that are not there are zero, impossible widths are a byte.
static void export_sampled(Export *e, pdf_obj *d)
{
    fz_context *ctx = e->ctx;
    int type = pdf_dict_get_int(ctx, d, PDF_NAME(ShadingType)), flag = pdf_dict_get_int(ctx, d, PDF_NAME(BitsPerFlag));
    const struct {
        pdf_obj *key;
        int n;
    } lists[] = {{PDF_NAME(BBox), 4},
                 {PDF_NAME(Matrix), 6},
                 {PDF_NAME(Domain), type == 1 ? 4 : 2},
                 {PDF_NAME(Coords), type == 2 ? 4 : 6}};
    fz_append_printf(ctx, e->out, "/ShadingType %d ", type);
    for (size_t i = 0; i < sizeof lists / sizeof *lists; ++i) {
        pdf_obj *v = pdf_dict_get(ctx, d, lists[i].key);
        if (!pdf_is_array(ctx, v)) continue;
        export_name(e, pdf_to_name(ctx, lists[i].key));
        fz_append_byte(ctx, e->out, '[');
        for (int j = 0; j < lists[i].n; ++j) export_number(e, pdf_array_get_real(ctx, v, j));
        fz_append_string(ctx, e->out, "] ");
    }
    pdf_obj *extend = pdf_dict_get(ctx, d, PDF_NAME(Extend)), *decode = pdf_dict_get(ctx, d, PDF_NAME(Decode));
    if (extend) {
        fz_append_string(ctx, e->out, "/Extend ");
        export_value(e, extend, 1);
    }
    if (type >= 4) {
        fz_append_printf(
            ctx, e->out, "/VerticesPerRow %d/BitsPerFlag %d/BitsPerCoordinate %d/BitsPerComponent %d/Decode[",
            fz_maxi(2, pdf_dict_get_int(ctx, d, PDF_NAME(VerticesPerRow))), flag > 1 ? export_width(flag, 8) : 8,
            export_width(pdf_dict_get_int(ctx, d, PDF_NAME(BitsPerCoordinate)), 32),
            export_width(pdf_dict_get_int(ctx, d, PDF_NAME(BitsPerComponent)), 16));
        bool full = pdf_array_len(ctx, decode) >= 6;
        // The table takes components from 0 to 1.
        for (int j = 0; j < 4 + 2 * e->inputs; ++j)
            export_number(e, !full || (j > 3 && e->mixed) ? (float)(j & 1) : pdf_array_get_real(ctx, decode, j));
        fz_append_string(ctx, e->out, "] ");
    }
    if (e->mixed) {
        fz_append_string(ctx, e->out, "/ColorSpace[/DeviceN[");
        for (int i = 0; i < e->inputs; ++i) fz_append_string(ctx, e->out, "/a");
        fz_append_printf(ctx, e->out, "]/DeviceRGB %d 0 R]", TABLE_ID);
    } else fz_append_printf(ctx, e->out, "/ColorSpace/DeviceRGB/Function %d 0 R", TABLE_ID);
    if (!e->backed) return;
    fz_append_string(ctx, e->out, "/Background[");
    for (int j = 0; j < 3; ++j) export_number(e, e->back[j]);
    fz_append_byte(ctx, e->out, ']');
}

static void export_table(Export *e)
{
    fz_context *ctx = e->ctx;
    fz_append_printf(ctx, e->out, "%d 0 obj<</FunctionType 0/BitsPerSample 16/Range[0 1 0 1 0 1]/Size[", TABLE_ID);
    for (int i = 0; i < e->inputs; ++i) fz_append_printf(ctx, e->out, "%d ", e->side);
    fz_append_string(ctx, e->out, "]/Domain[");
    for (int i = 0; i < 2 * e->inputs; ++i) export_number(e, e->mixed ? (float)(i & 1) : e->range[i]);
    fz_append_printf(ctx, e->out, "]/Length %zu>>stream\n", fz_buffer_storage(ctx, e->table, NULL));
    fz_append_buffer(ctx, e->out, e->table);
    fz_append_string(ctx, e->out, "\nendstream endobj\n");
}

// More streams are found while the objects are written.
static fz_buffer *export_shading(fz_context *ctx, pdf_obj *d, bool sampled)
{
    Export *e = fz_malloc_struct(ctx, Export);
    fz_buffer *data = NULL;
    size_t at[SHADE_STREAMS];
    fz_var(data);
    e->ctx = ctx;
    e->left = SHADE_VALUES;
    fz_try(ctx)
    {
        if (sampled) sample_colors(e, d);
        e->out = fz_new_buffer(ctx, 4096);
        fz_append_string(ctx, e->out, "%PDF-1.7\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n");
        size_t pages = fz_buffer_storage(ctx, e->out, NULL);
        fz_append_string(ctx, e->out, "2 0 obj<</Type/Page>>endobj\n");
        size_t table = fz_buffer_storage(ctx, e->out, NULL);
        if (e->table) export_table(e);
        else fz_append_printf(ctx, e->out, "%d 0 obj null endobj\n", TABLE_ID);
        e->stream[e->n++] = d;
        for (int i = 0; i < e->n; ++i) {
            pdf_obj *v = e->stream[i];
            at[i] = fz_buffer_storage(ctx, e->out, NULL);
            fz_append_printf(ctx, e->out, "%d 0 obj<<", SHADE_ID + i);
            if (e->table) export_sampled(e, v);
            else export_entries(e, v, 0);
            if (pdf_is_stream(ctx, v)) {
                data = pdf_load_stream(ctx, v);
                fz_append_printf(ctx, e->out, "/Length %zu>>stream\n", fz_buffer_storage(ctx, data, NULL));
                fz_append_buffer(ctx, e->out, data);
                fz_append_string(ctx, e->out, "\nendstream endobj\n");
                fz_drop_buffer(ctx, data);
                data = NULL;
            } else fz_append_string(ctx, e->out, e->table ? "/Length 0>>stream\n\nendstream endobj\n" : ">>endobj\n");
        }
        size_t start = fz_buffer_storage(ctx, e->out, NULL);
        fz_append_printf(ctx, e->out,
                         "xref\n0 %d\n0000000000 65535 f \n%010zu 00000 n \n%010zu 00000 n \n%010zu 00000 n \n",
                         SHADE_ID + e->n, (size_t)9, pages, table);
        for (int i = 0; i < e->n; ++i) fz_append_printf(ctx, e->out, "%010zu 00000 n \n", at[i]);
        fz_append_printf(ctx, e->out, "trailer<</Size %d/Root 1 0 R>>\nstartxref\n%zu\n%%%%EOF\n", SHADE_ID + e->n,
                         start);
    }
    fz_always(ctx)
    {
        fz_drop_buffer(ctx, data);
        fz_drop_buffer(ctx, e->table);
    }
    fz_catch(ctx)
    {
        fz_drop_buffer(ctx, e->out);
        fz_free(ctx, e);
        fz_rethrow(ctx);
    }
    fz_buffer *out = e->out;
    fz_free(ctx, e);
    return out;
}

static void shade_close(fz_context *ctx, Shade *s)
{
    reset(&s->arena);
    file_close(s->file);
    fz_drop_buffer(ctx, s->bytes);
    s->file = NULL;
    s->bytes = NULL;
    s->field.type = 0;
}

static void shade_drop(fz_context *ctx, fz_storable *p)
{
    Shade *s = (Shade *)p;
    shade_close(ctx, s);
    pdf_drop_obj(ctx, s->origin);
    fz_drop_colorspace(ctx, s->base.colorspace);
    fz_free(ctx, s);
}

// Write a shading out and read it again. False if its colours are beyond this
// engine or its entries make no sense, which cannot happen to a sampled one.
// An error while it is painted would take the rest of the page with it.
static bool shade_open(fz_context *ctx, Shade *s)
{
    static Pool *crew;  // waits without work between two shadings
    unsigned char *data;
    int pages;
    shade_close(ctx, s);
    s->bytes = export_shading(ctx, s->origin, s->sampled);
    size_t n = fz_buffer_storage(ctx, s->bytes, &data);
    if (!crew) crew = pool_create();
    s->file = file_open((Bytes){data, n}, crew, &pages);
    if (!s->file) fz_throw(ctx, FZ_ERROR_SYSTEM, "shading cannot be opened");
    s->dict = resolve(s->file, (Obj){.kind = REF, .id = SHADE_ID});
    double type = get(s->file, s->dict, "ShadingType").num, b[4];
    Obj box = get(s->file, s->dict, "BBox");
    bool ok = !box.kind || number_list(s->file, box, b, 4) == 4;
    // The colours of types 2 and 3 do not depend on the place, and a page can
    // paint one shading a thousand times.
    if (type == 2 || type == 3) return ok && field_load(&s->field, &s->arena, s->file, s->dict, IDENTITY);
    Tint t;
    Input in;
    if (type == 1) return ok && tint_load(&t, &s->arena, s->file, s->dict, 2);
    return ok && tint_load(&t, &s->arena, s->file, s->dict, 0) && mesh_format(&in, s->file, s->dict, &t);
}

// A pattern comes with the dictionary around its shading.
fz_shade *pdf_load_shading(fz_context *ctx, pdf_document *doc, pdf_obj *dict)
{
    (void)doc;
    Shade *s = pdf_find_item(ctx, shade_drop, dict);
    if (s) return &s->base;
    pdf_obj *d = pdf_dict_get(ctx, dict, PDF_NAME(Shading));
    bool pattern = d || pdf_dict_get(ctx, dict, PDF_NAME(PatternType));
    if (!pattern) d = dict;
    if (!pdf_is_dict(ctx, d)) fz_throw(ctx, FZ_ERROR_SYNTAX, "missing shading dictionary");
    s = fz_malloc_struct(ctx, Shade);
    FZ_INIT_STORABLE(&s->base, 1, shade_drop);
    s->origin = pdf_keep_obj(ctx, d);
    s->pattern = pattern;
    s->base.type = FZ_LINEAR;  // its extent is the /BBox, or everything
    fz_try(ctx)
    {
        s->base.matrix = pattern ? pdf_dict_get_matrix(ctx, dict, PDF_NAME(Matrix)) : fz_identity;
        pdf_obj *box = pdf_dict_get(ctx, d, PDF_NAME(BBox));
        s->base.bbox = pdf_is_array(ctx, box) ? pdf_to_rect(ctx, box) : fz_infinite_rect;
        s->base.colorspace = fz_keep_colorspace(ctx, fz_device_rgb(ctx));
        bool ok = false;
        fz_var(ok);
        fz_try(ctx) ok = shade_open(ctx, s);
        fz_catch(ctx)
        {
            fz_rethrow_if(ctx, FZ_ERROR_SYSTEM);
            fz_rethrow_if(ctx, FZ_ERROR_TRYLATER);
            fz_rethrow_if(ctx, FZ_ERROR_ABORT);
            fz_report_error(ctx);
        }
        if (!ok) {
            s->sampled = true;
            if (!shade_open(ctx, s)) fz_throw(ctx, FZ_ERROR_SYNTAX, "shading cannot be read");
        }
        pdf_store_item(ctx, dict, s, sizeof *s + fz_buffer_storage(ctx, s->bytes, NULL));
    }
    fz_catch(ctx)
    {
        fz_drop_shade(ctx, &s->base);
        fz_rethrow(ctx);
    }
    return &s->base;
}

// The place of a window in a pixmap whose first bytes are gray or RGB.
static Plane window(const fz_pixmap *p, fz_irect box, int colors)
{
    return (Plane){p->samples + (box.y0 - p->y) * p->stride + (ptrdiff_t)(box.x0 - p->x) * p->n, p->stride, p->n,
                   colors, p->alpha};
}

static bool paint_once(const Shade *s, Plane plane, fz_irect box, fz_matrix m)
{
    int w = box.x1 - box.x0, h = box.y1 - box.y0;
    Matrix ctm = {m.a, m.b, m.c, m.d, (double)m.e - box.x0, (double)m.f - box.y0};
    Region r = {.box = {0, 0, w, h}};
    Brush b = {.to = {.w = w, .h = h, .plane = plane}, .region = &r, .alpha = 1, .mode = NORMAL};
    bool ok = region_bounds(s->file, &r, s->dict, ctm) && region_close(&r, &(Frame){.w = w, .h = h});
    if (ok && r.x0 < r.x1) ok = paint_source(s->file, &b, &r, s->dict, ctm, s->pattern, &s->field);
    region_drop(&r);
    return ok;
}

// A function can turn out to have no value while its rows are painted. A
// table of its colours then starts on the same ground.
static void paint_window(fz_context *ctx, Shade *s, Plane plane, fz_irect box, fz_matrix m)
{
    Matrix inverse;
    size_t line = (size_t)(box.x1 - box.x0) * (size_t)plane.n, rows = (size_t)(box.y1 - box.y0);
    // Squeezed to a line it has no area, and nothing to show.
    if (!invert((Matrix){m.a, m.b, m.c, m.d, m.e, m.f}, &inverse)) return;
    if (s->field.type) {
        if (!paint_once(s, plane, box, m)) fz_throw(ctx, FZ_ERROR_SYSTEM, "shading cannot be painted");
        return;
    }
    Byte *ground = fz_malloc(ctx, line * rows);
    fz_try(ctx)
    {
        for (size_t y = 0; y < rows; ++y) memcpy(ground + y * line, plane.at + (ptrdiff_t)y * plane.stride, line);
        while (!paint_once(s, plane, box, m)) {
            for (size_t y = 0; y < rows; ++y) memcpy(plane.at + (ptrdiff_t)y * plane.stride, ground + y * line, line);
            if (s->sampled) fz_throw(ctx, FZ_ERROR_FORMAT, "shading cannot be painted");
            s->sampled = true;
            if (!shade_open(ctx, s)) fz_throw(ctx, FZ_ERROR_FORMAT, "shading cannot be read");
        }
    }
    fz_always(ctx) fz_free(ctx, ground);
    fz_catch(ctx) fz_rethrow(ctx);
}

void fz_paint_shade(fz_context *ctx, fz_shade *shade, fz_colorspace *space, fz_matrix ctm, fz_pixmap *dest,
                    fz_color_params params, fz_irect box, const fz_overprint *over, fz_shade_color_cache **cache)
{
    (void)space;
    (void)over;
    (void)cache;
    if (shade->storable.drop != shade_drop) fz_throw(ctx, FZ_ERROR_ARGUMENT, "shading of another reader");
    Shade *s = (Shade *)shade;
    ctm = fz_concat(shade->matrix, ctm);
    box = fz_intersect_irect(box, fz_pixmap_bbox(ctx, dest));
    if (fz_is_empty_irect(box)) return;
    fz_colorspace *cs = dest->colorspace;
    if (!cs || cs == fz_device_gray(ctx) || cs == fz_device_rgb(ctx)) {
        paint_window(ctx, s, window(dest, box, cs ? fz_colorspace_n(ctx, cs) : 0), box, ctm);
        return;
    }
    // Groups in other spaces: draw the shading alone and convert the result.
    fz_pixmap *own = NULL, *same = NULL;
    fz_var(own);
    fz_var(same);
    fz_try(ctx)
    {
        own = fz_new_pixmap_with_bbox(ctx, fz_device_rgb(ctx), box, NULL, 1);
        fz_clear_pixmap(ctx, own);
        paint_window(ctx, s, window(own, box, 3), box, ctm);
        same = fz_convert_pixmap(ctx, own, cs, NULL, NULL, params, 1);
        int colors = fz_colorspace_n(ctx, cs), inks = dest->n - dest->alpha;
        for (int y = box.y0; y < box.y1; ++y) {
            const Byte *q = same->samples + (y - same->y) * same->stride;
            Byte *p = dest->samples + (y - dest->y) * dest->stride + (ptrdiff_t)(box.x0 - dest->x) * dest->n;
            for (int x = box.x0; x < box.x1; ++x, q += same->n, p += dest->n) {
                int a = q[same->n - 1], rest = 255 - a;
                if (!a) continue;
                for (int i = 0; i < inks; ++i)
                    p[i] = (Byte)fz_mini(255, (i < colors ? q[i] : 0) + (p[i] * rest + 127) / 255);
                if (dest->alpha) p[inks] = (Byte)(a + (p[inks] * rest + 127) / 255);
            }
        }
    }
    fz_always(ctx)
    {
        fz_drop_pixmap(ctx, own);
        fz_drop_pixmap(ctx, same);
    }
    fz_catch(ctx) fz_rethrow(ctx);
}

// The draw device counts the whole area of a shading as painted, also where
// it leaves the page alone. A blend mode then blends the page with itself
// there. In a group of its own a shading has the shape of what it paints.
static void (*fill_shade)(fz_context *, fz_device *, fz_shade *, fz_matrix, float, fz_color_params);
static void group_shade(fz_context *ctx, fz_device *dev, fz_shade *shade, fz_matrix ctm, float alpha,
                        fz_color_params params)
{
    const Shade *s = (const Shade *)shade;
    bool whole = shade->storable.drop == shade_drop && s->field.type == 2 && s->field.extend[0] && s->field.extend[1] &&
                 fz_is_infinite_rect(shade->bbox);
    if (whole) {
        fill_shade(ctx, dev, shade, ctm, alpha, params);
        return;
    }
    fz_begin_group(ctx, dev, fz_bound_shade(ctx, shade, ctm), NULL, 1, 0, FZ_BLEND_NORMAL, 1);
    fz_try(ctx) fill_shade(ctx, dev, shade, ctm, alpha, params);
    fz_always(ctx) fz_end_group(ctx, dev);
    fz_catch(ctx) fz_rethrow(ctx);
}

void shade_shapes(fz_device *dev)
{
    fill_shade = dev->fill_shade;
    dev->fill_shade = group_shade;
}

void fz_drop_shade_color_cache(fz_context *ctx, fz_shade_color_cache *cache)
{
    (void)ctx;
    (void)cache;  // none is ever made
}

// Only the recolouring of documents calls this, which the engine never does.
void pdf_sample_shade_function(fz_context *ctx, float *samples, int n, int funcs, pdf_function **func, float t0,
                               float t1)
{
    for (int i = 0; i < 256; ++i, samples += n) {
        float t = t0 + (t1 - t0) * (float)i / 255;
        if (funcs == 1) pdf_eval_function(ctx, func[0], &t, 1, samples, n);
        else
            for (int k = 0; k < funcs && k < n; ++k) pdf_eval_function(ctx, func[k], &t, 1, samples + k, 1);
    }
}
