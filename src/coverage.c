// SPDX-License-Identifier: AGPL-3.0-or-later
#include "coverage.h"
#include "rect.h"
#include <stdatomic.h>
#include <limits.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

typedef struct {
    double x;
    int step;
} Crossing;

static int compare_y(const void *p, const void *q)
{
    double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}

static double side(Point a, Point b, Point p) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); }

static bool opposite(double a, double b) { return (a < 0 && b > 0) || (a > 0 && b < 0); }

bool cell_coverage(const Point *vertices, int n, bool even, int x, int y, double area[CELL_SIDE][CELL_SIDE])
{
    if (n < 3 || n > CELL_EDGES) return false;
    Point v[CELL_EDGES + 1];
    // One vertex and at most SIDE-1 vertical cuts per edge, one event
    // per edge pair, plus the horizontal cell boundaries.
    double cut[CELL_EDGES * CELL_SIDE + CELL_EDGES * (CELL_EDGES - 1) / 2 + CELL_SIDE + 1];
    int count = 0;
    for (int i = 0; i <= CELL_SIDE; ++i) cut[count++] = i;
    for (int i = 0; i < n; ++i) {
        v[i] = (Point){vertices[i].x - x, vertices[i].y - y};
        if (!(v[i].x >= 0 && v[i].x <= CELL_SIDE && v[i].y >= 0 && v[i].y <= CELL_SIDE)) return false;
        cut[count++] = v[i].y;
    }
    v[n] = v[0];
    for (int i = 0; i < n; ++i) {
        Point a = v[i], b = v[i + 1];
        for (int j = 1; j < CELL_SIDE; ++j) {
            if (opposite(a.x - j, b.x - j)) cut[count++] = a.y + ((j - a.x) / (b.x - a.x)) * (b.y - a.y);
        }
        for (int j = 0; j < i; ++j) {
            Point c = v[j], d = v[j + 1];
            double s = side(c, d, a), t = side(c, d, b);
            if (opposite(s, t) && opposite(side(a, b, c), side(a, b, d)))
                cut[count++] = a.y + (s / (s - t)) * (b.y - a.y);
        }
    }
    qsort(cut, (size_t)count, sizeof *cut, compare_y);
    memset(area, 0, CELL_SIDE * CELL_SIDE * sizeof(double));
    // Inside a slice, edge order and the cell containing each edge
    // cannot change. The width in each cell varies linearly, so the
    // midpoint gives the integral without taking any extra samples.
    for (int k = 1; k < count; ++k) {
        double dy = cut[k] - cut[k - 1], scan = .5 * (cut[k - 1] + cut[k]);
        if (!(dy > 0 && scan >= 0 && scan < CELL_SIDE)) continue;
        int row = (int)scan, m = 0;
        Crossing hit[CELL_EDGES];
        for (int i = 0; i < n; ++i) {
            Point a = v[i], b = v[i + 1];
            if ((a.y > scan) == (b.y > scan)) continue;
            double pos = a.x + ((scan - a.y) / (b.y - a.y)) * (b.x - a.x);
            int j = m++;
            while (j && pos < hit[j - 1].x) {
                hit[j] = hit[j - 1];
                --j;
            }
            hit[j] = (Crossing){pos, b.y > a.y ? 1 : -1};
        }
        int winding = 0, rule = even ? 1 : -1;
        double left = 0;
        for (int i = 0; i < m; ++i) {
            if (!(winding & rule)) left = hit[i].x;
            winding += hit[i].step;
            if (winding & rule) continue;
            double a = fmax(0, left), b = fmin(CELL_SIDE, hit[i].x);
            for (int j = (int)a; j < b; ++j) area[row][j] += dy * (fmin(b, j + 1) - fmax(a, j));
        }
        if (winding) return false;
    }
    return true;
}

// ---- Sums over the edges -------------------------------------------------
bool cells_begin(Cells *c, Frame *im, int y0, int y1)
{
    // Rows that are a whole number of memory pages apart would fight for the
    // same few places in the cache.
    int stride = (im->w + 2 + 15) & ~15;
    if (stride % 1024 < 64 || stride % 1024 > 960) stride += 80;
    size_t need = (size_t)stride * (size_t)(y1 - y0);
    if (c->cells < need) {
        mem_free(c->cell);
        c->cell = mem_zero(need, sizeof *c->cell);
        c->cells = c->cell ? need : 0;
        if (!c->cell) return false;
    }
    c->im = im;
    c->stride = stride;
    c->y0 = y0;
    c->y1 = y1;
    c->open = (Box){0};
    return true;
}
void cells_free(Cells *c)
{
    mem_free(c->cell);
    mem_free(c->point);
    *c = (Cells){0};
}

// An edge within one row, from x to z while it goes down by h.
static inline void add_piece(float *cell, float x, float z, float h)
{
    if (z < x) {
        float t = x;
        x = z;
        z = t;
    }
    int i = (int)x;
    if (z <= (float)(i + 1)) {
        float part = ((x + z) * .5f - (float)i) * h;
        cell[i] += h - part;
        cell[i + 1] += part;
        return;
    }
    float share = h / (z - x);
    for (;; ++i) {
        float to = (float)(i + 1) < z ? (float)(i + 1) : z, area = (to - x) * share,
              part = ((x + to) * .5f - (float)i) * area;
        cell[i] += area - part;
        cell[i + 1] += part;
        if (!(to < z)) return;
        x = to;
    }
}
// What is left of lo counts there, and what is right of hi does.
static void cut_piece(float *cell, float x, float z, float h, float lo, float hi)
{
    if (z < x) {
        float t = x;
        x = z;
        z = t;
    }
    if (z <= lo || x >= hi) {
        x = z <= lo ? lo : hi;
        add_piece(cell, x, x, h);
        return;
    }
    float share = z > x ? h / (z - x) : 0;
    if (x < lo) {
        add_piece(cell, lo, lo, (lo - x) * share);
        h -= (lo - x) * share;
        x = lo;
    }
    if (z > hi) {
        add_piece(cell, hi, hi, (z - hi) * share);
        h -= (z - hi) * share;
        z = hi;
    }
    add_piece(cell, x, z, h);
}
// Coordinates are those of the page, rows count from the first one here.
typedef struct {
    float top, bottom, left, right;
    bool sides;
} Limits;
static inline void add_edge(const Cells *c, const Limits *in, float xa, float ya, float xb, float yb, float turn)
{
    if (ya > yb) {
        float x = xa, y = ya;
        xa = xb;
        ya = yb;
        xb = x;
        yb = y;
        turn = -turn;
    }
    float from = ya > in->top ? ya : in->top, to = yb < in->bottom ? yb : in->bottom;
    if (!(from < to)) return;
    float slope = (xb - xa) / (yb - ya), at = from == ya ? xa : xa + (from - ya) * slope;
    int row = (int)from;
    for (float *line = c->cell + (ptrdiff_t)row * c->stride;; line += c->stride) {
        float next = (float)++row < to ? (float)row : to, z = next == yb ? xb : xa + (next - ya) * slope;
        if (in->sides) cut_piece(line, at, z, (next - from) * turn, in->left, in->right);
        else add_piece(line, at, z, (next - from) * turn);
        if (!(next < to)) return;
        from = next;
        at = z;
    }
}

// The same for an edge that can end far away. Only what lies near the window is left
// to floats, the rest is moved to one of its sides.
static void add_near(const Cells *c, const Limits *in, double xa, double ya, double xb, double yb, float turn)
{
    double lo = in->left - 1., hi = in->right + 1.;
    if (xa <= lo && xb <= lo) xa = xb = lo;
    if (xa >= hi && xb >= hi) xa = xb = hi;
    if (fmin(xa, xb) >= lo && fmax(xa, xb) <= hi) {
        add_edge(c, in, (float)xa, (float)ya, (float)xb, (float)yb, turn);
        return;
    }
    double x = fmin(xa, xb) < lo ? lo : hi, y = ya + (x - xa) / (xb - xa) * (yb - ya);
    add_near(c, in, xa, ya, x, y, turn);
    add_near(c, in, x, y, xb, yb, turn);
}
static bool add_far(const Cells *c, const Limits *in, Point a, Point b, float turn)
{
    if (a.y > b.y) {
        Point p = a;
        a = b;
        b = p;
        turn = -turn;
    }
    double top = fmax(a.y, in->top), bottom = fmin(b.y, in->bottom);
    if (!(top < bottom)) return true;
    double step = (b.x - a.x) / (b.y - a.y);
    double x = top == a.y ? a.x : a.x + (top - a.y) * step, z = bottom == b.y ? b.x : a.x + (bottom - a.y) * step;
    if (!isfinite(x) || !isfinite(z)) return false;
    add_near(c, in, x, top, z, bottom, turn);
    return true;
}

// Sum up n cells of each row, clear them, and paint what they cover. There is room
// for so many pixels up to the end of a row; what follows can be another thread's.
static void paint_cells(float *cell, ptrdiff_t stride, Byte *q, ptrdiff_t pitch, int rows, int n, int room,
                        const Wet *wet)
{
    const Wet ink = *wet;
    Byte solid[24];
    if (n >= 8)
        for (int i = 0; i < 24; ++i) solid[i] = (Byte)ink.color[i % 3];
#if defined(__AVX2__) || (defined(__ARM_NEON) && defined(__aarch64__))
    static const int32_t lanes[16] = {-1, -1, -1, -1, -1, -1, -1, -1};
#endif
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1), none = _mm256_setzero_ps(), half = _mm256_set1_ps(.5f);
    const __m256 least = _mm256_set1_ps(1.f / 512), alpha = _mm256_set1_ps(ink.alpha);
    const __m256 full = _mm256_set1_ps(.99999f);
    const float r = ink.color[0], g = ink.color[1], b = ink.color[2];
    const __m256 color[3] = {_mm256_setr_ps(r, g, b, r, g, b, r, g), _mm256_setr_ps(b, r, g, b, r, g, b, r),
                             _mm256_setr_ps(g, b, r, g, b, r, g, b)};
    const __m256i place[3] = {_mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2), _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5),
                              _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7)};
#elif defined(__ARM_NEON) && defined(__aarch64__)
    const float32x4_t none = vdupq_n_f32(0), color[3] = {{ink.color[0], ink.color[1], ink.color[2], ink.color[0]},
                                                         {ink.color[1], ink.color[2], ink.color[0], ink.color[1]},
                                                         {ink.color[2], ink.color[0], ink.color[1], ink.color[2]}};
#endif
    for (; rows > 0; --rows, cell += stride, q += pitch) {
        float sum = 0;
        int x = 0;
#if defined(__AVX2__)
        __m256 carry = none;
        for (; x < n && x + 8 <= room; x += 8) {
            __m256 v = _mm256_loadu_ps(cell + x);
            _mm256_storeu_ps(cell + x, none);
            v = _mm256_add_ps(v, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(v), 4)));
            v = _mm256_add_ps(v, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(v), 8)));
            __m256 low = _mm256_permute2f128_ps(v, v, 0x08);
            v = _mm256_add_ps(_mm256_add_ps(v, _mm256_shuffle_ps(low, low, 0xff)), carry);
            carry = _mm256_permutevar8x32_ps(v, _mm256_set1_epi32(7));
            if (n - x < 8) v = _mm256_and_ps(v, _mm256_loadu_ps((const float *)(const void *)(lanes + 8 - (n - x))));
            if (!_mm256_movemask_ps(_mm256_cmp_ps(v, least, _CMP_GT_OQ))) continue;
            v = _mm256_mul_ps(_mm256_min_ps(v, one), alpha);
            if (_mm256_movemask_ps(_mm256_cmp_ps(v, full, _CMP_GE_OQ)) == 255) {
                for (int k = 0; k < 3; ++k) memcpy(q + 3 * x + 8 * k, solid + 8 * k, 8);
                continue;
            }
            for (int k = 0; k < 3 && 8 * k < 3 * (n - x); ++k) {
                __m128i old = _mm_loadl_epi64((const __m128i *)(const void *)(q + 3 * x + 8 * k));
                __m256 p = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(old)), a = _mm256_permutevar8x32_ps(v, place[k]);
                __m256i now = _mm256_cvttps_epi32(
                    _mm256_add_ps(_mm256_add_ps(p, _mm256_mul_ps(_mm256_sub_ps(color[k], p), a)), half));
                __m128i s = _mm_packs_epi32(_mm256_castsi256_si128(now), _mm256_extracti128_si256(now, 1));
                _mm_storel_epi64((__m128i *)(void *)(q + 3 * x + 8 * k), _mm_packus_epi16(s, s));
            }
        }
        sum = _mm256_cvtss_f32(carry);
#elif defined(__ARM_NEON) && defined(__aarch64__)
        float32x4_t carry = none;
        for (; x < n && x + 8 <= room; x += 8) {
            float32x4_t v[2];
            for (int k = 0; k < 2; ++k) {
                float32x4_t c = vld1q_f32(cell + x + 4 * k);
                vst1q_f32(cell + x + 4 * k, none);
                c = vaddq_f32(c, vextq_f32(none, c, 3));
                c = vaddq_f32(c, vextq_f32(none, c, 2));
                v[k] = vaddq_f32(c, carry);
                carry = vdupq_laneq_f32(v[k], 3);
            }
            if (n - x < 8)
                for (int k = 0; k < 2; ++k)
                    v[k] = vreinterpretq_f32_u32(vandq_u32(
                        vreinterpretq_u32_f32(v[k]), vreinterpretq_u32_s32(vld1q_s32(lanes + 8 - (n - x) + 4 * k))));
            if (!(vmaxvq_f32(vmaxq_f32(v[0], v[1])) > 1.f / 512)) continue;
            if (vminvq_f32(vminq_f32(v[0], v[1])) * ink.alpha >= .99999f) {
                memcpy(q + 3 * x, solid, sizeof solid);
                continue;
            }
            for (int k = 0; k < 2 && 4 * k < n - x; ++k) {
                // Four pixels are 12 bytes, and the next four are still to come.
                float32x4_t a = vmulq_n_f32(vminq_f32(vmaxq_f32(v[k], none), vdupq_n_f32(1)), ink.alpha);
                uint8x16_t old = vcombine_u8(
                    vld1_u8(q + 3 * x + 12 * k),
                    vreinterpret_u8_u32(
                        vld1_lane_u32((const uint32_t *)(const void *)(q + 3 * x + 12 * k + 8), vdup_n_u32(0), 0)));
                uint16x8_t lo = vmovl_u8(vget_low_u8(old)), hi = vmovl_u8(vget_high_u8(old));
                float32x4_t p[3] = {vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))),
                                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))),
                                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)))};
                float32x4_t part[3] = {
                    vcombine_f32(vdup_laneq_f32(a, 0), vset_lane_f32(vgetq_lane_f32(a, 1), vdup_laneq_f32(a, 0), 1)),
                    vcombine_f32(vdup_laneq_f32(a, 1), vdup_laneq_f32(a, 2)),
                    vcombine_f32(vset_lane_f32(vgetq_lane_f32(a, 2), vdup_laneq_f32(a, 3), 0), vdup_laneq_f32(a, 3))};
                uint32x4_t now[3];
                for (int i = 0; i < 3; ++i)
                    now[i] = vcvtq_u32_f32(
                        vaddq_f32(vaddq_f32(p[i], vmulq_f32(vsubq_f32(color[i], p[i]), part[i])), vdupq_n_f32(.5f)));
                uint8x8_t first = vqmovn_u16(vcombine_u16(vqmovn_u32(now[0]), vqmovn_u32(now[1])));
                uint8x8_t rest = vqmovn_u16(vcombine_u16(vqmovn_u32(now[2]), vdup_n_u16(0)));
                vst1_u8(q + 3 * x + 12 * k, first);
                vst1_lane_u32((uint32_t *)(void *)(q + 3 * x + 12 * k + 8), vreinterpret_u32_u8(rest), 0);
            }
        }
        sum = vgetq_lane_f32(carry, 0);
#endif
        for (; x < n; ++x) {
            sum += cell[x];
            cell[x] = 0;
            if (!(sum > 1.f / 512)) continue;
            float a = (sum < 1 ? sum : 1) * ink.alpha;
            for (int k = 0; k < 3; ++k) q[3 * x + k] = (Byte)(q[3 * x + k] + (ink.color[k] - q[3 * x + k]) * a + .5f);
        }
        cell[n] = cell[n + 1] = 0;
    }
}

void cells_put(Cells *c)
{
    if (!nonempty(c->open)) return;
    int left = (int)floor(c->open.x0), right = (int)ceil(c->open.x1);
    int top = (int)floor(c->open.y0), bottom = (int)ceil(c->open.y1);
    const Box *w = c->window;
    float *cell = c->cell + (ptrdiff_t)(top - c->y0) * c->stride + left;
    ptrdiff_t pitch = 3 * (ptrdiff_t)c->im->w;
    Byte *start = c->im->data + top * pitch + 3 * (ptrdiff_t)left;
    if (!w || (left >= w->x0 && right <= w->x1 && top >= w->y0 && bottom <= w->y1))
        paint_cells(cell, c->stride, start, pitch, bottom - top, right - left, c->im->w - left, &c->ink);
    else
        for (int y = top; y < bottom; ++y, cell += c->stride, start += pitch) {
            // The share of what is seen of the pixel through the window.
            double tall = fmin(y + 1, w->y1) - fmax(y, w->y0), sum = 0;
            Byte *q = start;
            for (int x = left; x < right; ++x, q += 3) {
                sum += cell[x - left];
                double seen = tall * (fmin(x + 1, w->x1) - fmax(x, w->x0));
                if (sum > 1. / 512 && seen > 0) {
                    float one[3] = {(float)fmin(1, sum / seen)};
                    paint_cells(one, 0, q, 0, 1, 1, 1, &c->ink);
                }
            }
            memset(cell, 0, ((size_t)(right - left) + 2) * sizeof *cell);
        }
    c->open = (Box){0};
}

// Make room for a mark: what waits is painted unless both can be summed up
// together, and not too much is empty between them. Many marks begin where the
// last one ends. Rounding must not decide whether these overlap.
static void cells_open(Cells *c, Box b, const Wet *ink)
{
    const double hair = 1. / 4096;
    double area = (b.x1 - b.x0 + 1) * (b.y1 - b.y0 + 1);
    Box a = c->open, both = hull(a, b);
    bool apart = a.x1 - b.x0 <= hair || b.x1 - a.x0 <= hair || a.y1 - b.y0 <= hair || b.y1 - a.y0 <= hair;
    if (nonempty(a) && apart && !memcmp(&c->ink, ink, sizeof *ink) &&
        (both.x1 - both.x0) * (both.y1 - both.y0) <= 2 * (c->area + area) + 1024) {
        c->open = both;
        c->area += area;
        return;
    }
    cells_put(c);
    c->open = b;
    c->area = area;
    c->ink = *ink;
}
static inline Wet wet(const Color *c, double alpha)
{ return (Wet){{channel((float)c->r), channel((float)c->g), channel((float)c->b)}, (float)alpha}; }

void cells_lines(Cells *c, const Line *v, const float *turns, int n, Point origin, Box box, bool beyond,
                 const Color *color, double alpha)
{
    Wet ink = wet(color, alpha);
    Box b = intersect(box, (Box){0, c->y0, c->im->w, c->y1});
    if (!nonempty(b) || !(ink.alpha > 0)) return;
    float ox = (float)origin.x, oy = (float)(origin.y - c->y0);
    Limits in = {(float)(b.y0 - c->y0), (float)(b.y1 - c->y0), (float)b.x0, (float)b.x1, beyond};
    if (b.x1 - b.x0 > 64 && b.y1 - b.y0 < box.y1 - box.y0) {
        // A long mark does not fill its box. How wide is it in these rows?
        float left = INFINITY, right = -INFINITY;
        for (int i = 0; i < n; ++i) {
            Line e = v[i];
            if (e.y > e.end) e = (Line){v[i].to, v[i].end, v[i].x, v[i].y};
            float from = fmaxf(e.y + oy, in.top), to = fminf(e.end + oy, in.bottom);
            if (!(from < to)) continue;
            float slope = (e.to - e.x) / (e.end - e.y), x = e.x + (from - oy - e.y) * slope,
                  z = e.x + (to - oy - e.y) * slope;
            left = fminf(left, fminf(x, z));
            right = fmaxf(right, fmaxf(x, z));
        }
        b.x0 = fmax(b.x0, left + ox - 1);
        b.x1 = fmin(b.x1, right + ox + 1);
        if (!nonempty(b)) return;
        in.sides = left + ox < in.left || right + ox > in.right;
    }
    cells_open(c, b, &ink);
    for (int i = 0; i < n; ++i)
        add_edge(c, &in, v[i].x + ox, v[i].y + oy, v[i].to + ox, v[i].end + oy, turns ? turns[i] : 1);
}

// ---- Shares of the pixels of a mark --------------------------------------
bool cover_begin(Cover *c, int w, int h)
{
    // An edge can also touch the pixel behind the last one, and the one after that.
    const int stride = (w + 2 + BLOCK - 1) & -BLOCK;
    const size_t floats = (size_t)stride * (size_t)h, runs = floats / BLOCK;
    if (c->floats < floats) {
        mem_free(c->share);
        c->share = mem_zero(floats, sizeof *c->share);
        c->floats = c->share ? floats : 0;
    }
    if (c->runs < runs) {
        mem_free(c->run);
        mem_free(c->touched);
        c->run = mem_new(2 * runs, sizeof *c->run);
        c->touched = mem_zero(runs, 1);
        c->runs = c->run && c->touched ? runs : 0;
    }
    c->part = c->run + c->runs;
    if (c->rows < h) {
        mem_free(c->end);
        c->end = mem_new((size_t)h, sizeof *c->end);
        c->rows = c->end ? h : 0;
    }
    if (!c->floats || !c->runs || !c->rows) return false;
    c->stride = stride;
    c->w = w;
    c->h = h;
    memset(c->end, 0, (size_t)h * sizeof *c->end);
    return true;
}
void cover_free(Cover *c)
{
    mem_free(c->share);
    mem_free(c->run);
    mem_free(c->touched);
    mem_free(c->end);
    *c = (Cover){0};
}
void cover_end(Cover *c)
{
    for (int y = 0, i = 0; y < c->h; ++y)
        for (; i < c->end[y]; ++i)
            if (!c->run[i].full)
                memset(c->share + (size_t)y * c->stride + c->run[i].from, 0,
                       (size_t)(c->run[i].to - c->run[i].from) * sizeof *c->share);
}

// Blocks behind those of the row that begins at first.
static inline int add_run(Run *run, int n, int first, int from, int to, bool full)
{
    if (n > first && run[n - 1].to == from && run[n - 1].full == full) {
        run[n - 1].to = to;
        return n;
    }
    run[n] = (Run){from, to, full};
    return n + 1;
}

// Sum up what the edges have left in a row. They have only been in some parts of it, and in other blocks all is as the
// pixel before.
static int sum_row(float *cell, const Run *part, int parts, int w, Run *run, int n)
{
    const float least = 1.f / 2048, most = .99999f;
    const int first = n;
    float sum = 0;
    for (int k = 0; k < parts; ++k) {
        for (int i = part[k].from; i < part[k].to; i += BLOCK) {
            uint64_t any[BLOCK / 2];
            memcpy(any, cell + i, sizeof any);
            if (i >= w) memset(cell + i, 0, BLOCK * sizeof *cell);
            else if (any[0] | any[1] | any[2] | any[3]) {
                for (int j = 0; j < BLOCK; ++j) {
                    sum += cell[i + j];
                    cell[i + j] = sum < least ? 0 : sum < most ? sum : 1;
                }
                n = add_run(run, n, first, i, i + BLOCK, false);
            } else if (sum >= least) {
                for (int j = 0; j < BLOCK && sum < most; ++j) cell[i + j] = sum;
                n = add_run(run, n, first, i, i + BLOCK, sum >= most);
            }
        }
        if (k + 1 == parts || sum < least) continue;
        const int from = part[k].to, to = part[k + 1].from < w ? part[k + 1].from : w;
        for (int i = from; i < to && sum < most; ++i) cell[i] = sum;
        n = add_run(run, n, first, from, to, sum >= most);
    }
    return n;
}

void cover_lines(Cover *c, const Line *v, const float *turns, int n, Point origin, Box box, bool beyond, int x, int y)
{
    Box b = intersect(box, (Box){x, y, x + c->w, y + c->h});
    if (!nonempty(b)) return;
    const float ox = (float)(origin.x - x), oy = (float)(origin.y - y);
    Limits in = {(float)(b.y0 - y), (float)(b.y1 - y), (float)(b.x0 - x), (float)(b.x1 - x), true};
    const Cells cells = {.cell = c->share, .stride = c->stride};
    const int blocks = c->stride / BLOCK;
    int first = blocks, last = 0, parts = 0, runs = 0;
    for (int i = 0; i < n; ++i) {
        Line e = v[i];
        const float low = fminf(e.y, e.end) + oy, high = fmaxf(e.y, e.end) + oy;
        if (!(low < in.bottom && high > in.top)) continue;
        const float slope = (e.to - e.x) / (e.end - e.y), p = e.x + (fmaxf(low, in.top) - oy - e.y) * slope + ox,
                    q = e.x + (fminf(high, in.bottom) - oy - e.y) * slope + ox, left = fminf(p, q), right = fmaxf(p, q);
        in.sides = beyond || left < in.left || right > in.right;
        add_edge(&cells, &in, e.x + ox, e.y + oy, e.to + ox, e.end + oy, turns ? turns[i] : 1);
        // Which blocks does it come to in these rows?
        const int from = (int)fmaxf(in.left, fminf(left, in.right) - 1) / BLOCK,
                  to = ((int)fminf(in.right, fmaxf(right, in.left) + 1) + 1) / BLOCK;
        for (int k = from; k <= to && k < blocks; ++k) c->touched[k] = 1;
        first = from < first ? from : first;
        last = to > last ? to : last;
    }
    for (int k = first; k <= last && k < blocks; ++k) {
        if (!c->touched[k]) continue;
        c->touched[k] = 0;
        parts = add_run(c->part, parts, 0, k * BLOCK, (k + 1) * BLOCK, false);
    }
    for (int k = 0; k < c->h; ++k)
        c->end[k] = runs = sum_row(c->share + (size_t)k * c->stride, c->part, parts, c->w, c->run, runs);
}

void cover_box(Cover *c, Box box, int x, int y)
{
    const Box b = intersect(box, (Box){x, y, x + c->w, y + c->h});
    int runs = 0;
    if (!nonempty(b)) return;
    // The blocks from one to the other lie between its sides.
    const int from = ((int)floor(b.x0) - x) & -BLOCK, to = ((int)ceil(b.x1) - x + BLOCK - 1) & -BLOCK,
              one = ((int)ceil(b.x0) - x + BLOCK - 1) & -BLOCK, other = ((int)floor(b.x1) - x) & -BLOCK;
    for (int k = 0; k < c->h; c->end[k++] = runs) {
        const double high = fmin(b.y1, y + k + 1.) - fmax(b.y0, y + k);
        const bool full = high >= .99999 && one < other;
        const int sides[][2] = {{from, full ? one : to}, {full ? other : to, to}}, first = runs;
        float *row = c->share + (size_t)k * c->stride;
        for (int s = 0; s < 2 && high > 0; ++s) {
            for (int j = sides[s][0]; j < sides[s][1]; ++j)
                row[j] = (float)(high * fmax(0, fmin(b.x1, x + j + 1.) - fmax(b.x0, x + j)));
            if (sides[s][0] < sides[s][1]) runs = add_run(c->run, runs, first, sides[s][0], sides[s][1], false);
            if (!s && full) runs = add_run(c->run, runs, first, one, other, true);
        }
    }
}

void cover_rows(Cover *c)
{
    int runs = 0;
    for (int k = 0; k < c->h; ++k) {
        float *row = c->share + (size_t)k * c->stride;
        const int first = runs;
        for (int i = 0; i < c->w; i += BLOCK) {
            int some = 0, full = 0;
            for (int j = i; j < i + BLOCK; ++j) {
                some += row[j] > 0;
                full += row[j] >= 1;
            }
            if (some) runs = add_run(c->run, runs, first, i, i + BLOCK, full == BLOCK);
            if (full == BLOCK) memset(row + i, 0, BLOCK * sizeof *row);
        }
        c->end[k] = runs;
    }
}

void cover_samples(Cover *c, const uint64_t *bits)
{
    int runs = 0;
    for (int k = 0; k < c->h; ++k) {
        float *row = c->share + (size_t)k * c->stride;
        const int first = runs;
        for (int i = 0; i < c->w; i += BLOCK, bits += BLOCK) {
            uint64_t some = 0, all = ~UINT64_C(0);
            for (int j = 0; j < BLOCK; ++j) {
                some |= bits[j];
                all &= bits[j];
            }
            if (!some) continue;
            const bool full = !~all;
            for (int j = 0; j < BLOCK && !full; ++j) row[i + j] = (float)__builtin_popcountll(bits[j]) * (1.f / 64);
            runs = add_run(c->run, runs, first, i, i + BLOCK, full);
        }
        c->end[k] = runs;
    }
}

// ---- Letters -------------------------------------------------------------
// A page of text has ten thousands of glyphs and a few hundred outlines. Whether
// one is settled is found out once for each glyph.
enum { SIZES = 16 };  // for 1, 2, 4 ... pixels in an em
typedef struct {
    int n, parts;
    float *x, *y;
    int end[];
} Chords;
struct Stamp {
    Stamp *next;
    Path path;
    Box box;       // of the control points
    double reach;  // how far they are from the origin, along either axis
    int turn;      // the winding of the inside
    _Atomic(Chords *) chords[SIZES];
};

// Closed contours, each with its first point at the end again, in em units.
static Chords *flat_stamp(const Stamp *s, int size)
{
    Builder b = {0};
    Chords *c = NULL;
    double scale = ldexp(1, size);
    if (flatten_fill(&b, s->path, (Matrix){scale, 0, 0, scale, 0, 0}, .0625)) {
        int parts = 0;
        for (int i = 0; i < b.n; ++i) parts += b.v[i].verb == MOVE;
        size_t room = ((size_t)b.n + (size_t)parts + 7) & ~(size_t)7,
               head = (sizeof *c + (size_t)parts * sizeof(int) + 31) & ~(size_t)31;
        c = mem_new(head + 2 * room * sizeof(float), 1);
        if (c) {
            c->x = (float *)(void *)((Byte *)c + head);
            c->y = c->x + room;
            c->n = 0;
            c->parts = parts;
            memset(c->x, 0, 2 * room * sizeof(float));
            for (int i = 0, k = 0; i < b.n;) {
                int first = c->n;
                do {
                    c->x[c->n] = (float)(b.v[i].p.x / scale);
                    c->y[c->n++] = (float)(b.v[i].p.y / scale);
                } while (++i < b.n && b.v[i].verb != MOVE);
                c->x[c->n] = c->x[first];
                c->y[c->n++] = c->y[first];
                c->end[k++] = c->n;
            }
        }
    }
    clear_path(&b);
    return c;
}
// Several threads can want the same one for the first time.
static const Chords *chords(const Stamp *s, int size)
{
    _Atomic(Chords *) *place = ((Stamp *)(uintptr_t)s)->chords + size;
    Chords *known = atomic_load_explicit(place, memory_order_acquire);
    if (known) return known;
    Chords *own = flat_stamp(s, size);
    if (!own || atomic_compare_exchange_strong_explicit(place, &known, own, memory_order_acq_rel, memory_order_acquire))
        return own;
    mem_free(own);
    return known;
}

typedef struct {
    double x, y, end, slope;
    int turn;
} Side;
typedef struct {
    const Side *side;
    double top, bottom;
} Live;
static int by_height(const void *p, const void *q)
{
    const Side *a = p, *b = q;
    return (a->y > b->y) - (a->y < b->y);
}
// Those of an outline are spread evenly enough: put them into shelves first.
static bool sort_sides(Side *v, int n)
{
    enum { SHELVES = 256, FEW = 1024 };
    Side copy[FEW];
    if (n > FEW) {
        qsort(v, (size_t)n, sizeof *v, by_height);
        return true;
    }
    double low = INFINITY, high = -INFINITY;
    for (int i = 0; i < n; ++i) {
        low = fmin(low, v[i].y);
        high = fmax(high, v[i].y);
    }
    if (!(high - low < 1e9)) return false;
    int from[SHELVES + 1] = {0};
    Byte shelf[FEW];
    double k = high - low > 1e-9 ? (SHELVES - 1) / (high - low) : 0;
    for (int i = 0; i < n; ++i) ++from[(shelf[i] = (Byte)((v[i].y - low) * k)) + 1];
    for (int i = 0; i < SHELVES; ++i) from[i + 1] += from[i];
    memcpy(copy, v, (size_t)n * sizeof *v);
    for (int i = 0; i < n; ++i) v[from[shelf[i]]++] = copy[i];
    for (int i = 1; i < n; ++i) {
        Side one = v[i];
        int j = i;
        for (; j && v[j - 1].y > one.y; --j) v[j] = v[j - 1];
        v[j] = one;
    }
    return true;
}

// The winding of all that is inside of an outline, 1 or -1, or 0 if it is not
// the same everywhere or if edges cross. Go from the end of an edge to the next.
static int turn_of(Path path)
{
    const double scale = 512, near = .125;
    Builder b = {0};
    int n = 0, live = 0, next = 0, sign = 0;
    bool ok = flatten_fill(&b, path, (Matrix){scale, 0, 0, scale, 0, 0}, .5) && b.n;
    Side *v = ok ? mem_new((size_t)b.n + 1, sizeof *v) : NULL;
    Live *a = ok ? mem_new((size_t)b.n + 1, sizeof *a) : NULL;
    int64_t work = 4096 + INT64_C(256) * b.n;
    ok = v && a;
    for (int i = 0, first = 0; ok && i < b.n; ++i) {
        if (b.v[i].verb == MOVE) first = i;
        Point p = b.v[i].p, q = b.v[i + 1 < b.n && b.v[i + 1].verb != MOVE ? i + 1 : first].p;
        if (p.y < q.y) v[n++] = (Side){p.x, p.y, q.y, (q.x - p.x) / (q.y - p.y), 1};
        if (p.y > q.y) v[n++] = (Side){q.x, q.y, p.y, (p.x - q.x) / (p.y - q.y), -1};
    }
    if (ok) ok = sort_sides(v, n);
    for (double y = 0, to; ok && (next < n || live); y = to) {
        if (!live) y = v[next].y;
        while (next < n && v[next].y <= y) a[live++].side = v + next++;
        to = next < n ? v[next].y : INFINITY;
        for (int i = 0; i < live; ++i) to = fmin(to, a[i].side->end);
        for (int i = 0; i < live; ++i) {
            const Side *s = a[i].side;
            Live t = {s, s->x + (y - s->y) * s->slope, s->x + (to - s->y) * s->slope};
            int k = i;
            for (; k && a[k - 1].top + a[k - 1].bottom > t.top + t.bottom; --k, --work) a[k] = a[k - 1];
            a[k] = t;
        }
        int winding = 0;
        for (int i = 0; ok && i < live; ++i) {
            int now = winding + a[i].side->turn;
            if (!sign) sign = now;
            // Of two edges on one line either can be the first.
            if (now && now != sign && i + 1 < live &&
                a[i + 1].top + a[i + 1].bottom <= a[i].top + a[i].bottom + 2 * near) {
                Live t = a[i];
                a[i] = a[i + 1];
                a[i + 1] = t;
                now = winding + a[i].side->turn;
            }
            ok = (!now || now == sign) &&
                 (!i || (a[i - 1].top <= a[i].top + near && a[i - 1].bottom <= a[i].bottom + near));
            winding = now;
        }
        ok = ok && !winding && (work -= live + 1) > 0;
        int keep = 0;
        for (int i = 0; i < live; ++i)
            if (a[i].side->end > to) a[keep++] = a[i];
        live = keep;
    }
    mem_free(v);
    mem_free(a);
    clear_path(&b);
    return ok ? sign : 0;
}

const Stamp *stamp_new(Arena *arena, Stamp **all, Path path)
{
    int turn = path.n ? turn_of(path) : 0;
    Stamp *s = turn ? take(arena, 1, sizeof *s) : NULL;
    if (!s) return NULL;
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < path.n; ++i) {
        Point p = path.v[i].p;
        b = (Box){fmin(b.x0, p.x), fmin(b.y0, p.y), fmax(b.x1, p.x), fmax(b.y1, p.y)};
    }
    // Ends of chords go a little outwards of the curve.
    double more = 1. / 64;
    s->next = *all;
    s->path = path;
    s->box = (Box){b.x0 - more, b.y0 - more, b.x1 + more, b.y1 + more};
    s->reach = fmax(fmax(-s->box.x0, s->box.x1), fmax(-s->box.y0, s->box.y1));
    s->turn = turn;
    for (int i = 0; i < SIZES; ++i) atomic_init(s->chords + i, NULL);
    return *all = s;
}
void stamps_drop(Stamp *all)
{
    for (Stamp *s = all; s; s = s->next)
        for (int i = 0; i < SIZES; ++i) mem_free(atomic_load_explicit(s->chords + i, memory_order_relaxed));
}

static inline Box letter_box(const Placed *op, const Written *v, Matrix *m)
{
    Point p = map(op->ctm, v->at.x, v->at.y);
    m->e = p.x;
    m->f = p.y;
    return mapped_box(*m, v->stamp->box);
}
bool letters_box(const Placed *op, Box *box)
{
    Box all = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    const Hand *hand = NULL;
    Matrix m = IDENTITY;
    for (const Letters *l = op->draw->letters; l; l = l->next)
        for (int i = 0; i < l->n; ++i) {
            if (l->v[i].hand != hand) m = concat(op->ctm, (hand = l->v[i].hand)->m);
            Box b = letter_box(op, l->v + i, &m);
            if (!matrix_ok(m)) return false;
            all = hull(all, b);
        }
    *box = all;
    return true;
}

Path letter_outline(const Written *w, Matrix *m, Box *box)
{
    *m = w->hand->m;
    m->e = w->at.x;
    m->f = w->at.y;
    *box = mapped_box(*m, w->stamp->box);
    return w->stamp->path;
}

bool letters_touch(const Placed *op, Box b)
{
    const Hand *hand = NULL;
    Matrix m = IDENTITY;
    for (const Letters *l = op->draw->letters; l; l = l->next)
        for (int i = 0; i < l->n; ++i) {
            if (l->v[i].hand != hand) m = concat(op->ctm, (hand = l->v[i].hand)->m);
            Box c = letter_box(op, l->v + i, &m);
            if (!(c.x1 <= b.x0 - 1 || c.x0 >= b.x1 + 1 || c.y1 <= b.y0 - 1 || c.y0 >= b.y1 + 1)) return true;
        }
    return false;
}

// A letter that is larger than those of all SIZES or reaches far out.
static bool far_letter(const Cells *c, const Limits *in, Path path, Matrix m, float turn)
{
    Builder flat = {0};
    m.f -= c->y0;
    bool ok = flatten_fill(&flat, path, m, .0625);
    for (int i = 0, first = 0; ok && i < flat.n; ++i) {
        if (flat.v[i].verb == MOVE) first = i;
        ok = add_far(c, in, flat.v[i].p, flat.v[i + 1 < flat.n && flat.v[i + 1].verb != MOVE ? i + 1 : first].p, turn);
    }
    clear_path(&flat);
    return ok;
}

bool letters_bin(Arena *arena, const Placed *op, Box clip, int stripe, Box *box, LetterBins *bins)
{
    *bins = (LetterBins){0};
    Box all = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    const Hand *hand = NULL;
    Matrix m = IDENTITY;
    enum { STACK_CHUNKS = 512 };
    double cy0[STACK_CHUNKS], cy1[STACK_CHUNKS];
    int nchunks = 0;
    for (const Letters *l = op->draw->letters; l; l = l->next, ++nchunks) {
        double lo = INFINITY, hi = -INFINITY;
        for (int i = 0; i < l->n; ++i) {
            if (l->v[i].hand != hand) m = concat(op->ctm, (hand = l->v[i].hand)->m);
            Box b = letter_box(op, l->v + i, &m);
            if (!matrix_ok(m)) return false;
            all = hull(all, b);
            if (b.y0 < lo) lo = b.y0;
            if (b.y1 > hi) hi = b.y1;
        }
        if (nchunks < STACK_CHUNKS) {
            cy0[nchunks] = lo;
            cy1[nchunks] = hi;
        }
    }
    Box seen = intersect(clip, all);
    *box = seen;
    if (!nonempty(seen) || nchunks <= 4 || stripe <= 0) return true;
    int s0 = (int)floor(seen.y0) / stripe, s1 = ((int)ceil(seen.y1) - 1) / stripe;
    if (s0 < 0) s0 = 0;
    int stripes = s1 - s0 + 1;
    if (stripes <= 1) return true;
    int *begin = take(arena, (size_t)stripes + 2, sizeof *begin);
    if (!begin) return true;
    memset(begin, 0, ((size_t)stripes + 2) * sizeof *begin);
    int64_t total = 0;
    if (nchunks <= STACK_CHUNKS) {
        for (int idx = 0; idx < nchunks; ++idx) {
            double lo = fmax(cy0[idx], seen.y0), hi = fmin(cy1[idx], seen.y1);
            if (!(lo < hi)) continue;
            int a = (int)floor(lo) / stripe - s0, b = ((int)ceil(hi) - 1) / stripe - s0;
            if (a < 0) a = 0;
            if (b >= stripes) b = stripes - 1;
            for (int k = a; k <= b; ++k) {
                ++begin[k + 2 <= stripes ? k + 2 : 0];
                ++total;
            }
        }
    } else {
        hand = NULL;
        m = IDENTITY;
        for (const Letters *l = op->draw->letters; l; l = l->next) {
            double lo = INFINITY, hi = -INFINITY;
            for (int i = 0; i < l->n; ++i) {
                if (l->v[i].hand != hand) m = concat(op->ctm, (hand = l->v[i].hand)->m);
                Box b = letter_box(op, l->v + i, &m);
                if (b.y0 < lo) lo = b.y0;
                if (b.y1 > hi) hi = b.y1;
            }
            lo = fmax(lo, seen.y0);
            hi = fmin(hi, seen.y1);
            if (!(lo < hi)) continue;
            int a = (int)floor(lo) / stripe - s0, b = ((int)ceil(hi) - 1) / stripe - s0;
            if (a < 0) a = 0;
            if (b >= stripes) b = stripes - 1;
            for (int k = a; k <= b; ++k) {
                ++begin[k + 2 <= stripes ? k + 2 : 0];
                ++total;
            }
        }
    }
    if (total <= 0 || total >= (1 << 22)) return true;
    begin[0] = 0;
    for (int k = 2; k <= stripes; ++k) begin[k] += begin[k - 1];
    const Letters **chunks = take(arena, (size_t)total + 1, sizeof *chunks);
    if (!chunks) return true;
    if (nchunks <= STACK_CHUNKS) {
        int idx = 0;
        for (const Letters *l = op->draw->letters; l; l = l->next, ++idx) {
            double lo = fmax(cy0[idx], seen.y0), hi = fmin(cy1[idx], seen.y1);
            if (!(lo < hi)) continue;
            int a = (int)floor(lo) / stripe - s0, b = ((int)ceil(hi) - 1) / stripe - s0;
            if (a < 0) a = 0;
            if (b >= stripes) b = stripes - 1;
            for (int k = a; k <= b; ++k) chunks[begin[k + 1]++] = l;
        }
    } else {
        hand = NULL;
        m = IDENTITY;
        for (const Letters *l = op->draw->letters; l; l = l->next) {
            double lo = INFINITY, hi = -INFINITY;
            for (int i = 0; i < l->n; ++i) {
                if (l->v[i].hand != hand) m = concat(op->ctm, (hand = l->v[i].hand)->m);
                Box b = letter_box(op, l->v + i, &m);
                if (b.y0 < lo) lo = b.y0;
                if (b.y1 > hi) hi = b.y1;
            }
            lo = fmax(lo, seen.y0);
            hi = fmin(hi, seen.y1);
            if (!(lo < hi)) continue;
            int a = (int)floor(lo) / stripe - s0, b = ((int)ceil(hi) - 1) / stripe - s0;
            if (a < 0) a = 0;
            if (b >= stripes) b = stripes - 1;
            for (int k = a; k <= b; ++k) chunks[begin[k + 1]++] = l;
        }
    }
    *bins = (LetterBins){chunks, begin, s0, stripes};
    return true;
}

typedef struct {
    const Hand *hand;
    Matrix m;
    float turn;
    int size;
    double most;
    Wet ink;
} LetterRun;

static bool add_letter_chunk(Cells *c, const Placed *op, Box all, Box near, const Letters *l, LetterRun *r)
{
    for (int i = 0; i < l->n; ++i) {
        const Written *v = l->v + i;
        if (v->hand != r->hand) {
            r->hand = v->hand;
            r->m = concat(op->ctm, r->hand->m);
            // The larger of the two stretches decides how fine the chords are.
            r->most = .5 * (hypot(r->m.a + r->m.d, r->m.b - r->m.c) + hypot(r->m.a - r->m.d, r->m.b + r->m.c));
            (void)frexp(r->most, &r->size);
            r->size = r->size < 0 ? 0 : r->size < SIZES ? r->size : SIZES - 1;
            r->turn = determinant(r->m) < 0 ? -1 : 1;
            r->ink = wet(&r->hand->color, r->hand->alpha);
        }
        Box b = letter_box(op, v, &r->m), seen = intersect(b, all);
        if (!nonempty(seen) || !(r->ink.alpha > 0)) continue;
        Limits in = {(float)(all.y0 - c->y0), (float)(all.y1 - c->y0), (float)all.x0, (float)all.x1,
                     b.x0 < all.x0 || b.x1 > all.x1};
        float sign = r->turn * (float)v->stamp->turn;
        // Floats have to hold the outline before and after it is moved to its place.
        if (!(r->most < 1 << (SIZES - 1)) || !(r->most * v->stamp->reach < FAR) || !contains(near, b)) {
            cells_open(c, seen, &r->ink);
            in.sides = true;
            if (!far_letter(c, &in, v->stamp->path, r->m, sign)) return false;
            continue;
        }
        const Chords *k = chords(v->stamp, r->size);
        if (!k) return false;
        size_t points = ((size_t)k->n + 7) & ~(size_t)7;
        if (c->points < 2 * points) {
            mem_free(c->point);
            c->point = mem_new(4 * points, sizeof *c->point);
            c->points = c->point ? 4 * points : 0;
            if (!c->point) return false;
        }
        float *restrict x = c->point, *restrict y = c->point + points;
        const float *restrict u = k->x, *restrict w = k->y;
        const float ma = (float)r->m.a, mb = (float)r->m.b, mc = (float)r->m.c, md = (float)r->m.d;
        const float e = (float)r->m.e, f = (float)(r->m.f - c->y0);
        if (mb == 0.f && mc == 0.f) {
            for (size_t j = 0; j < points; ++j) {
                x[j] = ma * u[j] + e;
                y[j] = md * w[j] + f;
            }
        } else {
            for (size_t j = 0; j < points; ++j) {
                x[j] = ma * u[j] + mc * w[j] + e;
                y[j] = mb * u[j] + md * w[j] + f;
            }
        }
        cells_open(c, seen, &r->ink);
        for (int part = 0, j = 0; part < k->parts; ++part, ++j)
            for (; j + 1 < k->end[part]; ++j)
                if (y[j] != y[j + 1]) add_edge(c, &in, x[j], y[j], x[j + 1], y[j + 1], sign);
    }
    return true;
}

static bool cells_letters(Cells *c, const Placed *op, Box clip)
{
    Box all = intersect(clip, (Box){0, c->y0, c->im->w, c->y1});
    if (!nonempty(all)) return true;
    const Box near = {all.x0 - FAR, all.y0 - FAR, all.x1 + FAR, all.y1 + FAR};
    LetterRun r = {.m = IDENTITY, .turn = 1};
    for (const Letters *l = op->draw->letters; l; l = l->next)
        if (!add_letter_chunk(c, op, all, near, l, &r)) return false;
    return true;
}

bool cells_letter_bins(Cells *c, const Placed *op, Box clip, const LetterBins *bins, int stripe_idx)
{
    if (!bins || !bins->chunks) return cells_letters(c, op, clip);
    int k = stripe_idx - bins->s0;
    if (k < 0 || k >= bins->stripes) return true;
    int from = bins->begin[k], to = bins->begin[k + 1];
    if (from >= to) return true;
    Box all = intersect(clip, (Box){0, c->y0, c->im->w, c->y1});
    if (!nonempty(all)) return true;
    const Box near = {all.x0 - FAR, all.y0 - FAR, all.x1 + FAR, all.y1 + FAR};
    LetterRun r = {.m = IDENTITY, .turn = 1};
    for (int j = from; j < to; ++j)
        if (!add_letter_chunk(c, op, all, near, bins->chunks[j], &r)) return false;
    return true;
}

Draw *letter_fill(Arena *arena, const Draw *letters, const Written *w)
{
    Draw *d = take(arena, 1, sizeof *d);
    if (!d) return NULL;
    *d = *letters;
    d->kind = FILL;
    d->letters = NULL;
    d->path = w->stamp->path;
    d->ctm = w->hand->m;
    d->ctm.e = w->at.x;
    d->ctm.f = w->at.y;
    d->ink.color = w->hand->color;
    d->ink.alpha = w->hand->alpha;
    return d;
}

static bool crowded(const Program *p)
{
    int left = p->group && !p->knockout ? 4096 : INT_MAX;
    for (const Draw *d = p->first; d; d = d->next)
        for (const Letters *l = d->kind == LETTERS ? d->letters : NULL; l && left >= 0; l = l->next) left -= l->n;
    return left < 0;
}

bool letters_within(Arena *arena, const Program *p, bool all)
{
    for (const Draw *d = p->first; d; d = d->next)
        if ((d->child && !letters_apart(arena, d->child, all)) ||
            (d->ink.pattern && !letters_apart(arena, d->ink.pattern, true)) ||
            (d->ink.mask && !letters_apart(arena, d->ink.mask, all)))
            return false;
    return true;
}

bool letters_apart(Arena *arena, Program *p, bool all)
{
    if (p->apart > all) return true;
    const bool keep = !all && !p->apart && crowded(p);
    p->apart = 1 + all;
    Draw **link = &p->first;
    for (Draw *d = p->first, *next; d; d = next) {
        next = d->next;
        const bool split = d->kind == LETTERS && !keep;
        for (const Letters *l = split ? d->letters : NULL; l; l = l->next)
            for (int i = 0; i < l->n; ++i) {
                Draw *q = letter_fill(arena, d, l->v + i);
                if (!q) return false;
                *link = p->last = q;
                link = &q->next;
            }
        if (split) continue;
        *link = p->last = d;
        link = &d->next;
    }
    *link = NULL;
    return letters_within(arena, p, all);
}
