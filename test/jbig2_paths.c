// SPDX-License-Identifier: AGPL-3.0-or-later
// Random pages through every procedure of ITU-T T.88: a small encoder, a
// model that paints pixel by pixel as the text of the standard says, and
// the decoder, which has to agree with it. The decoder is included for its
// tables only.
//
//     test-jbig2-paths ROUNDS [SEED [COPIES]]     COPIES: damaged ones of each page
//     test-jbig2-paths --page KIND IN.pbm OUT.jb2  a large page for measurements:
//         generic0 to 3, also -tp and -at, mmr, text, text-huff, refine0, refine1, halftone, halftone45
#include "../src/pool.h"
// However small a segment is, others may decode it, and sometimes all of them have
// done so before the page begins.
#define WORTH_AHEAD 1
// The rows of a fax come in pieces of any size.
static unsigned fax_piece;
#define FAX_PIECE fax_piece
static int piece_rows, most_made;
#define PIECE_ROWS(words) ((words) ? piece_rows : 0)
#define MOST_MADE most_made
static bool backwards;
static bool page_last(int count, Job job, void *ctx)
{
    while (count--) job(ctx, count, 0);
    return true;
}
#define parallel(pool, count, job, ctx) (backwards ? page_last(count, job, ctx) : parallel(pool, count, job, ctx))
#include "../src/jbig2.c"
#include <stdio.h>
#include <time.h>

static uint32_t state = 1;
static uint32_t any(void)
{
    state += 0x9e3779b9u;
    uint32_t z = state;
    z = (z ^ (z >> 16)) * 0x85ebca6bu;
    z = (z ^ (z >> 13)) * 0xc2b2ae35u;
    return z ^ (z >> 16);
}
static int below(int n) { return (int)(any() % (unsigned)n); }
static bool chance(int percent) { return below(100) < percent; }

static Byte *heap;
static size_t heap_used, heap_size = 256u << 20;
static void *grab(size_t n)
{
    n = (n + 15) & ~(size_t)15;
    if (n > heap_size - heap_used) abort();
    void *p = heap + heap_used;
    heap_used += n;
    return memset(p, 0, n);
}

// ---- Pictures with a byte per pixel --------------------------------------
typedef struct {
    int w, h;
    Byte *v;
} Pic;
static Pic pic(int w, int h) { return (Pic){w, h, grab((size_t)w * (size_t)h + 1)}; }
static int at(Pic p, int64_t x, int64_t y) { return x < 0 || y < 0 || x >= p.w || y >= p.h ? 0 : p.v[y * p.w + x]; }
static Pic drawing(int w, int h)
{
    Pic p = pic(w, h);
    if (!w || !h) return p;
    int kind = below(6), px = 2 + below(9), py = 2 + below(9);
    for (int i = 0; i < w * h; ++i) {
        int x = i % w, y = i / w;
        p.v[i] = kind == 1   ? chance(3)
                 : kind == 2 ? chance(50)
                 : kind == 3 ? x % px < px / 2
                 : kind == 4 ? (x / px + y / py) & 1
                             : 0;
    }
    if (kind == 5)
        for (int k = 0; k < 6; ++k) {
            int x0 = below(w), y0 = below(h), x1 = x0 + below(w), y1 = y0 + below(h);
            for (int y = y0; y < h && y <= y1; ++y)
                for (int x = x0; x < w && x <= x1; ++x) p.v[y * w + x] ^= 1;
        }
    if (kind && chance(30))
        for (int y = 1; y < h; ++y)
            if (chance(40)) memcpy(p.v + y * w, p.v + (y - 1) * w, (size_t)w);
    return p;
}
static void put(Pic d, Pic s, int64_t x, int64_t y, int op)
{
    for (int j = 0; j < s.h; ++j)
        for (int i = 0; i < s.w; ++i) {
            int64_t u = x + i, v = y + j;
            if (u < 0 || v < 0 || u >= d.w || v >= d.h) continue;
            Byte *q = d.v + v * d.w + u, a = s.v[j * s.w + i];
            *q = (Byte)(op == 0 ? *q | a : op == 1 ? *q & a : op == 2 ? *q ^ a : op == 3 ? !(*q ^ a) : a);
        }
}

// ---- Bytes and bits ------------------------------------------------------
typedef struct {
    Byte *p;
    size_t n;
    unsigned bit;
    size_t room;
} Out;
static Byte *larger(Byte *p, size_t n) { return memcpy(grab(2 * n), p, n); }
static Out out(void) { return (Out){grab(1024), 0, 0, 1024}; }
static void o8(Out *o, unsigned v)
{
    if (o->n == o->room) {
        o->p = larger(o->p, o->room);
        o->room *= 2;
    }
    o->p[o->n++] = (Byte)v;
}
static void o16(Out *o, unsigned v)
{
    o8(o, v >> 8);
    o8(o, v);
}
static void o32(Out *o, uint32_t v)
{
    o16(o, v >> 16);
    o16(o, v & 65535);
}
static void obits(Out *o, uint32_t v, int n)
{
    while (n--) {
        if (!o->bit) o8(o, 0);
        o->p[o->n - 1] |= (Byte)((v >> n & 1) << (7 - o->bit));
        o->bit = (o->bit + 1) & 7;
    }
}
static void oalign(Out *o) { o->bit = 0; }
static void oadd(Out *o, Out a)
{
    for (size_t i = 0; i < a.n; ++i) o8(o, a.p[i]);
}

// ---- Annex E, the encoder ------------------------------------------------
// For each context byte, 2*I+MPS, Qe in the upper half, then the bytes that
// follow an LPS and an MPS.
#define Q(i, q, m, l, s) \
    0x##q##0000u | (2 * (l) + (s)) << 8 | 2 * (m), 0x##q##0000u | (2 * (l) + 1 - (s)) << 8 | (2 * (m) + 1),
static const uint32_t steps[94] = {ESTIMATES};
#undef Q
typedef Byte Tree[512];
typedef struct {
    uint32_t a, c;
    int ct;
    Byte *b;
    size_t n, room;
} Coder;
static Coder coder(void) { return (Coder){0x8000, 0, 12, grab(1024), 0, 1024}; }
static void byte_out(Coder *e)
{
    if (e->n + 8 > e->room) {
        e->b = larger(e->b, e->room);
        e->room *= 2;
    }
    bool stuffed = e->b[e->n] == 255;
    if (!stuffed && e->c >= 0x8000000) {
        ++e->b[e->n];
        stuffed = e->b[e->n] == 255;
        if (stuffed) e->c &= 0x7ffffff;
    }
    e->b[++e->n] = (Byte)(e->c >> (stuffed ? 20 : 19));
    e->c &= stuffed ? 0xfffff : 0x7ffff;
    e->ct = stuffed ? 7 : 8;
}
static void code(Coder *e, Byte *cx, int bit)
{
    uint32_t s = steps[*cx], q = s >> 16;
    bool mps = (*cx & 1) == bit;
    e->a -= q;
    if (mps && e->a & 0x8000) {
        e->c += q;
        return;
    }
    if (mps == (e->a < q)) e->a = q;
    else e->c += q;
    *cx = (Byte)(mps ? s : s >> 8);
    do {
        e->a <<= 1;
        e->c <<= 1;
        if (!--e->ct) byte_out(e);
    } while (!(e->a & 0x8000));
}
static Out flush(Coder *e)
{
    uint32_t t = e->c + e->a;
    e->c |= 0xffff;
    if (e->c >= t) e->c -= 0x8000;
    e->c <<= e->ct;
    byte_out(e);
    e->c <<= e->ct;
    byte_out(e);
    if (e->b[e->n] != 255) e->b[++e->n] = 255;
    e->b[++e->n] = 0xac;
    return (Out){e->b + 1, e->n, 0, e->n};
}

// ---- Annex A -------------------------------------------------------------
static void code_int(Coder *e, Tree cx, int64_t v)
{
    static const int width[] = {2, 4, 6, 8, 12, 32};
    static const int64_t base[] = {0, 4, 20, 84, 340, 4436, INT64_MAX};
    int64_t m = v == OOB ? 0 : v < 0 ? -v : v;
    int k = 0, prev = 1;
    while (m >= base[k + 1]) ++k;
    int all[48], n = 0;
    all[n++] = v == OOB || v < 0;
    for (int i = 0; i < k; ++i) all[n++] = 1;
    if (k < 5) all[n++] = 0;
    for (int i = width[k]; i--;) all[n++] = (int)((m - base[k]) >> i & 1);
    for (int i = 0; i < n; ++i) {
        code(e, cx + prev, all[i]);
        prev = prev < 256 ? 2 * prev + all[i] : ((2 * prev + all[i]) & 511) | 256;
    }
}
static void code_id(Coder *e, Byte *cx, int id, int len)
{
    int prev = 1;
    while (len--) {
        int b = id >> len & 1;
        code(e, cx + prev, b);
        prev = 2 * prev + b;
    }
}

// ---- 6.2 and 6.3 ---------------------------------------------------------
// The pixels of each context from the highest bit to the lowest. In the
// third column the number of the adaptive pixel that may stand there.
typedef struct {
    int x, y, a;
} Spot;
static const Spot spots[5][16] = {{{-2, -2, 4},
                                   {-1, -2, 0},
                                   {0, -2, 0},
                                   {1, -2, 0},
                                   {2, -2, 3},
                                   {-3, -1, 2},
                                   {-2, -1, 0},
                                   {-1, -1, 0},
                                   {0, -1, 0},
                                   {1, -1, 0},
                                   {2, -1, 0},
                                   {3, -1, 1},
                                   {-4, 0, 0},
                                   {-3, 0, 0},
                                   {-2, 0, 0},
                                   {-1, 0, 0}},
                                  {{-1, -2, 0},
                                   {0, -2, 0},
                                   {1, -2, 0},
                                   {2, -2, 0},
                                   {-2, -1, 0},
                                   {-1, -1, 0},
                                   {0, -1, 0},
                                   {1, -1, 0},
                                   {2, -1, 0},
                                   {3, -1, 1},
                                   {-3, 0, 0},
                                   {-2, 0, 0},
                                   {-1, 0, 0}},
                                  {{-1, -2, 0},
                                   {0, -2, 0},
                                   {1, -2, 0},
                                   {-2, -1, 0},
                                   {-1, -1, 0},
                                   {0, -1, 0},
                                   {1, -1, 0},
                                   {2, -1, 1},
                                   {-2, 0, 0},
                                   {-1, 0, 0}},
                                  {{-3, -1, 0},
                                   {-2, -1, 0},
                                   {-1, -1, 0},
                                   {0, -1, 0},
                                   {1, -1, 0},
                                   {2, -1, 1},
                                   {-4, 0, 0},
                                   {-3, 0, 0},
                                   {-2, 0, 0},
                                   {-1, 0, 0}},
                                  {{-2, -2, 11},
                                   {-1, -2, 4},
                                   {0, -2, 2},
                                   {1, -2, 5},
                                   {2, -2, 9},
                                   {-3, -1, 12},
                                   {-2, -1, 3},
                                   {-1, -1, 0},
                                   {0, -1, 0},
                                   {1, -1, 0},
                                   {2, -1, 6},
                                   {3, -1, 10},
                                   {-4, 0, 8},
                                   {-3, 0, 7},
                                   {-2, 0, 1},
                                   {-1, 0, 0}}};
static const int spot_count[] = {16, 13, 10, 10, 16};
static Template usual(int t, bool more)
{
    Template a = {.t = t, .n = more ? 12 : t ? 1 : 4};
    const Spot *s = spots[more ? 4 : t];
    for (int i = 0; i < spot_count[t]; ++i)
        if (s[i].a) {
            a.x[s[i].a - 1] = s[i].x;
            a.y[s[i].a - 1] = s[i].y;
        }
    return a;
}
static Template moved(Template a, int percent)
{
    for (int i = 0; i < a.n; ++i)
        if (chance(percent)) {
            a.y[i] = -below(chance(50) ? 4 : 129);
            int reach = chance(50) ? 9 : 128;
            a.x[i] = a.y[i] ? below(2 * reach) - reach : -1 - below(reach);
        }
    return a;
}
static void code_generic(Coder *e, Byte *cx, Pic p, Template a, bool tp, Pic *skip)
{
    static const int sltp[] = {0x9b25, 0x795, 0xe5, 0x195};
    const Spot *s = spots[a.n == 12 ? 4 : a.t];
    int ltp = 0;
    for (int y = 0; y < p.h; ++y) {
        if (tp) {
            int same = 1;
            for (int x = 0; x < p.w; ++x) same &= at(p, x, y) == at(p, x, y - 1);
            code(e, cx + sltp[a.t], same ^ ltp);
            ltp = same;
            if (ltp) continue;
        }
        for (int x = 0; x < p.w; ++x) {
            if (skip && at(*skip, x, y)) continue;
            int k = 0;
            for (int i = 0; i < spot_count[a.t]; ++i) {
                int j = s[i].a - 1;
                k = 2 * k + (j < 0 ? at(p, x + s[i].x, y + s[i].y) : at(p, x + a.x[j], y + a.y[j]));
            }
            code(e, cx + k, at(p, x, y));
        }
    }
}
static void code_refined(Coder *e, Byte *cx, Pic p, Pic r, int64_t dx, int64_t dy, Template a, bool tp)
{
    int ltp = 0;
    for (int y = 0; y < p.h; ++y) {
        int64_t v = y - dy;
        if (tp) {
            int typical = 1;
            for (int x = 0; x < p.w; ++x) {
                int sum = 0;
                for (int i = 0; i < 9; ++i) sum += at(r, x - dx + i % 3 - 1, v + i / 3 - 1);
                if (sum % 9 == 0 && at(p, x, y) != sum / 9) typical = 0;
            }
            code(e, cx + (a.t ? 0x80 : 0x100), typical ^ ltp);
            ltp = typical;
        }
        for (int x = 0; x < p.w; ++x) {
            int64_t u = x - dx;
            int sum = 0;
            for (int i = 0; i < 9; ++i) sum += at(r, u + i % 3 - 1, v + i / 3 - 1);
            if (ltp && sum % 9 == 0) continue;
            int k = at(p, x - 1, y) | at(p, x + 1, y - 1) << 1 | at(p, x, y - 1) << 2;
            if (a.t)
                k |= at(p, x - 1, y - 1) << 3 | at(r, u + 1, v + 1) << 4 | at(r, u, v + 1) << 5 | at(r, u + 1, v) << 6 |
                     at(r, u, v) << 7 | at(r, u - 1, v) << 8 | at(r, u, v - 1) << 9;
            else
                k |= at(p, x + a.x[0], y + a.y[0]) << 3 | at(r, u + 1, v + 1) << 4 | at(r, u, v + 1) << 5 |
                     at(r, u - 1, v + 1) << 6 | at(r, u + 1, v) << 7 | at(r, u, v) << 8 | at(r, u - 1, v) << 9 |
                     at(r, u + 1, v - 1) << 10 | at(r, u, v - 1) << 11 | at(r, u + a.x[1], v + a.y[1]) << 12;
            code(e, cx + k, at(p, x, y));
        }
    }
}

// ---- T.6 -----------------------------------------------------------------
static void word_out(Out *o, const char *s)
{
    while (*s) obits(o, (uint32_t)(*s++ - '0'), 1);
}
static void run_out(Out *o, int color, int n)
{
    while (n >= 2560) {
        word_out(o, long_runs[12]);
        n -= 2560;
    }
    if (n >= 1792) {
        word_out(o, long_runs[(n - 1792) / 64]);
        n -= n / 64 * 64;
    }
    if (n >= 64) {
        word_out(o, runs[color][63 + n / 64]);
        n %= 64;
    }
    word_out(o, runs[color][n]);
}
static int change(Pic p, int y, int x, int color)  // first pixel from x on that differs
{
    while (x < p.w && at(p, x, y) == color) ++x;
    return x;
}
static void code_fax(Out *o, Pic p, bool end, bool aligned)
{
    static const char *const vertical[] = {"0000010", "000010", "010", "1", "011", "000011", "0000011"};
    for (int y = 0; y < p.h; ++y) {
        if (aligned) oalign(o);
        int a0 = -1, color = 0;
        while (a0 < p.w) {
            int a1 = change(p, y, a0 < 0 ? 0 : a0, color);
            // b1: the first change on the line above right of a0 to the other colour.
            int b1 = a0 + 1;
            while (b1 < p.w && !(at(p, b1, y - 1) != color && at(p, b1 - 1, y - 1) == color)) ++b1;
            int b2 = change(p, y - 1, b1, !color);
            if (b2 < a1) {
                word_out(o, "0001");
                a0 = b2;
            } else if (abs(a1 - b1) <= 3) {
                word_out(o, vertical[a1 - b1 + 3]);
                a0 = a1;
                color ^= 1;
            } else {
                int a2 = change(p, y, a1, !color);
                word_out(o, "001");
                run_out(o, color, a1 - (a0 < 0 ? 0 : a0));
                run_out(o, !color, a2 - a1);
                a0 = a2;
            }
        }
    }
    if (end) obits(o, 0x1001, 24);
    oalign(o);
}
static void code_mmr(Out *o, Pic p, bool end) { code_fax(o, p, end, false); }

// ---- Annex B -------------------------------------------------------------
typedef struct {
    Line v[64];
    uint32_t code[64];
    int n;
} Huff;
static void assign(Huff *h)
{
    uint32_t next = 0;
    for (int k = 1; k <= 32; ++k) {
        for (int i = 0; i < h->n; ++i)
            if (h->v[i].length == k) h->code[i] = next++;
        next <<= 1;
    }
}
static Huff standard_table(int i)
{
    Huff h = {.n = 24};
    memcpy(h.v, standard[i], 24 * sizeof(Line));
    assign(&h);
    return h;
}
static bool huff_has(const Huff *h, int64_t v)
{
    for (int i = 0; i < h->n; ++i) {
        const Line *l = h->v + i;
        if (l->length &&
            (l->low == OOB
                 ? v == OOB
                 : v != OOB && (l->extra < 0 ? v <= l->low : v >= l->low && v - l->low < INT64_C(1) << l->extra)))
            return true;
    }
    return false;
}
static void code_huff(Out *o, const Huff *h, int64_t v)
{
    for (int i = 0; i < h->n; ++i) {
        const Line *l = h->v + i;
        if (!l->length) continue;
        if (l->low == OOB
                ? v != OOB
                : v == OOB || (l->extra < 0 ? v > l->low : v < l->low || v - l->low >= INT64_C(1) << l->extra))
            continue;
        obits(o, h->code[i], l->length);
        if (l->low != OOB) obits(o, (uint32_t)(l->extra < 0 ? l->low - v : v - l->low), l->extra < 0 ? 32 : l->extra);
        return;
    }
    abort();
}
// Lengths of a complete code for n lines.
static void lengths(int *len, int n)
{
    len[0] = n > 1 ? 0 : 1;
    for (int have = 1; have < n; ++have) {
        int i = below(have);
        while (len[i] > 9) i = below(have);
        len[have] = ++len[i];
    }
}
// A table for a segment of type 53 that has all numbers from -40 to 400 and more.
static Huff own_table(Out *seg, bool with_oob)
{
    Huff h = {0};
    int len[40], low = -(1 + below(300)), n = 0;
    int64_t base = low;
    while (base < 300) {
        int r = below(8);
        h.v[n].low = base;
        h.v[n++].extra = r;
        base += INT64_C(1) << r;
        if (n == 34) {
            h.v[n].low = base;
            h.v[n++].extra = 9;
            base += 512;
            break;
        }
    }
    int high = (int)base;
    h.v[n++] = (Line){0, -32, low - 1};
    h.v[n++] = (Line){0, 32, high};
    if (with_oob) h.v[n++] = (Line){0, 0, OOB};
    h.n = n;
    lengths(len, n);
    for (int i = 0; i < n; ++i) h.v[i].length = len[i];
    assign(&h);
    o8(seg, (unsigned)with_oob | 3 << 1 | 3 << 4);
    o32(seg, (uint32_t)low);
    o32(seg, (uint32_t)high);
    for (int i = 0; i < n; ++i) {
        obits(seg, (uint32_t)len[i], 4);
        if (i < n - 2 - with_oob) obits(seg, (uint32_t)h.v[i].extra, 4);
    }
    oalign(seg);
    return h;
}

// ---- Segments ------------------------------------------------------------
typedef struct {
    uint32_t id;
    int type, count;
    Pic *symbols;  // or patterns, or a region that is kept
    Huff table;
    Byte *gb, *gr;
    Template at, rat;
    bool huff, aggregate, retained;
} Known;
static Known known[64];
static int known_count;
static uint32_t next_id;
static bool common;  // part of the globals, which belong to no page
static char story[4096];
#define tell(...) snprintf(story + strlen(story), sizeof story - strlen(story), __VA_ARGS__)

static void header(Out *o, int type, const int *refs, int n, Out data, uint32_t length)
{
    o32(o, next_id);
    bool wide = chance(20);
    o8(o, (unsigned)type | (wide ? 64u : 0));
    if (n > 4 || chance(20)) {
        o32(o, 7u << 29 | (unsigned)n);
        for (int i = 0; i < (n + 8) / 8; ++i) o8(o, any() & 255);
    } else o8(o, (unsigned)n << 5);
    for (int i = 0; i < n; ++i) {
        uint32_t id = known[refs[i]].id;
        if (next_id <= 256) o8(o, id);
        else if (next_id <= 65536) o16(o, id);
        else o32(o, id);
    }
    if (wide) o32(o, !common);
    else o8(o, !common);
    o32(o, length == UINT32_MAX ? length : (uint32_t)data.n);
    oadd(o, data);
}
static Known *remember(int type)
{
    Known *k = known + known_count++;
    *k = (Known){.id = next_id, .type = type};
    next_id += chance(10) ? 1 + any() % 40000 : 1;
    return k;
}
static void at_out(Out *o, Template a)
{
    for (int i = 0; i < a.n; ++i) {
        o8(o, (unsigned)a.x[i] & 255);
        o8(o, (unsigned)a.y[i] & 255);
    }
}

// Numbers go out by arithmetic coding or by a Huffman table.
typedef struct {
    bool huff;
    Coder e;
    Out o;
    Tree ia[FIELDS];
    Huff ht[FIELDS], codes;
    Byte *iaid, *gb, *gr;
    int id_bits;
    Template at, rat;
    Pic *symbols;
    int count;
} Writer;
static void num(Writer *w, int field, int64_t v)
{
    if (w->huff) code_huff(&w->o, &w->ht[field], v);
    else code_int(&w->e, w->ia[field], v);
}
static bool can(Writer *w, int field, int64_t v) { return !w->huff || huff_has(&w->ht[field], v); }
static void id_out(Writer *w, int id)
{
    if (!w->huff) code_id(&w->e, w->iaid, id, w->id_bits);
    else if (w->codes.n) obits(&w->o, w->codes.code[id], w->codes.v[id].length);
    else obits(&w->o, (uint32_t)id, w->id_bits);
}
static void refined_out(Writer *w, Pic p, Pic r, int64_t dx, int64_t dy)
{
    if (!w->huff) {
        code_refined(&w->e, w->gr, p, r, dx, dy, w->rat, false);
        return;
    }
    Coder e = coder();
    code_refined(&e, w->gr, p, r, dx, dy, w->rat, false);
    Out o = flush(&e);
    num(w, RSIZE, (int64_t)o.n);
    oalign(&w->o);
    oadd(&w->o, o);
}
static Pic retouched(Pic r, int w, int h, int64_t dx, int64_t dy)
{
    Pic p = pic(w, h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) p.v[y * w + x] = (Byte)(at(r, x - dx, y - dy) ^ chance(5));
    return p;
}
static int small(int n) { return below(2 * n + 1) - n; }

// 6.4.5 to the letter, for a model bitmap that is already filled.
static void write_text(Writer *w, Pic region, unsigned flags, int instances)
{
    int logstrip = flags >> 2 & 3, strips = 1 << logstrip, corner = flags >> 4 & 3, op = flags >> 7 & 3,
        offset = flags >> 10 & 31;
    if (offset > 15) offset -= 32;
    bool transposed = flags & 64;
    int along = transposed ? region.h : region.w, across = transposed ? region.w : region.h;
    int64_t dt = 1 + below(3), stript = -dt * strips, firsts = 0;
    num(w, DT, dt);
    while (instances) {
        do dt = chance(70) ? 1 + below(across / strips / 4 + 2) : small(3);
        while (!can(w, DT, dt));
        if (stript + dt * strips > across + 20) dt = 1;
        num(w, DT, dt);
        stript += dt * strips;
        int64_t dfs;
        do dfs = below(along + 1) - firsts - below(9);
        while (!can(w, FS, dfs));
        num(w, FS, dfs);
        firsts += dfs;
        int64_t curs = firsts;
        for (bool first = true;; first = false) {
            if (!first) {
                int64_t ids;
                if (!instances || chance(20)) {
                    num(w, DS, OOB);
                    break;
                }
                do ids = small(chance(80) ? 6 : 60);
                while (!can(w, DS, ids));
                num(w, DS, ids);
                curs += ids + offset;
            }
            int curt = below(strips);
            if (logstrip) {
                if (w->huff) obits(&w->o, (uint32_t)curt, logstrip);
                else num(w, IT, curt);
            }
            int64_t t = stript + curt;
            int id = below(w->count);
            while (w->huff && w->codes.n && !w->codes.v[id].length) id = below(w->count);
            id_out(w, id);
            Pic b = w->symbols[id];
            if (flags & 2) {
                bool ri = chance(50);
                if (w->huff) obits(&w->o, ri, 1);
                else num(w, RI, ri);
                if (ri) {
                    int rdw, rdh, rdx, rdy;
                    do rdw = small(4);
                    while (b.w + rdw < 1 || !can(w, RDW, rdw));
                    do rdh = small(4);
                    while (b.h + rdh < 1 || !can(w, RDH, rdh));
                    do rdx = small(3);
                    while (!can(w, RDX, rdx));
                    do rdy = small(3);
                    while (!can(w, RDY, rdy));
                    num(w, RDW, rdw);
                    num(w, RDH, rdh);
                    num(w, RDX, rdx);
                    num(w, RDY, rdy);
                    int64_t dx = (int64_t)floor(rdw / 2.) + rdx, dy = (int64_t)floor(rdh / 2.) + rdy;
                    Pic p = retouched(b, b.w + rdw, b.h + rdh, dx, dy);
                    refined_out(w, p, b, dx, dy);
                    b = p;
                }
            }
            if (!transposed && corner >= 2) curs += b.w - 1;
            if (transposed && !(corner & 1)) curs += b.h - 1;
            int64_t x = transposed ? t : curs, y = transposed ? curs : t;
            if (corner >= 2) x -= b.w - 1;    // the right corners
            if (!(corner & 1)) y -= b.h - 1;  // the bottom corners
            put(region, b, x, y, op);
            if (!transposed && corner < 2) curs += b.w - 1;
            if (transposed && corner & 1) curs += b.h - 1;
            --instances;
        }
    }
}

static Huff pick_table(int *choice, const int *numbers, int count, const int *own, int *refs, int *n, int k)
{
    *choice = below(count + (own[k] >= 0));
    if (*choice < count) return standard_table(numbers[*choice]);
    *choice = 3;
    refs[(*n)++] = own[k];
    return known[own[k]].table;
}

static int chosen(int type, int *refs, int most)
{
    int n = 0;
    for (int i = 0; i < known_count && n < most; ++i)
        if (known[i].type == type && chance(70)) refs[n++] = i;
    return n;
}

static void write_tables(Out *o)
{
    for (int i = 0; i < 9; ++i)
        if (chance(50)) {
            Out s = out();
            Huff h = own_table(&s, i < 2);
            header(o, 53, NULL, 0, s, 0);
            remember(53)->table = h;
        }
    tell("tables ");
}
static void own_tables(int *own, int n, unsigned with_oob)
{
    for (int k = 0; k < n; ++k) {
        own[k] = -1;
        for (int i = 0; i < known_count; ++i)
            if (known[i].type == 53 && (known[i].table.v[known[i].table.n - 1].low == OOB) == (with_oob >> k & 1) &&
                chance(50))
                own[k] = i;
    }
}

static void write_dictionary(Out *o, bool huff)
{
    int refs[80], n = chosen(0, refs, 3), dicts = n;
    Writer *w = grab(sizeof *w);
    bool aggregate = chance(40), reuse = false, retain = chance(40);
    int t = below(4), rt = below(2), fresh = 1 + below(12);
    Known *last = n ? known + refs[n - 1] : NULL;
    *w = (Writer){.huff = huff,
                  .at = moved(usual(t, false), 30),
                  .rat = {.t = rt, .n = rt ? 0 : 2, .x = {-1, -1}, .y = {-1, -1}}};
    w->rat = moved(w->rat, 30);
    w->gb = grab(65536);
    w->gr = grab(8192);
    if (last && last->retained && last->huff == huff && last->aggregate == aggregate && (!huff || aggregate) &&
        chance(80)) {
        reuse = true;
        t = last->at.t;
        rt = last->rat.t;
        w->at = last->at;
        w->rat = last->rat;
        memcpy(w->gb, last->gb, 65536);
        memcpy(w->gr, last->gr, 8192);
    }
    if (huff && !aggregate) reuse = retain = false;
    Pic *all = grab(sizeof(Pic) * 1024);
    int count = 0;
    for (int i = 0; i < dicts; ++i)
        for (int j = 0; j < known[refs[i]].count; ++j)
            if (count < 900) all[count++] = known[refs[i]].symbols[j];
    int imported = count, total = count + fresh, choice[4] = {0};
    if (huff) {
        int own[4];
        own_tables(own, 4, 2);
        w->ht[DH] = pick_table(choice, (int[]){4, 5}, 2, own, refs, &n, 0);
        w->ht[DW] = pick_table(choice + 1, (int[]){2, 3}, 2, own, refs, &n, 1);
        w->ht[BMSIZE] = pick_table(choice + 2, (int[]){1}, 1, own, refs, &n, 2);
        w->ht[AGGINST] = pick_table(choice + 3, (int[]){1}, 1, own, refs, &n, 3);
        w->ht[EX] = standard_table(1);
        w->ht[FS] = standard_table(6);
        w->ht[DS] = standard_table(8);
        w->ht[DT] = standard_table(11);
        w->ht[RDW] = w->ht[RDH] = w->ht[RDX] = w->ht[RDY] = standard_table(15);
        w->ht[RSIZE] = standard_table(1);
        w->o = out();
    } else w->e = coder();
    w->id_bits = 0;
    while (1 << w->id_bits < total) ++w->id_bits;
    if (huff && !w->id_bits) w->id_bits = 1;
    w->iaid = grab((size_t)1 << w->id_bits);
    w->symbols = all;
    int height = 0;
    while (count < total) {
        int dh;
        do dh = height ? small(9) : 1 + below(20);
        while (height + dh < (chance(5) ? 0 : 1) || !can(w, DH, dh));
        num(w, DH, dh);
        height += dh;
        int width = 0, first = count, some = 1 + below(total - count);
        while (some--) {
            int dw;
            do dw = width ? small(9) : 1 + below(chance(90) ? 30 : 150);
            while (width + dw < (chance(5) ? 0 : 1) || !can(w, DW, dw));
            num(w, DW, dw);
            width += dw;
            Pic p;
            if (!aggregate) {
                p = drawing(width, height);
                if (!huff) code_generic(&w->e, w->gb, p, w->at, false, NULL);
            } else {
                int k = count ? below(chance(10) ? 4 : 3) + (count && chance(90)) : 0;
                num(w, AGGINST, k);
                w->count = count;
                if (k == 1) {
                    int id = below(count), dx, dy;
                    do dx = small(5);
                    while (!can(w, RDX, dx));
                    do dy = small(5);
                    while (!can(w, RDY, dy));
                    p = retouched(all[id], width, height, dx, dy);
                    id_out(w, id);
                    num(w, RDX, dx);
                    num(w, RDY, dy);
                    refined_out(w, p, all[id], dx, dy);
                } else {
                    p = pic(width, height);
                    write_text(w, p, 2 | 1 << 4, k);
                }
            }
            all[count++] = p;
        }
        num(w, DW, OOB);
        if (huff && !aggregate) {
            int sum = 0;
            for (int i = first; i < count; ++i) sum += all[i].w;
            Pic wide = pic(sum, height);
            for (int i = first, x = 0; i < count; x += all[i++].w) put(wide, all[i], x, 0, 0);
            Out data = out();
            bool plain = chance(40) || !sum || !height;
            if (plain)
                for (int y = 0; y < height; ++y) {
                    for (int x = 0; x < sum; ++x) obits(&data, (uint32_t)at(wide, x, y), 1);
                    oalign(&data);
                }
            else code_mmr(&data, wide, chance(30));
            num(w, BMSIZE, plain ? 0 : (int64_t)data.n);
            oalign(&w->o);
            oadd(&w->o, data);
        }
    }
    // Which ones are handed on.
    Byte on[1024];
    int percent = chance(50) ? 100 : 60, exported = 0;
    for (int i = 0; i < total; ++i) exported += on[i] = i >= imported ? chance(percent) : chance(20);
    Pic *given = grab(sizeof(Pic) * (size_t)(exported + 1));
    for (int i = 0, k = 0; i < total; ++i)
        if (on[i]) given[k++] = all[i];
    for (int i = 0, flag = 0; i < total; flag ^= 1) {
        int run = 0;
        while (i + run < total && on[i + run] == flag) ++run;
        num(w, EX, run);
        i += run;
    }
    Out s = out();
    o16(&s, (unsigned)(huff | aggregate << 1 | choice[0] << 2 | choice[1] << 4 | (choice[2] ? 64 : 0) |
                       (choice[3] ? 128 : 0) | reuse << 8 | retain << 9 | (huff ? 0 : t) << 10 | rt << 12));
    if (!huff) at_out(&s, w->at);
    if (aggregate) at_out(&s, w->rat);
    o32(&s, (uint32_t)exported);
    o32(&s, (uint32_t)fresh);
    oadd(&s, huff ? w->o : flush(&w->e));
    header(o, 0, refs, n, s, 0);
    Known *k = remember(0);
    k->symbols = given;
    k->count = exported;
    k->gb = w->gb;
    k->gr = w->gr;
    k->at = w->at;
    k->rat = w->rat;
    k->huff = huff;
    k->aggregate = aggregate;
    k->retained = retain;
    tell("dictionary(%s%s%s t%d %d of %d) ", huff ? "huff" : "arith", aggregate ? " agg" : "", reuse ? " reuse" : "", t,
         exported, total);
}

static void region_out(Out *s, Pic p, int x, int y, int op)
{
    o32(s, (uint32_t)p.w);
    o32(s, (uint32_t)p.h);
    o32(s, (uint32_t)x);
    o32(s, (uint32_t)y);
    o8(s, (unsigned)op);
}

static bool write_text_region(Out *o, Out *body, Pic p, bool huff)
{
    int refs[80], n = chosen(0, refs, 6);
    Writer *w = grab(sizeof *w);
    Pic *all = grab(sizeof(Pic) * 8192);
    int count = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < known[refs[i]].count; ++j) all[count++] = known[refs[i]].symbols[j];
    if (!count) return false;
    int rt = below(2), choice[8] = {0}, instances = 1 + below(40);
    bool refinement = chance(50);
    unsigned flags = (unsigned)huff | (refinement ? 2u : 0) | (unsigned)below(4) << 2 | (unsigned)below(4) << 4 |
                     (unsigned)below(2) << 6 | (unsigned)below(4) << 7 | (unsigned)below(2) << 9 |
                     (unsigned)below(32) << 10 | (unsigned)(refinement && rt) << 15;
    *w = (Writer){
        .huff = huff, .rat = {.t = rt, .n = rt ? 0 : 2, .x = {-1, -1}, .y = {-1, -1}}, .symbols = all, .count = count};
    w->rat = moved(w->rat, 30);
    w->gr = grab(8192);
    if (flags & 512) memset(p.v, 1, (size_t)p.w * (size_t)p.h);
    Out *s = body;
    o16(s, flags);
    if (huff) {
        int own[8];
        own_tables(own, 8, 2);
        w->ht[FS] = pick_table(choice, (int[]){6, 7}, 2, own, refs, &n, 0);
        w->ht[DS] = pick_table(choice + 1, (int[]){8, 9, 10}, 3, own, refs, &n, 1);
        w->ht[DT] = pick_table(choice + 2, (int[]){11, 12, 13}, 3, own, refs, &n, 2);
        w->ht[RDW] = pick_table(choice + 3, (int[]){14, 15}, 2, own, refs, &n, 3);
        w->ht[RDH] = pick_table(choice + 4, (int[]){14, 15}, 2, own, refs, &n, 4);
        w->ht[RDX] = pick_table(choice + 5, (int[]){14, 15}, 2, own, refs, &n, 5);
        w->ht[RDY] = pick_table(choice + 6, (int[]){14, 15}, 2, own, refs, &n, 6);
        w->ht[RSIZE] = pick_table(choice + 7, (int[]){1}, 1, own, refs, &n, 7);
        unsigned v = 0;
        for (int i = 0; i < 7; ++i) v |= (unsigned)choice[i] << 2 * i;
        o16(s, v | (choice[7] ? 16384u : 0));
        w->o = out();
    }
    if (refinement) at_out(s, w->rat);
    o32(s, (uint32_t)instances);
    if (huff) {
        // Symbol ID codes: only the first 60 symbols can be used.
        int len[64], some = count < 60 ? count : 60, used[35] = {0};
        lengths(len, some);
        w->codes.n = some;
        for (int i = 0; i < some; ++i) w->codes.v[i] = (Line){len[i], 0, i};
        assign(&w->codes);
        w->count = some;
        Huff rl = {.n = 35};
        int rlen[8] = {0};
        // A complete code for 0 to 15, 32, 33 and 34 of four and five bits.
        (void)rlen;
        for (int i = 0; i < 35; ++i) {
            bool in = i < 11 || i >= 32;
            rl.v[i] = (Line){in ? (i < 2 ? 3 : 4) : 0, 0, i};
            used[i] = in;
        }
        (void)used;
        assign(&rl);
        for (int i = 0; i < 35; ++i) obits(&w->o, (uint32_t)rl.v[i].length, 4);
        for (int i = 0; i < count;) {
            int l = i < some ? len[i] : 0, same = 1;
            while (i + same < count && (i + same < some ? len[i + same] : 0) == l) ++same;
            if (i && l == (i - 1 < some ? len[i - 1] : 0) && same >= 3 && chance(80)) {
                int k = same > 6 ? 6 : same;
                obits(&w->o, rl.code[32], rl.v[32].length);
                obits(&w->o, (uint32_t)k - 3, 2);
                i += k;
            } else if (!l && same >= 11 && chance(80)) {
                int k = same > 138 ? 138 : same;
                obits(&w->o, rl.code[34], rl.v[34].length);
                obits(&w->o, (uint32_t)k - 11, 7);
                i += k;
            } else if (!l && same >= 3 && chance(80)) {
                int k = same > 10 ? 10 : same;
                obits(&w->o, rl.code[33], rl.v[33].length);
                obits(&w->o, (uint32_t)k - 3, 3);
                i += k;
            } else {
                obits(&w->o, rl.code[l], rl.v[l].length);
                ++i;
            }
        }
        oalign(&w->o);
    } else {
        w->e = coder();
        while (1 << w->id_bits < count) ++w->id_bits;
        w->iaid = grab((size_t)1 << w->id_bits);
    }
    write_text(w, p, flags, instances);
    oadd(s, huff ? w->o : flush(&w->e));
    memcpy(o->p, refs, sizeof(int) * (size_t)n);
    o->n = (size_t)n;
    tell("text(%s%s%s corner %u strips %u op %u) ", huff ? "huff" : "arith", refinement ? " refined" : "",
         flags & 64 ? " transposed" : "", flags >> 4 & 3, 1u << (flags >> 2 & 3), flags >> 7 & 3);
    return true;
}

static void write_patterns(Out *o)
{
    int pw = 1 + below(chance(80) ? 12 : 90), ph = 1 + below(12), count = 1 + below(chance(90) ? 20 : 300),
        t = below(4);
    bool mmr_coded = chance(30);
    Pic all = pic(pw * count, ph), *each = grab(sizeof(Pic) * (size_t)count);
    for (int i = 0; i < count; ++i) {
        each[i] = drawing(pw, ph);
        put(all, each[i], i * pw, 0, 0);
    }
    Out s = out();
    o8(&s, (unsigned)(mmr_coded | t << 1));
    o8(&s, (unsigned)pw);
    o8(&s, (unsigned)ph);
    o32(&s, (uint32_t)count - 1);
    if (mmr_coded) code_mmr(&s, all, chance(50));
    else {
        Coder e = coder();
        Template a = usual(t, false);
        a.x[0] = -pw;
        a.y[0] = 0;
        code_generic(&e, grab(65536), all, a, false, NULL);
        oadd(&s, flush(&e));
    }
    header(o, 16, NULL, 0, s, 0);
    Known *k = remember(16);
    k->symbols = each;
    k->count = count;
    tell("patterns(%s %d of %dx%d) ", mmr_coded ? "mmr" : "arith", count, pw, ph);
}

static bool write_halftone(Out *o, Out *s, Pic p)
{
    int refs[8], n = chosen(16, refs, 1);
    if (!n) return false;
    Known *k = known + refs[0];
    int pw = k->symbols[0].w, ph = k->symbols[0].h, t = below(4), op = below(5), depth = 0;
    bool mmr_coded = chance(30), skip = !mmr_coded && chance(50), filled = chance(30);
    while (1 << depth < k->count) ++depth;
    int rx = chance(40) ? 256 * pw : below(256 * pw + 256), ry = chance(40) ? 0 : below(256 * ph + 256);
    int w = 1 + below(40), h = 1 + below(40);
    int64_t gx = 256 * (int64_t)small(p.w) + below(256), gy = 256 * (int64_t)small(p.h) + below(256);
    if (chance(40)) gx = gy = 0;
    if (filled) memset(p.v, 1, (size_t)p.w * (size_t)p.h);
    int *v = grab(sizeof(int) * (size_t)(w * h));
    Pic omit = pic(w, h);
    for (int m = 0; m < h; ++m)
        for (int i = 0; i < w; ++i) {
            int64_t x = (gx + m * ry + i * rx) >> 8, y = (gy + m * rx - i * ry) >> 8;
            v[m * w + i] = chance(50) ? (m * 3 + i) % k->count : below(k->count);
            if (skip && (x + pw <= 0 || x >= p.w || y + ph <= 0 || y >= p.h)) {
                omit.v[m * w + i] = 1;
                v[m * w + i] = 0;
            }
            put(p, k->symbols[v[m * w + i]], x, y, op);
        }
    o8(s, (unsigned)(mmr_coded | t << 1 | skip << 3 | op << 4 | filled << 7));
    o32(s, (uint32_t)w);
    o32(s, (uint32_t)h);
    o32(s, (uint32_t)gx);
    o32(s, (uint32_t)gy);
    o16(s, (unsigned)rx);
    o16(s, (unsigned)ry);
    Coder e = coder();
    Byte *cx = grab(65536);
    for (int j = depth; j--;) {
        Pic plane = pic(w, h);
        for (int i = 0; i < w * h; ++i) plane.v[i] = (Byte)((v[i] >> j ^ v[i] >> (j + 1)) & 1);
        if (mmr_coded) code_mmr(s, plane, true);
        else code_generic(&e, cx, plane, usual(t, false), false, skip ? &omit : NULL);
    }
    if (!mmr_coded && depth) oadd(s, flush(&e));
    memcpy(o->p, refs, sizeof(int));
    o->n = 1;
    tell("halftone(%s t%d%s op %d %dx%d vector %d,%d) ", mmr_coded ? "mmr" : "arith", t, skip ? " skip" : "", op, w, h,
         rx, ry);
    return true;
}

// A region of any kind, on the page or kept for a refinement.
// Draws something and writes it as the contents of a generic region, whose header is in s. The length of an open one
// is left out.
static uint32_t write_generic(Out *s, Pic p)
{
    Pic d = drawing(p.w, p.h);
    memcpy(p.v, d.v, (size_t)p.w * (size_t)p.h);
    bool mmr_coded = chance(25), tp = chance(50), more = chance(20), open = chance(25);
    int t = more ? 0 : below(4);
    Template a = moved(usual(t, more), chance(50) ? 0 : 50);
    if (mmr_coded) tp = more = false;
    o8(s, (unsigned)(mmr_coded | t << 1 | tp << 3 | more << 4));
    if (mmr_coded) code_mmr(s, p, true);
    else {
        at_out(s, a);
        Coder e = coder();
        code_generic(&e, grab(65536), p, a, tp, NULL);
        oadd(s, flush(&e));
    }
    tell("generic(%s t%d%s%s%s) ", mmr_coded ? "mmr" : "arith", t, tp ? " tp" : "", more ? " extended" : "",
         open ? " open" : "");
    if (!open) return 0;
    if (mmr_coded) o16(s, 0);
    o32(s, (uint32_t)p.h);
    // The header may promise more rows than there are.
    int more_rows = p.h + below(3) * 50;
    s->p[4] = 0;
    s->p[5] = 0;
    s->p[6] = (Byte)(more_rows >> 8);
    s->p[7] = (Byte)more_rows;
    return UINT32_MAX;
}

static void write_region(Out *o, Pic page)
{
    int w = 1 + below(chance(80) ? page.w : 2 * page.w), h = 1 + below(chance(80) ? page.h : 2 * page.h);
    int x = chance(30) ? 0 : small(page.w), y = chance(30) ? 0 : small(page.h), op = below(5), kind = below(5),
        type = 0;
    Out s = out(), list = out();
    Pic p = pic(w, h);
    uint32_t length = 0;
    region_out(&s, p, x, y, op);
    if (kind == 0 && write_text_region(&list, &s, p, chance(50))) type = 4;
    else if (kind == 1 && write_halftone(&list, &s, p)) type = 20;
    else if (kind == 2) {
        // Of an earlier region, or of what the page shows there.
        int t = below(2), refs[8], n = chosen(36, refs, 1);
        bool tp = chance(50);
        Template a = moved((Template){.t = t, .n = t ? 0 : 2, .x = {-1, -1}, .y = {-1, -1}}, 40);
        if (!t && chance(20)) a.y[1] = below(9);
        Pic from = n ? known[refs[0]].symbols[0] : pic(w, h);
        if (!n)
            for (int i = 0; i < w * h; ++i) from.v[i] = (Byte)at(page, x + i % w, y + i / w);
        if (n) {
            p = pic(w = from.w, h = from.h);
            s = out();
            region_out(&s, p, x, y, op);
        }
        // At its edges the page goes on beyond the region.
        for (int i = 0; i < w * h; ++i) p.v[i] = (Byte)(from.v[i] ^ chance(chance(50) ? 1 : 10));
        o8(&s, (unsigned)(t | tp << 1));
        at_out(&s, a);
        Coder e = coder();
        if (n) code_refined(&e, grab(8192), p, from, 0, 0, a, tp);
        else code_refined(&e, grab(8192), p, page, -x, -y, a, tp);
        oadd(&s, flush(&e));
        type = 40;
        memcpy(list.p, refs, sizeof(int));
        list.n = (size_t)n;
        tell("refinement(t%d%s of %s) ", t, tp ? " tp" : "", n ? "region" : "page");
    } else {
        type = 36;
        length = write_generic(&s, p);
    }
    bool keep = !length && chance(type == 36 ? 30 : 10);
    if (type == 40 && list.n) keep = keep && chance(30);
    header(o, keep ? type : type + (length || chance(50) ? 2 : 3), (int *)(void *)list.p, (int)list.n, s, length);
    Known *k = remember(keep ? 36 : 99);
    k->symbols = grab(sizeof(Pic));
    k->symbols[0] = p;
    if (keep) tell("(kept) ");
    else put(page, p, x, y, op);
}

// Neither globals that are kept nor other threads must change a page, whatever is in it, nor may
// the page change the globals.
static Pool *pool;
static bool alike(Bytes data, Bytes globals, int w, int h, Byte *result, Keepsake *keep)
{
    size_t size = ((size_t)w + 7) / 8 * (size_t)h, before = mem_used();
    Byte *other = malloc(size);
    if (!other) abort();
    bool drawn = jbig2_shared(data, globals, w, h, result, NULL, NULL), ok = mem_used() == before;
    for (int i = 0; ok && i < 4; ++i) {
        backwards = !i;
        ok = jbig2_shared(data, globals, w, h, other, i < 2 ? NULL : keep, i < 3 ? pool : NULL) == drawn &&
             (!drawn || !memcmp(result, other, size)) && (i > 1 || mem_used() == before);
    }
    free(other);
    return ok;
}

static void damage(Bytes data, Bytes globals, int w, int h, Byte *result, Keepsake *keep)
{
    bool global = globals.len && chance(40);
    Bytes *b = global ? &globals : &data;
    size_t n = b->len;
    if (!n) return;
    size_t from = (size_t)any() % n;
    int kind = below(8);
    if (!kind) n = from;
    Byte *p = malloc(n ? n : 1);
    if (!p) abort();
    memcpy(p, b->data, n);
    if (kind == 1) memset(p + from, chance(50) ? 0 : 255, 1 + (size_t)any() % (n - from));
    else if (kind == 2) {
        size_t some = 1 + (size_t)any() % (n - from);
        memmove(p + from, p + (size_t)any() % (n - some + 1), some);
    } else if (kind)
        for (int flips = kind < 6 ? 1 : 2 + below(12); flips--; from = (size_t)any() % n)
            p[from] ^= (Byte)(1u << below(8));
    *b = (Bytes){p, n};
    if (!alike(data, globals, w, h, result, keep)) abort();
    free(p);
}

static Bytes exact(Out o)
{
    Byte *p = malloc(o.n ? o.n : 1);
    if (!p) abort();
    memcpy(p, o.p, o.n);
    return (Bytes){p, o.n};
}

// The tables of Annex B are complete codes, and their ranges have no gaps.
static bool check_tables(void)
{
    bool ok = true;
    for (int i = 1; i < 16; ++i) {
        uint64_t sum = 0;
        int64_t next = OOB;
        for (int k = 0; k < 24; ++k) {
            const Line *l = &standard[i][k];
            if (!l->length) continue;
            sum += UINT64_C(1) << (32 - l->length);
            if (l->low == OOB || l->extra < 0) continue;
            if (next != OOB && next != l->low) ok = false;
            next = l->low + (INT64_C(1) << l->extra);
        }
        for (int k = 0; k < 24; ++k)
            if (standard[i][k].extra < 0 && standard[i][k].low != standard[i][0].low - 1) ok = false;
        if (sum != UINT64_C(1) << 32) ok = false;
        if (!ok) {
            printf("table B.%d is wrong\n", i);
            return false;
        }
    }
    return ok;
}

// ---- One large page for measurements -------------------------------------
static void segment_out(Out *o, int type, const int *refs, int n, Out s)
{
    o32(o, next_id);
    o8(o, (unsigned)type);
    o8(o, (unsigned)n << 5);
    for (int i = 0; i < n; ++i) o8(o, (unsigned)refs[i]);
    o8(o, 1);
    o32(o, (uint32_t)s.n);
    oadd(o, s);
    ++next_id;
}

typedef struct {
    Pic p;
    int x, y, id;
} Mark;
static int by_size(const void *a, const void *b)
{
    const Pic *p = &((const Mark *)a)->p, *q = &((const Mark *)b)->p;
    if (p->h != q->h) return p->h - q->h;
    if (p->w != q->w) return p->w - q->w;
    return memcmp(p->v, q->v, (size_t)p->w * (size_t)p->h);
}
static int by_place(const void *a, const void *b)
{
    const Mark *p = a, *q = b;
    int s = (p->y + p->p.h - 1) / 8, t = (q->y + q->p.h - 1) / 8;
    return s != t ? s - t : p->x - q->x;
}

// Connected marks become symbols, equal ones a single one.
static int marks(Pic page, Mark *m, int most)
{
    Byte *seen = grab((size_t)page.w * (size_t)page.h);
    int *stack = grab(sizeof(int) * (size_t)page.w * (size_t)page.h), n = 0;
    for (int i = 0; i < page.w * page.h; ++i) {
        if (!page.v[i] || seen[i]) continue;
        int top = 0, first = 0, x0 = page.w, x1 = 0, y0 = page.h, y1 = 0;
        stack[top++] = i;
        seen[i] = 1;
        while (first < top) {
            int k = stack[first++], x = k % page.w, y = k / page.w;
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (y < y0) y0 = y;
            if (y > y1) y1 = y;
            for (int j = 0; j < 9; ++j) {
                int u = x + j % 3 - 1, v = y + j / 3 - 1;
                if (at(page, u, v) && !seen[v * page.w + u]) {
                    seen[v * page.w + u] = 1;
                    stack[top++] = v * page.w + u;
                }
            }
        }
        if (n == most) abort();
        m[n] = (Mark){pic(x1 - x0 + 1, y1 - y0 + 1), x0, y0, 0};
        for (int k = 0; k < top; ++k) m[n].p.v[(stack[k] / page.w - y0) * m[n].p.w + stack[k] % page.w - x0] = 1;
        ++n;
    }
    return n;
}

static Out large_page(Pic page, const char *kind)
{
    Out o = out(), s = out();
    o32(&s, (uint32_t)page.w);
    o32(&s, (uint32_t)page.h);
    o32(&s, 0);
    o32(&s, 0);
    o8(&s, 64);
    o16(&s, 0);
    segment_out(&o, 48, NULL, 0, s);
    s = out();
    bool tp = strstr(kind, "-tp"), huff = strstr(kind, "-huff");
    if (!strncmp(kind, "generic", 7) || !strcmp(kind, "mmr")) {
        int t = kind[7] ? kind[7] - '0' : 0;
        region_out(&s, page, 0, 0, 0);
        if (*kind == 'm') {
            o8(&s, 1);
            code_mmr(&s, page, true);
        } else {
            Template a = usual(t, false);
            if (strstr(kind, "-at")) {
                a.x[0] = -12;
                a.y[0] = -5;
            }
            Coder e = coder();
            o8(&s, (unsigned)(t << 1 | tp << 3));
            at_out(&s, a);
            code_generic(&e, grab(65536), page, a, tp, NULL);
            oadd(&s, flush(&e));
        }
        segment_out(&o, 38, NULL, 0, s);
    } else if (!strncmp(kind, "refine", 6)) {
        // What the page shows by now is nothing.
        Pic from = pic(page.w, page.h);
        for (int i = 0; i < page.w * page.h; ++i) from.v[i] = page.v[i] ^ chance(1);
        region_out(&s, page, 0, 0, 0);
        Coder e = coder();
        Template a = usual(0, false);
        o8(&s, 0);
        at_out(&s, a);
        code_generic(&e, grab(65536), from, a, false, NULL);
        oadd(&s, flush(&e));
        segment_out(&o, 36, NULL, 0, s);
        s = out();
        region_out(&s, page, 0, 0, 0);
        a = (Template){.t = strstr(kind, "1") ? 1 : 0, .n = strstr(kind, "1") ? 0 : 2, .x = {-1, -1}, .y = {-1, -1}};
        e = coder();
        o8(&s, (unsigned)(a.t | tp << 1));
        at_out(&s, a);
        code_refined(&e, grab(8192), page, from, 0, 0, a, tp);
        oadd(&s, flush(&e));
        segment_out(&o, 42, (int[]){(int)next_id - 1}, 1, s);
    } else if (!strncmp(kind, "text", 4)) {
        Mark *m = grab(sizeof(Mark) * 200000);
        int n = marks(page, m, 200000), fresh = 0;
        qsort(m, (size_t)n, sizeof *m, by_size);
        Writer *w = grab(sizeof *w);
        *w = (Writer){.huff = huff, .at = usual(0, false)};
        w->symbols = grab(sizeof(Pic) * (size_t)n);
        for (int i = 0; i < n; ++i) {
            if (!i || by_size(m + i, m + i - 1)) w->symbols[fresh++] = m[i].p;
            m[i].id = fresh - 1;
        }
        while (1 << w->id_bits < fresh) ++w->id_bits;
        w->iaid = grab((size_t)1 << w->id_bits);
        w->gb = grab(65536);
        static const int fields[] = {DH, DW, BMSIZE, EX, FS, DS, DT}, numbers[] = {4, 2, 1, 1, 6, 8, 11};
        for (int i = 0; i < 7; ++i) w->ht[fields[i]] = standard_table(numbers[i]);
        w->e = coder();
        w->o = out();
        for (int i = 0, height = 0; i < fresh;) {
            int first = i, sum = 0;
            num(w, DH, w->symbols[i].h - height);
            height = w->symbols[i].h;
            for (int width = 0; i < fresh && w->symbols[i].h == height; width = w->symbols[i++].w) {
                num(w, DW, w->symbols[i].w - width);
                sum += w->symbols[i].w;
                if (!huff) code_generic(&w->e, w->gb, w->symbols[i], w->at, false, NULL);
            }
            num(w, DW, OOB);
            if (huff) {
                Pic wide = pic(sum, height);
                for (int k = first, x = 0; k < i; x += w->symbols[k++].w) put(wide, w->symbols[k], x, 0, 0);
                Out data = out();
                code_mmr(&data, wide, false);
                num(w, BMSIZE, (int64_t)data.n);
                oalign(&w->o);
                oadd(&w->o, data);
            }
        }
        num(w, EX, 0);
        num(w, EX, fresh);
        o16(&s, huff);
        if (!huff) at_out(&s, w->at);
        o32(&s, (uint32_t)fresh);
        o32(&s, (uint32_t)fresh);
        oadd(&s, huff ? w->o : flush(&w->e));
        segment_out(&o, 0, NULL, 0, s);
        printf("%d symbols of %zu bytes, ", fresh, s.n);

        s = out();
        region_out(&s, page, 0, 0, 0);
        o16(&s, (unsigned)huff | 3 << 2);  // strips of 8, bottom left corner
        if (huff) o16(&s, 0);
        o32(&s, (uint32_t)n);
        w->e = coder();
        w->o = out();
        if (huff) {
            // Eleven or so bits for every symbol.
            w->codes.n = 0;
            for (int i = 0; i < 35; ++i) obits(&w->o, i == w->id_bits, 4);
            for (int i = 0; i < fresh; ++i) obits(&w->o, 0, 1);
            oalign(&w->o);
        }
        qsort(m, (size_t)n, sizeof *m, by_place);
        num(w, DT, 1);
        int strip = -1, first = 0, last = 0;
        for (int i = 0; i < n; ++i) {
            int t = m[i].y + m[i].p.h - 1;
            if (!i || t / 8 != strip) {
                if (i) num(w, DS, OOB);
                num(w, DT, t / 8 - strip);
                num(w, FS, m[i].x - first);
                first = m[i].x;
                strip = t / 8;
            } else num(w, DS, m[i].x - last);
            if (huff) obits(&w->o, (uint32_t)t % 8, 3);
            else num(w, IT, t % 8);
            id_out(w, m[i].id);
            last = m[i].x + m[i].p.w - 1;
        }
        num(w, DS, OOB);
        oadd(&s, huff ? w->o : flush(&w->e));
        segment_out(&o, 6, (int[]){(int)next_id - 1}, 1, s);
        printf("%d instances of %zu bytes, ", n, s.n);
    } else if (!strncmp(kind, "halftone", 8)) {
        // Screens of 4x4 pixels, 17 shades, upright or at 45 degrees.
        Pic all = pic(4 * 17, 4);
        static const int order[] = {5, 6, 9, 10, 4, 7, 8, 11, 1, 2, 13, 14, 0, 3, 12, 15};
        for (int i = 0; i < 17; ++i)
            for (int k = 0; k < i; ++k) all.v[order[k] / 4 * all.w + 4 * i + order[k] % 4] = 1;
        o8(&s, 0);
        o8(&s, 4);
        o8(&s, 4);
        o32(&s, 16);
        Coder e = coder();
        Template a = usual(0, false);
        a.x[0] = -4;
        a.y[0] = 0;
        code_generic(&e, grab(65536), all, a, false, NULL);
        oadd(&s, flush(&e));
        segment_out(&o, 16, NULL, 0, s);
        s = out();
        region_out(&s, page, 0, 0, 0);
        bool slanted = strstr(kind, "45");
        int w = slanted ? (page.w + page.h) / 6 : page.w / 4, h = slanted ? (page.w + page.h) / 6 : page.h / 4;
        int64_t gx = slanted ? -(int64_t)page.h * 128 : 0, gy = slanted ? (int64_t)page.h * 128 : 0;
        int rx = slanted ? 768 : 1024, ry = slanted ? 768 : 0;
        o8(&s, (unsigned)(slanted ? 8 : 0));
        o32(&s, (uint32_t)w);
        o32(&s, (uint32_t)h);
        o32(&s, (uint32_t)gx);
        o32(&s, (uint32_t)gy);
        o16(&s, (unsigned)rx);
        o16(&s, (unsigned)ry);
        int *v = grab(sizeof(int) * (size_t)w * (size_t)h);
        Pic omit = pic(w, h);
        for (int m = 0; m < h; ++m)
            for (int i = 0; i < w; ++i) {
                int64_t x = (gx + m * (int64_t)ry + i * (int64_t)rx) >> 8,
                        y = (gy + m * (int64_t)rx - i * (int64_t)ry) >> 8;
                double g = 8 + 5 * sin((double)x / 170) + 4 * cos((double)y / 230) + below(100) / 100.;
                v[m * w + i] = g < 0 ? 0 : g > 16 ? 16 : (int)g;
                if (slanted && (x + 4 <= 0 || x >= page.w || y + 4 <= 0 || y >= page.h)) {
                    omit.v[m * w + i] = 1;
                    v[m * w + i] = 0;
                }
            }
        e = coder();
        Byte *cx = grab(65536);
        for (int j = 5; j--;) {
            Pic plane = pic(w, h);
            for (int i = 0; i < w * h; ++i) plane.v[i] = (Byte)((v[i] >> j ^ v[i] >> (j + 1)) & 1);
            code_generic(&e, cx, plane, usual(0, false), false, slanted ? &omit : NULL);
        }
        oadd(&s, flush(&e));
        segment_out(&o, 22, (int[]){(int)next_id - 1}, 1, s);
    } else abort();
    return o;
}

static int make_page(char **argv)
{
    FILE *f = fopen(argv[1], "rb");
    int w, h;
    if (!f || fscanf(f, "P4 %d %d", &w, &h) != 2) return 1;
    fgetc(f);
    heap_size = (size_t)3 << 30;
    heap = malloc(heap_size);
    Pic page = pic(w, h);
    size_t stride = ((size_t)w + 7) / 8;
    Byte *line = grab(stride);
    for (int y = 0; y < h; ++y) {
        if (fread(line, 1, stride, f) != stride) return 1;
        for (int x = 0; x < w; ++x) page.v[y * w + x] = line[x / 8] >> (7 - x % 8) & 1;
    }
    fclose(f);
    Out o = large_page(page, argv[0]);
    f = fopen(argv[2], "wb");
    if (!f || fwrite(o.p, 1, o.n, f) != o.n || fclose(f)) return 1;
    printf("%s: %zu bytes\n", argv[0], o.n);
    return 0;
}

// The same picture as a fax of group 4, whole and then damaged.
static bool fax_right(Pic page, int copies, Byte *result)
{
    Out o = out();
    bool black = chance(50), aligned = chance(50), ok;
    code_fax(&o, page, chance(50), aligned);
    Bytes data = exact(o);
    size_t stride = ((size_t)page.w + 7) / 8;
    fax_piece = chance(50) ? 4 << 20 : (unsigned)below(300);
    ok = t6_bitmap(data, page.w, page.h, aligned, black, result);
    for (int i = page.w * page.h; ok && i--;)
        ok = (result[(size_t)(i / page.w) * stride + (size_t)(i % page.w) / 8] >> (7 - i % page.w % 8) & 1) ==
             (page.v[i] ? black : !black);
    for (int i = 0; i < copies && data.len; ++i) {
        ((Byte *)data.data)[below((int)data.len)] ^= (Byte)(1 + below(255));
        t6_bitmap((Bytes){data.data, data.len - (size_t)(chance(20) ? below((int)data.len) : 0)}, page.w, page.h,
                  aligned, black, result);
    }
    free((void *)data.data);
    return ok;
}

// Pages of any size, which are read in pieces.
static bool take_piece(void *to, Bytes rows, Buffer *memory)
{
    Out *o = to;
    (void)memory;
    if (rows.len > o->room - o->n) return false;
    memcpy(o->p + o->n, rows.data, rows.len);
    o->n += rows.len;
    return true;
}

// Whether the pieces are the page that others read at once and, if there is one, the right page.
static bool pieces_right(Bytes data, int w, int h, const Pic *page)
{
    size_t stride = ((size_t)w + 7) / 8, size = stride * (size_t)h, before = mem_used();
    Out o = {malloc(size), 0, 0, size};
    Byte *whole = malloc(size);
    if (!o.p || !whole) abort();
    piece_rows = 1 + below(chance(50) ? 20 : 300);
    bool ok = jbig2_shared(data, (Bytes){0}, w, h, whole, NULL, NULL) && jbig2_give(data, w, h, take_piece, &o) &&
              o.n == size && !memcmp(o.p, whole, size) && mem_used() == before;
    for (int y = 0; page && ok && y < h; ++y)
        for (int x = 0; x < w; ++x) ok &= (o.p[(size_t)y * stride + (size_t)x / 8] >> (7 - x % 8) & 1) != at(*page, x, y);
    free(o.p);
    free(whole);
    return ok;
}

// Damage can make a region so tall that a page which is read at once does without it.
static bool too_tall(Bytes data, int w, int h)
{
    jmp_buf here;
    Flow f;
    volatile bool found = false;
    if (!open_flow(&f, data, w, h)) abort();
    f.d->error = &here;
    if (!setjmp(here))
        while (next_region(&f)) found = found || f.end - f.top > 1 << 16;
    close_decoder(f.d);
    return found;
}

static void page_out(Out *o, Pic page)
{
    Out s = out();
    o32(&s, (uint32_t)page.w);
    o32(&s, chance(50) ? UINT32_MAX : (uint32_t)page.h);
    o32(&s, 0);
    o32(&s, 0);
    o8(&s, 64);
    o16(&s, 0);
    header(o, 48, NULL, 0, s, 0);
    ++next_id;
}

// Generic regions as wide as the page, one below the other, whole and then damaged.
static bool flow_right(int copies)
{
    Pic page = pic(1 + below(chance(90) ? 260 : 1200), 1 + below(400));
    Out o = out();
    page_out(&o, page);
    for (int y = below(page.h < 20 ? page.h : 20); y < page.h; y += chance(30) ? below(200) : 0) {
        Pic p = pic(page.w, 1 + below(200));
        int op = below(3) * 2;
        Out s = out();
        region_out(&s, p, 0, y, op);
        uint32_t length = write_generic(&s, p);
        header(&o, length || chance(50) ? 38 : 39, NULL, 0, s, length);
        ++next_id;
        put(page, p, 0, y, op);
        y += p.h;
    }
    Bytes data = exact(o);
    most_made = INT32_MAX;
    bool ok = jbig2_flows(data, page.w, page.h) && pieces_right(data, page.w, page.h, &page);
    for (int i = 0; ok && i < copies; ++i) {
        Byte *b = (Byte *)data.data + below((int)data.len), was = *b;
        Bytes some = {data.data, data.len - (size_t)(chance(20) ? below((int)data.len) : 0)};
        *b ^= (Byte)(1 + below(255));
        ok = !jbig2_flows(some, page.w, page.h) || too_tall(some, page.w, page.h) ||
             pieces_right(some, page.w, page.h, NULL);
        *b = was;
    }
    free((void *)data.data);
    return ok;
}

// A long page with a drawing at the top, and then rows that are all alike or a pattern. The encoder leaves out the ones
// at the end of the data.
static bool tail_right(void)
{
    Pic top = drawing(100 + below(100), 1 + below(40)), page = pic(top.w, 1 << 15);
    const int pattern = below(4), size = 1 + below(3);
    for (int i = 0; i < page.w * page.h; ++i) {
        const int x = i % page.w, y = i / page.w, z = pattern == 2 ? x + y : x + 3 * y;
        if (y < top.h || !pattern) page.v[i] = top.v[(y < top.h ? y : top.h - 1) * top.w + x];
        else page.v[i] = pattern == 1 ? y / size & 1 : z % (size + 1) == 0;
    }
    int t = below(4);
    Out o = out(), s = out();
    page_out(&o, page);
    region_out(&s, page, 0, 0, 0);
    o8(&s, (unsigned)t << 1);
    at_out(&s, usual(t, false));
    Coder e = coder();
    code_generic(&e, grab(65536), page, usual(t, false), false, NULL);
    Out body = flush(&e);
    body.n -= 2;
    while (body.n > 1 && body.p[body.n - 2] == 255 && body.p[body.n - 1] == 127) body.n -= 2;
    oadd(&s, body);
    header(&o, 38, NULL, 0, s, 0);
    Bytes data = exact(o);
    most_made = 48 << 15;  // pixels that the last bits which are read ahead can decide
    bool ok = jbig2_flows(data, page.w, page.h) && pieces_right(data, page.w, page.h, &page);
    free((void *)data.data);
    return ok;
}

int main(int argc, char **argv)
{
    if (argc == 5 && !strcmp(argv[1], "--page")) return make_page(argv + 2);
    int rounds = argc > 1 ? atoi(argv[1]) : 1000, wrong = 0, copies = argc > 3 ? atoi(argv[3]) : 0;
    uint32_t seed = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 0) : 1;
    heap = malloc(heap_size);
    if (!heap || !check_tables()) return 1;
    Keepsake keep = {0};
    pool = pool_create();
    const size_t empty = mem_used();
    for (int round = 0; round < rounds; ++round) {
        state = (seed + (uint32_t)round) * 2654435761u;
        heap_used = 0;
        known_count = 0;
        *story = 0;
        next_id = chance(80) ? (uint32_t)below(3) : chance(50) ? 250 : 65530;
        Out globals = out(), o = out();
        Bytes data, shared;
        Pic page = pic(1 + below(chance(90) ? 260 : 1200), 1 + below(120));
        bool filled = chance(20), open = chance(20);
        Out *to = chance(30) ? &globals : &o;
        for (int part = 0; part < 2; ++part, to = &o) {
            common = to == &globals;
            if (part) {
                Out s = out();
                o32(&s, (uint32_t)page.w);
                o32(&s, open ? UINT32_MAX : (uint32_t)page.h);
                o32(&s, 0);
                o32(&s, 0);
                o8(&s, (filled ? 4u : 0) | 64);
                o16(&s, open ? 0x8000 | below(200) : 0);
                header(&o, 48, NULL, 0, s, 0);
                remember(48);
                if (filled) memset(page.v, 1, (size_t)page.w * (size_t)page.h);
            } else if (to == &o) continue;
            for (int k = below(7) + 1; k-- && known_count < 40;) {
                int kind = below(part ? 8 : 4);
                if (kind == 0) write_tables(to);
                else if (kind < 3) write_dictionary(to, chance(50));
                else if (kind == 3) write_patterns(to);
                else write_region(to, page);
            }
        }
        if (open) {
            Out s = out();
            o32(&s, (uint32_t)page.h - 1);
            header(&o, 50, NULL, 0, s, 0);
            remember(50);
        }
        data = exact(o);
        shared = exact(globals);
        size_t stride = ((size_t)page.w + 7) / 8;
        Byte *result = malloc(stride * (size_t)page.h);
        if (!result) abort();
        int errors = -1, first = 0;
        if (jbig2_shared(data, shared, page.w, page.h, result, NULL, NULL)) {
            errors = 0;
            for (int i = page.w * page.h; i--;)
                if ((result[(size_t)(i / page.w) * stride + (size_t)(i % page.w) / 8] >> (7 - i % page.w % 8) & 1) ==
                    page.v[i]) {
                    ++errors;
                    first = i;
                }
        }
        if (errors) {
            if (++wrong <= 10)
                printf("seed %u: %d of %dx%d wrong, first %d,%d: %s\n", seed + (uint32_t)round, errors, page.w, page.h,
                       first % page.w, first / page.w, story);
        }
        if (!fax_right(page, copies, result)) {
            ++wrong;
            printf("seed %u: the fax is wrong\n", seed + (uint32_t)round);
        }
        *story = 0;
        if (!flow_right(copies) || (round % 100 == 0 && !tail_right())) {
            ++wrong;
            printf("seed %u: in pieces it is wrong: %s\n", seed + (uint32_t)round, story);
        }
        if (shared.len) {
            // This page puts something else in the place of the first global segment.
            Byte other[11] = {0, 0, 0, 0, 52, 0, 1}, small;
            memcpy(other, shared.data, 4);
            jbig2_shared((Bytes){other, sizeof other}, shared, 1, 1, &small, &keep, NULL);
        }
        if (!alike(data, shared, page.w, page.h, result, &keep)) {
            ++wrong;
            printf("seed %u: with kept globals or threads it is wrong\n", seed + (uint32_t)round);
        }
        for (int i = 0; i < copies; ++i) damage(data, shared, page.w, page.h, result, &keep);
        if (keep.data && !(round % 8)) {
            keep.drop(keep.data);
            keep = (Keepsake){0};
        }
        if (!keep.data && mem_used() != empty) {
            printf("seed %u: memory left\n", seed + (uint32_t)round);
            return 1;
        }
        free(result);
        free((void *)data.data);
        free((void *)shared.data);
    }
    if (keep.data) keep.drop(keep.data);
    pool_drop(pool);
    printf("%d of %d pages right\n", rounds - wrong, rounds);
    return wrong != 0;
}
