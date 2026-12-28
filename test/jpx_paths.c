// SPDX-License-Identifier: AGPL-3.0-or-later
// Random pictures through the procedures of ITU-T T.800: a small encoder that goes by the text
// of the standard, a model that brings its coefficients back in the simplest way, and the
// decoder, which has to agree with the model at every level.
//
//     test-jpx-paths ROUNDS [SEED [COPIES [FROM]]]   COPIES: damaged ones of each file
//     test-jpx-paths --write FOLDER ROUNDS [SEED]   for a look at them with other programs
#include "../src/jpx.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
static int within(int a, int b) { return a + below(b - a + 1); }
static bool chance(int percent) { return below(100) < percent; }

static Byte *heap;
static size_t heap_used, heap_size = (size_t)4 << 30;
static void *grab(size_t n)
{
    n = (n + 15) & ~(size_t)15;
    if (n > heap_size - heap_used) {
        fprintf(stderr, "no room for %zu more bytes than %zu\n", n, heap_used);
        abort();
    }
    void *p = heap + heap_used;
    heap_used += n;
    return memset(p, 0, n);
}

typedef struct {
    Byte *p;
    size_t n, room;
} Out;
static void o8(Out *o, unsigned v)
{
    if (o->n == o->room) {
        Byte *p = grab(o->room ? 2 * o->room : 256);
        if (o->n) memcpy(p, o->p, o->n);
        o->p = p;
        o->room = o->room ? 2 * o->room : 256;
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
static void put(Out *o, const Byte *p, size_t n)
{
    while (n--) o8(o, *p++);
}

static int up(int a, int b) { return (a + b - 1) / b; }  // ceil(a/b) for a >= 0
static int higher(int a, int n) { return (a + (1 << n) - 1) >> n; }

// ---- Annex F, one sample at a time --------------------------------------------
static int mirror(int i, int a, int b)
{
    if (b - a == 1) return a;
    while (i < a || i >= b) i = i < a ? 2 * a - i : 2 * (b - 1) - i;
    return i;
}
// v[0] is the sample a.
static void add_near(double *v, int step, int a, int b, int odd, double k)
{
    for (int i = a; i < b; ++i)
        if ((i & 1) == odd)
            v[(i - a) * step] += k * (v[(mirror(i - 1, a, b) - a) * step] + v[(mirror(i + 1, a, b) - a) * step]);
}
static void floor_near(double *v, int step, int a, int b, int odd, int sign)
{
    for (int i = a; i < b; ++i)
        if ((i & 1) == odd) {
            double s = v[(mirror(i - 1, a, b) - a) * step] + v[(mirror(i + 1, a, b) - a) * step];
            v[(i - a) * step] += sign * (odd ? floor(s / 2) : floor((s + 2) / 4));
        }
}
static const double lifts[4] = {-1.586134342059924, -0.052980118572961, 0.882911075530934, 0.443506852043971},
                    K = 1.230174104914001;
static void analyse(double *v, int step, int a, int b, bool exact)
{
    if (b - a == 1) {
        if (a & 1) v[0] *= 2;
        return;
    }
    if (exact) {
        floor_near(v, step, a, b, 1, -1);
        floor_near(v, step, a, b, 0, 1);
        return;
    }
    for (int i = 0; i < 4; ++i) add_near(v, step, a, b, !(i & 1), lifts[i]);
    for (int i = a; i < b; ++i) v[(i - a) * step] *= i & 1 ? K : 1 / K;
}
static void synthesize(double *v, int step, int a, int b, bool exact)
{
    if (b - a == 1) {
        if (a & 1) v[0] = exact ? trunc(v[0] / 2) : v[0] / 2;
        return;
    }
    if (exact) {
        floor_near(v, step, a, b, 0, -1);
        floor_near(v, step, a, b, 1, 1);
        return;
    }
    for (int i = a; i < b; ++i) v[(i - a) * step] *= i & 1 ? 1 / K : K;
    for (int i = 3; i >= 0; --i) add_near(v, step, a, b, !(i & 1), -lifts[i]);
}

typedef struct {
    int x0, y0, x1, y1;
} Area;
static int wide(Area a) { return a.x1 > a.x0 ? a.x1 - a.x0 : 0; }
static int high(Area a) { return a.y1 > a.y0 ? a.y1 - a.y0 : 0; }

// ---- Annex C: the arithmetic encoder --------------------------------------------
static const int estimates[47][4] = {
    {0x5601, 1, 1, 1},   {0x3401, 2, 6, 0},   {0x1801, 3, 9, 0},   {0x0ac1, 4, 12, 0},  {0x0521, 5, 29, 0},
    {0x0221, 38, 33, 0}, {0x5601, 7, 6, 1},   {0x5401, 8, 14, 0},  {0x4801, 9, 14, 0},  {0x3801, 10, 14, 0},
    {0x3001, 11, 17, 0}, {0x2401, 12, 18, 0}, {0x1c01, 13, 20, 0}, {0x1601, 29, 21, 0}, {0x5601, 15, 14, 1},
    {0x5401, 16, 14, 0}, {0x5101, 17, 15, 0}, {0x4801, 18, 16, 0}, {0x3801, 19, 17, 0}, {0x3401, 20, 18, 0},
    {0x3001, 21, 19, 0}, {0x2801, 22, 19, 0}, {0x2401, 23, 20, 0}, {0x2201, 24, 21, 0}, {0x1c01, 25, 22, 0},
    {0x1801, 26, 23, 0}, {0x1601, 27, 24, 0}, {0x1401, 28, 25, 0}, {0x1201, 29, 26, 0}, {0x1101, 30, 27, 0},
    {0x0ac1, 31, 28, 0}, {0x09c1, 32, 29, 0}, {0x08a1, 33, 30, 0}, {0x0521, 34, 31, 0}, {0x0441, 35, 32, 0},
    {0x02a1, 36, 33, 0}, {0x0221, 37, 34, 0}, {0x0141, 38, 35, 0}, {0x0111, 39, 36, 0}, {0x0085, 40, 37, 0},
    {0x0049, 41, 38, 0}, {0x0025, 42, 39, 0}, {0x0015, 43, 40, 0}, {0x0009, 44, 41, 0}, {0x0005, 45, 42, 0},
    {0x0001, 45, 43, 0}, {0x5601, 46, 46, 0}};
typedef struct {
    Out out;  // the first byte is not part of the code
    uint32_t a, c;
    int ct, index[19], mps[19];
    unsigned bits, held;  // for raw bits
} Mq;
static void byte_out(Mq *e)
{
    Byte *b = e->out.p + e->out.n - 1;
    if (*b != 255 && e->c & 0x8000000) {
        ++*b;
        if (*b == 255) e->c &= 0x7ffffff;
    }
    if (*b == 255) {
        o8(&e->out, e->c >> 20);
        e->c &= 0xfffff;
        e->ct = 7;
    } else {
        o8(&e->out, e->c >> 19 & 255);
        e->c &= 0x7ffff;
        e->ct = 8;
    }
}
static void start(Mq *e)
{
    e->out = (Out){0};
    o8(&e->out, 0);
    e->a = 0x8000;
    e->c = 0;
    e->ct = 12;
    e->bits = e->held = 0;
}
static void encode(Mq *e, int cx, int d)
{
    const int *s = estimates[e->index[cx]];
    uint32_t q = (uint32_t)s[0];
    e->a -= q;
    if (d == e->mps[cx]) {
        if (e->a & 0x8000) {
            e->c += q;
            return;
        }
        if (e->a < q) e->a = q;
        else e->c += q;
        e->index[cx] = s[1];
    } else {
        if (e->a < q) e->c += q;
        else e->a = q;
        if (s[3]) e->mps[cx] ^= 1;
        e->index[cx] = s[2];
    }
    do {
        e->a <<= 1;
        e->c <<= 1;
        if (!--e->ct) byte_out(e);
    } while (!(e->a & 0x8000));
}
static void flush(Mq *e)
{
    uint32_t t = e->c + e->a;
    e->c |= 0xffff;
    if (e->c >= t) e->c -= 0x8000;
    e->c <<= e->ct;
    byte_out(e);
    e->c <<= e->ct;
    byte_out(e);
    if (e->out.p[e->out.n - 1] == 255) --e->out.n;
}
static void raw_bit(Mq *e, int d)
{
    int room = e->out.p[e->out.n - 1] == 255 ? 7 : 8;
    e->held = e->held << 1 | (unsigned)d;
    if ((int)++e->bits == room) {
        o8(&e->out, e->held);
        e->bits = e->held = 0;
    }
}
static void raw_end(Mq *e)
{
    while (e->bits) raw_bit(e, 0);
    if (e->out.p[e->out.n - 1] == 255 && e->out.n > 1) {
        if (chance(50)) --e->out.n;
        else o8(&e->out, 0x2a);
    }
}
static void fresh(Mq *e)
{
    memset(e->index, 0, sizeof e->index);
    memset(e->mps, 0, sizeof e->mps);
    e->index[0] = 4;
    e->index[17] = 3;
    e->index[18] = 46;
}

// ---- Annex D: the bit planes of a code block --------------------------------------
enum { BYPASS = 1, RESET = 2, TERMINATE = 4, CAUSAL = 8, PREDICTABLE = 16, SYMBOLS = 32 };
typedef struct {
    int w, h, kind, style;  // kind: LL, HL, LH, HH
    const uint32_t *size;   // magnitudes
    const Byte *sign;
    Byte *on, *visited, *refined;
    bool raw;
    Mq mq;
} Coder;
static int on(const Coder *t, int x, int y, int from)
{
    if (x < 0 || y < 0 || x >= t->w || y >= t->h) return 0;
    if (t->style & CAUSAL && y >> 2 > from >> 2) return 0;
    return t->on[y * t->w + x];
}
static int zero_context(const Coder *t, int x, int y)
{
    int h = on(t, x - 1, y, y) + on(t, x + 1, y, y), v = on(t, x, y - 1, y) + on(t, x, y + 1, y);
    int d = on(t, x - 1, y - 1, y) + on(t, x + 1, y - 1, y) + on(t, x - 1, y + 1, y) + on(t, x + 1, y + 1, y);
    if (t->kind == 1) {
        int k = h;
        h = v;
        v = k;
    }
    if (t->kind == 3)
        return d >= 3 ? 8 : d == 2 ? h + v ? 7 : 6 : d == 1 ? h + v >= 2 ? 5 : h + v ? 4 : 3 : h + v >= 2 ? 2 : h + v;
    return h == 2 ? 8 : h == 1 ? v ? 7 : d ? 6 : 5 : v == 2 ? 4 : v == 1 ? 3 : d >= 2 ? 2 : d;
}
static int part_of(const Coder *t, int x, int y, int from)
{ return on(t, x, y, from) ? t->sign[y * t->w + x] ? -1 : 1 : 0; }
static void code_bit(Coder *t, int cx, int d)
{
    if (t->raw) raw_bit(&t->mq, d);
    else encode(&t->mq, cx, d);
}
static void code_sign(Coder *t, int x, int y)
{
    int d = t->sign[y * t->w + x];
    if (t->raw) {
        raw_bit(&t->mq, d);
        return;
    }
    int h = part_of(t, x - 1, y, y) + part_of(t, x + 1, y, y), v = part_of(t, x, y - 1, y) + part_of(t, x, y + 1, y);
    h = h > 1 ? 1 : h < -1 ? -1 : h;
    v = v > 1 ? 1 : v < -1 ? -1 : v;
    bool flip = h < 0 || (!h && v < 0);
    if (flip) {
        h = -h;
        v = -v;
    }
    encode(&t->mq, h ? v > 0 ? 13 : v ? 11 : 12 : v ? 10 : 9, d ^ flip);
}
static void code_pass(Coder *t, int kind, int plane)
{
    for (int y0 = 0; y0 < t->h; y0 += 4)
        for (int x = 0; x < t->w; ++x)
            for (int y = y0; y < y0 + 4 && y < t->h; ++y) {
                int i = y * t->w + x, d = t->size[i] >> plane & 1;
                if (kind == 0) {
                    if (t->on[i] || !zero_context(t, x, y)) continue;
                    code_bit(t, zero_context(t, x, y), d);
                    if (d) {
                        code_sign(t, x, y);
                        t->on[i] = 1;
                    }
                    t->visited[i] = 1;
                } else if (kind == 1) {
                    if (!t->on[i] || t->visited[i]) continue;
                    code_bit(t, t->refined[i] ? 16 : zero_context(t, x, y) ? 15 : 14, d);
                    t->refined[i] = 1;
                } else {
                    if (y == y0 && y0 + 4 <= t->h) {
                        bool quiet = true;
                        for (int k = y0; k < y0 + 4; ++k)
                            quiet = quiet && !t->on[k * t->w + x] && !t->visited[k * t->w + x] &&
                                    !zero_context(t, x, k);
                        if (quiet) {
                            int k = 0;
                            while (k < 4 && !(t->size[(y0 + k) * t->w + x] >> plane & 1)) ++k;
                            encode(&t->mq, 17, k < 4);
                            if (k == 4) break;
                            encode(&t->mq, 18, k >> 1);
                            encode(&t->mq, 18, k & 1);
                            y = y0 + k;
                            code_sign(t, x, y);
                            t->on[y * t->w + x] = 1;
                            continue;
                        }
                    }
                    if (t->on[i] || t->visited[i]) continue;
                    encode(&t->mq, zero_context(t, x, y), d);
                    if (d) {
                        code_sign(t, x, y);
                        t->on[i] = 1;
                    }
                }
            }
    if (kind != 2) return;
    memset(t->visited, 0, (size_t)t->w * (size_t)t->h);
    if (t->style & SYMBOLS)
        for (int i = 0; i < 4; ++i) encode(&t->mq, 18, !(i & 1));
}

enum { MAX_PASSES = 120 };
typedef struct {
    Byte *p;
    int size, passes, sent, given;
} Segment;  // sent: bytes, given: passes
typedef struct {
    int planes, passes, segments;  // planes that are not empty
    Segment segment[MAX_PASSES];
    int upto[16];  // passes in the layers up to each
    int first;     // the layer in which it begins
    int length;    // Lblock
} Coded;
static void code_block(Coded *b, int w, int h, int kind, int style, const uint32_t *size, const Byte *sign)
{
    Coder t = {.w = w, .h = h, .kind = kind, .style = style, .size = size, .sign = sign};
    size_t n = (size_t)w * (size_t)h;
    t.on = grab(n);
    t.visited = grab(n);
    t.refined = grab(n);
    uint32_t all = 0;
    for (size_t i = 0; i < n; ++i) all |= size[i];
    while (all >> b->planes) ++b->planes;
    b->passes = b->planes ? 3 * b->planes - 2 : 0;
    fresh(&t.mq);
    for (int i = 0, begun = 0; i < b->passes; ++i) {
        t.raw = style & BYPASS && i >= 10 && i % 3 != 0;
        if (!begun++) start(&t.mq);
        code_pass(&t, (i + 2) % 3, b->planes - 1 - (i + 2) / 3);
        bool end = i == b->passes - 1 || style & TERMINATE || (style & BYPASS && i >= 9 && i % 3 != 1);
        if (style & RESET) fresh(&t.mq);
        if (!end) continue;
        if (t.raw) raw_end(&t.mq);
        else flush(&t.mq);
        b->segment[b->segments++] = (Segment){t.mq.out.p + 1, (int)t.mq.out.n - 1, begun, 0, 0};
        begun = 0;
    }
}

// ---- Annex B: packets --------------------------------------------------------------
typedef struct {
    Out *o;
    unsigned held;
    int bits;
    bool stuffed;
} Bits;
static void put_bit(Bits *b, unsigned d)
{
    b->held = b->held << 1 | d;
    if (++b->bits < (b->stuffed ? 7 : 8)) return;
    o8(b->o, b->held);
    b->stuffed = b->held == 255;
    b->bits = 0;
    b->held = 0;
}
static void put_bits(Bits *b, unsigned v, int n)
{
    while (n--) put_bit(b, v >> n & 1);
}
static void put_end(Bits *b)
{
    while (b->bits) put_bit(b, 0);
    if (b->stuffed) o8(b->o, 0);
}
typedef struct {
    int w, h, at;
} Row;
typedef struct {
    int rows;
    Row row[16];
    int *value, *low;
    bool *known;
} Tree;
static void grow_tree(Tree *t, int w, int h, const int *leaves)
{
    int at = 0;
    t->rows = 0;
    for (;; w = (w + 1) / 2, h = (h + 1) / 2) {
        t->row[t->rows++] = (Row){w, h, at};
        at += w * h;
        if (w * h == 1) break;
    }
    t->value = grab((size_t)at * sizeof *t->value);
    t->low = grab((size_t)at * sizeof *t->low);
    t->known = grab((size_t)at * sizeof *t->known);
    memcpy(t->value, leaves, (size_t)t->row[0].w * (size_t)t->row[0].h * sizeof *leaves);
    for (int r = 1; r < t->rows; ++r) {
        Row a = t->row[r - 1], b = t->row[r];
        for (int i = 0; i < b.w * b.h; ++i) t->value[b.at + i] = 1000;
        for (int y = 0; y < a.h; ++y)
            for (int x = 0; x < a.w; ++x) {
                int *to = t->value + b.at + (y / 2) * b.w + x / 2, v = t->value[a.at + y * a.w + x];
                if (v < *to) *to = v;
            }
    }
}
// Whether the value of a leaf is below limit.
static void put_tree(Bits *b, Tree *t, int x, int y, int limit)
{
    int low = 0;
    for (int r = t->rows - 1; r >= 0; --r) {
        int i = t->row[r].at + (y >> r) * t->row[r].w + (x >> r);
        if (t->low[i] < low) t->low[i] = low;
        while (t->low[i] < limit && !t->known[i]) {
            if (t->low[i] == t->value[i]) {
                t->known[i] = true;
                put_bit(b, 1);
            } else {
                ++t->low[i];
                put_bit(b, 0);
            }
        }
        low = t->low[i];
    }
}
static void put_passes(Bits *b, int n)
{
    if (n == 1) put_bit(b, 0);
    else if (n == 2) put_bits(b, 2, 2);
    else if (n < 6) {
        put_bits(b, 3, 2);
        put_bits(b, (unsigned)n - 3, 2);
    } else if (n < 37) {
        put_bits(b, 15, 4);
        put_bits(b, (unsigned)n - 6, 5);
    } else {
        put_bits(b, 511, 9);
        put_bits(b, (unsigned)n - 37, 7);
    }
}

// ---- The picture and how it is cut ----------------------------------------------------
enum { MAX_COMPS = 5, MAX_LEVELS = 7 };
typedef struct {
    int halvings, cols, rows, style, exact, cell[MAX_LEVELS + 1][2];
    int guard, derived, step[3 * MAX_LEVELS + 1][2];  // exponent and mantissa
    int shift;                                        // of the region of interest
} Coding;
typedef struct {
    int cols, rows, count;
    Coded *block;
    Tree in, zero;
} Precinct;  // of one band: count blocks
typedef struct {
    Area at;
    int kind, planes;
    double step;
    double *q;
    Precinct *cell;
} Band;
typedef struct {
    Area at;
    int cols, rows, bands;
    Band band[3];
    int *sent;
} Level;  // cols, rows: precincts
typedef struct {
    Area at;
    Coding c;
    Level level[MAX_LEVELS + 1];
} Part;
typedef struct {
    Area at;
    Part part[MAX_COMPS];
    int mixed, layers, order;
    Coding c[MAX_COMPS];
} Tile;
typedef struct {
    int level, part, layers, levels, parts, order;
} Volume;
typedef struct {
    Area at;
    int tx, ty, tw, th, across, down, parts;
    int depth[MAX_COMPS], sign[MAX_COMPS], dx[MAX_COMPS], dy[MAX_COMPS];
    int *sample[MAX_COMPS];
    Tile *tile;
    Volume volume[8];
    int volumes;
    bool sop, eph;
    int packed;  // 1: PPM, 2: PPT
} Picture;

static Area sampled(Area a, int dx, int dy) { return (Area){up(a.x0, dx), up(a.y0, dy), up(a.x1, dx), up(a.y1, dy)}; }
static Area reduced(Area a, int n)
{ return (Area){higher(a.x0, n), higher(a.y0, n), higher(a.x1, n), higher(a.y1, n)}; }

static void random_coding(Coding *c, int depth, int exact, bool many)
{
    memset(c, 0, sizeof *c);
    c->halvings = below(MAX_LEVELS);
    c->cols = within(2, 6);
    c->rows = within(2, 6);
    if (chance(10)) {
        c->cols = within(7, 10);
        c->rows = 12 - c->cols;
    }
    c->style = chance(40) ? 0 : below(64);
    c->exact = exact;
    bool cells = chance(50);
    for (int r = 0; r <= c->halvings; ++r)
        for (int i = 0; i < 2; ++i) c->cell[r][i] = cells ? within(r ? many ? 4 : 1 : many ? 3 : 0, 8) : 15;
    c->guard = within(1, 4);
    c->derived = !exact && chance(30);
    // For whole numbers the exponents say how many bits there can be.
    for (int i = 0; i <= 3 * c->halvings; ++i) {
        int gain = !i ? 0 : (i - 1) % 3 == 2 ? 2 : 1;
        c->step[i][0] = exact ? depth + gain + 2 - c->guard + 1 : depth + within(0, 4) + (depth < 12 ? 2 : 0);
        if (exact && c->step[i][0] < 1) c->step[i][0] = 1;
        c->step[i][1] = exact ? 0 : below(2048);
    }
    if (c->derived) {
        c->step[0][0] = depth + c->halvings + within(1, 3);
        for (int i = 1; i <= 3 * c->halvings; ++i) {
            c->step[i][0] = c->step[0][0] - (i - 1) / 3;
            c->step[i][1] = c->step[0][1];
        }
    }
    if (c->guard + c->step[0][0] > 24) c->guard = 1;
}

static int draw_sample(int kind, int x, int y, int top)
{
    switch (kind) {
    case 0: return (int)((x * 3 + y * 5) * (double)top / 900) % (top + 1);
    case 1: return (x / 9 + y / 7) % 2 ? top : 0;
    case 2: return below(top + 1);
    case 3: return x % 37 < 2 || y % 23 < 3 ? top : top / 3;
    case 4: return top / 2 + (chance(2) ? below(top / 2 + 1) : 0);
    default: return (int)(top * (.5 + .5 * sin(x * .13) * cos(y * .09)));
    }
}

// Annex F and E: from samples to whole numbers for each subband.
static void transform(const Picture *p, Tile *t)
{
    double *v[MAX_COMPS];
    for (int c = 0; c < p->parts; ++c) {
        Part *q = t->part + c;
        int w = wide(q->at), h = high(q->at);
        Area all = sampled(p->at, p->dx[c], p->dy[c]);
        v[c] = grab((size_t)(w * h + 1) * sizeof(double));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                v[c][y * w + x] = p->sample[c][(y + q->at.y0 - all.y0) * wide(all) + x + q->at.x0 - all.x0] -
                                  (p->sign[c] ? 0 : 1 << (p->depth[c] - 1));
    }
    if (t->mixed)
        for (int i = 0; i < wide(t->part[0].at) * high(t->part[0].at); ++i) {
            double r = v[0][i], g = v[1][i], b = v[2][i];
            if (t->c[0].exact) {
                v[0][i] = floor((r + 2 * g + b) / 4);
                v[1][i] = b - g;
                v[2][i] = r - g;
            } else {
                v[0][i] = .299 * r + .587 * g + .114 * b;
                v[1][i] = -.16875 * r - .33126 * g + .5 * b;
                v[2][i] = .5 * r - .41869 * g - .08131 * b;
            }
        }
    for (int c = 0; c < p->parts; ++c) {
        Part *q = t->part + c;
        for (int r = q->c.halvings; r >= 0; --r) {
            Level *l = q->level + r;
            int w = wide(l->at), h = high(l->at);
            double *next = NULL;
            if (r && w && h) {
                for (int x = 0; x < w; ++x) analyse(v[c] + x, w, l->at.y0, l->at.y1, q->c.exact);
                for (int y = 0; y < h; ++y) analyse(v[c] + y * w, 1, l->at.x0, l->at.x1, q->c.exact);
            }
            if (r) next = grab((size_t)(wide(q->level[r - 1].at) * high(q->level[r - 1].at) + 1) * sizeof(double));
            for (int i = 0; i < 4; ++i) {
                if (!r && i) break;
                Band *b = r ? i ? l->band + i - 1 : NULL : l->band;
                Area at = b ? b->at : q->level[r - 1].at;
                int bw = wide(at), step = r ? 2 : 1;
                double *to = b ? b->q = grab((size_t)(bw * high(at) + 1) * sizeof(double)) : next;
                for (int y = at.y0; y < at.y1; ++y)
                    for (int x = at.x0; x < at.x1; ++x) {
                        double s =
                            v[c][(y * step + (r ? i >> 1 : 0) - l->at.y0) * w + x * step + (r ? i & 1 : 0) - l->at.x0];
                        if (b && !q->c.exact) s = s < 0 ? ceil(s / b->step) : floor(s / b->step);
                        // More than the header leaves room for: another picture, but a good file
                        if (b && fabs(s) >= ldexp(1, b->planes)) s = copysign(ldexp(1, b->planes) - 1, s);
                        to[(y - at.y0) * bw + x - at.x0] = s;
                    }
            }
            v[c] = next;
        }
    }
}

static void set_level(Part *q, int r)
{
    Level *l = q->level + r;
    int n = q->c.halvings - r, k = r ? n + 1 : n;
    l->at = reduced(q->at, n);
    l->bands = r ? 3 : 1;
    for (int i = 0; i < l->bands; ++i) {
        Band *b = l->band + i;
        b->kind = r ? i + 1 : 0;
        int ox = r && b->kind & 1 ? 1 << n : 0, oy = r && b->kind & 2 ? 1 << n : 0;
        // B-15; the numerators can be negative
        b->at = (Area){(q->at.x0 - ox + (1 << k) - 1) >> k, (q->at.y0 - oy + (1 << k) - 1) >> k,
                       (q->at.x1 - ox + (1 << k) - 1) >> k, (q->at.y1 - oy + (1 << k) - 1) >> k};
        const int *s = q->c.step[r ? 3 * (r - 1) + i + 1 : 0];
        b->planes = q->c.guard + s[0] - 1;
    }
}

// The code blocks of all precincts, and what each layer has of them.
static void code_level(Part *q, int r, int layers)
{
    Level *l = q->level + r;
    int px = q->c.cell[r][0], py = q->c.cell[r][1];
    if (!wide(l->at) || !high(l->at)) {
        l->cols = l->rows = 0;
        return;
    }
    int left = l->at.x0 >> px, top = l->at.y0 >> py;
    l->cols = higher(l->at.x1, px) - left;
    l->rows = higher(l->at.y1, py) - top;
    l->sent = grab((size_t)(l->cols * l->rows) * sizeof(int));
    for (int i = 0; i < l->bands; ++i) {
        Band *b = l->band + i;
        b->cell = grab((size_t)(l->cols * l->rows) * sizeof(Precinct));
        int bx = px - (r > 0), by = py - (r > 0), cx = q->c.cols < bx ? q->c.cols : bx,
            cy = q->c.rows < by ? q->c.rows : by;
        for (int k = 0; k < l->cols * l->rows; ++k) {
            Precinct *c = b->cell + k;
            Area in = {(left + k % l->cols) << bx, (top + k / l->cols) << by, (left + k % l->cols + 1) << bx,
                       (top + k / l->cols + 1) << by};
            if (in.x0 < b->at.x0) in.x0 = b->at.x0;
            if (in.y0 < b->at.y0) in.y0 = b->at.y0;
            if (in.x1 > b->at.x1) in.x1 = b->at.x1;
            if (in.y1 > b->at.y1) in.y1 = b->at.y1;
            if (!wide(in) || !high(in)) continue;
            int gx = in.x0 >> cx, gy = in.y0 >> cy;
            c->cols = higher(in.x1, cx) - gx;
            c->rows = higher(in.y1, cy) - gy;
            c->count = c->cols * c->rows;
            c->block = grab((size_t)c->count * sizeof(Coded));
            int *first = grab((size_t)c->count * sizeof(int)), *zero = grab((size_t)c->count * sizeof(int));
            for (int j = 0; j < c->count; ++j) {
                Area a = {(gx + j % c->cols) << cx, (gy + j / c->cols) << cy, (gx + j % c->cols + 1) << cx,
                          (gy + j / c->cols + 1) << cy};
                if (a.x0 < in.x0) a.x0 = in.x0;
                if (a.y0 < in.y0) a.y0 = in.y0;
                if (a.x1 > in.x1) a.x1 = in.x1;
                if (a.y1 > in.y1) a.y1 = in.y1;
                int w = wide(a), h = high(a);
                uint32_t *size = grab((size_t)(w * h) * 4);
                Byte *sign = grab((size_t)(w * h));
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        double v = b->q[(a.y0 + y - b->at.y0) * wide(b->at) + a.x0 + x - b->at.x0];
                        size[y * w + x] = (uint32_t)fabs(v);
                        sign[y * w + x] = v < 0;
                        if (q->c.shift && chance(30)) size[y * w + x] <<= q->c.shift;  // H.1
                    }
                Coded *e = c->block + j;
                code_block(e, w, h, b->kind, q->c.style, size, sign);
                if (e->planes > b->planes + q->c.shift) {
                    fprintf(stderr, "too many bit planes\n");
                    abort();
                }
                e->length = 3;
                e->first = layers;
                for (int k2 = 0, n = 0; k2 < layers; ++k2) {
                    if (k2 == layers - 1) n = e->passes;
                    else if (chance(60)) n += below(e->passes - n + 1);
                    e->upto[k2] = n;
                    if (n && e->first == layers) e->first = k2;
                }
                first[j] = e->first;
                zero[j] = b->planes + q->c.shift - e->planes;
            }
            grow_tree(&c->in, c->cols, c->rows, first);
            grow_tree(&c->zero, c->cols, c->rows, zero);
        }
    }
}

// B.10: a packet for one precinct
static void write_packet(Level *l, int k, int layer, Out *head, Out *body)
{
    Bits s = {.o = head};
    bool any_ = false;
    for (int i = 0; i < l->bands; ++i) {
        Precinct *c = l->band[i].cell + k;
        for (int j = 0; j < c->count; ++j) any_ |= c->block[j].upto[layer] > (layer ? c->block[j].upto[layer - 1] : 0);
    }
    if (!any_ && chance(70)) {
        put_bit(&s, 0);
        put_end(&s);
        return;
    }
    put_bit(&s, 1);
    for (int i = 0; i < l->bands; ++i) {
        Precinct *c = l->band[i].cell + k;
        for (int j = 0; j < c->count; ++j) {
            Coded *e = c->block + j;
            int before = layer ? e->upto[layer - 1] : 0, count = e->upto[layer] - before, x = j % c->cols,
                y = j / c->cols;
            if (before) put_bit(&s, count > 0);
            else put_tree(&s, &c->in, x, y, layer + 1);
            if (!count) continue;
            if (!before)
                for (int limit = 1; limit <= c->zero.value[j] + 1; ++limit) put_tree(&s, &c->zero, x, y, limit);
            put_passes(&s, count);
            // What this layer takes of each segment
            struct {
                int bytes, bits;
                Byte *p;
            } part[MAX_PASSES];
            int n = 0, need = e->length;
            for (int g = 0, left = count; left; ++g) {
                Segment *seg = e->segment + g;
                int take = seg->passes - seg->given;
                if (!take) continue;
                if (take > left) take = left;
                int rest = seg->size - seg->sent, bytes = take == seg->passes - seg->given ? rest : below(rest + 1),
                    bits = 0;
                while (2 << bits <= take) ++bits;
                part[n].bytes = bytes;
                part[n].bits = bits;
                part[n++].p = seg->p + seg->sent;
                while (bytes >> (need + bits)) ++need;
                seg->sent += bytes;
                seg->given += take;
                left -= take;
            }
            if (chance(5)) ++need;
            while (e->length < need) {
                put_bit(&s, 1);
                ++e->length;
            }
            put_bit(&s, 0);
            for (int g = 0; g < n; ++g) {
                put_bits(&s, (unsigned)part[g].bytes, e->length + part[g].bits);
                put(body, part[g].p, (size_t)part[g].bytes);
            }
        }
    }
    put_end(&s);
}

typedef struct {
    Out *head, *body;
    int n, room;
} Packets;
static void add_packet(const Picture *p, Tile *t, Packets *all, int c, int r, int k, int layer)
{
    if (r > t->c[c].halvings) return;
    Level *l = t->part[c].level + r;
    if (k >= l->cols * l->rows || l->sent[k] > layer) return;
    if (l->sent[k] != layer) {
        fprintf(stderr, "a layer is left out\n");
        abort();
    }
    ++l->sent[k];
    if (all->n == all->room) abort();
    Out *head = all->head + all->n, *body = all->body + all->n;
    if (p->sop) {
        o16(body, 0xff91);
        o16(body, 4);
        o16(body, (unsigned)all->n & 65535);
    }
    write_packet(l, k, layer, head, body);
    if (p->eph) o16(head, 0xff92);
    ++all->n;
}
// B.12.1.3 to B.12.1.5: whether a precinct begins at this place
static bool begins(const Picture *p, const Tile *t, int c, int r, int x, int y)
{
    const Part *q = t->part + c;
    int n = q->c.halvings - r, px = q->c.cell[r][0] + n, py = q->c.cell[r][1] + n;
    const Level *l = q->level + r;
    if (!l->cols) return false;
    int64_t sx = (int64_t)p->dx[c] << px, sy = (int64_t)p->dy[c] << py;
    return (y % sy == 0 || (y == t->at.y0 && ((int64_t)l->at.y0 << n) % (INT64_C(1) << py))) &&
           (x % sx == 0 || (x == t->at.x0 && ((int64_t)l->at.x0 << n) % (INT64_C(1) << px)));
}
static void in_order(const Picture *p, Tile *t, const Volume *v, Packets *all)
{
    int next[MAX_COMPS][MAX_LEVELS + 1] = {{0}};
    int r1 = v->levels < MAX_LEVELS + 1 ? v->levels : MAX_LEVELS + 1, c1 = v->parts < p->parts ? v->parts : p->parts;
    int l1 = v->layers < t->layers ? v->layers : t->layers;
    if (v->order < 2) {
        for (int a = 0; a < (v->order ? r1 : l1); ++a)
            for (int b = 0; b < (v->order ? l1 : r1); ++b) {
                int r = v->order ? a : b, l = v->order ? b : a;
                if (r < v->level) continue;
                for (int c = v->part; c < c1; ++c)
                    for (int k = 0; r <= t->c[c].halvings && k < t->part[c].level[r].cols * t->part[c].level[r].rows;
                         ++k)
                        add_packet(p, t, all, c, r, k, l);
            }
        return;
    }
    int outer = v->order == 2 ? r1 : v->order == 4 ? c1 : 1;
    for (int o = v->order == 2 ? v->level : v->order == 4 ? v->part : 0; o < outer; ++o)
        for (int y = t->at.y0; y < t->at.y1; ++y)
            for (int x = t->at.x0; x < t->at.x1; ++x)
                for (int c = v->order == 4 ? o : v->part; c < (v->order == 4 ? o + 1 : c1); ++c)
                    for (int r = v->order == 2 ? o : v->level; r < (v->order == 2 ? o + 1 : r1); ++r) {
                        if (r > t->c[c].halvings || !begins(p, t, c, r, x, y)) continue;
                        int k = next[c][r]++;
                        for (int l = 0; l < l1; ++l) add_packet(p, t, all, c, r, k, l);
                    }
}

// ---- Annex A ---------------------------------------------------------------------------
static bool same_cells(const Coding *c)
{
    for (int r = 0; r <= c->halvings; ++r)
        if (c->cell[r][0] != 15 || c->cell[r][1] != 15) return false;
    return true;
}
static void write_blocks(Out *o, const Coding *c)
{
    o8(o, (unsigned)c->halvings);
    o8(o, (unsigned)c->cols - 2);
    o8(o, (unsigned)c->rows - 2);
    o8(o, (unsigned)c->style);
    o8(o, (unsigned)c->exact);
    if (!same_cells(c))
        for (int r = 0; r <= c->halvings; ++r) o8(o, (unsigned)(c->cell[r][0] | c->cell[r][1] << 4));
}
static void write_steps(Out *o, const Coding *c)
{
    o8(o, (unsigned)(c->guard << 5 | (c->exact ? 0 : c->derived ? 1 : 2)));
    for (int i = 0; i < (c->derived ? 1 : 3 * c->halvings + 1); ++i)
        if (c->exact) o8(o, (unsigned)c->step[i][0] << 3);
        else o16(o, (unsigned)(c->step[i][0] << 11 | c->step[i][1]));
}
static void marker(Out *o, unsigned code, const Out *m)
{
    o16(o, code);
    o16(o, (unsigned)m->n + 2);
    put(o, m->p, m->n);
}
static void write_codings(Out *o, const Picture *p, const Coding *c, const Tile *t)
{
    int common = below(p->parts);
    Out m = {0};
    o8(&m, (same_cells(c + common) ? 0 : 1) | (p->sop ? 2 : 0) | (p->eph ? 4 : 0));
    o8(&m, (unsigned)t->order);
    o16(&m, (unsigned)t->layers);
    o8(&m, (unsigned)t->mixed);
    write_blocks(&m, c + common);
    marker(o, 0xff52, &m);
    m = (Out){0};
    write_steps(&m, c + common);
    marker(o, 0xff5c, &m);
    for (int i = 0; i < p->parts; ++i) {
        if (i != common) {
            m = (Out){0};
            o8(&m, (unsigned)i);
            o8(&m, !same_cells(c + i));
            write_blocks(&m, c + i);
            marker(o, 0xff53, &m);
            m = (Out){0};
            o8(&m, (unsigned)i);
            write_steps(&m, c + i);
            marker(o, 0xff5d, &m);
        }
        m = (Out){0};
        o8(&m, (unsigned)i);
        o8(&m, 0);
        o8(&m, (unsigned)c[i].shift);
        if (c[i].shift || chance(5)) marker(o, 0xff5e, &m);
    }
    if (chance(20)) {
        m = (Out){0};
        o16(&m, 1);
        put(&m, (const Byte *)"some words", 10);
        marker(o, 0xff64, &m);
    }
}

static void set_steps(const Picture *p, Tile *t)
{
    for (int c = 0; c < p->parts; ++c)
        for (int r = 0; r <= t->c[c].halvings; ++r)
            for (int i = 0; i < t->part[c].level[r].bands; ++i) {
                Band *b = t->part[c].level[r].band + i;
                const int *s = t->c[c].step[r ? 3 * (r - 1) + i + 1 : 0];
                b->step = t->c[c].exact ? 1
                                        : ldexp(1 + s[1] / 2048., p->depth[c] +
                                                                      (b->kind == 0   ? 0
                                                                       : b->kind == 3 ? 2
                                                                                      : 1) -
                                                                      s[0]);
            }
}

static Out write_picture(Picture *p)
{
    Out o = {0}, m = {0};
    o16(&o, 0xff4f);
    o16(&m, 0);
    o32(&m, (uint32_t)p->at.x1);
    o32(&m, (uint32_t)p->at.y1);
    o32(&m, (uint32_t)p->at.x0);
    o32(&m, (uint32_t)p->at.y0);
    o32(&m, (uint32_t)p->tw);
    o32(&m, (uint32_t)p->th);
    o32(&m, (uint32_t)p->tx);
    o32(&m, (uint32_t)p->ty);
    o16(&m, (unsigned)p->parts);
    for (int c = 0; c < p->parts; ++c) {
        o8(&m, (unsigned)(p->depth[c] - 1) | (unsigned)p->sign[c] << 7);
        o8(&m, (unsigned)p->dx[c]);
        o8(&m, (unsigned)p->dy[c]);
    }
    marker(&o, 0xff51, &m);
    // The first tile is the rule, the others have headers of their own if they differ.
    write_codings(&o, p, p->tile[0].c, p->tile);
    if (p->volumes) {
        m = (Out){0};
        for (int i = 0; i < p->volumes; ++i) {
            Volume v = p->volume[i];
            o8(&m, (unsigned)v.level);
            o8(&m, (unsigned)v.part);
            o16(&m, (unsigned)v.layers);
            o8(&m, (unsigned)v.levels);
            o8(&m, (unsigned)v.parts);
            o8(&m, (unsigned)v.order);
        }
        marker(&o, 0xff5f, &m);
    }
    int tiles = p->across * p->down;
    Packets *packets = grab((size_t)tiles * sizeof *packets);
    int *cut = grab((size_t)tiles * sizeof(int)), *part = grab((size_t)tiles * sizeof(int)), open_ = tiles;
    for (int i = 0; i < tiles; ++i) {
        Tile *t = p->tile + i;
        packets[i].room = 1;
        for (int c = 0; c < p->parts; ++c)
            for (int r = 0; r <= t->c[c].halvings; ++r)
                packets[i].room += t->part[c].level[r].cols * t->part[c].level[r].rows * t->layers;
        packets[i].head = grab((size_t)packets[i].room * sizeof(Out));
        packets[i].body = grab((size_t)packets[i].room * sizeof(Out));
        for (int k = 0; k < p->volumes; ++k) in_order(p, t, p->volume + k, packets + i);
        Volume all = {0, 0, t->layers, 33, p->parts, t->order};
        if (!p->volumes) in_order(p, t, &all, packets + i);
        if (packets[i].n != packets[i].room - 1) {
            fprintf(stderr, "%d of %d packets\n", packets[i].n, packets[i].room - 1);
            abort();
        }
    }
    Out body = {0}, all = {0};
    while (open_) {
        int i = below(tiles);
        if (cut[i] < 0) continue;
        Packets *q = packets + i;
        int n = q->n - cut[i];
        if (part[i] < 200 && n && chance(30)) n = below(n + 1);
        Out head = {0}, in = {0}, heads = {0};
        if (!part[i] && i &&
            (memcmp(p->tile[i].c, p->tile[0].c, sizeof p->tile[0].c) || p->tile[i].order != p->tile[0].order ||
             p->tile[i].layers != p->tile[0].layers || p->tile[i].mixed != p->tile[0].mixed))
            write_codings(&head, p, p->tile[i].c, p->tile + i);
        for (int k = cut[i]; k < cut[i] + n; ++k) {
            put(p->packed ? &heads : &in, q->head[k].p, q->head[k].n);
            // With SOP in front of the header the body begins behind its marker.
            if (!p->packed && p->sop) {
                in.n -= q->head[k].n;
                put(&in, q->body[k].p, 6);
                put(&in, q->head[k].p, q->head[k].n);
                put(&in, q->body[k].p + 6, q->body[k].n - 6);
            } else put(&in, q->body[k].p, q->body[k].n);
        }
        if (p->packed == 2)
            for (size_t at = 0, k = 0; at < heads.n || !k; ++k) {
                size_t size = heads.n - at < 60000 && (chance(60) || k > 200) ? heads.n - at
                              : heads.n - at ? 1 + any() % (heads.n - at < 60000 ? heads.n - at : 60000)
                                             : 0;
                m = (Out){0};
                o8(&m, (unsigned)k);
                put(&m, heads.p + at, size);
                marker(&head, 0xff61, &m);
                at += size;
            }
        if (p->packed == 1) {
            o32(&all, (uint32_t)heads.n);
            put(&all, heads.p, heads.n);
        }
        cut[i] += n;
        bool last = cut[i] == q->n;
        if (last) {
            cut[i] = -1;
            --open_;
        }
        o16(&body, 0xff90);
        o16(&body, 10);
        o16(&body, (unsigned)i);
        o32(&body, last && !open_ && chance(30) ? 0 : (uint32_t)(14 + head.n + in.n));
        o8(&body, (unsigned)part[i]++);
        o8(&body, last ? (unsigned)part[i] : 0);
        put(&body, head.p, head.n);
        o16(&body, 0xff93);
        put(&body, in.p, in.n);
    }
    if (p->packed == 1)
        for (size_t at = 0, k = 0; at < all.n; ++k) {
            size_t size = k > 200 || chance(40) ? 60000 : 1 + any() % 60000;
            if (size > all.n - at) size = all.n - at;
            m = (Out){0};
            o8(&m, (unsigned)k);
            put(&m, all.p + at, size);
            marker(&o, 0xff60, &m);
            at += size;
        }
    put(&o, body.p, body.n);
    o16(&o, 0xffd9);
    return o;
}

// ---- The model of the decoder ---------------------------------------------------------------
static double *model_part(const Part *q, int level, Area *at)
{
    int top = q->c.halvings - level;
    double *v = NULL;
    for (int r = 0; r <= top; ++r) {
        const Level *l = q->level + r;
        int w = wide(l->at), h = high(l->at), step = r ? 2 : 1;
        double *out = grab((size_t)(w * h + 1) * sizeof(double));
        for (int i = 0; i < 4; ++i) {
            if (!r && i) break;
            const Band *b = r ? i ? l->band + i - 1 : NULL : l->band;
            Area a = b ? b->at : q->level[r - 1].at;
            for (int y = a.y0; y < a.y1; ++y)
                for (int x = a.x0; x < a.x1; ++x) {
                    double s = (b ? b->q : v)[(y - a.y0) * wide(a) + x - a.x0];
                    if (b && !q->c.exact && s) s = (s < 0 ? s - .5 : s + .5) * b->step;  // E-6 with r = 1/2
                    out[(y * step + (r ? i >> 1 : 0) - l->at.y0) * w + x * step + (r ? i & 1 : 0) - l->at.x0] = s;
                }
        }
        if (r && w && h) {
            for (int y = 0; y < h; ++y) synthesize(out + y * w, 1, l->at.x0, l->at.x1, q->c.exact);
            for (int x = 0; x < w; ++x) synthesize(out + x, w, l->at.y0, l->at.y1, q->c.exact);
        }
        v = out;
    }
    *at = q->level[top].at;
    return v;
}
static int eight(double v, int depth)
{
    int top = (1 << depth) - 1, half = 1 << (depth - 1);
    v = floor(v + .5) + half;
    int k = v < 0 ? 0 : v > top ? top : (int)v;
    return depth > 8 ? k >> (depth - 8) : (k * 255 + top / 2) / top;
}
// The same in the steps of jpx_next(), without rounding
static double steps(double v, int depth, bool exact)
{
    if (depth < 8) return 16 * eight(v, depth);
    v = (v + (1 << (depth - 1))) * pow(2, 12 - depth);
    double top = 4096 - pow(2, 12 - depth);
    v = v > top ? top : v;
    return fmax((depth > 12 && exact ? floor(v) : v) - (depth > 8 ? 8 : 0), 0);
}
// All channels by themselves, as sheets of samples around zero.
static double *model(const Picture *p, int c, int level, int *w, int *h)
{
    Area all = reduced(sampled(p->at, p->dx[c], p->dy[c]), level);
    *w = wide(all);
    *h = high(all);
    double *out = grab((size_t)(*w * *h + 1) * sizeof *out);
    for (int i = 0; i < p->across * p->down; ++i) {
        const Tile *t = p->tile + i;
        Area at, other;
        double *v = model_part(t->part + c, level, &at);
        if (t->mixed && c < 3) {
            double *q[3];
            for (int k = 0; k < 3; ++k) q[k] = model_part(t->part + k, level, &other);
            for (int k = 0; k < wide(at) * high(at); ++k) {
                double y = q[0][k], u = q[1][k], w2 = q[2][k];
                if (t->c[0].exact) {
                    double g = y - floor((u + w2) / 4);
                    v[k] = c == 0 ? w2 + g : c == 1 ? g : u + g;
                } else v[k] = c == 0 ? y + 1.402 * w2 : c == 1 ? y - .344136 * u - .714136 * w2 : y + 1.772 * u;
            }
        }
        for (int y = at.y0; y < at.y1; ++y)
            for (int x = at.x0; x < at.x1; ++x)
                out[(y - all.y0) * *w + x - all.x0] = v[(y - at.y0) * wide(at) + x - at.x0];
    }
    return out;
}

static void random_picture(Picture *p)
{
    memset(p, 0, sizeof *p);
    int size = chance(10) ? 300 : chance(30) ? 20 : 120;
    p->at.x0 = chance(60) ? 0 : below(70);
    p->at.y0 = chance(60) ? 0 : below(70);
    p->at.x1 = p->at.x0 + within(1, size);
    p->at.y1 = p->at.y0 + within(1, size);
    p->parts = chance(40) ? 3 : within(1, MAX_COMPS);
    bool same = chance(60);
    for (int c = 0; c < p->parts; ++c) {
        p->depth[c] = c && same ? p->depth[0] : chance(60) ? 8 : within(1, 16);
        p->sign[c] = c && same ? p->sign[0] : chance(15);
        p->dx[c] = c && same ? p->dx[0] : chance(75) ? 1 : within(1, 3);
        p->dy[c] = c && same ? p->dy[0] : chance(75) ? 1 : within(1, 3);
        Area a = sampled(p->at, p->dx[c], p->dy[c]);
        // A component without samples: not in this test
        if (!wide(a) || !high(a)) {
            p->dx[c] = p->dy[c] = 1;
            a = p->at;
        }
        p->sample[c] = grab((size_t)(wide(a) * high(a)) * sizeof(int));
        int kind = below(6), low = p->sign[c] ? -(1 << (p->depth[c] - 1)) : 0;
        for (int i = 0; i < wide(a) * high(a); ++i)
            p->sample[c][i] = low + draw_sample(kind, i % wide(a), i / wide(a), (1 << p->depth[c]) - 1);
    }
    bool one = chance(50);
    p->tx = one ? p->at.x0 : below(p->at.x0 + 1);
    p->ty = one ? p->at.y0 : below(p->at.y0 + 1);
    p->tw = one ? p->at.x1 - p->tx : within(p->at.x0 - p->tx + 1 > 17 ? p->at.x0 - p->tx + 1 : 17, 180);
    p->th = one ? p->at.y1 - p->ty : within(p->at.y0 - p->ty + 1 > 17 ? p->at.y0 - p->ty + 1 : 17, 180);
    p->across = up(p->at.x1 - p->tx, p->tw);
    p->down = up(p->at.y1 - p->ty, p->th);
    p->sop = chance(20);
    p->eph = chance(20);
    p->packed = chance(75) ? 0 : within(1, 2);
    p->tile = grab((size_t)(p->across * p->down) * sizeof(Tile));
    bool alike = chance(70), can = p->parts >= 3;
    for (int c = 1; c < 3; ++c) can = can && p->dx[0] == p->dx[c] && p->dy[0] == p->dy[c] && p->depth[0] == p->depth[c];
    for (int i = 0; i < p->across * p->down; ++i) {
        Tile *t = p->tile + i;
        if (i && alike) *t = p->tile[0];
        else {
            t->mixed = can && chance(60);
            t->layers = chance(50) ? 1 : within(1, 12);
            t->order = below(5);
            bool equal = chance(60);
            int exact = below(2);
            for (int c = 0; c < p->parts; ++c) {
                if (c && equal && p->depth[c] == p->depth[0]) t->c[c] = t->c[0];
                else
                    random_coding(t->c + c, p->depth[c], c && (equal || (t->mixed && c < 3)) ? t->c[0].exact : exact,
                                  size > 200);
                // Coefficients of mixed components have one bit more, which guard bits and steps leave room for.
                if (chance(10)) t->c[c].shift = 0;
            }
        }
        memset(t->part, 0, sizeof t->part);
        t->at = (Area){p->tx + i % p->across * p->tw, p->ty + i / p->across * p->th,
                       p->tx + (i % p->across + 1) * p->tw, p->ty + (i / p->across + 1) * p->th};
        if (t->at.x0 < p->at.x0) t->at.x0 = p->at.x0;
        if (t->at.y0 < p->at.y0) t->at.y0 = p->at.y0;
        if (t->at.x1 > p->at.x1) t->at.x1 = p->at.x1;
        if (t->at.y1 > p->at.y1) t->at.y1 = p->at.y1;
    }
    // A.6.6: any volumes, and in the end one with everything
    int layers = 0;
    for (int i = 0; i < p->across * p->down; ++i)
        if (p->tile[i].layers > layers) layers = p->tile[i].layers;
    if (chance(25)) {
        p->volumes = within(1, 5);
        for (int i = 0; i < p->volumes; ++i) {
            Volume *v = p->volume + i;
            *v = (Volume){0, 0, 65535, 33, p->parts, below(5)};
            if (i == p->volumes - 1) break;
            v->level = below(4);
            v->levels = within(v->level + 1, 8);
            v->part = below(p->parts);
            v->parts = within(v->part + 1, p->parts);
            v->layers = within(1, layers);
        }
    }
    bool region = chance(15);
    for (int i = 0; i < p->across * p->down; ++i) {
        Tile *t = p->tile + i;
        for (int c = 0; c < p->parts; ++c) {
            Part *q = t->part + c;
            q->at = sampled(t->at, p->dx[c], p->dy[c]);
            for (int again = 0; again < 2; ++again) {
                q->c = t->c[c];
                for (int r = 0; r <= q->c.halvings; ++r) set_level(q, r);
                int most = 0;
                for (int r = 0; r <= q->c.halvings; ++r)
                    for (int k = 0; k < q->level[r].bands; ++k)
                        if (q->level[r].band[k].planes > most) most = q->level[r].band[k].planes;
                if (region && !again && (!i || !alike) && most <= 15 && chance(50)) t->c[c].shift = most;
                else if (i && alike) t->c[c].shift = p->tile[0].c[c].shift;
            }
        }
        set_steps(p, t);
        transform(p, t);
        for (int c = 0; c < p->parts; ++c)
            for (int r = 0; r <= t->c[c].halvings; ++r) code_level(t->part + c, r, t->layers);
    }
}

// How far the samples of a level are off: whole pictures in bytes, and rows from somewhere on in
// steps of 1/16.
typedef struct {
    size_t wrong, count;
    int most, part, x, y;
    double far, sum;
} Error;
static Error compare(Jpx *j, const JpxPicture *q, const Buffer *samples, const Picture *p, int level, bool exact)
{
    Error e = {0};
    int from = chance(30) ? 0 : below(q->h);
    double *want[MAX_COMPS];
    int w[MAX_COMPS], h[MAX_COMPS];
    for (int c = 0; c < p->parts; ++c) want[c] = model(p, c, level, w + c, h + c);
    JpxRows *rows = jpx_rows(j, 0, from);
    for (int y = 0; y < q->h; ++y) {
        const int16_t *row[32];
        if (y >= from) jpx_next(rows, row);
        for (int c = 0; c < p->parts; ++c)
            for (int x = 0; x < q->w; ++x) {
                double v = want[c][(int64_t)y * h[c] / q->h * w[c] + (int64_t)x * w[c] / q->w];
                int d = abs(eight(v, p->depth[c]) -
                            samples->data[((size_t)y * (size_t)q->w + (size_t)x) * (size_t)q->n + (size_t)c]);
                if (d && !e.wrong++) {
                    e.part = c;
                    e.x = x;
                    e.y = y;
                }
                if (d > e.most) e.most = d;
                ++e.count;
                if (y < from) continue;
                double f = fabs(row[c][x] - steps(v, p->depth[c], exact));
                if (p->depth[c] < 8 && f <= 16 * e.most) continue;
                if (f > e.far) e.far = f;
                e.sum += f * f;
            }
    }
    return e;
}

static bool loud;
static bool check(Pool *pool, const Picture *p, Bytes file, int round)
{
    int halvings = MAX_LEVELS, coarse = 1;  // coarse: what one level of a component is on the scale of 255
    bool exact = true;
    for (int c = 0; c < p->parts; ++c) {
        if (p->depth[c] < 8 && 255 / ((1 << p->depth[c]) - 1) + 1 > coarse) coarse = 255 / ((1 << p->depth[c]) - 1) + 1;
        for (int i = 0; i < p->across * p->down; ++i) {
            if (p->tile[i].c[c].halvings < halvings) halvings = p->tile[i].c[c].halvings;
            exact = exact && p->tile[i].c[c].exact;
        }
    }
    for (int level = 0; level <= halvings; ++level) {
        size_t used = heap_used;
        JpxPicture q;
        Buffer samples = {0};
        Jpx *j = jpx_open(pool, file, level, false, &q);
        Area at = reduced(p->at, level);
        if (!j || !jpx_samples(j, q.n, &samples)) {
            // A component can lose all its samples at a coarse level.
            jpx_close(j);
            bool none = !wide(at) || !high(at);
            for (int c = 0; c < p->parts; ++c) {
                Area a = reduced(sampled(p->at, p->dx[c], p->dy[c]), level);
                none |= !wide(a) || !high(a);
            }
            if (none) continue;
            printf("round %d, level %d: not read\n", round, level);
            return false;
        }
        bool good = q.level == level && q.w == wide(at) && q.h == high(at);
        Error e = {0};
        if (good) e = compare(j, &q, &samples, p, level, exact);
        jpx_close(j);
        discard(&samples);
        heap_used = used;
        double mean = sqrt(e.sum / (double)(e.count + 1));
        // Wavelets of 9/7 with 16 bits round in every step.
        good = good &&
               (exact ? !e.wrong && e.far == 0 : e.most <= (coarse > 1 ? coarse : 2) && e.far <= 32 && mean <= 5);
        if (good && !loud) continue;
        printf("round %d, level %d: %zu of %zu samples differ, up to %d, first in part %d at %d,%d; rows by %.2f, mean "
               "%.3f\n",
               round, level, e.wrong, e.count, e.most, e.part, e.x, e.y, e.far, mean);
        if (!good) return false;
    }
    return true;
}

static void describe(const Picture *p)
{
    printf("  %d,%d to %d,%d tiles %dx%d from %d,%d of %dx%d, volumes %d sop %d eph %d packed %d\n", p->at.x0, p->at.y0,
           p->at.x1, p->at.y1, p->tw, p->th, p->tx, p->ty, p->across, p->down, p->volumes, p->sop, p->eph, p->packed);
    for (int i = 0; i < p->across * p->down && i < 2; ++i)
        for (int c = 0; c < p->parts; ++c) {
            const Coding *k = p->tile[i].c + c;
            printf("  tile %d part %d: depth %d%s 1/%dx%d, %s mixed %d layers %d order %d halvings %d blocks %dx%d "
                   "style %d guard %d%s shift %d precincts %d,%d\n",
                   i, c, p->depth[c], p->sign[c] ? " signed" : "", p->dx[c], p->dy[c], k->exact ? "5/3" : "9/7",
                   p->tile[i].mixed, p->tile[i].layers, p->tile[i].order, k->halvings, 1 << k->cols, 1 << k->rows,
                   k->style, k->guard, k->derived ? " derived" : "", k->shift, k->cell[0][0], k->cell[0][1]);
        }
}

static void damage(Pool *pool, Bytes file)
{
    size_t n = file.len;
    Byte *p = mem_new(n, 1);
    memcpy(p, file.data, n);
    for (int k = within(1, 4); k--;) {
        size_t at = any() % (chance(50) && n > 200 ? 200 : n);
        if (chance(10) && at > 60) n = at;
        else if (chance(50)) p[at] ^= (Byte)(1 << below(8));
        else p[at] = (Byte)(chance(30) ? 255 : any());
    }
    Byte *exact = mem_new(n, 1);  // no room behind the last byte
    memcpy(exact, p, n);
    JpxPicture q;
    Buffer samples = {0};
    Jpx *j = jpx_open(pool, (Bytes){exact, n}, below(6), chance(20), &q);
    if (j) (void)jpx_samples(j, within(1, q.n), &samples);
    jpx_close(j);
    discard(&samples);
    mem_free(exact);
    mem_free(p);
}

int main(int argc, char **argv)
{
    const char *folder = NULL;
    if (argc > 3 && !strcmp(argv[1], "--write")) {
        folder = argv[2];
        argv += 2;
        argc -= 2;
    }
    if (argc > 1 && !strcmp(argv[1], "-v")) {
        loud = true;
        ++argv;
        --argc;
    }
    int rounds = argc > 1 ? atoi(argv[1]) : 300, copies = argc > 3 ? atoi(argv[3]) : 0, bad = 0;
    uint32_t seed = argc > 2 ? (uint32_t)atoi(argv[2]) : 1;
    heap = malloc(heap_size);
    Pool *pool = pool_create();
    if (!heap || !pool) return 2;
    size_t bytes_ = 0;
    for (int i = argc > 4 ? atoi(argv[4]) : 0; i < rounds; ++i) {
        state = seed * 1000003u + (uint32_t)i;
        heap_used = 0;
        Picture *p = grab(sizeof *p);
        random_picture(p);
        Out o = write_picture(p);
        bytes_ += o.n;
        if (folder) {
            char name[4096];
            snprintf(name, sizeof name, "%s/own_%05d.j2k", folder, i);
            FILE *f = fopen(name, "wb");
            if (f) {
                fwrite(o.p, 1, o.n, f);
                fclose(f);
            }
            continue;
        }
        if (!check(pool, p, (Bytes){o.p, o.n}, i)) {
            describe(p);
            if (++bad == 20) break;
        }
        for (int k = 0; k < copies; ++k) damage(pool, (Bytes){o.p, o.n});
    }
    printf("%d of %d pictures wrong, %zu bytes, %d damaged copies of each\n", bad, rounds, bytes_, copies);
    pool_drop(pool);
    free(heap);
    return bad != 0;
}
