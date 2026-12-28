// SPDX-License-Identifier: AGPL-3.0-or-later
// ITU-T T.88 / ISO 14492, one embedded page per call. Pages can share the
// segments of their globals, which nobody changes once they are decoded.
// All other state, the index of the segments included, belongs to one page.
// Damage ends a segment, not the page: what the segment has drawn by then
// stays, and the next one follows where the damaged one says that it ends.
#include "jbig2.h"
#include "memory.h"
#include <pthread.h>
#include <setjmp.h>
#include <string.h>

#define INLINE static inline __attribute__((always_inline))

// Pixel x of a row is bit 63-x%64 of its word x/64. Two empty rows above the
// first, the room of one below the last, a word before and behind all and at
// least three empty pixels to the right of every row spare the decoders the
// tests at the edges.
typedef struct {
    uint64_t *p;
    int w, h, stride, offset;  // a symbol cut from a wider bitmap starts at bit offset
} Bitmap;

// The statistics of a context: Qe in the lower half, in the upper one 2*I+MPS.
typedef uint32_t State;

typedef struct Decoder Decoder;
typedef struct Table Table;
typedef struct Segment Segment;
struct Segment {
    uint32_t id;
    int type;
    Bitmap image;
    Bitmap *symbols;
    int count;
    State *gb, *gr;
    int gb_size, gr_size;
    Table *table;
};

typedef struct {
    Decoder *d;
    const Byte *p;
    size_t left;
    unsigned bit;
    bool cut;  // the segment was longer than what is left of it
} Input;

// The region at work. If it breaks off, its complete rows are shown.
typedef struct {
    Bitmap b;
    int64_t x, y;
    int op, rows;
    bool direct;
} Region;

typedef struct {
    Arena arena;
    size_t used;
} Store;
typedef struct Ahead Ahead;
struct Decoder {
    Store kept, scrap, local;  // for segments, for one segment, for the page and the index
    jmp_buf *error;
    size_t space, peak;
    bool shareable;  // nothing yet that belongs to this page, no damage
    int64_t work;    // about one arithmetic decision each
    uint16_t *fax;
    Table *tables[16];
    Bitmap page;
    Input source;
    Region region;
    Ahead *ahead;  // segments that others may have decoded
    int offered;
    bool started, stop, lost;  // lost: no way to find the next segment
    Segment **index;
    int count, capacity;
};

static _Noreturn void fail(Decoder *d) { longjmp(*d->error, 1); }
#define check(d, cond)        \
    do {                      \
        if (!(cond)) fail(d); \
    } while (0)

static void spend(Decoder *d, uint64_t n)
{
    if (d->work < 0 || n > (uint64_t)d->work) {
        d->stop = true;
        fail(d);
    }
    d->work -= (int64_t)n;
}

static void *room(Decoder *d, Store *s, size_t count, size_t size)
{
    if (!count) return NULL;
    size_t used = d->kept.used + d->scrap.used + d->local.used;
    check(d, used + 16 <= d->space && count <= (d->space - used - 16) / size);
    s->used += count * size + 16;
    void *p = take(&s->arena, count, size);
    check(d, p);
    spend(d, count * size / 64 + 4);
    return memset(p, 0, count * size);
}

#define array(d, n, type) ((type *)room(d, &(d)->kept, n, sizeof(type)))
#define scrap(d, n, type) ((type *)room(d, &(d)->scrap, n, sizeof(type)))

static const Byte *read_bytes(Input *s, size_t n)
{
    check(s->d, n <= s->left);
    const Byte *p = s->p;
    s->p += n;
    s->left -= n;
    return p;
}

static inline uint32_t be32(const Byte *p)
{ return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

static inline uint64_t swapped(uint64_t v)
{
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return __builtin_bswap64(v);
#else
    return v;
#endif
}

static unsigned get8(Input *s) { return *read_bytes(s, 1); }
static unsigned get16(Input *s)
{
    const Byte *p = read_bytes(s, 2);
    return p[0] * 256u + p[1];
}
static uint32_t get32(Input *s) { return be32(read_bytes(s, 4)); }

// The next 32 bits, with zeros behind the end.
static inline uint32_t peek(const Input *s)
{
    uint64_t v;
    if (s->left >= 5) v = (uint64_t)be32(s->p) << 8 | s->p[4];
    else {
        v = 0;
        for (size_t i = 0; i < 5; ++i) v = v << 8 | (i < s->left ? s->p[i] : 0);
    }
    return (uint32_t)(v >> (8 - s->bit));
}

static inline void skip_bits(Input *s, unsigned n)
{
    unsigned bit = s->bit + n;
    size_t whole = bit >> 3;
    check(s->d, whole < s->left || (whole == s->left && !(bit & 7)));
    s->p += whole;
    s->left -= whole;
    s->bit = bit & 7;
}

static unsigned bits(Input *s, unsigned n)
{
    if (!n) return 0;
    unsigned v = peek(s) >> (32 - n);
    skip_bits(s, n);
    return v;
}

static void align_byte(Input *s)
{
    if (s->bit) {
        read_bytes(s, 1);
        s->bit = 0;
    }
}

static int logbits(unsigned count) { return count < 2 ? 0 : 32 - __builtin_clz(count - 1); }

// Coordinates inside of a bitmap are int, positions and everything that adds
// up signed displacements int64_t. Symbols can be empty.
enum { MAX_SIDE = 1 << 26, MAX_PIXELS = 1 << 29, MAX_SYMBOLS = 1 << 20 };

static Bitmap bitmap(Decoder *d, Store *s, int64_t w, int64_t h)
{
    check(d, w >= 0 && w <= MAX_SIDE && h >= 0 && h <= MAX_SIDE && w * h <= MAX_PIXELS);
    int stride = (int)((w + 66) / 64);
    if (!w || !h) return (Bitmap){NULL, (int)w, (int)h, stride, 0};
    uint64_t *p = room(d, s, (size_t)stride * (size_t)(h + 3) + 2, sizeof *p);
    return (Bitmap){p + 2 * (size_t)stride + 1, (int)w, (int)h, stride, 0};
}

static Bitmap slice(Bitmap b, int x, int w)
{
    if (b.p) b.p += x >> 6;
    b.offset = x & 63;
    b.w = w;
    return b;
}

static inline uint64_t *row(Bitmap b, int y) { return b.p + (ptrdiff_t)y * b.stride; }

// The 64 pixels from x on, empty outside of the bitmap.
static inline uint64_t span(const Bitmap *b, int64_t x, int64_t y)
{
    if (y < 0 || y >= b->h || x <= -64 || x >= b->w) return 0;
    int64_t at = x + b->offset;
    const uint64_t *p = row(*b, (int)y) + (at >> 6);
    unsigned k = at & 63;
    uint64_t v = k ? p[0] << k | p[1] >> (64 - k) : p[0];
    if (x < 0) v &= ~UINT64_C(0) >> -x;
    if (x + 64 > b->w) v &= ~UINT64_C(0) << (x + 64 - b->w);
    return v;
}

// 6.2. The destination always starts at bit 0. The source may be cut from a
// wider bitmap; words before and behind its rows belong to that one.
static void compose(Bitmap dst, Bitmap src, int64_t x, int64_t y, int op)
{
    if (!src.p || !dst.p || x >= dst.w || y >= dst.h || x <= -(int64_t)src.w || y <= -(int64_t)src.h) return;
    int left = x > 0 ? (int)x : 0, top = y > 0 ? (int)y : 0;
    int end = x + src.w < dst.w ? (int)(x + src.w) : dst.w;
    int bottom = y + src.h < dst.h ? (int)(y + src.h) : dst.h;
    int first = left >> 6, last = (end - 1) >> 6;
    uint64_t head = ~UINT64_C(0) >> (left & 63), tail = ~UINT64_C(0) << (63 - ((end - 1) & 63));
    int64_t from = 64 * (int64_t)first - x + src.offset;
    unsigned k = from & 63, back = 63 - k;
#define ROWS(value)                                               \
    for (int j = top; j < bottom; ++j) {                          \
        uint64_t *q = row(dst, j) + first;                        \
        const uint64_t *p = row(src, (int)(j - y)) + (from >> 6); \
        uint64_t mask = head;                                     \
        for (int i = first; i <= last; ++i, ++p, ++q) {           \
            if (i == last) mask &= tail;                          \
            uint64_t a = p[0] << k | p[1] >> 1 >> back, b = *q;   \
            *q = (value);                                         \
            mask = ~UINT64_C(0);                                  \
        }                                                         \
    }
    switch (op) {
    case 0: ROWS(b | (a & mask)) break;
    case 1: ROWS(b & (a | ~mask)) break;
    case 2: ROWS(b ^ (a & mask)) break;
    case 3: ROWS(b ^ (~a & mask)) break;
    default: ROWS((b & ~mask) | (a & mask)) break;
    }
#undef ROWS
}

static uint64_t area(Bitmap b) { return ((uint64_t)b.w / 64 + 2) * (uint64_t)b.h + 8; }

// Annex E in the software conventions of Annex G: the code register holds
// the complement. The interval and the code have 16 bits as in the standard,
// here at the top of 64, so that 48 further bits of the code fit below and
// bytes are fetched several at once.
typedef struct {
    uint64_t a, c;
    int ct;    // bits of c below the top 16 that are read
    int past;  // bits made up behind the end of the data
    const Byte *p, *end;
    Decoder *d;
    bool cut;
} Arithmetic;

// Table E.1: I, Qe, NMPS, NLPS and SWITCH.
// clang-format off
#define ESTIMATES                                                                               \
    Q( 0, 5601,  1,  1, 1) Q( 1, 3401,  2,  6, 0) Q( 2, 1801,  3,  9, 0) Q( 3, 0ac1,  4, 12, 0) \
    Q( 4, 0521,  5, 29, 0) Q( 5, 0221, 38, 33, 0) Q( 6, 5601,  7,  6, 1) Q( 7, 5401,  8, 14, 0) \
    Q( 8, 4801,  9, 14, 0) Q( 9, 3801, 10, 14, 0) Q(10, 3001, 11, 17, 0) Q(11, 2401, 12, 18, 0) \
    Q(12, 1c01, 13, 20, 0) Q(13, 1601, 29, 21, 0) Q(14, 5601, 15, 14, 1) Q(15, 5401, 16, 14, 0) \
    Q(16, 5101, 17, 15, 0) Q(17, 4801, 18, 16, 0) Q(18, 3801, 19, 17, 0) Q(19, 3401, 20, 18, 0) \
    Q(20, 3001, 21, 19, 0) Q(21, 2801, 22, 19, 0) Q(22, 2401, 23, 20, 0) Q(23, 2201, 24, 21, 0) \
    Q(24, 1c01, 25, 22, 0) Q(25, 1801, 26, 23, 0) Q(26, 1601, 27, 24, 0) Q(27, 1401, 28, 25, 0) \
    Q(28, 1201, 29, 26, 0) Q(29, 1101, 30, 27, 0) Q(30, 0ac1, 31, 28, 0) Q(31, 09c1, 32, 29, 0) \
    Q(32, 08a1, 33, 30, 0) Q(33, 0521, 34, 31, 0) Q(34, 0441, 35, 32, 0) Q(35, 02a1, 36, 33, 0) \
    Q(36, 0221, 37, 34, 0) Q(37, 0141, 38, 35, 0) Q(38, 0111, 39, 36, 0) Q(39, 0085, 40, 37, 0) \
    Q(40, 0049, 41, 38, 0) Q(41, 0025, 42, 39, 0) Q(42, 0015, 43, 40, 0) Q(43, 0009, 44, 41, 0) \
    Q(44, 0005, 45, 42, 0) Q(45, 0001, 45, 43, 0) Q(46, 5601, 46, 46, 0)
// clang-format on

// The same as a pair for each I and MPS: what follows an MPS and an LPS.
enum {
#define Q(i, q, m, l, s) QE##i = 0x##q,
    ESTIMATES
#undef Q
};
#define PAIR(m, l, s, x) {(State)(2 * (m) + (x)) << 16 | QE##m, (State)(2 * (l) + ((s) ^ (x))) << 16 | QE##l}
static const State moves[94][2] = {
#define Q(i, q, m, l, s) PAIR(m, l, s, 0), PAIR(m, l, s, 1),
    ESTIMATES
#undef Q
};
#undef PAIR

static State *contexts(Decoder *d, Store *store, size_t n)
{
    State *cx = room(d, store, n, sizeof *cx);
    for (size_t i = 0; i < n; ++i) cx[i] = QE0;
    return cx;
}

static void refill(Arithmetic *r)
{
    // An encoder may leave out any number of ones at the end. Where data are
    // missing, though, stop when made up bits begin to decide.
    if (r->cut && r->past > r->ct + 8) fail(r->d);
    do {
        const Byte *p = r->p;
        unsigned b = p + 1 < r->end ? p[1] : 255;
        if (p < r->end && *p == 255) {
            if (b > 143) {
                r->ct += 8;  // a marker: only ones from here on
                r->past += 8;
                continue;
            }
            r->c += ((uint64_t)127 - b) << (41 - r->ct);
            r->ct += 7;
        } else {
            r->c += (uint64_t)(255 - b) << (40 - r->ct);
            r->ct += 8;
        }
        if (p + 1 < r->end) r->p = p + 1;
        else r->past += 8;
    } while (r->ct <= 40 && !(r->cut && r->past));
}

static Arithmetic arithmetic(Input *s)
{
    check(s->d, !s->bit);
    unsigned b = s->left ? *s->p : 255;
    Arithmetic r = {.a = UINT64_C(1) << 63,
                    .c = (uint64_t)(255 - b) << 55,
                    .ct = -7,
                    .p = s->p,
                    .end = s->p + s->left,
                    .d = s->d,
                    .cut = s->cut};
    refill(&r);
    return r;
}

INLINE unsigned decide(uint64_t *a, uint64_t *c, int *ct, State *cx)
{
    State e = *cx;
    uint64_t q = (uint64_t)e << 48, left = *a - q;
    unsigned mps = e >> 16 & 1, lps;
    if (*c < left) {
        if (left >> 63) {
            *a = left;
            return mps;
        }
        lps = left < q;
    } else {
        lps = left >= q;
        *c -= left;
        left = q;
    }
    *cx = moves[e >> 16][lps];
    int n = __builtin_clzll(left);
    *a = left << n;
    *c <<= n;
    *ct -= n;
    return mps ^ lps;
}

INLINE unsigned decision(Arithmetic *r, State *cx)
{
    unsigned bit = decide(&r->a, &r->c, &r->ct, cx);
    if (r->ct < 0) refill(r);
    return bit;
}

// How many of the next n decisions with this state are its MPS and leave
// nothing behind but a smaller interval. They are taken all at once.
INLINE int steady(uint64_t *a, uint64_t c, State e, int n)
{
    const uint64_t half = (UINT64_C(1) << 63) - 1;
    uint64_t bar = c > half ? c : half;
    if (*a <= bar) return 0;
    uint32_t q = e & 0xffff, spare = (uint32_t)((*a - bar - 1) >> 48);
    if (q * (uint32_t)n > spare) n = (int)(spare / q);
    *a -= (uint64_t)(q * (uint32_t)n) << 48;
    return n;
}

// The same for a context of one colour, the MPS, up to the first bit of "other".
INLINE int flat(uint64_t *a, uint64_t c, State e, unsigned color, uint64_t other, int n)
{
    int k = other ? __builtin_clzll(other) : 64;
    if (k > n) k = n;
    return k > 3 && (e >> 16 & 1) == color ? steady(a, c, e, k) : 0;
}

// Annex A. A negative zero is OOB, distinct from every 32-bit magnitude.
#define OOB INT64_MIN
typedef State Integer[512];

static int64_t integer(Arithmetic *r, Integer cx)
{
    static const int length[] = {2, 4, 6, 8, 12, 32};
    static const int base[] = {0, 4, 20, 84, 340, 4436};
    unsigned sign = decision(r, cx + 1), prev = 2 + sign;
    int k = 0;
    for (; k < 5; ++k) {
        unsigned b = decision(r, cx + prev);
        prev = 2 * prev + b;
        if (!b) break;
    }
    int64_t v = 0;
    for (int n = length[k]; n; --n) {
        unsigned b = decision(r, cx + prev);
        v = 2 * v + b;
        prev = ((2 * prev + b) & 511) | (prev & 256);
    }
    v += base[k];
    return !sign ? v : v ? -v : OOB;
}

typedef struct {
    int t, n;
    int x[12], y[12];
} Template;

static Template adaptive(Input *s, int t, int n)
{
    Template at = {.t = t, .n = n};
    for (int i = 0; i < n; ++i) {
        at.x[i] = (int8_t)get8(s);
        at.y[i] = (int8_t)get8(s);
    }
    return at;
}

static const Template nominal[] = {
    {0, 4, {3, -3, 2, -2}, {-1, -1, -2, -2}}, {1, 1, {3}, {-1}}, {2, 1, {2}, {-1}}, {3, 1, {2}, {-1}}};
static const int gb_size[] = {65536, 8192, 1024, 1024};

// The pixels of a context that lie in the rows above are known for a whole
// word of pixels before its first one is decoded. The windows of all rows
// about them go into 64 partial contexts; only the newest pixels of the same
// row, in the low bits, are added one by one.
typedef uint32_t Lanes __attribute__((vector_size(32)));
typedef struct {
    uint64_t now, next;     // the pixels from the left edge of the window on
    unsigned width, shift;  // of the window, and where its last pixel goes
} Window;

typedef struct {
    uint32_t part[65];
    uint64_t ink;            // where the parts are not zero
    uint64_t given, values;  // pixels that are not coded
    unsigned holes;          // places of adaptive pixels
    int own;                 // those in the same row, close by
    int back[12], place[12];
} Parts;

INLINE uint64_t dilated(const Window *w)
{
    uint64_t a = w->now, b = w->next;
    unsigned have = 1;
    while (have < w->width) {
        unsigned k = have < w->width - have ? have : w->width - have;
        a |= a << k | b >> (64 - k);
        b |= b << k;
        have += k;
    }
    return a;
}

INLINE void collect(uint32_t *part, const Window *w, int n, uint32_t out, const uint64_t *hole, const int *place,
                    int holes)
{
    static const Lanes step = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int half = 0; half < 2; ++half) {
        for (int g = 0; g < 4; ++g) {
            Lanes sum = {0};
            for (int i = 0; i < n; ++i) {
                uint64_t v = half ? w[i].now << 32 | w[i].next >> 32 : w[i].now;
                uint32_t eight = (uint32_t)((v << 8 * g) >> 32);
                sum |= (((Lanes){0} + eight) >> (32 - w[i].width - step) & ((1u << w[i].width) - 1)) << w[i].shift;
            }
            if (out) sum &= ~out;
            for (int i = 0; i < holes; ++i) {
                uint32_t eight = (uint32_t)(hole[i] >> (56 - 8 * g - 32 * half)) & 255;
                sum |= (((Lanes){0} + eight) >> (7 - step) & 1) << place[i];
            }
            memcpy(part + 8 * g + 32 * half, &sum, sizeof sum);
        }
    }
}

// Decodes n pixels, at most 64. "recent" are the newest pixels, as many of
// them as "mask" has bits.
static uint64_t pixels(Arithmetic *r, State *cx, const Parts *p, int n, unsigned *recent, const unsigned mask)
{
    unsigned now = *recent;
    uint64_t value = 0, a = r->a, c = r->c;
    int j = 0, ct = r->ct;
    do {
        unsigned full = p->part[j] | now;
        if (!full) {
            int k = flat(&a, c, cx[0], 0, p->ink << j, n - j);
            if (k) {
                j += k;
                if (k == 64) break;
                value <<= k;
                continue;
            }
        }
        unsigned bit = decide(&a, &c, &ct, cx + full);
        if (ct < 0) {
            r->c = c;
            r->ct = ct;
            refill(r);
            c = r->c;
            ct = r->ct;
        }
        value = value << 1 | bit;
        now = (now << 1 | bit) & mask;
        ++j;
    } while (j < n);
    r->a = a;
    r->c = c;
    r->ct = ct;
    *recent = now;
    return value;
}

// The same with adaptive pixels in the row itself and with pixels that are
// not coded.
static uint64_t some_pixels(Arithmetic *r, State *cx, const Parts *p, int n, unsigned *recent, const unsigned mask,
                            uint64_t *row_past)
{
    unsigned now = *recent;
    uint64_t value = 0, past = *row_past;
    for (int j = 0; j < n; ++j) {
        unsigned bit;
        if (p->given >> (63 - j) & 1) bit = (unsigned)(p->values >> (63 - j)) & 1;
        else {
            unsigned full = p->part[j] | (now & ~p->holes);
            for (int i = 0; i < p->own; ++i) full |= (unsigned)(past >> (p->back[i] - 1) & 1) << p->place[i];
            bit = decision(r, cx + full);
        }
        value = value << 1 | bit;
        past = past << 1 | bit;
        now = (now << 1 | bit) & mask;
    }
    *recent = now;
    *row_past = past;
    return value;
}

// 6.2.5. The windows of the templates in the row above and in the one over
// it, from "left" pixels before the current one on.
static const struct {
    unsigned recent;
    int left, width, shift, left2, width2, shift2;
} layout[] = {{15, 3, 7, 4, 2, 5, 11}, {7, 2, 6, 3, 1, 4, 9}, {3, 2, 5, 2, 1, 3, 7}, {15, 3, 6, 4, 0, 0, 0}};

INLINE Window window(const uint64_t *row_start, int i, int left, int width, int shift)
{
    const uint64_t *p = row_start + i;
    return (Window){p[-1] << (64 - left) | p[0] >> left, p[0] << (64 - left) | p[1] >> left, (unsigned)width,
                    (unsigned)shift};
}

// Whether there are 16 ones side by side. Strokes of letters are thinner.
INLINE bool long_run(uint64_t v)
{
    for (int k = 1; k < 16; k *= 2) v &= v << k;
    return v != 0;
}

// The nominal templates without pixels to be skipped: here it is quicker to
// shift the whole context. One pixel of each row enters per step.
INLINE int fixed_row(Arithmetic *r, State *cx, Bitmap b, int y, const int t)
{
    const int near = layout[t].shift, far = layout[t].shift2;
    const int k1 = layout[t].width - 1 - layout[t].left, k2 = far ? layout[t].width2 - 1 - layout[t].left2 : 0;
    const int top = near + layout[t].width - 1, top2 = far ? far + layout[t].width2 - 1 : top;
    const unsigned all = (2u << top2) - 1, stay = all & ~(1u << top2 | 1u << top | (layout[t].recent + 1) >> 1);
    uint64_t *dst = row(b, y), a = r->a, c = r->c;
    const uint64_t *up = row(b, y - 1), *over = row(b, y - 2);
    unsigned context = (unsigned)(up[0] >> (64 - k1)) << (near + 1);
    if (far) context |= (unsigned)(over[0] >> (64 - k2)) << (far + 1);
    int ct = r->ct, cost = 4;
    for (int i = 0, rest = b.w; rest > 0; ++i, rest -= 64) {
        uint64_t u = up[i] << k1 | up[i + 1] >> (64 - k1), v = far ? over[i] << k2 | over[i + 1] >> (64 - k2) : 0,
                 value = 0;
        int left = rest < 64 ? rest : 64;
        const bool dark = long_run(u);
        cost += (context | u | v) ? left : 2;
        do {
            unsigned full = context | (unsigned)(u >> 63) << near;
            if (far) full |= (unsigned)(v >> 63) << far;
            if (!full) {
                int k = flat(&a, c, cx[0], 0, u | v, left);
                if (k) {
                    left -= k;
                    if (k == 64) break;
                    u <<= k;
                    v <<= k;
                    value <<= k;
                    continue;
                }
            } else if (dark && full == all) {
                int k = flat(&a, c, cx[all], 1, far ? ~(u & v) : ~u, left);
                if (k) {
                    context = (all & stay) << 1 | 1;
                    left -= k;
                    if (k == 64) {
                        value = ~UINT64_C(0);
                        break;
                    }
                    u <<= k;
                    v <<= k;
                    value = ~(~value << k);
                    continue;
                }
            }
            unsigned bit = decide(&a, &c, &ct, cx + full);
            if (ct < 0) {
                r->c = c;
                r->ct = ct;
                refill(r);
                c = r->c;
                ct = r->ct;
            }
            context = (full & stay) << 1 | bit;
            value = value << 1 | bit;
            u <<= 1;
            v <<= 1;
            --left;
        } while (left);
        dst[i] = rest < 64 ? value << (64 - rest) : value;
    }
    r->a = a;
    r->c = c;
    r->ct = ct;
    return cost;
}

static int fixed0(Arithmetic *r, State *cx, Bitmap b, int y) { return fixed_row(r, cx, b, y, 0); }
static int fixed1(Arithmetic *r, State *cx, Bitmap b, int y) { return fixed_row(r, cx, b, y, 1); }
static int fixed2(Arithmetic *r, State *cx, Bitmap b, int y) { return fixed_row(r, cx, b, y, 2); }
static int fixed3(Arithmetic *r, State *cx, Bitmap b, int y) { return fixed_row(r, cx, b, y, 3); }
static int (*const fixed[])(Arithmetic *, State *, Bitmap, int) = {fixed0, fixed1, fixed2, fixed3};

// Any adaptive pixels, the extended template and pixels to be skipped.
static int free_row(Arithmetic *r, State *cx, Bitmap b, int y, const Template *at, const Bitmap *skip)
{
    static const int ordinary[] = {4, 10, 11, 15}, extended[] = {1, 13, 9, 14, 12, 5, 2, 3, 11, 4, 15, 10};
    int t = at->t, n = t == 3 ? 1 : 2, holes = 0, cost = 4;
    uint64_t *dst = row(b, y), past = 0;
    const uint64_t *up = row(b, y - 1), *over = row(b, y - 2);
    unsigned recent = 0;
    int x[12], dy[12], place[12];
    Parts p;
    p.own = 0;
    p.holes = 0;
    p.given = p.values = 0;
    p.part[64] = 0;
    for (int k = 0; k < at->n; ++k) {
        int to = at->n == 12 ? extended[k] : t ? layout[t].shift : ordinary[k];
        p.holes |= 1u << to;
        if (!at->y[k] && at->x[k] < 0 && at->x[k] > -64) {
            p.place[p.own] = to;
            p.back[p.own++] = -at->x[k];
        } else if (at->y[k] < 0 || (!at->y[k] && at->x[k] < 0)) {
            x[holes] = at->x[k];
            dy[holes] = at->y[k];
            place[holes++] = to;
        }
    }
    bool simple = !p.own && !skip && !(p.holes & layout[t].recent);
    for (int i = 0, rest = b.w; rest > 0; ++i, rest -= 64) {
        int left = rest < 64 ? rest : 64;
        Window w[2] = {window(up, i, layout[t].left, layout[t].width, layout[t].shift)};
        p.ink = dilated(w);
        if (n > 1) {
            w[1] = window(over, i, layout[t].left2, layout[t].width2, layout[t].shift2);
            p.ink |= dilated(w + 1);
        }
        uint64_t hole[12];
        for (int k = 0; k < holes; ++k) p.ink |= hole[k] = span(&b, 64 * (int64_t)i + x[k], y + dy[k]);
        if (p.ink || recent || !simple) {
            collect(p.part, w, n, p.holes, hole, place, holes);
            cost += left;
        } else {
            memset(p.part, 0, sizeof p.part);
            cost += 2;
        }
        uint64_t value;
        if (simple) value = pixels(r, cx, &p, left, &recent, layout[t].recent);
        else {
            if (skip) p.given = row(*skip, y)[i];
            value = some_pixels(r, cx, &p, left, &recent, layout[t].recent, &past);
        }
        dst[i] = value << (64 - left);
    }
    return cost;
}

// The rows of a bitmap from row y on. ltp: whether the last one is like the one above it.
// Counts the rows that are complete, for those who show a damaged region.
static void generic_rows(Arithmetic *r, State *cx, Bitmap b, const Template *at, bool tp, const Bitmap *skip, int y,
                         unsigned *ltp, int *rows)
{
    static const int sltp[] = {0x9b25, 0x795, 0xe5, 0x195};
    int t = at->t;
    bool plain = !skip && !memcmp(at, &nominal[t], sizeof *at);
    for (; y < b.h; ++y) {
        int cost = b.stride + 4;
        if (tp) *ltp ^= decision(r, cx + sltp[t]);
        if (*ltp) memcpy(row(b, y), row(b, y - 1), (size_t)b.stride * sizeof *b.p);
        else cost = plain ? fixed[t](r, cx, b, y) : free_row(r, cx, b, y, at, skip);
        spend(r->d, (uint64_t)cost);
        if (rows) *rows = y + 1;
    }
}

static void generic(Arithmetic *r, State *cx, Bitmap b, const Template *at, bool tp, const Bitmap *skip, int *rows)
{
    unsigned ltp = 0;
    if (b.p) generic_rows(r, cx, b, at, tp, skip, 0, &ltp, rows);
}

// 6.3.5. Three rows of the reference about (x-GRREFERENCEDX, y-GRREFERENCEDY),
// the row above in the bitmap itself and two adaptive pixels, one in each.
static void refine(Arithmetic *r, State *cx, Bitmap b, Bitmap ref, int64_t dx, int64_t dy, const Template *at, bool tp,
                   int *rows)
{
    if (!b.p) return;
    if (!ref.p) ref.h = 0;
    int t = at->t;
    unsigned ltp = 0;
    Parts p;
    p.own = 0;
    p.holes = 0;
    p.part[64] = 0;
    if (!t && !at->y[0] && at->x[0] < 0 && at->x[0] > -64) {
        p.own = 1;
        p.back[0] = -at->x[0];
        p.place[0] = 3;
    }
    bool above = !t && !p.own && (at->y[0] < 0 || (!at->y[0] && at->x[0] < 0));
    for (int y = 0; y < b.h; ++y) {
        if (tp) ltp ^= decision(r, cx + (t ? 0x80 : 0x100));
        uint64_t *dst = row(b, y), past = 0, q[3];
        const uint64_t *up = row(b, y - 1);
        int64_t ry = y - dy;
        unsigned recent = 0;
        int cost = 4;
        for (int k = 0; k < 3; ++k) q[k] = span(&ref, -dx - 1, ry + k - 1);
        for (int i = 0, rest = b.w; rest > 0; ++i, rest -= 64) {
            int64_t x = 64 * (int64_t)i;
            int left = rest < 64 ? rest : 64;
            // Row k of the reference: its three pixels, the last one lowest.
            Window w[5];
            uint64_t ones = ~UINT64_C(0), any = 0;
            for (int k = 0; k < 3; ++k) {
                uint64_t next = span(&ref, x - dx + 63, ry + k - 1);
                w[k] = (Window){q[k], next, 3, 0};
                uint64_t second = q[k] << 1 | next >> 63, third = q[k] << 2 | next >> 62;
                any |= q[k] | second | third;
                ones &= q[k] & second & third;
                q[k] = next;
            }
            uint64_t hole[2] = {0};
            static const int place[2] = {3, 12};
            if (t) {
                // (0,1) (1,1) at 5 and 4, the middle row at 8 to 6, (0,-1) at 9.
                w[2] = (Window){w[2].now << 1 | w[2].next >> 63, w[2].next << 1, 2, 4};
                w[1].shift = 6;
                w[0] = (Window){w[0].now << 1 | w[0].next >> 63, w[0].next << 1, 1, 9};
                w[3] = window(up, i, 1, 3, 1);
            } else {
                w[2].shift = 4;
                w[1].shift = 7;
                w[0] = (Window){w[0].now << 1 | w[0].next >> 63, w[0].next << 1, 2, 10};
                w[3] = (Window){up[i], up[i + 1], 2, 1};
                if (above) hole[0] = span(&b, x + at->x[0], y + at->y[0]);
                hole[1] = span(&ref, x - dx + at->x[1], ry + at->y[1]);
            }
            p.ink = any | dilated(w + 3) | hole[0] | hole[1];
            p.given = ltp ? ones | ~any : 0;
            p.values = ones;
            uint64_t value;
            if (left < 64) p.given |= ~UINT64_C(0) >> left;
            if (!~p.given) {
                value = ones >> (64 - left);
                recent = (unsigned)value & 1;
                past = left < 64 ? past << left | value : value;
                ++cost;
            } else {
                if (p.ink || recent || p.own) {
                    if (t) collect(p.part, w, 4, 0, NULL, NULL, 0);
                    else collect(p.part, w, 4, 0, hole, place, 2);
                    cost += left;
                } else {
                    memset(p.part, 0, sizeof p.part);
                    cost += 2;
                }
                if (ltp || p.own) value = some_pixels(r, cx, &p, left, &recent, 1, &past);
                else value = pixels(r, cx, &p, left, &recent, 1);
            }
            dst[i] = value << (64 - left);
        }
        spend(r->d, (uint64_t)cost);
        if (rows) *rows = y + 1;
    }
}

typedef struct {
    Segment **v;
    int n;
} Refs;

// 6.2.6. T.6 modified modified READ. Terminating and makeup words in
// run-length order, followed by the makeup codes shared by both colours.
static const char *const runs[2][91] = {
    {"00110101",  "000111",    "0111",      "1000",      "1011",      "1100",      "1110",      "1111",
     "10011",     "10100",     "00111",     "01000",     "001000",    "000011",    "110100",    "110101",
     "101010",    "101011",    "0100111",   "0001100",   "0001000",   "0010111",   "0000011",   "0000100",
     "0101000",   "0101011",   "0010011",   "0100100",   "0011000",   "00000010",  "00000011",  "00011010",
     "00011011",  "00010010",  "00010011",  "00010100",  "00010101",  "00010110",  "00010111",  "00101000",
     "00101001",  "00101010",  "00101011",  "00101100",  "00101101",  "00000100",  "00000101",  "00001010",
     "00001011",  "01010010",  "01010011",  "01010100",  "01010101",  "00100100",  "00100101",  "01011000",
     "01011001",  "01011010",  "01011011",  "01001010",  "01001011",  "00110010",  "00110011",  "00110100",
     "11011",     "10010",     "010111",    "0110111",   "00110110",  "00110111",  "01100100",  "01100101",
     "01101000",  "01100111",  "011001100", "011001101", "011010010", "011010011", "011010100", "011010101",
     "011010110", "011010111", "011011000", "011011001", "011011010", "011011011", "010011000", "010011001",
     "010011010", "011000",    "010011011"},
    {"0000110111",
     "010",
     "11",
     "10",
     "011",
     "0011",
     "0010",
     "00011",
     "000101",
     "000100",
     "0000100",
     "0000101",
     "0000111",
     "00000100",
     "00000111",
     "000011000",
     "0000010111",
     "0000011000",
     "0000001000",
     "00001100111",
     "00001101000",
     "00001101100",
     "00000110111",
     "00000101000",
     "00000010111",
     "00000011000",
     "000011001010",
     "000011001011",
     "000011001100",
     "000011001101",
     "000001101000",
     "000001101001",
     "000001101010",
     "000001101011",
     "000011010010",
     "000011010011",
     "000011010100",
     "000011010101",
     "000011010110",
     "000011010111",
     "000001101100",
     "000001101101",
     "000011011010",
     "000011011011",
     "000001010100",
     "000001010101",
     "000001010110",
     "000001010111",
     "000001100100",
     "000001100101",
     "000001010010",
     "000001010011",
     "000000100100",
     "000000110111",
     "000000111000",
     "000000100111",
     "000000101000",
     "000001011000",
     "000001011001",
     "000000101011",
     "000000101100",
     "000001011010",
     "000001100110",
     "000001100111",
     "0000001111",
     "000011001000",
     "000011001001",
     "000001011011",
     "000000110011",
     "000000110100",
     "000000110101",
     "0000001101100",
     "0000001101101",
     "0000001001010",
     "0000001001011",
     "0000001001100",
     "0000001001101",
     "0000001110010",
     "0000001110011",
     "0000001110100",
     "0000001110101",
     "0000001110110",
     "0000001110111",
     "0000001010010",
     "0000001010011",
     "0000001010100",
     "0000001010101",
     "0000001011010",
     "0000001011011",
     "0000001100100",
     "0000001100101"}};
static const char *const long_runs[] = {"00000001000",  "00000001100",  "00000001101",  "000000010010", "000000010011",
                                        "000000010100", "000000010101", "000000010110", "000000010111", "000000011100",
                                        "000000011101", "000000011110", "000000011111"};

static void init_runs(Decoder *d)
{
    d->fax = array(d, 16384, uint16_t);
    for (int c = 0; c < 2; ++c)
        for (int i = 0; i < 104; ++i) {
            const char *p = i < 91 ? runs[c][i] : long_runs[i - 91];
            int code = 0, n = 0;
            while (*p) {
                code = code * 2 + (*p++ - '0');
                ++n;
            }
            int value = i < 64 ? i : 64 * (i - 63);
            for (int k = code << (13 - n); k < (code + 1) << (13 - n); ++k)
                d->fax[8192 * c + k] = (uint16_t)(value * 16 + n);
        }
}

// Makeup codes, then a terminating one. A run ends at the end of the row.
static int fax_run(Input *s, int color, int remaining)
{
    for (int sum = 0;;) {
        unsigned code = s->d->fax[(unsigned)color << 13 | peek(s) >> 19];
        check(s->d, code);
        skip_bits(s, code & 15);
        sum += (int)(code >> 4);
        if (sum > remaining) sum = remaining;
        if (code < 1024) return sum;
    }
}

static void black_run(uint64_t *p, int x, int end)
{
    if (x >= end) return;
    int i = x >> 6, last = (end - 1) >> 6;
    uint64_t mask = ~UINT64_C(0) >> (x & 63);
    for (; i < last; ++i) {
        p[i] |= mask;
        mask = ~UINT64_C(0);
    }
    p[i] |= mask & ~UINT64_C(0) << (63 - ((end - 1) & 63));
}

static bool end_of_block(const Input *s) { return peek(s) >> 8 == 0x1001; }

// Where the colour changes in the last row, plus sentinels, and room for those of the next.
typedef struct {
    int *prev, *curr, count;
} Changes;

static Changes no_changes(Decoder *d, int width)
{
    if (!d->fax) init_runs(d);
    return (Changes){scrap(d, (size_t)width + 4, int), scrap(d, (size_t)width + 4, int), 0};
}

// The next rows of a region, counted in *rows.
static void mmr_rows(Input *s, Changes *c, Bitmap b, bool aligned, int *rows)
{
    Decoder *d = s->d;
    for (int y = 0; y < b.h; ++y) {
        if (aligned) align_byte(s);
        if (end_of_block(s)) return;  // fewer rows than promised
        // Advancing 'first' past columns already coded avoids rescanning long runs on the line above.
        int *prev = c->prev, *curr = c->curr;
        int x = 0, first = 0, n = 0, color = 0, codes = 0;
        uint64_t *p = row(b, y);
        prev[c->count] = prev[c->count + 1] = prev[c->count + 2] = b.w;
        do {
            if (n || x)
                while (prev[first] <= x) ++first;
            int k = first + ((first ^ color) & 1);
            int b1 = prev[k], b2 = prev[k + 1], next = b1;
            uint32_t v = peek(s);
            ++codes;
            if (v >> 31) skip_bits(s, 1);
            else if (v >> 30) {
                next += v >> 29 & 1 ? 1 : -1;
                skip_bits(s, 3);
            } else if (v >> 29) {
                skip_bits(s, 3);
                int a1 = x + fax_run(s, color, b.w - x);
                int a2 = a1 + fax_run(s, !color, b.w - a1);
                if (a2 == x) continue;  // nothing, but it took some bits
                if (color) black_run(p, x, a1);
                else black_run(p, a1, a2);
                // Two changes at the same place cancel each other.
                if (a1 == x && n && curr[n - 1] == x) --n;
                else if (a1 != a2) curr[n++] = a1;
                if (a1 != a2) curr[n++] = a2;
                x = a2;
                continue;
            } else if (v >> 28) {
                skip_bits(s, 4);
                if (color) black_run(p, x, b2);
                x = b2;
                continue;
            } else if (v >> 27) {
                next += v >> 26 & 1 ? 2 : -2;
                skip_bits(s, 6);
            } else {
                check(d, v >> 26);
                next += v >> 25 & 1 ? 3 : -3;
                skip_bits(s, 7);
            }
            check(d, next >= x && next <= b.w && (next > x || (!x && !n)));
            if (color) black_run(p, x, next);
            curr[n++] = next;
            x = next;
            color ^= 1;
        } while (x < b.w);
        c->count = n;
        c->prev = curr;
        c->curr = prev;
        spend(d, (uint64_t)codes * 4 + 4);
        ++*rows;
    }
}

static void mmr(Input *s, Bitmap b, int *rows)
{
    int count = 0;
    if (!b.p) return;
    Changes c = no_changes(s->d, b.w);
    mmr_rows(s, &c, b, false, rows ? rows : &count);
    if (end_of_block(s)) skip_bits(s, 24);
    align_byte(s);
}

// 6.7. Pattern dictionary. The patterns are parts of one wide bitmap.
static void patterns(Input *s, Segment *seg)
{
    Decoder *d = s->d;
    unsigned flags = get8(s);
    int t = (flags >> 1) & 3;
    int w = (int)get8(s), h = (int)get8(s);
    uint32_t max = get32(s);
    check(d, w && h && max < MAX_SYMBOLS);
    int count = (int)max + 1;
    Bitmap b = bitmap(d, &d->kept, (int64_t)w * count, h);
    seg->symbols = array(d, count, Bitmap);
    for (int i = 0; i < count; ++i) seg->symbols[i] = slice(b, i * w, w);
    seg->count = count;
    if (flags & 1) mmr(s, b, NULL);
    else {
        Arithmetic r = arithmetic(s);
        Template at = nominal[t];
        at.x[0] = -w;
        at.y[0] = 0;
        generic(&r, contexts(d, &d->scrap, gb_size[t]), b, &at, false, NULL, NULL);
    }
}

// Eight pixels as eight bytes of 0 or 1, the leftmost one lowest.
static inline uint64_t spread(unsigned v)
{
    uint64_t k = ((uint64_t)v * UINT64_C(0x8040201008040201) >> 7) & UINT64_C(0x0101010101010101);
    return k;
}

typedef struct {
    Input *s;
    Bitmap *planes, mask;
    int depth, done, t;
    bool mmr, skip;
} Gray;

// Annex C. The planes share the arithmetic coder and its statistics. Where
// the data break off, the planes that are complete still tell the shade.
static void gray_planes(Gray *g)
{
    Decoder *d = g->s->d;
    if (g->mmr)
        for (; g->done < g->depth; ++g->done) mmr(g->s, g->planes[g->done], NULL);
    else if (g->depth) {
        Arithmetic r = arithmetic(g->s);
        State *cx = contexts(d, &d->scrap, gb_size[g->t]);
        for (; g->done < g->depth; ++g->done)
            generic(&r, cx, g->planes[g->done], &nominal[g->t], false, g->skip ? &g->mask : NULL, NULL);
    }
}

static void try_planes(Gray *g)
{
    Decoder *d = g->s->d;
    jmp_buf here, *outside = d->error;
    d->error = &here;
    if (!setjmp(here)) gray_planes(g);
    d->error = outside;
}

// 6.6. All patterns have the same size. Those that fit into a word and lie
// inside of the region as a whole take the short way.
static void halftone(Input *s, Bitmap b, Refs refs)
{
    Decoder *d = s->d;
    Segment *dict = NULL;
    for (int i = 0; i < refs.n && !dict; ++i)
        if (refs.v[i]->type == 16 && refs.v[i]->count) dict = refs.v[i];
    check(d, dict);
    unsigned flags = get8(s);
    int op = (flags >> 4) & 7;
    uint32_t w = get32(s), h = get32(s);
    int64_t gx = (int32_t)get32(s), gy = (int32_t)get32(s);
    int64_t rx = get16(s), ry = get16(s);
    int pw = dict->symbols[0].w, ph = dict->symbols[0].h, depth = logbits((unsigned)dict->count);
    check(d, w <= MAX_SIDE && h <= MAX_SIDE);
    Gray *g = scrap(d, 1, Gray);
    *g = (Gray){.s = s, .depth = depth, .t = (flags >> 1) & 3, .mmr = flags & 1, .skip = flags & 8};
    g->planes = scrap(d, depth, Bitmap);
    for (int i = 0; i < depth; ++i) g->planes[i] = bitmap(d, &d->scrap, w, h);
    if (g->skip) {
        g->mask = bitmap(d, &d->scrap, w, h);
        spend(d, (uint64_t)w * h);
        for (unsigned m = 0; m < h; ++m)
            for (unsigned n = 0; n < w; ++n) {
                int64_t x = (gx + m * ry + n * rx) >> 8, y = (gy + m * rx - n * ry) >> 8;
                if (x + pw <= 0 || x >= b.w || y + ph <= 0 || y >= b.h)
                    row(g->mask, (int)m)[n >> 6] |= UINT64_C(1) << (63 - (n & 63));
            }
    }
    try_planes(g);
    check(d, !depth || (g->done && !d->stop));
    if (flags & 128 && b.p) memset(b.p, 255, (size_t)b.stride * (size_t)b.h * sizeof *b.p);
    d->region.rows = b.h;

    uint64_t *cut = NULL;
    Byte *blank = scrap(d, dict->count, Byte);
    if (pw <= 64 && (uint64_t)dict->count * (unsigned)ph <= 1u << 20) {
        cut = scrap(d, (size_t)dict->count * (size_t)ph, uint64_t);
        for (int i = 0; i < dict->count; ++i) {
            uint64_t any = 0;
            for (int j = 0; j < ph; ++j) any |= cut[i * ph + j] = span(&dict->symbols[i], 0, j);
            blank[i] = !any && (op == 0 || op == 2);
        }
    }
    uint64_t gate = pw < 64 ? ~(~UINT64_C(0) >> pw) : ~UINT64_C(0);
    uint32_t *shade = scrap(d, (size_t)w + 8, uint32_t);
    for (unsigned m = 0; m < h; ++m) {
        // Gray code: each bit is the difference to the one above it.
        memset(shade, 0, ((size_t)w + 8) * sizeof *shade);
        for (unsigned n = 0; n < w; n += 8) {
            uint64_t bit = 0, lo = 0, hi = 0;
            for (int k = 0; k < g->done; ++k) {
                bit ^= spread((unsigned)(row(g->planes[k], (int)m)[n >> 6] >> (56 - (n & 56))) & 255);
                if (k >= 8) hi = hi << 1 | (lo >> 7 & UINT64_C(0x0101010101010101));
                lo = (lo & UINT64_C(0x7f7f7f7f7f7f7f7f)) << 1 | bit;
            }
            for (int j = 0; j < 8; ++j)
                shade[n + (unsigned)j] = (unsigned)(lo >> 8 * j & 255) | (unsigned)(hi >> 8 * j & 255) << 8;
            if (g->done > 16)
                for (unsigned j = n; j < n + 8 && j < w; ++j) {
                    unsigned v = 0;
                    for (int k = 0; k < g->done; ++k)
                        v = v << 1 | ((v ^ (unsigned)(row(g->planes[k], (int)m)[j >> 6] >> (63 - (j & 63)))) & 1);
                    shade[j] = v;
                }
        }
        spend(d, (uint64_t)w * ((unsigned)ph * ((unsigned)pw / 64 + 1) + 1));
        for (unsigned n = 0; n < w; ++n) {
            unsigned id = shade[n] << (depth - g->done);
            if (g->done < depth) id |= 1u << (depth - g->done) >> 1;
            if (id >= (unsigned)dict->count) id = (unsigned)dict->count - 1;
            if (blank[id]) continue;
            int64_t x = (gx + m * ry + n * rx) >> 8, y = (gy + m * rx - n * ry) >> 8;
            if (!cut || x < 0 || y < 0 || x + pw > b.w || y + ph > b.h) {
                compose(b, dict->symbols[id], x, y, op);
                continue;
            }
            uint64_t *q = row(b, (int)y) + (x >> 6);
            unsigned k = (unsigned)x & 63;
            const uint64_t *p = cut + id * (size_t)ph;
            uint64_t m0 = gate >> k, m1 = gate << 1 << (63 - k);
            for (int j = 0; j < ph; ++j, q += b.stride) {
                uint64_t a0 = p[j] >> k, a1 = p[j] << 1 << (63 - k);
                switch (op) {
                case 0:
                    q[0] |= a0;
                    q[1] |= a1;
                    break;
                case 1:
                    q[0] &= a0 | ~m0;
                    q[1] &= a1 | ~m1;
                    break;
                case 2:
                    q[0] ^= a0;
                    q[1] ^= a1;
                    break;
                case 3:
                    q[0] ^= ~a0 & m0;
                    q[1] ^= ~a1 & m1;
                    break;
                default:
                    q[0] = (q[0] & ~m0) | a0;
                    q[1] = (q[1] & ~m1) | a1;
                    break;
                }
            }
        }
    }
}

// Annex B. Each line gives PREFLEN, RANGELEN and RANGELOW. Negative
// RANGELEN means the lower escape subtracts its unsigned suffix.
typedef struct {
    int length, extra;
    int64_t low;
} Line;

static const Line standard[16][24] = {
    [1] = {{1, 4, 0}, {2, 8, 16}, {3, 16, 272}, {3, 32, 65808}},
    [2] = {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 3, 3}, {5, 6, 11}, {6, 32, 75}, {6, 0, OOB}},
    [3] = {{8, 8, -256},
           {1, 0, 0},
           {2, 0, 1},
           {3, 0, 2},
           {4, 3, 3},
           {5, 6, 11},
           {8, -32, -257},
           {7, 32, 75},
           {6, 0, OOB}},
    [4] = {{1, 0, 1}, {2, 0, 2}, {3, 0, 3}, {4, 3, 4}, {5, 6, 12}, {5, 32, 76}},
    [5] = {{7, 8, -255}, {1, 0, 1}, {2, 0, 2}, {3, 0, 3}, {4, 3, 4}, {5, 6, 12}, {7, -32, -256}, {6, 32, 76}},
    [6] = {{5, 10, -2048},
           {4, 9, -1024},
           {4, 8, -512},
           {4, 7, -256},
           {5, 6, -128},
           {5, 5, -64},
           {4, 5, -32},
           {2, 7, 0},
           {3, 7, 128},
           {3, 8, 256},
           {4, 9, 512},
           {4, 10, 1024},
           {6, -32, -2049},
           {6, 32, 2048}},
    [7] = {{4, 9, -1024},
           {3, 8, -512},
           {4, 7, -256},
           {5, 6, -128},
           {5, 5, -64},
           {4, 5, -32},
           {4, 5, 0},
           {5, 5, 32},
           {5, 6, 64},
           {4, 7, 128},
           {3, 8, 256},
           {3, 9, 512},
           {3, 10, 1024},
           {5, -32, -1025},
           {5, 32, 2048}},
    [8] = {{8, 3, -15}, {9, 1, -7},  {8, 1, -5},  {9, 0, -3},   {7, 0, -2},    {4, 0, -1},    {2, 1, 0},
           {5, 0, 2},   {6, 0, 3},   {3, 4, 4},   {6, 1, 20},   {4, 4, 22},    {4, 5, 38},    {5, 6, 70},
           {5, 7, 134}, {6, 7, 262}, {7, 8, 390}, {6, 10, 646}, {9, -32, -16}, {9, 32, 1670}, {2, 0, OOB}},
    [9] = {{8, 4, -31}, {9, 2, -15}, {8, 2, -11},   {9, 1, -7},    {7, 1, -5},    {4, 1, -3}, {3, 1, -1},  {3, 1, 1},
           {5, 1, 3},   {6, 1, 5},   {3, 5, 7},     {6, 2, 39},    {4, 5, 43},    {4, 6, 75}, {5, 7, 139}, {5, 8, 267},
           {6, 8, 523}, {7, 9, 779}, {6, 11, 1291}, {9, -32, -32}, {9, 32, 3339}, {2, 0, OOB}},
    [10] = {{7, 4, -21}, {8, 0, -5},  {7, 0, -4},    {5, 0, -3},    {2, 2, -2},    {5, 0, 2},     {6, 0, 3},
            {7, 0, 4},   {8, 0, 5},   {2, 6, 6},     {5, 5, 70},    {6, 5, 102},   {6, 6, 134},   {6, 7, 198},
            {6, 8, 326}, {6, 9, 582}, {6, 10, 1094}, {7, 11, 2118}, {8, -32, -22}, {8, 32, 4166}, {2, 0, OOB}},
    [11] = {{1, 0, 1},
            {2, 1, 2},
            {4, 0, 4},
            {4, 1, 5},
            {5, 1, 7},
            {5, 2, 9},
            {6, 2, 13},
            {7, 2, 17},
            {7, 3, 21},
            {7, 4, 29},
            {7, 5, 45},
            {7, 6, 77},
            {7, 32, 141}},
    [12] = {{1, 0, 1},
            {2, 0, 2},
            {3, 1, 3},
            {5, 0, 5},
            {5, 1, 6},
            {6, 1, 8},
            {7, 0, 10},
            {7, 1, 11},
            {7, 2, 13},
            {7, 3, 17},
            {7, 4, 25},
            {8, 5, 41},
            {8, 32, 73}},
    [13] = {{1, 0, 1},
            {3, 0, 2},
            {4, 0, 3},
            {5, 0, 4},
            {4, 1, 5},
            {3, 3, 7},
            {6, 1, 15},
            {6, 2, 17},
            {6, 3, 21},
            {6, 4, 29},
            {6, 5, 45},
            {7, 6, 77},
            {7, 32, 141}},
    [14] = {{3, 0, -2}, {3, 0, -1}, {1, 0, 0}, {3, 0, 1}, {3, 0, 2}},
    [15] = {{7, 4, -24},
            {6, 2, -8},
            {5, 1, -4},
            {4, 0, -2},
            {3, 0, -1},
            {1, 0, 0},
            {3, 0, 1},
            {4, 0, 2},
            {5, 1, 3},
            {6, 2, 5},
            {7, 4, 9},
            {7, -32, -25},
            {7, 32, 25}}};

struct Table {
    uint64_t first[33];
    int count[33], offset[33], max;
    Line *lines;
};

// B.3. Codes of a given length occur in input order. Empty levels and
// incomplete codes are permitted, but the prefix space cannot overflow.
static Table *make_table(Decoder *d, Store *store, const Line *in, int n)
{
    Table *t = room(d, store, 1, sizeof *t);
    for (int i = 0; i < n; ++i) {
        int k = in[i].length;
        check(d, (unsigned)k <= 32);
        if (k) ++t->count[k];
        if (k > t->max) t->max = k;
    }
    int total = 0, pos[33];
    for (int k = 1; k <= t->max; ++k) {
        t->first[k] = (t->first[k - 1] + (unsigned)t->count[k - 1]) * 2;
        check(d, t->first[k] + (unsigned)t->count[k] <= (UINT64_C(1) << k));
        t->offset[k] = pos[k] = total;
        total += t->count[k];
    }
    t->lines = room(d, store, total, sizeof(Line));
    for (int i = 0; i < n; ++i)
        if (in[i].length) t->lines[pos[in[i].length]++] = in[i];
    return t;
}

static int64_t huffman(Input *s, const Table *t)
{
    uint32_t code = peek(s);
    for (int k = 1; k <= t->max; ++k) {
        uint64_t off = (uint64_t)(code >> (32 - k)) - t->first[k];
        if (off < (unsigned)t->count[k]) {
            Line line = t->lines[t->offset[k] + (int)off];
            skip_bits(s, (unsigned)k);
            if (line.extra < 0) return line.low - bits(s, 32);
            return line.low + bits(s, (unsigned)line.extra);
        }
    }
    fail(s->d);
}

static Table *predefined(Decoder *d, int index)
{
    if (!d->tables[index]) d->tables[index] = make_table(d, &d->kept, standard[index], 24);
    return d->tables[index];
}

// 7.4.13. The length of the data bounds the number of lines, even if the
// range would take billions of them.
static Table *custom_table(Input *s)
{
    Decoder *d = s->d;
    unsigned flags = get8(s), plen = ((flags >> 1) & 7) + 1, rlen = ((flags >> 4) & 7) + 1;
    int64_t low = (int32_t)get32(s), high = (int32_t)get32(s);
    size_t cap = s->left * 8 / (plen + rlen);
    if (cap > 65536) cap = 65536;
    Line *lines = scrap(d, cap + 3, Line);
    size_t n = 0;
    for (int64_t base = low; base < high;) {
        int p = (int)bits(s, plen), r = (int)bits(s, rlen);
        check(d, r <= 32 && n < cap);
        lines[n++] = (Line){p, r, base};
        base += INT64_C(1) << r;
    }
    lines[n++] = (Line){(int)bits(s, plen), -32, low - 1};
    lines[n++] = (Line){(int)bits(s, plen), 32, high};
    if (flags & 1) lines[n++] = (Line){(int)bits(s, plen), 0, OOB};
    return make_table(d, &d->kept, lines, (int)n);
}

// Tables of the file are used in the order in which they are referred to.
static Table *select_table(Decoder *d, Refs *refs, int choice, int base, int count)
{
    if (choice < count) return predefined(d, base + choice);
    check(d, choice == 3);
    while (refs->n) {
        Segment *seg = *refs->v++;
        --refs->n;
        if (seg->type == 53) {
            check(d, seg->table);
            return seg->table;
        }
    }
    fail(d);
}

// 7.4.3.1.7. Two nested Huffman tables. Run codes 32 to 34 expand
// lengths in symbol ID order, including zero lengths for unused symbols.
static Table *symbol_codes(Input *s, int count)
{
    Decoder *d = s->d;
    Line runs_table[35];
    for (int i = 0; i < 35; ++i) runs_table[i] = (Line){(int)bits(s, 4), 0, i};
    Table *codes = make_table(d, &d->scrap, runs_table, 35);
    Line *ids = scrap(d, count, Line);
    for (int i = 0; i < count;) {
        int v = (int)huffman(s, codes), repeat = 1;
        if (v == 32) {
            check(d, i);
            repeat = 3 + (int)bits(s, 2);
            v = ids[i - 1].length;
        } else if (v >= 33) {
            repeat = v == 33 ? 3 + (int)bits(s, 3) : 11 + (int)bits(s, 7);
            v = 0;
        }
        if (repeat > count - i) repeat = count - i;
        while (repeat--) {
            ids[i] = (Line){v, 0, i};
            ++i;
        }
    }
    align_byte(s);
    return make_table(d, &d->scrap, ids, count);
}

// The integer decoders are independent adaptive trees. For Huffman data
// the same fields select a table instead. IAID has a tree of its own.
enum { DH, DW, EX, AGGINST, DT, FS, DS, IT, RI, RDW, RDH, RDX, RDY, RSIZE, BMSIZE, FIELDS };
typedef struct {
    Input *s;
    Arithmetic ar;
    bool huff;
    Integer ia[FIELDS];
    Table *ht[FIELDS], *ids;
    int id_bits;
    State *iaid, *gr;
    Bitmap *symbols;
    int available;
    Template at;
    Store *store;  // for refined symbols
} Coding;

static void fresh_numbers(Coding *c)
{
    if (!c->huff)
        for (int i = 0; i < FIELDS; ++i)
            for (int k = 0; k < 512; ++k) c->ia[i][k] = QE0;
}

static int64_t number(Coding *c, int field)
{
    int64_t v = c->huff ? huffman(c->s, c->ht[field]) : integer(&c->ar, c->ia[field]);
    check(c->s->d, v != OOB || field == DS || field == DW);
    return v;
}

static Bitmap symbol(Coding *c)
{
    int64_t id;
    if (c->huff) id = c->ids ? huffman(c->s, c->ids) : bits(c->s, (unsigned)c->id_bits);
    else {
        unsigned prev = 1;
        for (int i = 0; i < c->id_bits; ++i) prev = 2 * prev + decision(&c->ar, c->iaid + prev);
        id = prev - (1u << c->id_bits);
    }
    check(c->s->d, id >= 0 && id < c->available);
    return c->symbols[id];
}

static void import(Coding *c, Refs refs, unsigned fresh)
{
    Decoder *d = c->s->d;
    unsigned n = 0;
    check(d, fresh <= MAX_SYMBOLS);
    for (int i = 0; i < refs.n; ++i) {
        Segment *seg = refs.v[i];
        if (seg->type != 0) continue;
        check(d, (unsigned)seg->count <= MAX_SYMBOLS - n);
        n += (unsigned)seg->count;
    }
    check(d, n + fresh <= MAX_SYMBOLS);
    c->available = (int)n;
    c->id_bits = logbits(n + fresh);
    if (!c->huff) c->iaid = contexts(d, &d->scrap, (size_t)1 << c->id_bits);
    else if (!c->id_bits) c->id_bits = 1;
    c->symbols = scrap(d, n + fresh, Bitmap);
    int offset = 0;
    for (int i = 0; i < refs.n; ++i) {
        Segment *seg = refs.v[i];
        if (seg->type == 0 && seg->count) {
            memcpy(c->symbols + offset, seg->symbols, (size_t)seg->count * sizeof(Bitmap));
            offset += seg->count;
        }
    }
}

static void refinement_data(Coding *c, Bitmap dst, Bitmap src, int64_t dx, int64_t dy)
{
    if (!c->huff) refine(&c->ar, c->gr, dst, src, dx, dy, &c->at, false, NULL);
    else {
        Input *s = c->s;
        int64_t size = number(c, RSIZE);
        align_byte(s);
        check(s->d, size >= 0);
        bool cut = (uint64_t)size > s->left;
        size_t n = cut ? s->left : (size_t)size;
        Input sub = {s->d, read_bytes(s, n), n, 0, cut};
        Arithmetic r = arithmetic(&sub);
        refine(&r, c->gr, dst, src, dx, dy, &c->at, false, NULL);
    }
}

static Bitmap instance(Coding *c, bool refinement)
{
    Bitmap b = symbol(c);
    if (!refinement) return b;
    int64_t ri = c->huff ? bits(c->s, 1) : number(c, RI);
    if (!ri) return b;
    int64_t dw = number(c, RDW), dh = number(c, RDH);
    int64_t dx = number(c, RDX), dy = number(c, RDY);
    Bitmap result = bitmap(c->s->d, c->store, b.w + dw, b.h + dh);
    refinement_data(c, result, b, (dw >> 1) + dx, (dh >> 1) + dy);
    return result;
}

// 6.4.5. CURS denotes the leading edge before placing a symbol and
// the trailing edge afterward. The two S-axis corner adjustments thus
// cancel. Only the T-axis adjustment depends on the reference corner.
static void text_bitmap(Coding *c, Bitmap dst, unsigned flags, uint32_t instances, int *rows)
{
    Decoder *d = c->s->d;
    int logstrip = (flags >> 2) & 3, strip = 1 << logstrip;
    int corner = (flags >> 4) & 3, op = (flags >> 7) & 3;
    int delta = (flags >> 10) & 31;
    if (delta >= 16) delta -= 32;
    bool transposed = flags & 64;
    if (flags & 512 && dst.p) memset(dst.p, 255, (size_t)dst.stride * (size_t)dst.h * sizeof *dst.p);
    int64_t stript = -number(c, DT) * strip, firsts = 0;
    while (instances) {
        stript += number(c, DT) * strip;
        firsts += number(c, FS);
        int64_t curs = firsts;
        for (;;) {
            int64_t it = !logstrip ? 0 : c->huff ? (int64_t)bits(c->s, (unsigned)logstrip) : number(c, IT);
            int64_t t = stript + it;
            Bitmap b = instance(c, flags & 2);
            int64_t x = transposed ? t - ((corner & 2) ? b.w - 1 : 0) : curs;
            int64_t y = transposed ? curs : t - ((corner & 1) ? 0 : b.h - 1);
            spend(d, 32 + (uint64_t)(b.p ? area(b) : 0));
            compose(dst, b, x, y, op);
            if (rows) *rows = dst.h;
            --instances;
            int64_t ds = number(c, DS);
            if (ds == OOB) break;
            if (!instances) return;  // more than promised: enough
            curs += (transposed ? b.h : b.w) - 1 + delta + ds;
        }
    }
}

static void text_tables(Coding *c, Refs refs, unsigned flags, bool aggregate)
{
    Decoder *d = c->s->d;
    c->ht[FS] = select_table(d, &refs, flags & 3, 6, 2);
    c->ht[DS] = select_table(d, &refs, (flags >> 2) & 3, 8, 3);
    c->ht[DT] = select_table(d, &refs, (flags >> 4) & 3, 11, 3);
    for (int i = 0; i < 4; ++i)
        c->ht[RDW + i] = select_table(d, &refs, aggregate ? 1 : (flags >> (6 + 2 * i)) & 3, 14, 2);
    c->ht[RSIZE] = select_table(d, &refs, flags & 16384 ? 3 : 0, 1, 1);
}

static void text_region(Input *s, Bitmap b, Refs refs)
{
    Decoder *d = s->d;
    unsigned flags = get16(s);
    Coding *c = scrap(d, 1, Coding);
    *c = (Coding){.s = s, .huff = flags & 1, .store = &d->scrap};
    fresh_numbers(c);
    if (c->huff) text_tables(c, refs, get16(s), false);
    if (flags & 2) {
        int t = (int)(flags >> 15);
        c->at = adaptive(s, t, t ? 0 : 2);
        c->gr = contexts(d, &d->scrap, t ? 1024 : 8192);
    }
    uint32_t instances = get32(s);
    import(c, refs, 0);
    if (c->huff) c->ids = symbol_codes(s, c->available);
    else c->ar = arithmetic(s);
    text_bitmap(c, b, flags, instances, &d->region.rows);
}

// 6.5. Decode one height class at a time. Huffman-coded direct symbols
// share a collective bitmap, either packed rows or a bounded T.6 stream.
static void collective(Coding *c, int first, int width, int height)
{
    Input *s = c->s;
    Decoder *d = s->d;
    int64_t size = number(c, BMSIZE);
    align_byte(s);
    check(d, size >= 0);
    Bitmap b = bitmap(d, &d->kept, width, height);
    int x = 0;
    for (int i = first; i < c->available; ++i) {
        int w = c->symbols[i].w;
        c->symbols[i] = slice(b, x, w);
        x += w;
    }
    if (size) {
        size_t n = (uint64_t)size > s->left ? s->left : (size_t)size;
        Input sub = {d, read_bytes(s, n), n, 0, n < (uint64_t)size};
        mmr(&sub, b, NULL);
    } else if (b.p) {
        size_t bytes = ((size_t)width + 7) / 8;
        for (int y = 0; y < height; ++y) {
            const Byte *p = read_bytes(s, bytes);
            uint64_t *q = row(b, y);
            for (size_t i = 0; i < bytes; ++i) q[i >> 3] |= (uint64_t)p[i] << (56 - 8 * (i & 7));
        }
    }
}

// 6.5.10. Runs of symbols that are left out and handed on in turn.
static void export_symbols(Coding *c, Segment *seg, unsigned count)
{
    Decoder *d = c->s->d;
    check(d, count <= (unsigned)c->available);
    Bitmap *out = array(d, count, Bitmap);
    int64_t i = 0;
    unsigned n = 0;
    bool include = false;
    while (i < c->available) {
        spend(d, 8);
        int64_t run = number(c, EX);
        check(d, run >= 0 && run <= c->available - i);
        if (include && run) {
            check(d, (uint64_t)run <= count - n);
            memcpy(out + n, c->symbols + i, (size_t)run * sizeof(Bitmap));
            n += (unsigned)run;
        }
        i += run;
        include = !include;
    }
    check(d, n == count);
    seg->symbols = out;
    seg->count = (int)count;
}

static void dictionary(Input *s, Segment *seg, Refs refs)
{
    Decoder *d = s->d;
    unsigned flags = get16(s);
    Coding *c = scrap(d, 1, Coding);
    *c = (Coding){.s = s, .huff = flags & 1, .store = &d->kept};
    fresh_numbers(c);
    bool aggregate = flags & 2;
    int t = (flags >> 10) & 3, rt = (flags >> 12) & 1;
    Template at = {0};
    if (!c->huff) at = adaptive(s, t, t ? 1 : 4);
    if (aggregate) c->at = adaptive(s, rt, rt ? 0 : 2);
    unsigned exported = get32(s), fresh = get32(s);
    import(c, refs, fresh);
    int known = c->available, total = known + (int)fresh;
    check(d, exported <= (unsigned)total);
    // Until the end tells which symbols are handed on, all new ones are, or
    // whatever number at the end of the list was promised. Missing ones are empty.
    seg->symbols = array(d, exported, Bitmap);
    seg->count = (int)exported;
    if (c->huff) {
        Refs tables = refs;
        c->ht[DH] = select_table(d, &tables, (flags >> 2) & 3, 4, 2);
        c->ht[DW] = select_table(d, &tables, (flags >> 4) & 3, 2, 2);
        c->ht[BMSIZE] = select_table(d, &tables, flags & 64 ? 3 : 0, 1, 1);
        c->ht[AGGINST] = select_table(d, &tables, flags & 128 ? 3 : 0, 1, 1);
        c->ht[EX] = predefined(d, 1);
        if (aggregate) text_tables(c, (Refs){0}, 0, true);
    } else c->ar = arithmetic(s);

    int ngb = c->huff ? 0 : gb_size[t], ngr = aggregate ? (rt ? 1024 : 8192) : 0;
    Store *store = flags & 512 ? &d->kept : &d->scrap;
    State *gb = contexts(d, store, (size_t)ngb);
    c->gr = contexts(d, store, (size_t)ngr);
    if (flags & 256) {
        Segment *prior = NULL;
        for (int i = 0; i < refs.n; ++i)
            if (refs.v[i]->type == 0) prior = refs.v[i];
        check(d, prior && prior->gb_size == ngb && prior->gr_size == ngr);
        if (ngb) memcpy(gb, prior->gb, (size_t)ngb * sizeof *gb);
        if (ngr) memcpy(c->gr, prior->gr, (size_t)ngr * sizeof *gb);
    }
    if (flags & 512) {
        seg->gb = gb;
        seg->gb_size = ngb;
        seg->gr = c->gr;
        seg->gr_size = ngr;
    }
    int64_t height = 0;
    int shift = total - (int)exported;  // symbol i is number i-shift of those handed on
    for (int i = shift; i < known; ++i)
        if (i >= 0) seg->symbols[i - shift] = c->symbols[i];
    while (c->available < total) {
        int first = c->available;
        height += number(c, DH);
        check(d, height >= 0 && height <= MAX_SIDE);
        int64_t width = 0, sum = 0;
        for (;;) {
            int64_t dw = number(c, DW);
            if (dw == OOB) break;
            width += dw;
            check(d, c->available < total && width >= 0 && width <= MAX_SIDE);
            spend(d, 16);
            if (c->huff && !aggregate) {
                sum += width;
                check(d, sum <= MAX_SIDE);
                c->symbols[c->available++].w = (int)width;
                continue;
            }
            Bitmap b = bitmap(d, &d->kept, width, height);
            if (!aggregate) generic(&c->ar, gb, b, &at, false, NULL, NULL);
            else {
                int64_t count = number(c, AGGINST);
                check(d, count >= 0 && count <= UINT32_MAX);
                if (count == 1) {
                    Bitmap ref = symbol(c);
                    int64_t dx = number(c, RDX), dy = number(c, RDY);
                    refinement_data(c, b, ref, dx, dy);
                } else text_bitmap(c, b, 18, (uint32_t)count, NULL);
            }
            if (c->available >= shift) seg->symbols[c->available - shift] = b;
            c->symbols[c->available++] = b;
        }
        if (c->huff && !aggregate && c->available > first) {
            collective(c, first, (int)sum, (int)height);
            for (int i = first > shift ? first : shift; i < c->available; ++i) seg->symbols[i - shift] = c->symbols[i];
        }
        spend(d, 16);
    }
    export_symbols(c, seg, exported);
}

// 7.4.1. What a region has drawn goes to the page, or is kept for others.
static void place(Decoder *d, Region *g)
{
    Bitmap b = g->b;
    b.h = g->rows;
    if (g->direct) compose(d->page, b, g->x, g->y, g->op);
    *g = (Region){0};
}

static void start_page(Decoder *d, unsigned flags)
{
    if (flags & 4) memset(d->page.p, 255, (size_t)d->page.stride * (size_t)d->page.h * sizeof *d->page.p);
    d->started = true;
}

static void region(Input *s, Segment *seg, Refs refs, int64_t rows)
{
    Decoder *d = s->d;
    uint32_t w = get32(s), h = get32(s);
    int32_t x = (int32_t)get32(s), y = (int32_t)get32(s);
    unsigned op = get8(s) & 7;
    if (rows >= 0 && rows < h) h = (uint32_t)rows;
    bool direct = seg->type & 2;
    Bitmap b = bitmap(d, direct ? &d->scrap : &d->kept, w, h);
    if (direct && !d->started) start_page(d, 0);
    if (!direct) seg->image = b;
    d->region = (Region){.b = b, .x = x, .y = y, .op = op > 4 ? 0 : (int)op, .direct = direct};
    int *done = &d->region.rows, kind = seg->type & ~3;
    if (kind == 4) text_region(s, b, refs);
    else if (kind == 20) halftone(s, b, refs);
    else if (kind == 36) {
        unsigned flags = get8(s);
        int t = (flags >> 1) & 3;
        if (flags & 1) mmr(s, b, done);
        else {
            Template at = adaptive(s, t, t ? 1 : (flags & 16) ? 12 : 4);
            Arithmetic r = arithmetic(s);
            generic(&r, contexts(d, &d->scrap, gb_size[t]), b, &at, flags & 8, NULL, done);
        }
    } else {
        unsigned flags = get8(s);
        int t = flags & 1;
        Template at = adaptive(s, t, t ? 0 : 2);
        Segment *from = NULL;
        for (int i = 0; i < refs.n && !from; ++i)
            if ((refs.v[i]->type & ~3) && refs.v[i]->type < 44) from = refs.v[i];
        check(d, from || !refs.n);
        Arithmetic r = arithmetic(s);
        refine(&r, contexts(d, &d->scrap, t ? 1024 : 8192), b, from ? from->image : d->page, from ? 0 : -(int64_t)x,
               from ? 0 : -(int64_t)y, &at, flags & 2, done);
    }
}

static int lower_bound(Decoder *d, uint32_t id)
{
    int l = 0, h = d->count;
    while (l < h) {
        int mid = (l + h) / 2;
        if (d->index[mid]->id < id) l = mid + 1;
        else h = mid;
    }
    return l;
}

static void insert(Decoder *d, Segment *seg)
{
    int pos = lower_bound(d, seg->id);
    if (pos < d->count && d->index[pos]->id == seg->id) {
        d->index[pos] = seg;  // the page may replace what the globals have
        return;
    }
    if (d->count == d->capacity) {
        int cap = d->capacity ? 2 * d->capacity : 16;
        Segment **p = room(d, &d->local, cap, sizeof *p);
        if (d->count) memcpy(p, d->index, (size_t)d->count * sizeof *p);
        d->index = p;
        d->capacity = cap;
    }
    spend(d, (uint64_t)(d->count - pos) / 8 + 1);
    memmove(d->index + pos + 1, d->index + pos, (size_t)(d->count - pos) * sizeof *d->index);
    d->index[pos] = seg;
    ++d->count;
}

// 7.2.7. A generic region of unknown length ends with a marker followed by
// the number of its rows. Without it the region has all the rest.
static size_t unknown_size(Input src, int64_t *rows)
{
    size_t total = src.left;
    read_bytes(&src, 17);
    unsigned flags = get8(&src), marker = (flags & 1) ? 0 : 0xffac;
    size_t off = 18;
    if (marker) off += (flags & 6) ? 2 : (flags & 16) ? 24 : 8;
    read_bytes(&src, off - 18);
    for (; src.left >= 6; ++src.p, --src.left, ++off)
        if (src.p[0] * 256u + src.p[1] == marker) {
            *rows = be32(src.p + 2);
            return off + 2;
        }
    return total;
}

// 7.2. What stands before the data of a segment.
typedef struct {
    uint32_t id, length;
    unsigned flags, refs, size;  // size: bytes of a number that it refers to
    const Byte *ref;
} Head;

static Head head(Input *src)
{
    Head h;
    h.id = get32(src);
    h.flags = get8(src);
    h.refs = get8(src) >> 5;
    if (h.refs == 7) {
        const Byte *long_count = src->p - 1;
        read_bytes(src, 3);
        h.refs = be32(long_count) & 0x1fffffff;
        read_bytes(src, (h.refs + 8) / 8);
    }
    h.size = h.id <= 256 ? 1 : h.id <= 65536 ? 2 : 4;
    check(src->d, h.refs <= src->left / h.size);
    h.ref = read_bytes(src, h.refs * h.size);
    if (h.flags & 64) get32(src);
    else get8(src);
    h.length = get32(src);
    return h;
}

// A segment that needs no other can be decoded while the page is still busy with
// those before it, by a thread and a decoder of its own. The page takes it over if
// nothing went wrong and if it could have paid for the same itself.
#ifndef WORTH_AHEAD
#define WORTH_AHEAD 512  // bytes, less than 0.1 ms
#endif
enum { MOST_AHEAD = 8, ROOM_AHEAD = 16 << 20 };
struct Ahead {
    pthread_mutex_t lock;  // for as long as somebody decodes it
    bool taken, done;
    int64_t work;  // what it has got for that
    Bytes data;
    Segment seg;
    Decoder d;
};

typedef struct {
    Bytes data;
    int type;
} Found;

// Looks through the headers. If nothing keeps the page busy, it gets to the first
// segment at once.
static void look_ahead(Decoder *d, Input *src, bool busy, Found *found)
{
    for (int i = 0; src->left && d->offered < MOST_AHEAD && i < 1000; ++i) {
        const Head h = head(src);
        if (h.length > src->left) return;
        const Byte *p = read_bytes(src, h.length);
        const int type = h.flags & 63;
        const bool region = type >= 4 && type < 44 && h.length >= 18;
        if (h.length < WORTH_AHEAD && (!region || (uint64_t)be32(p) * be32(p + 4) < 1 << 20)) continue;
        // Dictionaries and generic regions in arithmetic coding, with new contexts.
        const bool alone = !h.refs && h.length >= 18 &&
                           (type == 0 ? !(p[0] & 1) && !(p[1] & 1) : (type == 38 || type == 39) && !(p[17] & 1));
        if (alone && busy) found[d->offered++] = (Found){{p, h.length}, type};
        busy = true;
    }
}

static int find_ahead(Decoder *d, Bytes data, bool busy, Found *found)
{
    jmp_buf here;
    d->error = &here;
    d->source = (Input){d, data.data, data.len, 0, false};
    if (!setjmp(here)) look_ahead(d, &d->source, busy, found);
    return d->offered;
}

static void decode_alone(Ahead *a)
{
    jmp_buf here;
    Decoder *d = &a->d;
    d->error = &here;
    d->started = true;
    if (setjmp(here)) return;
    Input s = {d, a->data.data, a->data.len, 0, false};
    if (a->seg.type) region(&s, &a->seg, (Refs){0}, -1);
    else dictionary(&s, &a->seg, (Refs){0});
    a->done = true;
}

static bool take_over(Decoder *d, Segment *seg, Bytes data)
{
    Ahead *a = d->ahead, *end = a ? a + d->offered : NULL;
    while (a != end && (a->data.data != data.data || a->data.len != data.len || a->seg.type != seg->type)) ++a;
    if (a == end) return false;
    pthread_mutex_lock(&a->lock);
    a->taken = true;
    const bool done = a->done;
    pthread_mutex_unlock(&a->lock);
    const int64_t work = a->work - a->d.work;
    const size_t used = d->kept.used + d->scrap.used + d->local.used, more = a->d.kept.used + a->d.scrap.used;
    if (!done || work > d->work || used > d->space || more > d->space - used) return false;
    d->work -= work;
    d->kept.used += a->d.kept.used;
    d->scrap.used += a->d.scrap.used;
    if (seg->type) d->region = a->d.region;
    const uint32_t id = seg->id;
    *seg = a->seg;
    seg->id = id;
    return true;
}

static void segment(Decoder *d)
{
    Input *src = &d->source;
    d->lost = true;
    Segment *seg = array(d, 1, Segment);
    const Head h = head(src);
    seg->id = h.id;
    seg->type = h.flags & 63;
    Refs refs = {scrap(d, h.refs, Segment *), 0};
    bool missing = false;
    for (unsigned j = 0; j < h.refs; ++j) {
        const Byte *p = h.ref + (size_t)j * h.size;
        uint32_t ref = h.size == 1 ? p[0] : h.size == 2 ? p[0] * 256u + p[1] : be32(p);
        int i = lower_bound(d, ref);
        if (i < d->count && d->index[i]->id == ref) refs.v[refs.n++] = d->index[i];
        else missing = true;
    }
    int64_t rows = -1;
    size_t have = h.length;
    if (h.length == UINT32_MAX && (seg->type & ~3) == 36) have = unknown_size(*src, &rows);
    bool cut = have > src->left || (h.length == UINT32_MAX && rows < 0);
    if (have > src->left) have = src->left;
    Input s = {d, read_bytes(src, have), have, 0, cut};
    if (rows >= 0) read_bytes(src, 4);
    insert(d, seg);
    d->lost = false;
    if (cut || (seg->type != 0 && seg->type != 16 && seg->type < 52)) d->shareable = false;
    const bool ready = !h.refs && !cut && take_over(d, seg, (Bytes){s.p, have});
    switch (seg->type) {
    case 16: patterns(&s, seg); break;
    case 0:
        check(d, !missing);
        if (!ready) dictionary(&s, seg, refs);
        break;
    case 53: seg->table = custom_table(&s); break;
    case 4:
    case 6:
    case 7:
    case 20:
    case 22:
    case 23:
    case 36:
    case 38:
    case 39:
    case 40:
    case 42:
    case 43:
        check(d, !missing || seg->type >= 36);
        if (!ready) region(&s, seg, refs, rows);
        else if (!d->started) start_page(d, 0);
        place(d, &d->region);
        break;
    case 48:
        // The caller has made the page, as large as the picture is.
        read_bytes(&s, 16);
        if (!d->started) start_page(d, get8(&s));
        break;
    case 49:
    case 51: d->stop = true; break;
    default: break;  // ends of stripes, profiles and extensions show nothing
    }
}

static void segments(Decoder *d, Bytes data)
{
    jmp_buf here;
    d->error = &here;
    d->source = (Input){d, data.data, data.len, 0, false};
    d->stop = false;
    while (d->source.left && !d->stop) {
        if (!setjmp(here)) segment(d);
        else {
            d->shareable = false;
            if (d->region.b.p) place(d, &d->region);
            if (d->lost) d->stop = true;
        }
        d->region = (Region){0};
        size_t used = d->kept.used + d->scrap.used + d->local.used;
        if (used > d->peak) d->peak = used;
        reset(&d->scrap.arena);
        d->scrap.used = 0;
    }
}

// Globals that every page can have as they are: dictionaries and tables that depend on
// nothing else and were decoded without damage. Those used last stay, up to so many bytes.
// Their own bytes tell them apart.
enum { MOST_GLOBALS = 32 << 20 };
typedef struct Globals {
    struct Globals *next;
    Arena arena;
    size_t used, peak, len;  // peak: with what decoding them took for a while
    int64_t work;
    uint16_t *fax;
    Table *tables[16];
    int count, capacity;
    Segment *index[];  // and behind them the bytes
} Globals;

static size_t weight(const Globals *g) { return g->used + g->len; }

static void drop_globals(void *data)
{
    for (Globals *g = data, *next; g; g = next) {
        next = g->next;
        reset(&g->arena);
        mem_free(g);
    }
}

// Takes over the segments, not the index: the page adds its own to it.
static void keep_globals(Decoder *d, Bytes src, Keepsake *keep, size_t page, int64_t work)
{
    size_t used = d->kept.used + d->local.used - page;
    if (used + src.len > MOST_GLOBALS) return;
    Globals *g = mem_new(1, sizeof *g + (size_t)d->count * sizeof *d->index + src.len);
    if (!g) return;
    *g = (Globals){.next = keep->data,
                   .arena = d->kept.arena,
                   .used = used,
                   .peak = d->peak - page,
                   .len = src.len,
                   .work = work - d->work,
                   .fax = d->fax,
                   .count = d->count,
                   .capacity = d->capacity};
    memcpy(g->tables, d->tables, sizeof g->tables);
    memcpy(g->index, d->index, (size_t)d->count * sizeof *d->index);
    memcpy(g->index + d->count, src.data, src.len);
    d->kept.arena = (Arena){0};
    *keep = (Keepsake){g, drop_globals};
    size_t sum = weight(g);
    while (g->next && (sum += weight(g->next)) <= MOST_GLOBALS) g = g->next;
    drop_globals(g->next);
    g->next = NULL;
}

static bool same_globals(const Globals *g, Bytes src)
{ return g->len == src.len && !memcmp(g->index + g->count, src.data, src.len); }

static bool kept_globals(const Keepsake *keep, Bytes src)
{
    const Globals *g = keep ? keep->data : NULL;
    while (g && !same_globals(g, src)) g = g->next;
    return g;
}

// What the page is allowed to use up must not depend on the pages before it: where memory or
// work would not have been enough to decode the globals, it has to fail in the same way.
static void shared_segments(Decoder *d, Bytes src, Keepsake *keep)
{
    size_t page = d->local.used;
    int64_t work = d->work;
    for (Globals *g = keep->data, *before = NULL; g; before = g, g = g->next) {
        if (!same_globals(g, src) || g->peak > d->space - page || g->work > work) continue;
        d->index = take(&d->local.arena, (size_t)g->capacity, sizeof *d->index);
        check(d, d->index);
        memcpy(d->index, g->index, (size_t)g->count * sizeof *d->index);
        d->count = g->count;
        d->capacity = g->capacity;
        d->fax = g->fax;
        memcpy(d->tables, g->tables, sizeof d->tables);
        d->kept.used = g->used;
        d->work -= g->work;
        if (before) {
            before->next = g->next;
            g->next = keep->data;
            keep->data = g;
        }
        return;
    }
    d->shareable = true;
    segments(d, src);
    if (d->shareable && d->count) keep_globals(d, src, keep, page, work);
}

static void decode(Decoder *d, Bytes data, Bytes globals, int width, int height, Keepsake *keep)
{
    jmp_buf here;
    d->error = &here;
    if (setjmp(here)) return;  // no room for the page, or damage without a segment around it
    d->page = bitmap(d, &d->local, width, height);
    if (keep && globals.len) shared_segments(d, globals, keep);
    else segments(d, globals);
    segments(d, data);
}

typedef struct {
    Decoder *d;
    Bytes data, globals;
    int width, height;
    Keepsake *keep;
} Page;

// The page itself, or one of the segments that it may not have come to yet.
static bool decode_part(void *arg, int part, int slot)
{
    (void)slot;
    const Page *p = arg;
    Ahead *a = p->d->ahead;
    if (!part) decode(p->d, p->data, p->globals, p->width, p->height, p->keep);
    for (int i = part ? part - 1 : 0, end = part ? part : p->d->offered; i < end; ++i) {
        if (pthread_mutex_trylock(&a[i].lock)) continue;
        if (part && !a[i].taken) decode_alone(a + i);
        a[i].taken = true;
        pthread_mutex_unlock(&a[i].lock);
    }
    return true;
}

static void side_by_side(Page *p, Pool *pool)
{
    Decoder *d = p->d;
    Found found[MOST_AHEAD];
    const int n = find_ahead(d, p->data, p->globals.len && !kept_globals(p->keep, p->globals), found);
    d->offered = 0;
    if (n) d->ahead = mem_zero((size_t)n, sizeof *d->ahead);
    for (int i = 0; d->ahead && i < n; ++i) {
        Ahead *a = d->ahead + i;
        a->data = found[i].data;
        a->seg.type = found[i].type;
        a->work = a->d.work = d->work;
        a->d.space = d->space < ROOM_AHEAD ? d->space : ROOM_AHEAD;
        if (pthread_mutex_init(&a->lock, NULL)) break;
        ++d->offered;
    }
    parallel(pool, 1 + d->offered, decode_part, p);
    for (int i = 0; i < d->offered; ++i) {
        reset(&d->ahead[i].d.scrap.arena);
        reset(&d->ahead[i].d.kept.arena);
        pthread_mutex_destroy(&d->ahead[i].lock);
    }
    mem_free(d->ahead);
}

static void close_decoder(Decoder *d)
{
    reset(&d->scrap.arena);
    reset(&d->kept.arena);
    reset(&d->local.arena);
    mem_free(d);
}

// Rows as bytes. A set bit denotes black here, and there as well if flip is 0.
static void pack_rows(Bitmap b, uint64_t flip, Byte *out)
{
    const size_t n = ((size_t)b.w + 7) / 8;
    for (int y = 0; y < b.h; ++y, out += n) {
        const uint64_t *p = row(b, y);
        size_t i = 0;
        for (; n - i >= 8; i += 8) {
            const uint64_t v = swapped(p[i >> 3] ^ flip);
            memcpy(out + i, &v, sizeof v);
        }
        for (; i < n; ++i) out[i] = (Byte)((p[i >> 3] ^ flip) >> (56 - 8 * (i & 7)));
    }
}

bool jbig2_shared(Bytes data, Bytes globals, int width, int height, Byte *out, Keepsake *keep, Pool *pool)
{
    if (width <= 0 || height <= 0 || width > 32768 || height > 32768 || (size_t)width * (size_t)height > MAX_PIXELS ||
        data.len > (16u << 20) || globals.len > (16u << 20))
        return false;
    // Hostile files can ask for any amount of work. A page of a book takes
    // one or two units per pixel.
    size_t pixels = (size_t)width * (size_t)height, len = data.len + globals.len;
    Decoder *d = mem_zero(1, sizeof *d);
    if (!d) return false;
    d->space = (64u << 20) + pixels * 4 + len * 64;
    if (d->space > (768u << 20)) d->space = 768u << 20;
    d->work = (int64_t)((32u << 20) + (pixels < (8u << 20) ? pixels * 64 : (448u << 20) + pixels * 8) + len * 64);
    if (!pool) decode(d, data, globals, width, height, keep);
    else side_by_side(&(Page){d, data, globals, width, height, keep}, pool);
    const bool ok = d->started;
    if (ok) pack_rows(d->page, ~UINT64_C(0), out);
    close_decoder(d);
    return ok;
}

// ---- Pages of any size ----
// They have nothing but generic regions as wide as the page, one below the other. The rows are given out in pieces,
// and only those stay that a template can reach.
// An encoder may leave out the ones at the end of its data. Each pixel is then what its context makes most likely, and
// once these ones have decided MOST_MADE pixels, no context changes its mind: rows that repeat go on like that.
enum { REACH = 128 };
#ifndef PIECE_ROWS
#define PIECE_ROWS(words) ((1 << 16) / (words) + 4 * REACH)
#define MOST_MADE (1 << 24)
#endif

typedef struct {
    Decoder *d;
    Bitmap b;                  // REACH rows from above, and then the next ones
    int done, height;          // of the page: rows that are given out, and all
    int64_t top, end;          // the region at work on the page
    int rows;                  // rows of b that are complete
    bool above;                // whether the REACH ones are more than white
    Input s;
    Buffer out;                // rows as bytes, so many of them
    size_t held;
    Keeper keep;
    void *ctx;
    bool ok;
} Flow;

// Looks for the next region. False behind the last one, or if there is something else, which f->ok tells.
static bool next_region(Flow *f)
{
    Decoder *d = f->d;
    Input *src = &d->source;
    while (src->left) {
        const Head h = head(src);
        const int type = h.flags & 63;
        const bool region = type == 38 || type == 39;
        int64_t rows = -1;
        size_t have = h.length;
        if (type == 49 || type == 51) return false;
        if (h.length == UINT32_MAX && region) have = unknown_size(*src, &rows);
        const bool cut = have > src->left || (h.length == UINT32_MAX && rows < 0);
        if (have > src->left) have = src->left;
        Input s = {d, read_bytes(src, have), have, 0, cut};
        if (rows >= 0) read_bytes(src, 4);
        // The page is white before, so OR, XOR and REPLACE are the same.
        f->ok = f->ok && (region || type > 43 || type < 4) && (type != 48 || (have > 16 && !(s.p[16] & 4)));
        if (!f->ok) return false;
        if (!region) continue;
        const uint32_t w = get32(&s), tall = get32(&s), x = get32(&s);
        const int64_t y = (int32_t)get32(&s);
        const unsigned op = get8(&s) & 7;
        f->ok = w == (unsigned)f->b.w && !x && y >= f->end && (!(op & 1) || op > 4);
        f->top = y;
        f->end = y + (rows >= 0 && rows < tall ? rows : tall);
        f->s = s;
        return f->ok;
    }
    return false;
}

static void pass_on(Flow *f)
{
    if (f->held) f->ok = f->ok && f->keep(f->ctx, (Bytes){f->out.data, f->held}, &f->out);
    f->held = 0;
}

// Takes the rows that are complete out of the bitmap. If the region goes on, the last ones stay above the next.
static void hand_out(Flow *f, bool goes_on)
{
    Bitmap b = f->b;
    const size_t bytes = ((size_t)b.w + 7) / 8, row_size = (size_t)b.stride * sizeof *b.p;
    const int most = b.h - REACH;
    b.p = row(b, REACH);
    b.h = f->rows - REACH;
    f->rows = REACH;
    if (b.h > 0) {
        if (f->held + (size_t)b.h * bytes > (size_t)most * bytes) pass_on(f);
        f->ok = f->ok && reserve(&f->out, (size_t)most * bytes, SIZE_MAX);
        if (f->ok) pack_rows(b, ~UINT64_C(0), f->out.data + f->held);
        f->held += (size_t)b.h * bytes;
        f->done += b.h;
    }
    if (goes_on) memmove(row(b, -REACH), row(b, b.h - REACH), REACH * row_size);
    f->above |= goes_on;
    // Damage can leave one more behind them, half done.
    memset(b.p, 0, (size_t)(b.h < most ? b.h + 1 : most) * row_size);
}

// The page down to a row where nothing is drawn.
static void leave_white(Flow *f, int64_t end)
{
    const Bitmap b = f->b;
    if (f->above) memset(b.p, 0, REACH * (size_t)b.stride * sizeof *b.p);
    f->above = false;
    while (f->ok && f->done < end && f->done < f->height) {
        const int64_t left = (end < f->height ? end : f->height) - f->done;
        f->rows = left < b.h - REACH ? REACH + (int)left : b.h;
        hand_out(f, false);
    }
}

// After how many rows the REACH ones from above repeat, or 0. The next one depends on as many of them as the template
// reaches.
static int period(Bitmap b, const Template *at)
{
    int reach = 2;
    for (int i = 0; i < at->n; ++i)
        if (reach < -at->y[i]) reach = -at->y[i];
    for (int k = 1; k + reach < REACH; ++k)
        if (!memcmp(b.p, row(b, k), (size_t)(REACH - k) * (size_t)b.stride * sizeof *b.p)) return k;
    return 0;
}

// How many contexts there are in a region with so many rows. The first ones have less above them.
static size_t contexts_of(const Template *at, bool tp, int64_t rows)
{
    const int bits = rows == 1 ? layout[at->t].shift : rows == 2 ? layout[at->t].shift2 : 0;
    return bits && !tp && !memcmp(at, &nominal[at->t], sizeof *at) ? (size_t)1 << bits : (size_t)gb_size[at->t];
}

static void region_rows(Flow *f)
{
    Decoder *d = f->d;
    Input *s = &f->s;
    const unsigned flags = get8(s), t = flags >> 1 & 3;
    const int64_t end = f->end < f->height ? f->end : f->height;
    Changes line = {0};
    Template at = {0};
    Arithmetic r = {0};
    State *cx = NULL;
    unsigned ltp = 0;
    int64_t made = 0;
    int same = 0;
    if (flags & 1) line = no_changes(d, f->b.w);
    else {
        at = adaptive(s, (int)t, t ? 1 : (flags & 16) ? 12 : 4);
        r = arithmetic(s);
        cx = contexts(d, &d->scrap, contexts_of(&at, flags & 8, f->end - f->top));
    }
    leave_white(f, f->top);
    while (f->ok && f->done < end) {
        Bitmap b = f->b;
        if (end - f->done < b.h - REACH) b.h = REACH + (int)(end - f->done);
        if (made >= MOST_MADE && !same) same = period(b, &at);
        if (flags & 1) {
            Bitmap next = b;
            next.p = row(b, REACH);
            next.h = b.h - REACH;
            mmr_rows(s, &line, next, false, &f->rows);
        } else if (same) {
            for (uint64_t *p = row(b, REACH), *stop = row(b, b.h); p < stop; ++p) *p = p[-same * b.stride];
            f->rows = b.h;
        } else {
            generic_rows(&r, cx, b, &at, flags & 8, NULL, REACH, &ltp, &f->rows);
            if (r.past) made += (int64_t)b.w * (b.h - REACH);
        }
        const bool all = f->rows == b.h;
        hand_out(f, all && f->done + b.h - REACH < end);
        if (!all) break;
    }
}

static bool open_flow(Flow *f, Bytes data, int width, int height)
{
    *f = (Flow){.d = mem_zero(1, sizeof *f->d), .b = {.w = width}, .height = height, .rows = REACH, .ok = true};
    if (!f->d) return false;
    f->d->source = (Input){f->d, data.data, data.len, 0, false};
    f->d->space = 256u << 20;
    f->d->work = INT64_C(4) << 30;
    return width > 0 && height > 0;
}

bool jbig2_flows(Bytes data, int width, int height)
{
    jmp_buf here;
    Flow f;
    volatile int regions = 0;
    bool ok = open_flow(&f, data, width, height);
    if (ok) {
        f.d->error = &here;
        if (!setjmp(here))
            while (next_region(&f)) ++regions;
        ok = f.ok && regions;
    }
    if (f.d) close_decoder(f.d);
    return ok;
}

// As in segments(), damage ends a region, not the page.
static void flow(Flow *f)
{
    jmp_buf here;
    Decoder *d = f->d;
    d->error = &here;
    if (!setjmp(here)) {
        int rows = MAX_PIXELS / f->b.w - REACH;
        if (rows > PIECE_ROWS(f->b.w / 64 + 1)) rows = PIECE_ROWS(f->b.w / 64 + 1);
        if (rows > f->height) rows = f->height;
        check(d, rows > 0);
        f->b = bitmap(d, &d->local, f->b.w, REACH + rows);
    } else f->ok = false;
    while (f->ok && !d->stop) {
        if (!setjmp(here)) {
            d->lost = true;
            if (!next_region(f)) break;
            d->lost = false;
            region_rows(f);
        } else if (d->lost) break;
        hand_out(f, false);
        reset(&d->scrap.arena);
        d->scrap.used = 0;
    }
    if (f->ok) leave_white(f, f->height);
    pass_on(f);
}

bool jbig2_give(Bytes data, int width, int height, Keeper keep, void *ctx)
{
    Flow *f = mem_new(1, sizeof *f);
    bool ok = f && open_flow(f, data, width, height);
    if (ok) {
        f->keep = keep;
        f->ctx = ctx;
        flow(f);
        ok = f->ok;
    }
    if (f && f->d) close_decoder(f->d);
    if (f) discard(&f->out);
    mem_free(f);
    return ok;
}

// The next rows of a fax. The first call makes room for them.
static bool fax_rows(Input *s, Changes *c, Bitmap *b, bool aligned, int *count)
{
    jmp_buf here;
    s->d->error = &here;
    if (setjmp(here)) return false;
    const size_t words = (size_t)b->stride * (size_t)b->h;
    if (b->p) memset(b->p, 0, words * sizeof *b->p);
    else {
        b->p = array(s->d, words, uint64_t);
        *c = no_changes(s->d, b->w);
    }
    mmr_rows(s, c, *b, aligned, count);
    return *count == b->h;
}

#ifndef FAX_PIECE
#define FAX_PIECE (4 << 20)  // bytes of the rows that are given out together
#endif
bool t6_give(Bytes data, int width, int height, bool aligned, bool black, Keeper keep, void *ctx)
{
    if (width <= 0 || height <= 0) return false;
    const size_t bytes = ((size_t)width + 7) / 8, most = FAX_PIECE / bytes + 1;
    Decoder *d = mem_zero(1, sizeof *d);
    if (!d) return false;
    // The work is bounded by the data, in which every step takes a bit.
    d->space = 768u << 20;
    d->work = INT64_MAX;
    Input s = {.d = d, .p = data.data, .left = data.len};
    Changes line = {0};
    Bitmap strip = {.w = width, .h = most < (size_t)height ? (int)most : height, .stride = (width - 1) / 64 + 1};
    Buffer out = {0};
    bool ok = true;
    for (int y = 0; ok && y < height; y += strip.h) {
        if (strip.h > height - y) strip.h = height - y;
        const size_t len = bytes * (size_t)strip.h;
        int count = 0;
        ok = fax_rows(&s, &line, &strip, aligned, &count) && reserve(&out, len, SIZE_MAX);
        if (!ok) break;
        pack_rows(strip, black ? 0 : ~UINT64_C(0), out.data);
        ok = keep(ctx, (Bytes){out.data, len}, &out);
    }
    discard(&out);
    close_decoder(d);
    return ok;
}

static bool copy_rows(void *to, Bytes rows, Buffer *memory)
{
    Byte **at = to;
    (void)memory;
    memcpy(*at, rows.data, rows.len);
    *at += rows.len;
    return true;
}

bool t6_bitmap(Bytes data, int width, int height, bool aligned, bool black, Byte *out)
{ return t6_give(data, width, height, aligned, black, copy_rows, &out); }
