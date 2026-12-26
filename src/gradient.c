// SPDX-License-Identifier: AGPL-3.0-or-later
//
// From the numbers of a shading to colours: PDF functions of every type, the
// colour spaces, and a table that holds a function of one input exactly
// enough to integrate it over a pixel. shade.c has the geometry of types 1
// to 3 and the area of clipped outlines, mesh.c types 4 to 7 and the painters.
#include "gradient.h"
#include "tint.h"
#include <string.h>

bool (*profile_table)(Bytes, int, int, float *);
struct Press *(*ink_open)(File *, Obj);
void (*ink_color)(struct Press *, const double *, double *);

typedef struct {
    File *file;
    Arena *arena;
    int budget;
} Loader;

static inline double limit(double v, double lo, double hi)
{
    return v > lo ? v < hi ? v : hi : lo;  // a NaN gives lo
}

int number_list(File *file, Obj a, double *out, int max)
{
    if (a.kind != ARRAY) return -1;
    Lexer s = elements(a);
    for (int n = 0;; ++n) {
        Obj v = object(&s);
        if (v.kind == END) return n;
        v = resolve(file, v);
        if (n == max || v.kind != NUMBER || !(fabs(v.num) < 1e30)) return -1;
        out[n] = v.num;
    }
}

// ---- Functions ----------------------------------------------------------

enum { FN_INPUTS = MAX_PARTS, FN_STACK = 128, FN_DEPTH = 8, FN_ARRAY = -1 };

typedef struct {
    uint8_t op;
    int to;
    double num;
} Step;
struct Formula {
    int type, m, n;
    double *domain, *range;  // range is NULL without /Range
    double *encode;
    int *size;  // 0: samples in each dimension
    float *table;
    int *knot, knots;          // where a long table of one input bends
    double power, *from, *to;  // 2
    int parts;                 // 3 and arrays
    const Formula **part;
    double *edge;
    Step *code;  // 4
    int steps;
};

typedef enum {
    PUSH,
    UNLESS,
    JUMP,
    F_ABS,
    F_ADD,
    F_AND,
    F_ATAN,
    F_SHIFT,
    F_CEIL,
    F_COPY,
    F_COS,
    F_CVI,
    F_CVR,
    F_DIV,
    F_DUP,
    F_EQ,
    F_EXCH,
    F_EXP,
    F_FALSE,
    F_FLOOR,
    F_GE,
    F_GT,
    F_IDIV,
    F_INDEX,
    F_LE,
    F_LN,
    F_LOG,
    F_LT,
    F_MOD,
    F_MUL,
    F_NE,
    F_NEG,
    F_NOT,
    F_OR,
    F_POP,
    F_ROLL,
    F_ROUND,
    F_SIN,
    F_SQRT,
    F_SUB,
    F_TRUE,
    F_TRUNC,
    F_XOR
} StepCode;
static const char *const words[] = {"abs",   "add",   "and", "atan", "bitshift", "ceiling", "copy",     "cos",
                                    "cvi",   "cvr",   "div", "dup",  "eq",       "exch",    "exp",      "false",
                                    "floor", "ge",    "gt",  "idiv", "index",    "le",      "ln",       "log",
                                    "lt",    "mod",   "mul", "ne",   "neg",      "not",     "or",       "pop",
                                    "roll",  "round", "sin", "sqrt", "sub",      "true",    "truncate", "xor"};

// Where a calculator changes its course. Every comparison and every rounding
// is a place where the result can jump. While probing, each number carries
// its derivative, so the input at which the operands meet is known from a
// sample at some distance, however narrow the interval between two of them.
typedef struct {
    double at, reach, *hit;
    int n, cap;
} Probe;

static void crossing(Probe *p, double gap, double slope)
{
    if (!slope || p->n == p->cap) return;
    double step = -gap / slope;
    if (fabs(step) <= p->reach) p->hit[p->n++] = p->at + step;
}

static void levels(Probe *p, double x, double slope)
{
    double low = floor(x);
    crossing(p, x - low, slope);
    crossing(p, x - low - 1, slope);
}

static int32_t whole(double v) { return v > INT32_MIN ? v < INT32_MAX ? (int32_t)v : INT32_MAX : INT32_MIN; }

static double word_value(uint32_t v) { return v <= INT32_MAX ? (double)v : (double)v - 4294967296.; }

static const double DEGREE = 3.14159265358979323846 / 180;

// One pass over the steps. Without a probe the compiler removes all of the
// derivatives. A program that breaks the rules of the stack has no result.
static inline __attribute__((always_inline)) bool calculate(const Formula *f, const double *in, double *out,
                                                            Probe *probe)
{
    double s[FN_STACK], d[FN_STACK];
    bool truth[FN_STACK];
    int n = f->m;
    for (int i = 0; i < n; ++i) {
        s[i] = limit(in[i], f->domain[2 * i], f->domain[2 * i + 1]);
        truth[i] = false;
        if (probe) d[i] = 1;
    }
#define NEED(k)                    \
    do {                           \
        if (n < (k)) return false; \
    } while (0)
#define ROOM(k)                               \
    do {                                      \
        if (n > FN_STACK - (k)) return false; \
    } while (0)
#define ONE(value, rate)                  \
    do {                                  \
        NEED(1);                          \
        double x = s[n - 1];              \
        (void)x;                          \
        if (probe) { d[n - 1] = (rate); } \
        s[n - 1] = (value);               \
    } while (0)
#define TWO(value, rate)                     \
    do {                                     \
        NEED(2);                             \
        --n;                                 \
        double x = s[n - 1], y = s[n];       \
        if (probe) {                         \
            double dx = d[n - 1], dy = d[n]; \
            (void)dx;                        \
            (void)dy;                        \
            d[n - 1] = (rate);               \
        }                                    \
        s[n - 1] = (value);                  \
    } while (0)
#define TEST(relation)                               \
    do {                                             \
        NEED(2);                                     \
        --n;                                         \
        double x = s[n - 1], y = s[n];               \
        if (probe) {                                 \
            crossing(probe, x - y, d[n - 1] - d[n]); \
            d[n - 1] = 0;                            \
        }                                            \
        s[n - 1] = x relation y;                     \
        truth[n - 1] = true;                         \
    } while (0)
#define LOGIC(sign)                                                                         \
    do {                                                                                    \
        NEED(2);                                                                            \
        --n;                                                                                \
        bool both = truth[n - 1] && truth[n];                                               \
        s[n - 1] = both ? (double)((s[n - 1] != 0) sign(s[n] != 0))                         \
                        : word_value((uint32_t)whole(s[n - 1]) sign(uint32_t) whole(s[n])); \
        truth[n - 1] = both;                                                                \
        if (probe) d[n - 1] = 0;                                                            \
    } while (0)
    for (const Step *p = f->code, *end = p + f->steps; p < end; ++p) {
        switch ((StepCode)p->op) {
        case PUSH:
            ROOM(1);
            s[n] = p->num;
            truth[n] = false;
            if (probe) d[n] = 0;
            ++n;
            break;
        case F_TRUE:
        case F_FALSE:
            ROOM(1);
            s[n] = p->op == F_TRUE;
            truth[n] = true;
            if (probe) d[n] = 0;
            ++n;
            break;
        case UNLESS:
            NEED(1);
            if (!s[--n]) p = f->code + p->to - 1;
            break;
        case JUMP: p = f->code + p->to - 1; break;
        case F_ABS:
            if (probe && n) crossing(probe, s[n - 1], d[n - 1]);
            ONE(fabs(x), x < 0 ? -d[n - 1] : d[n - 1]);
            break;
        case F_ADD: TWO(x + y, dx + dy); break;
        case F_SUB: TWO(x - y, dx - dy); break;
        case F_MUL: TWO(x * y, x * dy + y * dx); break;
        case F_DIV: TWO(x / y, (dx * y - x * dy) / (y * y)); break;
        case F_EXP: TWO(pow(x, y), y * pow(x, y - 1) * dx + (dy ? log(x) * pow(x, y) * dy : 0)); break;
        case F_ATAN:
            NEED(2);
            --n;
            {
                double x = s[n - 1], y = s[n], angle = atan2(x, y) / DEGREE;
                if (probe) {
                    // The result starts again at zero on the positive axis.
                    crossing(probe, x, d[n - 1]);
                    d[n - 1] = (d[n - 1] * y - x * d[n]) / ((x * x + y * y) * DEGREE);
                }
                s[n - 1] = angle < 0 ? angle + 360 : angle;
            }
            break;
        case F_IDIV:
        case F_MOD:
            NEED(2);
            --n;
            {
                double x = trunc(s[n - 1]), y = trunc(s[n]);
                if (!y) return false;
                s[n - 1] = p->op == F_IDIV ? trunc(x / y) : fmod(x, y);
                if (probe) d[n - 1] = 0;
            }
            break;
        case F_SHIFT:
            NEED(2);
            --n;
            {
                uint32_t x = (uint32_t)whole(s[n - 1]);
                int32_t k = whole(s[n]);
                s[n - 1] = k < -31 || k > 31 ? 0 : word_value(k < 0 ? x >> -k : x << k);
                if (probe) d[n - 1] = 0;
            }
            break;
        case F_NEG: ONE(-x, -d[n - 1]); break;
        case F_SQRT: ONE(sqrt(x), d[n - 1] / (2 * sqrt(x))); break;
        case F_SIN: ONE(sin(fmod(x, 360) * DEGREE), cos(x * DEGREE) * DEGREE * d[n - 1]); break;
        case F_COS: ONE(cos(fmod(x, 360) * DEGREE), -sin(x * DEGREE) * DEGREE * d[n - 1]); break;
        case F_LN: ONE(log(x), d[n - 1] / x); break;
        case F_LOG: ONE(log10(x), d[n - 1] / (x * 2.302585092994046)); break;
        case F_CVR: NEED(1); break;
        case F_FLOOR:
        case F_CEIL:
        case F_TRUNC:
        case F_CVI:
        case F_ROUND:
            NEED(1);
            {
                double x = s[n - 1];
                if (probe) {
                    levels(probe, p->op == F_ROUND ? x + .5 : x, d[n - 1]);
                    d[n - 1] = 0;
                }
                s[n - 1] = p->op == F_FLOOR   ? floor(x)
                           : p->op == F_CEIL  ? ceil(x)
                           : p->op == F_ROUND ? floor(x + .5)
                                              : trunc(x);
            }
            break;
        case F_EQ: TEST(==); break;
        case F_NE: TEST(!=); break;
        case F_LT: TEST(<); break;
        case F_LE: TEST(<=); break;
        case F_GT: TEST(>); break;
        case F_GE: TEST(>=); break;
        case F_AND: LOGIC(&); break;
        case F_OR: LOGIC(|); break;
        case F_XOR: LOGIC(^); break;
        case F_NOT:
            NEED(1);
            s[n - 1] = truth[n - 1] ? !s[n - 1] : word_value(~(uint32_t)whole(s[n - 1]));
            if (probe) d[n - 1] = 0;
            break;
        case F_POP:
            NEED(1);
            --n;
            break;
        case F_DUP:
            NEED(1);
            ROOM(1);
            s[n] = s[n - 1];
            truth[n] = truth[n - 1];
            if (probe) d[n] = d[n - 1];
            ++n;
            break;
        case F_EXCH:
            NEED(2);
            {
                double t = s[n - 1];
                s[n - 1] = s[n - 2];
                s[n - 2] = t;
                bool b = truth[n - 1];
                truth[n - 1] = truth[n - 2];
                truth[n - 2] = b;
                if (probe) {
                    t = d[n - 1];
                    d[n - 1] = d[n - 2];
                    d[n - 2] = t;
                }
            }
            break;
        case F_INDEX:
            NEED(1);
            {
                int k = whole(s[n - 1]);
                if (k < 0 || k > n - 2) return false;
                k = n - 2 - k;
                s[n - 1] = s[k];
                truth[n - 1] = truth[k];
                if (probe) d[n - 1] = d[k];
            }
            break;
        case F_COPY:
            NEED(1);
            {
                int k = whole(s[--n]);
                if (k < 0 || k > n || k > FN_STACK - n) return false;
                for (int i = 0; i < k; ++i, ++n) {
                    s[n] = s[n - k];
                    truth[n] = truth[n - k];
                    if (probe) d[n] = d[n - k];
                }
            }
            break;
        case F_ROLL:
            NEED(2);
            {
                int j = whole(s[n - 1]), k = whole(s[n - 2]);
                n -= 2;
                if (k < 0 || k > n) return false;
                if (!k) break;
                j = (j % k + k) % k;
                double num[FN_STACK], rate[FN_STACK];
                bool logic[FN_STACK];
                for (int i = 0; i < k; ++i) {
                    num[i] = s[n - k + i];
                    logic[i] = truth[n - k + i];
                    if (probe) rate[i] = d[n - k + i];
                }
                for (int i = 0; i < k; ++i) {
                    int to = n - k + (i + j) % k;
                    s[to] = num[i];
                    truth[to] = logic[i];
                    if (probe) d[to] = rate[i];
                }
            }
            break;
        }
    }
#undef NEED
#undef ROOM
#undef ONE
#undef TWO
#undef TEST
#undef LOGIC
    if (n < f->n) return false;
    memcpy(out, s + n - f->n, (size_t)f->n * sizeof *out);
    return true;
}

static __attribute__((noinline)) bool calculate_plain(const Formula *f, const double *in, double *out)
{ return calculate(f, in, out, NULL); }

static __attribute__((noinline)) bool calculate_probe(const Formula *f, const double *in, double *out, Probe *probe)
{ return calculate(f, in, out, probe); }

// Multilinear interpolation. The first input varies fastest in the table.
// Only an input that lies between two samples doubles the corners to visit,
// and a table has room for 24 inputs with two samples or more.
static void sampled(const Formula *f, const double *in, double *out)
{
    size_t offset = 0, stride = (size_t)f->n, step[FN_INPUTS];
    double part[FN_INPUTS];
    int split = 0;
    for (int i = 0; i < f->m; ++i) {
        const double *lim = f->domain + 2 * i, *e = f->encode + 2 * i;
        double v = limit(in[i], lim[0], lim[1]);
        v = lim[1] > lim[0] ? e[0] + (v - lim[0]) * (e[1] - e[0]) / (lim[1] - lim[0]) : e[0];
        v = limit(v, 0, f->size[i] - 1);
        int cell = (int)v;
        if (v > cell) {
            part[split] = v - cell;
            step[split++] = stride;
        }
        offset += (size_t)cell * stride;
        stride *= (size_t)f->size[i];
    }
    memset(out, 0, (size_t)f->n * sizeof *out);
    for (int corner = 0; corner < 1 << split; ++corner) {
        double weight = 1;
        size_t at = offset;
        for (int i = 0; i < split; ++i) {
            if (corner >> i & 1) {
                weight *= part[i];
                at += step[i];
            } else weight *= 1 - part[i];
        }
        for (int j = 0; j < f->n; ++j) out[j] += weight * f->table[at + (size_t)j];
    }
}

// The stitched function whose interval has the input. The last interval
// includes its end, and an interval of no length gets nothing before it.
static int stitched(const Formula *f, double *x)
{
    double v = limit(*x, f->domain[0], f->domain[1]);
    int i = 0;
    while (i + 1 < f->parts && v >= f->edge[i + 1]) ++i;
    double lo = f->edge[i], hi = f->edge[i + 1];
    const double *e = f->encode + 2 * i;
    *x = hi > lo ? e[0] + (v - lo) * (e[1] - e[0]) / (hi - lo) : e[0];
    return i;
}

static bool formula(const Formula *f, const double *in, double *out)
{
    bool ok = true;
    switch (f->type) {
    case FN_ARRAY:
        for (int i = 0, at = 0; i < f->parts; at += f->part[i++]->n)
            if (!formula(f->part[i], in, out + at)) return false;
        return true;
    case 0: sampled(f, in, out); break;
    case 2: {
        double x = limit(in[0], f->domain[0], f->domain[1]);
        if (f->power != 1) x = pow(x, f->power);
        for (int j = 0; j < f->n; ++j) out[j] = f->from[j] + x * (f->to[j] - f->from[j]);
        break;
    }
    case 3: {
        double x = in[0];
        int i = stitched(f, &x);
        ok = formula(f->part[i], &x, out);
        break;
    }
    default: ok = calculate_plain(f, in, out);
    }
    if (ok && f->range)
        for (int j = 0; j < f->n; ++j) out[j] = limit(out[j], f->range[2 * j], f->range[2 * j + 1]);
    return ok;
}

static double *copied(Loader *l, const double *v, int count)
{
    double *p = take(l->arena, (size_t)(count ? count : 1), sizeof *p);
    if (p) memcpy(p, v, (size_t)count * sizeof *p);
    return p;
}

static bool compile(Buffer *code, Lexer *s, int depth)
{
    enum { MAX_STEPS = 1 << 21 };
#define STEP(op_, num_)                                                         \
    do {                                                                        \
        Step p_ = {.op = (op_), .num = (num_)};                                 \
        if (!append(code, &p_, sizeof p_, MAX_STEPS * sizeof p_)) return false; \
    } while (0)
#define HERE ((int)(code->len / sizeof(Step)))
#define AIM(i) (((Step *)(void *)code->data)[i].to = HERE)
    if (depth > 48) return false;
    for (;;) {
        Obj v = token(s);
        if (v.kind == RPROC) return true;
        if (v.kind == NUMBER) {
            STEP(PUSH, v.num);
            continue;
        }
        if (v.kind == PROC) {
            int test = HERE;
            STEP(UNLESS, 0);
            if (!compile(code, s, depth + 1)) return false;
            Obj next = token(s);
            if (next.kind == PROC) {
                int leave = HERE;
                STEP(JUMP, 0);
                AIM(test);
                if (!compile(code, s, depth + 1) || !word(token(s), "ifelse")) return false;
                AIM(leave);
            } else if (word(next, "if")) AIM(test);
            else return false;
            continue;
        }
        size_t i = 0, count = sizeof words / sizeof *words;
        while (v.kind == KEYWORD && i < count && !word(v, words[i])) ++i;
        if (v.kind != KEYWORD || i == count) return false;
        STEP(F_ABS + i, 0);
    }
#undef STEP
#undef HERE
#undef AIM
}

static uint32_t take_bits(const Byte *p, uint64_t at, int bits)
{
    uint64_t v = 0;
    for (uint64_t i = at / 8; i <= (at + (uint64_t)bits - 1) / 8; ++i) v = v << 8 | p[i];
    return (uint32_t)(v >> (7 - (at + (uint64_t)bits - 1) % 8) & ((UINT64_C(1) << bits) - 1));
}

// A long table of one input is a curve that a program sampled and rounded, as
// a rule to bytes. Straight lines replace the steps of the rounding: each starts
// and ends at a sample, and passes the ones between within `slack` of a unit.
static bool straighten(Loader *l, Formula *f, const double *decode, double slack)
{
    const int n = f->n, last = f->size[0] - 1;
    float *t = f->table;
    if (!(f->knot = take(l->arena, (size_t)last + 1, sizeof *f->knot))) return false;
    f->knot[f->knots++] = 0;
    for (int from = 0, to; from < last; from = to) {
        double low[MAX_PARTS], high[MAX_PARTS];
        const float *a = t + (size_t)from * (size_t)n;
        for (int j = 0; j < n; ++j) {
            low[j] = -INFINITY;
            high[j] = INFINITY;
        }
        to = from + 1;
        bool open = true;
        for (int k = from + 1; k <= last && k <= to + 64 && open; ++k) {
            const float *b = t + (size_t)k * (size_t)n;
            bool straight = true;
            double part = 1. / (k - from);
            for (int j = 0; j < n; ++j) {
                double rise = (double)b[j] - a[j], room = slack * fabs(decode[2 * j + 1] - decode[2 * j]);
                straight &= rise * part >= low[j] && rise * part <= high[j];
                low[j] = fmax(low[j], (rise - room) * part);
                high[j] = fmin(high[j], (rise + room) * part);
                open &= low[j] <= high[j];
            }
            if (straight) to = k;
        }
        const float *b = t + (size_t)to * (size_t)n;
        for (int k = from + 1; k < to; ++k)
            for (int j = 0; j < n; ++j)
                t[(size_t)k * (size_t)n + (size_t)j] = (float)(a[j] + ((double)b[j] - a[j]) * (k - from) / (to - from));
        f->knot[f->knots++] = to;
    }
    return true;
}

static bool table_load(Loader *l, Formula *f, Obj d, const double *range)
{
    double size[FN_INPUTS], decode[2 * MAX_PARTS], encode[2 * FN_INPUTS], bits;
    if (f->m > FN_INPUTS || number_list(l->file, get(l->file, d, "Size"), size, f->m) != f->m) return false;
    size_t total = (size_t)f->n;
    f->size = take(l->arena, (size_t)f->m, sizeof *f->size);
    if (!f->size) return false;
    for (int i = 0; i < f->m; ++i) {
        if (!(size[i] >= 1 && size[i] <= 1 << 24) || size[i] != trunc(size[i])) return false;
        f->size[i] = (int)size[i];
        if ((total *= (size_t)f->size[i]) > 1u << 24) return false;
        encode[2 * i] = 0;
        encode[2 * i + 1] = f->size[i] - 1;
    }
    // A function can name the same large table for each of its parts.
    if ((l->budget -= (int)(total >> 13)) < 0) return false;
    bits = get(l->file, d, "BitsPerSample").num;
    int width = bits >= 1 && bits <= 32 ? (int)bits : 0;
    if (!width || width != bits || (width != 1 && width != 2 && width != 12 && width % 8 && width != 4)) return false;
    memcpy(decode, range, (size_t)f->n * 2 * sizeof *decode);
    Obj e = get(l->file, d, "Encode"), v = get(l->file, d, "Decode");
    if ((e.kind && number_list(l->file, e, encode, 2 * f->m) != 2 * f->m) ||
        (v.kind && number_list(l->file, v, decode, 2 * f->n) != 2 * f->n) ||
        !(f->encode = copied(l, encode, 2 * f->m)) || !(f->table = take(l->arena, total, sizeof *f->table)))
        return false;
    Buffer data = {0};
    bool ok = decode_stream(l->file, d, &data, 64u << 20) && data.len >= (total * (size_t)width + 7) / 8;
    double top = (double)((UINT64_C(1) << width) - 1);
    for (size_t i = 0; ok && i < total; ++i) {
        const double *out = decode + 2 * (i % (size_t)f->n);
        f->table[i] =
            (float)(out[0] + take_bits(data.data, (uint64_t)i * (uint64_t)width, width) * (out[1] - out[0]) / top);
    }
    discard(&data);
    // Half a step of a byte. Finer samples keep an eighth of a level.
    if (ok && f->m == 1 && f->size[0] >= 64 && f->size[0] <= 1 << 16)
        ok = straighten(l, f, decode, width == 8 ? .6 / 255 : 1. / 2048);
    return ok;
}

// Read a function with m inputs, or an array of functions that share them.
static const Formula *formula_load(Loader *l, Obj d, int m, int depth)
{
    d = resolve(l->file, d);
    Formula *f = take(l->arena, 1, sizeof *f);
    if (!f || depth > FN_DEPTH || --l->budget < 0) return NULL;
    *f = (Formula){.type = FN_ARRAY, .m = m};
    Obj list = d;
    double v[2 * MAX_PARTS], range[2 * MAX_PARTS];
    if (d.kind == DICT) {
        Obj type = get(l->file, d, "FunctionType"), r = get(l->file, d, "Range");
        f->type = type.kind == NUMBER && type.num >= 0 ? (int)limit(type.num, 0, 99) : 99;
        if (m > MAX_PARTS || number_list(l->file, get(l->file, d, "Domain"), v, 2 * m) != 2 * m) return NULL;
        for (int i = 0; i < m; ++i)
            if (v[2 * i] > v[2 * i + 1]) return NULL;
        if (!(f->domain = copied(l, v, 2 * m))) return NULL;
        if (r.kind) {
            int count = number_list(l->file, r, range, 2 * MAX_PARTS);
            if (count < 2 || count % 2 || !(f->range = copied(l, range, count))) return NULL;
            f->n = count / 2;
        }
        list = get(l->file, d, "Functions");
    }
    switch (f->type) {
    case 0: return f->n && table_load(l, f, d, range) ? f : NULL;
    case 2: {
        double from[MAX_PARTS] = {0}, to[MAX_PARTS] = {1};
        Obj a = get(l->file, d, "C0"), b = get(l->file, d, "C1"), power = get(l->file, d, "N");
        int count = a.kind ? number_list(l->file, a, from, MAX_PARTS) : 1;
        if (m != 1 || power.kind != NUMBER || count < 1 || (f->n && f->n != count) ||
            (b.kind ? number_list(l->file, b, to, MAX_PARTS) : 1) != count)
            return NULL;
        f->n = count;
        f->power = power.num;
        f->from = copied(l, from, count);
        f->to = copied(l, to, count);
        return f->from && f->to ? f : NULL;
    }
    case 4: {
        Buffer text = {0}, code = {0};
        bool ok = f->n && decode_stream(l->file, d, &text, 32u << 20);
        if (ok) {
            Lexer s = lexer(bytes(&text));
            ok = token(&s).kind == PROC && compile(&code, &s, 0);
            f->steps = (int)(code.len / sizeof(Step));
            f->code = ok ? take(l->arena, (size_t)f->steps + 1, sizeof(Step)) : NULL;
            ok = f->code != NULL;
            if (ok && code.len) memcpy(f->code, code.data, code.len);
        }
        discard(&text);
        discard(&code);
        return ok ? f : NULL;
    }
    case 3:
    case FN_ARRAY: {
        if (list.kind != ARRAY || (f->type == 3 && m != 1)) return NULL;
        Lexer count = elements(list), s = count;
        while (object(&count).kind != END)
            if (++f->parts > 4096) return NULL;
        f->part = take(l->arena, (size_t)f->parts + 1, sizeof *f->part);
        if (!f->parts || !f->part) return NULL;
        int outputs = 0;
        for (int i = 0; i < f->parts; ++i) {
            const Formula *p = f->part[i] = formula_load(l, object(&s), m, depth + 1);
            if (!p || p->type == FN_ARRAY) return NULL;
            if (f->type == 3 && i && p->n != outputs) return NULL;
            outputs = f->type == 3 ? p->n : outputs + p->n;
            if (outputs > MAX_PARTS) return NULL;
        }
        if (f->n && f->n != outputs) return NULL;
        f->n = outputs;
        if (f->type == FN_ARRAY) return f;
        f->edge = take(l->arena, (size_t)f->parts + 1, sizeof(double));
        f->encode = take(l->arena, (size_t)f->parts * 2, sizeof(double));
        if (!f->edge || !f->encode ||
            number_list(l->file, get(l->file, d, "Bounds"), f->edge + 1, f->parts - 1) != f->parts - 1 ||
            number_list(l->file, get(l->file, d, "Encode"), f->encode, 2 * f->parts) != 2 * f->parts)
            return NULL;
        f->edge[0] = f->domain[0];
        f->edge[f->parts] = f->domain[1];
        for (int i = 0; i < f->parts; ++i)
            if (f->edge[i] > f->edge[i + 1]) return NULL;
        return f;
    }
    default: return NULL;
    }
}

// ---- Colour spaces ------------------------------------------------------

struct Space {
    enum { GRAY, RGB, CALIBRATED, LAB, TABLE, INDEXED, TINTED } kind;
    int n;
    double matrix[9];           // linear components to linear sRGB
    double white[3], range[4];  // Lab
    struct {
        double gamma, a, b, c, d, e, f;
        int count;
        const float *curve;
    } trc[3];
    int grid, top;
    const float *table;   // TABLE and INDEXED
    struct Press *press;  // or this for a TABLE of four inks
    const Formula *tint;
    const Space *base;
};

static double srgb_encode(double v)
{ return v <= 0 ? 0 : v >= 1 ? 1 : v <= .0031308 ? 12.92 * v : 1.055 * pow(v, 1 / 2.4) - .055; }

static void multiply(const double *a, const double *b, double *out)
{
    for (int i = 0; i < 9; ++i)
        out[i] = a[i / 3 * 3] * b[i % 3] + a[i / 3 * 3 + 1] * b[3 + i % 3] + a[i / 3 * 3 + 2] * b[6 + i % 3];
}

// From CIE XYZ relative to the given white to linear sRGB. Bradford's cone
// responses are scaled from one white to the other, so white stays white.
static bool adapted(const double *white, double *out)
{
    static const double cone[9] = {.8951, .2664, -.1614, -.7502, 1.7135, .0367, .0389, -.0685, 1.0296};
    static const double back[9] = {.9869929, -.1470543, .1599627, .4323053, .5183603,
                                   .0492912, -.0085287, .0400428, .9684867};
    static const double display[9] = {3.2404542, -1.5371385, -.4985314, -.9692660, 1.8760108,
                                      .0415560,  .0556434,   -.2040259, 1.0572252};
    static const double target[3] = {.95047, 1, 1.08883};
    double scaled[9], xyz[9];
    for (int i = 0; i < 3; ++i) {
        double from = 0, to = 0;
        for (int j = 0; j < 3; ++j) {
            from += cone[3 * i + j] * white[j];
            to += cone[3 * i + j] * target[j];
        }
        if (!(from > 1e-6)) return false;
        for (int j = 0; j < 3; ++j) scaled[3 * i + j] = cone[3 * i + j] * to / from;
    }
    multiply(back, scaled, xyz);
    multiply(display, xyz, out);
    return true;
}

static double linearized(const Space *s, int i, double v)
{
    v = limit(v, 0, 1);
    int n = s->trc[i].count;
    if (n) {
        double at = v * (n - 1);
        int k = at < n - 1 ? (int)at : n - 2;
        const float *c = s->trc[i].curve + k;
        return c[0] + (at - k) * (c[1] - c[0]);
    }
    if (v < s->trc[i].d) return s->trc[i].c * v + s->trc[i].f;
    double x = s->trc[i].a * v + s->trc[i].b;
    return (s->trc[i].gamma == 1 ? x : x > 0 ? pow(x, s->trc[i].gamma) : 0) + s->trc[i].e;
}

static double lab_cube(double x) { return x > 6. / 29 ? x * x * x : 108. / 841 * (x - 4. / 29); }

// The entries of a table are interpolated linearly along each component.
static void interpolate(const float *table, int grid, int n, const double *v, double *rgb)
{
    size_t at = 0, stride = 3, step[4];
    double part[4];
    for (int i = 0; i < n; ++i) {
        double x = limit(v[i], 0, 1) * (grid - 1);
        int k = x < grid - 1 ? (int)x : grid - 2;
        part[i] = x - k;
        step[i] = stride;
        at += (size_t)k * stride;
        stride *= (size_t)grid;
    }
    rgb[0] = rgb[1] = rgb[2] = 0;
    for (int corner = 0; corner < 1 << n; ++corner) {
        double weight = 1;
        size_t k = at;
        for (int i = 0; i < n; ++i) {
            weight *= corner >> i & 1 ? part[i] : 1 - part[i];
            if (corner >> i & 1) k += step[i];
        }
        if (weight)
            for (int j = 0; j < 3; ++j) rgb[j] += weight * table[k + (size_t)j];
    }
}

static bool to_rgb(const Space *s, const double *v, double *rgb)
{
    double x[MAX_PARTS];
    switch (s->kind) {
    case GRAY: rgb[0] = rgb[1] = rgb[2] = limit(v[0], 0, 1); return true;
    case RGB:
        for (int j = 0; j < 3; ++j) rgb[j] = limit(v[j], 0, 1);
        return true;
    case LAB:
    case CALIBRATED:
        if (s->kind == LAB) {
            double y = (limit(v[0], 0, 100) + 16) / 116;
            x[0] = s->white[0] * lab_cube(y + limit(v[1], s->range[0], s->range[1]) / 500);
            x[1] = s->white[1] * lab_cube(y);
            x[2] = s->white[2] * lab_cube(y - limit(v[2], s->range[2], s->range[3]) / 200);
        } else
            for (int j = 0; j < 3; ++j) x[j] = linearized(s, j, v[s->n == 1 ? 0 : j]);
        for (int j = 0; j < 3; ++j)
            rgb[j] = srgb_encode(s->matrix[3 * j] * x[0] + s->matrix[3 * j + 1] * x[1] + s->matrix[3 * j + 2] * x[2]);
        return true;
    case TABLE:
        if (s->press) ink_color(s->press, v, rgb);
        else interpolate(s->table, s->grid, s->n, v, rgb);
        return true;
    case INDEXED: {
        const float *p = s->table + 3 * (int)(limit(v[0], 0, s->top) + .5);
        for (int j = 0; j < 3; ++j) rgb[j] = p[j];
        return true;
    }
    case TINTED: {
        double in[MAX_PARTS];
        for (int j = 0; j < s->n; ++j) in[j] = limit(v[j], 0, 1);
        if (formula(s->tint, in, x)) return to_rgb(s->base, x, rgb);
    }
    }
    rgb[0] = rgb[1] = rgb[2] = 0;
    return false;
}

static uint32_t big(const Byte *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }
static double fixed(const Byte *p) { return word_value(big(p)) / 65536; }

static Bytes profile_tag(Bytes icc, const char *key)
{
    size_t count = big(icc.data + 128);
    for (size_t i = 0; i < count && 144 + 12 * i <= icc.len; ++i) {
        const Byte *p = icc.data + 132 + 12 * i;
        size_t at = big(p + 4), len = big(p + 8);
        if (!memcmp(p, key, 4)) return at <= icc.len && len <= icc.len - at ? (Bytes){icc.data + at, len} : (Bytes){0};
    }
    return (Bytes){0};
}

static bool response(Loader *l, Space *s, int i, Bytes tag)
{
    s->trc[i].gamma = s->trc[i].a = 1;
    if (tag.len < 12) return false;
    if (!memcmp(tag.data, "curv", 4)) {
        size_t n = big(tag.data + 8);
        if (!n) return true;
        if (n > 65536 || tag.len < 12 + 2 * n) return false;
        if (n == 1) {
            s->trc[i].gamma = (tag.data[12] * 256 + tag.data[13]) / 256.;
            return true;
        }
        float *v = take(l->arena, n, sizeof *v);
        if (!v) return false;
        for (size_t j = 0; j < n; ++j) v[j] = (float)((tag.data[12 + 2 * j] * 256 + tag.data[13 + 2 * j]) / 65535.);
        s->trc[i].curve = v;
        s->trc[i].count = (int)n;
        return true;
    }
    if (memcmp(tag.data, "para", 4)) return false;
    static const int counts[] = {1, 3, 4, 5, 7};
    unsigned form = tag.data[8] * 256u + tag.data[9];
    if (form > 4 || tag.len < 12 + 4 * (size_t)counts[form]) return false;
    double p[7] = {1, 1};
    for (int j = 0; j < counts[form]; ++j) p[j] = fixed(tag.data + 12 + 4 * j);
    s->trc[i].gamma = p[0];
    if (!form) return true;
    s->trc[i].a = p[1];
    s->trc[i].b = p[2];
    if (form < 3) {
        if (!p[1]) return false;
        s->trc[i].d = -p[2] / p[1];
        if (form == 2) s->trc[i].e = s->trc[i].f = p[3];
    } else {
        s->trc[i].c = p[3];
        s->trc[i].d = p[4];
        s->trc[i].e = p[5];
        s->trc[i].f = p[6];
    }
    return true;
}

// Profiles of a display: three curves and a matrix, or one curve for gray.
// The connection space has the white of D50 already. A profile that means
// sRGB becomes the device space, which keeps its values exactly.
static bool display_profile(Loader *l, Space *s, Bytes icc)
{
    static const double d50[3] = {.9642, 1, .8249};
    if (icc.len < 144 || memcmp(icc.data + 36, "acsp", 4) || memcmp(icc.data + 20, "XYZ ", 4) ||
        profile_tag(icc, "A2B0").len)
        return false;
    double to_display[9], colorant[9];
    if (!adapted(d50, to_display)) return false;
    if (s->n == 1) {
        if (memcmp(icc.data + 16, "GRAY", 4) || !response(l, s, 0, profile_tag(icc, "kTRC"))) return false;
        s->trc[1] = s->trc[2] = s->trc[0];
        for (int j = 0; j < 9; ++j) colorant[j] = j % 4 ? 0 : d50[j / 4];
    } else {
        static const char *const colors[] = {"rXYZ", "gXYZ", "bXYZ"}, *const curves[] = {"rTRC", "gTRC", "bTRC"};
        if (memcmp(icc.data + 16, "RGB ", 4)) return false;
        for (int j = 0; j < 3; ++j) {
            Bytes v = profile_tag(icc, colors[j]);
            if (v.len < 20 || !response(l, s, j, profile_tag(icc, curves[j]))) return false;
            for (int i = 0; i < 3; ++i) colorant[3 * i + j] = fixed(v.data + 8 + 4 * i);
        }
    }
    multiply(to_display, colorant, s->matrix);
    s->kind = CALIBRATED;
    double worst = 0;
    for (int i = 0; i < 216 && worst < .004; ++i) {
        double v[3] = {i % 6 / 5., i / 6 % 6 / 5., i / 36 / 5.}, rgb[3];
        to_rgb(s, v, rgb);
        for (int j = 0; j < 3; ++j) worst = fmax(worst, fabs(rgb[j] - v[s->n == 1 ? 0 : j]));
    }
    if (worst < .004) s->kind = s->n == 1 ? GRAY : RGB;
    return true;
}

static const Space *space_load(Loader *l, Obj d, int depth)
{
    d = resolve(l->file, d);
    Space *s = take(l->arena, 1, sizeof *s);
    if (!s || depth > 4) return NULL;
    *s = (Space){.kind = RGB, .n = 3};
    if (name(d, "DeviceRGB")) return s;
    if (name(d, "DeviceGray")) {
        s->kind = GRAY;
        s->n = 1;
        return s;
    }
    if (name(d, "DeviceCMYK")) {
        s->kind = TABLE;
        s->n = 4;
        s->press = ink_open ? ink_open(l->file, (Obj){0}) : NULL;
        return s->press ? s : NULL;
    }
    if (d.kind != ARRAY) return NULL;
    Obj type = resolve(l->file, item(d, 0)), arg = resolve(l->file, item(d, 1));
    if (type.kind == NAME && !item(d, 1).kind) return space_load(l, type, depth + 1);
    if (name(type, "CalGray") || name(type, "CalRGB") || name(type, "Lab")) {
        double white[3], gamma[3] = {1, 1, 1}, matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, to_display[9];
        Obj g = get(l->file, arg, "Gamma"), m = get(l->file, arg, "Matrix"), r = get(l->file, arg, "Range");
        if (number_list(l->file, get(l->file, arg, "WhitePoint"), white, 3) != 3 || !adapted(white, to_display))
            return NULL;
        if (name(type, "Lab")) {
            s->kind = LAB;
            memcpy(s->white, white, sizeof white);
            memcpy(s->matrix, to_display, sizeof to_display);
            s->range[0] = s->range[2] = -100;
            s->range[1] = s->range[3] = 100;
            return !r.kind || number_list(l->file, r, s->range, 4) == 4 ? s : NULL;
        }
        s->kind = CALIBRATED;
        if (name(type, "CalGray")) {
            s->n = 1;
            if (g.kind == NUMBER) gamma[0] = gamma[1] = gamma[2] = g.num;
            for (int j = 0; j < 9; ++j) matrix[j] = j % 4 ? 0 : white[j / 4];
        } else {
            double v[9];
            if ((g.kind && number_list(l->file, g, gamma, 3) != 3) || (m.kind && number_list(l->file, m, v, 9) != 9))
                return NULL;
            if (m.kind)
                for (int j = 0; j < 9; ++j) matrix[j] = v[j % 3 * 3 + j / 3];
        }
        for (int j = 0; j < 3; ++j) {
            if (!(gamma[j] > 0)) return NULL;
            s->trc[j].gamma = gamma[j];
            s->trc[j].a = 1;
        }
        multiply(to_display, matrix, s->matrix);
        return s;
    }
    if (name(type, "ICCBased")) {
        double n = get(l->file, arg, "N").num;
        if (n != 1 && n != 3 && n != 4) return NULL;
        s->n = (int)n;
        s->press = s->n == 4 && ink_open ? ink_open(l->file, arg) : NULL;
        if (s->press) {
            s->kind = TABLE;
            return s;
        }
        Buffer icc = {0};
        bool ok = decode_stream(l->file, arg, &icc, 64u << 20);
        ok = ok && display_profile(l, s, bytes(&icc));
        if (!ok && icc.len && profile_table) {
            s->kind = TABLE;
            s->grid = s->n == 1 ? 256 : s->n == 3 ? 33 : 17;
            size_t count = 3;
            for (int i = 0; i < s->n; ++i) count *= (size_t)s->grid;
            float *table = take(l->arena, count, sizeof *table);
            ok = table && profile_table(bytes(&icc), s->n, s->grid, table);
            s->table = table;
        }
        discard(&icc);
        if (ok) return s;
        // An unreadable profile leaves the alternate space, or its default.
        Obj other = get(l->file, arg, "Alternate");
        const Space *base = other.kind ? space_load(l, other, depth + 1) : NULL;
        if (base && base->n == (int)n) return base;
        static const char device[3][12] = {"/DeviceGray", "/DeviceRGB", "/DeviceCMYK"};
        const char *text = device[n == 1 ? 0 : n == 3 ? 1 : 2];
        Lexer t = lexer((Bytes){(const Byte *)text, strlen(text)});
        return space_load(l, object(&t), depth + 1);
    }
    if (name(type, "Indexed")) {
        double top = resolve(l->file, item(d, 2)).num;
        Obj table = resolve(l->file, item(d, 3));
        s->base = space_load(l, arg, depth + 1);
        if (!s->base || s->base->kind == INDEXED || !(top >= 0 && top <= 255)) return NULL;
        s->kind = INDEXED;
        s->n = 1;
        s->top = (int)top;
        size_t parts = (size_t)s->base->n, count = (size_t)s->top + 1;
        Buffer b = {0};
        float *rgb = take(l->arena, 3 * count, sizeof *rgb);
        bool ok = rgb &&
                  (table.kind == STRING ? unquote(table, &b, 1u << 20)
                                        : table.kind == DICT && decode_stream(l->file, table, &b, 1u << 20)) &&
                  b.len >= parts * count;
        for (size_t i = 0; ok && i < count; ++i) {
            double v[MAX_PARTS], c[3];
            for (size_t j = 0; j < parts; ++j) {
                v[j] = b.data[i * parts + j] / 255.;
                if (s->base->kind == LAB)
                    v[j] = j ? s->base->range[2 * j - 2] +
                                   v[j] * (s->base->range[2 * j - 1] - s->base->range[2 * j - 2])
                             : 100 * v[j];
            }
            ok = to_rgb(s->base, v, c);
            for (int j = 0; j < 3; ++j) rgb[3 * i + (size_t)j] = (float)c[j];
        }
        discard(&b);
        s->table = rgb;
        return ok ? s : NULL;
    }
    if (name(type, "Separation") || name(type, "DeviceN")) {
        s->kind = TINTED;
        s->n = 1;
        if (name(type, "DeviceN")) {
            Lexer t = elements(arg);
            for (s->n = 0; object(&t).kind != END; ++s->n)
                if (s->n == MAX_PARTS) return NULL;
        }
        // One function, not an array of them as a shading may have.
        if (resolve(l->file, item(d, 3)).kind != DICT) return NULL;
        s->base = space_load(l, item(d, 2), depth + 1);
        s->tint = s->n ? formula_load(l, item(d, 3), s->n, 0) : NULL;
        return s->base && s->tint && s->tint->n >= s->base->n ? s : NULL;
    }
    return NULL;
}

// ---- From the values of a shading to colours ----------------------------

bool tint_load(Tint *t, Arena *arena, File *file, Obj d, int inputs)
{
    Loader l = {file, arena, 4096};
    Obj fn = get(file, d, "Function");
    *t = (Tint){.space = space_load(&l, field(d, "ColorSpace"), 0), .inputs = inputs};
    if (!t->space) return false;
    t->parts = t->space->n;
    if (!fn.kind) {
        // Only the vertices of a mesh can carry colours themselves.
        t->inputs = t->parts;
        t->linear = t->space->kind == GRAY || t->space->kind == RGB;
        return !inputs;
    }
    t->inputs = inputs ? inputs : 1;
    t->fn = formula_load(&l, fn, t->inputs, 0);
    return t->fn && t->fn->n >= t->parts;
}

int space_tint(Tint *t, Arena *arena, File *file, Obj space, double top, double *decode)
{
    Loader l = {file, arena, 4096};
    const Space *s = space_load(&l, space, 0);
    *t = (Tint){.space = s};
    if (!s) return 0;
    t->inputs = t->parts = s->n;
    t->linear = s->kind == GRAY || s->kind == RGB;
    for (int i = 0; i < s->n; ++i) {
        decode[2 * i] = 0;
        decode[2 * i + 1] = s->kind == INDEXED ? top : 1;
    }
    if (s->kind == LAB) {
        decode[1] = 100;
        for (int i = 0; i < 4; ++i) decode[2 + i] = s->range[i];
    }
    return s->kind == INDEXED ? 2 : s->kind == TINTED ? 1 : 3;
}

// False if a function breaks its own rules for these values, for example by
// taking more from its stack than there is. The colour is black then.
bool tint_try(const Tint *t, const double *values, float *rgb)
{
    double v[MAX_PARTS], out[3] = {0};
    bool ok = !t->fn ? to_rgb(t->space, values, out) : formula(t->fn, values, v) && to_rgb(t->space, v, out);
    for (int j = 0; j < 3; ++j) rgb[j] = (float)out[j];
    return ok;
}

void tint_color(const Tint *t, const double *values, float *rgb) { (void)tint_try(t, values, rgb); }

struct Press *tint_press(const Tint *t) { return !t->fn && t->space->kind == TABLE ? t->space->press : NULL; }

// ---- A function of one input as a table ---------------------------------
//
// The table is piecewise linear in RGB, with a jump allowed at every knot.
// Knots stand where the function says so (bounds, samples, comparisons) and
// where a straight line would be too far from the colour.

typedef struct {
    const Tint *tint;
    double lo, hi;  // inputs at 0 and 1
    double *mark;   // places to look at, later ascending
    int marks, room;
    Buffer at, piece;
    bool full;  // too large, or without a value somewhere
} Draft;
typedef struct {
    double k, c;
} Affine;  // from the input of a function to 0..1

enum { MAX_MARKS = 1 << 17, MAX_PIECES = 1 << 17 };

static void mark(Draft *t, double s)
{
    if (!(s > 0 && s < 1) || t->marks == MAX_MARKS) return;
    if (t->marks == t->room) {
        int room = t->room ? 2 * t->room : 256;
        double *p = mem_resize(t->mark, (size_t)room, sizeof *p);
        if (!p) return;
        t->mark = p;
        t->room = room;
    }
    t->mark[t->marks++] = s;
}

static void find_marks(Draft *t, const Formula *f, double lo, double hi, Affine to)
{
    if (f->domain) {
        mark(t, to.k * f->domain[0] + to.c);
        mark(t, to.k * f->domain[1] + to.c);
        lo = limit(lo, f->domain[0], f->domain[1]);
        hi = limit(hi, f->domain[0], f->domain[1]);
    }
    if (!(lo < hi)) return;
    if (f->type == FN_ARRAY) {
        for (int i = 0; i < f->parts; ++i) find_marks(t, f->part[i], lo, hi, to);
    } else if (f->type == 0) {
        const double *d = f->domain, *e = f->encode;
        if (e[0] == e[1] || f->size[0] > MAX_MARKS) return;
        double k = (d[1] - d[0]) / (e[1] - e[0]);
        for (int i = 0; i < (f->knots ? f->knots : f->size[0]); ++i) {
            double x = d[0] + ((f->knots ? f->knot[i] : i) - e[0]) * k;
            if (x > lo && x < hi) mark(t, to.k * x + to.c);
        }
    } else if (f->type == 3) {
        for (int i = 0; i < f->parts; ++i) {
            double a = f->edge[i], b = f->edge[i + 1], e = f->encode[2 * i], g = f->encode[2 * i + 1];
            mark(t, to.k * b + to.c);
            if (!(a < b) || e == g || a >= hi || b <= lo) continue;
            double k = (b - a) / (g - e), x0 = e + (fmax(a, lo) - a) / k, x1 = e + (fmin(b, hi) - a) / k;
            find_marks(t, f->part[i], fmin(x0, x1), fmax(x0, x1), (Affine){to.k * k, to.k * (a - e * k) + to.c});
        }
    } else if (f->type == 4) {
        // Sample densely, but no more than a few milliseconds long. The probe
        // looks as far as the next samples, so nothing hides between two.
        int n = (int)limit((1 << 22) / (f->steps + 1.), 64, 2048);
        double hit[4096], out[MAX_PARTS];
        for (int i = 0; i <= n; ++i) {
            double x = lo + (hi - lo) * i / n;
            Probe p = {.at = x, .reach = 1.01 * (hi - lo) / n, .hit = hit, .cap = 4096};
            (void)calculate_probe(f, &x, out, &p);
            mark(t, to.k * x + to.c);
            for (int j = 0; j < p.n; ++j)
                if (hit[j] > lo && hit[j] < hi) mark(t, to.k * hit[j] + to.c);
        }
    }
}

static void color_at(Draft *t, double s, float *rgb)
{
    double x = t->lo + s * (t->hi - t->lo);
    if (!tint_try(t->tint, &x, rgb)) t->full = true;
}

static void add_piece(Draft *t, double s, const float *a, const float *b)
{
    Piece p;
    memcpy(p.lo, a, sizeof p.lo);
    memcpy(p.hi, b, sizeof p.hi);
    if (t->at.len / sizeof s >= MAX_PIECES || !append(&t->at, &s, sizeof s, 1u << 28) ||
        !append(&t->piece, &p, sizeof p, 1u << 28))
        t->full = true;
}

static void refine(Draft *t, double s0, const float *a, double s1, const float *b, int depth)
{
    float v[3][3];
    double worst = 0;
    for (int i = 0; i < 3; ++i) {
        double u = .25 * (i + 1);
        color_at(t, s0 + u * (s1 - s0), v[i]);
        for (int j = 0; j < 3; ++j) worst = fmax(worst, fabs(a[j] + u * (b[j] - a[j]) - v[i][j]));
    }
    // Stop at a quarter of a level, or where the interval is too narrow for
    // any page to show, or when the table is large.
    if (worst < .001 || !depth || t->at.len > sizeof(double) * MAX_PIECES / 2) {
        add_piece(t, s0, a, b);
        return;
    }
    double middle = .5 * (s0 + s1);
    refine(t, s0, a, middle, v[1], depth - 1);
    refine(t, middle, v[1], s1, b, depth - 1);
}

static int ascending(const void *p, const void *q)
{
    double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}

bool curve_build(Curve *c, Arena *arena, const Tint *tint, double lo, double hi)
{
    Draft t = {.tint = tint, .lo = lo, .hi = hi};
    *c = (Curve){0};
    color_at(&t, 0, c->end[0]);
    color_at(&t, 1, c->end[1]);
    if (lo != hi) {
        double k = 1 / (hi - lo);
        if (tint->fn) find_marks(&t, tint->fn, fmin(lo, hi), fmax(lo, hi), (Affine){k, -lo * k});
        // A few more, for spaces that bend the colours and for smooth peaks.
        for (int i = 1; i < 16; ++i) mark(&t, i / 16.);
        if (t.marks) qsort(t.mark, (size_t)t.marks, sizeof *t.mark, ascending);
        double s = 0;
        for (int i = 0; i <= t.marks; ++i) {
            double next = i < t.marks ? t.mark[i] : 1;
            enum { FINEST = 24 };
            double width = next - s;
            if (width < 1e-9) {
                if (i < t.marks || t.at.len) continue;
            }
            // The ends belong to the interval. Step inside by a trifle, so
            // that the other side of a jump is never seen.
            float a[3], b[3];
            double inside = fmin(1e-10, width * 1e-3);
            color_at(&t, s + inside, a);
            color_at(&t, next - inside, b);
            refine(&t, s, a, next, b, FINEST);
            s = next;
        }
    } else add_piece(&t, 0, c->end[0], c->end[0]);
    int n = (int)(t.at.len / sizeof(double));
    if (n > 1 && !t.full) {
        double *at = (double *)(void *)t.at.data;
        Piece *pc = (Piece *)(void *)t.piece.data;
        int kept = 0;
        for (int i = 0; i < n;) {
            double s0 = at[i], s1 = i + 1 < n ? at[i + 1] : 1., w0 = s1 - s0;
            int j = i + 1;
            if (w0 > 0) {
                double sl[3] = {
                    (pc[i].hi[0] - pc[i].lo[0]) / w0,
                    (pc[i].hi[1] - pc[i].lo[1]) / w0,
                    (pc[i].hi[2] - pc[i].lo[2]) / w0,
                };
                while (j < n) {
                    double sj1 = j + 1 < n ? at[j + 1] : 1.;
                    bool same = true;
                    for (int ch = 0; ch < 3; ++ch) {
                        double e0 = pc[i].lo[ch] + sl[ch] * (at[j] - s0);
                        double e1 = pc[i].lo[ch] + sl[ch] * (sj1 - s0);
                        if (fabs(pc[j - 1].hi[ch] - pc[j].lo[ch]) > 1e-6 || fabs(pc[j].lo[ch] - e0) > 1e-5 ||
                            fabs(pc[j].hi[ch] - e1) > 1e-5) {
                            same = false;
                            break;
                        }
                    }
                    if (!same) break;
                    ++j;
                }
            }
            at[kept] = at[i];
            memcpy(pc[kept].lo, pc[i].lo, sizeof pc[kept].lo);
            memcpy(pc[kept].hi, pc[j - 1].hi, sizeof pc[kept].hi);
            ++kept;
            i = j;
        }
        n = kept;
        t.at.len = (size_t)n * sizeof(double);
        t.piece.len = (size_t)n * sizeof(Piece);
    }
    c->n = n;
    c->buckets = 16;
    while (c->buckets < 2 * n && c->buckets < 4096) c->buckets *= 2;
    c->at = take(arena, (size_t)n + 1, sizeof *c->at);
    c->piece = take(arena, (size_t)n + 1, sizeof *c->piece);
    c->sum = take(arena, (size_t)n + 1, sizeof *c->sum);
    c->twice = take(arena, (size_t)n + 1, sizeof *c->twice);
    c->bucket = take(arena, (size_t)c->buckets + 1, sizeof *c->bucket);
    bool ok = n && !t.full && c->at && c->piece && c->sum && c->twice && c->bucket;
    if (ok) {
        memcpy(c->at, t.at.data, t.at.len);
        memcpy(c->piece, t.piece.data, t.piece.len);
        c->at[n] = 1;
        for (int j = 0; j < 3; ++j) c->sum[0][j] = c->twice[0][j] = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 3; ++j) {
                double w = c->at[i + 1] - c->at[i], a = c->piece[i].lo[j], b = c->piece[i].hi[j];
                c->sum[i + 1][j] = c->sum[i][j] + .5 * w * (a + b);
                c->twice[i + 1][j] = c->twice[i][j] + w * (c->sum[i][j] + w * (2 * a + b) / 6);
            }
        for (int i = 0, k = 0; k <= c->buckets; ++k) {
            while (i + 1 < n && c->at[i + 1] <= (double)k / c->buckets) ++i;
            c->bucket[k] = i;
        }
    }
    mem_free(t.mark);
    discard(&t.at);
    discard(&t.piece);
    return ok;
}

static inline int piece_at(const Curve *c, double s)
{
    int k = (int)(s * c->buckets);
    int lo = c->bucket[k], hi = c->bucket[k < c->buckets ? k + 1 : k];
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (c->at[mid] <= s) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

void curve_color(const Curve *c, double s, float *rgb)
{
    if (!(s > 0) || s >= 1) {
        memcpy(rgb, c->end[s >= 1], 3 * sizeof *rgb);
        return;
    }
    int i = piece_at(c, s);
    const Piece *p = c->piece + i;
    double w = c->at[i + 1] - c->at[i];
    float u = w > 0 ? (float)((s - c->at[i]) / w) : 0;
    for (int j = 0; j < 3; ++j) rgb[j] = p->lo[j] + u * (p->hi[j] - p->lo[j]);
}

// The first (or second) integral of colour and presence from 0 to s. Beyond
// the ends the colour goes on if the shading is extended there.
static void integral(const Curve *c, double s, const bool *extend, bool second, double *out)
{
    if (s <= 0 || s >= 1) {
        int side = s >= 1;
        double x = side ? s - 1 : s, k = !extend[side] ? 0 : second ? .5 * x * x : x;
        for (int j = 0; j < 3; ++j) {
            out[j] = k * c->end[side][j];
            if (side) out[j] += second ? c->twice[c->n][j] + x * c->sum[c->n][j] : c->sum[c->n][j];
        }
        out[3] = k + (side ? second ? .5 + x : 1 : 0);
        return;
    }
    int i = piece_at(c, s);
    const Piece *p = c->piece + i;
    double x = s - c->at[i], w = c->at[i + 1] - c->at[i];
    for (int j = 0; j < 3; ++j) {
        double a = p->lo[j], k = w > 0 ? (p->hi[j] - a) / w : 0;
        out[j] = second ? c->twice[i][j] + x * (c->sum[i][j] + x * (.5 * a + x * k / 6))
                        : c->sum[i][j] + x * (a + .5 * x * k);
    }
    out[3] = second ? .5 * s * s : s;
}

// The mean over a unit square on which the parameter is s at the centre and
// changes by 2a along one side and 2b along the other. Its values are spread
// like the sum of two uniform variables, which is a trapezoid. Color is
// premultiplied by the part of the square that has any.
void curve_mean(const Curve *c, double s, double a, double b, const bool *extend, float *rgba)
{
    if (a < b) {
        double t = a;
        a = b;
        b = t;
    }
    double reach = a + b;
    bool before = s + reach <= 0, after = s - reach >= 1;
    if (before || after) {
        for (int j = 0; j < 3; ++j) rgba[j] = extend[after] ? c->end[after][j] : 0;
        rgba[3] = extend[after];
        return;
    }
    if (s > 0 && s < 1) {
        int i = piece_at(c, s);
        double lo = c->at[i], hi = c->at[i + 1];
        if (s - reach >= lo && s + reach <= hi) {
            const Piece *p = c->piece + i;
            float u = (float)((s - lo) / (hi - lo));
            for (int j = 0; j < 3; ++j) rgba[j] = p->lo[j] + u * (p->hi[j] - p->lo[j]);
            rgba[3] = 1;
            return;
        }
    }
    double p[4], q[4], r[4], t[4];
    if (b < 1e-3 * a || a * b < 1e-11) {
        a = fmax(reach, 1e-12);
        integral(c, s - a, extend, false, p);
        integral(c, s + a, extend, false, q);
        for (int j = 0; j < 4; ++j) rgba[j] = (float)limit((q[j] - p[j]) / (2 * a), 0, 1);
        return;
    }
    integral(c, s - a - b, extend, true, p);
    integral(c, s - a + b, extend, true, q);
    integral(c, s + a - b, extend, true, r);
    integral(c, s + a + b, extend, true, t);
    double k = 1 / (4 * a * b);
    for (int j = 0; j < 4; ++j) rgba[j] = (float)limit(((t[j] - r[j]) - (q[j] - p[j])) * k, 0, 1);
}

// ---- Simple ramps and gradients for soft masks, forms and spot colours --

static bool endpoint(File *file, Obj fn, const char *key, int count, double def, double *out)
{
    Obj a = get(file, fn, key);
    if (count == 1 && !a.kind) *out = def;
    else if (!numbers(a, out, count)) return false;
    for (int j = 0; j < count; ++j)
        if (fabs(out[j]) > 1e10) return false;
    return true;
}

bool ramp_load(Ramp *g, File *file, Obj fn, int count)
{
    Obj n = get(file, fn, "N");
    *g = (Ramp){.power = n.num, .range = {0, 1, 0, 1, 0, 1}};
    if ((count != 1 && count != 3) || get(file, fn, "FunctionType").num != 2 || !(n.num > 0 && n.num <= 1024) ||
        !numbers(get(file, fn, "Domain"), g->input, 2) || g->input[1] < g->input[0] ||
        (g->input[0] < 0 && n.num != trunc(n.num)) || !endpoint(file, fn, "C0", count, 0, g->from) ||
        !endpoint(file, fn, "C1", count, 1, g->to))
        return false;
    // Domain is a function input interval, not a component range.
    // Negative arguments are valid for integer exponents. Reserve
    // enough exponent headroom for the endpoint difference below.
    double magnitude = fmax(fabs(g->input[0]), fabs(g->input[1]));
    if (magnitude > 1 && n.num * log2(magnitude) > 980) return false;
    Obj range = get(file, fn, "Range");
    if (range.kind && !numbers(range, g->range, count * 2)) return false;
    for (int j = 0; j < 3; ++j) {
        if (j >= count) {
            g->from[j] = g->from[0];
            g->to[j] = g->to[0];
            g->range[2 * j] = g->range[0];
            g->range[2 * j + 1] = g->range[1];
        }
        if (g->range[2 * j] > g->range[2 * j + 1]) return false;
    }
    return true;
}

Color ramp_sample(const Ramp *g, double u)
{
    u = fmax(g->input[0], fmin(g->input[1], u));
    if (g->power != 1) u = pow(u, g->power);
    double rgb[3];
    for (int j = 0; j < 3; ++j) {
        double v = g->from[j] + u * (g->to[j] - g->from[j]);
        v = fmax(g->range[2 * j], fmin(g->range[2 * j + 1], v));
        rgb[j] = fmax(0, fmin(1, v));
    }
    return (Color){rgb[0], rgb[1], rgb[2]};
}

static bool stops(Gradient *g, File *file, Obj fn, int components)
{
    if (get(file, fn, "FunctionType").num != 3) return ramp_load(&g->ramp, file, fn, components);
    Obj functions = get(file, fn, "Functions");
    double domain[2];
    if (functions.kind != ARRAY || field(fn, "Range").kind || !numbers(get(file, fn, "Domain"), domain, 2) ||
        !(domain[0] < domain[1]))
        return false;
    Lexer s = elements(functions);
    for (;;) {
        Obj part = object(&s);
        if (part.kind == END) break;
        if (g->pieces == RAMP_SEGMENTS || part.kind == INVALID ||
            !ramp_load(g->spans + g->pieces, file, resolve(file, part), components))
            return false;
        ++g->pieces;
    }
    if (!g->pieces || !numbers(get(file, fn, "Bounds"), g->edge + 1, g->pieces - 1) ||
        !numbers(get(file, fn, "Encode"), g->encode, 2 * g->pieces))
        return false;
    g->edge[0] = domain[0];
    g->edge[g->pieces] = domain[1];
    for (int i = 0; i < g->pieces; ++i) {
        if (!(g->edge[i + 1] > g->edge[i]) || fabs(g->edge[i]) > 1e15 || fabs(g->encode[i * 2]) > 1e15 ||
            fabs(g->encode[i * 2 + 1]) > 1e15)
            return false;
    }
    return fabs(domain[1]) <= 1e15;
}

bool gradient_load(Gradient *g, File *file, Obj d)
{
    Obj fn = get(file, d, "Function"), type = get(file, d, "ShadingType");
    Obj space = get(file, d, "ColorSpace");
    int count = name(space, "DeviceGray") ? 1 : name(space, "DeviceRGB") ? 3 : 0;
    *g = (Gradient){.radial = type.num == 3, .domain = {0, 1}};
    if ((type.num != 2 && !g->radial) || field(d, "BBox").kind || !stops(g, file, fn, count)) return false;
    Obj domain = get(file, d, "Domain");
    if (domain.kind && !numbers(domain, g->domain, 2)) return false;
    if (fabs(g->domain[0]) > 1e10 || fabs(g->domain[1]) > 1e10) return false;
    Obj extend = get(file, d, "Extend");
    if (extend.kind) {
        if (extend.kind != ARRAY || item(extend, 2).kind) return false;
        for (int j = 0; j < 2; ++j) {
            Obj v = item(extend, j);
            if (!word(v, "false") && !word(v, "true")) return false;
            g->extend[j] = word(v, "true");
        }
    }
    double v[6];
    int step = g->radial ? 3 : 2;
    if (!numbers(get(file, d, "Coords"), v, 2 * step)) return false;
    for (int j = 0; j < 2 * step; ++j)
        if (fabs(v[j]) > 1e15) return false;
    g->start = (Point){v[0], v[1]};
    g->delta = (Point){v[step] - v[0], v[step + 1] - v[1]};
    double dist2 = g->delta.x * g->delta.x + g->delta.y * g->delta.y;
    if (!g->radial) {
        if (!(dist2 > 1e-24)) return false;
        g->divisor = dist2;
    } else {
        if (v[2] < 0 || v[5] < 0) return false;
        g->radius = v[2];
        g->dr = v[5] - v[2];
        g->divisor = g->dr * g->dr - dist2;
        if (!(g->divisor > 1e-12 * fmax(1e-12, g->dr * g->dr))) return false;
    }
    return true;
}

bool gradient_sample(const Gradient *g, Point p, Color *color)
{
    double x = p.x - g->start.x, y = p.y - g->start.y;
    double dot = x * g->delta.x + y * g->delta.y;
    double t;
    if (!g->radial) t = dot / g->divisor;
    else {
        // Solve |p - C(t)| = R(t). Nesting guarantees one root
        // with nonnegative radius, selected by the sign of dr. Use
        // the conjugate expression when subtraction loses precision.
        double b = dot + g->radius * g->dr;
        double c = x * x + y * y - g->radius * g->radius;
        double r = copysign(sqrt(fmax(0, b * b + g->divisor * c)), g->dr);
        t = b * r > 0 ? c / (b + r) : (r - b) / g->divisor;
    }
    if ((t < 0 && !g->extend[0]) || (t > 1 && !g->extend[1])) return false;
    t = fmax(0, fmin(1, t));
    double u = g->domain[0] + t * (g->domain[1] - g->domain[0]);
    if (g->pieces) {
        int i = 0;
        u = fmin(g->edge[g->pieces], fmax(g->edge[0], u));
        while (i + 1 < g->pieces && u >= g->edge[i + 1]) ++i;
        double v = (u - g->edge[i]) / (g->edge[i + 1] - g->edge[i]);
        const double *e = g->encode + 2 * i;
        *color = ramp_sample(g->spans + i, e[0] + v * (e[1] - e[0]));
    } else *color = ramp_sample(&g->ramp, u);
    return true;
}
