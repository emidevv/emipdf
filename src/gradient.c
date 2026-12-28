// SPDX-License-Identifier: AGPL-3.0-or-later
//
// From the numbers of a shading to colours: PDF functions of every type, the
// colour spaces, and a table that holds a function of one input exactly
// enough to integrate it over a pixel. shade.c has the geometry of types 1
// to 3 and the area of clipped outlines, mesh.c types 4 to 7 and the painters.
#include "gradient.h"
#include "calculator.h"
#include "tint.h"
#include <string.h>

bool (*profile_table)(Bytes, int, int, float *);
struct Press *(*ink_open)(File *, Obj);
void (*ink_color)(struct Press *, const double *, double *);

typedef struct {
    File *file;
    Arena *arena;
    int functions, samples;  // that may still be read
    Formula *loaded;         // the last one, with a list of those before
    Formula **known;         // the same ones by their place in the file
    int count, slots;
} Loader;
enum { MOST_FUNCTIONS = 1 << 21, MOST_SAMPLES = 1 << 25 };  // parts count as functions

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

void lab_range(File *file, Obj space, double range[4])
{
    double v[4];
    int n = number_list(file, get(file, space, "Range"), v, 4);
    for (int i = 0; i < 4; i += 2) {
        bool given = n >= i + 2 && fabs(v[i]) <= 10000 && fabs(v[i + 1]) <= 10000;
        range[i] = given ? fmin(v[i], v[i + 1]) : -100;
        range[i + 1] = given ? fmax(v[i], v[i + 1]) : 100;
    }
}

// ---- Functions ----------------------------------------------------------

enum { FN_INPUTS = MAX_PARTS, FN_DEPTH = 8, FN_ARRAY = -1 };
struct Formula {
    int type, m, n;
    double *domain, *range;  // range is NULL without /Range
    double *encode;
    int *size;  // 0: samples in each dimension
    float *table;
    int *knot, knots;          // where a long table of one input bends
    double power, *from, *to;  // 2
    int parts;                 // 3 and arrays
    Formula **part;
    double *edge;
    Step *code;  // 4
    int steps;
    Bytes text;
    int programs;    // calculators in it
    double effort;   // steps for a point
    Function *fast;  // a calculator or an array of them, for many points at once
    int slots;       // registers for all of its programs
    bool translated, slow;
    Obj origin;
    Formula *before;
};

static bool calculated(const Formula *f, const double *in, double *out)
{
    double v[FN_INPUTS];
    for (int i = 0; i < f->m; ++i) v[i] = limit(in[i], f->domain[2 * i], f->domain[2 * i + 1]);
    return calc_run(f->code, 0, f->steps, v, f->m, out, f->n);
}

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
static int piece_of(const Formula *f, double v)
{
    int lo = 0, hi = f->parts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (v >= f->edge[mid]) lo = mid;
        else hi = mid;
    }
    return lo;
}

static int stitched(const Formula *f, double *x)
{
    double v = limit(*x, f->domain[0], f->domain[1]);
    const int i = piece_of(f, v);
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
    default: ok = calculated(f, in, out);
    }
    if (ok && f->range)
        for (int j = 0; j < f->n; ++j) out[j] = limit(out[j], f->range[2 * j], f->range[2 * j + 1]);
    return ok;
}

// ---- Many points at once ------------------------------------------------
//
// Calculators run translated, by func.c. All other functions are cheap.

static void drop_function(void *f) { function_drop(f); }

// Do all parts calculate from the same inputs?
static bool calculators(const Formula *f)
{
    const Formula *a = f->part[0];
    for (int i = 0; i < f->parts; ++i) {
        const Formula *b = f->part[i];
        if (b->type != 4 || b->n != a->n || memcmp(a->domain, b->domain, 2 * (size_t)f->m * sizeof *a->domain))
            return false;
    }
    return true;
}

// Give the number of registers for all programs of a function. Those of an
// array are translated together, as they often begin alike.
static int translate(Arena *arena, Formula *f)
{
    if (f->translated) return f->slots;
    if (f->type == 4 || (f->type == FN_ARRAY && calculators(f))) {
        int count = f->type == 4 ? 1 : f->parts;
        Formula *const *part = f->type == 4 ? &f : f->part;
        Bytes text[MAX_PARTS];
        double range[2 * MAX_PARTS];
        for (int i = 0; i < count; ++i) {
            text[i] = part[i]->text;
            memcpy(range + 2 * i * part[i]->n, part[i]->range, 2 * (size_t)part[i]->n * sizeof *range);
        }
        f->fast = function_compile_parts(text, count, f->m, f->n, part[0]->domain, range);
        if (f->fast && !attach(arena, f->fast, drop_function)) {
            function_drop(f->fast);
            f->fast = NULL;
        }
    }
    f->translated = true;
    f->slow = f->type == 4 && !f->fast;
    f->slots = function_slots(f->fast);
    for (int i = 0; !f->fast && i < f->parts; ++i) {
        const int need = translate(arena, f->part[i]);
        if (need > f->slots) f->slots = need;
        f->slow |= f->part[i]->slow;
    }
    return f->slots;
}

static bool formula_rows(const Formula *f, Registers *bank, const double *const *in, int count, double *out,
                         int stride);

// Points in the same piece go together, wherever they are.
static bool stitched_rows(const Formula *f, Registers *bank, const double *in, int count, double *out, int stride)
{
    enum { ROOM = 4 * FUNC_LANES };
    double x[FUNC_LANES], group[FUNC_LANES], v[ROOM];
    int piece[FUNC_LANES], at[FUNC_LANES];
    for (int i = 0; i < count; ++i) {
        x[i] = in[i];
        piece[i] = stitched(f, x + i);
    }
    for (int i = 0; i < count; ++i) {
        const int which = piece[i];
        int n = 0;
        for (int j = i; which >= 0 && j < count && (n + 1) * f->n <= ROOM; ++j) {
            if (piece[j] != which) continue;
            group[n] = x[j];
            at[n++] = j;
            piece[j] = -1;
        }
        if (n && !formula_rows(f->part[which], bank, (const double *[]){group}, n, v, f->n)) return false;
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < f->n; ++k) {
                double r = v[j * f->n + k];
                if (f->range) r = limit(r, f->range[2 * k], f->range[2 * k + 1]);
                out[at[j] * stride + k] = r;
            }
    }
    return true;
}

// Take a column for each input and write a row for each point. Give up if a
// program has no result for one of them.
static bool formula_rows(const Formula *f, Registers *bank, const double *const *in, int count, double *out, int stride)
{
    if (f->fast) return evaluate_n(f->fast, bank, in, count, out, stride);
    if (f->type == FN_ARRAY) {
        for (int i = 0, at = 0; i < f->parts; at += f->part[i++]->n)
            if (!formula_rows(f->part[i], bank, in, count, out + at, stride)) return false;
        return true;
    }
    for (int i = 0; f->type == 3 && i < count; i += FUNC_LANES)
        if (!stitched_rows(f, bank, in[0] + i, count - i < FUNC_LANES ? count - i : FUNC_LANES, out + i * stride, stride))
            return false;
    for (int i = 0; f->type != 3 && i < count; ++i) {
        double v[FN_INPUTS];
        for (int k = 0; k < f->m; ++k) v[k] = in[k][i];
        if (!formula(f, v, out + i * stride)) return false;
    }
    return true;
}

// ---- Reading functions --------------------------------------------------

static double *copied(Loader *l, const double *v, int count)
{
    double *p = take(l->arena, (size_t)(count ? count : 1), sizeof *p);
    if (p) memcpy(p, v, (size_t)count * sizeof *p);
    return p;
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
    if ((l->samples -= (int)total) < 0) return false;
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
    const size_t need = (total * (size_t)width + 7) / 8;
    bool ok = decode_front(l->file, d, &data, need) && data.len >= need;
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

// The place of a function among those that are read, which can be empty.
static Formula **known(const Loader *l, Obj d, int m)
{
    const uint64_t key = ((uint64_t)(uintptr_t)d.raw.data + (uint64_t)m) * UINT64_C(0x9e3779b97f4a7c15);
    for (int i = (int)(key >> 40) & (l->slots - 1);; i = (i + 1) & (l->slots - 1)) {
        const Formula *f = l->known[i];
        if (!f || (f->origin.raw.data == d.raw.data && f->origin.raw.len == d.raw.len && f->origin.id == d.id && f->m == m))
            return l->known + i;
    }
}

static bool know(Loader *l, Formula *f, Obj d)
{
    f->origin = d;
    f->before = l->loaded;
    l->loaded = f;
    if (2 * ++l->count <= l->slots) {
        *known(l, d, f->m) = f;
        return true;
    }
    const int slots = l->slots ? 4 * l->slots : 64;
    Formula **place = take(l->arena, (size_t)slots, sizeof *place);
    if (!place) return false;
    for (int i = 0; i < slots; ++i) place[i] = NULL;
    l->known = place;
    l->slots = slots;
    for (; f; f = f->before) *known(l, f->origin, f->m) = f;
    return true;
}

static Formula *formula_read(Loader *l, Obj d, int m, int depth);

// A function can have the same one in many of its parts.
static Formula *formula_load(Loader *l, Obj d, int m, int depth)
{
    d = resolve(l->file, d);
    Formula *f = l->slots ? *known(l, d, m) : NULL;
    if (f) return f;
    f = formula_read(l, d, m, depth);
    return f && know(l, f, d) ? f : NULL;
}

// Read a function with m inputs, or an array of functions that share them.
static Formula *formula_read(Loader *l, Obj d, int m, int depth)
{
    Formula *f = take(l->arena, 1, sizeof *f);
    if (!f || depth > FN_DEPTH || --l->functions < 0) return NULL;
    *f = (Formula){.type = FN_ARRAY, .m = m, .effort = 10};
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
        bool ok = f->n && decode_front(l->file, d, &text, 32u << 20);
        if (ok && calc_parse(&code, bytes(&text))) {
            f->steps = (int)(code.len / sizeof(Step));
            f->effort = f->steps;
            f->programs = 1;
            f->code = take(l->arena, (size_t)f->steps + 1, sizeof(Step));
            if (f->code && code.len) memcpy(f->code, code.data, code.len);
        }
        discard(&code);
        if (f->code && adopt(l->arena, text.data)) {
            f->text = bytes(&text);
            return f;
        }
        discard(&text);
        return NULL;
    }
    case 3:
    case FN_ARRAY: {
        if (list.kind != ARRAY || (f->type == 3 && m != 1)) return NULL;
        Lexer count = elements(list), s = count;
        while (object(&count).kind != END) {
            if (--l->functions < 0) return NULL;
            ++f->parts;
        }
        f->part = take(l->arena, (size_t)f->parts + 1, sizeof *f->part);
        if (!f->parts || !f->part) return NULL;
        int outputs = 0;
        for (int i = 0; i < f->parts; ++i) {
            const Formula *p = f->part[i] = formula_load(l, object(&s), m, depth + 1);
            if (!p || p->type == FN_ARRAY) return NULL;
            if (f->type == 3 && i && p->n != outputs) return NULL;
            outputs = f->type == 3 ? p->n : outputs + p->n;
            if (outputs > MAX_PARTS) return NULL;
            f->programs = (int)fmin((double)f->programs + p->programs, 1 << 20);
            f->effort = f->type == 3 ? fmax(f->effort, p->effort) : f->effort + p->effort;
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
    Formula *tint;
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
static double fixed(const Byte *p) { return calc_signed(big(p)) / 65536; }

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
        Obj g = get(l->file, arg, "Gamma"), m = get(l->file, arg, "Matrix");
        if (number_list(l->file, get(l->file, arg, "WhitePoint"), white, 3) != 3 || !adapted(white, to_display))
            return NULL;
        if (name(type, "Lab")) {
            s->kind = LAB;
            memcpy(s->white, white, sizeof white);
            memcpy(s->matrix, to_display, sizeof to_display);
            lab_range(l->file, arg, s->range);
            return s;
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
        bool ok = decode_front(l->file, arg, &icc, 32u << 20);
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
                                        : table.kind == DICT && decode_front(l->file, table, &b, parts * count)) &&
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
    Loader l = {.file = file, .arena = arena, .functions = MOST_FUNCTIONS, .samples = MOST_SAMPLES};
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
    Loader l = {.file = file, .arena = arena, .functions = MOST_FUNCTIONS, .samples = MOST_SAMPLES};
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

enum { BLOCK = 4 * FUNC_LANES };  // points at once, as many as the widest programs take

void tint_translate(Tint *t, Arena *arena)
{
    int tint = t->space->kind == TINTED ? translate(arena, t->space->tint) : 0;
    t->slots = t->fn ? translate(arena, t->fn) : 0;
    if (tint > t->slots) t->slots = tint;
}

// Behind the registers there is room for the values in between.
Registers *tint_bank(const Tint *t)
{
    const Space *s = t->space;
    int values = (t->fn ? t->fn->n : 0) + (s->kind == TINTED ? s->n + s->tint->n : 0);
    return t->slots ? registers_make(t->slots + BLOCK / FUNC_LANES * values) : NULL;
}

static bool tint_block(const Tint *t, Registers *bank, const double *const *in, int count, float (*rgb)[4])
{
    const Space *s = t->space;
    double *v = registers_at(bank, t->slots);
    int n = t->fn ? t->fn->n : 0;
    if (n && !formula_rows(t->fn, bank, in, count, v, n)) return false;
    if (s->kind == TINTED) {
        double *amount = v + BLOCK * n, *row = amount + BLOCK * s->n;
        const double *column[MAX_PARTS];
        for (int k = 0; k < s->n; ++k) {
            column[k] = amount + k * BLOCK;
            for (int i = 0; i < count; ++i) amount[k * BLOCK + i] = limit(n ? v[i * n + k] : in[k][i], 0, 1);
        }
        n = s->tint->n;
        v = row;
        if (!formula_rows(s->tint, bank, column, count, v, n)) return false;
        s = s->base;
    }
    for (int i = 0; i < count; ++i) {
        double out[3];
        if (!to_rgb(s, v + i * n, out)) return false;
        for (int j = 0; j < 3; ++j) rgb[i][j] = (float)out[j];
    }
    return true;
}

bool tint_row(const Tint *t, Registers *bank, const double *const *in, int count, float (*rgb)[4])
{
    const double *part[MAX_PARTS];
    for (int i = 0, n; i < count; i += n) {
        n = count - i < BLOCK ? count - i : BLOCK;
        for (int k = 0; k < t->inputs; ++k) part[k] = in[k] + i;
        if (bank && tint_block(t, bank, part, n, rgb + i)) continue;
        for (int j = 0; j < n; ++j) {
            double v[MAX_PARTS];
            for (int k = 0; k < t->inputs; ++k) v[k] = part[k][j];
            if (!tint_try(t, v, rgb[i + j])) return false;
        }
    }
    return true;
}

struct Press *tint_press(const Tint *t) { return !t->fn && t->space->kind == TABLE ? t->space->press : NULL; }

// ---- A function of one input as a table ---------------------------------
//
// The table is piecewise linear in RGB, with a jump allowed at every knot.
// Knots stand where the function says so (bounds, samples, comparisons) and
// where a straight line would be too far from the colour.

enum { MAX_MARKS = 1 << 20, MAX_PIECES = 1 << 17, FINEST = 24 };
typedef struct {
    double from, to;
    float a[4], b[4];  // the colours at its ends
} Span;
typedef struct {
    const Tint *tint;
    double lo, hi;  // inputs at 0 and 1
    Pool *pool;
    Registers **bank;  // of each thread, made when it is needed
    double effort;     // steps for a colour, about
    double *mark;      // places to look at, later ascending
    int marks, room, programs;
    Span *open, *done;  // intervals to look into, and pieces of the table
    int opens, dones;
} Draft;
typedef struct {
    double k, c;
} Affine;  // from the input of a function to 0..1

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

// The interpreter takes a hundred times as long for a step.
static double steps_of(const Formula *f) { return f->effort * (f->slow ? 100 : 1); }

static void find_marks(Draft *t, const Formula *f, double lo, double hi, Affine to)
{
    if (t->marks == MAX_MARKS) return;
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
        if (e[0] == e[1]) return;
        double k = (d[1] - d[0]) / (e[1] - e[0]);
        for (int i = 0; i < (f->knots ? f->knots : f->size[0]); ++i) {
            double x = d[0] + ((f->knots ? f->knot[i] : i) - e[0]) * k;
            if (x > lo && x < hi) mark(t, to.k * x + to.c);
        }
    } else if (f->type == 3) {
        for (int i = piece_of(f, lo); i < f->parts && f->edge[i] < hi; ++i) {
            double a = f->edge[i], b = f->edge[i + 1], e = f->encode[2 * i], g = f->encode[2 * i + 1];
            mark(t, to.k * b + to.c);
            if (!(a < b) || e == g) continue;
            double k = (b - a) / (g - e), x0 = e + (fmax(a, lo) - a) / k, x1 = e + (fmin(b, hi) - a) / k;
            find_marks(t, f->part[i], fmin(x0, x1), fmax(x0, x1), (Affine){to.k * k, to.k * (a - e * k) + to.c});
        }
    } else if (f->type == 4) {
        // Sample densely, but no more than a few milliseconds long. A probe
        // looks as far as the next ones, so nothing hides between two.
        const double all = (f->steps + 1.) * t->programs;
        const int n = (int)limit((1 << 22) / all, 16, 2048), more = (int)ceil(limit((1 << 30) / all, 64, 2048) / n);
        double hit[4096], out[MAX_PARTS];
        const int cap = (int)limit((1 << 17) / t->programs / (n + 1.) - more, 2, 4096);
        for (int i = 0; i <= n; ++i) {
            double x = lo + (hi - lo) * i / n;
            Probe p = {.at = x, .reach = 1.01 * (hi - lo) / n, .hit = hit, .cap = cap};
            (void)calc_probe(f->code, f->steps, x, out, f->n, &p);
            for (int j = 0; j < (i < n ? more : 1); ++j) mark(t, to.k * (x + (hi - lo) * j / n / more) + to.c);
            for (int j = 0; j < p.n; ++j)
                if (hit[j] > lo && hit[j] < hi) mark(t, to.k * hit[j] + to.c);
        }
    }
}

typedef struct {
    const Draft *t;
    const double *s;
    float (*rgb)[4];
    int count, size;
} Batch;

static bool batch_part(void *arg, int index, int slot)
{
    const Batch *b = arg;
    const Draft *t = b->t;
    const int from = index * b->size, n = b->count - from < b->size ? b->count - from : b->size;
    double x[BLOCK];
    for (int i = 0; i < n; ++i) x[i] = t->lo + b->s[from + i] * (t->hi - t->lo);
    if (!t->bank[slot]) t->bank[slot] = tint_bank(t->tint);
    return tint_row(t->tint, t->bank[slot], (const double *[]){x}, n, b->rgb + from);
}

static bool colors_at(const Draft *t, const double *s, int count, float (*rgb)[4])
{
    Batch b = {t, s, rgb, count, BLOCK};
    Pool *pool = t->effort * count > 1e6 ? t->pool : NULL;
    if (pool) b.size = (int)limit(ceil(count / (64. * 2 * pool_threads(pool))) * 64, 64, BLOCK);
    return parallel(pool, (count + b.size - 1) / b.size, batch_part, &b);
}

// The intervals between the marks. The ends belong to an interval. Step inside
// by a trifle, so that the other side of a jump is never seen.
static bool first_spans(Draft *t)
{
    const size_t room = (size_t)t->marks + 1;
    double *at = mem_new(2 * room, sizeof *at);
    float (*rgb)[4] = mem_new(2 * room, sizeof *rgb);
    t->open = mem_new(room, sizeof *t->open);
    int n = 0;
    double s = 0;
    for (int i = 0; at && t->open && i <= t->marks; ++i) {
        const double next = i < t->marks ? t->mark[i] : 1, width = next - s, inside = fmin(1e-10, width * 1e-3);
        if (width < 1e-9 && (i < t->marks || n)) continue;
        t->open[n] = (Span){.from = s, .to = next};
        at[2 * n] = s + inside;
        at[2 * n + 1] = next - inside;
        ++n;
        s = next;
    }
    bool ok = n && rgb && colors_at(t, at, 2 * n, rgb);
    for (int i = 0; ok && i < n; ++i) {
        memcpy(t->open[i].a, rgb[2 * i], sizeof *rgb);
        memcpy(t->open[i].b, rgb[2 * i + 1], sizeof *rgb);
    }
    t->opens = n;
    mem_free(at);
    mem_free(rgb);
    return ok;
}

static bool straight(const Span *p, float (*v)[4])
{
    double worst = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            worst = fmax(worst, fabs(p->a[j] + .25 * (i + 1) * (p->b[j] - p->a[j]) - v[i][j]));
    return worst < .001;  // a quarter of a level
}

static Span part_of(const Span *p, float (*v)[4], int from, int to)
{
    const double at[] = {p->from, p->from + .25 * (p->to - p->from), .5 * (p->from + p->to),
                         p->from + .75 * (p->to - p->from), p->to};
    Span q = {.from = at[from], .to = at[to]};
    memcpy(q.a, from ? v[from - 1] : p->a, sizeof q.a);
    memcpy(q.b, to < 4 ? v[to - 1] : p->b, sizeof q.b);
    return q;
}

// The colours of three places in each open interval.
static float (*inner_colors(const Draft *t))[4]
{
    const int n = 3 * t->opens;
    double *at = mem_new((size_t)n, sizeof *at);
    float (*rgb)[4] = mem_new((size_t)n, sizeof *rgb);
    for (int i = 0; at && i < n; ++i) {
        const Span *p = t->open + i / 3;
        at[i] = p->from + .25 * (i % 3 + 1) * (p->to - p->from);
    }
    if (!at || !rgb || !colors_at(t, at, n, rgb)) {
        mem_free(rgb);
        rgb = NULL;
    }
    mem_free(at);
    return rgb;
}

// Halve the intervals until their colours are straight lines, or until they
// are too narrow for any page to show. If a function is smooth nowhere, that
// ends where the table gets large or the time long, everywhere at once.
static bool refine(Draft *t)
{
    const int most = t->marks > MAX_PIECES / 2 ? 2 * t->marks : MAX_PIECES;
    double left = limit(7e10 / t->effort, 1 << 13, 8. * most);
    for (int depth = FINEST; t->opens; --depth) {
        float (*rgb)[4] = inner_colors(t);
        int bent = 0;
        for (int i = 0; rgb && depth && i < t->opens; ++i) bent += !straight(t->open + i, rgb + 3 * i);
        left -= 3. * t->opens;
        const int room = most - t->dones - (t->opens - bent);
        const bool halve = left >= 6. * bent && room >= 8 * bent;
        const int parts = halve || room < 4 * bent ? 1 : 4;
        Span *next = mem_new(2 * (size_t)bent + 1, sizeof *next);
        Span *done = mem_resize(t->done, (size_t)t->dones + (size_t)parts * (size_t)t->opens, sizeof *done);
        if (done) t->done = done;
        const bool ok = rgb && next && done;
        int more = 0;
        for (int i = 0; ok && i < t->opens; ++i) {
            const Span *p = t->open + i;
            const bool whole = !depth || straight(p, rgb + 3 * i);
            if (halve && !whole)
                for (int j = 0; j < 4; j += 2) next[more++] = part_of(p, rgb + 3 * i, j, j + 2);
            else if (whole || parts == 1) t->done[t->dones++] = *p;
            else
                for (int j = 0; j < 4; ++j) t->done[t->dones++] = part_of(p, rgb + 3 * i, j, j + 1);
        }
        mem_free(rgb);
        mem_free(t->open);
        t->open = next;
        t->opens = more;
        if (!ok) return false;
    }
    return true;
}

static int ascending(const void *p, const void *q)
{
    double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}

// Memory for the pieces and the entries that it has.
static bool curve_room(Curve *c, Arena *arena)
{
    const size_t knots = (size_t)c->n + 1;
    c->at = take(arena, knots, sizeof *c->at);
    c->piece = take(arena, knots, sizeof *c->piece);
    c->sum = take(arena, knots, sizeof *c->sum);
    c->twice = take(arena, knots, sizeof *c->twice);
    c->bucket = take(arena, (size_t)c->buckets + 1, sizeof *c->bucket);
    return c->at && c->piece && c->sum && c->twice && c->bucket;
}

bool curve_copy(Curve *c, Arena *arena, const Curve *from)
{
    const size_t knots = (size_t)from->n + 1;
    *c = *from;
    if (!curve_room(c, arena)) return false;
    memcpy(c->at, from->at, knots * sizeof *c->at);
    memcpy(c->piece, from->piece, (knots - 1) * sizeof *c->piece);
    memcpy(c->sum, from->sum, knots * sizeof *c->sum);
    memcpy(c->twice, from->twice, knots * sizeof *c->twice);
    memcpy(c->bucket, from->bucket, ((size_t)c->buckets + 1) * sizeof *c->bucket);
    return true;
}

// Join pieces that lie on one line.
static int join_pieces(Span *p, int n)
{
    int kept = 0;
    for (int i = 0, j; i < n; i = j) {
        const double width = p[i].to - p[i].from;
        double slope[3];
        for (int k = 0; k < 3; ++k) slope[k] = width > 0 ? (p[i].b[k] - p[i].a[k]) / width : 0;
        for (j = i + 1; width > 0 && j < n; ++j) {
            bool same = true;
            for (int k = 0; same && k < 3; ++k) {
                const double a = p[i].a[k] + slope[k] * (p[j].from - p[i].from),
                             b = p[i].a[k] + slope[k] * (p[j].to - p[i].from);
                same = fabs(p[j - 1].b[k] - p[j].a[k]) <= 1e-6 && fabs(p[j].a[k] - a) <= 1e-5 &&
                       fabs(p[j].b[k] - b) <= 1e-5;
            }
            if (!same) break;
        }
        Span joined = p[i];
        joined.to = p[j - 1].to;
        memcpy(joined.b, p[j - 1].b, sizeof joined.b);
        p[kept++] = joined;
    }
    return kept;
}

static bool curve_fill(Curve *c, Arena *arena, const Span *p, int n)
{
    c->n = n;
    c->buckets = 16;
    while (c->buckets < 2 * n && c->buckets < 4096) c->buckets *= 2;
    if (!curve_room(c, arena)) return false;
    for (int j = 0; j < 3; ++j) c->sum[0][j] = c->twice[0][j] = 0;
    for (int i = 0; i < n; ++i) {
        const double w = (i + 1 < n ? p[i + 1].from : 1) - p[i].from;
        c->at[i] = p[i].from;
        for (int j = 0; j < 3; ++j) {
            const double a = c->piece[i].lo[j] = p[i].a[j], b = c->piece[i].hi[j] = p[i].b[j];
            c->sum[i + 1][j] = c->sum[i][j] + .5 * w * (a + b);
            c->twice[i + 1][j] = c->twice[i][j] + w * (c->sum[i][j] + w * (2 * a + b) / 6);
        }
    }
    c->at[n] = 1;
    for (int i = 0, k = 0; k <= c->buckets; ++k) {
        while (i + 1 < n && c->at[i + 1] <= (double)k / c->buckets) ++i;
        c->bucket[k] = i;
    }
    return true;
}

bool curve_build(Curve *c, Arena *arena, const Tint *tint, double lo, double hi, Pool *pool)
{
    Draft t = {.tint = tint, .lo = lo, .hi = hi, .pool = pool};
    const int threads = pool ? pool_threads(pool) : 1;
    const double last = lo + (hi - lo);
    *c = (Curve){0};
    if (!tint_try(tint, &lo, c->end[0]) || !tint_try(tint, &last, c->end[1])) return false;
    if (lo == hi) {
        Span only = {.to = 1};
        memcpy(only.a, c->end[0], sizeof c->end[0]);
        memcpy(only.b, c->end[0], sizeof c->end[0]);
        return curve_fill(c, arena, &only, 1);
    }
    const double k = 1 / (hi - lo);
    t.effort = 10;
    if (tint->space->kind == TINTED) t.effort += steps_of(tint->space->tint);
    if (tint->fn) {
        t.effort += steps_of(tint->fn);
        t.programs = tint->fn->programs;
        find_marks(&t, tint->fn, fmin(lo, hi), fmax(lo, hi), (Affine){k, -lo * k});
    }
    // More than can be kept. Nobody sees such pieces one by one, and at uneven places their colours are right on average.
    for (int i = 0; t.marks == MAX_MARKS && i < MAX_MARKS; ++i) t.mark[i] = (i + fmod(i * .618033988749895, 1)) / MAX_MARKS;
    // A few more, for spaces that bend the colours and for smooth peaks.
    for (int i = 1; i < 16; ++i) mark(&t, i / 16.);
    if (t.marks) qsort(t.mark, (size_t)t.marks, sizeof *t.mark, ascending);
    t.bank = mem_zero((size_t)threads, sizeof *t.bank);
    bool ok = t.bank && first_spans(&t) && refine(&t);
    if (ok) {
        qsort(t.done, (size_t)t.dones, sizeof *t.done, ascending);
        ok = curve_fill(c, arena, t.done, join_pieces(t.done, t.dones));
    }
    for (int i = 0; t.bank && i < threads; ++i) registers_drop(t.bank[i]);
    mem_free(t.bank);
    mem_free(t.mark);
    mem_free(t.open);
    mem_free(t.done);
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

void curve_samples(const Curve *c, const double *s, int n, float *rgba)
{
    double sum[4] = {0};
    if (c->n == 1) {
        double before[4] = {0}, after[4] = {0}, on[4] = {0}, way[4] = {0};
        for (int i = 0; i < n; i += 4)
            for (int j = 0; j < 4; ++j) {
                const double x = s[i + j];
                before[j] += x <= 0 ? 1. : 0.;
                after[j] += x >= 1 ? 1. : 0.;
                on[j] += x == x ? 1. : 0.;
                way[j] += ((x > 0) & (x < 1)) ? x : 0.;
            }
        for (int i = 0; i < 4; ++i) {
            const Piece *p = c->piece;
            for (int j = 0; j < 3; ++j)
                sum[j] += before[i] * c->end[0][j] + after[i] * c->end[1][j] +
                          (on[i] - before[i] - after[i]) * p->lo[j] + way[i] * (p->hi[j] - p->lo[j]);
            sum[3] += on[i];
        }
    }
    for (int i = c->n == 1 ? n : 0; i < n; ++i) {
        float v[3];
        if (isnan(s[i])) continue;
        curve_color(c, s[i], v);
        for (int j = 0; j < 3; ++j) sum[j] += v[j];
        ++sum[3];
    }
    for (int j = 0; j < 4; ++j) rgba[j] = (float)(sum[j] / n);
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

bool shading_endless(File *file, Obj shading)
{
    double type = get(file, shading, "ShadingType").num, v[6];
    int n = type == 2 ? 2 : 3;
    Obj extend = get(file, shading, "Extend");
    if ((type != 2 && type != 3) || field(shading, "BBox").kind || extend.kind != ARRAY ||
        !word(item(extend, 0), "true") || !word(item(extend, 1), "true") ||
        !numbers(get(file, shading, "Coords"), v, 2 * n))
        return false;
    // Between two different points, or two circles one inside the other, and on beyond them.
    double x = v[n] - v[0], y = v[n + 1] - v[1], far = x * x + y * y;
    return n == 2 ? far > 0 : v[2] >= 0 && v[5] >= 0 && (v[5] - v[2]) * (v[5] - v[2]) > far;
}

bool shading_even(File *file, Obj shading, Color *color)
{
    double domain[2] = {0, 1};
    Obj given = get(file, shading, "Domain");
    if (!shading_endless(file, shading) || (given.kind && number_list(file, given, domain, 2) != 2)) return false;
    Arena arena = {0};
    Tint t;
    Curve c;
    float end[2][3];
    bool even = tint_load(&t, &arena, file, shading, 1) && tint_try(&t, domain, end[0]) &&
                tint_try(&t, domain + 1, end[1]) && !memcmp(end[0], end[1], sizeof *end);
    if (even) tint_translate(&t, &arena);
    even = even && curve_build(&c, &arena, &t, domain[0], domain[1], NULL);
    for (int i = 0; even && i < c.n; ++i)
        even = !memcmp(c.piece[i].lo, end, sizeof *end) && !memcmp(c.piece[i].hi, end, sizeof *end);
    if (even) *color = (Color){end[0][0], end[0][1], end[0][2]};
    reset(&arena);
    return even;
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

// The same for a row. Many pixels in turn lie within one straight piece of the curve, or beyond an end of it.
void curve_row(const Curve *c, const Course *v, int n, const bool *extend, float (*out)[4])
{
    typedef float Four __attribute__((vector_size(16)));
    for (int i = 0; i < n;) {
        const double s = v->s[i], reach = v->a[i] + v->b[i];
        double lo = 0, hi = -1, from = 0;
        Four color = {0}, slope = {0};
        if (s + reach <= 0 || s - reach >= 1) {
            const int side = s > .5;
            lo = side ? 1 : -INFINITY;
            hi = side ? INFINITY : 0;
            if (extend[side]) color = (Four){c->end[side][0], c->end[side][1], c->end[side][2], 1};
        } else if (s > 0 && s < 1) {
            const int at = piece_at(c, s);
            const Piece *p = c->piece + at;
            lo = from = c->at[at];
            hi = c->at[at + 1];
            const float part = (float)(1 / (hi - lo));
            color = (Four){p->lo[0], p->lo[1], p->lo[2], 1};
            slope = part * ((Four){p->hi[0], p->hi[1], p->hi[2], 1} - color);
        }
        const int first = i;
        for (; i < n && v->s[i] - (v->a[i] + v->b[i]) >= lo && v->s[i] + (v->a[i] + v->b[i]) <= hi; ++i) {
            const Four w = color + (float)(v->s[i] - from) * slope;
            memcpy(out[i], &w, sizeof w);
        }
        if (i > first) continue;
        if (isfinite(s)) curve_mean(c, s, reach < 1e6 ? v->a[i] : 0, reach < 1e6 ? v->b[i] : 0, extend, out[i]);
        else memset(out[i], 0, sizeof *out);
        ++i;
    }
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
    if (g->pieces == 1 && g->encode[0] == domain[0] && g->encode[1] == domain[1]) {
        // One part that gets its input as it is needs nothing around it.
        g->ramp = g->spans[0];
        g->ramp.input[0] = fmax(g->ramp.input[0], domain[0]);
        g->ramp.input[1] = fmin(g->ramp.input[1], domain[1]);
        g->pieces = 0;
    }
    return fabs(domain[1]) <= 1e15 && g->ramp.input[0] <= g->ramp.input[1];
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
