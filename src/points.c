// SPDX-License-Identifier: AGPL-3.0-or-later
#include "points.h"
#include "fast.h"
#include <float.h>
#include <string.h>

enum { BAND = 4, PACK = 1024, STYLES = 256, SPAN = 32 };
typedef struct {
    double x0, y0, x1, y1;
} Mark;
typedef struct {
    Mark m;
    double dx, dy;
    int n;
} Row;  // n marks in equal steps
enum { ROWS = PACK * sizeof(Mark) / sizeof(Row) };
typedef struct {
    double x, y;
    unsigned style;
} Dot;
typedef struct {
    Color color;
    double width;
} DotStyle;
typedef struct {
    int count;
    DotStyle v[STYLES];
} DotStyles;
struct PointRun {
    struct PointRun *next;
    double lo, hi, left, right;
    int count, cap;
    int first;  // that has not become a path yet
    bool stroke, rows;
    const DotStyles *styles;
    union {
        Mark marks[PACK];
        Dot dots[PACK];
        Row row[ROWS];
    };
};

// Runs begin small: a page may have thousands of short ones.
static PointRun *new_run(Arena *arena, bool stroke, bool rows, const DotStyles *styles, const PointRun *before)
{
    int cap = styles || (before && before->cap >= PACK / 4) ? PACK : before ? 4 * before->cap : 16;
    if (rows && cap > (int)ROWS) cap = ROWS;
    PointRun *r = take(arena, 1, offsetof(PointRun, marks) + (size_t)cap * (rows ? sizeof(Row) : sizeof(Mark)));
    if (!r) return NULL;
    r->cap = cap;
    r->next = NULL;
    r->left = r->lo = INFINITY;
    r->right = r->hi = -INFINITY;
    r->count = r->first = 0;
    r->stroke = stroke;
    r->rows = rows;
    r->styles = styles;
    return r;
}

static void enclose(PointRun *r, double x, double y)
{
    r->lo = fmin(r->lo, y);
    r->hi = fmax(r->hi, y);
    r->left = fmin(r->left, x);
    r->right = fmax(r->right, x);
}

static bool pair(Lexer *s, double *x, double *y) { return quick_number(s, x) && quick_number(s, y); }

static bool mark(Lexer *s, Mark *m, bool *stroke)
{
    if (!pair(s, &m->x0, &m->y0)) return false;
    bool move = quick_op(s, 'm');
    if (!pair(s, &m->x1, &m->y1)) return false;
    if (!move) {
        spaces(s);
        if (s->end - s->p < 3 || s->p[0] != 'r' || s->p[1] != 'e' || !delim(s->p[2])) return false;
        s->p += 2;
        m->x1 += m->x0;
        m->y1 += m->y0;
    } else {
        if (!quick_op(s, 'l')) return false;
        if (quick_op(s, 'S')) {
            *stroke = true;
            return true;
        }
        double x, y, u, v;
        if (!pair(s, &x, &y) || !quick_op(s, 'l') || !pair(s, &u, &v) || !quick_op(s, 'l')) return false;
        if (!((m->x0 == m->x1 && m->y1 == y && x == u && v == m->y0) ||
              (m->y0 == m->y1 && m->x1 == x && y == v && u == m->x0)))
            return false;
        m->x1 = x;
        m->y1 = y;
    }
    quick_op(s, 'h');
    *stroke = false;
    return quick_op(s, 'f') || quick_op(s, 'F');
}

// Long rows of marks in equal steps have texts which only differ in some
// digits. After two marks the text of the next is known, so it is compared
// instead of parsed. Digits step in packed decimal, eight at a time.
enum { HALF = 32, FIELDS = 8 };
typedef uint64_t Text __attribute__((vector_size(HALF)));
typedef struct {
    int end;
    uint64_t value, step, used;
} Field;
#define EACH UINT64_C(0x0101010101010101)

static inline uint64_t eight(const Byte *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    return v;
#else
    return __builtin_bswap64(v);
#endif
}

static inline bool same(double a, double b) { return fabs(a - b) <= 1e-9 * (fabs(a) + fabs(b)) + 1e-10; }

static uint64_t packed(uint64_t n)
{
    uint64_t v = 0;
    for (int i = 0; i < 64; i += 8, n /= 10) v |= n % 10 << i;
    return v;
}

// Two marks lie at a and at b, the second up to the cursor. Count those
// which go on in the same steps, and move the cursor behind them.
static int follow(Lexer *s, const Byte *a, const Byte *b)
{
    int len = (int)(s->p - b), fields = 0;
    if (s->p - b > 2 * HALF || s->p - b < 8 || b - a != s->p - b) return 0;
    Field f[FIELDS];
    union {
        Text v[2];
        Byte b[2 * HALF];
    } text = {{{0}}}, mask = {{{0}}};
    for (int i = 0; i < len;) {
        text.b[i] = b[i];
        mask.b[i] = 0xff;
        if (!digit(b[i])) {
            if (a[i] != b[i]) return 0;
            ++i;
            continue;
        }
        int e = i;
        uint64_t x = 0, y = 0;
        while (e < len && digit(b[e])) {
            if (!digit(a[e])) return 0;
            x = 10 * x + (a[e] - '0');
            y = 10 * y + (b[e] - '0');
            if (++e - i > 15) return 0;
        }
        if (e < len && digit(a[e])) return 0;
        if (x == y) {
            for (; i < e; ++i) {
                text.b[i] = b[i];
                mask.b[i] = 0xff;
            }
            continue;
        }
        if (fields == FIELDS || e - i > 8) return 0;
        uint64_t used = ~UINT64_C(0) >> (64 - 8 * (e - i));
        f[fields++] = (Field){e - 8, packed(y), packed((y + 100000000 - x) % 100000000), used};
        for (; i < e; ++i) text.b[i] = mask.b[i] = 0;
    }
    // If two fields follow the same progression, predict one and
    // verify every digit of the other against it in the same batch.
    bool paired = fields == 2 && f[0].value == f[1].value && f[0].step == f[1].step && f[0].used == f[1].used;
    if (paired) fields = 1;
#if defined(__aarch64__)
    int serial = 0;
#else
    int serial = paired ? 0 : fields;
#endif
    const Byte *p = s->p;
    int n = 0;
    for (int batch = 8; batch && n < 1 << 24;) {
        // Compare eight marks at once, and the last ones singly.
        if (s->end - p < (batch - 1) * len + 2 * HALF) {
            batch = batch > 1;
            continue;
        }
        Text differs = {0};
        uint64_t wrong = 0, value[FIELDS];
        for (int i = 0; i < serial; ++i) value[i] = f[i].value;
        for (int j = 0; j < batch; ++j) {
            const Byte *q = p + j * len;
            if (paired) wrong |= (eight(q + f[0].end) ^ eight(q + f[1].end)) & f[0].used;
            Text v;
            memcpy(&v, q, sizeof v);
            differs |= (v ^ text.v[0]) & mask.v[0];
            if (len > HALF) {
                memcpy(&v, q + HALF, sizeof v);
                differs |= (v ^ text.v[1]) & mask.v[1];
            }
            for (int i = 0; i < serial; ++i) {
                // A digit with its carry overflows its byte from ten on.
                uint64_t t = value[i] + EACH * 0xf6 + f[i].step;
                t -= (t >> 7 & EACH) * 0xf6;
                value[i] = t;
                wrong |= (eight(q + f[i].end) ^ (t | EACH * '0')) & f[i].used;
                wrong |= t & ~f[i].used;
            }
        }
        // Predict each value from the previous input, so eight
        // carries can run independently. The first mismatch rejects
        // the whole group. Unused bytes must still be zero in t.
        for (int i = serial; i < fields; ++i) {
            uint64_t prev = f[i].value, step = EACH * 0xf6 + f[i].step;
#ifdef __clang__
#pragma clang loop unroll_count(8)
#endif
            for (int j = 0; j < batch; ++j) {
                uint64_t t = prev + step;
                t -= (t >> 7 & EACH) * 0xf6;
                prev = (eight(p + j * len + f[i].end) ^ (EACH * '0')) & f[i].used;
                wrong |= t ^ prev;
            }
            value[i] = prev;
        }
        if (wrong | differs[0] | differs[1] | differs[2] | differs[3]) {
            batch = batch > 1;
            continue;
        }
        for (int i = 0; i < fields; ++i) f[i].value = value[i];
        n += batch;
        p += batch * len;
    }
    if (n && p < s->end && !delim(*p)) {
        --n;
        p -= len;
    }
    s->p = p;
    return n;
}

// All marks from the cursor on, up to anything else. Moves the cursor.
static PointRun *collect(Arena *arena, Lexer *s, bool *stroke)
{
    Lexer q = *s;
    PointRun *first = NULL, *run = NULL;
    Row r = {.n = 1};
    Mark last = {0};
    const Byte *before = NULL;
    double dx = INFINITY, dy = INFINITY;
    bool line;
    while (mark(&q, &r.m, &line)) {
        if (first && line != *stroke) break;
        // Two equal steps are enough to look for a row of them.
        r.dx = r.m.x0 - last.x0;
        r.dy = r.m.y0 - last.y0;
        r.n = 1;
        if (before && same(r.dx, dx) && same(r.dy, dy) && same(r.m.x1 - last.x1, dx) && same(r.m.y1 - last.y1, dy))
            r.n += follow(&q, before, s->p);
        bool rows = r.n > 1;
        dx = before && !rows ? r.dx : INFINITY;
        dy = r.dy;
        last = r.m;
        before = rows ? NULL : s->p;
        if (!run || run->count == run->cap || (rows && !run->rows)) {
            PointRun *t = new_run(arena, line, rows, NULL, run);
            if (!t) return first;
            if (run) run->next = t;
            else {
                first = t;
                *stroke = line;
            }
            run = t;
        }
        if (run->rows) run->row[run->count++] = r;
        else run->marks[run->count++] = r.m;
        enclose(run, r.m.x0, r.m.y0);
        enclose(run, r.m.x1, r.m.y1);
        if (rows) {
            enclose(run, r.m.x0 + (r.n - 1) * r.dx, r.m.y0 + (r.n - 1) * r.dy);
            enclose(run, r.m.x1 + (r.n - 1) * r.dx, r.m.y1 + (r.n - 1) * r.dy);
        }
        *s = q;
    }
    return first;
}

// Marks found ahead of the interpreter by another thread, in the order of
// the text. They are used if the interpreter comes to the very same place,
// where it would find the same marks. Otherwise they are dropped.
typedef struct Find {
    struct Find *next;
    size_t from, to;
    PointRun *run;
    bool stroke;
} Find;

bool points_ahead(void *arg, int index, int slot)
{
    (void)slot;
    PointsAhead *a = (PointsAhead *)arg + index;
    const Byte *text = a->text.data, *end = text + a->text.len;
    // The last word may go on in the next piece of text.
    while (end > text && !white(end[-1])) --end;
    if (end > text) --end;
    Find **to = &a->first;
    size_t lost = 0;
    for (Lexer s = {text + a->from < end ? text + a->from : end, end}; s.p < end;) {
        while (s.p < end && white(*s.p)) ++s.p;
        const Byte *from = s.p;
        bool stroke = false;
        PointRun *run = collect(&a->arena, &s, &stroke);
        if (run) {
            Find *f = take(&a->arena, 1, sizeof *f);
            if (!f) break;
            *f = (Find){NULL, (size_t)(from - text), (size_t)(s.p - text), run, stroke};
            *to = f;
            to = &f->next;
            continue;
        }
        // Try again behind the next operator, but not for long.
        const Byte *p = from;
        while (p < end && ((Byte)((*p | 32) - 'a') > 25 || (p > from && p[-1] == '/'))) ++p;
        while (p < end && !delim(*p)) ++p;
        lost += (size_t)(p - from);
        if (lost > 65536 + (size_t)(p - text) / 8) break;
        s.p = p;
    }
    return true;
}

bool points_sample(Bytes text)
{
    PointsAhead a = {.text = text};
    size_t marks = 0;
    points_ahead(&a, 0, 0);
    for (const Find *f = a.first; f; f = f->next) marks += f->to - f->from;
    reset(&a.arena);
    return marks > text.len / 2;
}

PointRun *points_scan(Arena *arena, Lexer *s, bool *stroke, Matrix ctm, Pen pen, bool continuing, PointsAhead *ahead)
{
    // A packet costs one array of PACK entries. Check a prefix of
    // actual small marks before reserving it, independent of the total
    // content size or the presence of unrelated clip operators.
    if (!axial(ctm)) return NULL;
    Lexer test = *s;
    // Once a run is open, a change between boxes and strokes or a
    // packet boundary must not split the common coverage calculation.
    for (int i = 0; i < (continuing ? 1 : 32); ++i) {
        Mark m;
        bool line;
        if (!mark(&test, &m, &line)) return NULL;
        double sx = fabs(ctm.a) + fabs(ctm.b), sy = fabs(ctm.c) + fabs(ctm.d);
        if ((line && (pen.width <= 0 || !sy || fabs(sx / sy - 1) > 1e-10)) ||
            fabs(m.x0 - m.x1) * sx + fabs(m.y0 - m.y1) * sy + (line ? sx * pen.width : 0) > SPAN)
            return NULL;
    }
    if (ahead) {
        size_t at = (size_t)(s->p - ahead->text.data);
        while (ahead->first && ahead->first->from < at) ahead->first = ahead->first->next;
        const Find *f = ahead->first;
        if (f && f->from == at) {
            ahead->first = f->next;
            s->p += f->to - f->from;
            *stroke = f->stroke;
            return f->run;
        }
    }
    return collect(arena, s, stroke);
}

static double dot_radius(Matrix m, DotStyle s) { return .5 * (fabs(m.a) + fabs(m.b)) * s.width; }

static bool dot_command(Lexer *s, DotStyle *style, int *space, Dot *dot)
{
    // One or more style changes, followed by a zero-length straight stroke.
    for (int i = 0; i <= 4; ++i) {
        double a, b, c;
        if (!quick_number(s, &a)) return false;
        if (quick_op(s, 'w')) {
            if (!(a > 0 && a < 1e30)) return false;
            style->width = a;
        } else if (quick_op(s, 'G')) {
            if (!(a >= 0 && a <= 1)) return false;
            style->color = (Color){a, a, a};
            *space = 1;
        } else {
            if (!quick_number(s, &b)) return false;
            if (quick_op(s, 'm')) {
                double x, y;
                if (!i || !style->width || !pair(s, &x, &y) || a != x || b != y || !quick_op(s, 'l') ||
                    !quick_op(s, 'S'))
                    return false;
                *dot = (Dot){x, y, 0};
                return true;
            }
            if (!quick_number(s, &c) || a < 0 || a > 1 || b < 0 || b > 1 || c < 0 || c > 1) return false;
            spaces(s);
            if (s->end - s->p < 3 || s->p[0] != 'R' || s->p[1] != 'G' || !delim(s->p[2])) return false;
            s->p += 2;
            *space = 3;
            style->color = (Color){a, b, c};
        }
    }
    return false;
}

static int style_id(DotStyles *styles, DotStyle value)
{
    for (int i = 0; i < styles->count; ++i) {
        DotStyle s = styles->v[i];
        if (value.width == s.width && value.color.r == s.color.r && value.color.g == s.color.g &&
            value.color.b == s.color.b)
            return i;
    }
    if (styles->count == STYLES) return -1;
    styles->v[styles->count] = value;
    return styles->count++;
}

PointRun *points_dots(Arena *arena, Lexer *s, double *width, Color *color, int *space)
{
    enum { MIN = 16 };
    DotStyle style = {*color, *width};
    int channels = 0;
    Lexer q = *s;
    Dot prefix[MIN];
    DotStyles candidate;
    candidate.count = 0;
    for (int i = 0; i < MIN; ++i) {
        if (!dot_command(&q, &style, &channels, prefix + i)) return NULL;
        prefix[i].style = (unsigned)style_id(&candidate, style);
    }
    DotStyles *styles = take(arena, 1, sizeof *styles);
    if (!styles) return NULL;
    styles->count = candidate.count;
    memcpy(styles->v, candidate.v, (size_t)candidate.count * sizeof *styles->v);
    PointRun *first = NULL, *run = NULL;
    for (size_t i = 0;; ++i) {
        Dot d;
        DotStyle next = style;
        int new_space = channels;
        if (i < MIN) d = prefix[i];
        else {
            if (!dot_command(&q, &next, &new_space, &d)) break;
            int id = style_id(styles, next);
            if (id < 0) break;
            d.style = (unsigned)id;
        }
        if (!run || run->count == PACK) {
            PointRun *r = new_run(arena, true, false, styles, NULL);
            if (!r) break;
            if (run) run->next = r;
            else first = r;
            run = r;
        }
        run->dots[run->count++] = d;
        enclose(run, d.x, d.y);
        style = next;
        channels = new_space;
        *s = q;
    }
    if (!first) return NULL;
    *width = style.width;
    *color = style.color;
    *space = channels;
    return first;
}

static inline Mark mark_of(const PointRun *r, int j)
{
    if (r->rows) return r->row[j].m;
    if (!r->styles) return r->marks[j];
    return (Mark){r->dots[j].x, r->dots[j].y, r->dots[j].x, r->dots[j].y};
}

int points_count(const PointRun *run, int most)
{
    enum { DOT = 256 };
    int n = 0;
    for (const PointRun *r = run; r; r = r->next)
        for (int j = 0; j < r->count; ++j)
            if ((n += r->rows ? r->row[j].n : r->styles ? DOT : 1) > most) return 0;
    return n;
}

// Do two marks lie on each other for a good part?
static bool on_top(Mark a, Mark b, bool stroke, double width)
{
    double ax = a.x1 - a.x0, ay = a.y1 - a.y0, bx = b.x1 - b.x0, by = b.y1 - b.y0;
    if (!stroke) {
        const double w = fmin(fmax(a.x0, a.x1), fmax(b.x0, b.x1)) - fmax(fmin(a.x0, a.x1), fmin(b.x0, b.x1));
        const double h = fmin(fmax(a.y0, a.y1), fmax(b.y0, b.y1)) - fmax(fmin(a.y0, a.y1), fmin(b.y0, b.y1));
        return w > 0 && h > 0 && 4 * w * h > fmin(fabs(ax * ay), fabs(bx * by));
    }
    // Lines side by side: the middle of the shorter one is not far from the other.
    const double la = ax * ax + ay * ay, lb = bx * bx + by * by, across = ax * by - ay * bx;
    if (lb > la) return on_top(b, a, true, width);
    if (across * across > .1 * la * lb) return false;
    double x = .5 * (b.x0 + b.x1) - a.x0, y = .5 * (b.y0 + b.y1) - a.y0,
           along = la > 0 ? fmin(1, fmax(0, (x * ax + y * ay) / la)) : 0;
    x -= along * ax;
    y -= along * ay;
    return x * x + y * y <= .5 * width * width;
}

static inline Row row_of(const PointRun *r, int j) { return r->rows ? r->row[j] : (Row){.m = mark_of(r, j), .n = 1}; }

static inline Mark in_row(const Row *w, int k)
{ return (Mark){w->m.x0 + k * w->dx, w->m.y0 + k * w->dy, w->m.x1 + k * w->dx, w->m.y1 + k * w->dy}; }

static inline double width_of(const PointRun *r, int j, double width)
{ return r->styles ? r->styles->v[r->dots[j].style].width : width; }

static uint64_t place_key(Mark m)
{
    uint64_t v[4], key = 0;
    if (m.x0 > m.x1 || (m.x0 == m.x1 && m.y0 > m.y1)) m = (Mark){m.x1, m.y1, m.x0, m.y0};
    memcpy(v, &m, sizeof v);
    for (int i = 0; i < 4; ++i) key = (key ^ v[i] ^ v[i] >> 32) * UINT64_C(0xff51afd7ed558ccd);
    return key;
}

// Put a key into a table of what was seen, which never gets full. Was it there?
static inline bool noted(uint32_t *seen, int slots, uint64_t key)
{
    const uint32_t mine = (uint32_t)key | 1;
    int at = (int)((key >> 40) % slots);
    while (seen[at] && seen[at] != mine) at = at + 1 < slots ? at + 1 : 0;
    const bool there = seen[at] == mine;
    seen[at] = mine;
    return there;
}

// A run of separate opaque disks can cover a cell completely. Painting their
// average opacities in turn would still let the colour underneath show through.
bool points_touch(const PointRun *run, double width, bool layer)
{
    enum { LOOK = 128, SLOTS = 4 * LOOK };
    if (!(width > 0) || !run->stroke || run->styles) return false;
    uint32_t seen[SLOTS] = {0};
    Mark last = {0};
    int n = 0, close = 0;
    for (const PointRun *r = run; r; r = r->next)
        for (int j = 0; j < r->count; ++j) {
            const Row w = row_of(r, j);
            // A line mixed in with the dots still needs its own joins.
            if (w.m.x0 != w.m.x1 || w.m.y0 != w.m.y1) return false;
            for (int k = 0; k < w.n && n < LOOK; ++k) {
                const Mark m = in_row(&w, k);
                if (noted(seen, SLOTS, place_key(m))) return false;
                if (n && hypot(m.x0 - last.x0, m.y0 - last.y0) < width) ++close;
                last = m;
                ++n;
            }
        }
    // A buffer boundary can leave just a few disks from an open layer.
    // Finish them with their neighbours to avoid compositing twice.
    return layer || (n >= 16 && 2 * close >= n);
}

bool points_joined(const PointRun *run, double scale)
{
    enum { LOOK = PACK, SLOTS = 8 * LOOK };
    if (run->stroke) return false;
    Mark v[LOOK];
    uint32_t seen[SLOTS] = {0};
    int n = 0, looked = 0, shared = 0;
    double wide = INFINITY, tall = INFINITY;
    for (const PointRun *r = run; r && looked < LOOK; r = r->next)
        for (int j = 0; j < r->count && looked < LOOK; ++j) {
            const Row w = row_of(r, j);
            // One that is painted again shares its corners with itself.
            for (int k = 0; k < w.n && looked < LOOK; ++k, ++looked)
                if (!noted(seen, SLOTS, place_key(v[n] = in_row(&w, k)))) ++n;
            wide = fmin(wide, fabs(w.m.x1 - w.m.x0));
            tall = fmin(tall, fabs(w.m.y1 - w.m.y0));
        }
    // Fewer are a single path anyway.
    if (looked < LOOK) return false;
    // Places are the same up to a sixteenth of the smallest box, and of a pixel.
    memset(seen, 0, sizeof seen);
    for (int i = 0; i < 4 * n; ++i) {
        const double x = (i & 1 ? v[i / 4].x1 : v[i / 4].x0) * 16 * fmax(scale, 1 / wide),
                     y = (i & 2 ? v[i / 4].y1 : v[i / 4].y0) * 16 * fmax(scale, 1 / tall);
        if (!(fabs(x) < 1e15 && fabs(y) < 1e15)) return false;
        shared += noted(seen, SLOTS, ((uint64_t)llround(x) * UINT64_C(0x9e3779b97f4a7c15) ^ (uint64_t)llround(y)) *
                                         UINT64_C(0xff51afd7ed558ccd));
    }
    return 8 * shared > n;
}

// How many of the next marks have one pen and colour, and are neither on top of one of the last
// few nor drawn before? At most a pack.
static int alike(const PointRun *r, double width, double unit)
{
    enum { SLOTS = 2 * PACK, LAST = 4 };
    uint32_t seen[SLOTS] = {0};
    int n = 0;
    Mark last[LAST];
    for (const unsigned style = r->styles ? r->dots[r->first].style : 0; r; r = r->next)
        for (int j = r->first; j < r->count; ++j) {
            const Row w = row_of(r, j);
            if (r->styles && r->dots[j].style != style) return n;
            for (int k = 0; k < w.n; ++k, ++n) {
                const Mark m = in_row(&w, k);
                // The prefix check in points_scan only sees the first few marks. A long
                // stroke later in the run still needs its own pen and its own endpoints.
                if (unit > 0 && (fabs(m.x1 - m.x0) + fabs(m.y1 - m.y0) + width) * unit > SPAN)
                    return n ? n : 1;
                if (n == PACK || noted(seen, SLOTS, place_key(m))) return n;
                for (int i = 0; i < n && i < LAST; ++i)
                    if (on_top(m, last[i], r->stroke, width_of(r, j, width))) return n;
                last[n % LAST] = m;
            }
        }
    return n;
}

bool points_whole(const PointRun *run) { return !run->first; }

int points_next(Arena *arena, PointRun **run, Path *path, Pen *pen, Color *color, double unit)
{
    PointRun *r = *run;
    const int points = r->stroke ? 2 : 5, all = alike(r, pen ? pen->width : 0, unit);
    if (r->styles) {
        const DotStyle *style = r->styles->v + r->dots[r->first].style;
        pen->width = style->width;
        *color = style->color;
    }
    Vertex *v = take(arena, (size_t)all * points, sizeof *v);
    if (!v) return 0;
    *path = (Path){v, all * points};
    for (int n = all, k; n; n -= k) {
        Row w = r->rows ? r->row[r->first] : (Row){.m = mark_of(r, r->first), .n = 1};
        for (k = 0; k < w.n && k < n; ++k) {
            double x = w.m.x0 + k * w.dx, y = w.m.y0 + k * w.dy, z = w.m.x1 + k * w.dx, h = w.m.y1 + k * w.dy;
            if (r->stroke) {
                *v++ = (Vertex){{x, y}, MOVE};
                *v++ = (Vertex){{z, h}, LINE};
                continue;
            }
            // All around the same way, so that none takes away from another.
            double left = fmin(x, z), right = fmax(x, z), low = fmin(y, h), high = fmax(y, h);
            *v++ = (Vertex){{left, low}, MOVE};
            *v++ = (Vertex){{right, low}, LINE};
            *v++ = (Vertex){{right, high}, LINE};
            *v++ = (Vertex){{left, high}, LINE};
            *v++ = (Vertex){{left, low}, CLOSE};
        }
        if (k < w.n) {
            double dx = k * w.dx, dy = k * w.dy;
            r->row[r->first] = (Row){{w.m.x0 + dx, w.m.y0 + dy, w.m.x1 + dx, w.m.y1 + dy}, w.dx, w.dy, w.n - k};
        } else if (++r->first == r->count) r = r->next;
    }
    *run = r;
    return all;
}

typedef struct {
    Matrix ctm;
    Box bounds;
    int cap;
    double radius;
    const PointRun *run;
    const Color *palette;
} Style;

// Visit opaque marks front to back. Each scan line stores the still
// unpainted pieces of each pixel. Subtraction is continuous in x, so
// even coincident strokes consume a particular interval only once.
// Closed pixels are skipped by links to the next open one.
typedef struct Gap {
    double a, b;
    struct Gap *next;
} Gap;
typedef double Sum __attribute__((vector_size(32), aligned(16)));  // r, g, b and covered width
typedef struct {
    double r, g, b, covered;
} Pixel;
// The last stretch on each scan line of a band waits here. The next one mostly
// overlaps it and has the same ink: then the two are cut as one.
enum { MAX_RATE = 96, LINES = BAND * MAX_RATE };
typedef struct {
    double a[LINES], b[LINES];
    int64_t ink[LINES];
    Color color[LINES];
} Late;
enum { DISKS = 8 };
typedef struct {
    double x, y, r;
    Color ink;
} Disk;
typedef struct {
    int n;
    Disk d[DISKS];
} DiskCell;
typedef struct {
    int w, rate;
    uint16_t *link;     // per scan line and pixel: WHOLE, TORN, or closed: go on so much further right
    Gap *gaps, *spare;  // what is left of the torn ones
    Sum *pixels;
    Late *late;
    Color ink;  // of the last mark, and how many times it has changed
    int64_t inks;
    DiskCell *cells;
    Arena arena;
} Canvas;
typedef struct {
    int style, row;
} Visit;  // one row or mark of a run, or -1 for all of them
typedef struct {
    Frame *im;
    int n, rate;
    Style *style;
    Canvas *scratch;
    bool sparse;
    Visit *visit;  // in paint order for each band
    int *start;
} Marks;

enum { WHOLE = 0, TORN = 0xffff, FAR = 0xfffe };

// The next pixel from x on which is not closed. Shortens the way there.
static inline int find(uint16_t *link, int x)
{
    int y = x;
    while (link[y] != WHOLE && link[y] != TORN) y += link[y];
    while (x < y) {
        int next = x + link[x];
        link[x] = (uint16_t)(y - x < FAR ? y - x : FAR);
        x = next;
    }
    return y;
}

// Subtract a stretch from a pixel. Returns the width it still had there.
static inline double tear(Canvas *c, Gap *p, double a, double b)
{
    double width = 0;
    while (p && p->a < b) {
        if (p->b <= a) {
            p = p->next;
            continue;
        }
        double l = a > p->a ? a : p->a, r = b < p->b ? b : p->b;
        width += r - l;
        if (l > p->a) {
            if (r < p->b) {
                Gap *t = c->spare;
                if (t) c->spare = t->next;
                else if (!(t = take(&c->arena, 1, sizeof *t))) return -1;
                *t = (Gap){r, p->b, p->next};
                p->next = t;
            }
            p->b = l;
            p = p->next;
        } else if (r < p->b) {
            p->a = r;
            break;
        } else if (p->next) {
            Gap *t = p->next;
            *p = *t;
            t->next = c->spare;
            c->spare = t;
        } else {
            p->a = p->b = INFINITY;  // nothing left
            break;
        }
    }
    return width;
}

static inline bool cut(Canvas *c, int scan, double a, double b, Color color)
{
    if (!(a < b)) return true;
    size_t at = (size_t)scan * (c->w + 1);
    uint16_t *link = c->link + at;
    Gap *gaps = c->gaps + at;
    Sum *pixels = c->pixels + (size_t)(scan / c->rate) * c->w, ink = {color.r, color.g, color.b, 1};
    for (int x = find(link, (int)a); x < b; x = find(link, x)) {
        if (link[x] == WHOLE) {
            if (a <= x && b >= x + 1) {
                int first = x, last = (int)b;
                do {
                    pixels[x] += ink;
                    link[x++] = 1;
                } while (x < last && link[x] == WHOLE);
                link[first] = (uint16_t)(x - first < FAR ? x - first : FAR);
                continue;
            }
            link[x] = TORN;
            gaps[x] = (Gap){x, x + 1, NULL};
        }
        double width = tear(c, gaps + x, a > x ? a : x, b < x + 1 ? b : x + 1);
        if (width < 0) return false;
        pixels[x] += ink * width;
        if (gaps[x].a == INFINITY) link[x] = 1;
        else ++x;
    }
    return true;
}

static bool lay(Canvas *c, int scan, double a, double b)
{
    Late *t = c->late;
    if (!(a < b)) return true;
    if (a <= t->b[scan] && b >= t->a[scan] && t->ink[scan] == c->inks) {
        if (a < t->a[scan]) t->a[scan] = a;
        if (b > t->b[scan]) t->b[scan] = b;
        return true;
    }
    bool ok = cut(c, scan, t->a[scan], t->b[scan], t->color[scan]);
    t->a[scan] = a;
    t->b[scan] = b;
    t->ink[scan] = c->inks;
    t->color[scan] = c->ink;
    return ok;
}

static inline int line(double v, int lo, int hi) { return v <= lo ? lo : v >= hi ? hi : (int)ceil(v - .5); }

// A dot has its stretches on many scan lines worked out side by side.
static bool dot(Canvas *c, Box clip, Point p, double r, int row, int first, int last)
{
    if (p.x - r >= clip.x1 || p.x + r <= clip.x0) return true;
    first = line((p.y - r - row) * c->rate, first, last);
    int n = line((p.y + r - row) * c->rate, first, last) - first;
    double delta = 1. / c->rate, square[LINES], a[LINES], b[LINES];
    for (int j = 0; j < n; ++j) {
        double y = row + (first + j + .5) * delta - p.y, w = r * r - y * y;
        square[j] = w > 0 ? w : 0;
    }
    for (int j = 0; j < n; ++j) {
        double w = sqrt(square[j]), left = p.x - w, right = p.x + w;
        a[j] = left > clip.x0 ? left : clip.x0;
        b[j] = right < clip.x1 ? right : clip.x1;
    }
    double *from = c->late->a + first, *to = c->late->b + first;
    const int64_t *ink = c->late->ink + first;
    int64_t apart = 0;
    for (int j = 0; j < n; ++j) apart |= (a[j] > to[j]) | (b[j] < from[j]) | (a[j] >= b[j]) | (ink[j] != c->inks);
    if (apart) {
        for (int j = 0; j < n; ++j)
            if (!lay(c, first + j, a[j], b[j])) return false;
        return true;
    }
    for (int j = 0; j < n; ++j) {
        from[j] = a[j] < from[j] ? a[j] : from[j];
        to[j] = b[j] > to[j] ? b[j] : to[j];
    }
    return true;
}

// Intersect the horizontal line at y with a stroke's straight part.
// Coordinates in the pen frame must meet both linear inequalities.
static inline bool constraint(double a, double b, double min, double max, double *l, double *r)
{
    if (!a) return b >= min && b <= max;
    double x = (min - b) / a, u = (max - b) / a;
    *l = fmax(*l, fmin(x, u));
    *r = fmin(*r, fmax(x, u));
    return *r > *l;
}

typedef struct {
    Point p, q;
    double r, dx, dy, d2, extent, pad, left, right, top, bottom;
    bool round;
} Shape;

static bool shape(Shape *m, Point p, Point q, double r, int cap)
{
    double dx = q.x - p.x, dy = q.y - p.y, d2 = dx * dx + dy * dy;
    r = .5 * visible_width(2 * r, 1, fmax(fabs(dx), fabs(dy)));
    bool round = cap == 1;
    double extent = (dx && dy) || !round ? r * sqrt(d2) : 0, margin = cap == 2 ? r * 1.415 : r;
    *m = (Shape){p,
                 q,
                 r,
                 dx,
                 dy,
                 d2,
                 extent,
                 cap == 2 ? extent : 0,
                 fmin(p.x, q.x) - margin,
                 fmax(p.x, q.x) + margin,
                 fmin(p.y, q.y) - margin,
                 fmax(p.y, q.y) + margin,
                 round};
    return fabs(dx) + fabs(dy) + 2 * r <= SPAN;
}

// A run can go on with a mark much longer than the ones in the prefix.
// Check them all now, before scheduling any painting of the page.
bool points_fit(const PointRun *run, Matrix t, Pen pen)
{
    const double width = run->stroke ? (fabs(t.a) + fabs(t.b)) * pen.width * .5 : 0;
    for (; run; run = run->next)
        for (int i = 0; i < run->count; ++i) {
            const Mark d = mark_of(run, i);
            const double r = run->styles ? dot_radius(t, run->styles->v[run->dots[i].style]) : width;
            Shape one;
            if (!shape(&one, map(t, d.x0, d.y0), map(t, d.x1, d.y1), r, pen.cap)) return false;
        }
    return true;
}

// The stretch of the horizontal line at y inside a mark.
static inline bool across(const Shape *m, double y, double *from, double *to)
{
    double a = m->left, b = m->right, r = m->r;
    if (!r) {
        *from = a;
        *to = b;
        return y >= m->top && y < m->bottom;
    }
    Point p = m->p, q = m->q;
    if (m->round && (!m->dx || !m->dy)) {
        double h = fmax(0, fmax(p.y, q.y) - y - fabs(m->dy));
        h = fmax(h, y - fmax(p.y, q.y));
        if (h >= r) return false;
        double width = sqrt(r * r - h * h);
        a = fmin(p.x, q.x) - width;
        b = fmax(p.x, q.x) + width;
    } else {
        double l = a - p.x, h = b - p.x;
        if (constraint(m->dx, (y - p.y) * m->dy, -m->pad, m->d2 + m->pad, &l, &h) &&
            constraint(m->dy, -(y - p.y) * m->dx, -m->extent, m->extent, &l, &h)) {
            a = l + p.x;
            b = h + p.x;
        } else {
            a = m->right;
            b = m->left;
        }
        if (m->round)
            for (int k = 0; k < 2; ++k) {
                Point t = k ? q : p;
                double w2 = r * r - (y - t.y) * (y - t.y);
                if (w2 <= 0) continue;
                double width = sqrt(w2);
                a = fmin(a, t.x - width);
                b = fmax(b, t.x + width);
            }
    }
    *from = a;
    *to = b;
    return a < b;
}

// Paint n equal marks in even steps. On a scan line their stretches are
// the same but for a shift, and where they overlap they are one.
static bool stamp(Canvas *c, const Style *s, const Shape *m, Point step, int n, Color ink, int row, int first, int last)
{
    if (m->r && !m->round && !m->dx && !m->dy) return true;
    if (ink.r != c->ink.r || ink.g != c->ink.g || ink.b != c->ink.b) {
        c->ink = ink;
        ++c->inks;
    }
    if (n == 1 && m->r && !m->dx && !m->dy) return dot(c, s->bounds, m->p, m->r, row, first, last);
    double x0 = s->bounds.x0, x1 = s->bounds.x1, wide = (n - 1) * step.x, high = (n - 1) * step.y;
    if (m->left + fmin(0, wide) >= x1 || m->right + fmax(0, wide) <= x0) return true;
    int from = line((m->top + fmin(0, high) - row) * c->rate, first, last);
    int to = line((m->bottom + fmax(0, high) - row) * c->rate, first, last);
    double delta = 1. / c->rate;
    for (int j = from; j < to; ++j) {
        double y = row + (j + .5) * delta, a, b;
        if (!step.y) {
            if (!across(m, y, &a, &b)) continue;
            if (n == 1 || b - a >= fabs(step.x)) {
                if (!lay(c, j, fmax(x0, a + fmin(0, wide)), fmin(x1, b + fmax(0, wide)))) return false;
            } else
                for (int i = 0; i < n; ++i)
                    if (!lay(c, j, fmax(x0, a + i * step.x), fmin(x1, b + i * step.x))) return false;
            continue;
        }
        double u = (y - m->top) / step.y, v = (y - m->bottom) / step.y, l = INFINITY, h = -INFINITY;
        int k = (int)fmin(n - 1, ceil(fmax(u, v)));
        for (int i = (int)fmax(0, floor(fmin(u, v))); i <= k; ++i) {
            if (!across(m, y - i * step.y, &a, &b)) continue;
            a += i * step.x;
            b += i * step.x;
            if (a <= h && b >= l) {
                l = fmin(l, a);
                h = fmax(h, b);
                continue;
            }
            if (!lay(c, j, fmax(x0, l), fmin(x1, h))) return false;
            l = a;
            h = b;
        }
        if (!lay(c, j, fmax(x0, l), fmin(x1, h))) return false;
    }
    return true;
}

// Find the bands of each row, and of each mark unless all of a run lie close
// together: no band should have to look at the marks of others. Without a list
// only count them. False if a mark in a row is too large for this layer,
// wherever it is.
static bool visits(const Marks *m, int *count, Visit *visit)
{
    int last = (m->im->h - 1) / BAND;
    for (int i = 0; i < m->n; ++i) {
        const Style *s = m->style + i;
        const PointRun *r = s->run;
        Matrix t = s->ctm;
        if (!nonempty(s->bounds)) continue;
        double pad = s->radius ? 1.5 * fmax(s->radius, .5 * THINNEST) : 0;
        double reach = fabs(t.b * (r->right - r->left)) + fabs(t.d * (r->hi - r->lo)) + 2 * pad;
        bool apart = r->rows || reach > 4 * BAND + 4 * pad;
        for (int j = apart ? 0 : -1, end = apart ? r->count : 0; j < end; ++j) {
            Mark d = j < 0 ? (Mark){r->left, r->lo, r->right, r->hi} : mark_of(r, j);
            double a = t.b * d.x0 + t.d * d.y0 + t.f, b = t.b * d.x1 + t.d * d.y1 + t.f, far = 0;
            if (r->rows) {
                far = (r->row[j].n - 1) * (t.b * r->row[j].dx + t.d * r->row[j].dy);
                Shape one;
                if (!shape(&one, map(t, d.x0, d.y0), map(t, d.x1, d.y1), s->radius, s->cap)) return false;
            }
            double top = fmax(s->bounds.y0, fmin(a, b) + fmin(0, far) - pad);
            double bottom = fmin(s->bounds.y1, fmax(a, b) + fmax(0, far) + pad);
            if (!(top <= bottom)) continue;
            int from = (int)fmax(0, floor(top / BAND)), to = (int)fmin(last, floor(bottom / BAND));
            for (int k = from; k <= to; ++k)
                if (visit) visit[count[k]++] = (Visit){i, j};
                else ++count[k];
        }
    }
    return true;
}

// For sparse disks a pixel has few arc intersections. Between their
// heights the order of the left and right branches cannot change.
// Integrate the visible widths using the circle segment primitive.
typedef struct {
    double x, integral;
    unsigned bit;
} End;

static double primitive(double y, double r)
{
    double t = fmax(-1, fmin(1, y / r));
    return .5 * r * r * (asin(t) + t * sqrt(fmax(0, 1 - t * t)));
}

static void arc_cut(double *cut, int *n, double y)
{
    if (!(y > cut[0] && y < cut[*n - 1])) return;
    int j = *n;
    while (j && y < cut[j - 1]) {
        cut[j] = cut[j - 1];
        --j;
    }
    cut[j] = y;
    ++*n;
}

static Pixel disk_pixel(const DiskCell *c, Box b)
{
    // At most six heights per disk and two per pair.
    double cut[2 + 6 * DISKS + DISKS * (DISKS - 1)] = {b.y0, b.y1};
    int count = 2;
    for (int i = 0; i < c->n; ++i) {
        Disk d = c->d[i];
        arc_cut(cut, &count, d.y - d.r);
        arc_cut(cut, &count, d.y + d.r);
        for (int k = 0; k < 2; ++k) {
            double x = (k ? b.x1 : b.x0) - d.x;
            if (fabs(x) >= d.r) continue;
            double h = sqrt(d.r * d.r - x * x);
            arc_cut(cut, &count, d.y - h);
            arc_cut(cut, &count, d.y + h);
        }
        for (int j = 0; j < i; ++j) {
            Disk e = c->d[j];
            double x = e.x - d.x, y = e.y - d.y, dist = x * x + y * y, sum = d.r + e.r, diff = d.r - e.r;
            if (dist >= sum * sum || dist <= diff * diff) continue;
            double t = .5 * (1 + diff * sum / dist);
            double h = sqrt(fmax(0, d.r * d.r / dist - t * t));
            arc_cut(cut, &count, d.y + t * y - x * h);
            arc_cut(cut, &count, d.y + t * y + x * h);
        }
    }
    Pixel p = {0};
    for (int j = 1; j < count; ++j) {
        double a = cut[j - 1], z = cut[j], dy = z - a, y = .5 * (z + a);
        if (dy <= 1e-14) continue;
        End ends[DISKS * 2];
        int n = 0;
        for (int i = 0; i < c->n; ++i) {
            Disk d = c->d[i];
            double v = y - d.y;
            if (fabs(v) >= d.r) continue;
            double w = sqrt(fmax(0, d.r * d.r - v * v));
            if (d.x + w <= b.x0 || d.x - w >= b.x1) continue;
            double area = 0;
            if (d.x - w > b.x0 || d.x + w < b.x1) area = primitive(z - d.y, d.r) - primitive(a - d.y, d.r);
            for (int k = -1; k <= 1; k += 2) {
                double x = d.x + k * w;
                double iv = d.x * dy + k * area;
                if (x <= b.x0) {
                    x = b.x0;
                    iv = x * dy;
                }
                if (x >= b.x1) {
                    x = b.x1;
                    iv = x * dy;
                }
                int t = n++;
                while (t && ends[t - 1].x > x) {
                    ends[t] = ends[t - 1];
                    --t;
                }
                ends[t] = (End){x, iv, 1u << i};
            }
        }
        unsigned set = 0;
        for (int i = 0; i < n; ++i) {
            if (set) {
                double width = ends[i].integral - ends[i - 1].integral;
                Color ink = c->d[__builtin_ctz(set)].ink;
                p.r += width * ink.r;
                p.g += width * ink.g;
                p.b += width * ink.b;
                p.covered += width;
            }
            set ^= ends[i].bit;
        }
    }
    return p;
}

// Note a disk in the pixels of a band which it touches.
static bool disk(Canvas *c, Box clip, Point p, double radius, Color ink, int row, int h)
{
    Box b = intersect(clip, (Box){p.x - radius, p.y - radius, p.x + radius, p.y + radius});
    if (!nonempty(b) || b.y1 <= row || b.y0 >= row + h) return true;
    int first = (int)fmax(b.y0, row), end = (int)ceil(fmin(b.y1, row + h));
    for (int y = first; y < end; ++y) {
        double dy = fmax(0, fabs(p.y - y - .5) - .5);
        for (int x = (int)b.x0; x < b.x1; ++x) {
            double dx = fmax(0, fabs(p.x - x - .5) - .5);
            if (dx * dx + dy * dy >= radius * radius) continue;
            DiskCell *cell = c->cells + (y - row) * c->w + x;
            if (cell->n == DISKS) return false;
            cell->d[cell->n++] = (Disk){p.x - x, p.y - y, radius, ink};
        }
    }
    return true;
}

// A crowded band uses the general interval sweep. Decide before
// changing any pixels, so fallback is independent of task assignment.
static bool disks(Marks *m, Canvas *c, int job, int h)
{
    int row = job * BAND;
    int w = m->im->w;
    if (!c->cells) c->cells = mem_new((size_t)w * BAND, sizeof *c->cells);
    if (!c->cells) return false;
    Box clip = m->style->bounds;
    if (!nonempty(clip)) return true;
    for (int i = 0; i < w * h; ++i) c->cells[i].n = 0;
    for (int i = m->start[job + 1]; i-- > m->start[job];) {
        const Style *s = m->style + m->visit[i].style;
        const PointRun *r = s->run;
        Matrix t = s->ctm;
        int first = m->visit[i].row, end = first + 1;
        if (first < 0) {
            first = 0;
            end = r->count;
        }
        for (int j = end; j-- > first;) {
            Row d = r->rows ? r->row[j] : (Row){.m = mark_of(r, j), .n = 1};
            double radius = s->radius;
            Color ink = *s->palette;
            if (r->styles) {
                DotStyle style = r->styles->v[r->dots[j].style];
                radius = dot_radius(t, style);
                ink = style.color;
            }
            for (int k = d.n; k--;)
                if (!disk(c, clip, map(t, d.m.x0 + k * d.dx, d.m.y0 + k * d.dy), radius, ink, row, h)) return false;
        }
    }
    Byte *dst = m->im->data + (size_t)row * w * 3;
    for (int y = row; y < row + h; ++y)
        for (int x = 0; x < w; ++x, dst += 3) {
            const DiskCell *cell = c->cells + (y - row) * w + x;
            if (!cell->n) continue;
            Box b = {fmax(0, clip.x0 - x), fmax(0, clip.y0 - y), fmin(1, clip.x1 - x), fmin(1, clip.y1 - y)};
            Pixel p = disk_pixel(cell, b);
            double bg = (1 - p.covered) / 255;
            dst[0] = channel(p.r + bg * dst[0]);
            dst[1] = channel(p.g + bg * dst[1]);
            dst[2] = channel(p.b + bg * dst[2]);
        }
    return true;
}

static bool band(void *arg, int job, int slot)
{
    Marks *m = arg;
    Frame *im = m->im;
    Canvas *c = m->scratch + slot;
    int row = job * BAND, h = im->h - row < BAND ? im->h - row : BAND;
    if (m->sparse && disks(m, c, job, h)) return true;
    int lines = h * c->rate, w = im->w;
    if (m->start[job] == m->start[job + 1]) return true;
    memset(c->pixels, 0, (size_t)w * h * sizeof *c->pixels);
    // The pixel behind the last one stays whole and ends every search.
    memset(c->link, 0, (size_t)(w + 1) * lines * sizeof *c->link);
    c->spare = NULL;
    reset(&c->arena);
    for (int j = 0; j < lines; ++j) {
        c->late->a[j] = c->late->b[j] = 0;
        c->late->ink[j] = -1;
    }
    const Point still = {0, 0};
    for (int i = m->start[job + 1]; i-- > m->start[job];) {
        const Style *s = m->style + m->visit[i].style;
        const PointRun *r = s->run;
        Matrix t = s->ctm;
        int top = line((s->bounds.y0 - row) * c->rate, 0, lines);
        int bottom = line((s->bounds.y1 - row) * c->rate, 0, lines);
        if (bottom <= top) continue;
        Shape one;
        int first = m->visit[i].row, end = first + 1;
        if (first < 0) {
            first = 0;
            end = r->count;
        }
        if (r->rows) {
            Row d = r->row[first];
            Point step = {t.a * d.dx + t.c * d.dy, t.b * d.dx + t.d * d.dy};
            if (!shape(&one, map(t, d.m.x0, d.m.y0), map(t, d.m.x1, d.m.y1), s->radius, s->cap) ||
                !stamp(c, s, &one, step, d.n, *s->palette, row, top, bottom))
                return false;
            continue;
        }
        for (int j = end; j-- > first;) {
            Mark d = mark_of(r, j);
            double radius = s->radius;
            Color ink = *s->palette;
            if (r->styles) {
                DotStyle style = r->styles->v[r->dots[j].style];
                radius = dot_radius(t, style);
                ink = style.color;
            }
            if (!shape(&one, map(t, d.x0, d.y0), map(t, d.x1, d.y1), radius, s->cap) ||
                !stamp(c, s, &one, still, 1, ink, row, top, bottom))
                return false;
        }
    }
    for (int j = 0; j < lines; ++j)
        if (!cut(c, j, c->late->a[j], c->late->b[j], c->late->color[j])) return false;
    Byte *dst = im->data + (size_t)row * w * 3;
    for (int i = 0; i < w * h; ++i, dst += 3) {
        Sum p = c->pixels[i];
        if (!p[3]) continue;
        double bg = (c->rate - p[3]) / 255.;
        dst[0] = channel((p[0] + bg * dst[0]) / c->rate);
        dst[1] = channel((p[1] + bg * dst[1]) / c->rate);
        dst[2] = channel((p[2] + bg * dst[2]) / c->rate);
    }
    return true;
}

bool points_layer(Pool *pool, Frame *im, const Placed *v, int n)
{
    if (!n) return false;
    int count = 0;
    for (int i = 0; i < n; ++i)
        for (const PointRun *r = v[i].draw->points; r; r = r->next)
            if (++count > 1 << 20) return false;
    if (!count) return false;
    Arena a = {0};
    Marks m = {.im = im, .style = take(&a, count, sizeof(Style))};
    bool ok = m.style != NULL;
    double smallest = 1;
    m.sparse = true;
    double footprint = 0;
    for (int i = 0; ok && i < n; ++i) {
        const Draw *d = v[i].draw;
        Matrix c = v[i].ctm;
        double sx = fabs(c.a) + fabs(c.b), sy = fabs(c.c) + fabs(c.d);
        Box b;
        if (!plain(d->ink) || !d->points || !axial(c) || !sx || !sy || !rectangular_clip(v + i, &b) ||
            (d->points->stroke && (d->pen.dash || d->pen.width <= 0 || fabs(sx / sy - 1) > 1e-10))) {
            ok = false;
            break;
        }
        b = intersect(b, (Box){0, 0, im->w, im->h});
        double radius = d->points->stroke ? sx * d->pen.width * .5 : 0;
        if (radius) smallest = fmin(smallest, radius);
        const DotStyles *styles = d->points->styles;
        if (styles)
            for (int j = 0; j < styles->count; ++j) {
                double r = dot_radius(c, styles->v[j]);
                radius = fmax(radius, r);
                smallest = fmin(smallest, r);
            }
        if (d->pen.cap != 1 || !d->points->stroke || !(radius > 0 && radius <= 16) ||
            (i && memcmp(&b, &m.style->bounds, sizeof b)))
            m.sparse = false;
        for (const PointRun *run = d->points; run; run = run->next) {
            double marks = run->rows ? 0 : run->count;
            if (m.sparse && !run->styles)
                for (int j = 0; j < run->count; ++j) {
                    Mark d0 = run->rows ? run->row[j].m : run->marks[j];
                    if (d0.x0 != d0.x1 || d0.y0 != d0.y1) {
                        m.sparse = false;
                        break;
                    }
                    if (run->rows) marks += run->row[j].n;
                }
            footprint += marks * (1 + 2 * radius) * (1 + 2 * radius);
            m.style[m.n++] = (Style){c, b, d->pen.cap, radius, run, &d->ink.color};
        }
    }
    // A clip may leave nothing of a long run, especially inside a form placed many
    // times. Find out which bands have work before allocating a canvas per thread.
    const int bands = (im->h + BAND - 1) / BAND;
    m.start = ok ? take(&a, bands + 2, sizeof *m.start) : NULL;
    if (!m.start) {
        reset(&a);
        return false;
    }
    memset(m.start, 0, (size_t)(bands + 2) * sizeof *m.start);
    ok = visits(&m, m.start + 2, NULL);
    if (ok)
        for (int i = 2; i <= bands + 1; ++i) m.start[i] += m.start[i - 1];
    if (!ok || !m.start[bands + 1]) {
        reset(&a);
        return ok;
    }
    m.visit = take(&a, m.start[bands + 1] + 1, sizeof *m.visit);
    ok = m.visit && visits(&m, m.start + 1, m.visit);
    const int threads = pool_threads(pool);
    m.scratch = ok ? mem_zero(threads, sizeof(Canvas)) : NULL;
    ok = m.scratch != NULL;
    // Aim for eight ordinates per smallest dot radius; a cap bounds the
    // memory spent on microscopic features. Midpoint integration of the
    // exact spans errs by at most horizontal boundary travel / (2*rate).
    if (footprint > 6. * im->w * im->h) m.sparse = false;
    m.rate = (int)fmin(MAX_RATE, fmax(40, ceil(8 / smallest)));
    for (int i = 0; ok && i < threads; ++i) {
        Canvas *c = m.scratch + i;
        c->w = im->w;
        c->rate = m.rate;
        size_t lines = BAND * (size_t)m.rate;
        c->gaps = mem_new((im->w + 1) * lines, sizeof *c->gaps);
        c->link = mem_new((im->w + 1) * lines, sizeof *c->link);
        c->pixels = mem_new((size_t)im->w * BAND, sizeof *c->pixels);
        c->late = mem_new(1, sizeof *c->late);
        ok = c->gaps && c->link && c->pixels && c->late;
    }
    if (ok) ok = parallel(pool, bands, band, &m);
    if (m.scratch)
        for (int i = 0; i < threads; ++i) {
            Canvas *c = m.scratch + i;
            mem_free(c->gaps);
            mem_free(c->link);
            mem_free(c->pixels);
            mem_free(c->late);
            mem_free(c->cells);
            reset(&c->arena);
        }
    mem_free(m.scratch);
    reset(&a);
    return ok;
}

// A dash array made of zero-length painted runs and positive gaps
// describes circles along the path. Transform their centers before
// binning so rotated similarity transforms need no special treatment.
bool dotted_stroke(const Placed *op)
{
    const Draw *d = op->draw;
    const Dash *dash = d->pen.dash;
    if (d->kind != STROKE || d->pen.cap != 1 || !plain(d->ink) || d->pen.width < 0 || d->path.n < 2 || (d->path.n & 1))
        return false;
    if (dash) {
        if ((dash->n & 1) || dash->duty || dash->starts) return false;
        for (int i = 1; i < dash->n; i += 2)
            if (!(dash->lengths[i] > 0)) return false;
    } else if (d->path.n < 64) return false;
    Matrix c = op->ctm;
    double s = sqrt(fabs(determinant(c)));
    if (!(s > 0)) return false;
    if (d->pen.width &&
        !(s * d->pen.width <= 32 && fabs(hypot(c.a, c.b) - s) <= s * 1e-10 && fabs(hypot(c.c, c.d) - s) <= s * 1e-10))
        return false;
    // Nearly coincident caps are more efficiently handled by the
    // ordinary stroker's bounded envelope than by expanding the dots.
    if (dash && d->path.n == 2) {
        double width = d->pen.width ? s * d->pen.width : 1;
        double step = dash->period * (d->pen.width ? s : hypot(c.a, c.b) + hypot(c.c, c.d));
        if (step < width && step * step < .001 * width) return false;
    }
    for (int j = 0; j < d->path.n; j += 2) {
        const Vertex *p = d->path.v + j;
        if (p[0].verb != MOVE || p[1].verb != LINE) return false;
        if (!dash && (p[0].p.x != p[1].p.x || p[0].p.y != p[1].p.y)) return false;
    }
    return true;
}

static bool scatter(Arena *a, const Placed *op, Draw *copy, int *remaining)
{
    const Draw *d = op->draw;
    const Dash *dash = d->pen.dash;
    *copy = *d;
    copy->pen.dash = NULL;
    copy->pen.width = d->pen.width ? d->pen.width * sqrt(fabs(determinant(op->ctm))) : 1;
    copy->kind = POINTS;
    PointRun *last = NULL;
    for (int i = 0; i < d->path.n; i += 2) {
        Point p = d->path.v[i].p, q = d->path.v[i + 1].p;
        double dx = q.x - p.x, dy = q.y - p.y;
        double length = hypot(dx, dy), pos = dash ? -dash->phase : 0;
        double offset = pos;
        int cycle = 0;
        int step = 1;
        if (dash && !(length / dash->period <= *remaining + 1.)) return false;
        while (pos <= length + 8 * DBL_EPSILON * length) {
            if (--*remaining < 0) return false;
            if (pos >= 0) {
                if (!last || last->count == last->cap) {
                    PointRun *r = new_run(a, true, false, NULL, last);
                    if (!r) return false;
                    if (last) last->next = r;
                    else copy->points = r;
                    last = r;
                }
                double t = length ? fmin(1, pos / length) : 0;
                Point c = map(op->ctm, p.x + dx * t, p.y + dy * t);
                last->marks[last->count++] = (Mark){c.x, c.y, c.x, c.y};
                enclose(last, c.x, c.y);
            }
            if (!dash) break;
            // Restart from the cycle number to avoid losing an
            // endpoint after accumulating many fractional periods.
            offset += dash->lengths[step];
            step = (step + 2) % dash->n;
            if (step == 1) {
                ++cycle;
                offset = -dash->phase;
            }
            pos = cycle * dash->period + offset;
        }
    }
    return true;
}

static bool same_mark(const Placed *a, const Placed *b)
{
    const Draw *d = a->draw, *e = b->draw;
    if (d->kind != e->kind || d->clip != e->clip || d->path.n != e->path.n || d->even != e->even ||
        (d->kind == STROKE && d->pen.width != e->pen.width) || memcmp(&d->ink.color, &e->ink.color, sizeof(Color)) ||
        memcmp(&a->base, &b->base, sizeof(Matrix)) || memcmp(&a->bounds, &b->bounds, sizeof(Box)))
        return false;
    for (int i = 0; i < d->path.n; ++i) {
        const Vertex v = d->path.v[i], w = e->path.v[i];
        const Point p = map(a->ctm, v.p.x, v.p.y), q = map(b->ctm, w.p.x, w.p.y);
        if (v.verb != w.verb || !same_place(p.x, q.x) || !same_place(p.y, q.y)) return false;
    }
    return true;
}

static inline uint64_t mix(uint64_t key, double x)
{
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    return (key ^ bits ^ key >> 32) * UINT64_C(0x9e3779b97f4a7c15);
}

// The same for marks that are the same, and hardly ever for others.
static uint32_t mark_key(const Placed *op)
{
    const Draw *d = op->draw;
    const double parts[] = {op->bounds.x0,  op->bounds.y0,  op->bounds.x1, op->bounds.y1,
                            d->ink.color.r, d->ink.color.g, d->ink.color.b, d->kind == STROKE ? d->pen.width : -1};
    uint64_t key = (uintptr_t)d->clip;
    for (size_t i = 0; i < sizeof parts / sizeof *parts; ++i) key = mix(key, parts[i]);
    for (int i = 0; i < d->path.n; ++i) {
        const Point p = map(op->ctm, d->path.v[i].p.x, d->path.v[i].p.y);
        key = mix(mix(key, round(p.x * 4096)), round(p.y * 4096));
    }
    return (uint32_t)(key >> 32);
}

// What the innermost clip leaves of the picture lies in this box.
static Box behind_clip(const Placed *op)
{
    const Clip *c = op->draw->clip;
    if (!c || !c->path.n) return op->bounds;
    const Matrix m = concat(op->base, c->ctm);
    Box b, all = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    if (axial(m) && path_box(c->path, &b)) return intersect(op->bounds, clip_area(m, b));
    for (int i = 0; i < c->path.n; ++i) {
        const Point p = map(m, c->path.v[i].p.x, c->path.v[i].p.y);
        all = hull(all, (Box){p.x, p.y, p.x, p.y});
    }
    return intersect(op->bounds, all);
}

static bool fills(const Placed *op, Box window)
{
    Box b;
    return op->draw->kind == FILL && axial(op->ctm) && path_box(op->draw->path, &b) &&
           covers_window(mapped_box(op->ctm, b), window);
}

int marks_apart(const Placed *ops, int count)
{
    typedef struct {
        uint32_t key;
        int mark;  // and 1
    } Seen;
    Seen *seen = NULL;
    size_t size = 0;
    int i = 0, shown = 0;  // from which one on they can be seen
    const Placed *last = NULL;
    Box window = {0};
    for (; i < count; ++i) {
        const Draw *d = ops[i].draw;
        if (2 * (size_t)i >= size) {
            const size_t larger = size ? 4 * size : 16;
            Seen *more = mem_zero(larger, sizeof *more);
            if (!more) {
                i = count;
                break;
            }
            for (size_t k = 0; k < size; ++k)
                if (seen[k].mark) {
                    size_t at = seen[k].key & (larger - 1);
                    while (more[at].mark) at = (at + 1) & (larger - 1);
                    more[at] = seen[k];
                }
            mem_free(seen);
            seen = more;
            size = larger;
        }
        if ((d->kind != FILL && d->kind != STROKE) || !d->path.n) continue;
        if (!last || d->clip != last->draw->clip || memcmp(&ops[i].base, &last->base, sizeof(Matrix)) ||
            memcmp(&ops[i].bounds, &last->bounds, sizeof(Box)))
            window = behind_clip(ops + i);
        last = ops + i;
        // What fills the clip has no edge there that gets darker. The same colour again is no difference.
        if (fills(ops + i, window)) {
            if (plain(d->ink)) shown = i + 1;
            continue;
        }
        const uint32_t key = mark_key(ops + i);
        size_t at = key & (size - 1);
        while (seen[at].mark && !(seen[at].key == key && same_mark(ops + seen[at].mark - 1, ops + i)))
            at = (at + 1) & (size - 1);
        if (seen[at].mark > shown) break;
        seen[at] = (Seen){key, i + 1};
    }
    mem_free(seen);
    return i;
}

static bool dots_apart(Pool *pool, Frame *im, const Placed *ops, int count)
{
    Arena arena = {0};
    Draw *copies = take(&arena, count, sizeof *copies);
    Placed *v = take(&arena, count, sizeof *v);
    int remaining = 1 << 22, n = 0;
    bool ok = copies && v;
    for (int i = 0; ok && i < count; ++i) {
        ok = scatter(&arena, ops + i, copies + i, &remaining);
        if (ok && copies[i].points) {
            v[n] = ops[i];
            v[n].ctm = IDENTITY;
            v[n++].draw = copies + i;
        }
    }
    if (ok && n) ok = points_layer(pool, im, v, n);
    reset(&arena);
    return ok;
}

bool dotted_layer(Pool *pool, Frame *im, const Placed *ops, int count)
{
    bool ok = true;
    for (int n; ok && count; ops += n, count -= n) {
        n = marks_apart(ops, count);
        ok = dots_apart(pool, im, ops, n);
    }
    return ok;
}
