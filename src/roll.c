// SPDX-License-Identifier: AGPL-3.0-or-later
#include "roll.h"
#include "decimal.h"

#define OP2(a, b) (((unsigned)(a) << 8) | (b))
#define OP3(a, b, c) (((unsigned)(a) << 16) | ((unsigned)(b) << 8) | (c))
enum { AHEAD = 24, LONGEST = 4032, REST = 1024 };

typedef enum { DONE, SHORT, ODD, FAILED } Ending;
typedef struct {
    Roll *r;
    const Byte *whole;  // the text, and
    const Byte *text;   // what is read now, which can be a copy
    size_t base;        // of the bytes from here on
    size_t at;         // where the operation at hand begins
    size_t path_at;    // and the path
    size_t path, ring;  // the first word of the path and the head of its open ring, or SIZE_MAX
    bool altered;       // the path has operations of another kind in it
    int clip;
    Point first;  // of the ring
    uint64_t bend[LONGEST / 64 + 1];
} Reader;

static bool room(Roll *r, size_t more)
{
    if (r->cap - r->n >= more) return true;
    size_t cap = r->cap ? 2 * r->cap : 1 << 12;
    while (cap - r->n < more) cap *= 2;
    Word *w = mem_resize(r->w, cap, sizeof *w);
    if (!w) return false;
    r->w = w;
    r->cap = cap;
    return true;
}

static inline Word *record(Reader *d, RollKind kind, unsigned flag, int n)
{
    Word *w = d->r->w + d->r->n;
    w->kind = (uint8_t)kind;
    w->flag = (uint8_t)flag;
    w->n = (uint16_t)n;
    w->at = (uint32_t)d->at;
    d->r->n += 1 + (size_t)n;
    return w + 1;
}

// The roll ends here, since it has no room for more. Another one can go on.
static bool full(Reader *d)
{
    d->r->full = true;
    return false;
}

// Begin the level that is now the last one.
static void clear(Roll *r)
{ r->level[r->depth] = (Level){.states = r->states, .clips = r->clips, .turn = IDENTITY}; }

// Of a name only the last use in each level counts.
static void thin_out(Roll *r)
{
    int last[ROLL_NAMES] = {0}, all = r->states, n = 0;  // 1 more than the level
    for (int i = all, d = r->depth; d >= 0; --d)
        while (i > r->level[d].states) {
            int *name = &r->state[--i].name;
            if (last[*name] == d + 1) *name = -1;
            else last[*name] = d + 1;
        }
    for (int i = 0, d = 0; d <= r->depth; ++d) {
        const int end = d < r->depth ? r->level[d + 1].states : all;
        r->level[d].states = n;
        for (; i < end; ++i)
            if (r->state[i].name >= 0) r->state[n++] = r->state[i];
    }
    r->states = n;
}

// ---- Paths ----
static void seal(Reader *d, bool shut)
{
    if (d->ring == SIZE_MAX) return;
    Roll *r = d->r;
    Word *w = r->w + d->ring;
    w->flag |= shut ? SHUT : 0;
    if (w->flag & BENT)
        for (int i = 0; i < w->n; i += 64) r->w[r->n++].bits = d->bend[i / 64];
    d->ring = SIZE_MAX;
}

static inline void begin_path(Reader *d)
{
    if (d->path != SIZE_MAX) return;
    d->path = d->r->n;
    d->path_at = d->at;
    d->altered = false;
}

static inline void point(Reader *d, double x, double y)
{
    Word *w = d->r->w + d->ring;
    if (!(w->n % 64)) d->bend[w->n / 64] = 0;
    ++w->n;
    d->r->w[d->r->n++].v = x;
    d->r->w[d->r->n++].v = y;
}

static void move(Reader *d, double x, double y)
{
    seal(d, false);
    begin_path(d);
    d->ring = d->r->n;
    record(d, RING, 0, 0);
    ++d->r->marks;
    d->first = (Point){x, y};
    point(d, x, y);
}

// A ring that goes on from another one
static void go_on(Reader *d, Point from)
{
    move(d, from.x, from.y);
    d->r->w[d->ring].flag = ONGOING;
}

// The path may have begun before this roll.
static bool led(Reader *d)
{
    if (d->path != SIZE_MAX) return true;
    if (d->r->n) return false;
    begin_path(d);
    return d->r->lead = true;
}

// Whether there is a point to go on from. After a closed ring that is where it began.
static bool onward(Reader *d)
{
    if (d->ring == SIZE_MAX) {
        const bool known = d->path != SIZE_MAX;
        if (!led(d)) return false;
        if (known) move(d, d->first.x, d->first.y);
        else go_on(d, (Point){NAN, NAN});
    }
    if (d->r->w[d->ring].n < LONGEST) return true;
    const Point first = d->first;
    const Word *last = d->r->w + d->r->n - 2;
    const Point from = {last[0].v, last[1].v};
    d->r->w[d->ring].flag |= BROKEN;
    go_on(d, from);
    d->first = first;
    return true;
}

static bool shut(Reader *d)
{
    if (d->path == SIZE_MAX && !onward(d)) return false;
    seal(d, true);
    return true;
}

static bool line(Reader *d, double x, double y)
{
    if (!onward(d)) return false;
    const Word *last = d->r->w + d->r->n - 2;
    if (d->r->w[d->ring].n > 1 && last[0].v == x && last[1].v == y) return true;
    point(d, x, y);
    return true;
}

static bool curve(Reader *d, const double *v)
{
    if (!onward(d)) return false;
    const Word *last = d->r->w + d->r->n - 2;
    bool at_start = v[0] == last[0].v && v[1] == last[1].v, at_end = v[0] == v[4] && v[1] == v[5];
    bool then_end = v[2] == v[4] && v[3] == v[5], then_start = v[2] == last[0].v && v[3] == last[1].v;
    if ((at_start && (then_end || then_start)) || (at_end && then_end)) return line(d, v[4], v[5]);
    int i = d->r->w[d->ring].n;
    point(d, v[0], v[1]);
    d->bend[i / 64] |= UINT64_C(1) << i % 64;
    point(d, v[2], v[3]);
    point(d, v[4], v[5]);
    d->r->w[d->ring].flag |= BENT;
    return true;
}

static bool paint(Reader *d, unsigned how)
{
    Roll *r = d->r;
    seal(d, false);
    if (d->clip) {
        if (how || d->path == SIZE_MAX) return false;
        if (r->clips == ROLL_CLIPS) return full(d);
        r->clip[r->clips].at = (uint32_t)d->path_at;
        r->clip[r->clips].end = (uint32_t)d->at + 1;
        r->clip[r->clips++].turn = r->level[r->depth].turn;
        record(d, WINDOW, d->clip == 2 ? EVENLY : 0, 0);
    } else if (led(d)) {
        record(d, PAINT, how, 0);
    }
    d->path = SIZE_MAX;
    d->clip = 0;
    return true;
}

// ---- The state ----
static inline void set(Reader *d, int what)
{
    d->r->level[d->r->depth].last[what] = (uint32_t)d->at + 1;
    d->altered = true;
}

static bool restore(Reader *d)
{
    Roll *r = d->r;
    if (!r->depth && r->below == ROLL_BELOW) return full(d);
    r->states = r->level[r->depth].states;
    r->clips = r->level[r->depth].clips;
    if (r->depth) --r->depth;
    else {
        r->taken[r->below++] = (uint32_t)d->at;
        clear(r);
    }
    record(d, RESTORE, 0, 0);
    return true;
}

static void turn(Reader *d, const double *v)
{
    Level *l = d->r->level + d->r->depth;
    Word *w = record(d, TURN, 0, 6);
    for (int i = 0; i < 6; ++i) w[i].v = v[i];
    l->turn = concat(l->turn, (Matrix){v[0], v[1], v[2], v[3], v[4], v[5]});
    l->turned = true;
}

static bool pen(Reader *d, Byte op, double v)
{
    if (op == 'i') return v >= 0 && v <= 100;
    if (op == 'w' ? !(v >= 0 && v < 1e30) : op == 'M' ? !(v >= 1 && v < 1e6) : !(v == 0 || v == 1 || v == 2))
        return false;
    set(d, op == 'w' ? WIDTH : op == 'M' ? MITER : op == 'J' ? CAPS : JOINS);
    record(d, SET, op, 1)->v = v;
    return true;
}

static bool tint(Reader *d, unsigned flag, const double *v, int n)
{
    // The letters of the devices name the space as well.
    int space = flag & OF_LINES ? LINE_SPACE : FILL_SPACE;
    set(d, flag & ~OF_LINES ? space : space + 1);
    if (flag & ~OF_LINES) d->r->level[d->r->depth].last[space + 1] = 0;
    Word *w = record(d, TINT, flag, n);
    for (int i = 0; i < n; ++i) w[i].v = v[i];
    return true;
}

// The number of a name, or -1 if there is no room for another one
static int number_of(Reader *d, Bytes key, Byte op)
{
    enum { PLACES = 2 * ROLL_NAMES };
    Roll *r = d->r;
    uint32_t h = op;
    for (size_t i = 0; i < key.len; ++i) h = (h ^ key.data[i]) * 16777619u;
    for (h ^= h >> 16;; ++h) {
        const int i = r->index[h % PLACES] - 1;
        if (i < 0) break;
        const Bytes other = r->name[i].text;
        if (r->name[i].op == op && other.len == key.len && !memcmp(other.data, key.data, key.len)) return i;
    }
    if (r->names == ROLL_NAMES) return -1;
    r->name[r->names++] = (RollName){key, (uint32_t)d->at, (char)op};
    r->index[h % PLACES] = (uint16_t)r->names;
    return r->names - 1;
}

static bool named(Reader *d, Bytes key, Byte op)
{
    Roll *r = d->r;
    if (r->states == ROLL_STATES) thin_out(r);
    const int i = number_of(d, key, op);
    if (i < 0 || r->states == ROLL_STATES) return full(d);
    d->altered = true;
    if (op == 'O') return true;
    if (op == 'D') ++r->marks;
    else if (op == 'g') r->state[r->states++] = (RollState){(uint32_t)d->at, i};
    else {
        int space = op == 'C' ? LINE_SPACE : FILL_SPACE;
        set(d, space);
        r->level[r->depth].last[space + 1] = 0;
    }
    record(d, NAMED, op, 0)[-1].n = (uint16_t)i;
    return true;
}

// Marked content or BX begins or ends.
static bool nest(Reader *d, Nesting *k, bool begins)
{
    d->altered = true;
    if (begins) ++k->begun;
    else if (k->begun) --k->begun;
    else ++k->ended;
    return true;
}

// ---- The text ----
// Numbers are read in place while enough bytes follow. The unusual ones are left to the lexer.
static inline bool number(const Byte **p, const Byte *end, double *v)
{
    if (brief_number(p, v)) return true;
    Lexer s = {*p, end + AHEAD}, t = s;
    if (!quick_number(&s, v)) {
        Obj o = token(&t);
        if (o.kind != NUMBER) return false;
        *v = o.num;
        s = t;
    }
    *p = s.p;
    return true;
}

static inline const Byte *blank(const Byte *p, const Byte *end)
{
    while (p < end && white(*p)) ++p;
    return p;
}

// An operator of up to three letters with white space behind it, or 0
static inline unsigned operator_at(const Byte **at)
{
    const Byte *p = *at;
    if (white(p[1])) return *at = p + 1, p[0];
    if (white(p[2])) return *at = p + 2, OP2(p[0], p[1]);
    if (white(p[3])) return *at = p + 3, OP3(p[0], p[1], p[2]);
    return 0;
}

static Bytes name_at(const Reader *d, const Byte **at, const Byte *end)
{
    const Byte *p = *at, *from = p;
    while (++p < end && !delim(*p)) {}
    *at = p;
    return (Bytes){d->whole + d->base + (from - d->text), (size_t)(p - from)};
}

// Operators that follow a name: gs, cs and CS, marked content, and those without an effect on marks
static Ending with_name(Reader *d, const Byte **at, const Byte *end)
{
    const Byte *p = *at;
    const Bytes key = name_at(d, &p, end);
    Bytes list = {0};
    p = blank(p, end);
    const bool two = p < end && (*p == '/' || *p == '<');
    if (two && *p == '/') list = name_at(d, &p, end);
    else if (two) {
        Lexer s = {p, end + AHEAD};
        if (object(&s).kind != DICT) return SHORT;
        p = s.p;
    }
    p = blank(p, end);
    if (p >= end) return SHORT;
    const unsigned op = operator_at(&p);
    bool ok = false;
    switch (op) {
    case OP2('g', 's'):
    case OP2('c', 's'):
    case OP2('C', 'S'): ok = !two && named(d, key, (Byte)(op >> 8)); break;
    case OP2('D', 'o'): ok = !two && d->path == SIZE_MAX && named(d, key, 'D'); break;
    case OP2('r', 'i'):
    case OP2('M', 'P'): ok = !two; break;
    case OP2('D', 'P'): ok = two; break;
    case OP3('B', 'M', 'C'): ok = !two && nest(d, &d->r->marked, true); break;
    case OP3('B', 'D', 'C'): {
        // The tag of a layer can be written in other ways as well.
        const bool layer = (key.len == 3 && !memcmp(key.data, "/OC", 3)) || memchr(key.data, '#', key.len);
        ok = two && (!layer || (list.len && named(d, list, 'O'))) && nest(d, &d->r->marked, true);
        break;
    }
    }
    if (!ok) return ODD;
    *at = p;
    return DONE;
}

// [lengths] phase d
static Ending dashes(Reader *d, const Byte **at, const Byte *end)
{
    const Byte *p = *at + 1;
    double v[16];
    int n = 0, lengths = -1;
    while ((p = blank(p, end)) < end) {
        if (*p == ']' && lengths < 0) {
            lengths = n;
            ++p;
        } else if (*p == 'd' && n == lengths + 1 && white(p[1])) {
            Word *w = record(d, DASHES, 0, n);
            w[-1].n = (uint16_t)lengths;
            for (int i = 0; i < n; ++i) w[i].v = v[i];
            set(d, DASHING);
            *at = p + 1;
            return DONE;
        } else {
            // A bracket can follow at once.
            Lexer s = {p, end + AHEAD};
            Obj o = token(&s);
            if (o.kind != NUMBER || n == 16 || (lengths >= 0 && n > lengths)) return ODD;
            v[n++] = o.num;
            p = s.p;
        }
    }
    return SHORT;
}

static bool operation(Reader *d, unsigned op, const double *v, int n)
{
    static const signed char operands[128] = {
        ['m'] = 2, ['l'] = 2, ['c'] = 6, ['v'] = 4, ['y'] = 4, ['w'] = 1, ['J'] = 1, ['j'] = 1, ['M'] = 1, ['i'] = 1,
        ['g'] = 1, ['G'] = 1, ['k'] = 4, ['K'] = 4};
    // What the operators do that end a path: also whether they close its last ring
    enum { ENDS = 8, CLOSES = 16 };
    static const Byte ends[128] = {
        ['n'] = ENDS, ['f'] = ENDS | FILLED, ['F'] = ENDS | FILLED, ['S'] = ENDS | STROKED,
        ['s'] = ENDS | STROKED | CLOSES, ['B'] = ENDS | FILLED | STROKED, ['b'] = ENDS | FILLED | STROKED | CLOSES};
    const bool star = op > 255 && (op & 255) == '*';
    const unsigned letter = star ? op >> 8 : op, how = letter < 128 ? ends[letter] : 0;
    if (letter < 128 && n != operands[letter]) return false;
    if (how && (!star || how & FILLED)) {
        if (how & CLOSES && !shut(d)) return false;
        return paint(d, (how & (FILLED | STROKED)) | (star ? EVENLY : 0));
    }
    switch (op) {
    case 'm': move(d, v[0], v[1]); return true;
    case 'l': return line(d, v[0], v[1]);
    case 'c': return curve(d, v);
    case 'v': {
        if (!onward(d)) return false;
        const Word *last = d->r->w + d->r->n - 2;
        return curve(d, (double[]){last[0].v, last[1].v, v[0], v[1], v[2], v[3]});
    }
    case 'y': return curve(d, (double[]){v[0], v[1], v[2], v[3], v[2], v[3]});
    case 'h': return shut(d);
    case OP2('r', 'e'): {
        if (n != 4) return false;
        seal(d, false);
        begin_path(d);
        ++d->r->marks;
        Word *w = record(d, RECT, 0, 4);
        for (int i = 0; i < 4; ++i) w[i].v = v[i];
        d->first = (Point){v[0], v[1]};
        return true;
    }
    case 'W':
    case OP2('W', '*'):
        if (n || d->clip || d->path == SIZE_MAX) return false;
        d->clip = op == 'W' ? 1 : 2;
        return true;
    case 'w':
    case 'J':
    case 'j':
    case 'M':
    case 'i': return pen(d, (Byte)op, v[0]);
    case 'g': return tint(d, IN_GRAY, v, n);
    case 'G': return tint(d, IN_GRAY | OF_LINES, v, n);
    case 'k': return tint(d, IN_CMYK, v, n);
    case 'K': return tint(d, IN_CMYK | OF_LINES, v, n);
    case OP2('r', 'g'): return n == 3 && tint(d, IN_RGB, v, n);
    case OP2('R', 'G'): return n == 3 && tint(d, IN_RGB | OF_LINES, v, n);
    case OP2('s', 'c'):
    case OP3('s', 'c', 'n'): return n && tint(d, 0, v, n);
    case OP2('S', 'C'):
    case OP3('S', 'C', 'N'): return n && tint(d, OF_LINES, v, n);
    case OP3('E', 'M', 'C'): return !n && nest(d, &d->r->marked, false);
    case OP2('B', 'X'):
    case OP2('E', 'X'): return !n && nest(d, &d->r->lenient, op == OP2('B', 'X'));
    }
    if (d->path != SIZE_MAX) return false;
    switch (op) {
    case 'q':
        if (d->r->depth + 1 == ROLL_DEPTH) return full(d);
        ++d->r->depth;
        clear(d->r);
        record(d, SAVE, 0, 0);
        return true;
    case 'Q': return restore(d);
    case OP2('c', 'm'):
        if (n != 6) return false;
        turn(d, v);
        return true;
    }
    return false;
}

// Read operations until one begins at `stop` or behind it. At least AHEAD bytes follow `end`.
static Ending read_on(Reader *d, const Byte *p, const Byte *stop, const Byte *end)
{
    for (;;) {
        while (p < stop && white(*p)) ++p;
        d->at = d->base + (size_t)(p - d->text);
        if (p >= stop) return DONE;
        if (!room(d->r, 32 + LONGEST / 64)) return FAILED;
        double v[6];
        int n = 0;
        for (;;) {
            if (p >= end) return SHORT;
            const Byte c = *p;
            if (c <= ' ' && white(c)) {
                ++p;
                continue;
            }
            if (c > '9' || c < '+' || c == '/') break;
            double x;
#ifdef VECTOR_DECIMALS
            // Most numbers are those of a point.
            Lexer two = {p, end + AHEAD};
            if (n < 5 && vector_pair(&two, v + n, v + n + 1)) {
                p = two.p;
                n += 2;
                continue;
            }
#endif
            if (n == 6 || !number(&p, end, &x)) return ODD;
            v[n++] = x;
        }
        if (*p == '/' || *p == '[') {
            Ending e = n ? ODD : *p == '/' ? with_name(d, &p, end) : dashes(d, &p, end);
            if (e) return e;
            continue;
        }
        if (*p == '%' && !n) {
            const Byte *last = end + AHEAD;
            while (p < last && *p != '\n' && *p != '\r') ++p;
            if (p == last) return SHORT;
            d->at = d->base + (size_t)(p - d->text);
            if (p >= end) return SHORT;
            continue;
        }
        const unsigned op = operator_at(&p);
        if (!op || !operation(d, op, v, n)) return ODD;
    }
}

static bool read_to(Roll *r, Bytes text, size_t from, size_t to, size_t *cut)
{
    Reader d;
    d.r = r;
    d.whole = d.text = text.data;
    d.base = 0;
    d.path = d.ring = SIZE_MAX;
    d.altered = false;
    d.clip = 0;
    r->n = 0;
    r->lead = false;
    r->tail = SIZE_MAX;
    r->marks = r->below = r->depth = r->states = r->clips = r->names = 0;
    r->marked = r->lenient = (Nesting){0};
    r->full = false;
    memset(r->index, 0, sizeof r->index);
    r->from = from;
    clear(r);
    Ending e = SHORT;
    d.at = from;
    if (text.len > from + AHEAD) {
        const Byte *end = text.data + text.len - AHEAD, *stop = text.data + to;
        e = read_on(&d, text.data + from, stop < end ? stop : end, end);
    }
    // The last bytes are read where others follow them.
    if (((e == DONE && d.at < to) || e == SHORT) && text.len - d.at <= REST) {
        Byte rest[REST + 2 * AHEAD];
        size_t n = text.len - d.at;
        memcpy(rest, text.data + d.at, n);
        memset(rest + n, ' ', 2 * AHEAD);
        d.text = rest;
        d.base = d.at;
        e = read_on(&d, rest, rest + (to - d.base), rest + n + AHEAD);
    }
    r->to = d.at;
    if (r->states > 1) thin_out(r);
    *cut = SIZE_MAX;
    if (d.path == SIZE_MAX) return e != FAILED;
    r->tail = d.path;
    r->tail_at = (uint32_t)d.path_at;
    if (d.ring != SIZE_MAX) r->w[d.ring].flag |= BROKEN;
    seal(&d, false);
    // What an unfinished path has altered is to be read again behind it.
    if (d.altered || d.clip) *cut = d.path_at;
    if (d.clip) roll_cut(r);
    return e != FAILED;
}

bool roll_read(Roll *r, Bytes text, size_t from, size_t to)
{
    size_t cut;
    if (to > text.len) to = text.len;
    if (!read_to(r, text, from, to, &cut)) return false;
    if (cut == SIZE_MAX) return true;
    const bool full = r->full, ok = read_to(r, text, from, cut, &cut);
    r->full = full;
    return ok;
}

void roll_cut(Roll *r)
{
    if (r->tail == SIZE_MAX) return;
    r->to = r->tail_at;
    r->n = r->tail;
    r->tail = SIZE_MAX;
}

// ---- Paths over several rolls ----
static inline Point point_of(const Word *w, int i) { return (Point){w[1 + 2 * i].v, w[2 + 2 * i].v}; }
static inline bool same(Point a, Point b) { return a.x == b.x && a.y == b.y; }

// The length of a ring, with the chords by which it is painted
static double along(const Word *w, double scale)
{
    double sum = 0;
    Point a = point_of(w, 0);
    for (int i = 1; i < w->n; ++i) {
        Point b = point_of(w, i);
        if (ring_bends(w, i)) {
            const Point c = b, d = point_of(w, i + 1);
            b = point_of(w, i + 2);
            Point last = {0, 0};
            const int parts = curve_chords(scale, a, c, d, b);
            for (int j = 1; j < parts; ++j) {
                const Point o = curve_way(a, c, d, b, (double)j / parts);
                sum += hypot(o.x - last.x, o.y - last.y);
                last = o;
            }
            sum += hypot(b.x - a.x - last.x, b.y - a.y - last.y);
            i += 2;
        } else sum += hypot(b.x - a.x, b.y - a.y);
        a = b;
    }
    return sum;
}

static void pass(Trail *t, const Word *w, double scale)
{
    if (w->kind == RECT || !(w->flag & ONGOING)) {
        t->first = t->last = point_of(w, 0);
        t->drawn = t->moved = false;
        t->length = 0;
    }
    t->open = w->kind == RING && !(w->flag & SHUT);
    if (!t->open) return;
    const int n = w->n;
    t->drawn |= n > 1;
    for (int i = 1; i < n && !t->moved; ++i) {
        t->second = point_of(w, i);
        t->moved = !same(t->first, t->second);
    }
    t->last = point_of(w, n - 1);
    int i = n - 2;
    while (i >= 0 && same(point_of(w, i), t->last)) --i;
    if (i >= 0) t->before = point_of(w, i);
    if (scale) t->length += along(w, scale);
}

bool roll_follow(Roll *r, Trail *t, double scale)
{
    Word *w = r->w;
    const Word *q = w, *end = roll_end(r);
    if (!t->how) {
        if (r->lead) return false;
        q = end;
    } else if (r->lead && w->kind == RING) {
        const Point from = t->open ? t->last : t->first;
        if (!t->open) w->flag &= (uint8_t)~ONGOING;
        // A curve can have its first point twice.
        for (int i = 0; i < 2 && i < w->n && isnan(w[1 + 2 * i].v); ++i) {
            w[1 + 2 * i].v = from.x;
            w[2 + 2 * i].v = from.y;
        }
    }
    while (q < end && (q->kind == RING || q->kind == RECT)) q = roll_next(q);
    if (t->how && q < end && (q->kind != PAINT || q->flag != t->how)) return false;
    const bool ended = !t->how || q < end;
    if (ended) t->how = 0;
    for (q = r->tail == SIZE_MAX ? end : w + r->tail; q < end; q = roll_next(q)) pass(t, q, scale);
    return true;
}

const Byte *path_stops(const Byte *p, const Byte *end)
{
    typedef Byte Row __attribute__((vector_size(32)));
    for (; end - p >= 32; p += 32) {
        Row v;
        memcpy(&v, p, 32);
        Row other = (Row)(v > '9') & (Row)(v != 'l') & (Row)(v != 'm') & (Row)(v != 'h') & (Row)(v != 'r') &
                    (Row)(v != 'e') & (Row)(v != 'c') & (Row)(v != 'v') & (Row)(v != 'y');
        uint64_t any[4];
        memcpy(any, &other, 32);
        if (any[0] | any[1] | any[2] | any[3]) break;
    }
    while (p < end && (*p <= '9' || strchr("lmhrecvy", *p))) ++p;
    return p;
}

int roll_fate(Bytes text, size_t at)
{
    const Byte *end = text.data + text.len, *p = path_stops(text.data + at, end);
    if (p == end) return 0;
    const bool star = p + 1 < end && p[1] == '*';
    if ((p > text.data && !white(p[-1])) || (p + 1 + star < end && !white(p[1 + star]))) return -1;
    switch (*p) {
    case 'S':
    case 's': return star ? -1 : STROKED;
    case 'f':
    case 'F': return FILLED | (star ? EVENLY : 0);
    case 'B':
    case 'b': return FILLED | STROKED | (star ? EVENLY : 0);
    }
    return -1;
}

size_t roll_seam(Bytes text, size_t at)
{
    enum { NEAR = 1 << 14 };
    const Byte *p = text.data;
    const size_t none = text.len - at > NEAR ? at + NEAR : text.len;
    size_t within = none;
    for (size_t i = at; i < none && i + 3 < text.len; ++i) {
        if (!white(p[i])) continue;
        const Byte op = p[i + 1];
        if ((white(p[i + 2]) || (p[i + 2] == '*' && white(p[i + 3]))) && memchr("SsfFBbn", op, 7))
            return i + 2 + (p[i + 2] == '*');
        // In the middle of a path if need be
        if (within == none && white(p[i + 2]) && memchr("lchvy", op, 5)) within = i + 2;
        if (within == none && op == 'r' && p[i + 2] == 'e' && white(p[i + 3])) within = i + 3;
    }
    return none < text.len ? within : none;
}
