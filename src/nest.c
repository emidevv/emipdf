// SPDX-License-Identifier: AGPL-3.0-or-later
#include "nest.h"
#include "blend.h"
#include "dash.h"
#include "rings.h"
#include "sheet.h"

// Thousands of clips, each inside the one before, with paint between them. What a clip cuts off keeps the
// paint that it has by then, so the picture is settled from the outside inwards, and with exact areas. What
// is still open is kept in strips of a few rows, as cells between a left and a right edge. A clip moves these
// edges. Each piece of an edge knows the paint beyond it that has been counted already. The difference to the
// paint inside is laid down once, when the piece goes or at the end.
// Outlines are read a block at a time. They are followed closely only where something is open near them, and
// a strip hears only of those that change something in it.
// Marks that have no such area in one colour, like pictures, are painted by others, on a second picture: of
// what lies inside of all clips that stay, as if there were none. Paint is mixed with that one, and the page gets
// what is cut off.
enum { ROWS = 16, BLOCK = 256, LONG = 16, SIDE = 8, SPANS = 8, CELLS = 1024 };
#define MOST 100000000   // steps along one outline, less than a second
#define STRIP 250000000  // steps in a strip, about a second
#define NEAR 1e-9    // of a pixel: less is no distance
#define MARGIN 1e-6  // how far apart the outline and what is open have to be to be called so
#define CRUMB (1. / 1024)  // of the area of a pixel: less is not worth its own cell
#define FINE 256           // steps in a level

typedef float Tint __attribute__((vector_size(16)));  // red, green, blue, all multiplied by the last: opacity

typedef struct {
    double y, x;
} Spot;
// A part of an outline that goes down, or up, through some rows of one strip. The spots lie one below the other.
typedef struct {
    const Spot *v;
    int first, n, turn, next;
    double lo, hi;
} Line;
typedef struct {
    Budget *budget;
    int64_t work;
    Spot *spot;
    Line *line;
    int *of;         // the last line in each strip, and from there on .next, up to -1
    uint64_t *near;  // the strips where it is not apart from all that is open
    int spots, lines, spot_room, line_room, strip;  // the last line goes on in this strip
    bool even;
} Shape;
typedef struct {
    Budget *budget;
    Spot *v;
    int n, room;
    Builder pen;
} Track;

// Between two heights, all that is open is on the right of the first line and on the left of the second.
typedef struct {
    double y, z, x[2], slope[2];
} Span;
typedef struct {
    Span v[SPANS];
    int n;
} View;

typedef struct {
    Spot *v;
    Tint *out;  // the paint beyond the piece from each spot to the next, as far as it is counted
    int n, room;
    double lo, hi;
} Edge;
typedef struct {
    double y, z;
} Rows;
typedef struct {
    double top, end;
    Tint ink;
    Edge edge[2];
    int depth;   // while it waits: of the clip that has to be left first
    bool loose;  // may go on in a cell above or below
} Cell;
typedef struct {
    Cell *v;  // those behind the last one lend their memory to the next
    int n, room;
} Cells;

typedef struct {
    int line[2];  // on the left and on the right, or -1
} Part;
typedef struct {
    double y, z;
    int first, n;
} Band;  // between two heights the parts lie side by side
typedef struct {
    Band *band;
    Part *part;
    int bands, parts, band_room, part_room;
} Layout;

typedef struct {
    Budget *budget;
    Delta *pixel;  // of its rows, from a column on, if there is anything to paint
    int top, end, left, stride;
    double from, to;  // the columns with paint
    int painted;  // up to which step the fills of everything are taken up
    Cells whole, parts, pick, aside;
    Cells held, former;  // what waits outside of clips that are left again, and all that was open before these
    bool mixed;   // the parts have the paint, and the whole is only their outline
    bool picked;  // the next paint goes only to these cells
    Edge spare;
    Line *line;
    int *order;
    Rows *open;
    double *tops, *ends;  // of the cells among which some are joined
    int lines, line_room, order_room, open_room, top_room, end_room;
    Layout in, out;
    int64_t work;
} Strip;

// Some clips stay to the end. Others are kept for some marks and left again: BACK goes to one of those around them.
typedef enum { CUT, KEEP, BACK, PICK, PAINT, OTHERS } Act;
typedef struct {
    Act act;
    bool crop;     // a box around everything, which takes whole pixels
    bool all;      // a paint of everything that is open
    bool returns;  // what is open before this clip will be so again
    int under;     // the last clip before this one that is left again, or -1
    const Clip *clip;  // NULL for the outline of the mark. For others the innermost of those that stay
    const Placed *op;
    int marks;            // for others: so many from op on
    const Placed *first;  // and nothing is seen any more of what was there before this one
} Step;
typedef struct {
    Budget *budget;
    Frame *im;
    Box window;
    const Frame *over;    // what is painted, if not the colours of the marks
    const Frame *untouched;  // the page without the marks, if there are some on it already
    Others others;
    const Step *step;
    int steps;
    uint16_t *page;      // instead of the frame if there are others, who come again and again
    Frame inside;        // what lies inside of the clips that stay, where it is not cut off yet
    const Placed *next;  // the first mark that is not on it
    Shape *shape;
    Track *track;
    Strip *strip;
    View *view;
    uint64_t *told;  // which strips have to do with a step, 64 strips in a word
    int *before;     // the last paint of everything before a step
    int strips, words, begin, count;
} Nest;

static bool widen(Budget *b, void **v, int *room, int need, size_t size)
{
    if (need <= *room) return true;
    if (need > INT32_MAX / 4) return false;
    int n = *room ? *room : 16;
    while (n < need) n *= 2;
    void *more = budget_resize(b, *v, (size_t)n * size);
    if (!more) return false;
    *v = more;
    *room = n;
    return true;
}
#define ROOM(b, v, room, need) widen((b)->budget, (void **)&(v), &(room), need, sizeof *(v))

// Where the piece that begins with a spot is at some height
static inline double x_at(const Spot *p, double y)
{ return y == p[1].y ? p[1].x : p->x + (y - p->y) * ((p[1].x - p->x) / (p[1].y - p->y)); }

// ---- Outlines ----

static inline int way(Spot a, Spot b) { return (b.y > a.y) - (b.y < a.y); }
static inline int first_strip(double y) { return y <= 0 ? 0 : (int)(y / ROWS); }
static inline int last_strip(double y, int strips) { return y >= strips * ROWS ? strips - 1 : (int)ceil(y / ROWS) - 1; }

// Whether these points and all between them are apart from what is open between two heights
static inline bool beside(const Span *s, const Spot *p, int n)
{
    bool left = true, right = true;
    for (int i = 0; i < n; ++i) {
        const double d = p[i].y - s->y;
        left &= p[i].x < s->x[0] + d * s->slope[0];
        right &= p[i].x > s->x[1] + d * s->slope[1];
    }
    return left || right;
}

static bool apart(const Nest *n, Shape *o, const Spot *p, int count)
{
    double y = p->y, z = p->y;
    for (int i = 1; i < count; ++i) {
        y = fmin(y, p[i].y);
        z = fmax(z, p[i].y);
    }
    if (z <= 0 || y >= n->im->h) return true;
    const int first = first_strip(y), last = last_strip(z, n->strips);
    o->work += last - first + 1;
    for (int k = first; k <= last; ++k)
        for (const Span *s = n->view[k].v, *end = s + n->view[k].n; s < end; ++s)
            if (z >= s->y - MARGIN && y <= s->z + MARGIN && !beside(s, p, count)) return false;
    return true;
}

static void end_line(Shape *s)
{
    if (s->strip < 0) return;
    Line *l = s->line + s->lines - 1;
    Spot *v = s->spot + l->first;
    l->n = s->spots - l->first;
    if (l->turn < 0)
        for (int i = 0, j = l->n - 1; i < j; ++i, --j) {
            const Spot a = v[i];
            v[i] = v[j];
            v[j] = a;
        }
    l->lo = l->hi = v->x;
    for (int i = 1; i < l->n; ++i) {
        if (v[i].x < l->lo) l->lo = v[i].x;
        if (v[i].x > l->hi) l->hi = v[i].x;
    }
    s->strip = -1;
}

static void note(const Nest *n, Shape *s, int k, Spot a, Spot b)
{
    if (s->near[k >> 6] >> (k & 63) & 1) return;
    const Spot v[] = {a, b};
    const double y = fmin(a.y, b.y), z = fmax(a.y, b.y);
    for (const Span *o = n->view[k].v, *end = o + n->view[k].n; o < end; ++o)
        if (z >= o->y - MARGIN && y <= o->z + MARGIN && !beside(o, v, 2)) s->near[k >> 6] |= UINT64_C(1) << (k & 63);
}

static bool add_piece(const Nest *n, Shape *s, int k, int turn, Spot from, Spot to)
{
    if (!ROOM(s, s->spot, s->spot_room, s->spots + 2)) return false;
    const Spot *end = s->spot + s->spots - 1;
    if (s->strip != k || s->line[s->lines - 1].turn != turn || end->y != from.y) {
        end_line(s);
        if (!ROOM(s, s->line, s->line_room, s->lines + 1)) return false;
        s->line[s->lines] = (Line){.first = s->spots, .turn = turn, .next = s->of[k]};
        s->of[k] = s->lines++;
        s->strip = k;
        s->spot[s->spots++] = from;
    } else if (end->x != from.x) {
        note(n, s, k, *end, from);
        s->spot[s->spots++] = from;
    }
    s->spot[s->spots++] = to;
    note(n, s, k, from, to);
    return true;
}

static bool add_segment(const Nest *n, Shape *s, Spot a, Spot b)
{
    const int turn = way(a, b);
    const Spot p = turn > 0 ? a : b, q = turn > 0 ? b : a;
    const double height = n->im->h, slope = (q.x - p.x) / (q.y - p.y);
    if (!turn || q.y <= 0 || p.y >= height) return true;
    const int first = first_strip(p.y), last = last_strip(q.y, n->strips);
    if ((s->work += last - first + 2) > MOST) return false;
    for (int i = 0; i <= last - first; ++i) {
        const int k = turn > 0 ? first + i : last - i;
        if (!n->view[k].n) continue;
        const double top = k * ROWS, end = fmin(top + ROWS, height);
        const Spot v[] = {p.y < top ? (Spot){top, p.x + (top - p.y) * slope} : p,
                          q.y > end ? (Spot){end, p.x + (end - p.y) * slope} : q};
        if (v[0].y < v[1].y && !add_piece(n, s, k, turn, v[turn < 0], v[turn > 0])) return false;
    }
    return true;
}

// A closed line starts where it turns, so that nothing that goes one way falls into two.
static bool add_contour(const Nest *n, Shape *s, const Spot *v, int count)
{
    int last = 0, start = 0;
    for (int i = count - 1; i >= 0 && !last; --i) last = way(v[i], v[i + 1 == count ? 0 : i + 1]);
    if (!last) return true;
    while (way(v[start], v[start + 1 == count ? 0 : start + 1]) * last >= 0)
        if (++start == count) return false;
    for (int k = 0, i = start; k < count; ++k) {
        const int j = i + 1 == count ? 0 : i + 1;
        if (!add_segment(n, s, v[i], v[j])) return false;
        i = j;
    }
    end_line(s);
    return true;
}

static inline Spot halfway(Spot a, Spot b) { return (Spot){.5 * (a.y + b.y), .5 * (a.x + b.x)}; }

// So many chords stay within 1/256 of a pixel. For what is apart one is enough: it lies among the same points.
static bool add_curve(const Nest *n, Shape *s, Track *t, const Spot p[4], int chords)
{
    enum { FEW = 4 };
    if (chords > 1 && apart(n, s, p, 4)) chords = 1;
    if (chords > FEW) {
        const Spot m = halfway(p[1], p[2]), a = halfway(p[0], p[1]), b = halfway(a, m), d = halfway(p[2], p[3]),
                   c = halfway(m, d), e = halfway(b, c);
        const Spot first[] = {p[0], a, b, e}, second[] = {e, c, d, p[3]};
        return s->work <= MOST && add_curve(n, s, t, first, (chords + 1) / 2) &&
               add_curve(n, s, t, second, (chords + 1) / 2);
    }
    if (!ROOM(t, t->v, t->room, t->n + chords)) return false;
    for (int i = 1; i < chords; ++i) {
        const double u = (double)i / chords, w = 1 - u;
        const double a = w * w * w, b = 3 * w * w * u, c = 3 * w * u * u, d = u * u * u;
        t->v[t->n++] = (Spot){a * p[0].y + b * p[1].y + c * p[2].y + d * p[3].y,
                              a * p[0].x + b * p[1].x + c * p[2].x + d * p[3].x};
    }
    t->v[t->n++] = p[3];
    return true;
}

// The second derivative bounds how far a curve bends away from its chords.
static int chords_of(const Spot p[4])
{
    const double ax = p[0].x - 2 * p[1].x + p[2].x, ay = p[0].y - 2 * p[1].y + p[2].y;
    const double bx = p[1].x - 2 * p[2].x + p[3].x, by = p[1].y - 2 * p[2].y + p[3].y;
    const double bend = 6 * sqrt(fmax(ax * ax + ay * ay, bx * bx + by * by));
    return bend < 0x1p36 ? (int)sqrt(bend * 32) + 1 : 0;
}

static bool trace(const Nest *n, Shape *s, Track *t, Path path, Matrix m)
{
    t->n = 0;
    Spot prev = {0};
    for (int i = 0; i < path.n; ++i) {
        const Vertex *v = path.v + i;
        Spot p[4] = {prev};
        const int more = v->verb == CONTROL ? 3 : 1;
        if (i + more > path.n) return false;
        for (int k = 0; k < more; ++k) {
            const Point q = map(m, v[k].p.x, v[k].p.y);
            if (!(fabs(q.x) < 1e12 && fabs(q.y) < 1e12)) return false;
            p[k + 1] = (Spot){q.y, q.x};
        }
        if (v->verb == MOVE && t->n) {
            if (!add_contour(n, s, t->v, t->n)) return false;
            t->n = 0;
        }
        if (more == 3) {
            const int chords = chords_of(p);
            if (!chords || !add_curve(n, s, t, p, chords)) return false;
        } else {
            if (!ROOM(t, t->v, t->room, t->n + 1)) return false;
            t->v[t->n++] = p[1];
        }
        prev = p[more];
        i += more - 1;
    }
    return !t->n || add_contour(n, s, t->v, t->n);
}

// Whether an outline that is apart from all that is open in a strip goes around it: only the lines on
// the left count, and none of them may begin or end beside it.
static bool goes_around(const View *w, const Shape *s, int k)
{
    for (const Span *a = w->v, *end = a + w->n; a < end; ++a) {
        const double y = .5 * (a->y + a->z), x = a->x[0] + (y - a->y) * a->slope[0];
        int winding = 0;
        for (int j = s->of[k]; j >= 0; j = s->line[j].next) {
            const Line *l = s->line + j;
            const Spot *v = s->spot + l->first, *last = v + l->n - 1;
            if (v->y >= a->z || last->y <= a->y || l->lo >= x) continue;
            const double at = fmin(fmax(y, v->y), last->y);
            while (v[1].y < at) ++v;
            if (l->hi >= x && x_at(v, at) >= x) continue;
            if (s->spot[l->first].y > a->y || last->y < a->z) return false;
            winding += l->turn;
        }
        if (s->even ? !(winding & 1) : !winding) return false;
    }
    return true;
}

static inline int depth_of(const Clip *c) { return c ? c->depth : 0; }
static inline Path path_of(const Step *s) { return s->clip ? s->clip->path : s->op->draw->path; }
static inline Matrix place_of(const Step *s) { return s->clip ? concat(s->op->base, s->clip->ctm) : s->op->ctm; }
static bool upright(const Step *s, Box *b)
{
    const Matrix m = place_of(s);
    if (!matrix_ok(m) || !axial(m) || !path_box(path_of(s), b)) return false;
    *b = s->crop ? clip_area(m, *b) : mapped_box(m, *b);
    return true;
}

static void drop_lines(Shape *s)
{
    s->spot = budget_resize(s->budget, s->spot, 0);
    s->line = budget_resize(s->budget, s->line, 0);
    s->spot_room = s->line_room = 0;
}

static bool prepare(void *ctx, int job, int slot)
{
    const Nest *n = ctx;
    const Step *step = n->step + n->begin + job;
    const Draw *d = step->op->draw;
    Shape *s = n->shape + job;
    Track *t = n->track + slot;
    s->work = 0;
    if (step->act == PAINT || step->act == BACK) return true;
    if (!s->of) {
        s->of = mem_new((size_t)n->strips, sizeof *s->of);
        s->near = mem_new((size_t)n->words, sizeof *s->near);
        if (!s->of || !s->near) return false;
    }
    if (s->spot_room > 1 << 16) drop_lines(s);
    memset(s->of, -1, (size_t)n->strips * sizeof *s->of);
    memset(s->near, 0, (size_t)n->words * sizeof *s->near);
    s->spots = s->lines = 0;
    s->strip = -1;
    const Path path = path_of(step);
    const Matrix m = place_of(step);
    if (!matrix_ok(m)) return false;
    s->even = step->clip ? step->clip->even : d->kind == FILL && d->even;
    Box b;
    bool ok;
    if (!step->clip && d->kind == STROKE) {
        ok = stroke_in(&t->pen, path, m, d->pen, 1. / 128, n->window) &&
             trace(n, s, t, view_path(&t->pen), IDENTITY);
    } else if (upright(step, &b)) {
        const Spot v[] = {{b.y0, b.x0}, {b.y0, b.x1}, {b.y1, b.x1}, {b.y1, b.x0}};
        ok = !nonempty(b) || add_contour(n, s, v, 4);
    } else ok = trace(n, s, t, path, m);
    if (!ok) return false;
    for (int k = 0; k < n->strips; ++k) {
        const uint64_t bit = UINT64_C(1) << (k & 63);
        if (!(s->near[k >> 6] & bit) && !goes_around(n->view + k, s, k)) s->near[k >> 6] |= bit;
    }
    for (int i = 0; i < s->lines; ++i) s->line[i].v = s->spot + s->line[i].first;
    for (int i = 0; i < n->words; ++i) n->told[i * BLOCK + job] |= s->near[i];
    return true;
}

// ---- Edges ----

static bool stretch(Strip *b, Edge *e, int need)
{
    if (need <= e->room) return true;
    if (need > INT32_MAX / 64) return false;
    int room = e->room ? e->room : 8;
    while (room < need) room *= 2;
    Spot *v = budget_resize(b->budget, NULL, (size_t)room * (sizeof(Tint) + sizeof *v));
    if (!v) return false;
    Tint *out = (Tint *)(void *)(v + room);
    if (e->n) {
        memcpy(v, e->v, (size_t)e->n * sizeof *v);
        memcpy(out, e->out, (size_t)e->n * sizeof *out);
    }
    budget_resize(b->budget, e->v, 0);
    e->v = v;
    e->out = out;
    e->room = room;
    return true;
}

static bool start(Strip *b, Edge *e, int need)
{
    e->n = 0;
    e->lo = INFINITY;
    e->hi = -INFINITY;
    b->work -= need;
    return stretch(b, e, need);
}

static inline void put(Edge *e, double y, double x, Tint out)
{
    if (x < e->lo) e->lo = x;
    if (x > e->hi) e->hi = x;
    e->v[e->n] = (Spot){y, x};
    e->out[e->n++] = out;
}

static void swap_edges(Edge *a, Edge *b)
{
    const Edge c = *a;
    *a = *b;
    *b = c;
}

// Count the area on the right of a straight line.
static void lay(Strip *b, double y, double x, double z, double u, Channels color)
{
    const double slope = (u - x) / (z - y), y0 = y, x0 = x;
    b->from = fmin(b->from, fmin(x, u));
    b->to = fmax(b->to, fmax(x, u));
    int row = (int)y;
    Delta *line = b->pixel + (size_t)(row - b->top) * b->stride;
    for (;; line += b->stride) {
        const bool last = z <= ++row;
        const double to = last ? z : row, at = last ? u : x0 + (to - y0) * slope;
        if (x < at) span(line + ((int)x - b->left), x, at, to - y, &color);
        else span(line + ((int)at - b->left), at, x, to - y, &color);
        if (last) return;
        y = to;
        x = at;
    }
}

// Between two heights, what lies beyond piece i of the left (1) or the right edge (-1) keeps this paint for good.
static inline void pay(Strip *b, const Edge *e, int i, double y, double z, Tint v, int sign)
{
    const Tint due = v - e->out[i];
    if (z <= y || (due[0] == 0 && due[1] == 0 && due[2] == 0 && due[3] == 0)) return;
    b->work -= 1 + (int64_t)(z - y);
    const Spot *p = e->v + i;
    lay(b, y, y == p->y ? p->x : x_at(p, y), z, x_at(p, z), __builtin_convertvector(due, Channels) * (sign * 0x1p30));
}

static void settle(Strip *b, const Cell *c, double y, double z, Tint v)
{
    for (int k = 0; k < 2; ++k) {
        const Edge *e = c->edge + k;
        b->work -= e->n;
        for (int i = 0; i + 1 < e->n && e->v[i].y < z; ++i)
            if (e->v[i + 1].y > y) pay(b, e, i, fmax(y, e->v[i].y), fmin(z, e->v[i + 1].y), v, k ? -1 : 1);
    }
}

// The part of an edge between two heights. The paint beyond it is the one given, or else what it was.
static bool portion(Strip *b, Edge *to, const Edge *from, double y, double z, const Tint *out)
{
    const Spot *p = from->v;
    if (!start(b, to, from->n + 1)) return false;
    int i = 0;
    while (p[i + 1].y <= y && p[i + 1].y < z) ++i;
    put(to, y, x_at(p + i, y), out ? *out : from->out[i]);
    for (++i; p[i].y < z; ++i) put(to, p[i].y, p[i].x, out ? *out : from->out[i]);
    put(to, z, x_at(p + i - 1, z), out ? *out : from->out[i - 1]);
    return true;
}

// Put other spots in the place of some.
static bool splice(Strip *b, Edge *e, int first, int last, Edge *by)
{
    const int rest = e->n - last - 1, n = first + by->n + rest;
    if (!first && !rest) {
        swap_edges(e, by);
        return true;
    }
    if (!stretch(b, e, n)) return false;
    memmove(e->v + first + by->n, e->v + last + 1, (size_t)rest * sizeof *e->v);
    memmove(e->out + first + by->n, e->out + last + 1, (size_t)rest * sizeof *e->out);
    memcpy(e->v + first, by->v, (size_t)by->n * sizeof *e->v);
    memcpy(e->out + first, by->out, (size_t)by->n * sizeof *e->out);
    e->n = n;
    e->lo = INFINITY;
    e->hi = -INFINITY;
    for (int i = 0; i < n; ++i) {
        const double x = e->v[i].x;
        if (x < e->lo) e->lo = x;
        if (x > e->hi) e->hi = x;
    }
    return true;
}

// Move an edge to where the line lies further inside. The line is there at all its heights.
static bool bound(Strip *b, Edge *e, int side, const Line *line, Tint v, Rows *moved)
{
    if (side ? line->lo >= e->hi - NEAR : line->hi <= e->lo + NEAR) return true;
    const int sign = side ? -1 : 1, n = e->n;
    const Spot *p = e->v, *q = line->v, *begin;
    const double end = p[n - 1].y;
    int first = n, last = -1, inside = 0, corners = 0;
    while (q[1].y <= p->y) ++q;
    begin = q;
    // Most of a long edge stays where it is. Find the spots around the part that does not.
    for (int i = 0;; ++q) {
        const double slope = q[1].y > q->y ? (q[1].x - q->x) / (q[1].y - q->y) : 0;
        while (i < n && p[i].y <= q[1].y) {
            enum { SOME = 16 };
            const int stop = i + SOME <= n && p[i + SOME - 1].y <= q[1].y ? i + SOME : i + 1;
            int64_t hits = 0;
            for (int j = i; j < stop; ++j) hits += (q->x + (p[j].y - q->y) * slope - p[j].x) * sign > NEAR;
            for (int j = i; hits && j < stop; ++j) {
                if ((q->x + (p[j].y - q->y) * slope - p[j].x) * sign <= NEAR) continue;
                if (first > j - 1) first = j - 1;
                last = j + 1;
                ++inside;
            }
            i = stop;
        }
        if (i == n) break;
        ++corners;
        if ((q[1].x - (p[i - 1].y == q[1].y ? p[i - 1].x : x_at(p + i - 1, q[1].y))) * sign <= NEAR) continue;
        if (first > i - 1) first = i - 1;
        last = i;
        ++inside;
    }
    b->work -= n + corners;
    if (!inside) return true;
    if (first < 0) first = 0;
    if (last > n - 1) last = n - 1;
    Edge *to = &b->spare;
    if (!start(b, to, 3 * (last - first + corners) + 8)) return false;
    double y = p[first].y;
    const double stop = p[last].y;
    if (y < moved->y) moved->y = y;
    if (stop > moved->z) moved->z = stop;
    if (inside == n + corners) {
        for (int i = 0; i + 1 < n; ++i) pay(b, e, i, p[i].y, p[i + 1].y, v, sign);
        put(to, y, x_at(begin, y), v);
        for (q = begin + 1; q->y < end; ++q) put(to, q->y, q->x, v);
        put(to, end, x_at(q - 1, end), v);
        swap_edges(e, to);
        return true;
    }
    int i = first;
    for (q = begin; q[1].y <= y;) ++q;
    double from = y, at[2] = {p[i].x, x_at(q, y)};
    int mode = -1;  // 1 as long as it follows the line, 0 where it stays
    if (first) {
        put(to, y, at[0], e->out[i]);
        mode = 0;
    }
    while (y < stop) {
        for (; p[i + 1].y <= y; from = y) {
            if (mode == 1) pay(b, e, i, from, y, v, sign);
            at[0] = p[++i].x;
            if (!mode) put(to, y, at[0], e->out[i]);
        }
        while (q[1].y <= y) {
            at[1] = (++q)->x;
            if (mode == 1) put(to, y, at[1], v);
        }
        const double z = fmin(p[i + 1].y, q[1].y), next[2] = {x_at(p + i, z), x_at(q, z)};
        const double d = (at[1] - at[0]) * sign - NEAR, f = (next[1] - next[0]) * sign - NEAR;
        const int then[2] = {d > 0 || (d == 0 && f > 0), f > 0 || (f == 0 && d > 0)};
        double turn = y, x[2] = {at[0], at[1]};
        for (int k = 0; k < 2; ++k) {
            const int now = then[k];
            if (now == mode) continue;
            if (k) {
                const double t = d / (d - f);
                turn = fmin(z, y + t * (z - y));
                for (int j = 0; j < 2; ++j) x[j] = at[j] + t * (next[j] - at[j]);
            }
            if (mode >= 0 && fabs(x[0] - x[1]) > 2 * NEAR) put(to, turn, x[mode], v);
            if (mode == 1) pay(b, e, i, from, turn, v, sign);
            from = turn;
            put(to, turn, x[now], now ? v : e->out[i]);
            mode = now;
        }
        y = z;
        at[0] = next[0];
        at[1] = next[1];
    }
    // It may go on in another place at the same height.
    const Spot rest = e->v[last];
    if (mode == 1) pay(b, e, i, from, stop, v, sign);
    if (mode == 1 || at[0] != rest.x) put(to, stop, at[mode], v);
    if (!mode || last < n - 1) put(to, stop, rest.x, e->out[last]);
    return splice(b, e, first, last, to);
}

// ---- Cells ----

static Cell *add_cell(Strip *b, Cells *l)
{
    if (l->n == 4 * CELLS) return NULL;
    if (l->n == l->room) {
        const int old = l->room;
        if (!ROOM(b, l->v, l->room, l->n + 1)) return NULL;
        memset(l->v + old, 0, (size_t)(l->room - old) * sizeof *l->v);
    }
    Cell *c = l->v + l->n++;
    c->edge[0].n = c->edge[1].n = 0;
    c->loose = false;
    return c;
}

// The part of a cell between two heights
static bool add_part(Strip *b, Cells *l, const Cell *whole, double y, double z, const Tint *left, const Tint *right)
{
    const Cell c = *whole;  // it may be in the same list
    Cell *n = add_cell(b, l);
    if (!n) return false;
    n->top = y;
    n->end = z;
    n->ink = c.ink;
    n->loose = true;
    return portion(b, n->edge, c.edge, y, z, left) && portion(b, n->edge + 1, c.edge + 1, y, z, right);
}

static void swap_cells(Cell *a, Cell *b)
{
    const Cell c = *a;
    *a = *b;
    *b = c;
}

static void drop_cell(Cells *l, int i) { swap_cells(l->v + i, l->v + --l->n); }

// The piece that goes down from some height
static const Spot *piece_at(const Edge *e, double y)
{
    int i = 0, j = e->n - 1;
    while (i + 1 < j) {
        const int k = (i + j) / 2;
        if (e->v[k].y <= y) i = k;
        else j = k;
    }
    return e->v + i;
}

// How wide a cell is between two heights, at least and at most. List where it is wider than nothing.
static int measure(Strip *b, const Cell *c, Rows r, double *least, double *most)
{
    const Spot *p = piece_at(c->edge, r.y), *q = piece_at(c->edge + 1, r.y);
    int n = 0;
    *least = INFINITY;
    *most = -INFINITY;
    for (double y = r.y; y < r.z;) {
        while (p[1].y <= y) ++p;
        while (q[1].y <= y) ++q;
        const double z = fmin(r.z, fmin(p[1].y, q[1].y)), w = x_at(q, y) - x_at(p, y), u = x_at(q, z) - x_at(p, z);
        *least = fmin(*least, fmin(w, u));
        *most = fmax(*most, fmax(w, u));
        if (w > 0 || u > 0) {
            const double from = w < 0 ? y + (z - y) * (w / (w - u)) : y, to = u < 0 ? y + (z - y) * (w / (w - u)) : z;
            if (n && b->open[n - 1].z == from) b->open[n - 1].z = to;
            else b->open[n++] = (Rows){from, to};
        }
        y = z;
        --b->work;
    }
    return n;
}

// Where its edges have passed each other, nothing is left of a cell.
static bool pinch(Strip *b, Cells *l, int i, Tint v, Rows moved)
{
    Cell *c = l->v + i;
    if (!(moved.y < moved.z) || c->edge[0].hi + NEAR < c->edge[1].lo) return true;
    double least, most;
    if (!ROOM(b, b->open, b->open_room, c->edge[0].n + c->edge[1].n)) return false;
    (void)measure(b, c, moved, &least, &most);
    if (most > NEAR && least >= -NEAR) return true;
    const Rows all = {c->top, c->end};
    const int n = measure(b, c, all, &least, &most);
    if (most > NEAR && least >= -NEAR) return true;
    double done = all.y;
    for (int k = 0; most > NEAR && k < n; ++k) {
        const Rows r = b->open[k];
        if (r.z - r.y <= NEAR) continue;
        settle(b, l->v + i, done, r.y, v);
        done = r.z;
        if (!add_part(b, l, l->v + i, r.y, r.z, NULL, NULL)) return false;
    }
    settle(b, l->v + i, done, all.z, v);
    l->v[i].edge[0].n = 0;
    return true;
}

// Join two cells, one of which begins where the other ends. An edge may go on in another place there.
static bool extend(Strip *b, Edge *e, const Edge *more)
{
    if (!stretch(b, e, e->n + more->n)) return false;
    int n = e->n, from = 0;
    const Spot *p = more->v, *k = e->v + n - 1;
    e->out[n - 1] = more->out[0];
    if (fabs(p->x - k->x) < 1e-11) {
        from = 1;
        // Leave out the spot between them if it is none.
        if (n > 1 && k->y > k[-1].y && p[1].y > k[-1].y && !memcmp(e->out + n - 2, more->out, sizeof(Tint)) &&
            fabs(k[-1].x + (k->y - k[-1].y) * ((p[1].x - k[-1].x) / (p[1].y - k[-1].y)) - k->x) < 1e-11)
            --n;
    }
    memcpy(e->v + n, p + from, (size_t)(more->n - from) * sizeof *p);
    memcpy(e->out + n, more->out + from, (size_t)(more->n - from) * sizeof(Tint));
    if (!from) e->v[n].y = e->v[n - 1].y;
    e->n = n + more->n - from;
    e->lo = fmin(e->lo, more->lo);
    e->hi = fmax(e->hi, more->hi);
    return true;
}

// How wide the opening from one cell down to another is, or -1
static double opening(const Cell *c, const Cell *d)
{
    const double y = c->end;
    if (fabs(d->top - y) > 2 * NEAR || memcmp(&c->ink, &d->ink, sizeof c->ink)) return -1;
    double x[2];
    for (int k = 0; k < 2; ++k) {
        if (d->edge[k].v[1].y < y) return -1;
        const double u = c->edge[k].v[c->edge[k].n - 1].x, v = d->edge[k].v[0].x;
        x[k] = k ? fmin(u, v) : fmax(u, v);
    }
    return x[1] - x[0];
}

// The cell above or below another one with the widest opening to it, or -1
static int neighbour(const Strip *b, const Cells *l, int i, bool below)
{
    enum { SOME = 16 };
    const Cell *c = l->v + i;
    const double y = below ? c->end : c->top, *at = below ? b->tops : b->ends;
    int best = -1;
    double most = -NEAR;
    for (int k = 0, stop; k < l->n; k = stop) {
        stop = k + SOME < l->n ? k + SOME : l->n;
        int64_t hits = 0;
        for (int j = k; j < stop; ++j) hits += fabs(at[j] - y) <= 2 * NEAR;
        for (int j = k; hits && j < stop; ++j) {
            const double width = j == i ? -1 : below ? opening(c, l->v + j) : opening(l->v + j, c);
            if (width <= most) continue;
            most = width;
            best = j;
        }
    }
    return best;
}

static double area_of(const Cell *c)
{
    double sum = 0;
    for (int k = 0; k < 2; ++k)
        for (const Spot *p = c->edge[k].v, *last = p + c->edge[k].n - 1; p < last; ++p)
            sum += (p[1].y - p->y) * .5 * (p->x + p[1].x) * (k ? 1 : -1);
    return sum;
}

// Where an edge comes to some height, and where it goes on. Each time it is asked further down.
static void across(const Edge *e, int *i, double y, double x[2])
{
    while (e->v[*i].y < y) ++*i;
    x[0] = x[1] = x_at(e->v + *i - 1, y);
    for (int j = *i; j < e->n && e->v[j].y == y; ++j) x[1] = e->v[j].x;
}

// Part a cell where only a narrow opening leads on: what is beyond may fit better to another one.
static bool part(Strip *b, Cells *l, int i)
{
    int step[2] = {1, 1}, at[2] = {1, 1};
    for (double y = l->v[i].top;;) {
        const Cell *c = l->v + i;
        const double top = c->top, end = c->end;
        double next = end, x[2][2];
        for (int k = 0; k < 2; ++k) {
            const Edge *e = c->edge + k;
            int *j = step + k;
            while (*j < e->n && (e->v[*j].y != e->v[*j - 1].y || e->v[*j].y <= y + NEAR)) ++*j;
            if (*j < e->n) next = fmin(next, e->v[*j].y);
        }
        y = next;
        if (y >= end - NEAR) return true;
        for (int k = 0; k < 2; ++k) across(c->edge + k, at + k, y, x[k]);
        const double common = fmin(x[1][0], x[1][1]) - fmax(x[0][0], x[0][1]);
        if (2 * common >= fmax(x[1][0] - x[0][0], x[1][1] - x[0][1])) continue;
        if (!add_part(b, l, c, top, y, NULL, NULL)) return false;
        l->v[i].top = y;
        for (int k = 0; k < 2; ++k) {
            Edge *e = l->v[i].edge + k;
            if (!portion(b, &b->spare, e, y, end, NULL)) return false;
            swap_edges(&b->spare, e);
            step[k] = at[k] = 1;
        }
    }
}

static void drop_listed(Strip *b, Cells *l, int i)
{
    drop_cell(l, i);
    b->tops[i] = b->tops[l->n];
    b->ends[i] = b->ends[l->n];
}

// Cells have been parted between corners that are far away. Join again what lies one above the other.
// A crumb that is left over keeps its paint for good.
static bool join(Strip *b, Cells *l, bool gone)
{
    for (int i = 0, count = l->n; i < count; ++i)
        if (l->v[i].loose && !part(b, l, i)) return false;
    if (!ROOM(b, b->tops, b->top_room, l->n) || !ROOM(b, b->ends, b->end_room, l->n)) return false;
    for (int i = 0; i < l->n; ++i) {
        b->tops[i] = l->v[i].top;
        b->ends[i] = l->v[i].end;
    }
    for (int i = 0; i < l->n;) {
        Cell *c = l->v + i;
        if (!c->loose) {
            ++i;
            continue;
        }
        int upper = -1, lower = -1;
        for (int below = 0; below < 2 && upper < 0; ++below) {
            const int j = neighbour(b, l, i, below);
            if (j < 0 || neighbour(b, l, j, !below) != i) continue;
            upper = below ? i : j;
            lower = below ? j : i;
        }
        b->work -= 8 + l->n / 8;
        if (upper < 0) {
            c->loose = false;
            if (area_of(c) < CRUMB) {
                settle(b, c, c->top, c->end, gone ? (Tint){0} : c->ink);
                drop_listed(b, l, i);
            } else ++i;
            continue;
        }
        for (int k = 0; k < 2; ++k)
            if (!extend(b, l->v[upper].edge + k, l->v[lower].edge + k)) return false;
        l->v[upper].end = b->ends[upper] = b->ends[lower];
        l->v[upper].loose = true;
        drop_listed(b, l, lower);
        i = upper < lower ? upper : lower;
    }
    return true;
}

// ---- Layout of an outline in a strip ----

static bool near_lines(Strip *b, const Shape *s)
{
    b->lines = 0;
    for (int i = s->of[b->top / ROWS]; i >= 0; i = s->line[i].next) {
        if (!ROOM(b, b->line, b->line_room, b->lines + 1)) return false;
        b->line[b->lines++] = s->line[i];
    }
    b->work -= b->lines;
    return true;
}

static bool cell_lines(Strip *b, const Cells *l)
{
    if (!ROOM(b, b->line, b->line_room, 2 * l->n)) return false;
    b->lines = 0;
    for (int i = 0; i < l->n; ++i)
        for (int k = 0; k < 2; ++k) {
            const Edge *e = l->v[i].edge + k;
            b->line[b->lines++] = (Line){.v = e->v, .n = e->n, .turn = k ? -1 : 1, .lo = e->lo, .hi = e->hi};
        }
    return true;
}

static inline double line_top(const Line *l) { return l->v[0].y; }
static inline double line_end(const Line *l) { return l->v[l->n - 1].y; }

// How two lines lie to each other from some height on: the first difference, or the first height at which
// the one on the left has come to the right of the other.
static double follow(Strip *b, const Line *l, const Line *r, double y, bool crossing)
{
    const Spot *p = l->v, *q = r->v;
    const double end = fmin(line_end(l), line_end(r));
    while (y < end) {
        while (p[1].y <= y) ++p;
        while (q[1].y <= y) ++q;
        const double z = fmin(p[1].y, q[1].y);
        const double d = (y == q->y ? q->x : x_at(q, y)) - (y == p->y ? p->x : x_at(p, y));
        const double f = x_at(q, z) - x_at(p, z);
        --b->work;
        if (crossing) {
            if (d < -NEAR) return y;
            if (f < -NEAR) return d > 0 ? y + (z - y) * (d / (d - f)) : y;
        } else {
            if (fabs(d) > NEAR) return d;
            if (fabs(f) > NEAR) return f;
        }
        y = z;
    }
    return crossing ? INFINITY : 0;
}

static bool add_band(Strip *b, Layout *l, double y, double z, const int *order, int n, bool even)
{
    if (!ROOM(b, l->band, l->band_room, l->bands + 1) || !ROOM(b, l->part, l->part_room, l->parts + n + 1))
        return false;
    Band *a = l->band + l->bands;
    *a = (Band){y, z, l->parts, 0};
    int winding = 0;
    for (int i = 0; i < n; ++i) {
        const bool was = even ? winding & 1 : winding != 0;
        winding += b->line[order[i]].turn;
        if (was == (even ? winding & 1 : winding != 0)) continue;
        Part *p = l->part + a->first + a->n;
        if (was) {
            p->line[1] = order[i];
            ++a->n;
            continue;
        }
        // Two parts that touch all the way are one.
        if (a->n) {
            const Line *left = b->line + p[-1].line[1], *right = b->line + order[i];
            if (left->hi >= right->lo - NEAR && follow(b, left, right, y, false) == 0) {
                --a->n;
                continue;
            }
        }
        p->line[0] = order[i];
        p->line[1] = -1;
    }
    if (even ? winding & 1 : winding != 0) ++a->n;
    // So are two bands with the same parts.
    if (l->bands && a[-1].n == a->n && a[-1].z == y &&
        !memcmp(l->part + a[-1].first, l->part + a->first, (size_t)a->n * sizeof *l->part)) {
        a[-1].z = z;
        return true;
    }
    l->parts += a->n;
    ++l->bands;
    return true;
}

static bool lay_out(Strip *b, bool even)
{
    Layout *l = &b->in;
    l->bands = l->parts = 0;
    if (!ROOM(b, b->order, b->order_room, b->lines + 1)) return false;
    int *order = b->order, n = 0, next = 0;
    double y = b->top;
    if (b->lines == 2) {
        const Line *p = b->line, *q = p + 1;
        const bool swap = p->lo > q->lo;
        if ((swap ? q->hi <= p->lo : p->hi <= q->lo) && line_top(p) == line_top(q) && line_end(p) == line_end(q)) {
            order[0] = swap;
            order[1] = !swap;
            const double from = line_top(p), to = line_end(p);
            return (from <= y || add_band(b, l, y, from, order, 0, even)) && add_band(b, l, from, to, order, 2, even) &&
                   (to >= b->end || add_band(b, l, to, b->end, order, 0, even));
        }
    }
    while (y < b->end) {
        double z = b->end;
        if ((b->work -= b->lines + 1) < 0) return false;
        int kept = 0;
        for (int i = 0; i < n; ++i)
            if (line_end(b->line + order[i]) > y) order[kept++] = order[i];
        n = kept;
        for (int i = 0; i < b->lines; ++i) {
            const Line *e = b->line + i;
            if (line_top(e) > y) z = fmin(z, line_top(e));
            else if (line_end(e) > y && (line_top(e) == y || !next)) order[n++] = i;
        }
        next = 1;
        for (int i = 0; i < n; ++i) z = fmin(z, line_end(b->line + order[i]));
        for (int i = 1; i < n; ++i)
            for (int j = i; j && follow(b, b->line + order[j - 1], b->line + order[j], y, false) < 0; --j) {
                const int k = order[j];
                order[j] = order[j - 1];
                order[j - 1] = k;
            }
        for (int i = 1; i < n; ++i) {
            const Line *p = b->line + order[i - 1], *q = b->line + order[i];
            if (p->hi > q->lo + NEAR) z = fmin(z, follow(b, p, q, y, true));
        }
        if (!(z > y)) z = fmin(b->end, nextafter(y, INFINITY));
        if (!add_band(b, l, y, z, order, n, even)) return false;
        y = z;
    }
    return true;
}

// What lies around the parts
static bool turn_out(Strip *b)
{
    const Layout *in = &b->in;
    Layout *l = &b->out;
    l->bands = l->parts = 0;
    if (!ROOM(b, l->band, l->band_room, in->bands) || !ROOM(b, l->part, l->part_room, in->parts + in->bands))
        return false;
    for (int i = 0; i < in->bands; ++i) {
        const Band a = in->band[i];
        const int first = l->parts;
        int left = -1;
        for (int j = 0; j <= a.n; ++j) {
            const Part *p = in->part + a.first + j;
            const int right = j < a.n ? p->line[0] : -1;
            l->part[l->parts++] = (Part){{left, right}};
            left = j < a.n ? p->line[1] : -1;
        }
        l->band[l->bands++] = (Band){a.y, a.z, first, l->parts - first};
    }
    return true;
}

// ---- Clips and paint ----

// The parts in a band that a cell can have something of
static int near_parts(Strip *b, const Layout *s, const Band *a, const Cell *c, int *stop)
{
    int i = a->first, j = i + a->n;
    b->work -= 1 + a->n;
    for (; i < j; ++i) {
        const int k = s->part[i].line[1];
        if (k < 0 || b->line[k].hi > c->edge[0].lo + NEAR) break;
    }
    for (; i < j; --j) {
        const int k = s->part[j - 1].line[0];
        if (k < 0 || b->line[k].lo < c->edge[1].hi - NEAR) break;
    }
    *stop = j;
    return i;
}

static inline bool holds(const Strip *b, const Part *p, const Cell *c)
{
    return (p->line[0] < 0 || b->line[p->line[0]].hi <= c->edge[0].lo + NEAR) &&
           (p->line[1] < 0 || b->line[p->line[1]].lo >= c->edge[1].hi - NEAR);
}

static bool untouched(Strip *b, const Layout *s, const Cell *c)
{
    const double top = c->top, end = c->end;
    for (const Band *a = s->band, *z = a + s->bands; a < z; ++a) {
        if (a->z <= top + NEAR) continue;
        if (a->y >= end - NEAR) break;
        int stop, i = near_parts(b, s, a, c, &stop);
        if (stop - i != 1 || !holds(b, s->part + i, c)) return false;
    }
    return true;
}

static bool cut_cell(Strip *b, Cells *l, int i, const Part *p, Tint v, Rows moved)
{
    for (int k = 0; k < 2; ++k)
        if (p->line[k] >= 0 && !bound(b, l->v[i].edge + k, k, b->line + p->line[k], v, &moved)) return false;
    return pinch(b, l, i, v, moved);
}

// Leave of the cells what is inside. The rest keeps its paint for good, or if it is gone, the
// paint that comes next.
static bool narrow(Strip *b, Cells *l, const Layout *s, bool gone)
{
    for (int i = 0, count = l->n; i < count; ++i) {
        const Cell *c = l->v + i;
        if (b->work < 0) return false;
        if (untouched(b, s, c)) continue;
        const Tint v = gone ? (Tint){0} : c->ink;
        const double top = c->top, end = c->end;
        const Band *a = s->band, *z = a + s->bands;
        while (a + 1 < z && a->z <= top) ++a;
        int stop, k = near_parts(b, s, a, c, &stop);
        if (a->z >= end && stop - k == 1) {
            if (!cut_cell(b, l, i, s->part + k, v, (Rows){INFINITY, -INFINITY})) return false;
            continue;
        }
        // Each half of the outline goes on in one of the pieces only. For the others it is as if it were new.
        for (; a < z && a->y < end; ++a) {
            const double from = fmax(top, a->y), to = fmin(end, a->z);
            k = near_parts(b, s, a, l->v + i, &stop);
            if (to - from <= NEAR || k == stop) {
                settle(b, l->v + i, from, to, v);
                continue;
            }
            for (int j = k; j < stop; ++j) {
                if (!add_part(b, l, l->v + i, from, to, j == k ? NULL : &v, j == stop - 1 ? NULL : &v) ||
                    !cut_cell(b, l, l->n - 1, s->part + j, v, (Rows){from, to}))
                    return false;
            }
        }
        l->v[i].edge[0].n = 0;
    }
    bool loose = false;
    for (int i = l->n - 1; i >= 0; --i) {
        if (!l->v[i].edge[0].n) drop_cell(l, i);
        else loose |= l->v[i].loose;
    }
    return b->work >= 0 && (!loose || join(b, l, gone));
}

static bool copy_cells(Strip *b, Cells *to, const Cells *from, const Tint *out)
{
    for (int i = 0; i < from->n; ++i) {
        const Cell *c = from->v + i;
        if (!add_part(b, to, c, c->top, c->end, out, out)) return false;
        to->v[to->n - 1].loose = false;
    }
    return true;
}

// Move the cells from one on to the end of another list.
static bool take_cells(Strip *b, Cells *to, Cells *from, int first)
{
    for (int i = first; i < from->n; ++i) {
        Cell *c = add_cell(b, to);
        if (!c) return false;
        swap_cells(c, from->v + i);
    }
    from->n = first;
    return true;
}

static const Tint nothing;

// What this clip cuts off can be painted once more when the clip has been left.
static bool keep(Strip *b, const Step *step)
{
    Cells *l = b->mixed ? &b->parts : &b->whole;
    const int depth = step->clip->depth, first = b->former.n;
    if (step->returns && !copy_cells(b, &b->former, &b->whole, &nothing)) return false;
    for (int i = first; i < b->former.n; ++i) {
        b->former.v[i].depth = depth;
        b->former.v[i].ink = nothing;
    }
    b->aside.n = 0;
    if (!turn_out(b)) return false;
    for (int i = l->n - 1; i >= 0; --i) {
        const Cell *c = l->v + i;
        if (untouched(b, &b->in, c)) continue;
        if (b->mixed && untouched(b, &b->out, c)) {
            Cell *whole = add_cell(b, &b->held);
            if (!whole) return false;
            swap_cells(whole, l->v + i);
            whole->depth = depth;
            drop_cell(l, i);
        } else if (!add_part(b, &b->aside, c, c->top, c->end, &c->ink, &c->ink)) return false;
    }
    if (!narrow(b, &b->aside, &b->out, false)) return false;
    for (int i = 0; i < b->aside.n; ++i) b->aside.v[i].depth = depth;
    return take_cells(b, &b->held, &b->aside, 0);
}

static bool leave(Strip *b, int depth)
{
    if (!b->mixed) {
        const Cells all = b->whole;
        b->whole = b->parts;
        b->parts = all;
        b->mixed = true;
    }
    int n = b->held.n;
    while (n && b->held.v[n - 1].depth > depth) --n;
    if (!take_cells(b, &b->parts, &b->held, n)) return false;
    n = b->former.n;
    while (n && b->former.v[n - 1].depth > depth) --n;
    for (int i = n; i < b->former.n; ++i)
        if (b->former.v[i].depth > b->former.v[n].depth) b->former.n = i;
    b->whole.n = 0;
    return take_cells(b, &b->whole, &b->former, n);
}

static bool cut(Strip *b, const Shape *s, const Step *step)
{
    return near_lines(b, s) && lay_out(b, s->even) && (step->act == CUT || keep(b, step)) &&
           narrow(b, &b->whole, &b->in, false) && (!b->mixed || narrow(b, &b->parts, &b->in, false));
}

// The next paint goes only to what lies in this outline. As long as all that is left does, there is no choice.
static bool pick(Strip *b, const Shape *s)
{
    if (b->picked && !b->pick.n) return true;
    if (!near_lines(b, s) || !lay_out(b, s->even)) return false;
    if (!b->picked) {
        bool all = true;
        for (int i = 0; all && i < b->whole.n; ++i) all = untouched(b, &b->in, b->whole.v + i);
        if (all) return true;
        b->pick.n = 0;
        b->picked = true;
        if (!copy_cells(b, &b->pick, &b->whole, &nothing)) return false;
    }
    return narrow(b, &b->pick, &b->in, true);
}

static bool mix(Tint *under, const Ink *ink)
{
    const Color c = ink->color;
    const double a = ink->alpha;
    if (ink->mode == NORMAL) {
        const double back = 1 - a, v[] = {c.r * a, c.g * a, c.b * a, a};
        for (int i = 0; i < 4; ++i) (*under)[i] = (float)(v[i] + back * (*under)[i]);
        return true;
    }
    // What lies under the region would show in the result.
    if ((*under)[3] < 1) return false;
    const Color mixed = blend_rgb((Color){(*under)[0], (*under)[1], (*under)[2]}, c, a, ink->mode);
    *under = (Tint){(float)mixed.r, (float)mixed.g, (float)mixed.b, 1};
    return true;
}

static bool mix_cells(Cells *l, const Ink *ink)
{
    for (int i = 0; i < l->n; ++i)
        if (!mix(&l->v[i].ink, ink)) return false;
    return true;
}

static bool cover(Strip *b, const Ink *ink)
{
    if (!b->mixed) return mix_cells(&b->whole, ink);
    if (!plain(*ink)) return mix_cells(&b->parts, ink);
    for (int i = 0; i < b->parts.n; ++i) settle(b, b->parts.v + i, b->top, b->end, nothing);
    b->parts.n = 0;
    b->mixed = false;
    return mix_cells(&b->whole, ink);
}

static bool paint_picked(Strip *b, const Ink *ink)
{
    b->picked = false;
    if (!b->pick.n) return true;
    if (!b->mixed) {
        const Cells all = b->whole;
        b->whole = b->parts;
        b->parts = all;
        b->whole.n = 0;
        if (!copy_cells(b, &b->whole, &b->parts, &nothing)) return false;
        for (int i = 0; i < b->whole.n; ++i) b->whole.v[i].ink = nothing;
        b->mixed = true;
    }
    if (!cell_lines(b, &b->pick) || !lay_out(b, false) || !turn_out(b)) return false;
    if (plain(*ink))
        return narrow(b, &b->parts, &b->out, true) && mix_cells(&b->pick, ink) && take_cells(b, &b->parts, &b->pick, 0);
    // Take the cells apart into what is inside and what is outside.
    b->aside.n = 0;
    for (int i = 0; i < b->parts.n; ++i) {
        const Cells one = {b->parts.v + i, 1, 1};
        if (!copy_cells(b, &b->aside, &one, &one.v->ink)) return false;
    }
    return narrow(b, &b->aside, &b->in, false) && mix_cells(&b->aside, ink) && narrow(b, &b->parts, &b->out, false) &&
           take_cells(b, &b->parts, &b->aside, 0);
}

// See from afar what is open in a strip, or will be so again.
static void look(View *w, const Strip *b)
{
    const Cells *l = b->former.n ? &b->former : &b->whole;
    w->n = 0;
    for (int i = 0; i < l->n; ++i) {
        const Cell *c = l->v + i;
        if (b->former.n && c->depth > l->v->depth) return;  // it lies in one of the first
        Span s = {.y = c->top, .z = c->end};
        for (int k = 0; k < 2; ++k) {
            const Edge *e = c->edge + k;
            const Spot *p = e->v, *q = p + e->n - 1;
            const double sign = k ? -1 : 1, slope = l->n > SPANS || q->y - p->y < 1 ? 0 : (q->x - p->x) / (q->y - p->y);
            double off = INFINITY;
            for (; p <= q; ++p) off = fmin(off, (p->x - (p->y - s.y) * slope) * sign);
            s.slope[k] = slope;
            s.x[k] = off * sign - sign * MARGIN;
        }
        if (l->n <= SPANS || !i) w->v[w->n++] = s;
        else {
            Span *all = w->v;
            all->y = fmin(all->y, s.y);
            all->z = fmax(all->z, s.z);
            all->x[0] = fmin(all->x[0], s.x[0]);
            all->x[1] = fmax(all->x[1], s.x[1]);
        }
    }
}

// The last paint of everything counts from the next step on that has to do with this strip.
static bool catch_up(Strip *b, const Nest *n, int last)
{
    if (last <= b->painted) return true;
    b->painted = last;
    return cover(b, &n->step[last].op->draw->ink);
}

static bool descend(void *ctx, int job, int slot)
{
    (void)slot;
    const Nest *n = ctx;
    Strip *b = n->strip + job;
    const uint64_t *told = n->told + (size_t)(job >> 6) * BLOCK, bit = UINT64_C(1) << (job & 63);
    if (!b->whole.n && !b->former.n) return true;
    if (!b->pixel) b->pixel = mem_zero((size_t)(b->end - b->top) * b->stride, sizeof *b->pixel);
    if (!b->pixel) return false;
    for (int i = 0; (b->whole.n || b->former.n) && i < n->count; ++i) {
        const Step *step = n->step + n->begin + i;
        if (!(told[i] & bit) || (!b->whole.n && step->act != BACK)) continue;
        const Shape *s = n->shape + i;
        if (!catch_up(b, n, n->before[i])) return false;
        bool ok;
        if (step->act == BACK) ok = leave(b, depth_of(step->clip));
        else if (step->act == PICK) ok = pick(b, s);
        else if (step->act != PAINT) ok = cut(b, s, step);
        else {
            ok = b->picked ? paint_picked(b, &step->op->draw->ink) : cover(b, &step->op->draw->ink);
            b->painted = n->begin + i;
        }
        // Many paints that shine through each other are quicker elsewhere.
        if (!ok || b->whole.n + b->parts.n > CELLS) return false;
    }
    look(n->view + job, b);
    return true;
}

// Another picture is seen as far as there is paint.
static void lay_over(Byte *to, const Byte *from, const Delta *line, int w)
{
    Delta sum = {0};
    for (int x = 0; x < w; ++x, to += 3, from += 3) {
        sum += line[x];
        const double a = (int32_t)sum[3] * 0x1p-30;
        for (int k = 0; k < 3; ++k) to[k] = quantize((from[k] * a + to[k] * (1 - a)) / 255);
    }
}

// The end of the pixels that are like the one before them
static inline int run_end(const Delta *line, int x, int w)
{
    for (uint64_t v[8]; x + 4 <= w; x += 4) {
        memcpy(v, line + x, sizeof v);
        if (v[0] | v[1] | v[2] | v[3] | v[4] | v[5] | v[6] | v[7]) break;
    }
    for (uint64_t v[2]; x < w; ++x) {
        memcpy(v, line + x, sizeof v);
        if (v[0] | v[1]) break;
    }
    return x;
}

// Paint lies on what is inside. The page has only what is outside of what is open. The line is empty then.
static void lay_inside(uint16_t *to, const Byte *inside, Delta *line, int w)
{
    Delta sum = {0};
    for (int x = 0, end; x < w; x = end) {
        sum += line[x];
        line[x] = (Delta){0};
        end = run_end(line, x + 1, w);
        const Channels c = __builtin_convertvector((SignedDelta)sum, Channels) * (0x1p-30 * 255 * FINE);
        // Together less than half a step
        if (fabs(c[3]) < .1 && fabs(c[0]) < .1 && fabs(c[1]) < .1 && fabs(c[2]) < .1) continue;
        for (int i = 3 * x; i < 3 * end; i += 3)
            for (int k = 0; k < 3; ++k)
                to[i + k] = (uint16_t)lrint(fmin(fmax(to[i + k] + c[k] - c[3] * inside[i + k] / 255, 0), 255 * FINE));
    }
}

// Bring to the page what is paid.
static void show(const Nest *n, Strip *b)
{
    if (!(b->from <= b->to)) return;
    const int first = (int)b->from - b->left, end = (int)b->to - b->left + 2;
    const int w = (end < b->stride - 2 ? end : b->stride - 2) - first;
    for (int y = b->top; y < b->end; ++y) {
        const size_t at = ((size_t)y * n->im->w + b->left + first) * 3;
        Delta *line = b->pixel + (size_t)(y - b->top) * b->stride + first;
        if (n->page) lay_inside(n->page + at, n->inside.data + at, line, w);
        else if (n->over) lay_over(n->im->data + at, n->over->data + at, line, w);
        else apply_deltas(n->im->data + at, line, w);
        for (int x = w; x < end - first; ++x) line[x] = (Delta){0};
    }
    b->from = INFINITY;
    b->to = -INFINITY;
}

static bool finish(void *ctx, int job, int slot)
{
    (void)slot;
    const Nest *n = ctx;
    Strip *b = n->strip + job;
    if (!b->pixel) return true;
    if (b->whole.n && !catch_up(b, n, n->before[0])) return false;
    const Cells *l = b->mixed ? &b->parts : &b->whole;
    for (int i = 0; i < l->n; ++i) settle(b, l->v + i, b->top, b->end, l->v[i].ink);
    show(n, b);
    return true;
}

// Others go on with all that is open. Until it is cut off or comes to the end it counts as black.
static bool hand_over(void *ctx, int job, int slot)
{
    (void)slot;
    const Tint black = {0, 0, 0, 1};
    const Nest *n = ctx;
    Strip *b = n->strip + job;
    if (!b->pixel) return true;
    const Cells *l = b->mixed ? &b->parts : &b->whole;
    for (int i = 0; i < l->n; ++i) settle(b, l->v + i, b->top, b->end, black);
    show(n, b);
    b->parts.n = 0;
    b->mixed = false;
    for (int i = 0; i < b->whole.n; ++i) {
        Cell *c = b->whole.v + i;
        c->ink = nothing;
        for (int k = 0; k < 2; ++k)
            for (int j = 0; j < c->edge[k].n; ++j) c->edge[k].out[j] = black;
    }
    return true;
}

static Box pixels(const Frame *im, Box b)
{ return intersect((Box){floor(b.x0), floor(b.y0), ceil(b.x1), ceil(b.y1)}, (Box){0, 0, im->w, im->h}); }

// Others paint on the picture of what is inside, also the marks since the last time. All clips that do not stay
// have been left.
static bool paint_others(Nest *n, Pool *pool)
{
    const Step *s = n->step + n->begin + n->count;
    if (!parallel(pool, n->strips, hand_over, n)) return false;
    n->begin += n->count + 1;
    n->count = 0;
    n->before[0] = -1;
    Box part = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0; i < n->strips; ++i)
        for (int k = 0; k < n->strip[i].whole.n; ++k) {
            const Cell *c = n->strip[i].whole.v + k;
            part = hull(part, (Box){c->edge[0].lo, c->top, c->edge[1].hi, c->end});
        }
    part = pixels(n->im, part);
    const Placed *from = s->first > n->next ? s->first : n->next;
    n->next = s->op + s->marks;
    return !nonempty(part) || n->others.paint(n->others.arg, &n->inside, from, (int)(n->next - from), s->clip, part);
}

static void drop_cells(Budget *b, Cells *l)
{
    for (int i = 0; i < l->room; ++i)
        for (int k = 0; k < 2; ++k) budget_resize(b, l->v[i].edge[k].v, 0);
    budget_resize(b, l->v, 0);
}

static void drop_nest(Nest *n, int slots)
{
    for (int i = 0; n->strip && i < n->strips; ++i) {
        Strip *b = n->strip + i;
        Cells *cells[] = {&b->whole, &b->parts, &b->pick, &b->aside, &b->held, &b->former};
        void *rest[] = {b->spare.v,  b->line,     b->order,   b->open,     b->tops,
                        b->ends, b->in.band, b->in.part, b->out.band, b->out.part};
        mem_free(b->pixel);
        for (int k = 0; k < 6; ++k) drop_cells(n->budget, cells[k]);
        for (int k = 0; k < 10; ++k) budget_resize(n->budget, rest[k], 0);
    }
    for (int i = 0; n->shape && i < BLOCK; ++i) {
        drop_lines(n->shape + i);
        mem_free(n->shape[i].of);
        mem_free(n->shape[i].near);
    }
    for (int i = 0; n->track && i < slots; ++i) {
        budget_resize(n->budget, n->track[i].v, 0);
        clear_path(&n->track[i].pen);
    }
    mem_free(n->strip);
    mem_free(n->shape);
    mem_free(n->track);
    mem_free(n->view);
    mem_free(n->told);
    mem_free(n->before);
}

// ---- The order of clips and marks ----

static bool same_view(const Placed *a, const Placed *b)
{ return !memcmp(&a->base, &b->base, sizeof(Matrix)) && !memcmp(&a->bounds, &b->bounds, sizeof(Box)); }

// Whether all that a mark paints is an area in one colour
static bool flat(const Placed *op)
{
    const Draw *d = op->draw;
    return (d->kind == FILL || (d->kind == STROKE && !fine_dash(op))) && !d->ink.pattern && !d->ink.mask;
}

static inline const Clip *clip_of(const Placed *op) { return whole_chain(op->draw->clip); }

// Whether a mark covers all that can be seen
static bool fills(const Placed *op, Box window)
{
    Box b;
    if (op->draw->kind != FILL || !matrix_ok(op->ctm) || !axial(op->ctm) || !path_box(op->draw->path, &b)) return false;
    b = mapped_box(op->ctm, b);
    return contains((Box){b.x0 - NEAR, b.y0 - NEAR, b.x1 + NEAR, b.y1 + NEAR}, window);
}

static bool is_box(const Placed *op, const Clip *c)
{
    Box b;
    return axial(concat(op->base, c->ctm)) && path_box(c->path, &b);
}

static bool boxes_only(const Placed *op, const Clip *c)
{
    while (c && is_box(op, c)) c = c->parent;
    return !c;
}

// How many marks belong to a chain that begins somewhere here, and how many come before it. Without a
// chain the answer is 0, and the other number says how far there is none.
static int nested_marks(const Placed *ops, int count, int least, int most, int *before, Chain *found)
{
    // A mark that has left many clips behind is another story, unless those around both have an edge that
    // would show twice.
    int n = 0, deepest = 0, all = 0;
    const int outside = depth_of(clip_of(ops));
    const Clip *deep = clip_of(ops);
    bool others = false, back = false;
    found->wide = false;
    for (; n < count && ops[n].draw->kind != BATCH && same_view(ops, ops + n); ++n) {
        const Clip *c = clip_of(ops + n), *common = clip_common(deep, c);
        const int left = depth_of(deep) - depth_of(common);
        if (left > SIDE && ((all += left) > most || boxes_only(ops + n, common))) break;
        found->wide |= left > SIDE;
        others |= !flat(ops + n);
        back |= left > 0;
        if (left > SIDE || depth_of(c) > depth_of(deep)) deep = c;
        if (depth_of(c) > deepest) deepest = depth_of(c);
    }
    found->tangled = others && back;
    *before = n ? n : 1;
    if (deepest - outside < least) return 0;
    // The chain begins with the first clip that all later marks have in common. What comes before is
    // painted on its own, but not under the same clip: the edge of that would show twice.
    // Marks that lie wholly inside of the first few clips have lost them.
    enum { MORE = 1024 };
    const Clip *c = NULL;
    int begin = 0, first = n;
    for (int i = n - 1; i >= 0; --i) {
        const Clip *own = clip_of(ops + i), *more = first < n ? clip_common(c, own) : own;
        if (!own) continue;
        if (more != c && first < n) begin = first;
        c = more;
        first = i;
    }
    if (c && (first || begin <= MORE)) begin = first;
    if (begin) {
        const Clip *next = clip_up(clip_of(ops + begin), depth_of(clip_of(ops + begin - 1)) + 1);
        if (next && same_outline(ops[begin - 1].draw, next)) --begin;
    }
    *before = begin;
    return n - begin;
}

void nest_find(Chain *c, const Placed *ops, int count, int i)
{
    enum { LEFT = 512 };
    const int least = c->inner ? 1 : LONG;
    if (i < c->begin || (i == c->begin && c->marks)) return;
    c->marks = 0;
    for (c->begin = i; !c->marks && c->begin < count;) {
        // Most pages have no such depth anywhere.
        if (c->deep < c->begin) c->deep = c->begin;
        while (c->deep < count && depth_of(clip_of(ops + c->deep)) < least) ++c->deep;
        int before = count - c->begin;
        if (c->deep < count)
            c->marks = nested_marks(ops + c->begin, before, least, c->begin < c->parted ? SIDE : LEFT, &before, c);
        c->begin += before;
    }
}

// Nothing changes outside the clips that all marks have in common.
static Box within(const Clip *c, Matrix base, Box window)
{
    enum { SOME = 64 };
    Box b = window;
    for (int i = 0; c && i < SOME; ++i, c = c->parent) b = intersect(b, outline_box(c->path, concat(base, c->ctm)));
    return intersect(window, (Box){floor(b.x0), floor(b.y0), ceil(b.x1), ceil(b.y1)});
}

// What a mark is blended with has to be known. If all that is there already has one colour, it is.
static Tint ground_of(const Frame *im, Box window)
{
    const size_t w = (size_t)(ceil(window.x1) - floor(window.x0)) * 3, stride = (size_t)im->w * 3;
    const Byte *v = im->data + (size_t)floor(window.y0) * stride + (size_t)floor(window.x0) * 3;
    if (memcmp(v, v + 3, w - 3)) return nothing;
    for (int y = (int)ceil(window.y1) - (int)floor(window.y0) - 1; y > 0; --y)
        if (memcmp(v, v + y * stride, w)) return nothing;
    return (Tint){v[0] / 255.f, v[1] / 255.f, v[2] / 255.f, 1};
}

typedef struct {
    Step *step;
    int n, room, last;  // of the steps, and the last clip that is left again
    const Clip *in;     // the innermost clip that is in force
    int boxes, first;   // so many clips take whole pixels, and so many are around the first mark
    Box window;
    Tint ground;  // what is there already, if marks have to know it and it is all the same
} Plan;

static void turn_steps(Step *v, int n)
{
    for (int a = 0, z = n - 1; a < z; ++a, --z) {
        const Step s = v[a];
        v[a] = v[z];
        v[z] = s;
    }
}

static bool add_step(Plan *p, Step s)
{
    if (p->n == p->room) {
        const int room = 2 * p->room + 64;
        Step *v = room < INT32_MAX / 4 ? mem_resize(p->step, (size_t)room, sizeof *v) : NULL;
        if (!v) return false;
        p->step = v;
        p->room = room;
    }
    p->step[p->n++] = s;
    return true;
}

// Go on inside a clip and those around it that are not in force yet. The first few stay to the end.
// As everywhere, boxes that have only boxes around them take whole pixels, but not those of the chain itself.
static bool enter(Plan *p, const Clip *to, int stay, const Placed *op)
{
    const int begin = p->n;
    for (const Clip *c = to; c != p->in; c = c->parent)
        if (!add_step(p, (Step){.act = c->depth > stay ? KEEP : CUT, .clip = c, .op = op})) return false;
    turn_steps(p->step + begin, p->n - begin);
    for (int i = begin; i < p->n; ++i) {
        Step *s = p->step + i;
        s->crop = p->boxes == s->clip->depth - 1 && s->clip->depth < p->first && is_box(op, s->clip);
        p->boxes += s->crop;
        s->under = p->last;
        if (s->act == KEEP) p->last = i;
    }
    p->in = to;
    return true;
}

static bool go_back(Plan *p, const Clip *to, const Placed *op)
{
    int last = -1;
    for (; p->last >= 0 && p->step[p->last].clip->depth > depth_of(to); p->last = p->step[last].under) last = p->last;
    if (last >= 0) p->step[last].returns = true;
    if (p->boxes > depth_of(to)) p->boxes = depth_of(to);
    p->in = to;
    return add_step(p, (Step){.act = BACK, .clip = to, .op = op});
}

// How a mark lies among the others
typedef struct {
    int stay;   // so many clips are around it and all later ones
    int crowd;  // so many small areas lie in the same clip, from this one on
    bool flat;
} Place;

// Is one of them blended?
static bool find_places(const Placed *ops, int count, Place *v)
{
    bool blended = false;
    const Clip *all = clip_of(ops + count - 1);
    for (int i = count - 1; i >= 0; --i) {
        const Clip *c = clip_of(ops + i);
        all = clip_common(c, all);
        v[i] = (Place){.stay = depth_of(all), .flat = flat(ops + i)};
        if (!v[i].flat) continue;
        blended |= ops[i].draw->ink.mode != NORMAL;
        if (!fills(ops + i, ops->bounds))
            v[i].crowd = 1 + (i + 1 < count && clip_of(ops + i + 1) == c ? v[i + 1].crowd : 0);
    }
    return blended;
}

// The end of the marks that share a clip with this one that does not stay, so that its edge is cut once. Others
// paint them if one has no area in one colour, or is blended with what is not known, or if there are too many.
static int end_together(const Placed *ops, const Place *v, int count, int i, bool known, bool *others)
{
    enum { MANY = 256 };
    const int stay = v[i].stay;
    const Clip *own = clip_up(clip_of(ops + i), stay + 1);
    int end = i;
    *others = false;
    do {
        *others |= v[end].crowd >= MANY || !v[end].flat || (ops[end].draw->ink.mode != NORMAL && !known);
        ++end;
    } while (depth_of(own) > stay && end < count && v[end].stay == stay &&
             clip_up(clip_of(ops + end), stay + 1) == own);
    return v[i].crowd >= MANY && i + v[i].crowd > end ? i + v[i].crowd : end;
}

// What a mark has in common with the next few. It is not worth to keep what a clip cuts off for less, and each
// time it comes back in more pieces.
static const Clip *shared_clip(const Placed *ops, int count, int i)
{
    enum { FEW = 8 };
    const Clip *c = clip_of(ops + i);
    for (int k = i + 1; k < count && k < i + FEW; ++k) c = clip_common(c, clip_of(ops + k));
    return c;
}

// A mark goes on in the clips that it has in common with the one before or the next ones. The others only say
// where it paints.
static bool plan_mark(Plan *p, const Placed *op, const Clip *later, const Clip *shared, const Place *v, bool *whole)
{
    const Clip *own = clip_of(op), *common = clip_common(p->in, own);
    if (common != p->in && !go_back(p, common, op)) return false;
    if (depth_of(shared) > depth_of(p->in) && !enter(p, shared, v->stay, op)) return false;
    *whole = own == p->in;
    for (const Clip *c = own; c != p->in; c = c->parent)
        if (!add_step(p, (Step){.act = PICK, .clip = c, .op = op})) return false;
    const Clip *next = *whole ? clip_up(later, depth_of(own) + 1) : NULL;
    if (next && next->parent == own && same_outline(op->draw, next)) {
        if (!enter(p, next, v[1].stay, op)) return false;
    } else if (!fills(op, p->window) && !(own && same_outline(op->draw, own))) {
        if (!add_step(p, (Step){.act = PICK, .op = op})) return false;
        *whole = false;
    }
    return add_step(p, (Step){.act = PAINT, .all = *whole, .op = op});
}

// The marks for others are painted together as long as the same clips stay.
static bool plan_others(Plan *p, const Placed *op, int marks, int stay, const Placed *first)
{
    const Clip *to = clip_up(clip_of(op), stay), *common = clip_common(p->in, to);
    return (common == p->in || go_back(p, common, op)) && (common == to || enter(p, to, stay, op)) &&
           add_step(p, (Step){.act = OTHERS, .clip = to, .op = op, .marks = marks, .first = first});
}

static bool plan(Plan *p, const Frame *im, const Placed *ops, int count)
{
    Place *v = mem_new((size_t)count, sizeof *v);
    if (!v) return false;
    const bool blended = find_places(ops, count, v);
    p->window = within(clip_up(clip_of(ops), v->stay), ops->base, p->window);
    p->last = -1;
    p->first = depth_of(clip_of(ops));
    p->ground = blended && nonempty(p->window) ? ground_of(im, p->window) : nothing;
    const Placed *first = ops;  // nothing is seen of what was there before
    bool ok = true, known = p->ground[3] == 1;
    for (int i = 0, end = 0; ok && i < count; ++i) {
        bool others = false, whole = false;
        if (i == end) end = end_together(ops, v, count, i, known, &others);
        if (!others) {
            ok = plan_mark(p, ops + i, clip_of(ops + (i + 1 < count ? i + 1 : i)), shared_clip(ops, count, i), v + i,
                           &whole);
            if (!whole || p->last >= 0 || !plain(ops[i].draw->ink)) continue;
            first = ops + i;
            known = true;
            continue;
        }
        for (int k = end; k < count && v[k].stay == v[i].stay;) {
            k = end_together(ops, v, count, k, false, &others);
            if (others) end = k;
        }
        // Without a clip less it would be the same again.
        ok = (v[i].stay || i || end < count) && plan_others(p, ops + i, end - i, v[i].stay, first);
        known = false;
        i = end - 1;
    }
    mem_free(v);
    return ok;
}

// The ground is a paint that is there already.
static bool set_strip(Nest *n, int i, Tint ground)
{
    const Box window = n->window;
    Strip *b = n->strip + i;
    b->budget = n->budget;
    b->top = i * ROWS;
    b->end = b->top + ROWS < n->im->h ? b->top + ROWS : n->im->h;
    b->painted = -1;
    b->work = STRIP;
    b->from = INFINITY;
    b->to = -INFINITY;
    const double y = fmax(b->top, window.y0), z = fmin(b->end, window.y1);
    if (z <= y) return true;
    b->left = (int)window.x0;
    b->stride = (int)ceil(window.x1) - b->left + 2;
    Cell *c = add_cell(b, &b->whole);
    if (!c) return false;
    c->ink = ground;
    c->top = y;
    c->end = z;
    for (int k = 0; k < 2; ++k) {
        if (!start(b, c->edge + k, 2)) return false;
        put(c->edge + k, y, k ? window.x1 : window.x0, ground);
        put(c->edge + k, z, k ? window.x1 : window.x0, ground);
    }
    look(n->view + i, b);
    return true;
}

// Whether nothing is seen of what was there before
static inline bool afresh(const Step *s) { return s->all && plain(s->op->draw->ink); }

// The next steps, as long as their outlines do not take too much room
static void next_block(Nest *n)
{
    int last = n->count ? n->before[n->count] : -1;
    n->begin += n->count;
    size_t points = 0;
    for (n->count = 0; n->count < BLOCK && n->begin + n->count < n->steps && points < 1 << 15; ++n->count) {
        const Step *s = n->step + n->begin + n->count;
        if (s->act == OTHERS) break;
        n->before[n->count] = last;
        if (s->act != PAINT && s->act != BACK) points += (size_t)path_of(s).n;
        if (afresh(s)) last = n->begin + n->count;
        const uint64_t all = (s->act == PAINT && !afresh(s)) || s->act == BACK || s->returns ? UINT64_MAX : 0;
        for (int i = 0; i < n->words; ++i) n->told[i * BLOCK + n->count] = all;
    }
    n->before[n->count] = last;
}

// Clips without paint between them can come in any order. From the inside outwards most of them find nothing
// left to do.
static void turn_cuts(Step *step, int steps)
{
    for (int i = 0, end = 0; i < steps; i = end + 1) {
        for (end = i; end < steps && step[end].act == CUT; ++end) {}
        turn_steps(step + i, end - i);
    }
}

// If it fails the frame stays as it is.
static bool paint_cells(Pool *pool, Nest n, Tint ground)
{
    const Box window = n.window, all = pixels(n.im, window);
    if ((window.x1 - window.x0) * (window.y1 - window.y0) > 1 << 24) return false;
    const int slots = pool_threads(pool);
    Budget room = {.limit = (size_t)512 << 20};
    n.budget = &room;
    n.next = n.step->op;
    n.strips = (n.im->h + ROWS - 1) / ROWS;
    n.words = (n.strips + 63) / 64;
    n.shape = mem_zero(BLOCK, sizeof *n.shape);
    n.track = mem_zero((size_t)slots, sizeof *n.track);
    n.strip = mem_zero((size_t)n.strips, sizeof *n.strip);
    n.view = mem_zero((size_t)n.strips, sizeof *n.view);
    n.told = mem_new((size_t)n.words, BLOCK * sizeof *n.told);
    n.before = mem_new(BLOCK + 1, sizeof *n.before);
    bool ok = n.shape && n.track && n.strip && n.view && n.told && n.before, others = false;
    for (int i = 0; ok && i < BLOCK; ++i) n.shape[i].budget = &room;
    for (int i = 0; ok && i < slots; ++i) n.track[i].budget = &room;
    for (int i = 0; ok && i < n.strips; ++i) ok = set_strip(&n, i, ground);
    for (int i = 0; i < n.steps && !others; ++i) others = n.step[i].act == OTHERS;
    if (ok && others) {
        const size_t size = (size_t)n.im->w * n.im->h * 3;
        n.inside = (Frame){.w = n.im->w, .h = n.im->h, .data = mem_new(size, 1)};
        n.page = mem_new(size, sizeof *n.page);
        ok = n.page && n.inside.data;
        const Byte *under = (n.untouched ? n.untouched : n.im)->data;
        for (int y = (int)all.y0; ok && y < (int)all.y1; ++y) {
            const size_t row = (size_t)y * n.im->w * 3, x = row + (size_t)all.x0 * 3, end = row + (size_t)all.x1 * 3;
            memcpy(n.inside.data + x, under + x, end - x);
            for (size_t i = x; i < end; ++i) n.page[i] = (uint16_t)(n.im->data[i] * FINE);
        }
    }
    int64_t work = INT64_C(5000000000);
    for (bool open = true; ok && open && n.begin + n.count < n.steps;) {
        next_block(&n);
        ok = !pool_weary(pool) && parallel(pool, n.count, prepare, &n);
        for (int i = 0; i < n.count; ++i) work -= n.shape[i].work;
        ok = ok && work > 0 && parallel(pool, n.strips, descend, &n);
        open = false;
        int64_t used = 0;
        for (int i = 0; i < n.strips; ++i) {
            open |= n.strip[i].whole.n || n.strip[i].former.n;
            used += STRIP - n.strip[i].work;
        }
        ok = ok && used < work;
        const int next = n.begin + n.count;
        if (ok && open && next < n.steps && n.step[next].act == OTHERS) ok = paint_others(&n, pool);
    }
    if (ok) n.before[0] = n.before[n.count];
    ok = ok && parallel(pool, n.strips, finish, &n);
    for (int y = (int)all.y0; ok && others && y < (int)all.y1; ++y) {
        const size_t row = (size_t)y * n.im->w * 3;
        for (size_t i = row + (size_t)all.x0 * 3; i < row + (size_t)all.x1 * 3; ++i)
            n.im->data[i] = (Byte)((n.page[i] + FINE / 2) / FINE);
    }
    mem_free(n.page);
    mem_free(n.inside.data);
    drop_nest(&n, slots);
    return ok;
}

// ---- Clips around a point ----

// What comes after some rings goes on in the innermost one, whose paint is there already.
static bool paint_inside(Pool *pool, Nest n, int i, const Ring *ring, int inner)
{
    const Step *step = n.step;
    const int steps = inner + n.steps - i;
    Step *rest = mem_new((size_t)steps, sizeof *rest);
    if (!rest) return false;
    for (int k = 0; k < inner; ++k) rest[k] = (Step){.act = CUT, .clip = ring[k + 1].clip, .op = step->op};
    memcpy(rest + inner, step + i, (size_t)(n.steps - i) * sizeof *rest);
    turn_cuts(rest, steps);
    Tint ground;
    memcpy(&ground, ring[inner].ink, sizeof ground);
    n.step = rest;
    n.steps = steps;
    const bool ok = paint_cells(pool, n, ground);
    mem_free(rest);
    return ok;
}

// Show as much of a picture as the first few clips let through.
static bool show_framed(Pool *pool, Nest n, int cuts)
{
    const Draw all = {.kind = FILL, .ink = {.alpha = 1}};
    const Placed op = {.draw = &all};
    Step *frame = mem_new((size_t)cuts + 1, sizeof *frame);
    if (!frame) return false;
    memcpy(frame, n.step, (size_t)cuts * sizeof *frame);
    frame[cuts] = (Step){.act = PAINT, .all = true, .op = &op};
    n.step = frame;
    n.steps = cuts + 1;
    const bool ok = paint_cells(pool, n, nothing);
    mem_free(frame);
    return ok;
}

// Clips that go around one point, with a paint of all that is open after each, have a quicker way in rings.c.
// The first few may be others: their edge is applied to all that is inside at once. Negative if it fails
// halfway, and 0 if there are no such clips. In both cases the frame stays as it is.
static int paint_rings(Pool *pool, Nest n, Tint ground)
{
    Frame *im = n.im;
    const Step *step = n.step;
    const int steps = n.steps;
    enum { MANY = 256 };
    int end = 0, cuts = 0;
    for (; end < steps && (step[end].act == CUT || step[end].all); ++end) cuts += step[end].act == CUT;
    if (cuts < MANY) return 0;
    const size_t bytes = (size_t)im->w * im->h * 3;
    Frame copy = {.w = im->w, .h = im->h, .data = mem_new(bytes, 1)};
    Ring *ring = mem_zero((size_t)cuts + 1, sizeof *ring);
    int *next = mem_new((size_t)cuts + 1, sizeof *next);  // the first step after a ring and its paint
    Tint ink = ground;
    Box b;
    int boxes = 0, count = 1, painted = -1, done = 0;
    bool ok = copy.data && ring && next;
    if (ok) memcpy(ring->ink, &ink, sizeof ink);
    for (int i = 0; ok && i < end; ++i) {
        const Step *s = step + i;
        if (s->act == PAINT) {
            ok = mix(&ink, &s->op->draw->ink);
            if (painted < 0) painted = count - 1;
        } else if (s->crop && i == boxes && upright(s, &b)) {
            n.window = intersect(n.window, b);
            ++boxes;
        } else ring[count++].clip = s->clip;
        memcpy(ring[count - 1].ink, &ink, sizeof ink);
        next[count - 1] = i + 1;
    }
    if (ok && !nonempty(n.window)) done = 1;
    for (int i = 0; ok && !done && i <= painted && i <= SIDE; ++i) {
        memcpy(copy.data, im->data, bytes);
        const int inner = i + rings_paint(pool, &copy, n.window, step->op->base, ring + i, count - i);
        // What is not opaque would have to know the ground under it.
        if (inner == i || (next[inner] < steps && ring[inner].ink[3] > 0 && ring[inner].ink[3] < 1)) continue;
        Nest rest = n, frame = n;
        rest.im = &copy;
        rest.untouched = im;
        frame.over = &copy;
        if (next[inner] < steps) ok = paint_inside(pool, rest, next[inner], ring + i, inner - i);
        if (ok && i) ok = show_framed(pool, frame, boxes + i);
        else if (ok) memcpy(im->data, copy.data, bytes);
        done = ok ? 1 : -1;
    }
    mem_free(copy.data);
    mem_free(ring);
    mem_free(next);
    return done;
}

bool nest_paint(Pool *pool, Frame *im, const Placed *ops, Chain *c, Others others)
{
    enum { FEW = 4000 };  // steps of a strip, some milliseconds
    const int end = c->begin + c->marks;
    ops += c->begin;
    Plan p = {.window = intersect(ops->bounds, (Box){0, 0, im->w, im->h})};
    int done = plan(&p, im, ops, c->marks) ? !nonempty(p.window) : -1;
    const Nest n = {.im = im, .window = p.window, .step = p.step, .steps = p.n, .others = others};
    pool_quiet(pool, ((n.window.y1 - n.window.y0) / ROWS + 2) * n.steps < FEW);
    if (!done) done = paint_rings(pool, n, p.ground);
    if (!done) {
        turn_cuts(p.step, p.n);
        done = paint_cells(pool, n, p.ground);
    }
    pool_quiet(pool, false);
    mem_free(p.step);
    c->marks = 0;
    if (done > 0 || !c->wide) c->begin = end;
    else c->parted = end;
    return done > 0;
}
