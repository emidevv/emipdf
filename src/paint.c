// SPDX-License-Identifier: AGPL-3.0-or-later
// When a fill and the stroke of the same path arrive one after the other,
// paired() preserves their common shape and composites both against a single
// backdrop. So does plain_pair() for those that are not opaque.
#include "paint.h"
#include "coverage.h"
#include "dash.h"
#include "rect.h"
#include <float.h>
#include <string.h>

#define STRIPE 24
#define ROW_STEPS 8000000  // before a row is given up
enum { SOLID = 1 << 16 };  // winding of the joins of a dashed line
enum { TOGETHER = 2048 };  // marks prepared at a time
enum { MANY = 1024 };      // dashes of a line, too many to keep them

// From (x,start) down to (to,end). A level one has no winding of its own, but
// what it connects belongs together.
typedef struct {
    double x, to, start, end;
    int next, winding;
} Edge;
// The part of an edge in one row of pixels.
typedef struct {
    double x, to, lo, hi, left, right;
    int edge, winding;
} Piece;
typedef struct {
    const Placed *op, *stroke;
    Box clip, domain;
    int group_end;
    bool rect, along_x, patch;
    bool again;          // the profile has two more lines, for the pixels at the sides
    bool few;            // so few edges that a row is not worth dividing
    int beside;          // edge count for a polygon wholly outside its clip
    const Dashes *laid;  // the edges are made for each stripe and forgotten
    const RectSample *profile;
    Byte color[48];
    double share;  // of the ink under one pass of a dashed line, 0 for others
    int x0, x1, y0, y1, n;
    Edge *edges;
    const Line *lines;   // instead of the edges, if the outline is settled
    Point origin;        // of these
    float *turns;        // with a share the part of the ink that each brings
    int *first;          // where those of each stripe begin, and the end. NULL for one stripe
    bool beyond;         // it reaches over a side of the clip
    int *starts;         // in every row the first edge that begins there
    int *over, *border;  // edges into another stripe, first those over several, and the end of each list
    LetterBins letters;  // per-stripe chunk index for large LETTERS marks
} Shape;
// The settled outline of a mark, for others of the same shape elsewhere. Lines and
// box are measured from its first point, so that it does not matter whose they are.
typedef struct {
    const Shape *of;
    const Line *lines;
    int n;
    Box box;
} Twin;
enum { TWINS = 64, TWIN_POINTS = 64 };
typedef struct {
    double x, step, end;
    int winding;
} Active;
// An open edge while an outline is settled. way: the inside begins with it, 1, or
// ends, -1, from a height on, or it is inside itself, 0. In between with a share.
// behind: the winding on its right.
typedef struct {
    double x, start, step, since, way;
    const Edge *edge;
    int winding, behind;
} Side;
// All of them from left to right: which one it is, where it ends, and where it
// changes places with the one before. Behind them are those that are free.
typedef struct {
    Side *side;
    double *end, *meet;
    int *at, n, room;
} Sides;
// The state between two edges: fill or line, pen of a pair, share of dashes.
typedef struct {
    int winding, pen;
    double shown;
} Between;
typedef struct {
    Arena arena, passing;
    Builder flat, outline;
    Active *active;
    Piece *piece, *spare;
    int *alive;
    Byte *saved;
    int cap;
    double *delta, *stroke, *kept;
    void *store, *more;
    Lines *cells;      // in the store
    Broad (*wide)[2];  // in more, if there are too many edges for them
    int cells_room, wide_room, *sum, *kinds, width;
    bool blind;  // looking for what lies apart was of no use in a row above
    int apart;   // pieces found so
    uint64_t *events;
    Edge *edge;  // of the shape that is set up
    Sides sides;
    Line *line;
    float *turn;
    int *first;
    int edges_room, lines_room, turns_room, rows_room;
    Twin *twin;           // in the arena
    const Shape *since;   // twins are looked for among the marks from this one on
    Cells waiting;
} Scratch;
typedef struct {
    Frame *im;
    Shape *shapes;
    int count;
    Scratch *scratch;
    bool clear, pairs;
    const Byte *initial;
    int *begin, *list;   // which shapes touch each stripe, if they are many
    int *group, groups;  // where each one begins, and the end
    int stripe0;
} Work;

// Normal source-over is associative. In a device RGB subtree with no
// backdrop-dependent reads, isolating its intermediate backdrop cannot
// change the result of a neutral invocation. An isolated knockout group in it
// is one source like any other, whatever it holds.
static bool normal_subtree(const Program *p, int depth, int *left)
{
    if (!p || p->knockout || !p->complete || depth > 64 || --*left < 0) return false;
    for (const Draw *d = p->first; d; d = d->next) {
        if (d->ink.mode != NORMAL || d->ink.mask || d->ink.pattern) return false;
        if (d->kind == FORM && !(d->child->knockout && d->child->isolated) &&
            !normal_subtree(d->child, depth + 1, left))
            return false;
    }
    return true;
}

bool hides(const Placed *op, Box b, int *points)
{
    const Draw *d = op->draw;
    if (--*points < 0 || !plain(d->ink) || !contains(op->bounds, b)) return false;
    if (d->kind == FORM) {
        const Program *p = d->child;
        const Matrix m = concat(op->ctm, p->matrix);
        const Vertex v[] = {{{p->box.x0, p->box.y0}, MOVE},
                            {{p->box.x1, p->box.y0}, LINE},
                            {{p->box.x1, p->box.y1}, LINE},
                            {{p->box.x0, p->box.y1}, LINE}};
        if (p->knockout || d->stroke_alpha != 1 || (!p->inside && !surrounds_within((Path){v, 4}, m, false, b, points)))
            return false;
        const Draw *q = p->first;
        while (q && !hides(&(Placed){q, concat(m, q->ctm), m, op->bounds}, b, points)) q = q->next;
        if (!q) return false;
    } else if (d->kind != FILL || !surrounds_within(d->path, op->ctm, d->even, b, points)) return false;
    for (const Clip *c = d->clip; c; c = c->parent)
        if (!surrounds_within(c->path, concat(op->base, c->ctm), c->even, b, points)) return false;
    return true;
}

// Whether a mark of a group hides all that is there to see, below everything that the
// group blends. Then it makes no difference what the group itself lies on.
static bool grounded(const Placed *v, int n, Box window)
{
    int points = 1 << 16;
    const Box all = {window.x0 + 1e-6, window.y0 + 1e-6, window.x1 - 1e-6, window.y1 - 1e-6};
    for (int i = 0; i < n; ++i) {
        if (hides(v + i, all, &points)) return true;
        const Draw *d = v[i].draw;
        if (d->ink.mode != NORMAL || (d->kind == FORM && d->child->blends && !d->child->isolated)) return false;
    }
    return false;
}

// Whether a fill shows one copy of the cell of a pattern and does not cut it: then it is
// like a form that is drawn at this place. Nobody misses what is beyond the edge of the paper,
// which can be within the last pixels.
static bool single_cell(const Placed *op, Box paper, Matrix *place, Box *seen)
{
    const Draw *d = op->draw;
    const Program *p = d->ink.pattern;
    Ink ink = d->ink;
    ink.pattern = NULL;
    if (d->kind != FILL || !plain(ink) || !p->pattern || p->shading.kind || !p->complete ||
        !rectangular_clip(op, seen) || !nonempty(*seen))
        return false;
    int points = 1 << 10;
    Box all = intersect(*seen, paper);
    const double x = 1e-6 * (all.x1 - all.x0), y = 1e-6 * (all.y1 - all.y0);
    all = (Box){all.x0 + x, all.y0 + y, all.x1 - x, all.y1 - y};
    Matrix world = concat(op->base, p->matrix), back;
    if (!surrounds_within(d->path, op->ctm, d->even, all, &points) || !axial(world) || !invert(world, &back)) return false;
    const Box b = mapped_box(back, all);
    const double i = floor((b.x0 - p->box.x0) / p->dx), j = floor((b.y0 - p->box.y0) / p->dy);
    *place = concat(world, (Matrix){1, 0, 0, 1, i * p->dx, j * p->dy});
    return fabs(i) < 0x1p52 && fabs(j) < 0x1p52 && p->box.x1 - p->box.x0 <= p->dx * (1 + 1e-6) &&
           p->box.y1 - p->box.y0 <= p->dy * (1 + 1e-6) && contains(mapped_box(*place, p->box), all);
}

typedef struct {
    List *list;
    const Program *whole;
    Box clip;   // what the list shows
    Box paper;  // what there is of it
    int forms;  // that may still be opened
    bool closed;  // groups stay one mark, and so do forms that are given a part of their inks
    bool (*full)(void *arg);
    void *arg;
} Layout;
static int most_forms(const Layout *o) { return o->full ? 1 << 24 : MOST_PLACED; }

static void settle_list(const Layout *o)
{
    const Program *p = o->whole;
    if (!p->group && !p->pattern && !p->knockout) rect_resolve(o->list, o->clip);
}

static bool room_for_one(Layout *o)
{
    List *l = o->list;
    if (l->n < l->cap) return true;
    if (l->n >= MOST_PLACED) {
        if (!o->full) return false;
        settle_list(o);
        if (!o->full(o->arg)) return false;
        l->n = l->prefix = 0;
        o->forms = most_forms(o);
        return true;
    }
    int cap = l->cap ? l->cap * 2 : 128;
    Placed *v = mem_resize(l->v, (size_t)cap, sizeof *v);
    if (!v) return false;
    l->v = v;
    l->cap = cap;
    return true;
}

static bool place_program(Layout *o, const Program *p, Matrix m, Box box, int depth);

// A Type 3 glyph with multiple marks or internal clips stays as one form so the
// joint clip sweep resolves abutting shapes and subpixel clips without seams.
static bool keep_glyph(const Program *form, int depth)
{
    if (!form || !form->complete || form->group || !form->first || depth > 8) return false;
    if (!depth) {
        if (!form->glyph || form->drawn > 256 || form->blends || form->mingles) return false;
        if (form->first == form->last && !form->first->clip && form->first->kind != FORM) return false;
    }
    for (const Draw *o = form->first; o; o = o->next) {
        if (o->ink.pattern || o->ink.mask || o->ink.mode != NORMAL) return false;
        if (o->kind == FILL || o->kind == STROKE) {
            if (o->path.n > 8192) return false;
        } else if (o->kind == SHADING) {
            // vector_paint checks whether the shading is linear.
        } else if (o->kind == FORM) {
            if (!plain(o->ink) || o->stroke_alpha != 1 || !keep_glyph(o->child, depth + 1)) return false;
        } else {
            return false;
        }
    }
    return true;
}

// Puts the marks of a plain form in its place: 1, or 0 if it has to stay one mark, -1 if that failed.
static int open_form(Layout *o, const Placed *op, Box seen, int depth)
{
    List *l = o->list;
    const Program *form = op->draw->child;
    if (keep_glyph(form, 0)) return 0;
    const Matrix inside = concat(op->ctm, form->matrix);
    const int start = l->n;
    int inspect = 4096;
    const bool sealed = form->isolated && !normal_subtree(form, depth + 1, &inspect);
    Box b = intersect(seen, clip_area(inside, form->box));
    if (form->inside && nonempty(b)) b = seen;
    if (sealed && !contains(b, o->clip)) return 0;
    if (nonempty(b)) {
        bool (*const full)(void *) = o->full;
        if (sealed) o->full = NULL;  // the marks stay together until all of them are known
        const bool ok = place_program(o, form, inside, b, depth + 1);
        o->full = full;
        if (!ok && !sealed) return -1;
        if (sealed && !(ok && grounded(l->v + start, l->n - start, o->clip))) {
            l->n = start;
            return 0;
        }
    }
    if (!depth && !l->prefix && l->n > start) l->prefix = l->n;
    return 1;
}

// box is the part of what the list shows that lies within the forms around.
static bool place_program(Layout *o, const Program *p, Matrix m, Box box, int depth)
{
    List *l = o->list;
    if (!p || !p->complete || !matrix_ok(m) || depth > 64 || --o->forms < 0) return false;
    for (const Draw *d = p->first; d; d = d->next) {
        const Placed placed = {d, concat(m, d->ctm), m, box};
        Box seen;
        Matrix cell;
        if (!matrix_ok(placed.ctm)) return false;
        if (!o->closed && faint(d, d->ink.alpha)) continue;
        if (d->kind == FORM && !d->child->knockout && plain(d->ink) && d->stroke_alpha == 1 &&
            !(o->closed && (d->child->group || d->ink.own)) && rectangular_clip(&placed, &seen) &&
            (d->child->inside || axial(concat(placed.ctm, d->child->matrix)))) {
            const int opened = open_form(o, &placed, seen, depth);
            if (opened < 0) return false;
            if (opened) continue;
        }
        if (d->ink.pattern && !o->closed && single_cell(&placed, o->paper, &cell, &seen)) {
            if (!place_program(o, d->ink.pattern, cell, seen, depth + 1)) return false;
            continue;
        }
        if (!room_for_one(o)) return false;
        l->v[l->n++] = placed;
    }
    return true;
}

bool place_parts(List *l, const Program *p, Matrix m, Box clip, bool (*full)(void *arg), void *arg)
{
    const Box paper = p->inside || !matrix_ok(m) ? clip : intersect(clip, mapped_box(m, p->box));
    Layout o = {.list = l, .whole = p, .clip = clip, .paper = nonempty(paper) ? paper : clip, .full = full, .arg = arg};
    o.forms = most_forms(&o);
    if (!place_program(&o, p, m, clip, 0)) return false;
    settle_list(&o);
    return true;
}

bool place(List *l, const Program *p, Matrix m, Box clip) { return place_parts(l, p, m, clip, NULL, NULL); }

bool place_whole(List *l, const Program *p, Matrix m, Box clip)
{
    Layout o = {.list = l, .whole = p, .clip = clip, .closed = true, .forms = MOST_PLACED};
    return place_program(&o, p, m, clip, 0);
}

// Rounding never carries a point of an edge beyond its ends.
static inline double along(const Edge *e, double y)
{
    double x = e->x + (y - e->start) * ((e->to - e->x) / (e->end - e->start)), lo = e->x < e->to ? e->x : e->to,
           hi = e->x < e->to ? e->to : e->x;
    return x < lo ? lo : x > hi ? hi : x;
}

// Edges are clipped in continuous device coordinates. An edge enters and
// leaves the active set at the actual vertex height, even for a contour
// much thinner than a pixel.
static void edge(Shape *s, Point a, Point b)
{
    double lo = s->clip.y0, hi = s->clip.y1;
    if (a.y == b.y) {
        if (!s->few && a.x != b.x && a.y > lo && a.y < hi)
            s->edges[s->n++] = (Edge){fmin(a.x, b.x), fmax(a.x, b.x), a.y, a.y, -1, 0};
        return;
    }
    int sign = a.y < b.y ? 1 : -1;
    if (sign < 0) {
        Point swap = a;
        a = b;
        b = swap;
    }
    if (a.y >= hi || b.y <= lo) return;
    Edge e = {a.x, b.x, a.y, b.y, -1, sign}, clipped = e;
    if (a.y < lo) {
        clipped.start = lo;
        clipped.x = along(&e, lo);
    }
    if (b.y > hi) {
        clipped.end = hi;
        clipped.to = along(&e, hi);
    }
    s->edges[s->n++] = clipped;
}

// Between the heights where an edge begins, ends or crosses another every edge in
// the row takes a step. Is that more work than to divide the rows into groups of
// edges first? Of edges in all directions about a third of those cross which
// come to lie over each other.
static bool crowded(const Shape *s, const Builder *a, const Builder *b)
{
    enum { HEIGHTS = 256 };
    double lo = INFINITY, hi = -INFINITY, left = INFINITY, right = -INFINITY, sum = 0, wide = 0, count = 0;
    // Boxes that stand in rows begin and end at few different heights.
    double seen[HEIGHTS], heights = 0;
    for (int i = 0; i < HEIGHTS; ++i) seen[i] = INFINITY;
    Point last = {0};
    for (const Builder *p = a; p; p = p == a ? b : NULL) {
        for (int i = 0; i < p->n; ++i) {
            Point q = p->v[i].p;
            q.x = q.x < s->clip.x0 ? s->clip.x0 : q.x > s->clip.x1 ? s->clip.x1 : q.x;
            q.y = q.y < s->clip.y0 ? s->clip.y0 : q.y > s->clip.y1 ? s->clip.y1 : q.y;
            if (p->v[i].verb != MOVE && q.y != last.y) {
                sum += fabs(q.y - last.y);
                wide += fabs(q.x - last.x);
            }
            uint64_t key;
            memcpy(&key, &q.y, sizeof key);
            double *at = seen + (key * UINT64_C(0x9e3779b97f4a7c15) >> 56);
            if (*at != q.y) {
                *at = q.y;
                ++heights;
            }
            lo = q.y < lo ? q.y : lo;
            hi = q.y > hi ? q.y : hi;
            left = q.x < left ? q.x : left;
            right = q.x > right ? q.x : right;
            last = q;
        }
        count += p->n;
    }
    double rows = ceil(hi) - floor(lo) + 1, across = sum / rows, crossings = across * wide / (3 * (right - left + 1));
    double step = s->stroke ? across + 1 : 8 + across / 8;  // settle() hardly looks at what stays as it is
    return ((s->stroke ? count : heights) + rows + crossings) * step > 12 * (count + sum + rows);
}

// Which borders of stripes does an edge cross?
static inline int borders(const Shape *s, const Edge *e, int *last)
{
    int first = s->y0 / STRIPE;
    *last = (int)ceil(e->end / STRIPE) - 1 - first;
    return (int)(e->start / STRIPE) - first;
}

// List the edges that run on into another stripe, so that not every stripe has
// to look through all of them.
static bool list_borders(Shape *s, Arena *arena)
{
    int stripes = (s->y1 - 1) / STRIPE - s->y0 / STRIPE, last;
    if (!stripes || s->n < 256) return true;
    int *at = take(arena, (size_t)stripes + 3, sizeof *at);
    if (!at) return false;
    memset(at, 0, ((size_t)stripes + 3) * sizeof *at);
    for (int i = 0; i < s->n; ++i) {
        int over = borders(s, s->edges + i, &last) + 1;
        if (over <= last) ++at[over < last ? 2 : last + 2];
    }
    for (int i = 2; i <= stripes + 2; ++i) at[i] += at[i - 1];
    s->over = take(arena, (size_t)at[stripes + 2] + 1, sizeof *s->over);
    if (!s->over) return false;
    for (int i = 0; i < s->n; ++i) {
        int over = borders(s, s->edges + i, &last) + 1;
        if (over <= last) s->over[at[over < last ? 1 : last + 1]++] = i;
    }
    s->border = at + 1;
    return true;
}

static void *room(void *v, int *cap, int n, size_t size)
{
    if (n <= *cap) return v;
    int more = n < 64 ? 128 : 2 * n;
    void *w = mem_resize(v, (size_t)more, size);
    if (w) *cap = more;
    return w;
}

// What a dashed line covers where it passes this often. The phases of the
// passes have nothing to do with each other. A join covers everything.
static inline double passes(int winding, double share)
{
    double open = 1;
    winding = abs(winding);
    if (winding >= SOLID) return 1;
    if (winding > 8) return 1 - pow(1 - share, winding);
    for (int i = 0; i < winding; ++i) open *= 1 - share;
    return 1 - open;
}

// Where is it at a height? Rounding never carries it beyond the ends of its edge.
static inline double side_at(const Side *v, double y)
{
    const double x = v->x + (y - v->start) * v->step, to = v->edge->to, lo = v->x < to ? v->x : to,
                 hi = v->x < to ? to : v->x;
    return x < lo ? lo : x > hi ? hi : x;
}

static inline int side_line(const Shape *s, const Side *v, double to, Line *out, float *turn)
{
    if (!v->way || !(v->since < to)) return 0;
    if (turn) *turn = (float)fabs(v->way);
    Point o = s->origin;
    Line a = {(float)(side_at(v, v->since) - o.x), (float)(v->since - o.y), (float)(side_at(v, to) - o.x),
              (float)(to - o.y)};
    *out = v->way > 0 ? a : (Line){a.to, a.end, a.x, a.y};
    return 1;
}

// Where an edge ends the next one of the outline mostly begins, on the same way down or up.
static inline const Edge *below(const Shape *s, const Edge *e)
{
    const int down = e->winding > 0 ? 1 : -1, i = (int)(e - s->edges) + down;
    if (i < 0 || i >= s->n) return NULL;
    const Edge *f = e + down;
    return f->winding == e->winding && f->start == e->end && f->x == e->to ? f : NULL;
}
static inline bool has_above(const Shape *s, const Edge *e)
{
    const int up = e->winding > 0 ? -1 : 1, i = (int)(e - s->edges) + up;
    return i >= 0 && i < s->n && below(s, e + up) == e;
}

static inline bool sooner(const Edge *a, const Edge *b)
{ return a->start < b->start || (a->start == b->start && a->x < b->x); }

static int merge_lists(Edge *e, int a, int b)
{
    int first = -1, *to = &first;
    while (a >= 0 && b >= 0) {
        int *from = sooner(e + b, e + a) ? &b : &a;
        *to = *from;
        to = &e[*from].next;
        *from = *to;
    }
    *to = a >= 0 ? a : b;
    return first;
}

// The edges that begin in a row from the first height on, and from left to right.
static int sort_list(Edge *e, int list)
{
    int part[32], parts = 0;  // of 1, 2, 4 .. edges
    if (list < 0 || e[list].next < 0) return list;
    while (list >= 0) {
        int one = list, k = 0;
        list = e[one].next;
        e[one].next = -1;
        for (; k < parts && part[k] >= 0; ++k) {
            one = merge_lists(e, part[k], one);
            part[k] = -1;
        }
        if (k == parts) ++parts;
        part[k] = one;
    }
    for (int k = 0; k < parts; ++k) list = merge_lists(e, part[k], list);
    return list;
}

static bool sides_room(Sides *v, int n)
{
    if (n <= v->room) return true;
    const int more = n < 64 ? 128 : 2 * n;
    Side *side = mem_resize(v->side, (size_t)more, sizeof *side);
    if (side) v->side = side;
    double *end = mem_resize(v->end, (size_t)more, sizeof *end);
    if (end) v->end = end;
    double *meet = mem_resize(v->meet, (size_t)more, sizeof *meet);
    if (meet) v->meet = meet;
    int *at = mem_resize(v->at, (size_t)more, sizeof *at);
    if (at) v->at = at;
    if (!side || !end || !meet || !at) return false;
    for (int i = v->room; i < more; ++i) at[i] = i;
    v->room = more;
    return true;
}

static inline Side *side_of(const Sides *v, int i) { return v->side + v->at[i]; }

// The place of a new one that begins at x: of two there the steeper one to the left stands first.
static int side_place(const Sides *v, double x, double step, double y)
{
    int from = 0, to = v->n;
    while (from < to) {
        const int i = (from + to) / 2;
        const Side *t = side_of(v, i);
        const double z = t->x + (y - t->start) * t->step;
        if (z > x || (z == x && t->step > step)) to = i;
        else from = i + 1;
    }
    return from;
}

static void side_in(Sides *v, int i, const Side *new, double end)
{
    const int at = v->at[v->n];
    const size_t rest = (size_t)(v->n++ - i);
    memmove(v->at + i + 1, v->at + i, rest * sizeof *v->at);
    memmove(v->end + i + 1, v->end + i, rest * sizeof *v->end);
    memmove(v->meet + i + 1, v->meet + i, rest * sizeof *v->meet);
    v->at[i] = at;
    v->end[i] = end;
    v->side[at] = *new;
}

// Those from one place up to another go left, over others that are gone.
static void sides_shift(Sides *v, int from, int to, int gone)
{
    const size_t n = gone ? (size_t)(to - from) : 0;
    if (!n) return;
    memmove(v->at + from - gone, v->at + from, n * sizeof *v->at);
    memmove(v->end + from - gone, v->end + from, n * sizeof *v->end);
    memmove(v->meet + from - gone, v->meet + from, n * sizeof *v->meet);
}

// From which height on do two neighbours change places? At once if they are in the wrong
// order. It may only seem so because x is rounded, but an edge that is all but level passes
// many others between two heights that have a number. What counts is the next height.
static inline double sides_meet(const Side *a, const Side *b, double y)
{
    const double speed = a->step - b->step, gap = b->x + (y - b->start) * b->step - (a->x + (y - a->start) * a->step);
    if (speed > 0) return gap > 0 ? y + gap / speed : y;
    return gap - speed * (y * DBL_EPSILON) < -1e-9 ? y : INFINITY;
}

typedef double Four __attribute__((vector_size(32)));
typedef long long Mask __attribute__((vector_size(32)));
static inline Four least(Four a, Four b)
{
    const Mask m = a < b;
    return (Four)(((Mask)a & m) | ((Mask)b & ~m));
}

// Where does the first of them end, and where do the first two change places?
static inline void sides_next(const Sides *v, double *end, double *meet)
{
    Four a = {INFINITY, INFINITY, INFINITY, INFINITY}, b = a, x, y;
    int i = 0;
    for (; i + 4 <= v->n; i += 4) {
        memcpy(&x, v->end + i, sizeof x);
        memcpy(&y, v->meet + i, sizeof y);
        a = least(x, a);
        b = least(y, b);
    }
    for (; i < v->n; ++i) {
        if (v->end[i] < a[0]) a[0] = v->end[i];
        if (v->meet[i] < b[0]) b[0] = v->meet[i];
    }
    for (int k = 1; k < 4; ++k) {
        if (a[k] < a[0]) a[0] = a[k];
        if (b[k] < b[0]) b[0] = b[k];
    }
    *end = a[0];
    *meet = b[0];
}

static inline double shown(const Shape *s, int winding)
{ return s->share ? passes(winding, s->share) : (winding & (s->op->draw->even ? 1 : -1)) != 0; }

// Keep of each edge what the inside begins or ends with. Once that is known for
// the outline as a whole, the rows of pixels can add the rest up in any order. Go down from
// height to height where an edge begins, ends or changes places with another, and look
// only at what is different there. If there are many edges, what reaches into the next stripe
// is divided there, so that not every stripe looks through all of them. False if there are
// too many crossings.
static bool settle(Shape *s, Scratch *scratch, const int *starts)
{
    enum { NONE = 1 << 30 };
    const int rows = s->y1 - s->y0, stripe = s->y0 / STRIPE,
              stripes = s->n < 256 ? 1 : (s->y1 - 1) / STRIPE - stripe + 1;
    int row = 0, next = -1, count = 0, border = 0;
    int from = NONE, to = -1;  // from which gap between two neighbours on is it new, and up to which?
    int64_t budget = 1024 + INT64_C(32) * s->n;
    double y = 0;
    bool meets = false;
    Sides *v = &scratch->sides;
    v->n = 0;
    int *first = stripes > 1 ? take(&scratch->arena, (size_t)stripes + 1, sizeof *first) : NULL;
    if (stripes > 1 && !first) return false;
    for (;;) {
        while (next < 0 && row < rows) next = starts[row++];
        if (!v->n) {
            if (next < 0) break;
            y = s->edges[next].start;
        }
        for (; first && border < stripes && y >= (double)(stripe + border) * STRIPE; ++border) first[border] = count;
        while (next >= 0 && s->edges[next].start <= y) {
            const Edge *e = s->edges + next;
            if (e->end > y) {
                const Side new = {e->x, e->start, (e->to - e->x) / (e->end - e->start), y, 0, e, e->winding, 0};
                if (!isfinite(new.step) || !sides_room(v, v->n + 1)) return false;
                const int i = side_place(v, e->x, new.step, y);
                if ((budget -= (v->n - i) / 8) < 0) return false;
                side_in(v, i, &new, e->end);
                if (i < from) from = i;
                to = to > i ? to + 1 : i + 1;
            }
            next = e->next;
            while (next < 0 && row < rows) next = starts[row++];
        }
        const int n = v->n;
        if (n) v->meet[0] = INFINITY;
        for (int i = from > 1 ? from : 1; i <= to && i < n; ++i)
            v->meet[i] = sides_meet(side_of(v, i - 1), side_of(v, i), y);
        // Where more than two meet, they change places one after the other.
        int last = meets ? n - 1 : to < n ? to : n - 1;
        for (int i = meets || from < 1 ? 1 : from; i <= last;) {
            if (v->meet[i] > y) {
                ++i;
                continue;
            }
            const int at = v->at[i];
            const double end = v->end[i];
            v->at[i] = v->at[i - 1];
            v->at[i - 1] = at;
            v->end[i] = v->end[i - 1];
            v->end[i - 1] = end;
            v->meet[i] = sides_meet(side_of(v, i - 1), side_of(v, i), y);
            if (i - 1 < from) from = i - 1;
            if (i + 1 > to) to = i + 1;
            if (i + 1 < n) {
                v->meet[i + 1] = sides_meet(side_of(v, i), side_of(v, i + 1), y);
                if (last <= i) last = i + 1;
            }
            if (i > 1) {
                v->meet[i - 1] = sides_meet(side_of(v, i - 2), side_of(v, i - 1), y);
                --i;
            }
            if ((budget -= 4) < 0) return false;
        }
        Line *line = room(scratch->line, &scratch->lines_room, count + 3 * n, sizeof *line);
        if (!line) return false;
        scratch->line = line;
        float *turn = s->share ? room(scratch->turn, &scratch->turns_room, count + 3 * n, sizeof *turn) : NULL;
        if (turn) scratch->turn = turn;
        else if (s->share) return false;
        // Behind what is new the windings are as before, once one of them is.
        int winding = from > 0 && from <= n ? side_of(v, from - 1)->behind : 0;
        double before = shown(s, winding);
        for (int i = from; i < n; ++i) {
            Side *t = side_of(v, i);
            winding += t->winding;
            if (i >= to && winding == t->behind) break;
            const double now = shown(s, winding), way = now - before;
            if (way != t->way) {
                count += side_line(s, t, y, line + count, turn ? turn + count : NULL);
                t->way = way;
                t->since = y;
            }
            t->behind = winding;
            before = now;
        }
        from = NONE;
        to = -1;
        if (!n) continue;
        double end, meet, down = first && border < stripes ? (double)(stripe + border) * STRIPE : INFINITY;
        const bool cut = !(next >= 0 && s->edges[next].start < down);
        if (!cut) down = s->edges[next].start;
        sides_next(v, &end, &meet);
        if ((budget -= 8 + n / 8) < 0) return false;
        meets = meet <= fmin(end, down);
        y = fmin(fmin(end, down), meet);
        if (cut && y == down)
            for (int i = 0; i < n; ++i) {
                Side *t = side_of(v, i);
                count += side_line(s, t, y, line + count, turn ? turn + count : NULL);
                t->since = y;
            }
        if (end > y) continue;
        // The places of those that are gone form a chain until all others are where they belong.
        int gone = 0, moved = 0, chain = -1;
        bool fine = true;
        for (int i = 0; i < n; ++i) {
            if (v->end[i] > y) continue;
            Side *t = side_of(v, i);
            count += side_line(s, t, y, line + count, turn ? turn + count : NULL);
            to = i - gone;
            if (to < from) from = to;
            const Edge *e = below(s, t->edge);
            if (e) {
                *t = (Side){e->x, y, (e->to - e->x) / (e->end - y), y, t->way, e, t->winding, t->behind};
                fine = fine && isfinite(t->step);
                v->end[i] = e->end;
                ++to;
                continue;
            }
            sides_shift(v, moved, i, gone++);
            moved = i + 1;
            t->behind = chain;
            chain = v->at[i];
        }
        sides_shift(v, moved, n, gone);
        v->n = n - gone;
        for (int i = v->n; i < n; ++i) {
            v->at[i] = chain;
            chain = v->side[chain].behind;
        }
        if (!fine) return false;
    }
    Line *lines = take(&scratch->arena, (size_t)count + 1, sizeof *lines);
    if (!lines) return false;
    s->lines = lines;
    for (; first && border <= stripes; ++border) first[border] = count;
    s->first = first;
    if (count) memcpy(lines, scratch->line, (size_t)count * sizeof *lines);
    if (s->share) {
        s->turns = take(&scratch->arena, (size_t)count + 1, sizeof *s->turns);
        if (!s->turns) return false;
        if (count) memcpy(s->turns, scratch->turn, (size_t)count * sizeof *s->turns);
    }
    s->n = count;
    return true;
}

// Where is the twin of a mark, if it has one? Points at the same distances from
// the first one, but for rounding, and the same pen give the same outline.
static Twin *find_twin(Scratch *scratch, const Placed *op, bool *found)
{
    *found = false;
    const Draw *d = op->draw;
    const Vertex *v = d->path.v;
    int n = d->path.n;
    if (n < 2 || n > TWIN_POINTS || d->pen.dash) return NULL;
    if (!scratch->twin) {
        scratch->twin = take(&scratch->arena, TWINS, sizeof *scratch->twin);
        if (!scratch->twin) return NULL;
        memset(scratch->twin, 0, TWINS * sizeof *scratch->twin);
    }
    Matrix m = op->ctm;
    double norm = fabs(m.a) + fabs(m.b) + fabs(m.c) + fabs(m.d), slack = 1e-7 / norm;
    uint64_t key = (uint64_t)n;
    for (int i = 1; i < n && i < 4; ++i) {
        double x = (v[i].p.x - v[0].p.x) * norm, y = (v[i].p.y - v[0].p.y) * norm;
        if (!(fabs(x) < 1e6 && fabs(y) < 1e6)) return NULL;
        key = (key ^ (uint64_t)(int64_t)(x * 1024 + .5)) * UINT64_C(0x9e3779b97f4a7c15);
        key = (key ^ key >> 29 ^ (uint64_t)(int64_t)(y * 1024 + .5)) * UINT64_C(0x9e3779b97f4a7c15);
    }
    Twin *t = scratch->twin + (key >> 32) % TWINS;
    if (!t->of || t->of < scratch->since) return t;
    const Draw *e = t->of->op->draw;
    Matrix k = t->of->op->ctm;
    if (e->kind != d->kind || e->even != d->even || e->path.n != n || k.a != m.a || k.b != m.b || k.c != m.c ||
        k.d != m.d ||
        (d->kind == STROKE && (e->pen.width != d->pen.width || e->pen.miter != d->pen.miter ||
                               e->pen.cap != d->pen.cap || e->pen.join != d->pen.join)))
        return t;
    const Vertex *w = e->path.v;
    for (int i = 0; i < n; ++i) {
        double x = (v[i].p.x - v[0].p.x) - (w[i].p.x - w[0].p.x), y = (v[i].p.y - v[0].p.y) - (w[i].p.y - w[0].p.y);
        if (v[i].verb != w[i].verb || !(fabs(x) <= slack && fabs(y) <= slack)) return t;
    }
    *found = true;
    return t;
}

static void take_pixels(Shape *s, Box b)
{
    s->clip = b;
    s->x0 = (int)floor(b.x0);
    s->x1 = (int)ceil(b.x1);
    s->y0 = (int)floor(b.y0);
    s->y1 = (int)ceil(b.y1);
}

// About how many dashes has a line?
static double dashes(const Draw *d)
{
    if (!d || d->kind != STROKE || !d->pen.dash) return 0;
    double len = 0;
    for (int i = 1; i < d->path.n; ++i) {
        Point a = d->path.v[i - 1].p, b = d->path.v[i].p;
        if (d->path.v[i].verb != MOVE) len += hypot(b.x - a.x, b.y - a.y);
    }
    return len / d->pen.dash->period * ((d->pen.dash->n + 1) / 2);
}

// Make edges of the flattened outline, or of two in one shape. Where do they lie?
// For a moment they are in the scratch, longer in its arena.
static bool list_edges(Shape *s, Scratch *scratch, int count, int layers, bool passing, Box *all)
{
    Edge *v = passing ? room(scratch->edge, &scratch->edges_room, count, sizeof *v)
                      : take(&scratch->arena, (size_t)count, sizeof *v);
    if (!v) return false;
    if (passing) scratch->edge = v;
    s->edges = v;
    s->n = 0;
    Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int layer = 0; layer < layers; ++layer) {
        const Builder *flat = layer ? &scratch->outline : &scratch->flat;
        if (!flat->n) continue;
        int base = s->n;
        Point a = flat->v[0].p, first = a;
        for (int i = 0; i < flat->n; ++i) {
            Point p = flat->v[i].p;
            if (flat->v[i].verb == MOVE) {
                edge(s, a, first);
                first = p;
            } else edge(s, a, p);
            a = p;
            if (p.x < b.x0) b.x0 = p.x;
            if (p.x > b.x1) b.x1 = p.x;
            if (p.y < b.y0) b.y0 = p.y;
            if (p.y > b.y1) b.y1 = p.y;
        }
        edge(s, a, first);
        if (layer)
            for (int i = base; i < s->n; ++i) s->edges[i].winding *= s->share ? SOLID : 2;
    }
    *all = b;
    return true;
}

// Which edges begin in each row? A few are painted in their order. To settle an outline
// those are enough that do not go on from another.
static bool list_rows(Shape *s, Scratch *scratch, bool passing)
{
    size_t lines = (size_t)(s->y1 - s->y0);
    int *v = passing ? room(scratch->first, &scratch->rows_room, (int)lines, sizeof *v)
                     : take(&scratch->arena, lines, sizeof *v);
    if (!v) return false;
    if (passing) scratch->first = v;
    s->starts = v;
    memset(v, 0xff, lines * sizeof *v);
    for (int i = s->n; i--;) {
        Edge *e = s->edges + i;
        if (!isfinite(e->x) || !isfinite(e->to)) return false;
        int j = (int)e->start - s->y0;
        if (!e->winding && (size_t)j >= lines) continue;
        if (j < 0 || (size_t)j >= lines) return false;
        if (passing && has_above(s, e)) continue;
        e->next = v[j];
        v[j] = i;
    }
    if (s->few)
        for (size_t j = 0; j < lines; ++j) v[j] = sort_list(s->edges, v[j]);
    return true;
}

// List the edges of a shape. Of a line laid out before only those in the clip.
static bool setup(Shape *s, Scratch *scratch)
{
    Builder *flat = &scratch->flat;
    const Placed *op = s->op;
    const Draw *d = op->draw;
    // Use the same normalized float colour as the transparency compositor.
    s->color[0] = channel((float)d->ink.color.r);
    s->color[1] = channel((float)d->ink.color.g);
    s->color[2] = channel((float)d->ink.color.b);
    for (int n = 3; n < 48; n *= 2) memcpy(s->color + n, s->color, (size_t)n);
    if (!s->laid && !rectangular_clip(op, &s->clip)) return false;
    s->domain = s->clip;
    if (!nonempty(s->clip)) return true;
    Box b;
    if (d->kind == LETTERS) {
        if (!letters_bin(&scratch->arena, op, s->clip, STRIPE, &b, &s->letters)) return false;
        s->clip = b;
        if (nonempty(b)) take_pixels(s, b);
        return true;
    }
#ifndef EMIPDF_NO_BOX
    s->rect = !s->stroke && d->kind == FILL && axial(op->ctm) && path_box(d->path, &b);
    if (s->rect) {
        s->clip = intersect(s->clip, mapped_box(op->ctm, b));
        if (nonempty(s->clip)) take_pixels(s, s->clip);
        return true;
    }
#endif
    const Placed *pen = s->stroke ? s->stroke : op;
    const Draw *line = pen->draw;
    bool unseen = d->kind == STROKE && dash_unseen(op);
    if (!s->laid && !unseen && dashes(line) > MANY) {
        Dashes *laid = take(&scratch->arena, 1, sizeof *laid);
        if (!laid) return false;
        if (lay_dashes(laid, &scratch->arena, line->path, pen->ctm, line->pen, 0.015625)) {
            s->laid = laid;
            s->clip = b = intersect(s->clip, laid->box);
            if (nonempty(b)) take_pixels(s, b);
            return true;
        }
    }
    bool found = false;
    Twin *twin = s->laid || s->stroke || unseen ? NULL : find_twin(scratch, op, &found);
    if (found) {
        Point o = map(op->ctm, d->path.v->p.x, d->path.v->p.y);
        Box to = {o.x + twin->box.x0, o.y + twin->box.y0, o.x + twin->box.x1, o.y + twin->box.y1};
        if (contains(s->clip, to)) {
            s->lines = twin->lines;
            s->n = twin->n;
            s->origin = o;
            take_pixels(s, to);
            return true;
        }
        twin = NULL;
    }
    if (unseen) {
        s->share = d->pen.dash->duty;
        if (!(s->share > 0)) return true;
        if (!dash_outline(flat, &scratch->outline, d->path, op->ctm, d->pen, 0.015625)) return false;
    } else if (d->kind == STROKE) {
        // What others are to share has to be complete.
        if (s->laid ? !dashes_in(flat, s->laid, s->clip)
            : twin  ? !stroke_outline(flat, d->path, op->ctm, d->pen, 0.015625)
                    : !stroke_in(flat, d->path, op->ctm, d->pen, 0.015625, s->clip))
            return false;
    } else if (!flatten_fill(flat, d->path, op->ctm, s->stroke ? 0.015625 : 0.0625)) return false;
    int count = flat->n;
    if (s->stroke && (s->laid ? !dashes_in(&scratch->outline, s->laid, s->clip)
                              : !stroke_in(&scratch->outline, line->path, pen->ctm, line->pen, 0.015625, s->clip)))
        return false;
    int layers = 1 + (s->stroke || s->share);
    if (layers > 1) count += scratch->outline.n;
    if (count > MOST_EDGES) return false;
    if (!count) return true;
    s->few = count <= 64 || !crowded(s, flat, layers > 1 ? &scratch->outline : NULL);
    const bool single = s->few && !s->stroke;
    Box all;
    if (!list_edges(s, scratch, count, layers, single, &all)) return false;
    b = intersect(s->clip, all);
    if (!s->n || !nonempty(b)) {
        if (single) {
            // A small polygon can still be part of a run. Keep its cost, never
            // the temporary edge array that the next outline will overwrite.
            s->beside = s->n;
            s->edges = NULL;
            s->n = 0;
        }
        s->rect = false;
        return true;
    }
    s->beyond = all.x0 < b.x0 || all.x1 > b.x1;
    take_pixels(s, b);
    // The first point can be far away from what is seen, if nothing is painted there.
    Point o = twin ? map(op->ctm, d->path.v->p.x, d->path.v->p.y) : (Point){0};
    bool shared = twin && contains(b, all) && fabs(o.x - b.x0) < FAR && fabs(o.y - b.y0) < FAR;
    s->origin = shared ? o : (Point){s->x0, s->y0};
    if (!list_rows(s, scratch, single)) return false;
    if (single) {
        if (all.x0 > b.x0 - FAR && all.x1 < b.x1 + FAR && settle(s, scratch, s->starts)) {
            s->edges = NULL;
            s->starts = NULL;
            if (shared && !s->first)
                *twin = (Twin){s, s->lines, s->n, {b.x0 - o.x, b.y0 - o.y, b.x1 - o.x, b.y1 - o.y}};
            return true;
        }
        s->lines = NULL;
        s->few = count <= 64;
        if (!list_edges(s, scratch, count, layers, false, &all) || !list_rows(s, scratch, false)) return false;
    }
    return list_borders(s, &scratch->arena);
}

// Marks that follow each other go to one thread, and twins are found among them:
// the picture must not depend on who happens to have seen another one before.
static bool prepare(void *arg, int index, int slot)
{
    Work *w = arg;
    Scratch *scratch = w->scratch + slot;
    int i = w->group[index];
    scratch->since = w->shapes + i;
    for (; i < w->group[index + 1]; ++i)
        if (!setup(w->shapes + i, scratch)) return false;
    return true;
}

static inline void cover(double *delta, uint64_t *events, double x, double area)
{
    int i = (int)x;
    double right = (x - i) * area;
    events[i / 64] |= UINT64_C(1) << (i % 64);
    events[(i + 1) / 64] |= UINT64_C(1) << ((i + 1) % 64);
    delta[i] += area - right;
    delta[i + 1] += right;
}

// Integrate a signed half-plane over one slab. The derivative of the
// horizontal box filter is piecewise linear in the edge's x coordinate.
// Its integral is exactly its midpoint value between successive vertical
// pixel boundaries. Clipping adds constant pieces at either end.
static inline void ramp(double *delta, uint64_t *events, Box box, double x, double z, double height)
{
    if (z < x) {
        double t = x;
        x = z;
        z = t;
    }
    if (z <= box.x0) {
        cover(delta, events, box.x0, height);
        return;
    }
    if (x >= box.x1) {
        cover(delta, events, box.x1, height);
        return;
    }
    if (x >= box.x0 && z <= box.x1 && (int)x == (int)z) {
        cover(delta, events, (x + z) * .5, height);
        return;
    }
    double scale = height / (z - x);
    if (x < box.x0) {
        cover(delta, events, box.x0, (box.x0 - x) * scale);
        x = box.x0;
    }
    if (z > box.x1) {
        cover(delta, events, box.x1, (z - box.x1) * scale);
        z = box.x1;
    }
    int k = (int)x + 1;
    while (k < z) {
        cover(delta, events, (x + k) * .5, (k - x) * scale);
        x = k++;
    }
    cover(delta, events, (x + z) * .5, (z - x) * scale);
}

static inline void mix(Byte *p, const Byte *rgb, float a)
{
    if (a >= 0.99999f) memcpy(p, rgb, 3);
    else if (a > 0) {
        p[0] = (Byte)(p[0] + (rgb[0] - p[0]) * a + 0.5f);
        p[1] = (Byte)(p[1] + (rgb[1] - p[1]) * a + 0.5f);
        p[2] = (Byte)(p[2] + (rgb[2] - p[2]) * a + 0.5f);
    }
}

static void solid(Byte *row, const Byte *rgb, int n)
{
    if (n <= 0) return;
    if (rgb[0] == rgb[1] && rgb[0] == rgb[2]) {
        memset(row, rgb[0], (size_t)n * 3);
        return;
    }
    // A block multiple of three avoids per-pixel stores on wide backgrounds.
    while (n >= 16) {
        memcpy(row, rgb, 48);
        row += 48;
        n -= 16;
    }
    if (n) memcpy(row, rgb, (size_t)n * 3);
}

static inline void span(Byte *row, const Byte *rgb, int l, int r, float a)
{
    if (a >= 0.99999f) solid(row + 3 * l, rgb, r - l);
    // At most 255/512 of a level can change, below the rounding threshold.
    else if (a > 1.f / 512)
        for (int x = l; x < r; ++x) mix(row + 3 * x, rgb, a);
}

// Successive marks sharing a fractional window are conditioned on
// being inside it. The final coverage of that window is applied once.
static inline double overlap(int x, double lo, double hi) { return fmin(x + 1., hi) - fmax(x, lo); }

static inline void inside_span(const Box *clip, int y, Byte *row, const Byte *rgb, int l, int r, float a)
{
    if (!clip) {
        span(row, rgb, l, r, a);
        return;
    }
    if (l >= r || a <= 0) return;
    double h = overlap(y, clip->y0, clip->y1);
    if (h <= 0) return;
    double k = a / h;
    if (l < clip->x0) {
        mix(row + 3 * l, rgb, (float)(k / overlap(l, clip->x0, clip->x1)));
        ++l;
    }
    if (l < r && r > clip->x1) {
        --r;
        mix(row + 3 * r, rgb, (float)(k / overlap(r, clip->x0, clip->x1)));
    }
    if (l < r) span(row, rgb, l, r, (float)k);
}

static void box_rows(const Shape *s, Byte *row, int stride, int y0, int y1, const Box *clip)
{
    Box b = s->clip;
    int left = (int)ceil(b.x0), right = (int)floor(b.x1);
    for (int y = y0; y < y1; ++y, row += stride) {
        double dy = fmin(y + 1, b.y1) - fmax(y, b.y0);
        float a = (float)(dy * s->op->draw->ink.alpha);
        if (s->x0 + 1 == s->x1) {
            inside_span(clip, y, row, s->color, s->x0, s->x0 + 1, (float)((b.x1 - b.x0) * a));
            continue;
        }
        if (left > s->x0) inside_span(clip, y, row, s->color, s->x0, s->x0 + 1, (float)((left - b.x0) * a));
        if (right < s->x1) inside_span(clip, y, row, s->color, right, right + 1, (float)((b.x1 - right) * a));
        inside_span(clip, y, row, s->color, left, right, a);
    }
}

// A combined fill and stroke is an implicit knockout group. Its two
// visible areas are disjoint, even in a partially covered pixel. Give
// both the original backdrop and quantize only the final colour.
static inline void combined(const Shape *s, const Box *clip, int y, Byte *row, int l, int r, double fill, double stroke)
{
    if (l >= r || (fill <= 0 && stroke <= 0)) return;
    Ink f = s->op->draw->ink, g = s->stroke->draw->ink;
    double a = fill * f.alpha, b = stroke * g.alpha;
    if (a <= 0 && b <= 0) return;
    double red = a * f.color.r + b * g.color.r, green = a * f.color.g + b * g.color.g;
    double blue = a * f.color.b + b * g.color.b;
    double scale = clip ? 1 / overlap(y, clip->y0, clip->y1) : 1;
    for (int x = l; x < r; ++x) {
        double k = clip ? scale / overlap(x, clip->x0, clip->x1) : 1;
        double bg = (1 - k * (a + b)) / 255;
        Byte *p = row + 3 * x;
        p[0] = channel(k * red + bg * p[0]);
        p[1] = channel(k * green + bg * p[1]);
        p[2] = channel(k * blue + bg * p[2]);
    }
}

// Go over an edge from left to right. Over a height of dy it runs from x to z.
static inline void cross(const Shape *s, Scratch *scratch, Between *at, int winding, double x, double z, double dy)
{
    double *delta = scratch->delta;
    uint64_t *events = scratch->events;
    int rule = s->op->draw->even ? 1 : -1, prev = at->winding;
    if (s->share) {
        double now = passes(at->winding += winding, s->share);
        if (now != at->shown && dy > 0) ramp(delta, events, s->clip, x, z, (now - at->shown) * dy);
        at->shown = now;
    } else if (s->stroke && abs(winding) == 2) {
        int old = at->pen;
        at->pen += winding / 2;
        if ((old && at->pen) || !(dy > 0)) return;
        double change = old ? -dy : dy;
        ramp(scratch->stroke, events, s->clip, x, z, change);
        if (prev & rule) ramp(delta, events, s->clip, x, z, -change);
    } else {
        at->winding += winding;
        if (at->pen || !(dy > 0)) return;
        if (!(prev & rule)) ramp(delta, events, s->clip, x, z, dy);
        else if (!(at->winding & rule)) ramp(delta, events, s->clip, x, z, -dy);
    }
}

static int by_left(const void *p, const void *q)
{
    const Piece *a = p, *b = q;
    return (a->left > b->left) - (a->left < b->left);
}
static int by_top(const void *p, const void *q)
{
    const Piece *a = p, *b = q;
    return a->lo != b->lo ? (a->lo > b->lo) - (a->lo < b->lo) : by_left(p, q);
}
static inline bool after(const Piece *a, const Piece *b, bool from_top)
{
    if (from_top && a->lo != b->lo) return a->lo > b->lo;
    return a->left > b->left;
}
static inline void sort_pieces(Piece *v, int n, bool from_top)
{
    int moves = 8 * n;
    for (int i = 1; i < n; ++i) {
        if (!after(v + i - 1, v + i, from_top)) continue;
        Piece t = v[i];
        int k = i;
        do {
            v[k] = v[k - 1];
            --k;
            --moves;
        } while (k && after(v + k - 1, &t, from_top));
        v[k] = t;
        if (moves < 0) {
            qsort(v, (size_t)n, sizeof *v, from_top ? by_top : by_left);
            return;
        }
    }
}

// Put many pieces in the order of their left ends, first by columns of pixels.
static void sort_row(const Shape *s, Scratch *scratch, int n)
{
    int *at = scratch->sum, width = s->x1 - s->x0;
    Piece *v = scratch->piece, *to = scratch->spare;
    memset(at, 0, (size_t)(width + 1) * sizeof *at);
#define COLUMN(p) ((p).left <= s->x0 ? 0 : (p).left >= s->x1 ? width - 1 : (int)((p).left - s->x0))
    for (int i = 0; i < n; ++i) ++at[COLUMN(v[i]) + 1];
    for (int i = 1; i < width; ++i) at[i] += at[i - 1];
    for (int i = 0; i < n; ++i) to[at[COLUMN(v[i])]++] = v[i];
#undef COLUMN
    scratch->piece = to;
    scratch->spare = v;
    sort_pieces(to, n, false);
}

static inline Active activate(double x, double to, double lo, double hi, double end, int winding)
{ return (Active){x, (to - x) / (hi - lo), end, winding}; }

// Integrate from one height to the next where an edge begins, ends or crosses
// another, at most to hi, and return that. Edges that end there leave.
static inline double slab(const Shape *s, Scratch *scratch, int *count, double lo, double hi, Between at,
                          int64_t *budget)
{
    Active *active = scratch->active;
    int n = *count;
    *budget -= n + 1;
    for (int i = 0; i < n; ++i) {
        Active v = active[i];
        if (v.end < hi) hi = v.end;
        int k = i;
        while (k && (active[k - 1].x > v.x || (active[k - 1].x == v.x && active[k - 1].step > v.step))) {
            active[k] = active[k - 1];
            --k;
            --*budget;
        }
        active[k] = v;
    }
    // Only neighbours can exchange order first. Intersect the two
    // supporting lines, split there and sort the next open slab.
    int meet = -1;
    for (int i = 1; i < n; ++i) {
        double speed = active[i - 1].step - active[i].step;
        if (speed <= 0) continue;
        double gap = active[i].x - active[i - 1].x;
        if (gap < (hi - lo) * speed) {
            double yhit = lo + gap / speed;
            if (yhit < hi) {
                hi = yhit;
                meet = i;
            }
        }
    }
    // Make the two coordinates exactly equal at the event, so the
    // slope tie-breaker also handles crossings less than one ulp away.
    // Of an edge that is all but level the rounded height says little.
    double dy = hi - lo, both = 0;
    if (meet >= 0) {
        const Active *a = active + meet - 1, *b = active + meet;
        if (fabs(b->step) < fabs(a->step)) a = b;
        both = a->x + a->step * dy;
    }
    int keep = 0;
    for (int i = 0; i < n; ++i) {
        Active v = active[i];
        double end = v.x + v.step * dy;
        if (!isfinite(end)) *budget = -1;
        else cross(s, scratch, &at, v.winding, v.x, end, dy);
        v.x = i == meet || i + 1 == meet ? both : end;
        if (v.end > hi) active[keep++] = v;
    }
    *count = keep;
    return hi;
}

// The pieces are in the order of their beginnings.
static bool slabs(const Shape *s, Scratch *scratch, const Piece *v, int count, double top, double bottom, Between base,
                  int64_t *budget)
{
    int n = 0, next = 0;
    for (double lo = top; lo < bottom;) {
        for (; next < count && v[next].lo <= lo; ++next)
            if (v[next].hi > lo)
                scratch->active[n++] =
                    activate(v[next].x, v[next].to, v[next].lo, v[next].hi, v[next].hi, v[next].winding);
        lo = slab(s, scratch, &n, lo, next < count ? v[next].lo : bottom, base, budget);
        if (*budget < 0) return false;
    }
    return true;
}

static bool room_for_lines(Scratch *scratch, int width, bool crowd)
{
    if (scratch->cells_room < width) {
        mem_free(scratch->store);
        scratch->cells = comb_cells(&scratch->store, width);
        scratch->cells_room = scratch->cells ? width : 0;
    }
    if (crowd && scratch->wide_room < width) {
        mem_free(scratch->more);
        scratch->wide = comb_wide(&scratch->more, width);
        scratch->wide_room = scratch->wide ? width : 0;
        if (!scratch->wide) return false;
    }
    if (!scratch->sum) scratch->sum = mem_new((size_t)scratch->width + 1, 2 * sizeof *scratch->sum);
    if (scratch->sum) scratch->kinds = scratch->sum + scratch->width + 1;
    return scratch->cells && scratch->sum;
}

// In a row with many pieces most do not lie over another. What such pieces cover
// can be added up in any order, exactly. On scan lines find out where that is so.
enum { FULL = 256 };
static bool row_kinds(const Shape *s, Scratch *scratch, const Piece *v, int n, double top, double height, int *all)
{
    int from = s->x0, width = s->x1 - from, combs = n < 2048 ? 2 : 1;
    if (!room_for_lines(scratch, width, n > CROWD)) return false;
    Comb c = {.cells = scratch->cells,
              .wide = n > CROWD ? scratch->wide : NULL,
              .left = (s->clip.x0 - from) * FINE,
              .right = (s->clip.x1 - from) * FINE,
              .high = -1};
    memset(scratch->sum, 0, (size_t)width * sizeof *scratch->sum);
    for (int i = 0; i < combs; ++i) {
        comb_set(&c, top, height, i, combs);
        for (int k = 0; k < n; ++k) {
            if (v[k].winding)
                comb_edge(&c, (v[k].x - from) * FINE, (v[k].to - v[k].x) / (v[k].hi - v[k].lo) * FINE, v[k].lo, v[k].hi,
                          v[k].winding);
            if (c.wide && k % CELL_MAX == 0) comb_empty(&c);
        }
        if (c.wide) comb_refill(&c);
        comb_kinds(&c, scratch->sum, 0, width, s->op->draw->even);
    }
    *all = 0;
    for (int i = 0; i < width; ++i) *all |= scratch->sum[i];
    return true;
}

// Add up the pieces if all windings are 0 and 1, or 0 and -1, also before and
// after them, which can be in the next pixel.
static bool add_up(const Shape *s, Scratch *scratch, const Piece *v, int n, int kinds, int before, int after)
{
    int sign = !(kinds & UP) && (before | 1) == 1 && (after | 1) == 1       ? 1
               : !(kinds & DOWN) && (-before | 1) == 1 && (-after | 1) == 1 ? -1
                                                                            : 0;
    if (!sign) return false;
    for (int k = 0; k < n; ++k)
        if (v[k].winding)
            ramp(scratch->delta, scratch->events, s->clip, v[k].x, v[k].to, sign * v[k].winding * (v[k].hi - v[k].lo));
    return true;
}

static void differences(double *delta, uint64_t *events, const int *sum, double scale, int from, int to, double prev,
                        double last)
{
    for (int x = from; x <= to; ++x) {
        double now = x < to ? sum[x - from] * scale : last;
        if (now == prev) continue;
        delta[x] += now - prev;
        events[x / 64] |= UINT64_C(1) << (x % 64);
        prev = now;
    }
}

// Where the pieces are too many for that, count on scan lines instead.
static bool count_lines(const Shape *s, Scratch *scratch, const Piece *v, int count, double top, double height,
                        int from, int to, Between before, Between behind)
{
    enum { COMBS = 4 };
    const int width = to - from;
    const bool even = s->op->draw->even, pair = s->stroke != NULL;
    const bool crowd = (int64_t)count + abs(before.winding) + abs(before.pen) > CROWD;
    if (!room_for_lines(scratch, pair ? 2 * width + 1 : width, crowd)) return false;
    int *sum = scratch->sum, *pens = scratch->kinds;
    Comb c[2];
    for (int k = 0; k <= pair; ++k)
        c[k] = (Comb){.cells = scratch->cells + (size_t)k * (size_t)(width + 1) * FINE,
                      .wide = crowd ? scratch->wide + (size_t)k * (size_t)(width + 1) * FINE : NULL,
                      .left = (fmax(s->clip.x0, from) - from) * FINE,
                      .right = (fmin(s->clip.x1, to) - from) * FINE,
                      .high = -1};
    memset(sum, 0, (size_t)width * sizeof *sum);
    if (pair) memset(pens, 0, (size_t)width * sizeof *pens);
    for (int i = 0; i < COMBS; ++i) {
        for (int k = 0; k <= pair; ++k) {
            comb_set(c + k, top, height, i, COMBS);
            comb_begin(c + k, k ? before.pen : before.winding);
        }
        for (int k = 0; k < count; ++k) {
            const bool pen = pair && abs(v[k].winding) == 2;
            comb_edge(c + pen, (v[k].x - from) * FINE, (v[k].to - v[k].x) / (v[k].hi - v[k].lo) * FINE, v[k].lo,
                      v[k].hi, pen ? v[k].winding / 2 : v[k].winding);
            for (int j = 0; crowd && k % CELL_MAX == 0 && j <= pair; ++j) comb_empty(c + j);
        }
        for (int k = 0; crowd && k <= pair; ++k) comb_refill(c + k);
        if (pair) comb_pair(c, c + 1, sum, pens, 0, width, even);
        else comb_sum(c, sum, 0, width, even);
    }
    const int rule = even ? 1 : -1;
    const double scale = height / (COMBS * TEETH * FINE);
    differences(scratch->delta, scratch->events, sum, scale, from, to,
                before.winding & rule && !before.pen ? height : 0, behind.winding & rule && !behind.pen ? height : 0);
    if (pair)
        differences(scratch->stroke, scratch->events, pens, scale, from, to, before.pen ? height : 0,
                    behind.pen ? height : 0);
    return true;
}

// To go from height to height takes a step for each piece at each of them, to
// count takes most of its time for each pixel. Which is less work? Two pieces
// cross if their order at the bottom is not that at the top.
static bool tangled(Scratch *scratch, const Piece *v, int n, int width)
{
    int64_t steps = 4000 + INT64_C(24) * n + 64 * width, moves = 16 * n;
    Active *order = scratch->active;
    for (int i = 1; i < n; ++i)
        if (v[i].lo != v[i - 1].lo) steps -= 2 * n;
    for (int i = 0; i < n; ++i) {
        int k = i;
        for (; k && order[k - 1].x > v[i].x; --k, --moves) order[k] = order[k - 1];
        order[k] = (Active){.x = v[i].x, .end = v[i].to};
        if (moves < 0) return true;
    }
    for (int i = 1; i < n; ++i) {
        Active t = order[i];
        int k = i;
        for (; k && order[k - 1].end > t.end; --k, steps -= n) order[k] = order[k - 1];
        order[k] = t;
        if (steps < 0) return true;
    }
    return false;
}

// Pieces of edges whose extents hang together. Between two such groups no
// edge passes, so that whatever is inside there is so over the whole row.
enum { PACKED = 8192 };  // pieces: to sort them alone takes longer than to count
static bool group(const Shape *s, Scratch *scratch, Piece *v, int n, double right, double top, double bottom,
                  bool known, Between *at, int64_t *budget)
{
    if (n == 1) {
        if (v->winding) cross(s, scratch, at, v->winding, v->x, v->to, v->hi - v->lo);
        return true;
    }
    Between next = *at;
    int m = 0;
    double left = v->left;
    for (int i = 0; i < n; ++i)
        if (v[i].winding) {
            if (v[i].lo <= top && v[i].hi > top) cross(s, scratch, &next, v[i].winding, 0, 0, 0);
            Piece t = v[m];
            v[m++] = v[i];
            v[i] = t;
        }
    int from = (int)fmax(s->x0, fmin(left, s->x1 - 1)), to = (int)fmax(from, fmin(right, s->x1 - 1)) + 1;
    if (known) {
        int kinds = 0;
        for (int x = from; x < to; ++x) kinds |= scratch->kinds[x - s->x0];
        if (add_up(s, scratch, v, m, kinds, at->winding, next.winding)) {
            scratch->apart += m;
            *at = next;
            return true;
        }
    }
    const bool packed = m > PACKED && !s->share;
    if (!packed) sort_pieces(v, m, true);
    if (packed) {
        if (!count_lines(s, scratch, v, m, top, bottom - top, from, to, *at, next)) return false;
    } else if (m <= 48 || s->share) {
        if (!slabs(s, scratch, v, m, top, bottom, *at, budget)) return false;
    } else {
        size_t bytes = (size_t)(to - from + 2) * sizeof(double);
        double *kept = scratch->kept, *pens = kept + scratch->width + 2;
        memcpy(kept, scratch->delta + from, bytes);
        if (s->stroke) memcpy(pens, scratch->stroke + from, bytes);
        int64_t steps = 16000 + INT64_C(100) * m + 256 * (to - from);
        if (tangled(scratch, v, m, to - from) || !slabs(s, scratch, v, m, top, bottom, *at, &steps)) {
            memcpy(scratch->delta + from, kept, bytes);
            if (s->stroke) memcpy(scratch->stroke + from, pens, bytes);
            if (!count_lines(s, scratch, v, m, top, bottom - top, from, to, *at, next)) return false;
        }
    }
    *at = next;
    return true;
}

static bool more_room(Scratch *scratch)
{
    int cap = scratch->cap < 32 ? 64 : 2 * scratch->cap;
    Active *active = mem_resize(scratch->active, (size_t)cap, sizeof *active);
    if (active) scratch->active = active;
    Piece *piece = mem_resize(scratch->piece, (size_t)cap, sizeof *piece);
    if (piece) scratch->piece = piece;
    Piece *spare = mem_resize(scratch->spare, (size_t)cap, sizeof *spare);
    if (spare) scratch->spare = spare;
    int *alive = mem_resize(scratch->alive, (size_t)cap, sizeof *alive);
    if (alive) scratch->alive = alive;
    if (!active || !piece || !spare || !alive) return false;
    scratch->cap = cap;
    return true;
}

// Divide a row with many edges into groups.
static bool group_row(const Shape *s, Scratch *scratch, int *live, int y)
{
    double top = fmax(y, s->clip.y0), bottom = fmin(y + 1, s->clip.y1);
    int n = 0;
    for (int i = 0; i < *live; ++i) {
        int at = scratch->alive[i];
        const Edge *e = s->edges + at;
        double x = along(e, top), z = e->end <= bottom ? e->to : along(e, bottom);
        scratch->piece[n++] = (Piece){x, z, top, fmin(e->end, bottom), fmin(x, z), fmax(x, z), at, e->winding};
    }
    for (int i = s->starts[y - s->y0]; i >= 0; i = s->edges[i].next) {
        const Edge *e = s->edges + i;
        if (!e->winding && (e->start <= top || e->start >= bottom)) continue;
        double z = e->end <= bottom ? e->to : along(e, bottom);
        if (n == scratch->cap && !more_room(scratch)) return false;
        scratch->piece[n++] =
            (Piece){e->x, z, e->start, fmin(e->end, bottom), fmin(e->x, z), fmax(e->x, z), i, e->winding};
    }
    Piece *v = scratch->piece;
    int64_t budget = ROW_STEPS;
    int kinds = UP | DOWN;
    bool many = n > FULL, known = many && !scratch->blind && !s->stroke && !s->share;
    if (known && !row_kinds(s, scratch, v, n, top, bottom - top, &kinds)) return false;
    if (!known || !add_up(s, scratch, v, n, kinds, 0, 0)) {
        // count_lines() needs the room where the kinds are.
        if (known) memcpy(scratch->kinds, scratch->sum, (size_t)(s->x1 - s->x0) * sizeof *scratch->sum);
        if (many && !room_for_lines(scratch, s->x1 - s->x0, false)) return false;
        if (many) sort_row(s, scratch, n);
        else sort_pieces(v, n, false);
        v = scratch->piece;
        scratch->apart = 0;
        Between at = {0};
        for (int i = 0, j; i < n; i = j) {
            double right = v[i].right;
            for (j = i + 1; j < n && v[j].left <= right; ++j) right = fmax(right, v[j].right);
            if (!group(s, scratch, v + i, j - i, right, top, bottom, known, &at, &budget)) return false;
        }
        if (known) scratch->blind = 4 * scratch->apart < n;
    }
    int k = 0;
    for (int i = 0; i < n; ++i)
        if (s->edges[v[i].edge].end > y + 1) scratch->alive[k++] = v[i].edge;
    *live = k;
    return true;
}

static bool scan_rows(const Shape *s, Scratch *scratch, Byte *row, int stride, int y0, int y1, const Box *clip)
{
    double *delta = scratch->delta;
    uint64_t *events = scratch->events;
    int first = s->x0 / 64, last = (s->x1 + 1) / 64, n = 0;
    if (y0 != s->y0) {
        const int *border = s->border ? s->border + y0 / STRIPE - s->y0 / STRIPE - 1 : NULL;
        int all = border ? s->border[0] + border[1] - border[0] : s->n;
        for (int j = 0; j < all; ++j) {
            int i = !border ? j : s->over[j < s->border[0] ? j : border[0] + j - s->border[0]];
            const Edge *e = s->edges + i;
            if (!(e->start < y0 && e->end > y0)) continue;
            if (n == scratch->cap && !more_room(scratch)) return false;
            if (s->few) scratch->active[n++] = activate(along(e, y0), e->to, y0, e->end, e->end, e->winding);
            else scratch->alive[n++] = i;
        }
    }
    float gain = (float)(s->op->draw->ink.alpha);
    scratch->blind = false;
    for (int y = y0; y < y1; ++y, row += stride) {
        memset(events + first, 0, (size_t)(last - first + 1) * sizeof *events);
        memset(delta + s->x0, 0, (size_t)(s->x1 - s->x0 + 2) * sizeof *delta);
        if (s->stroke) memset(scratch->stroke + s->x0, 0, (size_t)(s->x1 - s->x0 + 2) * sizeof *delta);
        if (s->few) {
            int64_t budget = ROW_STEPS;
            int next = s->starts[y - s->y0];
            for (double lo = y; lo < y + 1;) {
                for (; next >= 0 && s->edges[next].start <= lo; next = s->edges[next].next) {
                    const Edge *e = s->edges + next;
                    if (n == scratch->cap && !more_room(scratch)) return false;
                    scratch->active[n++] = activate(e->x, e->to, e->start, e->end, e->end, e->winding);
                }
                lo = slab(s, scratch, &n, lo, next < 0 ? y + 1 : s->edges[next].start, (Between){0}, &budget);
                if (budget < 0) return false;
            }
        } else if (!group_row(s, scratch, &n, y)) return false;
        double cov = 0, pen = 0;
        int pos = s->x0;
        for (int k = first; k <= last; ++k) {
            for (uint64_t mask = events[k]; mask; mask &= mask - 1) {
                int x = 64 * k + __builtin_ctzll(mask);
                if (x >= s->x1) break;
                if (s->stroke) {
                    combined(s, clip, y, row, pos, x, cov, pen);
                    pen += scratch->stroke[x];
                } else inside_span(clip, y, row, s->color, pos, x, cov * gain);
                pos = x;
                cov += delta[x];
            }
        }
        if (s->stroke) combined(s, clip, y, row, pos, s->x1, cov, pen);
        else inside_span(clip, y, row, s->color, pos, s->x1, cov * gain);
    }
    return true;
}

// At most two fractional rows and two fractional columns intersect
// a band. Save only their backdrop pixels, in a deterministic order.
static void window_edge(Frame *im, int begin, int end, Box clip, Byte *saved, bool restore)
{
    int left = (int)floor(clip.x0), right = (int)ceil(clip.x1);
    for (int y = begin; y < end; ++y) {
        double dy = overlap(y, clip.y0, clip.y1);
        if (dy <= 0) continue;
        Byte *row = im->data + (size_t)y * im->w * 3;
        for (int x = left; x < right; ++x) {
            double a = dy * overlap(x, clip.x0, clip.x1);
            if (a < 1) {
                if (restore) mix(row + 3 * x, saved, (float)(1 - a));
                else memcpy(saved, row + 3 * x, 3);
                saved += 3;
            }
            if (dy == 1 && x < right - 2) x = right - 2;
        }
    }
}

// Look for shared extents inside mixed display lists as well. A common
// fractional clip is handled by the same conditioning as ordinary marks.
// For small overlapping rectangles, accumulate the visible shares of
// each pixel in paint order. Along either axis the intersection set
// changes at only two positions per rectangle. Intersect the two masks
// and composite the surviving layers before averaging the colour.
typedef struct {
    int index, next;
} Link;
typedef struct {
    double pos;
    unsigned bit;
} Cut;

static void insert_cut(Cut *v, int n, double pos, unsigned bit)
{
    while (n && v[n - 1].pos > pos) {
        v[n] = v[n - 1];
        --n;
    }
    v[n] = (Cut){pos, bit};
}

// Is a box painted again at its place, see rect_passes()?
static bool repeated(const Shape *s, const Shape *t)
{
    const Box a = s->clip, b = t->clip;
    return same_place(a.x0, b.x0) && same_place(a.x1, b.x1) && same_place(a.y0, b.y0) && same_place(a.y1, b.y1) &&
           !memcmp(&s->op->draw->ink.color, &t->op->draw->ink.color, sizeof(Color));
}

static bool patch_pixel(RectSample *out, int x, int y, const Shape *s, const Link *links, int first, int *budget)
{
    enum { LIMIT = 24 };
    Cut xs[LIMIT * 2], ys[LIMIT * 2];
    const Ink *layers[LIMIT];
    const Shape *shapes[LIMIT];
    unsigned passes[LIMIT + 1] = {0};
    int n = 0, last = 0, from = 0;
    for (int i = first; i >= 0; i = links[i].next) {
        if (n == LIMIT) return false;
        const Shape *q = shapes[n] = s + links[i].index;
        Box b = q->clip;
        unsigned bit = 1u << n;
        for (int k = from; k < n; ++k)
            if (repeated(shapes[k], q)) {
                from = n;
                ++last;
            }
        passes[last] |= bit;
        insert_cut(xs, n * 2, fmax(x, b.x0), bit);
        insert_cut(xs, n * 2 + 1, fmin(x + 1, b.x1), bit);
        insert_cut(ys, n * 2, fmax(y, b.y0), bit);
        insert_cut(ys, n * 2 + 1, fmin(y + 1, b.y1), bit);
        layers[n++] = &q->op->draw->ink;
    }
    if ((*budget -= n * n) < 0) return false;
    const double inside = overlap(x, s->domain.x0, s->domain.x1) * overlap(y, s->domain.y0, s->domain.y1);
    RectSample sum = {0};
    for (int pass = 0; pass <= last; ++pass) {
        RectSample p = {0};
        unsigned rows = 0;
        for (int j = 0; j < 2 * n - 1; ++j) {
            rows ^= ys[j].bit;
            double height = ys[j + 1].pos - ys[j].pos;
            if (!(rows & passes[pass]) || !height) continue;
            unsigned cols = 0;
            for (int i = 0; i < 2 * n - 1; ++i) {
                cols ^= xs[i].bit;
                double open = height * (xs[i + 1].pos - xs[i].pos);
                for (unsigned z = rows & cols & passes[pass]; z && open; z &= z - 1) {
                    const Ink *ink = layers[__builtin_ctz(z)];
                    double a = open * ink->alpha;
                    p.r += a * ink->color.r;
                    p.g += a * ink->color.g;
                    p.b += a * ink->color.b;
                    p.coverage += a;
                    open -= a;
                }
            }
        }
        const double t = last ? 1 - fmin(1, sum.coverage / inside) : 1;
        sum = (RectSample){sum.r + t * p.r, sum.g + t * p.g, sum.b + t * p.b, sum.coverage + t * p.coverage};
    }
    *out = sum;
    return true;
}

static int patch_run(Shape *s, int count, Arena *arena, int *budget, bool *done)
{
    int n = 0, links = 0;
    Box b = s->clip;
    while (n < count && s[n].rect && nonempty(s[n].clip) && (!n || s[n - 1].op->draw->next == s[n].op->draw) &&
           !memcmp(&s->domain, &s[n].domain, sizeof s->domain)) {
        const Shape *t = s + n;
        int64_t cells = (int64_t)(t->x1 - t->x0) * (t->y1 - t->y0);
        if (cells > 256 || links + cells > (1 << 20)) break;
        Box a = t->clip;
        b = hull(a, b);
        links += (int)cells;
        ++n;
    }
    if (n < 2) return 1;
    int x0 = (int)b.x0, y0 = (int)b.y0;
    int w = (int)ceil(b.x1) - x0, h = (int)ceil(b.y1) - y0;
    if ((int64_t)w * h > 4 * links || (int64_t)w * h > *budget) return n;
    *budget -= w * h;
    Link *v = mem_new(links, sizeof *v);
    int *head = mem_new(w * h, sizeof *head);
    if (v && head) {
        memset(head, 0xff, (size_t)w * h * sizeof *head);
        int k = 0;
        for (int j = 0; j < n; ++j) {
            const Shape *t = s + j;
            for (int y = t->y0; y < t->y1; ++y)
                for (int x = t->x0; x < t->x1; ++x) {
                    int at = (y - y0) * w + (x - x0);
                    v[k] = (Link){j, head[at]};
                    head[at] = k++;
                }
        }
        RectSample *q = take(arena, w * h, sizeof *q);
        int work = 1 << 22;
        bool ok = q != NULL;
        for (int y = 0; ok && y < h; ++y)
            for (int x = 0; x < w; ++x) {
                int at = y * w + x;
                if (!patch_pixel(q + at, x0 + x, y0 + y, s, v, head[at], &work)) {
                    ok = false;
                    break;
                }
            }
        if (ok) {
            s->profile = q;
            s->patch = true;
            s->clip = b;
            s->x0 = x0;
            s->x1 = x0 + w;
            s->y0 = y0;
            s->y1 = y0 + h;
            *done = true;
        }
    }
    mem_free(head);
    mem_free(v);
    return n;
}

// A small stack of filled paths can be integrated as one arrangement. Between
// vertex heights, edge crossings, and pixel sides, every boundary is linear
// and the fill state is constant. The trapezoid rule is then the exact area.
typedef struct {
    double x, y, to, end;
    int shape, winding;
} PolyEdge;
typedef struct {
    double x;
    int edge;
} PolyHit;

static double poly_x(const PolyEdge *e, double y)
{
    return e->x + (y - e->y) * ((e->to - e->x) / (e->end - e->y));
}

static int poly_cut_order(const void *p, const void *q)
{
    double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}

static int poly_hit_order(const void *p, const void *q)
{
    double a = ((const PolyHit *)p)->x, b = ((const PolyHit *)q)->x;
    return (a > b) - (a < b);
}

static int poly_edge_add(PolyEdge *v, int n, int shape, Point a, Point b)
{
    if (a.y == b.y) return n;
    v[n] = (PolyEdge){a.x, a.y, b.x, b.y, shape, a.y < b.y ? 1 : -1};
    return n + 1;
}

static int poly_shape_edges(const Shape *s, int shape, PolyEdge *v, int n)
{
    if (s->rect) {
        const Box b = s->clip;
        Point p[4] = {{b.x0, b.y0}, {b.x1, b.y0}, {b.x1, b.y1}, {b.x0, b.y1}};
        for (int i = 0; i < 4; ++i) n = poly_edge_add(v, n, shape, p[i], p[(i + 1) & 3]);
    } else if (s->lines) {
        for (int i = 0; i < s->n; ++i) {
            const Line e = s->lines[i];
            Point a = {s->origin.x + e.x, s->origin.y + e.y}, b = {s->origin.x + e.to, s->origin.y + e.end};
            n = poly_edge_add(v, n, shape, a, b);
        }
    } else if (s->edges) {
        for (int i = 0; i < s->n; ++i) {
            const Edge e = s->edges[i];
            if (e.winding && e.start != e.end)
                v[n++] = (PolyEdge){e.x, e.start, e.to, e.end, shape, e.winding};
        }
    }
    return n;
}

static void poly_area(RectSample *out, const Shape *s, int n, const PolyEdge *edge, const int *winding,
                      int first, int last, int left_edge, int right_edge, double xleft, double xright,
                      double top, double bottom, double mid, int row_x0, int row_x1)
{
    if (!(mid > xleft && mid < xright)) return;
    double red = 0, green = 0, blue = 0, trans = 1;
    for (int i = 0; i < n; ++i) {
        const Draw *d = s[i].op->draw;
        if (!(d->even ? winding[i] % 2 != 0 : winding[i] != 0)) continue;
        double a = d->ink.alpha;
        red = a * d->ink.color.r + (1 - a) * red;
        green = a * d->ink.color.g + (1 - a) * green;
        blue = a * d->ink.color.b + (1 - a) * blue;
        trans *= 1 - a;
    }
    double opacity = 1 - trans;
    if (!(opacity > 0)) return;
    if (first < row_x0) first = row_x0;
    if (last >= row_x1) last = row_x1 - 1;
    for (int x = first; x <= last; ++x) {
        double cell_left = fmax(x, xleft), cell_right = fmin(x + 1., xright);
        if (!(cell_left < cell_right)) continue;
        double l0 = left_edge < 0 ? xleft : poly_x(edge + left_edge, top);
        double l1 = left_edge < 0 ? xleft : poly_x(edge + left_edge, bottom);
        double r0 = right_edge < 0 ? xright : poly_x(edge + right_edge, top);
        double r1 = right_edge < 0 ? xright : poly_x(edge + right_edge, bottom);
        double a = fmax(0, fmin(cell_right, r0) - fmax(cell_left, l0));
        double b = fmax(0, fmin(cell_right, r1) - fmax(cell_left, l1));
        double area = .5 * (a + b) * (bottom - top);
        if (!(area > 0)) continue;
        RectSample *p = out + x - row_x0;
        p->r += area * red;
        p->g += area * green;
        p->b += area * blue;
        p->coverage += area * opacity;
    }
}

static bool poly_patch_row(RectSample *out, const Shape *s, int n, const PolyEdge *edge, int edges,
                           double *cuts, size_t cut_room, PolyHit *hits, int *winding,
                           int x0, int x1, int y, Box domain)
{
    const double top = fmax(y, domain.y0), bottom = fmin(y + 1., domain.y1);
    const double xleft = fmax(x0, domain.x0), xright = fmin(x1, domain.x1);
    if (!(top < bottom && xleft < xright)) return true;
    size_t count = 0;
    cuts[count++] = top;
    cuts[count++] = bottom;
    for (int i = 0; i < edges; ++i) {
        const PolyEdge *e = edge + i;
        double low = fmin(e->y, e->end), high = fmax(e->y, e->end);
        if (count + 2 > cut_room) return false;
        if (low > top && low < bottom) cuts[count++] = low;
        if (high > top && high < bottom) cuts[count++] = high;
        double lo = fmax(top, low), hi = fmin(bottom, high);
        if (!(lo < hi)) continue;
        double a = poly_x(e, lo), b = poly_x(e, hi);
        if (a != b) {
            double from = fmax(fmin(a, b), x0), to = fmin(fmax(a, b), x1);
            int first = from < to ? (int)floor(from) + 1 : 1;
            int last = from < to ? (int)ceil(to) - 1 : 0;
            double step = (e->to - e->x) / (e->end - e->y);
            for (int x = first; x <= last; ++x) {
                double at = e->y + (x - e->x) / step;
                if (at > top && at < bottom) {
                    if (count == cut_room) return false;
                    cuts[count++] = at;
                }
            }
            double bounds[2] = {xleft, xright};
            for (int j = 0; j < 2; ++j) {
                double at = e->y + (bounds[j] - e->x) / step;
                if (at > top && at < bottom) {
                    if (count == cut_room) return false;
                    cuts[count++] = at;
                }
            }
        }
    }
    for (int i = 0; i < edges; ++i) {
        const PolyEdge *a = edge + i;
        double alo = fmax(top, fmin(a->y, a->end)), ahi = fmin(bottom, fmax(a->y, a->end));
        if (!(alo < ahi)) continue;
        double sa = (a->to - a->x) / (a->end - a->y);
        for (int j = 0; j < i; ++j) {
            const PolyEdge *b = edge + j;
            double lo = fmax(alo, fmin(b->y, b->end)), hi = fmin(ahi, fmax(b->y, b->end));
            if (!(lo < hi)) continue;
            double sb = (b->to - b->x) / (b->end - b->y), den = sa - sb;
            if (den == 0) continue;
            double at = (b->x - a->x + sa * a->y - sb * b->y) / den;
            if (!(at > lo && at < hi)) continue;
            double x = poly_x(a, at);
            if (x >= xleft && x <= xright) {
                if (count == cut_room) return false;
                cuts[count++] = at;
            }
        }
    }
    qsort(cuts, count, sizeof *cuts, poly_cut_order);
    for (size_t c = 1; c < count; ++c) {
        double lo = cuts[c - 1], hi = cuts[c], mid = .5 * (lo + hi);
        if (!(lo < hi)) continue;
        int m = 0;
        for (int i = 0; i < edges; ++i) {
            const PolyEdge *e = edge + i;
            if (mid < fmin(e->y, e->end) || mid >= fmax(e->y, e->end)) continue;
            hits[m++] = (PolyHit){poly_x(e, mid), i};
        }
        qsort(hits, (size_t)m, sizeof *hits, poly_hit_order);
        memset(winding, 0, (size_t)n * sizeof *winding);
        int i = 0;
        while (i < m && hits[i].x <= xleft) {
            double x = hits[i].x;
            int j = i;
            while (j < m && hits[j].x == x) {
                const PolyEdge *e = edge + hits[j].edge;
                winding[e->shape] += e->winding;
                ++j;
            }
            i = j;
        }
        double prev = xleft;
        int prev_edge = -1;
        while (i < m && hits[i].x < xright) {
            double x = hits[i].x;
            int representative = hits[i].edge;
            int px0 = (int)floor(prev), px1 = (int)ceil(x) - 1;
            poly_area(out, s, n, edge, winding, px0, px1, prev_edge, representative, xleft, xright,
                      lo, hi, .5 * (prev + x), x0, x1);
            while (i < m && hits[i].x == x) {
                const PolyEdge *e = edge + hits[i].edge;
                winding[e->shape] += e->winding;
                ++i;
            }
            prev = x;
            prev_edge = representative;
        }
        if (prev < xright) {
            int px0 = (int)floor(prev), px1 = (int)ceil(xright) - 1;
            poly_area(out, s, n, edge, winding, px0, px1, prev_edge, -1, xleft, xright, lo, hi,
                      .5 * (prev + xright), x0, x1);
        }
    }
    return true;
}

static int poly_patch_run(Shape *s, int count, Arena *arena, int *budget, bool *done)
{
    enum { SHAPES = 48, EDGES = 96, PIXELS = 256 };
    *done = false;
    if (*budget <= 0 || count < 2 || (s->rect && s[1].rect)) return 1;
    int n = 0, edges = 0;
    bool polygon = false, beside = false;
    Box box = s->clip;
    for (; n < count && n < SHAPES; ++n) {
        const Shape *q = s + n;
        const Draw *d = q->op->draw;
        if (*budget <= 0) return 1;
        --*budget;
        if (d->kind != FILL || d->ink.mode != NORMAL || d->ink.mask || d->ink.pattern || q->stroke || q->profile ||
            !nonempty(q->clip) || (n && q[-1].op->draw->next != d) || memcmp(&s->domain, &q->domain, sizeof q->domain) ||
            d->clip != s->op->draw->clip || (d->clip && memcmp(&q->op->base, &s->op->base, sizeof q->op->base)))
            break;
        // Skip its geometry without breaking a run of overlapping shapes.
        const int need = q->rect ? 4 : q->beside ? q->beside : q->n;
        if (need <= 0 || need > EDGES - edges || (!q->rect && !q->lines && !q->edges && !q->beside)) break;
        Box joined = hull(box, q->clip);
        int width = (int)ceil(joined.x1) - (int)floor(joined.x0), height = (int)ceil(joined.y1) - (int)floor(joined.y0);
        // A large page background belongs to the ordinary painter. Keep
        // the work allowance for small paths that follow it.
        if (width <= 0 || height <= 0 || (int64_t)width * height > PIXELS) break;
        polygon |= !q->rect;
        beside |= q->beside > 0;
        box = joined;
        edges += need;
    }
    if (n < 2 || !polygon) return 1;
    // A common clip can be integrated once with these paths. Keep its
    // exact sides inside the pixel bounds used to dispatch the shapes.
    Box domain = s->domain;
    for (const Clip *c = s->op->draw->clip; c; c = c->parent) {
        if (*budget <= 0) return 1;
        --*budget;
        const Matrix m = concat(s->op->base, c->ctm);
        Box rect;
        if (!axial(m) || !path_box(c->path, &rect)) return 1;
        domain = intersect(domain, mapped_box(m, rect));
    }
    box = intersect(box, domain);
    if (!nonempty(box)) return 1;
    int x0 = (int)floor(box.x0), x1 = (int)ceil(box.x1), y0 = (int)floor(box.y0), y1 = (int)ceil(box.y1);
    int width = x1 - x0, height = y1 - y0;
    if (width <= 0 || height <= 0 || (int64_t)width * height > PIXELS) return 1;
    int64_t cost = (int64_t)height * (edges * edges + edges * (width + 4)) * (edges + n);
    if (cost > *budget) return 1;
    size_t cut_room = 2 + (size_t)edges * (size_t)(width + 3) + (size_t)edges * (size_t)(edges - 1) / 2;
    PolyEdge edge[EDGES];
    PolyHit hits[EDGES];
    int winding[SHAPES];
    double *cuts = mem_new(cut_room, sizeof *cuts);
    RectSample *profile = take(arena, (size_t)width * height, sizeof *profile);
    if (!cuts || !profile) {
        mem_free(cuts);
        *budget = 0;
        return 1;
    }
    memset(profile, 0, (size_t)width * height * sizeof *profile);
    int made = 0;
    for (int i = 0; i < n; ++i) made = poly_shape_edges(s + i, i, edge, made);
    bool ok = (made > 0 || beside) && made <= edges;
    for (int i = 0; ok && i < made; ++i)
        ok = isfinite(edge[i].x) && isfinite(edge[i].y) && isfinite(edge[i].to) && isfinite(edge[i].end) &&
             isfinite((edge[i].to - edge[i].x) / (edge[i].end - edge[i].y));
    for (int y = y0; ok && y < y1; ++y)
        ok = poly_patch_row(profile + (size_t)(y - y0) * width, s, n, edge, made, cuts, cut_room, hits, winding,
                            x0, x1, y, domain);
    mem_free(cuts);
    if (!ok) {
        *budget = 0;
        return 1;
    }
    *budget -= (int)cost;
    s->profile = profile;
    s->patch = true;
    s->clip = box;
    s->lines = NULL;
    s->edges = NULL;
    s->starts = NULL;
    s->x0 = x0;
    s->x1 = x1;
    s->y0 = y0;
    s->y1 = y1;
    *done = true;
    return n;
}

// Boxes that share their sides become one shape.
static bool strips(Shape *s, int n, Box b, bool along_x, Arena *a, int *budget)
{
    const Box c = s->domain;
    const int begin = (int)floor(along_x ? b.x0 : b.y0), end = (int)ceil(along_x ? b.x1 : b.y1), size = end - begin;
    RectRange *ranges = take(a, n, sizeof *ranges);
    int *ends = take(a, n, sizeof *ends);
    if (!ranges || !ends) return false;
    for (int k = 0; k < n; ++k) {
        const Box r = s[k].clip;
        ranges[k] = (RectRange){along_x ? r.x0 : r.y0, along_x ? r.x1 : r.y1, &s[k].op->draw->ink};
    }
    const double from = along_x ? b.y0 : b.x0, to = along_x ? b.y1 : b.x1;
    const int passes = rect_passes(ranges, n, from == floor(from) && to == floor(to), ends);
    const int room = passes > 1 ? 3 * size : size;
    RectSample *line = passes && room <= *budget ? take(a, room, sizeof *line) : NULL;
    if (!line) return false;
    *budget -= room;
    if (passes > 1) {
        const double lo = along_x ? c.y0 : c.x0, hi = along_x ? c.y1 : c.x1;
        const int low = (int)floor(from), high = (int)ceil(to) - 1;
        const RectSide side[2] = {{overlap(low, from, to), overlap(low, lo, hi)},
                                  {overlap(high, from, to), overlap(high, lo, hi)}};
        if (!rect_overlay(line, begin, end, ranges, ends, passes, side, along_x ? c.x0 : c.y0, along_x ? c.x1 : c.y1))
            return false;
    } else if (!rect_profile(line, begin, end, ranges, n)) return false;
    s->profile = line;
    s->again = passes > 1;
    s->along_x = along_x;
    s->clip = b;
    s->x0 = (int)floor(b.x0);
    s->x1 = (int)ceil(b.x1);
    s->y0 = (int)floor(b.y0);
    s->y1 = (int)ceil(b.y1);
    return true;
}

static void profiles(Work *w)
{
    Shape *v = w->shapes;
    int kept = 0, budget = 1 << 21, poly_budget = 1 << 21, skip_patch = 0;
    for (int i = 0; i < w->count;) {
        Shape *s = v + i;
        bool polygon_done = false;
        int polygon_count = s->op->draw->kind == FILL
                                ? poly_patch_run(s, w->count - i, &w->scratch->arena, &poly_budget, &polygon_done)
                                : 1;
        if (polygon_done) {
            v[kept++] = *s;
            i += polygon_count;
            continue;
        }
        int j = i;
        bool along_x = true, along_y = true;
        Box b = s->clip;
        // The end of a program can be a cached backdrop boundary.
        // Never merge the coverage on opposite sides of such a boundary.
        while (j < w->count && v[j].rect && nonempty(v[j].clip) &&
               (j == i || v[j - 1].op->draw->next == v[j].op->draw) &&
               !memcmp(&s->domain, &v[j].domain, sizeof s->domain)) {
            Box r = v[j].clip;
            bool x = along_x && r.y0 == b.y0 && r.y1 == b.y1;
            bool y = along_y && r.x0 == b.x0 && r.x1 == b.x1;
            if (!x && !y) break;
            along_x = x;
            along_y = y;
            b = hull(b, r);
            ++j;
        }
        int n = j - i;
        if (n == 1) {
            bool done = false;
            if (i >= skip_patch) skip_patch = i + patch_run(s, w->count - i, &w->scratch->arena, &budget, &done);
            v[kept++] = *s;
            i = done ? skip_patch : i + 1;
            continue;
        }
        if (!n) {
            v[kept++] = v[i++];
            continue;
        }
        if (along_y && b.y1 - b.y0 < b.x1 - b.x0) along_x = false;
        if (strips(s, n, b, along_x, &w->scratch->arena, &budget)) {
            v[kept++] = *s;
            i = j;
        } else while (i < j) v[kept++] = v[i++];
    }
    w->count = kept;
}

static void profile_rows(const Shape *s, Byte *row, int stride, int y0, int y1, const Box *clip)
{
    Box b = s->clip;
    int left = (int)ceil(b.x0), right = (int)floor(b.x1);
    const int size = !s->again ? 0 : s->along_x ? s->x1 - s->x0 : s->y1 - s->y0;
    for (int y = y0; y < y1; ++y, row += stride) {
        double dy = s->along_x && !s->again ? overlap(y, b.y0, b.y1) : 1;
        if (clip) dy /= overlap(y, clip->y0, clip->y1);
        bool whole = dy == 1 && !clip && !s->patch;
        for (int x = s->x0; x < s->x1; ++x) {
            int at = s->patch ? (y - s->y0) * (s->x1 - s->x0) + (x - s->x0) : s->along_x ? x - s->x0 : y - s->y0;
            if (size && (s->along_x ? y < b.y0 : x < b.x0)) at += size;
            else if (size && (s->along_x ? y + 1 > b.y1 : x + 1 > b.x1)) at += 2 * size;
            const RectSample *t = s->profile + at;
            if (!t->coverage) continue;
            Byte *p = row + 3 * x;
            if (whole && t->coverage > 1 - 1e-12 && x >= left && x < right) {
                // Pixels alike that hide what was there before.
                int end = s->along_x ? x + 1 : right;
                while (end < right && !memcmp(t, t + end - x, sizeof *t)) ++end;
                Byte rgb[48];
                for (int i = 0; i < 16 && i < end - x; ++i) {
                    rgb[3 * i] = channel(t->r);
                    rgb[3 * i + 1] = channel(t->g);
                    rgb[3 * i + 2] = channel(t->b);
                }
                solid(p, rgb, end - x);
                x = end - 1;
                continue;
            }
            double k = (s->along_x || s->patch || s->again) ? dy : dy * overlap(x, b.x0, b.x1);
            if (clip) k /= overlap(x, clip->x0, clip->x1);
            double bg = (1 - k * t->coverage) / 255;
            p[0] = channel(k * t->r + bg * p[0]);
            p[1] = channel(k * t->g + bg * p[1]);
            p[2] = channel(k * t->b + bg * p[2]);
        }
    }
}

static void windows(Work *w)
{
    for (int i = 0; i < w->count;) {
        Shape *s = w->shapes + i;
        Box b = s->domain;
        int j = i + 1;
        while (j < w->count && !memcmp(&b, &w->shapes[j].domain, sizeof b)) ++j;
        if (j > i + 1 && nonempty(b) &&
            (b.x0 != floor(b.x0) || b.y0 != floor(b.y0) || b.x1 != floor(b.x1) || b.y1 != floor(b.y1)))
            s->group_end = j;
        i = j;
    }
}

// No stripe should have to look at all shapes of others. Without the lists,
// which are not worth their while for a few, it does.
static void list_shapes(Work *w)
{
    int stripes = (w->im->h + STRIPE - 1) / STRIPE;
    if (w->count < 4 * stripes) return;
    w->begin = mem_zero((size_t)stripes + 2, sizeof *w->begin);
    if (!w->begin) return;
    int64_t all = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < w->count; ++i) {
            const Shape *s = w->shapes + i;
            if (s->group_end) {
                all = INT32_MAX;
                break;
            }
            if (s->y0 >= s->y1) continue;
            int last = (s->y1 - 1) / STRIPE;
            if (last >= stripes) last = stripes - 1;
            for (int j = s->y0 > 0 ? s->y0 / STRIPE : 0; j <= last; ++j) {
                if (pass) w->list[w->begin[j + 1]++] = i;
                else {
                    ++w->begin[j + 2 <= stripes ? j + 2 : 0];
                    ++all;
                }
            }
        }
        if (pass) return;
        w->begin[0] = 0;
        for (int j = 2; j <= stripes; ++j) w->begin[j] += w->begin[j - 1];
        if (all >= INT32_MAX || !(w->list = mem_new((size_t)all + 1, sizeof *w->list))) break;
    }
    mem_free(w->begin);
    w->begin = NULL;
}

// It is kept for frames of other widths, so all of it is as wide as the widest so far.
static bool room_for_row(Scratch *scratch, int width, bool pairs)
{
    if (scratch->width < width) {
        mem_free(scratch->delta);
        mem_free(scratch->kept);
        mem_free(scratch->stroke);
        mem_free(scratch->events);
        mem_free(scratch->sum);
        scratch->delta = scratch->kept = scratch->stroke = NULL;
        scratch->events = NULL;
        scratch->sum = scratch->kinds = NULL;
        scratch->width = width;
    }
    const size_t n = (size_t)scratch->width + 2;
    if (!scratch->delta) scratch->delta = mem_new(n, sizeof *scratch->delta);
    if (!scratch->kept) scratch->kept = mem_new(n, 2 * sizeof *scratch->kept);
    if (!scratch->events) scratch->events = mem_new(n / 64 + 2, sizeof *scratch->events);
    if (pairs && !scratch->stroke) scratch->stroke = mem_new(n, sizeof *scratch->stroke);
    return scratch->delta && scratch->kept && scratch->events && (!pairs || scratch->stroke);
}

// Of a line with very many dashes the edges in some rows. They are forgotten with scratch->passing.
static bool laid_rows(Shape *here, const Shape *s, Scratch *scratch, int y0, int y1)
{
    *here = (Shape){.op = s->op, .stroke = s->stroke, .laid = s->laid, .clip = {s->clip.x0, y0, s->clip.x1, y1}};
    here->clip = intersect(here->clip, s->clip);
    const Arena kept = scratch->arena;
    scratch->arena = scratch->passing;
    const bool ok = setup(here, scratch);
    scratch->passing = scratch->arena;
    scratch->arena = kept;
    return ok;
}

static bool render_band(void *arg, int index, int slot)
{
    Work *w = arg;
    Frame *im = w->im;
    int band = w->stripe0 + index;
    int begin = band * STRIPE, end = begin + STRIPE;
    if (end > im->h) end = im->h;
    int stride = im->w * 3;
    size_t offset = (size_t)begin * stride, bytes_in_band = (size_t)(end - begin) * stride;
    if (w->initial) memcpy(im->data + offset, w->initial + offset, bytes_in_band);
    else if (w->clear) memset(im->data + offset, 255, bytes_in_band);
    if (!w->count) return true;
    Scratch *scratch = w->scratch + slot;
    Cells *waiting = &scratch->waiting;
    bool cells_ready = false;
    int next = w->begin ? w->begin[band] : 0, stop = w->begin ? w->begin[band + 1] : 0;
    for (int i = 0; w->begin ? next < stop : i < w->count;) {
        if (w->begin) i = w->list[next++];
        int last = w->shapes[i].group_end;
        const Box *window = last ? &w->shapes[i].domain : NULL;
        if (!window) last = i + 1;
        if (window) {
            if (window->y0 >= end || window->y1 <= begin) {
                i = last;
                continue;
            }
            if (!scratch->saved) scratch->saved = take(&scratch->arena, (size_t)im->w + STRIPE, 6);
            if (!scratch->saved) return false;
            if (cells_ready) {
                cells_put(waiting);
                waiting->window = window;
            }
            window_edge(im, begin, end, *window, scratch->saved, false);
        }
        for (; i < last; ++i) {
            Shape *s = w->shapes + i;
            if (s->y0 >= end || s->y1 <= begin) continue;
            int y0 = s->y0 > begin ? s->y0 : begin;
            int y1 = s->y1 < end ? s->y1 : end;
            const Draw *d = s->op->draw;
            Shape here;
            if (s->laid) {
                if (!laid_rows(&here, s, scratch, y0, y1)) return false;
                s = &here;
                y0 = s->y0;
                y1 = s->y1;
                if (y0 >= y1) continue;
            }
            Byte *row = im->data + (size_t)y0 * stride;
            if (d->kind == LETTERS) {
                if (!cells_ready) {
                    if (!cells_begin(waiting, im, begin, end)) return false;
                    waiting->window = window;
                    cells_ready = true;
                }
                if (!cells_letter_bins(waiting, s->op, s->domain, &s->letters, band)) return false;
                continue;
            }
            if (s->lines) {
                if (!cells_ready) {
                    if (!cells_begin(waiting, im, begin, end)) return false;
                    waiting->window = window;
                    cells_ready = true;
                }
                const int *part = s->first ? s->first + band - s->y0 / STRIPE : NULL;
                int from = part ? part[0] : 0;
                cells_lines(waiting, s->lines + from, s->turns ? s->turns + from : NULL, part ? part[1] - from : s->n,
                            s->origin, s->clip, s->beyond, &d->ink.color, d->ink.alpha);
                continue;
            }
            if (cells_ready) cells_put(waiting);
            if (s->profile) profile_rows(s, row, stride, y0, y1, window);
            else if (s->rect && !s->starts) box_rows(s, row, stride, y0, y1, window);
            else {
                if (!room_for_row(scratch, im->w, w->pairs) || !scan_rows(s, scratch, row, stride, y0, y1, window))
                    return false;
            }
            if (s == &here) reset(&scratch->passing);
        }
        if (window) {
            if (cells_ready) {
                cells_put(waiting);
                waiting->window = NULL;
            }
            window_edge(im, begin, end, *window, scratch->saved, true);
        }
    }
    if (cells_ready) cells_put(waiting);
    return true;
}

// content.c freezes one path for B, B*, b and b*. Two independent
// operators do not share that vertex allocation.
static bool paired(const Placed *op)
{
    const Draw *a = op->draw, *b = op[1].draw;
    return a->kind == FILL && b->kind == STROKE && a->next == b && a->path.n && a->path.v == b->path.v &&
           a->path.n == b->path.n && a->clip == b->clip && !memcmp(&op->ctm, &op[1].ctm, sizeof(Matrix)) &&
           !memcmp(&op->base, &op[1].base, sizeof(Matrix)) && !memcmp(&op->bounds, &op[1].bounds, sizeof(Box));
}

bool plain_pair(const Placed *op, Placed part[2])
{
    const Draw *call = op->draw;
    if (call->kind != FORM || !is_pair(call->child) || !plain(call->ink) || call->stroke_alpha != 1) return false;
    const Matrix m = concat(op->ctm, call->child->matrix);
    const Draw *d = call->child->first;
    Box seen;
    if (!matrix_ok(m) || !rectangular_clip(op, &seen)) return false;
    for (int i = 0; i < 2; ++i, d = d->next) {
        if (!d || d->kind != (i ? STROKE : FILL) || d->clip || d->ink.mode != NORMAL || d->ink.mask || d->ink.pattern)
            return false;
        part[i] = (Placed){d, concat(m, d->ctm), m, seen};
        if (!matrix_ok(part[i].ctm)) return false;
    }
    return !d;
}

// How many of the marks to prepare together: not too many edges, and no pair
// torn apart.
static int batch(const Placed *ops, int count)
{
    int64_t edges = 0;
    for (int i = 0; i < count; ++i) {
        const Draw *d = ops[i].draw;
        Placed part[2];
        if (i && (i >= TOGETHER || edges > 1 << 20) && !paired(ops + i - 1)) return i;
        if (plain_pair(ops + i, part)) edges += part->draw->path.n + INT64_C(4) * part[1].draw->path.n;
        else edges += (int64_t)d->path.n * (d->kind == STROKE ? 4 : 1);
    }
    return count;
}

static bool paint_batch(Pool *pool, Work *w, const Placed *ops, int count)
{
    enum { GROUP = 512 };  // points
    memset(w->shapes, 0, ((size_t)count + 1) * sizeof *w->shapes);
    w->count = w->groups = 0;
    bool ok = true;
    for (int i = 0, load = GROUP; ok && i < count; ++i) {
        const Placed *op = ops + i, *stroke = NULL;
        Placed *part = op->draw->kind == FORM ? take(&w->scratch->arena, 2, sizeof *part) : NULL;
        if (part && plain_pair(op, part)) {
            op = part;
            stroke = part + 1;
        } else if (i + 1 < count && paired(op)) stroke = ops + ++i;
        const Draw *d = op->draw;
        ok = (d->kind == FILL || d->kind == STROKE || d->kind == LETTERS) && d->ink.mode == NORMAL && !d->ink.mask &&
             !d->ink.pattern && d->path.n <= MOST_EDGES;
        if (load >= GROUP) {
            w->group[w->groups++] = w->count;
            load = 0;
        }
        load += d->kind == LETTERS ? GROUP / 4 : d->path.n + GROUP / 64;
        Shape *s = w->shapes + w->count++;
        s->op = op;
        s->stroke = stroke;
        w->pairs |= stroke != NULL;
    }
    w->group[w->groups] = w->count;
    ok = ok && parallel(pool, w->groups, prepare, w);
    if (ok) {
        if (count > 1) profiles(w);
        windows(w);
        list_shapes(w);
        if (count && w->shapes[0].rect && !w->shapes[0].profile && ops->draw->ink.alpha == 1 &&
            contains(w->shapes[0].clip, (Box){0, 0, w->im->w, w->im->h}))
            w->clear = false;
        int stripes = (w->im->h + STRIPE - 1) / STRIPE;
        int s0 = 0, s1 = stripes;
        if (!w->clear && !w->initial) {
            int min_y = w->im->h, max_y = 0;
            for (int i = 0; i < w->count; ++i) {
                const Shape *s = w->shapes + i;
                if (s->y0 < s->y1) {
                    if (s->y0 < min_y) min_y = s->y0;
                    if (s->y1 > max_y) max_y = s->y1;
                }
                if (s->group_end && nonempty(s->domain)) {
                    int dy0 = (int)floor(s->domain.y0), dy1 = (int)ceil(s->domain.y1);
                    if (dy0 < min_y) min_y = dy0;
                    if (dy1 > max_y) max_y = dy1;
                }
            }
            if (min_y < 0) min_y = 0;
            if (max_y > w->im->h) max_y = w->im->h;
            if (min_y >= max_y) s0 = s1 = 0;
            else {
                s0 = min_y / STRIPE;
                s1 = (max_y + STRIPE - 1) / STRIPE;
                if (s1 > stripes) s1 = stripes;
            }
        }
        w->stripe0 = s0;
        if (s1 > s0) ok = parallel(s1 - s0 <= 1 ? NULL : pool, s1 - s0, render_band, w);
    }
    for (int i = 0; i < pool_threads(pool); ++i) {
        reset(&w->scratch[i].arena);
        reset(&w->scratch[i].passing);
        w->scratch[i].twin = NULL;
        w->scratch[i].saved = NULL;
    }
    mem_free(w->begin);
    mem_free(w->list);
    w->begin = w->list = NULL;
    w->initial = NULL;
    w->clear = false;
    return ok;
}

typedef struct {
    Byte *dst;
    const Byte *src;
    size_t bytes, chunk;
} ClearJob;

static bool clear_chunk(void *arg, int index, int slot)
{
    (void)slot;
    const ClearJob *c = arg;
    size_t off = (size_t)index * c->chunk;
    size_t len = c->bytes - off < c->chunk ? c->bytes - off : c->chunk;
    if (c->src) memcpy(c->dst + off, c->src + off, len);
    else memset(c->dst + off, 255, len);
    return true;
}

static void scratch_drop(Scratch *s)
{
    clear_path(&s->flat);
    clear_path(&s->outline);
    mem_free(s->stroke);
    mem_free(s->active);
    mem_free(s->piece);
    mem_free(s->spare);
    mem_free(s->alive);
    mem_free(s->kept);
    mem_free(s->store);
    mem_free(s->more);
    mem_free(s->sum);
    mem_free(s->delta);
    mem_free(s->events);
    mem_free(s->edge);
    mem_free(s->sides.side);
    mem_free(s->sides.end);
    mem_free(s->sides.meet);
    mem_free(s->sides.at);
    mem_free(s->line);
    mem_free(s->turn);
    mem_free(s->first);
    cells_free(&s->waiting);
    *s = (Scratch){0};
}

// Keep per-thread paint scratch across paint_over() calls on the same Pool so
// repeated small batches avoid per-call mmap/munmap and TLB shootdowns.
struct Easel {
    int threads;
    bool in_use;
    Scratch *scratch;
};

void easel_drop(Easel *p)
{
    if (!p) return;
    for (int i = 0; p->scratch && i < p->threads; ++i) scratch_drop(p->scratch + i);
    mem_free(p->scratch);
    mem_free(p);
}

static void drop_kept(void *data) { easel_drop(data); }

static Easel *easel_new(int threads)
{
    Easel *p = mem_zero(1, sizeof *p);
    if (!p) return NULL;
    p->threads = threads;
    p->scratch = mem_zero((size_t)threads, sizeof *p->scratch);
    if (p->scratch) return p;
    mem_free(p);
    return NULL;
}

static bool paint_kept(Pool *, Easel *, Frame *, const Placed *, int, bool, const Byte *);

bool paint_alone(Easel **mine, Frame *im, const Placed *ops, int count)
{
    if (!*mine) *mine = easel_new(1);
    return paint_kept(NULL, *mine, im, ops, count, false, NULL);
}

bool paint_over(Pool *pool, Frame *im, const Placed *ops, int count, bool clear, const Byte *initial)
{
    Keepsake *slot = pool_keepsake(pool, KEEP_PAINT);
    if (slot && !slot->data && count > 0) {
        slot->data = easel_new(pool_threads(pool));
        slot->drop = drop_kept;
    }
    return paint_kept(pool, slot ? slot->data : NULL, im, ops, count, clear, initial);
}

static bool paint_kept(Pool *pool, Easel *kept, Frame *im, const Placed *ops, int count, bool clear,
                       const Byte *initial)
{
    if (!count && !clear && !initial) return true;
    if (count < 0) return false;
    if (!count) {
        size_t bytes = (size_t)im->w * (size_t)im->h * 3;
        if (!bytes) return true;
        int n = pool ? pool_threads(pool) : 1;
        if (n > 8) n = 8;
        size_t min_chunk = 512u << 10;
        if ((size_t)n * min_chunk > bytes) n = (int)((bytes + min_chunk - 1) / min_chunk);
        if (n < 1) n = 1;
        size_t chunk = (bytes + (size_t)n - 1) / (size_t)n;
        ClearJob cj = {im->data, initial, bytes, chunk};
        return parallel(n > 1 ? pool : NULL, n, clear_chunk, &cj);
    }
    if (count >= 32 && rect_stack(pool, im, ops, count, clear, initial)) return true;
    int threads = pool_threads(pool);
    Work w = {.im = im, .clear = clear, .initial = initial};
    size_t most = (size_t)(count < TOGETHER ? count : TOGETHER) + 2;
    w.shapes = mem_new(most, sizeof *w.shapes);
    w.group = mem_new(most, sizeof *w.group);
    if (kept && (kept->in_use || kept->threads != threads)) kept = NULL;
    if (kept) kept->in_use = true;
    w.scratch = kept ? kept->scratch : mem_zero((size_t)threads, sizeof *w.scratch);
    bool ok = w.shapes && w.group && w.scratch;
    do {
        int n = batch(ops, count);
        ok = ok && paint_batch(pool, &w, ops, n);
        if (n) ops += n;  // no marks at all: ops may be NULL
        count -= n;
    } while (ok && count);
    if (kept) {
        // Bound retained scratch memory and discard any dirty cells on failure.
        for (int i = 0; i < threads; ++i) {
            Scratch *s = w.scratch + i;
            if (!ok || s->waiting.cells * sizeof(float) > (1u << 20) || s->waiting.points * sizeof(float) > (1u << 18))
                cells_free(&s->waiting);
            if (!ok || s->cap > 4096 || s->flat.cap > 4096 || s->outline.cap > 4096 || s->edges_room > 4096 ||
                s->sides.room > 4096 || s->lines_room > 4096 || s->turns_room > 4096 || s->rows_room > 4096 ||
                s->width > 4096 || s->cells_room > 4096)
                scratch_drop(s);
        }
        kept->in_use = false;
    } else {
        for (int i = 0; w.scratch && i < threads; ++i) scratch_drop(w.scratch + i);
        mem_free(w.scratch);
    }
    mem_free(w.group);
    mem_free(w.shapes);
    return ok;
}

bool paint(Pool *pool, Frame *im, const Placed *ops, int count, bool clear)
{ return paint_over(pool, im, ops, count, clear, NULL); }

// ---- Outlines for others -------------------------------------------------

struct Settled {
    Work work;
    Byte **rows;  // of each thread, where crowded outlines are painted white on black
    int threads, width, high;
};

void settled_drop(Settled *o)
{
    if (!o) return;
    for (int i = 0; i < o->threads; ++i) {
        if (o->work.scratch) {
            reset(&o->work.scratch[i].arena);
            reset(&o->work.scratch[i].passing);
            scratch_drop(o->work.scratch + i);
        }
        if (o->rows) mem_free(o->rows[i]);
    }
    mem_free(o->rows);
    mem_free(o->work.scratch);
    mem_free(o->work.shapes);
    mem_free(o->work.group);
    mem_free(o);
}

Settled *settled_new(Pool *pool, const Placed *ops, int count, int width)
{
    enum { GROUP = 4096 };  // points
    Settled *o = mem_zero(1, sizeof *o);
    if (!o) return NULL;
    Work *w = &o->work;
    const int threads = pool_threads(pool);
    o->width = width;
    o->threads = threads;
    o->rows = mem_zero((size_t)threads, sizeof *o->rows);
    w->shapes = mem_zero((size_t)count + 1, sizeof *w->shapes);
    w->group = mem_new((size_t)count + 1, sizeof *w->group);
    w->scratch = mem_zero((size_t)threads, sizeof *w->scratch);
    bool ok = o->rows && w->shapes && w->group && w->scratch;
    for (int i = 0, load = GROUP; ok && i < count; ++i) {
        ok = ops[i].draw->path.n <= MOST_EDGES;
        w->shapes[i].op = ops + i;
        if (load >= GROUP) {
            w->group[w->groups++] = i;
            load = 0;
        }
        load += ops[i].draw->path.n + GROUP / 64;
    }
    if (ok) w->group[w->groups] = w->count = count;
    if (ok && parallel(w->groups < 4 ? NULL : pool, w->groups, prepare, w)) return o;
    settled_drop(o);
    return NULL;
}

// An outline with so many edges in a row that the painter counts them.
static bool crowded_cover(Settled *o, const Shape *s, Scratch *scratch, int slot, int x, int y, Cover *cover)
{
    const int from = s->y0 > y - y % STRIPE ? s->y0 : y - y % STRIPE, to = s->y1 < y + cover->h ? s->y1 : y + cover->h,
              x0 = s->x0 > x ? s->x0 : x, x1 = s->x1 < x + cover->w ? s->x1 : x + cover->w;
    const size_t pitch = 3 * (size_t)o->width;
    if (from >= to || x0 >= x1) return true;
    if (!o->rows[slot] && !(o->rows[slot] = mem_new((size_t)o->width * 2 * STRIPE, 3))) return false;
    if (to - from > 2 * STRIPE || s->x1 > o->width || !room_for_row(scratch, o->width, false)) return false;
    Byte *rows = o->rows[slot];
    for (int k = from; k < to; ++k)
        memset(rows + (size_t)(k - from) * pitch + 3 * s->x0, 0, 3 * (size_t)(s->x1 - s->x0));
    Draw white = *s->op->draw;
    white.ink = (Ink){.alpha = 1, .color = {1, 1, 1}};
    Placed op = *s->op;
    op.draw = &white;
    Shape alone = *s;
    alone.op = &op;
    memset(alone.color, 255, sizeof alone.color);
    if (!scan_rows(&alone, scratch, rows, (int)pitch, from, to, NULL)) return false;
    for (int k = from > y ? from : y; k < to; ++k) {
        const Byte *p = rows + (size_t)(k - from) * pitch + 3 * (size_t)x0;
        float *share = cover->share + (size_t)(k - y) * cover->stride + (x0 - x);
        for (int i = 0; i < x1 - x0; ++i) share[i] = p[3 * i] * (1 / 255.f);
    }
    cover_rows(cover);
    return true;
}

bool settled_cover(Settled *o, int index, int slot, int x, int y, int w, int h, Cover *cover)
{
    Scratch *scratch = o->work.scratch + slot;
    const Shape *s = o->work.shapes + index;
    Shape here;
    if (!cover_begin(cover, w, h)) return false;
    if (s->y0 >= y + h || s->y1 <= y || s->x0 >= x + w || s->x1 <= x) return true;
    if (s->laid) {
        if (!laid_rows(&here, s, scratch, y, y + h)) return false;
        s = &here;
    }
    bool ok = true;
    if (s->lines) {
        const int first = s->y0 / STRIPE, a = y > s->y0 ? y / STRIPE - first : 0,
                  b = (y + h < s->y1 ? y + h - 1 : s->y1 - 1) / STRIPE - first;
        const int from = s->first ? s->first[a] : 0, to = s->first ? s->first[b + 1] : s->n;
        cover_lines(cover, s->lines + from, s->turns ? s->turns + from : NULL, to - from, s->origin, s->clip,
                    s->beyond || x > s->x0 || x + w < s->x1, x, y);
    } else if (s->rect && !s->starts) cover_box(cover, s->clip, x, y);
    else if (s->edges) ok = crowded_cover(o, s, scratch, slot, x, y, cover);
    if (s == &here) reset(&scratch->passing);
    return ok;
}
