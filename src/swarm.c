// SPDX-License-Identifier: AGPL-3.0-or-later
#include "swarm.h"
#include <string.h>

enum {
    SIDE = 16,  // pixels of a tile
    PIXELS = SIDE * SIDE,
    GRID = 16,  // samples in a line of a pixel, and lines
    SAMPLES = GRID * GRID,
    LEVELS = 256,    // of opacity
    PHASED = 65,     // pixels, see phase
    CORNERS = 4096  // of a figure
};
// What lies in a tile is a list of figures in 32-bit words, to be read from its end: the numbers of
// the shape, the pixels to which it is cut, the opening that it is behind, its opacity and the
// screen it is seen through, its colour, and last the head with its size.
typedef enum {
    DOT,      // centre and radius
    BOX,      // x0 y0 x1 y1
    CAPSULE,  // a line with round ends: both, and the radius
    CONVEX,   // corners
    RINGS     // corners, where each ring ends, and how many there are
} Figure;
enum { KIND = 7, CUT = 8, SHEER = 16, SEVERAL = 32, EVEN = 64, BEHIND = 128 };
typedef union {
    uint32_t u;
    float f;
} Cell;

// What a clip leaves open that is no upright box. Its corners follow, and where each ring ends.
typedef struct {
    uint32_t around;  // 1 more than where the one lies that is seen first, or 0
    uint32_t key[2];  // equal for equal ones with equal ones around them
    int32_t depth, points, rings, even;
} Opening;
enum { OPENING = sizeof(Opening) / sizeof(Cell) };
static Opening opening_at(const Cell *list, uint32_t at)
{
    Opening o;
    memcpy(&o, list + at - 1, sizeof o);
    return o;
}

struct Sorted {
    Sorted *before;
    size_t bytes, room;
    Cell *cell, *opening;
    uint32_t from[];  // where the figures of each tile begin, and end
};

typedef struct {
    int from, to;  // its points
    double area;   // twice, more than 0 if it turns from x to y
    double swell;  // and what its curves add to that of their chords
    Box box;
    bool convex, upright;
} Part;
typedef struct {
    Cell *cell;  // figures in their order, each behind the tiles that it touches and its size
    size_t n, cap;
    uint32_t *count;  // of cells for each tile
    Vertex *point;    // LINE at a corner, CURVE within a curve
    int points, room;
    Part *part;
    int parts, space;
    Cell *opening;
    size_t openings, open_room;
} Bench;

typedef float F4 __attribute__((vector_size(16)));
typedef float F8 __attribute__((vector_size(32), aligned(16)));
typedef int32_t I8 __attribute__((vector_size(32), aligned(16)));
typedef int16_t S16 __attribute__((vector_size(32), aligned(16)));
typedef uint16_t H16 __attribute__((vector_size(32), aligned(16)));
// A side of a convex shape: where it is at the top of the tile, and how far it moves in a pixel
typedef struct {
    float x, slope;
    bool right;
} Edge;
// How often outlines go round the samples of some pixels, those that go up and those that go down apart.
// Of such numbers each digit has a mask. There are enough for all corners of a clip, see open_rings().
enum { DIGITS = 16 };
typedef enum { OUTSIDE, INSIDE, MIXED } Place;
typedef struct {
    Place place;         // of all of them. They are only counted one by one if it is not the same
    int pixels, digits;  // that are in use
    H16 way[DIGITS][2][PIXELS];
} Turns;
// What is seen of a tile through an opening
typedef struct {
    uint64_t key;
    bool none, all;
    H16 open[PIXELS];
} Sight;
enum { SIGHTS = 4 };
typedef struct {
    H16 open[PIXELS];       // the samples that nothing covers so far, 16 lines of 16
    F4 ink[PIXELS];         // colours by the samples that they take, and the number of these
    uint16_t left[PIXELS];  // open samples
    uint32_t free[SIDE];    // the pixels of each row that are not full
    int unfilled;           // and all of them
    float debt;             // see closed_part
    uint32_t veils, mark;   // so many marks with a screen, and what tells the last one of them from its neighbours
    Edge edge[CORNERS];     // of the figure at hand
    Turns turns;
    Sight sight[SIGHTS], part;  // the last ones, and one of some pixels only
    int sights, asked;
    uint64_t missed;  // the last one that was not there, and how often it was asked for
} Canvas;

typedef struct {
    Canvas *canvas;
    Bench bench;
} Seat;
struct Swarm {
    int w, h, across, tiles, threads;
    Matrix page;
    Press *press;
    Sorted *last, *spare;  // the figures that wait to be painted, and memory for others
    size_t waiting;
    Dust *dust;
    Seat *seat;
    // Where a sample lies in its line differs from line to line, so that upright edges are exact on
    // the whole.
    F8 phase[2];
    uint16_t screen[LEVELS + 1][2 * GRID];  // that many of the samples, evenly spread, and once more
};

// ---- Placing ----
enum {
    MOST_OF_ONE = 1 << 20,  // cells of a figure in all its tiles
    LONG_SIZE = 65000,      // what the head can tell
    FAR = 100000            // pixels
};
typedef struct {
    const double *v;  // n lengths, or none, times the unit
    int n;
    double unit, phase, period;
} Dashing;
// A look as the painter wants it
typedef struct {
    Matrix m;
    double scale;
    bool round;  // a round pen stays round in the picture
    Pen pen;
    Dashing dash;
    int clip[4];
    uint32_t behind;              // the opening through which marks are seen, or 0
    uint32_t color[2], alpha[2];  // of fills and of lines
    int space[2];
    ColorModel *model[2];
    unsigned odd[2];
} Now;
typedef struct {
    Swarm *s;
    Bench *b;
    Now g, saved[2 * ROLL_DEPTH];
    int depth;
    const Clip *seen;  // the last ones that were made an opening, and what that came to
    int seen_clip[4];
    uint32_t seen_behind;
    bool knockout;
    bool apart;  // see Nib: of the path at hand if it stands in several rolls
    size_t cells, tried, once, most;
    uint32_t marks;
    Placing how;
} Placer;

static bool fail(Placer *p, Placing how)
{
    p->how = how;
    return false;
}

static inline double less(double a, double b) { return a < b ? a : b; }
static inline double more(double a, double b) { return a > b ? a : b; }

static inline uint32_t packed(Color c)
{ return channel(c.r) | (uint32_t)channel(c.g) << 8 | (uint32_t)channel(c.b) << 16; }

static void turned(Now *g, Matrix m)
{
    g->m = m;
    g->scale = longest(m);
    const double x = m.a * m.a + m.b * m.b, y = m.c * m.c + m.d * m.d, most = 1e-4 * g->scale * g->scale;
    g->round = fabs(x - y) <= most && fabs(m.a * m.c + m.b * m.d) <= most;
}

static Dashing dashing(const Dash *d)
{ return d ? (Dashing){d->lengths, d->n, 1, d->phase, d->period} : (Dashing){0}; }

static inline uint32_t sixteen_bits(double alpha) { return (uint32_t)(65535 * alpha + .5); }

static Now looked_at(const Swarm *s, const Look *l)
{
    Now g = {.pen = l->pen,
             .dash = dashing(l->pen.dash),
             .clip = {(int)fmax(0, l->clip.x0), (int)fmax(0, l->clip.y0), (int)fmax(0, fmin(s->w, l->clip.x1)),
                      (int)fmax(0, fmin(s->h, l->clip.y1))}};
    turned(&g, l->m);
    for (int i = 0; i < 2; ++i) {
        g.color[i] = packed(l->color[i]);
        g.alpha[i] = sixteen_bits(l->alpha[i]);
        g.space[i] = l->space[i];
        g.model[i] = l->model[i];
        g.odd[i] = l->odd[i];
    }
    return g;
}

// Room for the numbers of a figure at the end of the list. Then put() makes one of them.
static Cell *cells_for(Placer *p, int n)
{
    Bench *b = p->b;
    if (b->cap - b->n < (size_t)n + 8) {
        size_t cap = b->cap ? 2 * b->cap : 1 << 14;
        while (cap - b->n < (size_t)n + 8) cap *= 2;
        Cell *more = mem_resize(b->cell, cap, sizeof *more);
        if (!more) {
            p->how = NO_MEMORY;
            return NULL;
        }
        b->cell = more;
        b->cap = cap;
    }
    return b->cell + b->n + 2;
}

static bool put(Placer *p, unsigned head, int n, Box b, int line)
{
    const int *c = p->g.clip;
    const double x0 = c[0], y0 = c[1], x1 = c[2], y1 = c[3];
    if (!(b.x1 > x0 && b.y1 > y0 && b.x0 < x1 && b.y0 < y1 && x0 < x1 && y0 < y1)) return true;
    Bench *bench = p->b;
    Cell *w = bench->cell + bench->n, *e = w + 2 + n;
    if ((b.x0 < x0) | (b.y0 < y0) | (b.x1 > x1) | (b.y1 > y1)) {
        head |= CUT;
        (e++)->u = (uint32_t)c[0] | (uint32_t)c[1] << 16;
        (e++)->u = (uint32_t)c[2] | (uint32_t)c[3] << 16;
        b = (Box){more(b.x0, x0), more(b.y0, y0), less(b.x1, x1 - 1), less(b.y1, y1 - 1)};
    }
    if (p->g.behind) {
        head |= BEHIND;
        (e++)->u = p->g.behind;
    }
    if (p->g.alpha[line] < 65535) {
        head |= SHEER;
        (e++)->u = p->g.alpha[line] | p->marks * 40503u << 16;
    }
    (e++)->u = p->g.color[line];
    const uint32_t size = (uint32_t)(e - w) - 1;
    (e++)->u = head | size << 16;
    // Where one ends exactly at the page there is no tile behind it.
    const unsigned left = (unsigned)b.x0 / SIDE, right = (unsigned)less(b.x1, x1 - 1) / SIDE;
    const unsigned top = (unsigned)b.y0 / SIDE, bottom = (unsigned)less(b.y1, y1 - 1) / SIDE;
    const size_t all = (size_t)(right - left + 1) * (bottom - top + 1) * size;
    p->tried += all;
    p->once += 2 + size;
    if (all > MOST_OF_ONE || size > LONG_SIZE) return fail(p, STRANGE);
    if ((p->cells += all) > p->most) return fail(p, TOO_MUCH);
    w[0].u = left | top << 8 | right << 16 | bottom << 24;
    w[1].u = size;
    bench->n += 2 + size;
    for (unsigned y = top; y <= bottom; ++y)
        for (unsigned x = left; x <= right; ++x) bench->count[y * (unsigned)p->s->across + x] += size;
    return true;
}

// Forget the figures from here on: they belong to a mark that could not be placed in full.
static void take_back(Placer *p, size_t from)
{
    Bench *b = p->b;
    if (from == b->n) return;
    for (const Cell *w = b->cell + from, *end = b->cell + b->n; w < end; w += 2 + w[1].u)
        for (unsigned y = w->u >> 8 & 255; y <= w->u >> 24; ++y)
            for (unsigned x = w->u & 255; x <= (w->u >> 16 & 255); ++x) {
                b->count[y * (unsigned)p->s->across + x] -= w[1].u;
                p->cells -= w[1].u;
            }
    b->n = from;
}

// ---- Outlines ----
static bool points_for(Placer *p, int more)
{
    Bench *b = p->b;
    if (b->room - b->points >= more) return true;
    if (more > 1 << 26 || b->points > 1 << 26) return fail(p, STRANGE);
    int room = b->room ? 2 * b->room : 1024;
    while (room - b->points < more) room *= 2;
    Vertex *v = mem_resize(b->point, (size_t)room, sizeof *v);
    if (!v) return fail(p, NO_MEMORY);
    b->point = v;
    b->room = room;
    return true;
}

static inline double cross(Point a, Point b) { return a.x * b.y - a.y * b.x; }
static inline Point apart(Point a, Point b) { return (Point){a.x - b.x, a.y - b.y}; }
static inline double reach(double x, double y) { return sqrt(x * x + y * y); }

// Among the points of a line: no point, but the way that a curve takes here where it begins, or ends.
static const Verb DEPARTS = CONTROL, ARRIVES = CLOSE;

// The way to the first of three places that is not right here
static Vertex direction(Point a, Point b, Point c, double scale, Verb verb)
{
    const Point *v[3] = {&a, &b, &c};
    for (int i = 0; i < 3; ++i) {
        const double far = reach(v[i]->x, v[i]->y);
        if (far * scale > 1e-3) return (Vertex){{v[i]->x / far, v[i]->y / far}, verb};
    }
    return (Vertex){{0, 0}, verb};
}

// The points of a ring, with chords for its curves. Adds to `swell` twice the area that lies between
// these and the curves, or else notes the ways at their ends.
static bool outline(Placer *p, const Word *w, Matrix m, double scale, double *swell)
{
    Bench *b = p->b;
    const int n = w->n;
    if (!points_for(p, n)) return false;
    for (int i = 0; i < n; ++i) {
        const Word *q = w + 1 + 2 * i;
        Point e = map(m, q[0].v, q[1].v);
        if (ring_bends(w, i)) {
            const Vertex *last_one = b->point + b->points - 1;
            const Point s = last_one[last_one->verb == ARRIVES ? -1 : 0].p, c = e, d = map(m, q[2].v, q[3].v);
            e = map(m, q[4].v, q[5].v);
            const int parts = curve_chords(scale, s, c, d, e);
            if (!points_for(p, n - i + parts + 2)) return false;
            const Point c1 = apart(c, s), c2 = apart(d, s), c3 = apart(e, s);
            if (!swell) b->point[b->points++] = direction(c1, c2, c3, scale, DEPARTS);
            Point last = {0, 0};  // from the start of the curve
            for (int j = 1; j < parts; ++j) {
                const Point o = curve_way(s, c, d, e, (double)j / parts);
                if (swell) *swell -= cross(last, o);
                last = o;
                b->point[b->points++] = (Vertex){{s.x + o.x, s.y + o.y}, CURVE};
            }
            b->point[b->points++] = (Vertex){e, LINE};
            // The area between a cubic and the lines to its ends, by Green's theorem
            if (swell) *swell += .3 * (cross(c1, c2) + cross(c1, c3) + 2 * cross(c2, c3)) - cross(last, c3);
            else b->point[b->points++] = direction(apart(e, d), apart(e, c), c3, scale, ARRIVES);
            i += 2;
        } else b->point[b->points++] = (Vertex){e, LINE};
    }
    return true;
}

// Look at one ring: how it turns, its area, and whether it is convex. Points that repeat go.
static void measure(Bench *b, Part *t)
{
    Vertex *v = b->point + t->from;
    int n = 0;
    for (int i = 0, all = t->to - t->from; i < all; ++i)
        if (!n || v[i].p.x != v[n - 1].p.x || v[i].p.y != v[n - 1].p.y) v[n++] = v[i];
    while (n > 1 && v[n - 1].p.x == v[0].p.x && v[n - 1].p.y == v[0].p.y) --n;
    t->to = t->from + n;
    t->box = path_hull((Path){v, n});
    t->area = 0;
    t->convex = t->upright = false;
    if (n < 3) return;
    const double slack = 1e-7;
    bool left = false, right = false, down = false;
    int ways = 0;
    for (int i = 0; i < n; ++i)
        if (v[i].p.y != v[(i + 1) % n].p.y) down = v[i].p.y < v[(i + 1) % n].p.y;
    Point a = apart(v[0].p, v[n - 1].p);
    for (int i = 0; i < n; ++i) {
        const Point o = v[i].p, next = v[i + 1 < n ? i + 1 : 0].p, e = apart(next, o);
        const double turn = cross(a, e);
        left |= turn > slack;
        right |= turn < -slack;
        if (e.y != 0 && (e.y > 0) != down) {
            down = e.y > 0;
            ++ways;
        }
        t->area += cross(apart(o, v[0].p), apart(next, v[0].p));
        a = e;
    }
    t->convex = !(left && right) && ways <= 2;
    const Point c = v[0].p, d = v[1].p, e = v[2].p, f = v[3 % n].p;
    t->upright = n == 4 && ((c.x == d.x && d.y == e.y && e.x == f.x && f.y == c.y) ||
                            (c.y == d.y && d.x == e.x && e.y == f.y && f.x == c.x));
}

// Chords take less than the curves of a small mark. By how much its corners have to move outward
// so that it has the area of the curves, or a line along them their length, which grows as the
// square root of the way across.
static double growth(const Part *t, bool length, double scale)
{
    if (t->swell == 0 || t->area == 0) return 1;
    double grow = sqrt(fabs(1 + t->swell / t->area));
    if (length) grow = sqrt(grow);
    return fabs(grow - 1) * scale * fmax(t->box.x1 - t->box.x0, t->box.y1 - t->box.y0) < .1 ? grow : 1;
}

static inline Point grown(Point p, const Part *t, double by)
{
    const Point c = {.5 * (t->box.x0 + t->box.x1), .5 * (t->box.y0 + t->box.y1)};
    return (Point){c.x + by * (p.x - c.x), c.y + by * (p.y - c.y)};
}

// Whether a curved outline is as good as a circle, which is told by three numbers.
static bool circle(const Vertex *v, int n, const Part *t, double area, Point *middle, double *radius)
{
    if (n < 8) return false;
    const Point c = {.5 * (t->box.x0 + t->box.x1), .5 * (t->box.y0 + t->box.y1)};
    const double r = sqrt(.5 * area * (1 / 3.14159265358979323846));
    for (int i = 0; i < n; ++i) {
        const Point q = v[i].p, next = v[i + 1 < n ? i + 1 : 0].p;
        if (!(fabs(reach(q.x - c.x, q.y - c.y) - r) <= .01 + .003 * r) || reach(next.x - q.x, next.y - q.y) > .85 * r)
            return false;
    }
    *middle = c;
    *radius = r;
    return true;
}

static bool put_part(Placer *p, const Part *t, unsigned flags)
{
    const Vertex *v = p->b->point + t->from;
    const int n = t->to - t->from;
    if (n < 3) return true;
    if (n > CORNERS) return fail(p, STRANGE);
    if (!(fmax(fabs(t->box.x0), fabs(t->box.x1)) < FAR && fmax(fabs(t->box.y0), fabs(t->box.y1)) < FAR))
        return fail(p, STRANGE);
    Cell *w = cells_for(p, 2 * n + 2);
    if (!w) return false;
    if (t->upright) {
        w[0].f = (float)t->box.x0;
        w[1].f = (float)t->box.y0;
        w[2].f = (float)t->box.x1;
        w[3].f = (float)t->box.y1;
        return put(p, BOX | flags, 4, t->box, 0);
    }
    double grow = 1;
    if (t->convex && t->swell != 0 && t->area != 0) {
        Point c;
        double r;
        if (circle(v, n, t, fabs(t->area + t->swell), &c, &r)) {
            w[0].f = (float)c.x;
            w[1].f = (float)c.y;
            w[2].f = (float)r;
            return put(p, DOT | flags, 3, (Box){c.x - r, c.y - r, c.x + r, c.y + r}, 0);
        }
        grow = growth(t, false, 1);
    }
    Box b = t->box;
    if (grow != 1) {
        const Point lo = grown((Point){b.x0, b.y0}, t, grow), hi = grown((Point){b.x1, b.y1}, t, grow);
        b = (Box){lo.x, lo.y, hi.x, hi.y};
    }
    for (int i = 0; i < n; ++i) {
        const Point q = grow == 1 ? v[i].p : grown(v[i].p, t, grow);
        w[2 * i].f = (float)q.x;
        w[2 * i + 1].f = (float)q.y;
    }
    if (t->convex) return put(p, CONVEX | flags, 2 * n, b, 0);
    w[2 * n].u = (uint32_t)n;
    w[2 * n + 1].u = 1;
    return put(p, RINGS | flags, 2 * n + 2, b, 0);
}

static int by_left(const void *a, const void *b)
{
    const Part *x = a, *y = b;
    return (x->box.x0 > y->box.x0) - (x->box.x0 < y->box.x0);
}

// Whether no two rings of a path touch each other
static bool disjoint(Part *v, int n)
{
    qsort(v, (size_t)n, sizeof *v, by_left);
    long left = 64L * n;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n && v[j].box.x0 < v[i].box.x1; ++j)
            if (!--left || (v[j].box.y0 < v[i].box.y1 && v[i].box.y0 < v[j].box.y1)) return false;
    return true;
}

// A ring that crosses itself can go round a place the other way than its area tells.
static bool simple(const Vertex *v, int n)
{
    if (n > 64) return false;
    for (int i = 0; i < n; ++i)
        for (int j = i + 2; j < n; ++j) {
            if (!i && j == n - 1) continue;
            const Point a = v[i].p, b = v[i + 1].p, c = v[j].p, d = v[(j + 1) % n].p, e = apart(b, a), f = apart(d, c);
            if ((cross(e, apart(c, a)) > 0) != (cross(e, apart(d, a)) > 0) &&
                (cross(f, apart(a, c)) > 0) != (cross(f, apart(b, c)) > 0))
                return false;
        }
    return true;
}

// Rings of which one can undo another are one figure.
static bool put_rings(Placer *p, bool even)
{
    const Bench *b = p->b;
    const int points = b->points, rings = b->parts;
    if (points > CORNERS) return fail(p, STRANGE);
    Cell *w = cells_for(p, 2 * points + rings + 1);
    if (!w) return false;
    Box all = b->part[0].box;
    int n = 0;
    for (int k = 0; k < rings; ++k) {
        const Part *t = b->part + k;
        for (int i = t->from; i < t->to; ++i, ++n) {
            w[2 * n].f = (float)b->point[i].p.x;
            w[2 * n + 1].f = (float)b->point[i].p.y;
        }
        all = hull(all, t->box);
    }
    if (!(fmax(fabs(all.x0), fabs(all.x1)) < FAR && fmax(fabs(all.y0), fabs(all.y1)) < FAR)) return fail(p, STRANGE);
    Cell *ends = w + 2 * n;
    for (int k = 0, sum = 0; k < rings; ++k) ends[k].u = (uint32_t)(sum += b->part[k].to - b->part[k].from);
    ends[rings].u = (uint32_t)rings;
    return put(p, RINGS | (even ? EVEN : 0), 2 * n + rings + 1, all, 0);
}

// The most usual marks have one ring with a few corners and turn only one way. 1 for one that is
// placed, 0 for any other, -1 after a failure.
static int polygon(Placer *p, const Word *w, unsigned flags)
{
    enum { FEW = 8 };
    const Matrix m = p->g.m;
    double x[FEW], y[FEW];
    int n = 4;
    if (w->kind == RECT) {
        if (!axial(m)) return 0;
        const Point a = map(m, w[1].v, w[2].v), c = map(m, w[1].v + w[3].v, w[2].v + w[4].v);
        x[0] = x[1] = a.x;
        y[1] = y[2] = c.y;
        x[2] = x[3] = c.x;
        y[3] = y[0] = a.y;
    } else {
        n = w->n;
        if (n < 3 || n > FEW || w->flag & BENT) return 0;
        for (int i = 0; i < n; ++i) {
            const Point q = map(m, w[1 + 2 * i].v, w[2 + 2 * i].v);
            x[i] = q.x;
            y[i] = q.y;
        }
        if (n > 3 && x[n - 1] == x[0] && y[n - 1] == y[0]) --n;
    }
    Box b = {x[0], y[0], x[0], y[0]};
    for (int i = 1; i < n; ++i) b = (Box){less(b.x0, x[i]), less(b.y0, y[i]), more(b.x1, x[i]), more(b.y1, y[i])};
    if (!(b.x0 > -FAR && b.y0 > -FAR && b.x1 < FAR && b.y1 < FAR)) return 0;
    Cell *q = cells_for(p, 2 * FEW);
    if (!q) return -1;
    if (n == 4 && ((x[0] == x[1] && y[1] == y[2] && x[2] == x[3] && y[3] == y[0]) ||
                   (y[0] == y[1] && x[1] == x[2] && y[2] == y[3] && x[3] == x[0]))) {
        q[0].f = (float)b.x0;
        q[1].f = (float)b.y0;
        q[2].f = (float)b.x1;
        q[3].f = (float)b.y1;
        return put(p, BOX | flags, 4, b, 0) ? 1 : -1;
    }
    double ex = x[0] - x[n - 1], ey = y[0] - y[n - 1];
    unsigned turns = 0, ways = 0;
    bool still = false;
    for (int i = 0; i < n; ++i) {
        const int j = i + 1 < n ? i + 1 : 0;
        const double fx = x[j] - x[i], fy = y[j] - y[i], turn = ex * fy - ey * fx;
        turns |= (turn > 1e-7) | (unsigned)(turn < -1e-7) << 1;
        ways += (ey < 0) != (fy < 0);
        still |= fx == 0 && fy == 0;
        ex = fx;
        ey = fy;
        q[2 * i].f = (float)x[i];
        q[2 * i + 1].f = (float)y[i];
    }
    if (still || turns == 3 || ways > 2) return 0;
    return put(p, CONVEX | flags, 2 * n, b, 0) ? 1 : -1;
}

// Begin another ring, and finish it. One without an area is left out.
static Part *begin_part(Placer *p)
{
    Bench *b = p->b;
    if (b->parts == b->space) {
        const int space = b->space ? 2 * b->space : 64;
        Part *more = mem_resize(b->part, (size_t)space, sizeof *more);
        if (!more) {
            p->how = NO_MEMORY;
            return NULL;
        }
        b->part = more;
        b->space = space;
    }
    b->part[b->parts] = (Part){.from = b->points};
    return b->part + b->parts;
}
static void end_part(Bench *b)
{
    Part *t = b->part + b->parts;
    t->to = b->points;
    measure(b, t);
    b->points = t->to - t->from < 3 ? t->from : t->to;
    b->parts += t->to - t->from >= 3;
}

static bool box_points(Placer *p, double x, double y, double wide, double tall)
{
    Bench *b = p->b;
    if (!points_for(p, 4)) return false;
    for (int i = 0; i < 4; ++i)
        b->point[b->points++] = (Vertex){map(p->g.m, i == 1 || i == 2 ? x + wide : x, i > 1 ? y + tall : y), LINE};
    return true;
}

static bool rings(Placer *p, const Word *w, const Word *end)
{
    Bench *b = p->b;
    b->points = b->parts = 0;
    for (; w < end; w = roll_next(w)) {
        if (w->kind != RING && w->kind != RECT) continue;
        Part *t = begin_part(p);
        if (!t || !(w->kind == RECT ? box_points(p, w[1].v, w[2].v, w[3].v, w[4].v)
                                    : outline(p, w, p->g.m, 1, &t->swell)))
            return false;
        end_part(b);
    }
    return true;
}

static bool fill(Placer *p, const Word *w, const Word *end, bool even)
{
    Bench *b = p->b;
    if (!p->g.alpha[0]) return true;
    if (roll_next(w) == end) {
        const int done = polygon(p, w, even ? EVEN : 0);
        if (done) return done > 0;
    }
    if (!rings(p, w, end)) return false;
    if (!b->parts) return true;
    bool alone = !even;
    for (int i = 0; i < b->parts && b->parts > 1 && alone; ++i) {
        const Part *t = b->part + i;
        alone = (t->area > 0) == (b->part->area > 0) && (t->convex || simple(b->point + t->from, t->to - t->from));
    }
    if (b->parts > 1 && !alone && !disjoint(b->part, b->parts)) return put_rings(p, even);
    const unsigned flags = (even ? EVEN : 0) | (b->parts > 1 ? SEVERAL : 0);
    for (int i = 0; i < b->parts; ++i)
        if (!put_part(p, b->part + i, flags)) return false;
    return true;
}

// ---- Lines ----
typedef struct {
    Matrix m;     // from the space of the pen to pixels
    double limit; // contrast limit for a stroke with room around it
    double half;  // of its width there
    double r;     // and in pixels, if it is round in the picture
    Pen pen;
    Dashing dash;
    bool round;
    bool apart;  // its lines are to be seen one by one, as in fine_lines()
    int veils;   // 1 if what crosses hides more, although it is of the same line
    unsigned flags;
} Nib;

static inline double seen_width(const Nib *nib, double scale, double length)
{ return nib->apart ? trace_width(nib->pen.width, scale, length, nib->limit) : nib->pen.width; }

// The lines of a path that stands here in full
static Linework lines_here(const Word *w, const Word *end)
{
    Linework l = NO_LINES;
    for (; w < end; w = roll_next(w)) {
        if (w->kind == RECT) {
            const double x = w[1].v, y = w[2].v, right = x + w[3].v, top = y + w[4].v;
            const Point v[4] = {{x, y}, {right, y}, {right, top}, {x, top}};
            for (int i = 0; i < 4; ++i) add_line(&l, v[i], v[(i + 1) & 3]);
        } else if (w->kind == RING) {
            for (int i = 1; i < w->n; ++i)
                add_line(&l, (Point){w[2 * i - 1].v, w[2 * i].v}, (Point){w[2 * i + 1].v, w[2 * i + 2].v});
            if (w->flag & SHUT) add_line(&l, (Point){w[2 * w->n - 1].v, w[2 * w->n].v}, (Point){w[1].v, w[2].v});
        }
    }
    return l;
}

static inline Point along(Point a, Point way, double t) { return (Point){a.x + t * way.x, a.y + t * way.y}; }
// A distance in the space of the pen as one in pixels
static inline Point carried(Matrix m, double x, double y) { return (Point){m.a * x + m.c * y, m.b * x + m.d * y}; }

static bool put_corners(Placer *p, const Point *v, int n, unsigned flags)
{
    Cell *w = cells_for(p, 2 * n);
    if (!w) return false;
    Box b = {v->x, v->y, v->x, v->y};
    for (int i = 0; i < n; ++i) {
        w[2 * i].f = (float)v[i].x;
        w[2 * i + 1].f = (float)v[i].y;
        b = hull(b, (Box){v[i].x, v[i].y, v[i].x, v[i].y});
    }
    return put(p, CONVEX | flags, 2 * n, b, 1);
}

static bool disc(Placer *p, const Nib *nib, Point middle)
{
    enum { SIDES = 24 };
    const Point c = map(nib->m, middle.x, middle.y);
    if (!(fabs(c.x) < 1e9 && fabs(c.y) < 1e9)) return fail(p, STRANGE);
    if (nib->round) {
        Cell *w = cells_for(p, 3);
        if (!w) return false;
        w[0].f = (float)c.x;
        w[1].f = (float)c.y;
        w[2].f = (float)nib->r;
        return put(p, DOT | nib->flags, 3, (Box){c.x - nib->r, c.y - nib->r, c.x + nib->r, c.y + nib->r}, 1);
    }
    Point v[SIDES];
    // Corners a little outside, so that it has the area of the ellipse
    const double angle = 2 * 3.14159265358979323846 / SIDES, r = nib->half * sqrt(angle / sin(angle));
    for (int i = 0; i < SIDES; ++i) {
        const Point e = carried(nib->m, r * cos(i * angle), r * sin(i * angle));
        v[i] = (Point){c.x + e.x, c.y + e.y};
    }
    return put_corners(p, v, SIDES, nib->flags);
}

// Which part of a line can be seen, with something around it that wide.
static bool in_sight(const Placer *p, Point a, Point way, double around, double *from, double *to)
{
    const double low[2] = {p->g.clip[0] - around - a.x, p->g.clip[1] - around - a.y},
                 high[2] = {p->g.clip[2] + around - a.x, p->g.clip[3] + around - a.y}, step[2] = {way.x, way.y};
    for (int i = 0; i < 2; ++i) {
        if (step[i] == 0) {
            if (low[i] > 0 || high[i] < 0) return false;
            continue;
        }
        const double s = low[i] / step[i], t = high[i] / step[i];
        *from = fmax(*from, fmin(s, t));
        *to = fmin(*to, fmax(s, t));
    }
    return *from < *to;
}

// A straight piece without its joins, u is its direction. It goes on at the ends by so much.
static bool bar(Placer *p, const Nib *nib, Point a, Point b, Point u, double before, double beyond)
{
    enum { LENGTH = 24 };
    const Point side = carried(nib->m, -u.y * nib->half, u.x * nib->half);
    a = along(a, u, -before);
    b = along(b, u, beyond);
    a = map(nib->m, a.x, a.y);
    b = map(nib->m, b.x, b.y);
    if (!(fabs(a.x) < 1e9 && fabs(a.y) < 1e9 && fabs(b.x) < 1e9 && fabs(b.y) < 1e9)) return fail(p, STRANGE);
    const Point way = apart(b, a);
    double from = 0, to = 1;
    const double most = fmax(fabs(way.x), fabs(way.y));
    if (most > SIDE && !in_sight(p, a, way, fabs(side.x) + fabs(side.y) + 1, &from, &to)) return true;
    // Long ones that lie across many tiles go in pieces.
    const double least = fmin(fabs(way.x), fabs(way.y)) * (to - from);
    const int pieces = least > SIDE ? (int)ceil(most * (to - from) / LENGTH) : 1;
    const size_t once = p->once;
    for (int i = 0; i < pieces; ++i) {
        const Point s = along(a, way, from + (to - from) * i / pieces),
                    e = along(a, way, from + (to - from) * (i + 1) / pieces);
        const Point v[4] = {{s.x + side.x, s.y + side.y}, {e.x + side.x, e.y + side.y},
                            {e.x - side.x, e.y - side.y}, {s.x - side.x, s.y - side.y}};
        if (!put_corners(p, v, 4, nib->flags)) return false;
    }
    p->once = once + (p->once - once) / (size_t)pieces;
    return true;
}

// What the join of two pieces adds to them. Within a curve the pen goes round the corner of two
// chords; where a miter is as good as that it costs less.
static bool wedge(Placer *p, const Nib *nib, Point c, Point u, Point v, bool curved)
{
    const double turn = cross(u, v), same = u.x * v.x + u.y * v.y;
    const double pixels = nib->half * p->g.scale;
    if (fabs(turn) * pixels * pixels < 1e-4 && same > 0) return true;
    if (curved ? !(pixels * (sqrt(2 / (1 + same)) - 1) < .1) : nib->pen.join == 1) return disc(p, nib, c);
    const double r = turn > 0 ? -nib->half : nib->half;
    const Point a = {-u.y * r, u.x * r}, b = {-v.y * r, v.x * r};
    Point q[4] = {c, {c.x + a.x, c.y + a.y}, {c.x + b.x, c.y + b.y}};
    int n = 3;
    // The miter is 1/cos of half the turn as long as the line is wide.
    const double most = nib->pen.miter * nib->pen.miter;
    if (same > -1 + 1e-9 && (curved || (!nib->pen.join && 2 <= (1 + same) * most))) {
        q[3] = q[2];
        q[2] = (Point){c.x + (a.x + b.x) / (1 + same), c.y + (a.y + b.y) / (1 + same)};
        n = 4;
    }
    for (int i = 0; i < n; ++i) q[i] = map(nib->m, q[i].x, q[i].y);
    if (!(fabs(q[0].x) < FAR && fabs(q[0].y) < FAR)) return true;
    return put_corners(p, q, n, nib->flags);
}

static bool capsule(Placer *p, const Nib *nib, Point a, Point b)
{
    a = map(nib->m, a.x, a.y);
    b = map(nib->m, b.x, b.y);
    Cell *w = cells_for(p, 5);
    if (!w) return false;
    w[0].f = (float)a.x;
    w[1].f = (float)a.y;
    w[2].f = (float)b.x;
    w[3].f = (float)b.y;
    w[4].f = (float)nib->r;
    const Box all = {less(a.x, b.x) - nib->r, less(a.y, b.y) - nib->r,
                     more(a.x, b.x) + nib->r, more(a.y, b.y) + nib->r};
    return put(p, CAPSULE | nib->flags, 5, all, 1);
}

// Whether a line of one piece and its round ends are a capsule
static bool short_line(const Placer *p, const Nib *nib, Point a, Point b)
{ return nib->round && nib->pen.cap == 1 && reach(b.x - a.x, b.y - a.y) * p->g.scale < SIDE; }

// A straight line, or a dash of one, with the ends that it has here.
static bool piece(Placer *p, const Nib *nib, Point a, Point b, Point u, bool begins, bool ends)
{
    const int cap = nib->pen.cap;
    const double square = cap == 2 ? nib->half : 0, before = begins ? square : 0, beyond = ends ? square : 0;
    const bool still = a.x == b.x && a.y == b.y;
    if (begins && ends && short_line(p, nib, a, b)) return capsule(p, nib, a, b);
    if ((!still || before || beyond) && !bar(p, nib, a, b, u, before, beyond)) return false;
    return cap != 1 || ((!begins || disc(p, nib, a)) && (!ends || disc(p, nib, b)));
}

// A line through points, which are in the space of the pen.
static bool polyline(Placer *p, const Nib *nib, const Vertex *v, int n, bool shut)
{
    const int last = shut ? n : n - 1;
    Point first = {0, 0}, before = {0, 0};
    for (int i = 0; i < last; ++i) {
        const Point a = v[i].p, b = v[i + 1 < n ? i + 1 : 0].p, d = apart(b, a);
        const double length = reach(d.x, d.y);
        const Point u = {d.x / length, d.y / length};
        p->marks += (uint32_t)nib->veils;
        if (!piece(p, nib, a, b, u, !shut && !i, !shut && i + 1 == last)) return false;
        if (i && !wedge(p, nib, a, before, u, v[i].verb == CURVE)) return false;
        if (!i) first = u;
        before = u;
    }
    return !shut || wedge(p, nib, v[0].p, before, first, false);
}

// ---- Dashes, lines in parts, and curves of a wide pen ----
// How far such a line has come, in the space of the pen
typedef struct {
    Point start, first;  // where it begins, and which way
    Point at, way;       // where it is, and the last way
    double length;
    int index;    // in the list of dashes, even where the pen is down,
    double left;  // and how much of that one
    bool open;    // it can go on,
    bool drawn;   // has a line, if only to where it began,
    bool moved;   // and has a way
    bool down;    // it is in the middle of a dash
} Walk;

static inline double dash(const Dashing *d, int i)
{ return d->v[i % d->n] * d->unit; }

static void find_dash(Walk *k, const Dashing *d)
{
    const double far = d->phase + k->length;
    double at = far < d->period ? far : fmod(far, d->period);
    k->index = 0;
    while (k->index < 2 * d->n && at >= dash(d, k->index)) at -= dash(d, k->index++);
    if (k->index == 2 * d->n) k->index = 0, at = 0;
    k->left = dash(d, k->index) - at;
    k->down = !(k->index & 1) && at > 0 && k->moved;
}

static bool turn(Placer *p, const Nib *nib, Walk *k, Point u, bool curved)
{
    const bool ok = !k->moved || (nib->dash.n && !k->down) || wedge(p, nib, k->at, k->way, u, curved);
    if (!k->moved) k->first = u;
    k->moved = true;
    k->way = u;
    return ok;
}

// The dashes of a straight piece from here to b. `ends`: nothing comes behind it.
static bool dashes(Placer *p, const Nib *nib, Walk *k, Point b, double length, bool ends)
{
    enum { MOST = 100000 };
    const Dashing *d = &nib->dash;
    const Point a = k->at, u = k->way;
    double at = 0, from = 0, to = length;
    if (length > 4 * d->period) {
        // Whole periods that nobody sees are left out.
        const Point s = map(nib->m, a.x, a.y), e = map(nib->m, b.x, b.y);
        double t0 = 0, t1 = 1;
        if (!in_sight(p, s, apart(e, s), 2 * nib->r + 2, &t0, &t1)) t0 = t1 = 1;
        from = t0 * length;
        to = t1 * length;
        if (to - from > MOST * d->period) return fail(p, STRANGE);
    }
    while (at < length || (ends && !k->left && !(k->index & 1))) {
        const double next = at < from ? from : at > to ? length : at;
        if (next - at >= d->period) {
            at = less(at + floor((next - at) / d->period) * d->period, length);
            k->down = false;
            if (at >= length) break;
        }
        const double rest = length - at, take = less(k->left, rest);
        const bool done = k->left <= rest;
        if (!(k->index & 1)) {
            const Point s = at ? along(a, u, at) : a, e = take == rest ? b : along(a, u, at + take);
            if (!piece(p, nib, s, e, u, !k->down, done)) return false;
            k->down = !done;
        }
        at = take == rest ? length : at + take;
        k->left -= take;
        if (done) k->left = dash(d, ++k->index);
    }
    k->index %= 2 * d->n;
    if (to < length) {
        // It has jumped over the end.
        const double before = k->length;
        k->length += length;
        find_dash(k, d);
        k->length = before;
    }
    return true;
}

static bool finish(Placer *p, const Nib *nib, Walk *k, bool shut)
{
    k->open = false;
    // What does not move is a dot if the ends are round, and nothing otherwise.
    if (!k->moved) return !(k->drawn || shut) || nib->pen.cap != 1 || k->index & 1 || disc(p, nib, k->at);
    if (nib->dash.n) return !k->down || piece(p, nib, k->at, k->at, k->way, false, true);
    if (shut) return wedge(p, nib, k->start, k->way, k->first, false);
    return piece(p, nib, k->start, k->start, k->first, true, false) &&
           piece(p, nib, k->at, k->at, k->way, false, true);
}

// A part of a line: SHUT, ONGOING and BROKEN tell which one. It can also be all of it.
static bool trace(Placer *p, const Nib *nib, const Vertex *v, int n, unsigned how, bool drawn, Walk *k)
{
    if (!(how & ONGOING)) {
        *k = (Walk){.start = v[0].p, .at = v[0].p};
        if (nib->dash.n) find_dash(k, &nib->dash);
    }
    k->open = true;
    k->drawn |= drawn;
    bool curved = false;
    for (int i = 1, last = how & SHUT ? n : n - 1; i <= last; ++i) {
        const Vertex q = i < n ? v[i] : (Vertex){k->start, LINE};
        if (q.verb == DEPARTS || q.verb == ARRIVES) {
            if ((q.p.x || q.p.y) && !turn(p, nib, k, q.p, q.verb == ARRIVES)) return false;
            curved = q.verb == DEPARTS;
            continue;
        }
        const Point way = apart(q.p, k->at);
        const double length = reach(way.x, way.y);
        if (length > 0) {
            p->marks += (uint32_t)nib->veils;
            if (!turn(p, nib, k, (Point){way.x / length, way.y / length}, curved)) return false;
            if (nib->dash.n ? !dashes(p, nib, k, q.p, length, i == last && !(how & BROKEN))
                            : !bar(p, nib, k->at, q.p, k->way, 0, 0)) return false;
            k->at = q.p;
            k->length += length;
        }
        curved = q.verb == CURVE;
    }
    return how & BROKEN || finish(p, nib, k, how & SHUT);
}

// From one point to another with a pen that is round in the picture: 1, 0 and -1 as above
static int segment(Placer *p, const Nib *nib, const Word *w, double scale, unsigned flags)
{
    const Point a = map(p->g.m, w[1].v, w[2].v), b = map(p->g.m, w[3].v, w[4].v), d = apart(b, a);
    const double far = more(fabs(d.x), fabs(d.y)), length = reach(d.x, d.y);
    const double r = .5 * scale * seen_width(nib, scale, far);
    if (!(length < SIDE && fabs(a.x) < FAR && fabs(a.y) < FAR)) return 0;
    if (!far && nib->pen.cap != 1) return 1;
    Cell *q = cells_for(p, 8);
    if (!q) return -1;
    q[0].f = (float)a.x;
    q[1].f = (float)a.y;
    if (!far) {
        q[2].f = (float)r;
        return put(p, DOT | flags, 3, (Box){a.x - r, a.y - r, a.x + r, a.y + r}, 1) ? 1 : -1;
    }
    Box all = {less(a.x, b.x), less(a.y, b.y), more(a.x, b.x), more(a.y, b.y)};
    if (nib->pen.cap == 1) {
        q[2].f = (float)b.x;
        q[3].f = (float)b.y;
        q[4].f = (float)r;
        return put(p, CAPSULE | flags, 5, (Box){all.x0 - r, all.y0 - r, all.x1 + r, all.y1 + r}, 1) ? 1 : -1;
    }
    const double out = nib->pen.cap == 2 ? r : 0;
    if (d.x == 0 || d.y == 0) {
        const double wide = d.x == 0 ? r : out, tall = d.x == 0 ? out : r;
        all = (Box){all.x0 - wide, all.y0 - tall, all.x1 + wide, all.y1 + tall};
        q[0].f = (float)all.x0;
        q[1].f = (float)all.y0;
        q[2].f = (float)all.x1;
        q[3].f = (float)all.y1;
        return put(p, BOX | flags, 4, all, 1) ? 1 : -1;
    }
    const Point u = {d.x / length, d.y / length}, side = {-u.y * r, u.x * r};
    const Point s = along(a, u, -out), e = along(b, u, out);
    const Point v[4] = {{s.x + side.x, s.y + side.y}, {e.x + side.x, e.y + side.y},
                        {e.x - side.x, e.y - side.y}, {s.x - side.x, s.y - side.y}};
    return put_corners(p, v, 4, flags) ? 1 : -1;
}

// Dashes far finer than a pixel hide a part of what lies below them, and those that cross them a part
// of the rest.
static void blur_dashes(Nib *nib, double scale, uint32_t *alpha)
{
    enum { FINE = 8 };  // to a pixel
    const Dashing *d = &nib->dash;
    if (!d->n || d->period * scale * FINE > 1) return;
    double on = 0;
    int count = 0;
    for (int i = 0; i < 2 * d->n; i += 2, ++count) on += dash(d, i);
    if (!(d->n & 1)) on *= .5, count /= 2;
    if (nib->pen.cap) on += count * nib->pen.width;
    *alpha = (uint32_t)(*alpha * less(on / d->period, 1));
    nib->veils = on < d->period;
    nib->dash.n = 0;
}

// The way of a line that goes on from another roll
static Walk walked(const Trail *t, const Nib *nib, Matrix m)
{
    const Point a = map(m, t->first.x, t->first.y), b = map(m, t->second.x, t->second.y);
    const Point c = map(m, t->before.x, t->before.y), e = map(m, t->last.x, t->last.y);
    Walk k = {.start = a, .at = e, .length = t->length * nib->dash.unit,
              .open = t->open, .drawn = t->drawn, .moved = t->moved};
    if (t->moved) {
        const Point u = apart(b, a), v = apart(e, c);
        const double x = reach(u.x, u.y), y = reach(v.x, v.y);
        k.first = (Point){u.x / x, u.y / x};
        k.way = (Point){v.x / y, v.y / y};
    }
    if (nib->dash.n) find_dash(&k, &nib->dash);
    return k;
}

// The parts of a path that stand here, the first of which can go on from `before`. `done`: nothing follows.
static bool lines(Placer *p, Nib *nib, const Word *w, const Word *end, const Trail *before, bool done)
{
    Bench *b = p->b;
    const bool fine = !p->g.pen.width;
    const double scale = fine ? 1 : p->g.scale;
    // At the ends of a curve the ends of a wide pen show which way it goes there.
    const bool broad = !fine && nib->r > .5;
    int rings = 0;
    for (const Word *q = w; q < end; q = roll_next(q)) rings += q->kind == RING || q->kind == RECT;
    const bool single = rings == 1 && !before && done;
    if (finer_than(nib->pen.width, scale, nib->limit))
        nib->apart = before || !done ? p->apart : lines_have_space(lines_here(w, end), scale);
    Walk walk = {0};
    if (before) walk = walked(before, nib, fine ? p->g.m : IDENTITY);
    for (; w < end; w = roll_next(w)) {
        if (w->kind != RING && w->kind != RECT) continue;
        const unsigned how = w->kind == RECT ? SHUT : w->flag & (SHUT | ONGOING | BROKEN);
        const bool shut = how & SHUT, part = how & (ONGOING | BROKEN), exact = broad && w->flag & BENT;
        if (walk.open && !(how & ONGOING)) {
            // It has ended in the roll before.
            nib->flags = SEVERAL;
            if (!finish(p, nib, &walk, false)) return false;
        }
        b->points = 0;
        if (w->kind == RECT) {
            const double x = w[1].v, y = w[2].v, wide = w[3].v, tall = w[4].v;
            if (!points_for(p, 4)) return false;
            for (int i = 0; i < 4; ++i)
                b->point[b->points++] = (Vertex){{i == 1 || i == 2 ? x + wide : x, i > 1 ? y + tall : y}, LINE};
        } else {
            double swell = 0;
            if (w->n == 1 && !how) continue;
            p->marks += (uint32_t)nib->veils;
            if (w->n == 2 && !how && nib->round && !nib->dash.n && !(w->flag & BENT)) {
                const int placed = segment(p, nib, w, scale, single ? 0 : SEVERAL);
                if (placed < 0) return false;
                if (placed) continue;
            }
            if (!outline(p, w, IDENTITY, p->g.scale, exact ? NULL : &swell)) return false;
            if (shut && !part && !exact && w->flag & BENT) {
                Part t = {.to = b->points, .swell = swell};
                measure(b, &t);
                b->points = t.to;
                const double grow = growth(&t, true, p->g.scale);
                for (int i = 0; i < t.to && grow != 1; ++i) b->point[i].p = grown(b->point[i].p, &t, grow);
            }
        }
        Vertex *v = b->point;
        int n = 0;
        for (int i = 0; i < b->points; ++i) {
            const Point q = fine ? map(p->g.m, v[i].p.x, v[i].p.y) : v[i].p;
            if (!(fabs(q.x) < 1e30 && fabs(q.y) < 1e30)) return fail(p, STRANGE);
            if (exact || !n || q.x != v[n - 1].p.x || q.y != v[n - 1].p.y) v[n++] = (Vertex){q, v[i].verb};
        }
        const bool drawn = b->points > 1;
        while (shut && !part && n > 1 && v[n - 1].p.x == v[0].p.x && v[n - 1].p.y == v[0].p.y) --n;
        // A line in parts is as long as need be.
        const double extent = part || exact ? FAR : scale * path_extent((Path){v, n});
        nib->half = .5 * seen_width(nib, scale, extent);
        nib->r = nib->half * scale;
        // The figures of one mark that touch each other are seen through the same screen.
        nib->flags = SEVERAL;
        if (part || exact || nib->dash.n) {
            if (!trace(p, nib, v, n, how, drawn, &walk)) return false;
            continue;
        }
        if (single && (n == 1 || (n == 2 && !shut && (nib->pen.cap != 1 || short_line(p, nib, v[0].p, v[1].p)))))
            nib->flags = 0;
        if (n == 1 ? nib->pen.cap == 1 && !disc(p, nib, v[0].p) : !polyline(p, nib, v, n, shut)) return false;
    }
    if (!walk.open || !done) return true;
    nib->flags = SEVERAL;
    return finish(p, nib, &walk, false);
}

static bool stroke(Placer *p, const Word *w, const Word *end, const Trail *before, bool done)
{
    enum { LENGTHS = 64 };
    Now *g = &p->g;
    if (!g->alpha[1]) return true;
    if (g->dash.n > LENGTHS) return fail(p, STRANGE);  // each line looks for its place in all of them
    Nib nib = {.m = g->m, .pen = g->pen, .dash = g->dash, .round = g->round};
    double scale = g->scale;
    // A line without a width is one pixel wide, but its dashes are as long as any.
    if (!nib.pen.width) {
        if (nib.dash.n && !g->round) return fail(p, STRANGE);
        nib.m = IDENTITY;
        nib.pen.width = 1;
        nib.round = true;
        nib.dash.unit *= scale;
        nib.dash.phase *= scale;
        nib.dash.period *= scale;
        scale = 1;
    }
    if (!(scale > 0 && nib.pen.width * scale < FAR)) return fail(p, STRANGE);
    nib.limit = trace_limit(nib.pen.cap, nib.pen.join, nib.dash.n != 0);
    nib.half = .5 * trace_width(nib.pen.width, scale, FAR, nib.limit);
    nib.r = nib.half * scale;
    const uint32_t alpha = g->alpha[1];
    blur_dashes(&nib, scale, &g->alpha[1]);
    const bool ok = lines(p, &nib, w, end, before, done);
    g->alpha[1] = alpha;
    return ok;
}

// ---- Clips ----
// Whether an outline that turns one way goes round all that is seen
static bool goes_round(const Placer *p, const Part *t)
{
    const Vertex *v = p->b->point + t->from;
    const int *clip = p->g.clip, n = t->to - t->from;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 4; ++j) {
            const Point c = {clip[j & 1 ? 2 : 0], clip[j & 2 ? 3 : 1]};
            const double off = cross(apart(v[i + 1 < n ? i + 1 : 0].p, v[i].p), apart(c, v[i].p));
            if (t->area > 0 ? !(off >= 0) : !(off <= 0)) return false;
        }
    return t->convex;
}

// What comes is seen through the rings at hand, too.
static bool open_rings(Placer *p, Box all, bool even)
{
    enum { MOST = 1 << 16, DEEP = 16, WIDE = 1 << 20 };
    Bench *b = p->b;
    const size_t n = OPENING + 2 * (size_t)b->points + (size_t)b->parts;
    const Opening around = p->g.behind ? opening_at(b->opening, p->g.behind) : (Opening){0};
    if (b->points > MOST || around.depth == DEEP) return fail(p, STRANGE);
    if (!(all.x0 > -WIDE && all.y0 > -WIDE && all.x1 < WIDE && all.y1 < WIDE)) return fail(p, STRANGE);
    if (b->open_room - b->openings < n) {
        const size_t room = 2 * (b->open_room + n);
        Cell *more = mem_resize(b->opening, room, sizeof *more);
        if (!more) return fail(p, NO_MEMORY);
        b->opening = more;
        b->open_room = room;
    }
    Cell *const head = b->opening + b->openings, *w = head + OPENING;
    Opening o = {.around = p->g.behind, .depth = around.depth + 1, .points = b->points, .rings = b->parts,
                 .even = even};
    for (int i = 0; i < b->points; ++i) {
        (w++)->f = (float)b->point[i].p.x;
        (w++)->f = (float)b->point[i].p.y;
    }
    for (int i = 0; i < b->parts; ++i) (w++)->u = (uint32_t)b->part[i].to;
    uint64_t key;
    memcpy(&key, around.key, sizeof key);
    key += 1 + (unsigned)even;
    for (const Cell *q = head + OPENING; q < w; ++q) {
        key = (key ^ q->u) * UINT64_C(0x9e3779b97f4a7c15);
        key ^= key >> 32;
    }
    memcpy(o.key, &key, sizeof key);
    memcpy(head, &o, sizeof o);
    p->g.behind = (uint32_t)b->openings + 1;
    b->openings += n;
    if ((p->cells += n) > p->most) return fail(p, TOO_MUCH);
    return true;
}

// Cut what comes by the rings at hand. An upright box opens all pixels that it touches.
static bool cut(Placer *p, bool even)
{
    const Bench *b = p->b;
    if (!b->parts) return fail(p, STRANGE);
    Box all = b->part->box;
    for (int i = 1; i < b->parts; ++i) all = hull(all, b->part[i].box);
    const bool upright = b->parts == 1 && b->part->upright;
    if (!upright && b->parts == 1 && goes_round(p, b->part)) return true;
    int *clip = p->g.clip;
    const Box in = touched(all);
    clip[0] = (int)fmax(clip[0], fmin(in.x0, clip[2]));
    clip[1] = (int)fmax(clip[1], fmin(in.y0, clip[3]));
    clip[2] = (int)fmin(clip[2], fmax(in.x1, clip[0]));
    clip[3] = (int)fmin(clip[3], fmax(in.y1, clip[1]));
    return upright || clip[0] >= clip[2] || clip[1] >= clip[3] || open_rings(p, all, even);
}

static bool window(Placer *p, const Word *w, const Word *end, bool even) { return rings(p, w, end) && cut(p, even); }

static bool path_rings(Placer *p, Path path)
{
    Bench *b = p->b;
    b->points = b->parts = 0;
    bool open = false;
    Point last = {0, 0};
    for (int i = 0; i < path.n; ++i) {
        const Vertex *v = path.v + i;
        if (v->verb == MOVE || !open) {
            if (open) end_part(b);
            if (!begin_part(p)) return false;
            open = true;
        }
        const Point c = map(p->g.m, v->p.x, v->p.y);
        if (v->verb == CLOSE) continue;
        if (v->verb != CONTROL) {
            if (!points_for(p, 1)) return false;
            b->point[b->points++] = (Vertex){last = c, LINE};
            continue;
        }
        if (i + 2 >= path.n) return fail(p, STRANGE);
        const Point d = map(p->g.m, v[1].p.x, v[1].p.y), e = map(p->g.m, v[2].p.x, v[2].p.y);
        const int parts = curve_chords(1, last, c, d, e);
        if (!points_for(p, parts)) return false;
        for (int j = 1; j <= parts; ++j) {
            const Point o = curve_way(last, c, d, e, (double)j / parts);
            b->point[b->points++] = (Vertex){{last.x + o.x, last.y + o.y}, LINE};
        }
        last = e;
        i += 2;
    }
    if (open) end_part(b);
    return true;
}

// Begin with a state from outside, and with the clips in it that are no upright boxes.
static bool begin_with(Placer *p, const Look *l)
{
    enum { DEEP = 128 };
    p->g = looked_at(p->s, l);
    if (l->seen && l->seen != p->seen) {
        const Clip *chain[DEEP];
        int n = 0;
        const Matrix m = p->g.m;
        for (const Clip *c = l->seen; c; c = c->parent) {
            Box box;
            if (axial(concat(p->s->page, c->ctm)) && path_box(c->path, &box)) continue;
            if (n == DEEP) return fail(p, STRANGE);
            chain[n++] = c;
        }
        while (n--) {
            p->g.m = concat(p->s->page, chain[n]->ctm);
            if (!path_rings(p, chain[n]->path) || !cut(p, chain[n]->even)) return false;
        }
        p->g.m = m;
        p->seen = l->seen;
        memcpy(p->seen_clip, p->g.clip, sizeof p->seen_clip);
        p->seen_behind = p->g.behind;
    } else if (l->seen) {
        memcpy(p->g.clip, p->seen_clip, sizeof p->seen_clip);
        p->g.behind = p->seen_behind;
    }
    return true;
}

// ---- The state ----
static bool converted(Placer *p, const Word *w, int line)
{
    Obj v[8];
    Color c;
    if (!p->g.model[line] || w->n > 8) return fail(p, STRANGE);
    for (int i = 0; i < w->n; ++i) v[i] = (Obj){.kind = NUMBER, .num = w[1 + i].v};
    if (!color_convert(p->g.model[line], v, w->n, &c)) return fail(p, STRANGE);
    p->g.color[line] = packed(c);
    return true;
}

static bool tint(Placer *p, const Word *w)
{
    const int line = w->flag & OF_LINES;
    if (w->flag & ~OF_LINES) p->g.space[line] = w->flag & ~OF_LINES;
    const int space = p->g.space[line], n = space == IN_GRAY ? 1 : space == IN_RGB ? 3 : 4;
    if (!space) return converted(p, w, line);
    if (w->n < n || (n == 4 && w->n > 4)) return fail(p, STRANGE);
    double v[4], rgb[3];
    for (int i = 0; i < n; ++i) v[i] = fmin(1, fmax(0, w[1 + i].v));
    if (n == 4) press_color(p->s->press, v, rgb);
    else
        for (int i = 0; i < 3; ++i) rgb[i] = v[n == 1 ? 0 : i];
    p->g.color[line] = packed((Color){rgb[0], rgb[1], rgb[2]});
    p->g.odd[line] &= ~(unsigned)WITH_PATTERN;
    return true;
}

static bool put_dashes(Placer *p, const Word *w)
{
    const int n = w->n;
    Dashing d = {.v = &w[1].v, .n = n, .unit = 1};
    for (int i = 0; i < n; ++i) {
        if (!(d.v[i] >= 0 && d.v[i] < 1e30)) return fail(p, STRANGE);
        d.period += (n & 1 ? 2 : 1) * d.v[i];
    }
    const double phase = d.v[n];
    if (n && !(d.period > 1e-30 && fabs(phase) < 1e30)) return fail(p, STRANGE);
    d.phase = n ? fmod(phase, d.period) : 0;
    if (d.phase < 0 && (d.phase += d.period) >= d.period) d.phase = 0;
    p->g.dash = d;
    return true;
}

static void patch(Placer *p, const Patch *q)
{
    const Look *to = &q->to;
    Now *g = &p->g;
    if (q->sets & SETS_ALPHA) g->alpha[0] = sixteen_bits(to->alpha[0]);
    if (q->sets & SETS_LINE_ALPHA) g->alpha[1] = sixteen_bits(to->alpha[1]);
    if (q->sets & SETS_WIDTH) g->pen.width = to->pen.width;
    if (q->sets & SETS_CAP) g->pen.cap = to->pen.cap;
    if (q->sets & SETS_JOIN) g->pen.join = to->pen.join;
    if (q->sets & SETS_MITER) g->pen.miter = to->pen.miter;
    if (q->sets & SETS_DASH) g->dash = dashing(to->pen.dash);
    for (int i = 0; i < 2; ++i) {
        unsigned kinds = 0;
        if (q->sets & SETS_SPACE << i) {
            g->space[i] = to->space[i];
            g->model[i] = to->model[i];
            g->color[i] = packed(to->color[i]);
            kinds = WITH_PATTERN;
        }
        if (q->sets & SETS_BLENDING) kinds |= WITH_BLENDING;
        if (q->sets & SETS_MASK) kinds |= WITH_MASK;
        g->odd[i] = (g->odd[i] & ~kinds) | (to->odd[i] & kinds);
    }
}

// A path, or as much of it as stands in one roll: see lines()
static bool mark(Placer *p, const Word *w, const Word *end, unsigned how, const Trail *before, bool done)
{
    const size_t from = p->b->n;
    ++p->marks;
    for (int i = 0; i < 2; ++i)
        if (how & (i ? STROKED : FILLED) && (p->g.odd[i] || (p->knockout && p->g.alpha[i] < 65535)))
            return fail(p, STRANGE);
    bool ok = !(how & FILLED) || fill(p, w, end, how & EVENLY);
    // With an outline that is not opaque the two are a group.
    if (ok && how & STROKED && how & FILLED && p->g.alpha[1] < 65535) ok = fail(p, STRANGE);
    if (ok && how & STROKED) {
        ++p->marks;
        ok = stroke(p, w, end, before, done);
    }
    if (!ok) take_back(p, from);
    return ok;
}

// All parts of a path that stands in several rolls are seen through the same screen.
static bool part(Placer *p, const Word *w, const Word *end, unsigned how, uint32_t seed, const Trail *before, bool done)
{
    const uint32_t marks = p->marks;
    p->marks = seed;
    const bool ok = mark(p, w, end, how, before, done);
    p->marks = marks;
    return ok;
}

static bool form(Placer *p, const Symbol *f);

// Follow the operations from w on: past the end, or where one cannot be placed. `path` gets a path that
// is not finished then. With `lead` they begin within one. `outer` are the states that they take back.
static const Word *play(Placer *p, const Word *w, const Word *end, const Patch *const *names, const Trail *lead,
                        const Look *outer, const Word **open)
{
    const Word *path = lead && w < end ? w : NULL;
    for (const Word *next; w < end; w = next) {
        bool ok = true;
        next = roll_next(w);
        switch (w->kind) {
        case RING:
        case RECT:
            if (!path) path = w;
            break;
        case PAINT:
            if (!path) break;
            p->apart = lead && lead->apart;
            ok = lead ? part(p, path, w, w->flag, lead->seed, lead, true) : mark(p, path, w, w->flag, NULL, true);
            if (ok) path = NULL, lead = NULL;
            break;
        case WINDOW:
            ok = window(p, path, w, w->flag == EVENLY);
            if (ok) path = NULL;
            break;
        case SAVE:
            if (p->depth < 2 * ROLL_DEPTH) p->saved[p->depth++] = p->g;
            else ok = fail(p, STRANGE);
            break;
        case RESTORE:
            if (p->depth) p->g = p->saved[--p->depth];
            else ok = begin_with(p, ++outer);
            break;
        case TURN:
            turned(&p->g, concat(p->g.m, (Matrix){w[1].v, w[2].v, w[3].v, w[4].v, w[5].v, w[6].v}));
            if (!matrix_ok(p->g.m)) ok = fail(p, STRANGE);
            break;
        case SET:
            if (w->flag == 'w') p->g.pen.width = w[1].v;
            else if (w->flag == 'M') p->g.pen.miter = w[1].v;
            else if (w->flag == 'J') p->g.pen.cap = (int)w[1].v;
            else p->g.pen.join = (int)w[1].v;
            break;
        case TINT: ok = tint(p, w); break;
        case NAMED:
            if (w->flag == 'D') ok = form(p, names[w->n]->form);
            else patch(p, names[w->n]);
            break;
        case DASHES: ok = put_dashes(p, w); break;
        }
        if (!ok) return path ? path : w;
    }
    *open = path;
    return end;
}

// The marks of a form lie within its box. It is seen as it is, so that those of a group are marks like any other.
static bool form(Placer *p, const Symbol *f)
{
    if (!f->n) return true;
    const Now g = p->g;
    const size_t from = p->b->n;
    const int depth = p->depth;
    const bool knockout = p->knockout;
    if (f->group) {
        if (g.alpha[0] < 65535 || g.odd[0] & (WITH_BLENDING | WITH_MASK)) return fail(p, STRANGE);
        p->g.alpha[1] = 65535;
        p->g.odd[1] &= ~(unsigned)WITH_BLENDING;
        p->knockout |= f->knockout;
    }
    turned(&p->g, concat(g.m, f->m));
    const Word *open = NULL;
    bool ok = matrix_ok(p->g.m) || fail(p, STRANGE);
    p->b->points = p->b->parts = 0;
    ok = ok && begin_part(p) &&
         box_points(p, f->box.x0, f->box.y0, f->box.x1 - f->box.x0, f->box.y1 - f->box.y0);
    if (ok) end_part(p->b);
    ok = ok && cut(p, false);
    if (ok && p->g.clip[0] < p->g.clip[2] && p->g.clip[1] < p->g.clip[3])
        ok = play(p, f->w, f->w + f->n, f->patch, NULL, NULL, &open) == f->w + f->n;
    if (!ok) take_back(p, from);
    p->g = g;
    p->depth = depth;
    p->knockout = knockout;
    return ok;
}

// Where it stops, or UINT32_MAX
static uint32_t place_roll(Placer *p, const Stretch *t)
{
    const Roll *r = t->roll;
    const Trail *lead = t->lead.how ? &t->lead : NULL;
    const Word *end = roll_end(r), *open = NULL;
    p->depth = 0;
    if (!begin_with(p, t->look)) return r->n ? r->w->at : (uint32_t)r->from;
    const Word *at = play(p, r->w, end, t->patch, lead, t->look, &open);
    if (at < end) return at->at;
    // The path has begun here if it does not end where it began before.
    const uint32_t seed = lead && open == r->w ? lead->seed : t->seed;
    p->apart = t->apart;
    if (!open || part(p, open, end, t->tail, seed, open == r->w ? lead : NULL, false)) return UINT32_MAX;
    return open->at;
}

// Put the figures into the tiles, where they keep their order. Takes over the memory of `t` or frees it.
static Sorted *sort_out(const Swarm *s, Bench *b, Sorted *t)
{
    size_t sum = b->openings;
    for (int i = 0; i < s->tiles; ++i) sum += b->count[i];
    const size_t head = sizeof(Sorted) + ((size_t)s->tiles + 1) * 4, all = (head + 7) / 8 * 8 + sum * sizeof(Cell);
    size_t room = t ? t->room : 0;
    if (room < all) {
        mem_free(t);
        room = all + all / 8;
        if (!(t = mem_new(room, 1))) return NULL;
    }
    *t = (Sorted){.bytes = all, .room = room, .cell = (Cell *)((Byte *)t + (head + 7) / 8 * 8)};
    uint32_t at = 0;
    for (int i = 0; i < s->tiles; ++i) {
        const uint32_t n = b->count[i];
        t->from[i] = b->count[i] = at;
        at += n;
    }
    t->from[s->tiles] = at;
    t->opening = t->cell + at;
    if (b->openings) memcpy(t->opening, b->opening, b->openings * sizeof *b->opening);
    for (const Cell *w = b->cell, *end = w + b->n; w < end;) {
        const uint32_t tiles = w[0].u, size = w[1].u;
        w += 2;
        for (unsigned y = tiles >> 8 & 255; y <= tiles >> 24; ++y)
            for (unsigned x = tiles & 255; x <= (tiles >> 16 & 255); ++x) {
                uint32_t *place = b->count + y * (unsigned)s->across + x;
                Cell *to = t->cell + *place;
                *place += size;
                for (uint32_t i = 0; i < size; ++i) to[i] = w[i];
            }
        w += size;
    }
    return t;
}

void swarm_place(Swarm *s, Placement *to, int slot)
{
    Bench *b = &s->seat[slot].bench;
    Placer p = {.s = s, .b = b, .knockout = to->knockout, .most = (size_t)to->most,
                .marks = (uint32_t)to->v->roll->from * 7919u};
    Sorted *memory = to->sorted;
    b->n = b->openings = 0;
    to->how = NO_MEMORY;
    to->sorted = NULL;
    if (!b->count && !(b->count = mem_new((size_t)s->tiles, sizeof *b->count))) {
        mem_free(memory);
        return;
    }
    memset(b->count, 0, (size_t)s->tiles * sizeof *b->count);
    p.how = ALL_PLACED;
    to->at = UINT32_MAX;
    for (to->roll = 0; to->roll < to->n; ++to->roll)
        if ((to->at = place_roll(&p, to->v + to->roll)) != UINT32_MAX) break;
    to->how = p.how;
    to->cells = p.cells;
    to->tried = p.tried;
    to->once = p.once;
    if (!b->n || p.how == NO_MEMORY) mem_free(memory);
    else if (!(to->sorted = sort_out(s, b, memory))) to->how = NO_MEMORY;
}

void sorted_drop(Sorted *t) { mem_free(t); }

Sorted *swarm_spare(Swarm *s)
{
    Sorted *t = s->spare;
    if (t) s->spare = t->before;
    return t;
}

// ---- Painting ----
enum {
    FEW = 1,        // so few open samples are none
    SMALL = 4,      // a figure up to so many pixels high is sampled in full, and counted, before it is painted
    WIDE = 4,       // pixels, from which on it is worth to look for full ones
    REACH = 64,     // the same, to the sides of a tile: what lies farther away does not tell how fine a figure is
    SCREENED = 254  // a mark that hides less than so many of 256 parts is seen through a screen
};

#if defined(__AVX2__) && !defined(EMIPDF_SCALAR)
#include <immintrin.h>
static inline F8 low8(F8 a, F8 b) { return (F8)_mm256_min_ps((__m256)a, (__m256)b); }
static inline F8 high8(F8 a, F8 b) { return (F8)_mm256_max_ps((__m256)a, (__m256)b); }
static inline F8 root8(F8 a) { return (F8)_mm256_sqrt_ps((__m256)a); }
static inline S16 high16(S16 a, S16 b) { return (S16)_mm256_max_epi16((__m256i)a, (__m256i)b); }
static inline S16 join16(I8 a, I8 b)
{ return (S16)_mm256_permute4x64_epi64(_mm256_packs_epi32((__m256i)a, (__m256i)b), 0xd8); }
// The first n bits of each line: none below 0, and all from 16 on
static inline H16 first_bits(S16 n)
{
    const __m128i bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i power = _mm256_broadcastsi128_si256(bits);
    n = (S16)_mm256_min_epi16(_mm256_max_epi16((__m256i)n, _mm256_setzero_si256()), _mm256_set1_epi16(GRID));
    // The lower byte looks for n and the upper one for n - 8. Where the top bit is set they find 0.
    n = (n | n << 8) + (int16_t)0xf870;
    return (H16)_mm256_shuffle_epi8(power, (__m256i)n) - 1;
}
static inline bool some(H16 v) { return !_mm256_testz_si256((__m256i)v, (__m256i)v); }
#else
static inline bool some(H16 v)
{
    uint64_t q[4];
    memcpy(q, &v, sizeof q);
    return q[0] | q[1] | q[2] | q[3];
}
static inline F8 low8(F8 a, F8 b)
{
    const I8 m = a < b;
    return (F8)((m & (I8)a) | (~m & (I8)b));
}
static inline F8 high8(F8 a, F8 b)
{
    const I8 m = a > b;
    return (F8)((m & (I8)a) | (~m & (I8)b));
}
static inline F8 root8(F8 a)
{
    for (int i = 0; i < 8; ++i) a[i] = sqrtf(a[i]);
    return a;
}
static inline S16 high16(S16 a, S16 b)
{
    const S16 m = a > b;
    return (m & a) | (~m & b);
}
static inline S16 join16(I8 a, I8 b)
{
    S16 v;
    for (int i = 0; i < 8; ++i) {
        v[i] = (int16_t)a[i];
        v[i + 8] = (int16_t)b[i];
    }
    return v;
}
static inline H16 first_bits(S16 n)
{
    const H16 one = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    n &= n > 0;
    const H16 full = (H16)(n >= GRID);
    return ((one << ((H16)n & (GRID - 1))) - 1) | full;
}
#endif

static inline F8 all8(float v) { return (F8){v, v, v, v, v, v, v, v}; }
static inline float lower(float a, float b) { return a < b ? a : b; }
static inline float higher(float a, float b) { return a > b ? a : b; }

static inline int count(H16 v)
{
    uint64_t q[4];
    memcpy(q, &v, sizeof q);
    return __builtin_popcountll(q[0]) + __builtin_popcountll(q[1]) + __builtin_popcountll(q[2]) +
           __builtin_popcountll(q[3]);
}
// The sum of 16 numbers from 0 on, if it is below 65536
static inline int sum16(S16 v)
{
    uint64_t q[4];
    memcpy(q, &v, sizeof q);
    return (int)((q[0] + q[1] + q[2] + q[3]) * UINT64_C(0x0001000100010001) >> 48);
}

// What a figure adds for each sample, and which samples it closes for those behind it
typedef struct {
    F4 ink;
    const H16 *behind;       // the samples of each pixel that are seen, or NULL for all
    const uint16_t *screen;  // the same
    int turn;                // so far the screen is moved
    bool several;            // others of the same mark have the same screen and count once
} Coat;
// A figure in the coordinates of the tile
typedef struct {
    Figure kind;
    bool even;
    float x0, y0, x1, y1;  // the box around it
    float area;            // within reach
    float x, y, r;  // of a dot, or of the upper end of a line
    float dx, dy, steep, lean;  // to the other end, 1 / dy, and how far the sides touch the ends from the middle
    const Edge *edge;
    int edges;
    const Cell *v, *ends;  // of rings
    int rings;
    int first, end;  // the lines of samples in it
    float height;    // if there are none, where the one at `first` is taken to be
    bool flat;
} Shape;

static inline void close_some(Canvas *c, int y, int x, int n)
{
    uint16_t *left = c->left + y * SIDE + x;
    if ((*left = (uint16_t)(*left - n)) > FEW) return;
    *left = 0;
    c->free[y] &= ~(1u << x);
    --c->unfilled;
}

static inline void cover_some(Canvas *c, int y, int x, H16 hit, const Coat *k)
{
    const int i = y * SIDE + x;
    const H16 open = c->open[i];
    hit &= open;
    if (k->behind) hit &= k->behind[i];
    int seen = count(hit);
    if (!seen) return;
    if (!k->screen) {
        c->open[i] = open ^ hit;
        c->ink[i] += k->ink * (float)seen;
        close_some(c, y, x, seen);
        return;
    }
    H16 s;
    memcpy(&s, k->screen, sizeof s);
    s = hit & (s << k->turn | s >> (GRID - k->turn));
    const int closed = count(s);
    c->open[i] = open ^ s;
    if (k->several) seen = closed;
    c->ink[i] += k->ink * (float)seen;
    if (closed) close_some(c, y, x, closed);
}

// The samples from `from` on and before `to` on the lines of a row, in some of its pixels
static inline void cover(Canvas *c, int y, uint32_t pixels, S16 from, S16 to, const Coat *k)
{
    for (; pixels; pixels &= pixels - 1) {
        const int x = __builtin_ctz(pixels);
        const int16_t left = (int16_t)(x * GRID);
        cover_some(c, y, x, first_bits(to - left) & ~first_bits(from - left), k);
    }
}

// The same where pixels can be covered in full
static void cover_wide(Canvas *c, int y, uint32_t pixels, S16 from, S16 to, const Coat *k)
{
    if (!k->screen && !k->behind) {
        int16_t a[GRID], b[GRID], lo = 0, hi = SIDE * GRID;
        memcpy(a, &from, sizeof a);
        memcpy(b, &to, sizeof b);
        for (int i = 0; i < GRID; ++i) {
            lo = a[i] > lo ? a[i] : lo;
            hi = b[i] < hi ? b[i] : hi;
        }
        const int x0 = (lo + GRID - 1) / GRID, x1 = hi > 0 ? hi / GRID : 0;
        uint32_t whole = x0 < x1 ? pixels & ((1u << x1) - (1u << x0)) : 0;
        for (pixels &= ~whole; whole; whole &= whole - 1) {
            const int x = __builtin_ctz(whole), i = y * SIDE + x, n = c->left[i];
            c->ink[i] += k->ink * (float)n;
            close_some(c, y, x, n);
        }
    }
    cover(c, y, pixels, from, to, k);
}

// ---- Where the lines of a row enter and leave a shape ----
typedef struct {
    F8 u, v;
} Lines;

static inline void across_dot(Lines at, const Shape *f, Lines *lo, Lines *hi)
{
    const F8 none = {0}, x = all8(f->x), y = all8(f->y), rr = all8(f->r * f->r), du = at.u - y, dv = at.v - y;
    const F8 u = root8(high8(rr - du * du, none)), v = root8(high8(rr - dv * dv, none));
    *lo = (Lines){x - u, x - v};
    *hi = (Lines){x + u, x + v};
}

// A line with round ends is a disc that moves. It reaches farthest to a side on a line where its
// middle is as far from this line as it is where the side touches it, or at an end.
static inline F8 capsule_side(F8 at, const Shape *f, float sign)
{
    const F8 none = {0}, one = all8(1), h = at - f->y;
    const F8 t = low8(high8((h + sign * f->lean) * f->steep, none), one), d = h - t * f->dy;
    return f->x + t * f->dx + sign * root8(high8(f->r * f->r - d * d, none));
}
static inline void across_capsule(Lines at, const Shape *f, Lines *lo, Lines *hi)
{
    *lo = (Lines){capsule_side(at.u, f, -1), capsule_side(at.v, f, -1)};
    *hi = (Lines){capsule_side(at.u, f, 1), capsule_side(at.v, f, 1)};
}

static inline void across_convex(Lines at, const Shape *f, Lines *lo, Lines *hi)
{
    Lines l = {all8(-FAR), all8(-FAR)}, h = {all8(FAR), all8(FAR)};
    for (const Edge *e = f->edge, *end = e + f->edges; e < end; ++e) {
        const F8 x = all8(e->x), slope = all8(e->slope), u = x + slope * at.u, v = x + slope * at.v;
        if (e->right) h = (Lines){low8(h.u, u), low8(h.v, v)};
        else l = (Lines){high8(l.u, u), high8(l.v, v)};
    }
    *lo = l;
    *hi = h;
}

static inline Lines heights(const Shape *f, int row)
{
    static const F8 first = {.5f / GRID, 1.5f / GRID, 2.5f / GRID, 3.5f / GRID,
                             4.5f / GRID, 5.5f / GRID, 6.5f / GRID, 7.5f / GRID};
    const float y = (float)row;
    return f->flat ? (Lines){all8(f->height), all8(f->height)} : (Lines){first + y, first + (y + .5f)};
}

// Which of the lines of a row are among those from `from` on and before `to`
static inline S16 lines_in(int row, int from, int to)
{
    static const S16 line = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const int a = from - row * GRID, b = to - row * GRID;
    return (line >= (int16_t)(a < 0 ? 0 : a)) & (line < (int16_t)(b > GRID ? GRID : b));
}

static inline S16 samples(const Swarm *s, Lines x, float lowest, float highest)
{
    const F8 a = all8(lowest), b = all8(highest);
    const F8 u = low8(high8(x.u, a), b) * (float)GRID + s->phase[0];
    const F8 v = low8(high8(x.v, a), b) * (float)GRID + s->phase[1];
    return join16(__builtin_convertvector(u, I8), __builtin_convertvector(v, I8)) - (int16_t)(PHASED * GRID);
}

// The first sample on each line of a row that is in the shape, and the first behind it. These are not
// farther away than `reach` pixels from the tile.
static inline void spans(const Swarm *s, const Shape *f, int row, float reach, S16 *from, S16 *to)
{
    const Lines at = heights(f, row);
    Lines lo = {all8(f->x0), all8(f->x0)}, hi = {all8(f->x1), all8(f->x1)};
    if (f->kind == DOT) across_dot(at, f, &lo, &hi);
    else if (f->kind == CONVEX) across_convex(at, f, &lo, &hi);
    else if (f->kind == CAPSULE) across_capsule(at, f, &lo, &hi);
    const S16 in = lines_in(row, f->first, f->end), a = samples(s, lo, -reach, SIDE + reach) & in;
    *from = a;
    *to = high16(samples(s, hi, -reach, SIDE + reach) & in, a);
}

// The lines whose samples lie above a height
static inline int lines_above(float y) { return (int)ceilf(y * GRID - .5f); }

// ---- Rings ----
static void another_digit(Turns *t)
{
    for (int i = 0; i < 2; ++i) memset(t->way[t->digits][i], 0, (size_t)t->pixels * sizeof(H16));
    ++t->digits;
}

static inline void count_in(Turns *t, int d, int way, int i, H16 hit)
{
    // Behind the last digit they begin anew.
    for (; d < DIGITS; ++d) {
        while (d >= t->digits) another_digit(t);
        H16 *v = t->way[d][way] + i;
        const H16 both = *v & hit;
        *v ^= hit;
        if (!some(both)) return;
        hit = both;
    }
}

// All samples of a line lie to the right of what goes past the box on its left, on the whole so many times.
static Place place_of(const S16 *past, int rows, bool even)
{
    S16 any = {0}, all = ~any;
    for (int row = 0; row < rows; ++row) {
        const S16 in = even ? -(past[row] & 1) : past[row] != 0;
        any |= in;
        all &= in;
    }
    return !some((H16)any) ? OUTSIDE : some((H16)~all) ? MIXED : INSIDE;
}
static void count_past(Turns *t, const S16 *past, int rows, int columns)
{
    for (int row = 0; row < rows; ++row)
        for (int way = 0; way < 2; ++way) {
            const S16 n = way ? past[row] : -past[row];
            H16 rest = (H16)(n & (n > 0));
            for (int d = 0; some(rest); ++d, rest >>= 1)
                for (int c = 0; c < columns; ++c) count_in(t, d, way, row * columns + c, -(rest & 1));
        }
}

// Follow rings through the pixels of a box. What lies to the right of a side counts it.
static void wind(const Swarm *s, Turns *t, const Shape *f, const int box[4], float left, float top)
{
    const int columns = box[2] - box[0], top_line = box[1] * GRID, bottom_line = box[3] * GRID;
    const int first = f->first > top_line ? f->first : top_line, end = f->end < bottom_line ? f->end : bottom_line;
    S16 past[SIDE] = {0};
    bool across = false;
    t->pixels = columns * (box[3] - box[1]);
    t->digits = 0;
    another_digit(t);
    for (int k = 0, begin = 0; k < f->rings; ++k) {
        const int stop = (int)f->ends[k].u;
        for (int i = begin; i < stop; ++i) {
            const Cell *a = f->v + 2 * i, *b = f->v + 2 * (i + 1 < stop ? i + 1 : begin);
            const int down = a[1].f > b[1].f;
            if (down) {
                const Cell *upper = b;
                b = a;
                a = upper;
            }
            const float y0 = a[1].f - top, y1 = b[1].f - top, x0 = a[0].f - left;
            int line = lines_above(y0), last = lines_above(y1);
            if (f->flat) line = first, last = first + (y0 <= f->height && f->height < y1);
            if (line < first) line = first;
            if (last > end) last = end;
            const float nearest = lower(a[0].f, b[0].f) - left - (float)box[0];
            if (line >= last || nearest >= (float)columns) continue;
            if (higher(a[0].f, b[0].f) - left <= (float)(box[0] - 1)) {
                for (int row = line >> 4; row * GRID < last; ++row) {
                    const S16 in = lines_in(row, line, last);
                    past[row - box[1]] += down ? -in : in;
                }
                continue;
            }
            across = true;
            const int from = nearest > 0 ? (int)nearest : 0;
            const F8 slope = all8((b[0].f - a[0].f) / (y1 - y0));
            for (int row = line >> 4; row * GRID < last; ++row) {
                const Lines at = heights(f, row);
                const Lines x = {x0 + (at.u - y0) * slope, x0 + (at.v - y0) * slope};
                const S16 at_side = samples(s, x, -SIDE, 2 * SIDE);
                const H16 in = (H16)lines_in(row, line, last);
                for (int c = from; c < columns; ++c)
                    count_in(t, 0, down, (row - box[1]) * columns + c,
                             in & ~first_bits(at_side - (int16_t)((box[0] + c) * GRID)));
            }
        }
        begin = stop;
    }
    t->place = across ? MIXED : place_of(past, box[3] - box[1], f->even);
    if (t->place == MIXED) count_past(t, past, box[3] - box[1], columns);
}

static inline H16 within(const Turns *t, int i, bool even)
{
    if (t->place != MIXED) return t->place == INSIDE ? ~(H16){0} : (H16){0};
    H16 v = t->way[0][0][i] ^ t->way[0][1][i];
    for (int d = 1; d < t->digits && !even; ++d) v |= t->way[d][0][i] ^ t->way[d][1][i];
    return v;
}

typedef struct {
    F4 color;
    float opacity;
    uint32_t seed;
    bool several;
    const H16 *behind;
    uint32_t columns;  // the pixels that it may touch
    int top, bottom;
} Paint;

// `share` is how much of the figure each sample stands for that is counted. How much of what is
// behind it is hidden is told by those that the screen lets through.
static inline Coat dressed(const Swarm *s, const Paint *p, float share, float shut)
{
    Coat k = {.ink = p->color * (p->opacity * share), .behind = p->behind, .several = p->several};
    if (shut * LEVELS >= SCREENED) return k;
    const uint32_t seed = p->seed * 2654435761u;
    const int level = (int)(shut * LEVELS + (float)(seed >> 24) * (1.f / 256));
    k.screen = s->screen[level] + (seed >> 6) % GRID;
    k.turn = 1 + (int)((seed >> 12) % (GRID - 1));
    if (p->several && level) k.ink = p->color * (p->opacity * share * LEVELS / (float)level);
    return k;
}

// How much of the samples in it an opaque figure closes. In the end all of them have to close as many
// as they have area, or the paper shows through a crowd of specks: what closes too few leaves more to
// the next.
static inline float closed_part(Canvas *c, float area, float samples)
{
    enum { MOST = 4 };
    const float want = area + c->debt, part = want < .9f * samples ? higher(want, 0) / samples : 1;
    c->debt = lower(higher(want - part * samples, -MOST), MOST);
    return part;
}

// One sample stands for a figure that is too fine for them.
static void paint_speck(const Swarm *s, Canvas *c, const Shape *f, const Paint *p)
{
    const int line = f->flat ? f->first : (f->first + f->end) / 2, y = line >> 4;
    const int x = (int)floorf(.5f * (f->x0 + f->x1) * GRID);
    const float share = f->area * SAMPLES;
    if (!(share > 0) || y < p->top || y >= p->bottom) return;
    S16 from = {0}, to = {0};
    from[line & 15] = (int16_t)x;
    to[line & 15] = (int16_t)(x + 1);
    const float part = p->opacity < 1 ? lower(share, 1) : closed_part(c, share, 1);
    const Coat k = dressed(s, p, share, p->opacity * part);
    cover(c, y, c->free[y] & p->columns, from, to, &k);
}

static inline void paint_shape(const Swarm *s, Canvas *c, const Shape *f, const Paint *p)
{
    const int row = f->first >> 4, rows = ((f->end + GRID - 1) >> 4) - row;
    const bool wide = p->columns & (p->columns >> WIDE);
    if (rows > SMALL) {
        const Coat k = dressed(s, p, 1, p->opacity);
        for (int y = row > p->top ? row : p->top; y < p->bottom && y < row + rows; ++y) {
            S16 from, to;
            const uint32_t pixels = c->free[y] & p->columns;
            if (!pixels) continue;
            spans(s, f, y, 1, &from, &to);
            cover_wide(c, y, pixels, from, to, &k);
        }
        return;
    }
    S16 from[SMALL], to[SMALL], all = {0};
    for (int i = 0; i < rows; ++i) {
        spans(s, f, row + i, 1, from + i, to + i);
        all += to[i] - from[i];
    }
    int total = 0;
    const float area = f->area * SAMPLES;
    if (f->x0 >= -1 && f->x1 <= SIDE + 1) total = sum16(all);
    else {
        S16 a, b;
        for (int i = 0; i < rows; ++i) {
            spans(s, f, row + i, REACH, &a, &b);
            for (int j = 0; j < GRID; ++j) total += b[j] - a[j];
        }
    }
    if (!total) {
        paint_speck(s, c, f, p);
        return;
    }
    const float share = area / (float)total;
    const float part = p->opacity == 1 ? closed_part(c, area, (float)total) : share < .9f ? share : 1;
    const Coat k = dressed(s, p, share, p->opacity * part);
    for (int i = 0; i < rows; ++i) {
        const int y = row + i;
        if (y < p->top || y >= p->bottom) continue;
        const uint32_t pixels = c->free[y] & p->columns;
        if (wide) cover_wide(c, y, pixels, from[i], to[i], &k);
        else cover(c, y, pixels, from[i], to[i], &k);
    }
}

// The area that rings have at least, to stand for them where they are too fine
static float least_area(const Shape *f)
{
    float area = 0;
    for (int r = 0, i = 0; r < f->rings; ++r)
        for (const Cell *o = f->v + 2 * i, *stop = f->v + 2 * f->ends[r].u; f->v + 2 * i < stop; ++i) {
            const Cell *a = f->v + 2 * i, *b = a + 2 < stop ? a + 2 : o;
            area += (a[0].f - o[0].f) * (b[1].f - o[1].f) - (a[1].f - o[1].f) * (b[0].f - o[0].f);
        }
    return .5f * fabsf(area);
}

static void paint_rings(const Swarm *s, Canvas *c, Shape *f, const Paint *p, float left, float top)
{
    int row = f->first >> 4, end = (f->end + GRID - 1) >> 4;
    const bool small = end - row <= SMALL;
    if (!small) {
        row = row > p->top ? row : p->top;
        end = end < p->bottom ? end : p->bottom;
    }
    // A small one that touches no sample is a speck. The tiles beside this one tell that, too.
    const float beside = small ? SIDE : 0;
    const int box[4] = {(int)floorf(higher(f->x0, -beside)), row, (int)ceilf(lower(f->x1, SIDE + beside)), end};
    const int columns = box[2] - box[0];
    if (columns <= 0 || row >= end) return;
    wind(s, &c->turns, f, box, left, top);
    if (small) {
        H16 any = {0};
        for (int i = 0; i < c->turns.pixels; ++i) any |= within(&c->turns, i, f->even);
        if (!some(any)) {
            f->area = least_area(f);
            paint_speck(s, c, f, p);
            return;
        }
    }
    const Coat k = dressed(s, p, 1, p->opacity);
    for (int y = row > p->top ? row : p->top; y < end && y < p->bottom; ++y)
        for (uint32_t pixels = c->free[y] & p->columns; pixels; pixels &= pixels - 1) {
            const int x = __builtin_ctz(pixels);
            cover_some(c, y, x, within(&c->turns, (y - row) * columns + x - box[0], f->even), &k);
        }
}

// ---- Openings ----
// What is seen of some pixels through an opening and those around it
static void look_through(const Swarm *s, Canvas *c, const Cell *list, uint32_t at, const int box[4], int left, int top,
                         Sight *v)
{
    H16 any = {0}, all = ~any;
    v->none = false;
    v->all = true;
    while (at) {
        const Opening o = opening_at(list, at);
        const Cell *corners = list + at - 1 + OPENING;
        const Shape f = {.kind = RINGS, .even = o.even, .v = corners, .ends = corners + 2 * o.points, .rings = o.rings,
                         .end = SIDE * GRID};
        wind(s, &c->turns, &f, box, (float)left, (float)top);
        at = o.around;
        if (c->turns.place == INSIDE) continue;
        v->none = c->turns.place == OUTSIDE;
        if (v->none) break;
        for (int y = box[1], i = 0; y < box[3]; ++y)
            for (int x = box[0]; x < box[2]; ++x) {
                const H16 in = within(&c->turns, i++, o.even);
                v->open[y * SIDE + x] = v->all ? in : v->open[y * SIDE + x] & in;
            }
        v->all = false;
    }
    if (v->all || v->none) return;
    for (int y = box[1]; y < box[3]; ++y)
        for (int x = box[0]; x < box[2]; ++x) {
            any |= v->open[y * SIDE + x];
            all &= v->open[y * SIDE + x];
        }
    v->none = !count(any);
    v->all = count(all) == SAMPLES;
}

// The same. One that is asked for again and again is kept for all of the tile.
static Sight *sight_of(const Swarm *s, Canvas *c, const Cell *list, uint32_t at, const int box[4], int left, int top)
{
    enum { OFTEN = 3 };
    const int tile[4] = {0, 0, SIDE, SIDE};
    const Opening o = opening_at(list, at);
    uint64_t key;
    memcpy(&key, o.key, sizeof key);
    for (int i = 0; i < SIGHTS; ++i)
        if (c->sight[i].key == key) return c->sight + i;
    c->asked = c->missed == key ? c->asked + 1 : 1;
    c->missed = key;
    const bool often = c->asked == OFTEN;
    Sight *v = often ? c->sight + c->sights++ % SIGHTS : &c->part;
    look_through(s, c, list, at, often ? tile : box, left, top, v);
    v->key = key;
    return v;
}

// The sides of a convex figure, and its area
static void sides(Canvas *c, Shape *f, const Cell *v, int n, float left, float top)
{
    float area = 0;
    const float ox = v[0].f, oy = v[1].f;
    for (int i = 1; i + 1 < n; ++i)
        area += (v[2 * i].f - ox) * (v[2 * i + 3].f - oy) - (v[2 * i + 1].f - oy) * (v[2 * i + 2].f - ox);
    Edge *e = c->edge;
    for (int i = 0; i < n; ++i) {
        const Cell *a = v + 2 * i, *b = i + 1 < n ? a + 2 : v;
        const float dy = b[1].f - a[1].f, slope = (b[0].f - a[0].f) / dy;
        *e = (Edge){a[0].f - left - (a[1].f - top) * slope, slope, (dy > 0) == (area > 0)};
        e += dy != 0;
    }
    f->edge = c->edge;
    f->edges = (int)(e - c->edge);
    f->area = .5f * fabsf(area);
}

static bool in_reach(const Shape *f) { return f->x0 >= -REACH && f->x1 <= SIDE + REACH; }
// The area of a figure without dents between two upright lines
static float area_between(const Cell *v, int n, float from, float to)
{
    float area = 0;
    for (int i = 0; i < n; ++i) {
        const Cell *a = v + 2 * i, *b = i + 1 < n ? a + 2 : v;
        const float x0 = lower(higher(a[0].f, from), to), x1 = lower(higher(b[0].f, from), to);
        if (x0 == x1) continue;
        const float slope = (b[1].f - a[1].f) / (b[0].f - a[0].f);
        area += (x1 - x0) * (a[1].f - v[1].f + slope * (.5f * (x0 + x1) - a[0].f));
    }
    return fabsf(area);
}

// The box around n points
static inline void bound(Shape *f, const Cell *w, int n)
{
    if (n < 4) {
        f->x0 = f->x1 = w[0].f;
        f->y0 = f->y1 = w[1].f;
        for (int i = 1; i < n; ++i) {
            f->x0 = lower(f->x0, w[2 * i].f);
            f->x1 = higher(f->x1, w[2 * i].f);
            f->y0 = lower(f->y0, w[2 * i + 1].f);
            f->y1 = higher(f->y1, w[2 * i + 1].f);
        }
        return;
    }
    F8 v, lo, hi;
    memcpy(&lo, w, sizeof lo);
    hi = lo;
    for (int i = 4; i < n; i += 4) {
        memcpy(&v, w + 2 * (i + 4 <= n ? i : n - 4), sizeof v);
        lo = low8(lo, v);
        hi = high8(hi, v);
    }
    f->x0 = lower(lower(lo[0], lo[2]), lower(lo[4], lo[6]));
    f->y0 = lower(lower(lo[1], lo[3]), lower(lo[5], lo[7]));
    f->x1 = higher(higher(hi[0], hi[2]), higher(hi[4], hi[6]));
    f->y1 = higher(higher(hi[1], hi[3]), higher(hi[5], hi[7]));
}

// Paint what lies in a tile from its last figure on.
static void paint_list(const Swarm *s, Canvas *c, const Sorted *t, int tile)
{
    const Cell *begin = t->cell + t->from[tile], *end = t->cell + t->from[tile + 1];
    const int left = tile % s->across * SIDE, top = tile / s->across * SIDE;
    const float x = (float)left, y = (float)top;
    while (end > begin && c->unfilled) {
        const uint32_t head = end[-1].u, ink = end[-2].u;
        const Cell *w = end - (head >> 16), *e = end - 2;
        end = w;
        Paint p = {.opacity = 1, .seed = w[0].u + 31 * w[1].u};
        int box[4] = {0, 0, SIDE, SIDE};
        if (head & SHEER) {
            p.several = head & SEVERAL;
            const uint32_t mark = (--e)->u >> 16;
            c->veils += mark != c->mark;
            c->mark = mark;
            p.seed = (uint32_t)tile * 7919u + c->veils;
            p.opacity = (float)(e->u & 0xffff) * (1.f / 65535);
        }
        const uint32_t behind = head & BEHIND ? (--e)->u : 0;
        if (head & CUT) {
            e -= 2;
            const int cut[4] = {(int)(e[0].u & 0xffff) - left, (int)(e[0].u >> 16) - top, (int)(e[1].u & 0xffff) - left,
                                (int)(e[1].u >> 16) - top};
            for (int i = 0; i < 2; ++i) {
                box[i] = cut[i] > 0 ? cut[i] : 0;
                box[i + 2] = cut[i + 2] < SIDE ? cut[i + 2] : SIDE;
            }
        }
        Shape f = {.kind = head & KIND, .even = head & EVEN};
        int n = 2;
        switch (f.kind) {
        case DOT: n = 1; f.r = w[2].f; break;
        case BOX: break;
        case CAPSULE: f.r = w[4].f; break;
        case RINGS:
            f.rings = (int)(--e)->u;
            f.ends = e -= f.rings;
            f.v = w;
            // fall through
        case CONVEX: n = (int)(e - w) / 2; break;
        }
        bound(&f, w, n);
        f.x0 -= f.r + x;
        f.x1 += f.r - x;
        f.y0 -= f.r + y;
        f.y1 += f.r - y;
        // Most figures lie under others where many are.
        if (f.x0 > (float)box[0]) box[0] = (int)f.x0;
        if (f.y0 > (float)box[1]) box[1] = (int)f.y0;
        if (f.x1 < (float)box[2]) box[2] = (int)ceilf(f.x1);
        if (f.y1 < (float)box[3]) box[3] = (int)ceilf(f.y1);
        if (box[0] >= box[2] || box[1] >= box[3]) continue;
        p.columns = (1u << box[2]) - (1u << box[0]);
        p.top = box[1];
        p.bottom = box[3];
        uint32_t free = 0;
        for (int i = p.top; i < p.bottom; ++i) free |= c->free[i];
        if (!(free & p.columns)) continue;
        if (behind) {
            Sight *v = sight_of(s, c, t->opening, behind, box, left, top);
            if (v->none) continue;
            p.behind = v->all ? NULL : v->open;
            // What lies behind an opaque box as large as the tile is not seen through this opening either.
            v->none = f.kind == BOX && p.opacity == 1 && f.x0 <= 0 && f.y0 <= 0 && f.x1 >= SIDE && f.y1 >= SIDE &&
                      box[2] - box[0] == SIDE && box[3] - box[1] == SIDE;
        }
        p.color = (F4){(float)(ink & 255), (float)(ink >> 8 & 255), (float)(ink >> 16 & 255), 1};
        f.first = lines_above(f.y0);
        f.end = lines_above(f.y1);
        if (f.first >= f.end) {
            // No line of samples lies in it: one goes through its middle.
            f.flat = true;
            f.height = .5f * (f.y0 + f.y1);
            f.first = (int)floorf(f.height * GRID);
            f.end = f.first + 1;
        }
        if (f.kind == DOT) {
            f.x = w[0].f - x;
            f.y = w[1].f - y;
            f.area = 3.14159265f * f.r * f.r;
        } else if (f.kind == BOX) f.area = (lower(f.x1, SIDE + REACH) - higher(f.x0, -REACH)) * (f.y1 - f.y0);
        else if (f.kind == CONVEX) {
            sides(c, &f, w, n, x, y);
            if (!in_reach(&f)) f.area = area_between(w, n, x - REACH, x + SIDE + REACH);
        } else if (f.kind == CAPSULE) {
            const Cell *a = w[1].f <= w[3].f ? w : w + 2, *b = a == w ? w + 2 : w;
            f.x = a[0].f - x;
            f.y = a[1].f - y;
            f.dx = b[0].f - a[0].f;
            f.dy = b[1].f - a[1].f;
            const float length = sqrtf(f.dx * f.dx + f.dy * f.dy);
            f.steep = 1 / (f.dy > 1e-6f ? f.dy : 1e-6f);
            f.lean = length > 0 ? f.r * f.dx / length : 0;
            f.area = f.r * (2 * length + 3.14159265f * f.r);
        } else {
            paint_rings(s, c, &f, &p, x, y);
            continue;
        }
        paint_shape(s, c, &f, &p);
    }
}

// Which of the 8x8 parts of a pixel are taken: one of the four samples in it tells, not always
// the same one. At least one is.
static uint64_t taken_parts(H16 open)
{
    uint64_t parts = 0, q[4];
    open = ~open;
    memcpy(q, &open, sizeof q);
    for (int i = 0; i < 4; ++i) {
        // Of four lines the first and the last, the even samples of the one and the odd ones of the other
        uint64_t v = (q[i] & 0x5555) | (q[i] >> 33 & 0x55550000);
        v = (v | v >> 1) & 0x33333333;
        v = (v | v >> 2) & 0x0f0f0f0f;
        v = (v | v >> 4) & 0x00ff00ff;
        parts |= ((v | v >> 8) & 0xffff) << 16 * i;
    }
    for (int i = 0; i < GRID && !parts; ++i)
        if (open[i]) parts = UINT64_C(1) << (i / 2 * 8 + __builtin_ctz(open[i]) / 2);
    return parts;
}

static void hand_over(const Canvas *c, Dust *dust, int tile)
{
    float ink[PIXELS][4];
    uint64_t parts[PIXELS];
    for (int i = 0; i < PIXELS; ++i) {
        const float samples = c->ink[i][3];
        F4 v = {0};
        parts[i] = 0;
        if (samples > 0) {
            // Of a full pixel nothing else is seen.
            v = c->ink[i] * (!c->left[i] || samples > SAMPLES ? 1 / samples : 1.f / SAMPLES);
            parts[i] = c->left[i] ? taken_parts(c->open[i]) : ~UINT64_C(0);
        }
        memcpy(ink[i], &v, sizeof v);
    }
    dust_lay(dust, tile, (const float(*)[4])ink, parts);
}

static bool paint_tile(void *arg, int tile, int slot)
{
    const Swarm *s = arg;
    Canvas *c = s->seat[slot].canvas;
    if (!c && !(c = s->seat[slot].canvas = mem_new(1, sizeof *c))) return false;
    bool any = false;
    for (const Sorted *t = s->last; t && !any; t = t->before) any = t->from[tile] < t->from[tile + 1];
    if (!any) return true;
    c->unfilled = PIXELS;
    c->debt = 0;
    c->veils = 0;
    c->mark = UINT32_MAX;
    c->missed = 0;
    c->sights = 0;
    for (int i = 0; i < SIGHTS; ++i) c->sight[i].key = 0;
    for (int i = 0; i < SIDE; ++i) c->free[i] = (1u << SIDE) - 1;
    memset(c->open, 255, sizeof c->open);
    memset(c->ink, 0, sizeof c->ink);
    for (int i = 0; i < PIXELS; ++i) c->left[i] = SAMPLES;
    for (const Sorted *t = s->last; t && c->unfilled; t = t->before) {
        // The next tile is mostly for this thread too.
        __builtin_prefetch(t->cell + t->from[tile + 1]);
        paint_list(s, c, t, tile);
    }
    hand_over(c, s->dust, tile);
    return true;
}

size_t swarm_add(Swarm *s, Sorted *t)
{
    if (!t) return s->waiting;
    t->before = s->last;
    s->last = t;
    return s->waiting += t->bytes;
}

// All that is painted is memory for what comes.
static void forget(Swarm *s)
{
    for (Sorted *t = s->last, *before; t; t = before) {
        before = t->before;
        t->before = s->spare;
        s->spare = t;
    }
    s->last = NULL;
    s->waiting = 0;
}

bool swarm_paint(Swarm *s, Pool *pool, Dust *dust)
{
    if (!s->last) return true;
    s->dust = dust;
    const bool ok = together(pool, s->tiles, paint_tile, s);
    forget(s);
    return ok;
}

// Each block of 4x4 samples has one of every sixteenth of the levels, and which of its samples
// that is differs from block to block. So a screen lets through the same part of the samples
// wherever a mark lies, and two that are moved against each other do so independently.
static void make_screens(uint16_t (*screen)[2 * GRID])
{
    enum { SIDES = 4, OF_ONE = SIDES * SIDES, BLOCKS = SAMPLES / OF_ONE };
    uint32_t dice = 1;
    Byte order[OF_ONE][BLOCKS];
    for (int k = 0; k < OF_ONE; ++k)
        for (int i = 0; i < BLOCKS; ++i) {
            const int j = (int)((dice = dice * 1664525u + 1013904223u) >> 8) % (i + 1);
            order[k][i] = order[k][j];
            order[k][j] = (Byte)i;
        }
    for (int block = 0; block < BLOCKS; ++block) {
        int place[OF_ONE];
        for (int i = 0; i < OF_ONE; ++i) {
            const int j = (int)((dice = dice * 1664525u + 1013904223u) >> 8) % (i + 1);
            place[i] = place[j];
            place[j] = i;
        }
        for (int k = 0; k < OF_ONE; ++k) {
            const int x = block % (GRID / SIDES) * SIDES + place[k] % SIDES;
            const int y = block / (GRID / SIDES) * SIDES + place[k] / SIDES;
            for (int level = k * BLOCKS + order[k][block] + 1; level <= LEVELS; ++level) {
                screen[level][y] |= (uint16_t)(1u << x);
                screen[level][y + GRID] |= (uint16_t)(1u << x);
            }
        }
    }
}

Swarm *swarm_new(int w, int h, Matrix page, int threads, Press *press)
{
    if (w <= 0 || h <= 0 || w > 255 * SIDE || h > 255 * SIDE) return NULL;
    Swarm *s = mem_zero(1, sizeof *s);
    if (!s) return NULL;
    s->w = w;
    s->h = h;
    s->across = (w + SIDE - 1) / SIDE;
    s->tiles = s->across * ((h + SIDE - 1) / SIDE);
    s->page = page;
    s->threads = threads;
    s->press = press;
    if (!(s->seat = mem_zero((size_t)threads, sizeof *s->seat))) {
        mem_free(s);
        return NULL;
    }
    make_screens(s->screen);
    // The bits of the line in reverse, and some pixels more so that nothing is below 0
    float *phase = (float *)s->phase;
    for (int i = 0; i < GRID; ++i) {
        int turned_round = 0;
        for (int b = 1; b < GRID; b *= 2) turned_round = 2 * turned_round + (i & b ? 1 : 0);
        phase[i] = PHASED * GRID + 1 - ((float)turned_round + .5f) / GRID;
    }
    return s;
}

void swarm_drop(Swarm *s)
{
    if (!s) return;
    forget(s);
    for (Sorted *t; (t = swarm_spare(s));) mem_free(t);
    for (int i = 0; i < s->threads; ++i) {
        mem_free(s->seat[i].canvas);
        mem_free(s->seat[i].bench.cell);
        mem_free(s->seat[i].bench.count);
        mem_free(s->seat[i].bench.point);
        mem_free(s->seat[i].bench.part);
        mem_free(s->seat[i].bench.opening);
    }
    mem_free(s->seat);
    mem_free(s);
}
