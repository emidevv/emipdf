// SPDX-License-Identifier: AGPL-3.0-or-later
#include "sweep.h"
#include "clip.h"
#include "rect.h"
#include <string.h>

#define MAX_EDGES 12000000

// Scan lines through paths which cross themselves all over. The crossings of
// a line need no sorting: add their windings up in cells of 1/32 pixel, and
// the running sum over the cells is the winding number everywhere. So a
// crossing costs one addition however many there are, and what cancels does
// so by itself. From line to line the places are shifted by fractions of a
// cell, so that upright edges are resolved finer than the cells.
enum { BAND = 16, COMBS = 4, ENOUGH = 4096, WIDTHS = 4, AHEAD = 12 };

typedef ClipEdge Edge;
typedef struct {
    double x, slope, from, to;
    int weight, next;
} Side;  // x in cells, at height from
// An edge through whole rows: where it meets the first line of a comb and how
// far it is from there to the next comb, in cells times 2^32.
typedef struct {
    int64_t at, step;
    int weight, last;
} Run;
typedef struct {
    Side *side;
    Run *run[WIDTHS];  // by the number of columns they meet
    int sides, side_cap, runs[WIDTHS], run_cap[WIDTHS];
    void *store, *more;
    Lines *cells;      // in the store
    Broad (*wide)[2];  // in more, if there are too many edges for them
    int *sum;          // cells of each pixel inside the path
} Scratch;
typedef struct {
    Edge *edges;
    Vertex *path;  // instead of these, see edge_at()
    int n, w, h, bands, longs;
    int *item, *tall;  // edges in at most two bands, by band, and the others
    size_t *start;
    double *load;  // edges side by side in each band, on average
    Scratch *scratch;
    Frame *im;
    Color color;
    Box clip;
    bool even, transpose;
    double alpha;
    float *cover;  // if given, receives the area instead of the frame
} Pass;

static int point_cmp(Point a, Point b)
{
    if (a.x != b.x) return a.x < b.x ? -1 : 1;
    return (a.y > b.y) - (a.y < b.y);
}

// An outline needs no list of its edges: edge i goes from vertex i to the next one.
// The last of a subpath goes back, and tells where to: the verb is ~ that vertex.
static bool close_edges(Path path, Vertex *v)
{
    for (int i = 0, start = 0; i < path.n; ++i) {
        if (!(fabs(v[i].p.x) <= 1e8 && fabs(v[i].p.y) <= 1e8)) return false;
        if (i + 1 < path.n && v[i + 1].verb != MOVE) continue;
        v[i].verb = (Verb)~start;
        start = i + 1;
    }
    return true;
}

static inline Edge edge_at(const Pass *p, int i)
{
    if (p->edges) return p->edges[i];
    const Vertex *v = p->path + i;
    int back = ~(int)v->verb;
    return (Edge){v->p, back >= 0 ? p->path[back].p : v[1].p, 1, 0};
}

static bool append_edge(Edge *e, int *n, Point a, Point b, int turn)
{
    if (!(fabs(a.x) <= 1e8 && fabs(a.y) <= 1e8 && fabs(b.x) <= 1e8 && fabs(b.y) <= 1e8)) return false;
    int order = point_cmp(a, b);
    if (order) e[(*n)++] = order < 0 ? (Edge){a, b, 1, turn} : (Edge){b, a, -1, turn};
    return true;
}

// Edges that meet all lines of a comb in at most so many columns, 0 for any
// number. A line of 16 additions takes as long as the vectors of 12 columns.
static inline void comb_runs(const Comb *c, Run *r, int n, int columns)
{
    const Lines line = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, shift = c->shift;
    Lines *cells = c->cells;
    for (int k = 0; k < n; ++k, ++r) {
        int at = (int)(r->at >> 24), d = (int)(r->step >> 28), z = at + (TEETH - 1) * d, from = (at < z ? at : z) >> 8;
        Lines *column = cells + from, cell = (line * (uint16_t)d + (uint16_t)(at - from * 256) + shift) >> 8;
        r->at += r->step;
        if (columns) {
            Lines w = (Lines){0} + (uint16_t)r->weight;
            for (int i = 0; i < columns; ++i) column[i] += (Lines)(cell == (uint16_t)i) & w;
        } else {
            uint16_t place[TEETH], w = (uint16_t)r->weight;
            cell = cell * TEETH + line;
            memcpy(place, &cell, sizeof place);
            for (int i = 0; i < TEETH; ++i) ((uint16_t *)column)[place[i]] += w;
        }
    }
}

// Let an edge run through all lines from one row to another. False if it leaves
// the clip on its way or is too flat.
static bool run_on(Scratch *s, Comb *c, const Side *e, int row, int last, int combs, bool *ok)
{
    double step = 1. / (combs * TEETH), dx = e->slope * step;
    double x = e->x + (row + .5 * step - e->from) * e->slope, z = x + (last + 1 - row) * e->slope - dx;
    double lo = x < z ? x : z, hi = x < z ? z : x;
    if (hi <= c->left) {
        x = lo = hi = c->left;
        dx = 0;
    }
    if (lo >= c->right) {
        x = lo = hi = c->right;
        dx = 0;
    }
    // Rounding may take it a little to the left.
    if (lo - (dx < 0 ? .0625 : 0) < c->left || hi > c->right || !(fabs(dx) < 15)) return false;
    double wide = fabs(dx) * (TEETH - 1);
    int k = wide <= 2 ? 0 : wide <= 6 ? 1 : wide <= 10 ? 2 : 3;
    if (s->runs[k] == s->run_cap[k]) {
        int cap = s->run_cap[k] ? 2 * s->run_cap[k] : 256;
        Run *v = mem_resize(s->run[k], (size_t)cap, sizeof *v);
        if (!v) {
            *ok = false;
            return true;
        }
        s->run[k] = v;
        s->run_cap[k] = cap;
    }
    s->run[k][s->runs[k]++] = (Run){(int64_t)(x * 4294967296.), (int64_t)(dx * (TEETH * 4294967296.)), e->weight, last};
    if ((int)lo - 1 < c->low) c->low = lo < 1 ? 0 : (int)lo - 1;
    if ((int)hi + 1 > c->high) c->high = (int)hi + 1;
    return true;
}

// Can these edges and those of the list from first on wind too often for the cells?
static bool crowded(const Scratch *s, int first)
{
    int64_t n = 0;
    for (int k = 0; k < WIDTHS; ++k) n += s->runs[k];
    if (n + s->sides <= CROWD) return false;
    for (int k = first; k >= 0; k = s->side[k].next) ++n;
    return n > CROWD;
}
static void crowd(const Scratch *s, Comb *c, int first)
{
    static const int columns[WIDTHS] = {4, 8, 12, 0};
    for (int k = 0; k < WIDTHS; ++k)
        for (int i = 0; i < s->runs[k]; i += CELL_MAX) {
            int left = s->runs[k] - i;
            comb_runs(c, s->run[k] + i, left < CELL_MAX ? left : CELL_MAX, columns[k]);
            comb_empty(c);
        }
    for (int k = first, n = 1; k >= 0; k = s->side[k].next, ++n) {
        const Side *e = s->side + k;
        comb_edge(c, e->x, e->slope, e->from, e->to, e->weight);
        if (n % CELL_MAX == 0) comb_empty(c);
    }
    comb_refill(c);
}

static bool tally_rows(void *ctx, int job, int slot)
{
    const Pass *p = ctx;
    Scratch *s = p->scratch + slot;
    // The rows of the band inside the clip, and those among them that are whole.
    int begin = job * BAND, end = begin + BAND;
    if (p->clip.y0 > begin) begin = (int)p->clip.y0;
    if (p->clip.y1 < end) end = (int)ceil(p->clip.y1);
    if (begin >= end) return true;
    int first = begin < p->clip.y0 ? begin + 1 : begin, last = end > p->clip.y1 ? end - 2 : end - 1;
    if (!s->sum) {
        s->cells = comb_cells(&s->store, p->w);
        s->sum = mem_new((size_t)p->w, sizeof *s->sum);
        if (!s->cells || !s->sum) return false;
    }
    Comb c = {.cells = s->cells, .left = p->clip.x0 * FINE, .right = p->clip.x1 * FINE, .low = INT32_MAX, .high = -1};
    size_t few = p->start[job + 1] - p->start[job], all = few + (size_t)p->longs;
    int combs = COMBS, head[BAND + 1];
    while (combs > 1 && p->load[job] * combs > ENOUGH) combs /= 2;
    for (int i = 0; i <= BAND; ++i) head[i] = -1;
    for (int i = 0; i < WIDTHS; ++i) s->runs[i] = 0;
    s->sides = 0;
    const Byte solid[3] = {channel(p->color.r), channel(p->color.g), channel(p->color.b)};
    bool ok = true;
    for (size_t i = 0; i < all; ++i) {
        const Edge e = edge_at(p, i < few ? p->item[p->start[job] + i] : p->tall[i - few]);
        if (i + AHEAD < few) {
            int next = p->item[p->start[job] + i + AHEAD];
            __builtin_prefetch(p->edges ? (const void *)(p->edges + next) : (const void *)(p->path + next));
        }
        Point a = e.p, b = e.q;
        int weight = e.weight;
        if (a.y > b.y) {
            Point t = a;
            a = b;
            b = t;
            weight = -weight;
        }
        if (a.y >= end || b.y <= begin) continue;
        double slope = (b.x - a.x) / (b.y - a.y);
        // All but level. At most one of the lines can meet it, and nobody can tell where.
        if (!(fabs(slope) < 1e12)) {
            a.x = .5 * (a.x + b.x);
            slope = 0;
        }
        Side side = {a.x * FINE, slope * FINE, a.y, b.y, weight, -1};
        if (a.y <= begin && b.y >= end && first == begin && last == end - 1 &&
            run_on(s, &c, &side, begin, last, combs, &ok))
            continue;
        if (s->sides == s->side_cap) {
            int cap = s->side_cap ? 2 * s->side_cap : 256;
            Side *v = mem_resize(s->side, (size_t)cap, sizeof *v);
            if (!v) return false;
            s->side = v;
            s->side_cap = cap;
        }
        int row = a.y > begin ? (int)a.y - begin : 0;
        side.next = head[row];
        head[row] = s->sides;
        s->side[s->sides++] = side;
    }
    for (int row = begin; ok && row < end; ++row) {
        double top = fmax(row, p->clip.y0), height = fmin(row + 1, p->clip.y1) - top;
        // Those which begin here at the latest and run on through whole rows.
        for (int i = head[row - begin], *link = head + (row - begin); i >= 0; i = *link) {
            Side *e = s->side + i;
            int to = (int)fmin(floor(e->to) - 1, last);
            if (e->from <= row && to >= row && row >= first && run_on(s, &c, e, row, to, combs, &ok)) {
                *link = e->next;
                if (e->to > to + 1 && to + 1 < end) {
                    e->next = head[to + 1 - begin];
                    head[to + 1 - begin] = i;
                }
            } else link = &e->next;
        }
        memset(s->sum, 0, (size_t)p->w * sizeof *s->sum);
        int from = 0, to = 0;
        const bool many = !p->even && crowded(s, head[row - begin]);
        if (many && !s->wide && !(s->wide = comb_wide(&s->more, p->w))) return false;
        c.wide = many ? s->wide : NULL;
        for (int i = 0; i < combs; ++i) {
            comb_set(&c, top, height, i, combs);
            if (many) crowd(s, &c, head[row - begin]);
            else {
                comb_runs(&c, s->run[0], s->runs[0], 4);
                comb_runs(&c, s->run[1], s->runs[1], 8);
                comb_runs(&c, s->run[2], s->runs[2], 12);
                comb_runs(&c, s->run[3], s->runs[3], 0);
                for (int k = head[row - begin]; k >= 0; k = s->side[k].next) {
                    const Side *e = s->side + k;
                    comb_edge(&c, e->x, e->slope, e->from, e->to, e->weight);
                }
            }
            if (c.high < 0) continue;
            from = c.low / FINE;
            to = c.high / FINE + 1 < p->w ? c.high / FINE + 1 : p->w;
            comb_sum(&c, s->sum, from, to, p->even);
        }
        const double share = height / (combs * TEETH * FINE) * (p->cover ? 1 : p->alpha);
        for (int x = from; x < to; ++x)
            if (s->sum[x]) {
                double a = s->sum[x] * share;
                size_t i = p->transpose ? (size_t)x * p->im->w + row : (size_t)row * p->im->w + x;
                if (p->cover) {
                    p->cover[i] = (float)a;
                    continue;
                }
                Byte *pixel = p->im->data + 3 * i;
                if (a >= 1) {
                    memcpy(pixel, solid, 3);
                    continue;
                }
                pixel[0] = channel((1 - a) * pixel[0] / 255.0 + a * p->color.r);
                pixel[1] = channel((1 - a) * pixel[1] / 255.0 + a * p->color.g);
                pixel[2] = channel((1 - a) * pixel[2] / 255.0 + a * p->color.b);
            }
        for (int i = head[row - begin], next; i >= 0; i = next) {
            next = s->side[i].next;
            if (s->side[i].to <= row + 1) continue;
            s->side[i].next = head[row + 1 - begin];
            head[row + 1 - begin] = i;
        }
        for (int k = 0; k < WIDTHS; ++k)
            for (int i = 0; i < s->runs[k];)
                if (s->run[k][i].last == row) s->run[k][i] = s->run[k][--s->runs[k]];
                else ++i;
    }
    return ok;
}

static void free_scratch(Scratch *s)
{
    mem_free(s->side);
    for (int i = 0; i < WIDTHS; ++i) mem_free(s->run[i]);
    mem_free(s->store);
    mem_free(s->more);
    mem_free(s->sum);
    *s = (Scratch){0};
}

// Which bands does an edge touch? None if it has no height there.
static inline bool bands_of(const Pass *p, const Edge *e, int *first, int *last)
{
    double lo = fmax(fmin(e->p.y, e->q.y), p->clip.y0), hi = fmin(fmax(e->p.y, e->q.y), p->clip.y1);
    if (!(lo < hi)) return false;
    *first = (int)lo / BAND;
    *last = ((int)ceil(hi) - 1) / BAND;
    return true;
}

static bool estimate(Pool *pool, Pass *p)
{
    p->bands = (p->h + BAND - 1) / BAND;
    p->start = mem_zero((size_t)p->bands + 2, sizeof *p->start);
    p->load = mem_zero((size_t)p->bands + 2, sizeof *p->load);
    p->tall = mem_new((size_t)p->n, sizeof *p->tall);
    bool ok = p->start && p->load && p->tall;
    int a, b;
    for (int i = 0; ok && i < p->n; ++i) {
        const Edge v = edge_at(p, i), *e = &v;
        if (!bands_of(p, e, &a, &b)) continue;
        // From the band where it begins to that behind its end, over its height.
        double share = b > a + 1 ? 1 : fabs(e->p.y - e->q.y) / (BAND * (b - a + 1));
        p->load[a] += share;
        p->load[b + 1] -= share;
        if (b > a + 1) p->tall[p->longs++] = i;
        else
            for (; a <= b; ++a) ++p->start[a + 2];
    }
    for (int i = 0; ok && i < p->bands; ++i) {
        p->start[i + 2] += p->start[i + 1];
        p->load[i + 1] += p->load[i];
    }
    ok = ok && (p->item = mem_new(p->start[p->bands + 1] + 1, sizeof *p->item));
    for (int i = 0; ok && i < p->n; ++i) {
        const Edge e = edge_at(p, i);
        if (bands_of(p, &e, &a, &b) && b <= a + 1)
            for (; a <= b; ++a) p->item[p->start[a + 1]++] = i;
    }
    ok = ok && parallel(pool, p->bands, tally_rows, p);
    for (int i = 0; i < pool_threads(pool); ++i) free_scratch(p->scratch + i);
    mem_free(p->start);
    mem_free(p->load);
    mem_free(p->item);
    mem_free(p->tall);
    return ok;
}

static void turn_pass(Pass *p)
{
    for (int i = 0; p->path && i < p->n; ++i) p->path[i].p = (Point){p->path[i].p.y, p->path[i].p.x};
    for (int i = 0; p->edges && i < p->n; ++i) {
        Edge e = p->edges[i];
        p->edges[i].p = (Point){e.p.y, e.p.x};
        p->edges[i].q = (Point){e.q.y, e.q.x};
    }
    p->w = p->im->h;
    p->h = p->im->w;
    p->clip = (Box){p->clip.y0, p->clip.x0, p->clip.y1, p->clip.x1};
}

// ---- Fans --------------------------------------------------------------
// String figures, hatchings and fine shading made of slivers are one path
// of thin convex loops, each a small step from the one before. A contour
// which returns to a recent vertex closes such a loop. Cutting it off there
// is exact, since winding numbers of the parts add up, and a stretch walked
// both ways vanishes. Convex loops turning the same way paint their
// union. For the other contours check the winding between crossings.
//
// A run of slivers in even steps is a fan. Across it the painted share is
// width over spacing at every height, so only the outline of the fan is
// integrated, exactly. Fans of one direction are disjoint or resolved on
// scan lines. Different directions meet in a lattice of crossings far finer
// than a pixel, where the open shares multiply. Two gratings which beat
// slowly against each other have no such lattice: the fan code then gives
// up and the ordinary sweep takes the whole path.
enum { TILE = 32, CLASSES = 16, FAN_MAX = 64, FAN_MIN = 8, SUBROWS = 4, LOOKBACK = 4 };
#define SLIVER 0.03125     // widest sliver in pixels, bounds the error of a fan's edge
#define STEP 0.5           // widest step between slivers
#define RIPPLE (1. / 256)  // tolerated unevenness of a fan from pixel to pixel
#define RISK 32            // tolerated doubt in a tile, in whole pixels
typedef float Lane __attribute__((vector_size(32)));
typedef int32_t Mask __attribute__((vector_size(32)));
enum { LANES = TILE / 8, SHARES = 16 };

typedef struct {
    Point a, b;
    double wa, wb;
} Sliver;  // from a to b, width at each
typedef struct {
    Point q[4];             // outline in (across, along): a0 b0 b1 a1
    double c0, s0, c1, s1;  // the two long sides, across = c+s*along
    double w0, w1, wmax;    // painted width of all slivers, w0+w1*along
    double from, to;        // mean ends
    int count, class;
    bool exact;  // too coarse for its mean share, drawn sliver by sliver
} Fan;
typedef struct {
    Matrix m;
    Path path;  // whole contours
    Sliver *sliver;
    uint64_t *key;  // centre-line digests
    int *sorted;    // indices grouped by digest share
    Byte *again;    // met before, in the order of sorted
    Edge *rest;
    Fan *fans;
    int slivers, cap, rests, rest_cap, n, fan_cap, sign, specks;
    int share[SHARES + 1];  // where each begins
} Weave;
typedef struct {
    Lane s[(TILE + 2) * LANES], a[(TILE + 2) * LANES];  // differences of ink and outline
    Lane e[(TILE + 2) * LANES];                         // ink of single slivers
    Lane open[2][TILE * LANES], sum[2][TILE * LANES], top[2][TILE * LANES];
    uint32_t mark[2][TILE];
    bool single;
    double risk;
} Cloth;
typedef struct {
    float from, to, left, right, full0, full1;
} Reach;  // along, across, whole width
typedef struct {
    const Fan *fans;
    const Reach *reach;
    int *start, *item;
    uint64_t *order;  // tiles with their fans above bit 32, busy ones first
    int across, down;
    const float *rest;
    Frame *im;
    Color color;
    double alpha;
    Box clip;
} Loom;

static inline double wedge(Point o, Point a, Point b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); }
static inline Point middle(Point a, Point b) { return (Point){.5 * (a.x + b.x), .5 * (a.y + b.y)}; }

static bool rest_loop(Weave *w, const Point *p, int n, int turn)
{
    if (w->rests + n > w->rest_cap) {
        int cap = w->rest_cap ? 2 * w->rest_cap : 1024;
        if (cap < w->rests + n) cap = w->rests + n;
        Edge *e = mem_resize(w->rest, (size_t)cap, sizeof *e);
        if (!e) return false;
        w->rest = e;
        w->rest_cap = cap;
    }
    for (int i = 0; i < n; ++i)
        if (!append_edge(w->rest, &w->rests, p[i], p[(i + 1) % n], turn)) return false;
    return true;
}

// Without the special cases of fmin and fmax, which cost a call on x86.
static inline double lower(double a, double b) { return a < b ? a : b; }
static inline double upper(double a, double b) { return a > b ? a : b; }

static inline double painted(const Fan *f, double v) { return lower(f->wmax, upper(0, f->w0 + f->w1 * v)); }

// The fan of an evenly spaced run of slivers.
static bool measure(const Sliver *s, int n, Fan *fan)
{
    const Sliver *t = s + n - 1;
    double wa = 0, wb = 0, k = n > 1 ? .5 / (n - 1) : 0;
    for (int i = 0; i < n; ++i) {
        wa += s[i].wa;
        wb += s[i].wb;
    }
    Point da = {(t->a.x - s->a.x) * k, (t->a.y - s->a.y) * k}, db = {(t->b.x - s->b.x) * k, (t->b.y - s->b.y) * k};
    Fan f = {.count = n,
             .q = {{s->a.x - da.x, s->a.y - da.y},
                   {s->b.x - db.x, s->b.y - db.y},
                   {t->b.x + db.x, t->b.y + db.y},
                   {t->a.x + da.x, t->a.y + da.y}}};
    Point a = middle(f.q[0], f.q[3]), b = middle(f.q[1], f.q[2]);
    double x = b.x - a.x, y = b.y - a.y;
    bool shallow = fabs(x) > fabs(y);
    double turn = shallow ? y / x : x / y;  // -1..1
    int c = (int)((turn + 1) * (CLASSES / 4));
    f.class = (c < CLASSES / 2 ? c : CLASSES / 2 - 1) + (shallow ? CLASSES / 2 : 0);
    if (shallow)
        for (int i = 0; i < 4; ++i) f.q[i] = (Point){f.q[i].y, f.q[i].x};
    if ((shallow ? x : y) < 0) {
        Point v = f.q[0];
        f.q[0] = f.q[1];
        f.q[1] = v;
        v = f.q[3];
        f.q[3] = f.q[2];
        f.q[2] = v;
        double u = wa;
        wa = wb;
        wb = u;
    }
    f.from = .5 * (f.q[0].y + f.q[3].y);
    f.to = .5 * (f.q[1].y + f.q[2].y);
    double h0 = f.q[1].y - f.q[0].y, h1 = f.q[2].y - f.q[3].y;
    if (!(h0 > 1 && h1 > 1)) return false;
    f.s0 = (f.q[1].x - f.q[0].x) / h0;
    f.s1 = (f.q[2].x - f.q[3].x) / h1;
    f.c0 = f.q[0].x - f.s0 * f.q[0].y;
    f.c1 = f.q[3].x - f.s1 * f.q[3].y;
    double sec = sqrt(1 + turn * turn);
    f.w1 = (wb - wa) * sec / (f.to - f.from);
    f.w0 = wa * sec - f.w1 * f.from;
    f.wmax = fmax(wa, wb) * sec;
    *fan = f;
    return true;
}

// A pixel holds a whole number of slivers and a bit. That bit makes its
// share differ from the mean by up to one sliver, less if they are oblique.
static double ripple(const Fan *f, double v)
{
    double wide = fabs(f->c1 - f->c0 + (f->s1 - f->s0) * v), paint = painted(f, v);
    if (paint >= wide) return 0;
    double lean = 3.14 * f->count * fabs(f->s0 + f->s1) * .5;
    return paint / f->count * (lean > wide ? wide / lean : 1);
}

static bool add_fan(Weave *w, const Sliver *s, int n)
{
    if (w->n == w->fan_cap) {
        int cap = w->fan_cap ? 2 * w->fan_cap : 256;
        Fan *f = mem_resize(w->fans, (size_t)cap, sizeof *f);
        if (!f) return false;
        w->fans = f;
        w->fan_cap = cap;
    }
    Fan *f = w->fans + w->n++;
    if (!measure(s, n, f)) return false;
    f->exact = n == 1;
    for (int i = 0; !f->exact && i <= 4; ++i) f->exact = ripple(f, f->from + (f->to - f->from) * i * .25) > RIPPLE;
    return true;
}

static bool add_run(Weave *w, const Sliver *s, int n)
{
    if (n >= FAN_MIN) return add_fan(w, s, n);
    for (int i = 0; i < n; ++i)
        if (!add_fan(w, s + i, 1)) return false;
    return true;
}

// A 64-bit digest of the end points finds repeated slivers.
static uint64_t digest(Point a, Point b)
{
    double v[4] = {a.x, a.y, b.x, b.y};
    uint64_t h = UINT64_C(0x9e3779b97f4a7c15), k;
    for (int i = 0; i < 4; ++i) {
        memcpy(&k, v + i, 8);
        h = (h ^ k) * UINT64_C(0xff51afd7ed558ccd);
        h ^= h >> 32;
    }
    return h ? h : 1;
}

static inline bool near_point(Point a, Point b, double r) { return fabs(a.x - b.x) <= r && fabs(a.y - b.y) <= r; }

static bool add_loop(Weave *w, const Point *p, int n)
{
    double t0 = wedge(p[0], p[1], p[2]), t1 = n == 4 ? wedge(p[0], p[2], p[3]) : 0;
    // Rounded coordinates can turn a microscopic loop around. Its ink is
    // too little to see either way, as long as there are not too many.
    if (fabs(t0) + fabs(t1) < 1e-7) return ++w->specks < 100000;
    int sign = t0 + t1 > 0 ? 1 : -1;
    if (n == 4)
        for (int i = 0; i < 4; ++i)
            if (!(sign * wedge(p[i], p[(i + 1) & 3], p[(i + 2) & 3]) >= 0)) return rest_loop(w, p, n, 0);
    double side[4];
    for (int i = 0; i < n; ++i) {
        Point q = p[i + 1 == n ? 0 : i + 1];
        side[i] = fabs(q.x - p[i].x) + fabs(q.y - p[i].y);
    }
    Sliver s;
    int k;
    if (n == 3) {
        k = side[0] <= side[1] ? side[0] <= side[2] ? 0 : 2 : side[1] <= side[2] ? 1 : 2;
        s.a = middle(p[k], p[(k + 1) % 3]);
        s.b = p[(k + 2) % 3];
    } else {
        k = side[0] + side[2] > side[1] + side[3];
        s.a = middle(p[k], p[k + 1]);
        s.b = middle(p[k + 2], p[(k + 3) & 3]);
        if (point_cmp(s.a, s.b) > 0) {
            k += 2;
            Point v = s.a;
            s.a = s.b;
            s.b = v;
        }
    }
    double x = s.b.x - s.a.x, y = s.b.y - s.a.y, len = sqrt(x * x + y * y);
    Point e = p[k], f = p[(k + 1) % n];
    s.wa = fabs((f.x - e.x) * y - (f.y - e.y) * x) / len;
    s.wb = 0;
    if (n == 4) {
        e = p[(k + 2) & 3];
        f = p[(k + 3) & 3];
        s.wb = fabs((f.x - e.x) * y - (f.y - e.y) * x) / len;
    }
    if (!(len >= 4 && fmax(s.wa, s.wb) <= SLIVER)) return rest_loop(w, p, n, sign);
    if (!w->sign) w->sign = sign;
    if (w->sign != sign) return false;
    if (w->slivers == w->cap) {
        int cap = w->cap ? 2 * w->cap : w->path.n / 4 + 16;
        Sliver *v = mem_resize(w->sliver, (size_t)cap, sizeof *v);
        if (v) w->sliver = v;
        uint64_t *key = mem_resize(w->key, (size_t)cap, sizeof *key);
        if (key) w->key = key;
        if (!v || !key) return false;
        w->cap = cap;
    }
    w->sliver[w->slivers] = s;
    w->key[w->slivers++] = digest(s.a, s.b);
    return true;
}

// Does s go on after a run of n slivers from r?
static bool goes_on(const Sliver *r, int n, const Sliver *s)
{
    double x = s->b.x - s->a.x, y = s->b.y - s->a.y, reach = lower(4, sqrt(x * x + y * y) * .125);
    if (n == FAN_MAX || !near_point(s->a, r->a, reach) || !near_point(s->b, r->b, reach) ||
        fabs(s->wa - r->wa) > r->wa * .0625 + 1e-6 || fabs(s->wb - r->wb) > r->wb * .0625 + 1e-6)
        return false;
    if (n == 1) return near_point(s->a, r->a, STEP) && near_point(s->b, r->b, STEP);
    Point da = {r[1].a.x - r->a.x, r[1].a.y - r->a.y}, db = {r[1].b.x - r->b.x, r[1].b.y - r->b.y};
    double ta = lower(SLIVER, .25 * (fabs(da.x) + fabs(da.y)) + 1e-5);
    double tb = lower(SLIVER, .25 * (fabs(db.x) + fabs(db.y)) + 1e-5);
    return near_point(s->a, (Point){r->a.x + n * da.x, r->a.y + n * da.y}, ta) &&
           near_point(s->b, (Point){r->b.x + n * db.x, r->b.y + n * db.y}, tb);
}

static bool add_contours(Weave *w, Path path, Matrix m)
{
    Point *v = mem_new((size_t)path.n + 1, sizeof *v);
    if (!v) return false;
    bool ok = true;
    // A stretch may hold twice the share of other loops that all have together.
    int n = 0, limit = w->path.n / 4 + 4096;
    for (int i = 0; ok && i <= path.n; ++i) {
        bool end = i == path.n || path.v[i].verb == MOVE;
        if (end && n && !(v[0].x == v[n - 1].x && v[0].y == v[n - 1].y)) {
            // An open contour is implicitly closed by a fill.
            Point first = v[0];
            v[n++] = first;
        }
        if (end) {
            if (n == 4 || n == 5) ok = add_loop(w, v, n - 1);
            else if (n > 5) ok = n - 1 <= limit - w->rests && rest_loop(w, v, n - 1, 0);
            n = 0;
            if (i == path.n) break;
        }
        Point p = map(m, path.v[i].p.x, path.v[i].p.y);
        if (!(fabs(p.x) < 1e8 && fabs(p.y) < 1e8) || path.v[i].verb == CONTROL) {
            ok = false;
            break;
        }
        int k = 1;
        while (k <= LOOKBACK && k <= n && !(v[n - k].x == p.x && v[n - k].y == p.y)) ++k;
        if (k <= LOOKBACK && k <= n) {
            if (k > 2) ok = add_loop(w, v + n - k, k);
            n -= k - 1;
        } else v[n++] = p;
        if (w->rests > limit) ok = false;
    }
    mem_free(v);
    return ok;
}

// Long paths are cut up between contours, always at the same places.
enum { STRETCH = 1 << 15 };
typedef struct {
    Weave *w;
    int count;
} Stretches;

static bool cut_loops(void *arg, int job, int slot)
{
    (void)slot;
    // Work on a copy: neighbours share cache lines.
    Weave *to = ((Stretches *)arg)->w + job, w = *to;
    bool curves = false;
    for (int i = 0; i < w.path.n; ++i)
        if (w.path.v[i].verb == CONTROL) {
            curves = true;
            break;
        }
    Builder flat = {0};
    bool ok = curves ? flatten_fill(&flat, w.path, w.m, 1. / 32) && flat.n <= 2 * w.path.n + 4096 &&
                           add_contours(&w, view_path(&flat), IDENTITY)
                     : add_contours(&w, w.path, w.m);
    clear_path(&flat);
    if (ok) {
        w.sorted = mem_new((size_t)w.slivers + 1, sizeof *w.sorted);
        w.again = mem_new((size_t)w.slivers + 1, 1);
        ok = w.sorted && w.again;
    }
    if (ok) {
        int at[SHARES + 1] = {0};
        for (int i = 0; i < w.slivers; ++i) ++at[(w.key[i] >> 60) + 1];
        for (int i = 0; i < SHARES; ++i) at[i + 1] += at[i];
        memcpy(w.share, at, sizeof at);
        for (int i = 0; i < w.slivers; ++i) w.sorted[at[w.key[i] >> 60]++] = i;
    }
    *to = w;
    return ok;
}

// Repeated slivers paint nothing new under the nonzero rule, wherever they
// are in the path. Each job looks after its share of all digests.
static bool find_repeats(void *arg, int job, int slot)
{
    (void)slot;
    const Stretches *l = arg;
    size_t n = 0, size = 64;
    for (int k = 0; k < l->count; ++k) n += (size_t)(l->w[k].share[job + 1] - l->w[k].share[job]);
    while (size < 2 * n) size *= 2;
    typedef struct {
        uint64_t key;
        const Sliver *sliver;
    } Seen;
    Seen *seen = mem_zero(size, sizeof *seen);
    if (!seen) return false;
    for (int k = 0; k < l->count; ++k)
        for (int i = l->w[k].share[job]; i < l->w[k].share[job + 1]; ++i) {
            int index = l->w[k].sorted[i];
            uint64_t h = l->w[k].key[index];
            const Sliver *s = l->w[k].sliver + index;
            size_t j = h & (size - 1);
            while (seen[j].sliver && seen[j].key != h) j = (j + 1) & (size - 1);
            const Sliver *old = seen[j].sliver;
            // A shared centre line does not imply identical coverage.
            // Leave ambiguous overlaps to the ordinary sweep.
            if (old && (old->wa != s->wa || old->wb != s->wb || old->a.x != s->a.x || old->a.y != s->a.y ||
                        old->b.x != s->b.x || old->b.y != s->b.y)) {
                mem_free(seen);
                return false;
            }
            l->w[k].again[i] = old != NULL;
            seen[j] = (Seen){h, s};
        }
    mem_free(seen);
    return true;
}

static bool form_fans(void *arg, int job, int slot)
{
    (void)slot;
    Weave *to = ((Stretches *)arg)->w + job, w = *to;
    Sliver *s = w.sliver;
    int n = 0, first = 0;
    bool ok = true;
    for (int i = 0; ok && i < w.slivers; ++i)
        if (!w.again[w.share[w.key[i] >> 60]++]) {
            s[n] = s[i];
            if (n > first && !goes_on(s + first, n - first, s + n)) {
                ok = add_run(&w, s + first, n - first);
                first = n;
            }
            ++n;
        }
    ok = ok && add_run(&w, s + first, n - first);
    *to = w;
    return ok;
}

static void drop_stretches(Stretches *l)
{
    for (int k = 0; k < l->count; ++k) {
        Weave *w = l->w + k;
        mem_free(w->sliver);
        mem_free(w->key);
        mem_free(w->sorted);
        mem_free(w->again);
        mem_free(w->rest);
        mem_free(w->fans);
    }
    mem_free(l->w);
}

static bool find_fans(Pool *pool, Stretches *l, Matrix m, Path path)
{
    l->w = mem_zero((size_t)path.n / STRETCH + 1, sizeof *l->w);
    if (!l->w) return false;
    for (int i = 0; i < path.n;) {
        int end = path.n - i > STRETCH ? i + STRETCH : path.n;
        while (end < path.n && path.v[end].verb != MOVE) ++end;
        l->w[l->count++] = (Weave){.m = m, .path = {path.v + i, end - i}};
        i = end;
    }
    if (!parallel(pool, l->count, cut_loops, l)) return false;
    int n = 0, sign = 0, specks = 0, rests = 0;
    for (int k = 0; k < l->count; ++k) {
        Weave *w = l->w + k;
        if (sign && w->sign && w->sign != sign) return false;
        if (w->sign) sign = w->sign;
        n += w->slivers;
        rests += w->rests;
        specks += w->specks;
    }
    if (!n || specks > 100000 || rests > path.n / 8 + 4096) return false;
    // Not worth waking anybody for a single stretch.
    return parallel(l->count > 1 ? pool : NULL, SHARES, find_repeats, l) && parallel(pool, l->count, form_fans, l);
}

static inline void put(Cloth *c, int row, double x, float ink, float area)
{
    int i = (int)x;
    float k = (float)(x - i);
    float *s = (float *)c->s + (size_t)i * TILE + row, *a = (float *)c->a + (size_t)i * TILE + row;
    s[0] += ink * (1 - k);
    s[TILE] += ink * k;
    a[0] += area * (1 - k);
    a[TILE] += area * k;
}

// One side of an outline between two heights of a row, from x to z.
static inline void slope(Cloth *c, int row, double x, double z, double share, double height)
{
    if (z < x) {
        double t = x;
        x = z;
        z = t;
    }
    if (x >= TILE) return;
    if (z <= 0) {
        put(c, row, 0, (float)(share * height), (float)height);
        return;
    }
    if (x >= 0 && (int)x == (int)z) {
        put(c, row, (x + z) * .5, (float)(share * height), (float)height);
        return;
    }
    double k = height / (z - x);
    if (x < 0) {
        put(c, row, 0, (float)(-x * k * share), (float)(-x * k));
        x = 0;
    }
    if (z > TILE) z = TILE;
    while (x < z) {
        double e = fmin((int)x + 1, z), h = (e - x) * k;
        put(c, row, (x + e) * .5, (float)(share * h), (float)h);
        x = e;
    }
}

static inline void hair(Lane *to, int row, double x, float area)
{
    int i = (int)x;
    float k = (float)(x - i), *s = (float *)to + (size_t)i * TILE + row;
    s[0] += area * (1 - k);
    s[TILE] += area * k;
}

// Every sliver of a fan in one row, with its own area.
static void lay_slivers(Cloth *c, const Fan *f, int row, double u0, double v)
{
    Lane *to = f->count == 1 ? c->e : c->s;
    if (f->count == 1) c->single = true;
    const Point *q = f->q;
    for (int i = 0; i < f->count; ++i) {
        double t = (i + .5) / f->count;
        double from = fmax(v, q[0].y + (q[3].y - q[0].y) * t), end = fmin(v + 1, q[1].y + (q[2].y - q[1].y) * t);
        if (end <= from) continue;
        double lean = f->s0 + (f->s1 - f->s0) * t, w = painted(f, .5 * (from + end)) / f->count;
        double x = f->c0 + (f->c1 - f->c0) * t + lean * from - u0 - .5 * w, z = x + lean * (end - from);
        if (z < x) {
            double y = x;
            x = z;
            z = y;
        }
        // The area of a sliver is that of its middle line, w wide.
        double k = z > x ? (end - from) / (z - x) : 0;
        while (x < TILE) {
            double e = fmin(floor(x) + 1, z), h = k ? (e - x) * k : end - from, p = .5 * (x + e);
            if (p > -1) {
                // From p to p+w, in at most two pixels to the right.
                hair(to, row, fmax(0, p), (float)h);
                hair(to, row, fmin(TILE, fmax(0, p + w)), (float)-h);
            }
            if (e >= z) break;
            x = e;
        }
    }
}

static void lay_fan(Cloth *c, const Fan *f, double u0, double v0, uint32_t *mark)
{
    int first = (int)fmax(0, floor(fmin(f->q[0].y, f->q[3].y) - v0));
    int last = (int)fmin(TILE, ceil(fmax(f->q[1].y, f->q[2].y) - v0));
    double full0 = fmax(f->q[0].y, f->q[3].y), full1 = fmin(f->q[1].y, f->q[2].y);
    for (int r = first; r < last; ++r) {
        double v = v0 + r;
        double a = f->c0 + f->s0 * v - u0, b = a + f->s0, d = f->c1 + f->s1 * v - u0, e = d + f->s1;
        if (fmax(fmax(a, b), fmax(d, e)) < -1 || fmin(fmin(a, b), fmin(d, e)) > TILE + 1) continue;
        double wide = .5 * (d + e - a - b), paint = painted(f, v + .5);
        double sign = wide < 0 ? -1 : 1;
        wide *= sign;
        bool exact = f->count == 1 || (f->exact && paint < wide);
        if (exact) lay_slivers(c, f, r, u0, v);
        if (f->count == 1) continue;
        if (paint >= wide) {
            // The slivers touch: a solid ribbon, where the fan folds over.
            double grow = .5 * (paint - wide) / f->count;
            double lo = sign < 0 ? .5 * (d + e) : .5 * (a + b), hi = lo + wide + grow;
            lo -= grow;
            double h = fmin(v + 1, f->to) - fmax(v, f->from);
            if (h <= 0 || !paint) continue;
            double lean = .25 * (f->s0 + f->s1);
            slope(c, r, lo - lean, lo + lean, 1, h);
            slope(c, r, hi - lean, hi + lean, 1, -h);
            int from = (int)fmax(0, lo - 1), to = (int)fmin(TILE - 1, hi + 1);
            if (from <= to) mark[r] |= (UINT32_MAX >> (31 - (to - from))) << from;
            continue;
        }
        double share = exact ? 0 : paint / wide;
        if (v >= full0 && v + 1 <= full1) {
            slope(c, r, a, b, share, sign);
            slope(c, r, d, e, share, -sign);
            continue;
        }
        for (int i = 0; i < 4; ++i) {
            Point p = f->q[i], q = f->q[(i + 1) & 3];
            double h = q.y > p.y ? 1 : -1;
            if (h < 0) {
                Point t = p;
                p = q;
                q = t;
            }
            double y0 = fmax(v, p.y), y1 = fmin(v + 1, q.y);
            if (y0 >= y1) continue;
            double k = (q.x - p.x) / (q.y - p.y), x = p.x - u0 - k * p.y;
            slope(c, r, x + k * y0, x + k * y1, share, sign * h * (y1 - y0));
        }
    }
}

// Add up one direction class and multiply its open share into the tile.
// Where outlines overlap, or several share-rich outlines end in the same
// pixel, the sums say too little and the pixel is resolved on scan lines.
static void lay_class(Cloth *c, int side, uint32_t *mark)
{
    Lane s[LANES] = {{0}}, a[LANES] = {{0}}, e[LANES] = {{0}}, risk = {0};
    const Lane one = (Lane){0} + 1, none = {0}, limit = one * 1.015625f;
    for (int x = 0; x < TILE; ++x)
        for (int j = 0; j < LANES; ++j) {
            int i = x * LANES + j;
            s[j] += c->s[i];
            a[j] += c->a[i];
            Lane left = one - s[j], gap = one - a[j];
            if (c->single) {
                // Single slivers rarely overlap others of their class.
                e[j] += c->e[i];
                risk += e[j] * (s[j] + e[j]);
                left -= e[j];
            }
            left = (Lane)((Mask)left & (left > none));
            gap = (Lane)((Mask)gap & (gap > none));
            c->open[side][i] *= left;
            Lane q = s[j] * gap;
            c->sum[side][i] += q;
            Mask more = q > c->top[side][i];
            c->top[side][i] = (Lane)(((Mask)q & more) | ((Mask)c->top[side][i] & ~more));
            Mask over = a[j] > limit;
            for (int k = 0; k < 8; ++k) mark[j * 8 + k] |= (uint32_t)(over[k] & 1) << x;
        }
    memset(c->s, 0, sizeof c->s);
    memset(c->a, 0, sizeof c->a);
    if (c->single) {
        memset(c->e, 0, sizeof c->e);
        for (int k = 0; k < 8; ++k) c->risk += risk[k];
        c->single = false;
    }
}

// A stretch of a scan line inside a fan. Lengthwise the share varies.
typedef struct {
    double lo, hi;
} Chord;
typedef struct {
    float lo, hi, ink;
    int id;
} Strip;  // of a scan line, in pixels of the tile
typedef struct {
    float share, gx, gy;
} Grating;  // at one point
typedef struct {
    Strip *solid, *part;
    Grating *beat, *here;
    int *near;
} Bench;
enum { CELLS = 8 };  // to a pixel along a scan line, one lane each

// The stretches of a scan line inside a fan, two if it cuts both lobes of
// a folded one. across: the line runs across the slivers, at height t.
static int chords(const Fan *f, bool across, double t, Chord *c)
{
    double x[4];
    int n = 0;
    for (int i = 0; i < 4; ++i) {
        Point p = f->q[i], q = f->q[(i + 1) & 3];
        if (!across) {
            p = (Point){p.y, p.x};
            q = (Point){q.y, q.x};
        }
        if ((p.y > t) == (q.y > t)) continue;
        double z = p.x + (q.x - p.x) * ((t - p.y) / (q.y - p.y));
        int j = n++;
        while (j && x[j - 1] > z) {
            x[j] = x[j - 1];
            --j;
        }
        x[j] = z;
    }
    for (int i = 0; i < n / 2; ++i) c[i] = (Chord){x[2 * i], x[2 * i + 1]};
    return n / 2;
}

// A grating at height v: its open share and its spatial frequency, in
// cycles along x and y.
static inline Grating grating(const Fan *f, double v)
{
    double wide = f->c1 - f->c0 + (f->s1 - f->s0) * v, paint = painted(f, v);
    float k = (float)(f->count / wide), lean = -.5f * (float)(f->s0 + f->s1) * k;
    bool steep = f->class < CLASSES / 2;
    return (Grating){paint >= fabs(wide) ? 0 : (float)(1 - paint / fabs(wide)), steep ? k : lean, steep ? lean : k};
}

// Two gratings overlap in the product of their shares if their crossings
// or beats are fine. Otherwise the overlap can be anything up to the
// smaller share. Its mean over a pixel with g beats falls off as 1/(pi g).
static inline float doubt(Grating p, Grating q, float worst)
{
    float most = p.share < q.share ? (1 - q.share) * p.share : (1 - p.share) * q.share;
    if (most <= worst || most < 1.f / 256) return worst;
    float r = p.gx - q.gx, s = p.gy - q.gy, t = p.gx + q.gx, u = p.gy + q.gy;
    float a = r * r + s * s, b = t * t + u * u, beats = 9.86f * (a < b ? a : b);
    if (beats <= 1) return most;
    return most * most <= worst * worst * beats ? worst : most / sqrtf(beats);
}

static const Lane offsets = {0, 1, 2, 3, 4, 5, 6, 7};

static inline Lane choose(Mask test, Lane yes, Lane no) { return (Lane)(((Mask)yes & test) | ((Mask)no & ~test)); }

// Take a solid strip out of the open cells.
static inline void hide(Lane *cell, int from, int to, Strip s)
{
    float lo = s.lo * CELLS, hi = s.hi * CELLS;
    from = s.lo > (float)from ? (int)s.lo : from;
    to = s.hi < (float)to ? (int)s.hi + 1 : to;
    for (int x = from; x < to; ++x) {
        Lane p = offsets + (float)(x * CELLS), q = p + 1;
        Lane a = choose(p < lo, (Lane){0} + lo, p);
        Lane b = choose(q > hi, (Lane){0} + hi, q);
        cell[x] -= (Lane)((Mask)(b - a) & (b > a));
    }
}

// Sample the uncovered length of each cell. The solid strips are disjoint
// and ordered. Jump over each one we meet. Only the cell where it ends
// can have any open length after it.
static inline void sample_gaps(Lane *spot, const Lane *cell, int lo, int hi, const Strip *s, int n, float shift)
{
    for (int x = lo; x < hi; ++x) spot[x] = offsets + (float)(x * CELLS) + cell[x] * shift;
    for (int i = 0; i < n; ++i) {
        if (!(s[i].hi > (float)lo && s[i].hi < (float)hi)) continue;
        float edge = s[i].hi * CELLS;
        int k = (int)edge, x = k / CELLS, j = k % CELLS;
        float a = fmaxf((float)k, s[i].lo * CELLS);
        if (spot[x][j] >= a) spot[x][j] += edge - a;
    }
}

// Multiply the open share of the cells whose sample a strip covers, so that
// neighbours never overlap. Its ink is constant or (w0+w1*x)/(d0+d1*x), at
// most top/(d0+d1*x).
static inline void fade(Lane *cell, int from, int to, Strip s, const Lane *spot, const float *w, const float *d,
                        float top)
{
    float lo = s.lo * CELLS, hi = s.hi * CELLS;
    from = s.lo > (float)from ? (int)s.lo : from;
    to = s.hi < (float)to ? (int)s.hi + 1 : to;
    for (int x = from; x < to; ++x) {
        Lane p = spot[x], ink = (Lane){0} + s.ink;
        if (w) {
            Lane paint = w[0] + w[1] * p;
            Lane wide = (Lane)((Mask)(d[0] + d[1] * p) & INT32_MAX);
            paint = (Lane)((Mask)paint & (paint > 0));
            paint = choose(paint < top, paint, (Lane){0} + top);
            ink = paint / wide;
            ink = choose(ink < 1, ink, (Lane){0} + 1);
        }
        cell[x] *= 1 - (Lane)((Mask)ink & (p >= lo) & (p < hi));
    }
}

// Resolve marked pixels of one row (or column) on several scan lines. The
// first of the fans run across it, up to some split. Solid ribbons are
// joined. The gratings only matter in the gaps they leave.
static void untangle(const Loom *l, const Bench *w, const int *item, int split, int n, bool column, int u0, int line,
                     uint32_t mask, float *open, double *risk)
{
    int lo = __builtin_ctz(mask), hi = 32 - __builtin_clz(mask), m = 0, *near = w->near;
    Strip *solid = w->solid, *part = w->part;
    double from = u0 + lo, to = u0 + hi;
    int rows = SUBROWS;
    for (int i = column ? split : 0, end = column ? n : split; i < end; ++i) {
        const Reach *r = l->reach + item[i];
        if (r->to <= line || r->from >= line + 1) continue;
        const Fan *f = l->fans + item[i];
        double p = f->c0 + f->s0 * line, q = f->c1 + f->s1 * line;
        double a = lower(lower(p, p + f->s0), lower(q, q + f->s1)) - SLIVER;
        double b = upper(upper(p, p + f->s0), upper(q, q + f->s1)) + SLIVER;
        if (!(a < to && b > from)) continue;
        near[m++] = item[i];
        // A fan that starts or ends here can cross most of a pixel
        // between two scan lines, even if its sides are nearly upright.
        if (rows < 32 && (r->full0 > line || r->full1 < line + 1)) {
            double t = lower(r->to, upper(r->from, line + .5));
            double width = fabs(f->c1 - f->c0 + (f->s1 - f->s0) * t);
            // For a step of height h, midpoint error is at most h / (2 * rows).
            double ink = painted(f, t);
            while (rows < 32 && width * rows < 32 * ink) rows *= 2;
        }
    }
    int along = m;
    for (int i = column ? 0 : split, end = column ? split : n; i < end; ++i) {
        const Reach *r = l->reach + item[i];
        if (r->right > line && r->left < line + 1 && r->from < to && r->to > from) near[m++] = item[i];
    }
    Lane sum[TILE], cell[TILE], spot[TILE];
    memset(sum + lo, 0, (size_t)(hi - lo) * sizeof *sum);
    for (int k = 0; k < rows; ++k) {
        double t = line + (k + .5) / rows;
        int solids = 0, count = 0, joined = 0;
        for (int i = 0; i < along; ++i) {
            const Fan *f = l->fans + near[i];
            const Reach *r = l->reach + near[i];
            if (t <= r->from || t >= r->to) continue;
            Chord e[2] = {{f->c0 + f->s0 * t, f->c1 + f->s1 * t}};
            int parts = 1;
            if (e->hi < e->lo) e[0] = (Chord){e->hi, e->lo};
            double wide = e->hi - e->lo, paint = painted(f, t), grow = 0;
            if (!(t > r->full0 && t < r->full1)) parts = chords(f, true, t, e);
            // Touching slivers paint half a sliver beyond their middle lines.
            if (paint >= wide) grow = .5 * (paint - wide) / f->count;
            while (parts--) {
                Strip v = {(float)(e[parts].lo - grow - u0), (float)(e[parts].hi + grow - u0), 1, near[i]};
                if (v.hi <= (float)lo || v.lo >= (float)hi) continue;
                if (paint < wide) {
                    v.ink = (float)(paint / wide);
                    part[count++] = v;
                    continue;
                }
                int j = solids++;
                while (j && solid[j - 1].lo > v.lo) {
                    solid[j] = solid[j - 1];
                    --j;
                }
                solid[j] = v;
            }
        }
        for (int i = 0; i < solids; ++i) {
            if (joined && solid[i].lo <= solid[joined - 1].hi) {
                if (solid[joined - 1].hi < solid[i].hi) solid[joined - 1].hi = solid[i].hi;
            } else solid[joined++] = solid[i];
        }
        if (joined && solid[0].lo <= (float)lo && solid[0].hi >= (float)hi) continue;
        // Stagger the samples within a cell in bit-reversed order.
        int reversed = 0;
        for (int bit = 1; bit < rows; bit <<= 1) reversed = 2 * reversed + ((k & bit) != 0);
        const float shift = ((float)reversed + .5f) / (float)rows;
        for (int x = lo; x < hi; ++x) cell[x] = (Lane){0} + 1;
        for (int i = 0; i < joined; ++i) hide(cell, lo, hi, solid[i]);
        if (count || m > along) sample_gaps(spot, cell, lo, hi, solid, joined, shift);
        for (int i = 0; i < count; ++i) fade(cell, lo, hi, part[i], spot, NULL, NULL, 0);
        int across = count;
        for (int i = along; i < m; ++i) {
            const Fan *f = l->fans + near[i];
            Chord e[2];
            int parts = chords(f, false, t, e);
            if (!parts) continue;
            double at = u0, d0 = f->c1 - f->c0, d1 = f->s1 - f->s0;
            const float paint[2] = {(float)(f->w0 + f->w1 * at), (float)(f->w1 / CELLS)};
            const float wide[2] = {(float)(d0 + d1 * at), (float)(d1 / CELLS)};
            while (parts--) {
                Strip v = {(float)(e[parts].lo - u0), (float)(e[parts].hi - u0), 0, near[i]};
                if (v.hi <= (float)lo || v.lo >= (float)hi) continue;
                fade(cell, lo, hi, v, spot, paint, wide, (float)f->wmax);
                part[count++] = v;
            }
        }
        for (int x = lo; x < hi; ++x) sum[x] += cell[x];
        if (k != rows / 2) continue;
        // One scan line and every other pixel are enough to judge.
        for (int i = 0; i < across; ++i) w->beat[i] = grating(l->fans + part[i].id, t);
        for (int x = lo + ((lo ^ line) & 1); x < hi; x += 2) {
            float p = x + .5f, worst = 0;
            int a = 0;
            if (!(mask >> x & 1) || !(((const float *)(cell + x))[CELLS / 2] > 0)) continue;
            for (int i = 0; i < count; ++i) {
                if (p < part[i].lo || p >= part[i].hi) continue;
                Grating g = i < across ? w->beat[i] : grating(l->fans + part[i].id, u0 + x + .5);
                for (int j = 0; j < a; ++j) worst = doubt(g, w->here[j], worst);
                w->here[a++] = g;
            }
            *risk += 2 * worst;
        }
    }
    for (int x = lo; x < hi; ++x)
        if (mask >> x & 1) {
            const float *c = (const float *)(sum + x);
            float all = 0;
            for (int j = 0; j < CELLS; ++j) all += c[j];
            open[x] = all > 0 ? all * (1.f / (float)(CELLS * rows)) : 0;
        }
}

static int busier(const void *p, const void *q)
{
    uint64_t a = *(const uint64_t *)p, b = *(const uint64_t *)q;
    return (a < b) - (a > b);
}

static bool weave_tile(void *arg, int job, int slot)
{
    (void)slot;
    const Loom *l = arg;
    int index = (int)(uint32_t)l->order[job], n = l->start[index + 1] - l->start[index];
    if (!n && !l->rest) return true;
    const int *item = l->item + l->start[index];
    int x0 = index % l->across * TILE, y0 = index / l->across * TILE;
    int w = l->im->w - x0 < TILE ? l->im->w - x0 : TILE, h = l->im->h - y0 < TILE ? l->im->h - y0 : TILE;
    Cloth cloth, *c = &cloth;
    memset(c, 0, sizeof *c);
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < TILE * LANES; ++i) c->open[k][i] = (Lane){0} + 1;
    for (int i = 0; i < n;) {
        int class = l->fans[item[i]].class, side = class >= CLASSES / 2;
        for (; i < n && l->fans[item[i]].class == class; ++i)
            lay_fan(c, l->fans + item[i], side ? y0 : x0, side ? x0 : y0, c->mark[side]);
        lay_class(c, side, c->mark[side]);
    }
    const float *o0 = (const float *)c->open[0], *o1 = (const float *)c->open[1];
    float open[TILE][TILE], flip[TILE][TILE];
    for (int y = 0; y < TILE; ++y)
        for (int x = 0; x < TILE; ++x) open[y][x] = o0[x * TILE + y] * o1[y * TILE + x];
    // Outlines ending together in a pixel need their common geometry.
    const float *s0 = (const float *)c->sum[0], *s1 = (const float *)c->sum[1];
    const float *t0 = (const float *)c->top[0], *t1 = (const float *)c->top[1];
    uint32_t row[TILE] = {0}, col[TILE] = {0};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int i = x * TILE + y, j = y * TILE + x;
            bool steep = c->mark[0][y] >> x & 1, flat = c->mark[1][x] >> y & 1;
            if (!steep && !flat) {
                if (open[y][x] < 1.f / 256) continue;
                float top = t0[i] > t1[j] ? t0[i] : t1[j];
                if (s0[i] + s1[j] - top <= 1.f / 64) continue;
                steep = t0[i] >= t1[j];
            }
            if (steep) row[y] |= UINT32_C(1) << x;
            else col[x] |= UINT32_C(1) << y;
        }
    double risk = c->risk;
    if (n) {
        Bench b = {.solid = mem_new((size_t)n * 2, 2 * sizeof *b.solid + 2 * sizeof *b.beat + sizeof *b.near)};
        if (!b.solid) return false;
        b.part = b.solid + 2 * n;
        b.beat = (Grating *)(b.part + 2 * n);
        b.here = b.beat + 2 * n;
        b.near = (int *)(b.here + 2 * n);
        int split = 0;
        while (split < n && l->fans[item[split]].class < CLASSES / 2) ++split;
        for (int y = 0; y < h; ++y)
            if (row[y]) untangle(l, &b, item, split, n, false, x0, y0 + y, row[y], open[y], &risk);
        for (int x = 0; x < w; ++x)
            if (col[x]) {
                untangle(l, &b, item, split, n, true, y0, x0 + x, col[x], flip[x], &risk);
                for (int y = 0; y < h; ++y)
                    if (col[x] >> y & 1) open[y][x] = flip[x][y];
            }
        mem_free(b.solid);
    }
    if (risk > RISK) return false;
    for (int y = 0; y < h; ++y) {
        double high = fmin(y0 + y + 1, l->clip.y1) - fmax(y0 + y, l->clip.y0);
        if (high <= 0) continue;
        Byte *pixel = l->im->data + 3 * ((size_t)(y0 + y) * l->im->w + x0);
        for (int x = 0; x < w; ++x, pixel += 3) {
            double left = open[y][x];
            if (l->rest) left *= 1 - l->rest[(size_t)(y0 + y) * l->im->w + x0 + x];
            if (left >= 1) continue;
            double wide = fmin(x0 + x + 1, l->clip.x1) - fmax(x0 + x, l->clip.x0);
            if (wide <= 0) continue;
            double a = (1 - left) * wide * high * l->alpha;
            pixel[0] = channel((1 - a) * pixel[0] / 255.0 + a * l->color.r);
            pixel[1] = channel((1 - a) * pixel[1] / 255.0 + a * l->color.g);
            pixel[2] = channel((1 - a) * pixel[2] / 255.0 + a * l->color.b);
        }
    }
    return true;
}

// Visit the tiles a fan can touch. Without a list only count them.
static bool spread(const Loom *l, const Fan *f, int id, int *count, int *item, int *budget)
{
    bool flat = f->class >= CLASSES / 2;
    int along = flat ? l->across : l->down, wide = flat ? l->down : l->across;
    double lo = fmin(f->q[0].y, f->q[3].y), hi = fmax(f->q[1].y, f->q[2].y);
    int from = (int)fmax(0, floor(lo / TILE)), to = (int)fmin(along - 1., floor(hi / TILE));
    for (int j = from; j <= to; ++j) {
        double a = fmax(lo, j * TILE), b = fmin(hi, (j + 1) * TILE);
        double p = f->c0 + f->s0 * a, q = f->c0 + f->s0 * b, r = f->c1 + f->s1 * a, s = f->c1 + f->s1 * b;
        double left = floor((fmin(fmin(p, q), fmin(r, s)) - 1) / TILE),
               right = floor((fmax(fmax(p, q), fmax(r, s)) + 1) / TILE);
        if (!(left < wide && right >= 0)) continue;
        int x = (int)fmax(0, left), z = (int)fmin(wide - 1., right);
        if (!item && (*budget -= z - x + 1) < 0) return false;
        for (; x <= z; ++x) {
            int tile = flat ? x * l->across + j : j * l->across + x;
            if (item) item[count[tile]++] = id;
            else ++count[tile];
        }
    }
    return true;
}

// A return along the same bridge is common after removing small
// loops. Equal endpoints in opposite directions cancel exactly.
static int edge_order(const void *p, const void *q)
{
    const Edge *a = p, *b = q;
    int k = point_cmp(a->p, b->p);
    return k ? k : point_cmp(a->q, b->q);
}

static int cancel_edges(Edge *e, int n)
{
    qsort(e, (size_t)n, sizeof *e, edge_order);
    int left = 0;
    for (int i = 0, j; i < n; i = j) {
        Edge edge = e[i];
        int sum = edge.weight;
        for (j = i + 1; j < n && !edge_order(e + i, e + j); ++j) sum += e[j].weight;
        edge.weight = sum > 0 ? 1 : -1;
        for (; sum; sum -= edge.weight) e[left++] = edge;
    }
    return left;
}

// Loops outside any fan go through the ordinary sweep into a coverage
// buffer. They are coarse against the fans, so open shares multiply.
static bool rest_cover(Pool *pool, const Stretches *all, int rests, Frame *im, float **cover)
{
    Edge *rest = mem_new((size_t)rests, sizeof *rest);
    *cover = mem_zero((size_t)im->w * im->h, sizeof **cover);
    Scratch *scratch = mem_zero((size_t)pool_threads(pool), sizeof *scratch);
    bool ok = rest && *cover && scratch;
    double dx = 0, dy = 0;
    int n = 0, end = rests, sign = 0;
    for (int k = 0; k < all->count && !sign; ++k) sign = all->w[k].sign;
    for (int k = 0; ok && k < all->count; ++k)
        for (int i = 0; i < all->w[k].rests; ++i) {
            Edge e = all->w[k].rest[i];
            // A convex loop with matching orientation can only add ink.
            // Keep it for coverage, outside the geometric winding check.
            if (e.turn == sign) rest[--end] = e;
            else rest[n++] = e;
            dx += fabs(e.p.x - e.q.x);
            dy += fabs(e.p.y - e.q.y);
        }
    if (ok && n) {
        n = cancel_edges(rest, n);
        ok = clip_orientation(rest, n, sign);
    }
    if (ok) {
        if (end != n) memmove(rest + n, rest + end, (size_t)(rests - end) * sizeof *rest);
        n += rests - end;
    }
    Pass pass = {.edges = rest,
                 .n = n,
                 .w = im->w,
                 .h = im->h,
                 .scratch = scratch,
                 .im = im,
                 .clip = {0, 0, im->w, im->h},
                 .transpose = dx > dy,
                 .cover = *cover};
    if (ok && pass.transpose) turn_pass(&pass);
    ok = ok && (!n || estimate(pool, &pass));
    mem_free(scratch);
    mem_free(rest);
    return ok;
}

// False without fans here, or if they may not be painted so. The frame is
// not touched unless every tile can be resolved.
static bool fan_fill(Pool *pool, Frame *im, const Placed *op, Box clip)
{
    const Draw *d = op->draw;
    if (d->kind != FILL || d->even || d->path.n < 1024) return false;
    int curves = 0, sample = d->path.n < STRETCH ? d->path.n : STRETCH;
    for (int i = 0; i < sample; ++i)
        if (d->path.v[i].verb == CURVE && ++curves > sample / 16) return false;
    Stretches all = {0};
    bool ok = find_fans(pool, &all, op->ctm, d->path);
    int n = 0, rests = 0;
    for (int k = 0; k < all.count; ++k) {
        n += all.w[k].n;
        rests += all.w[k].rests;
    }
    ok = ok && n;
    Loom l = {.im = im,
              .color = d->ink.color,
              .alpha = d->ink.alpha,
              .clip = clip,
              .across = (im->w + TILE - 1) / TILE,
              .down = (im->h + TILE - 1) / TILE};
    int tiles = l.across * l.down;
    Fan *fans = NULL;
    Reach *reach = NULL;
    float *cover = NULL;
    size_t size = (size_t)im->w * im->h * 3;
    Byte *saved = NULL;
    if (ok) {
        fans = mem_new((size_t)n, sizeof *fans);
        l.reach = reach = mem_new((size_t)n, sizeof *reach);
        l.start = mem_zero((size_t)tiles + 2, sizeof *l.start);
        l.order = mem_new((size_t)tiles, sizeof *l.order);
        saved = mem_new(size, 1);
        ok = fans && reach && l.start && l.order && saved;
    }
    if (ok) {
        int at[CLASSES + 1] = {0};
        for (int k = 0; k < all.count; ++k)
            for (int i = 0; i < all.w[k].n; ++i) ++at[all.w[k].fans[i].class + 1];
        for (int i = 0; i < CLASSES; ++i) at[i + 1] += at[i];
        for (int k = 0; k < all.count; ++k)
            for (int i = 0; i < all.w[k].n; ++i) fans[at[all.w[k].fans[i].class]++] = all.w[k].fans[i];
        l.fans = fans;
        for (int i = 0; i < n; ++i) {
            const Point *q = fans[i].q;
            reach[i] = (Reach){(float)fmin(q[0].y, q[3].y),
                               (float)fmax(q[1].y, q[2].y),
                               (float)(fmin(fmin(q[0].x, q[1].x), fmin(q[2].x, q[3].x)) - SLIVER),
                               (float)(fmax(fmax(q[0].x, q[1].x), fmax(q[2].x, q[3].x)) + SLIVER),
                               (float)fmax(q[0].y, q[3].y) + 1e-3f,
                               (float)fmin(q[1].y, q[2].y) - 1e-3f};
        }
        // Bound both the prefix sums and the allocation before listing
        // all the tiles crossed by long fans.
        int budget = 1 << 26;
        for (int i = 0; ok && i < n; ++i) ok = spread(&l, fans + i, i, l.start + 2, NULL, &budget);
    }
    if (ok) {
        for (int i = 0; i < tiles; ++i) l.order[i] = (uint64_t)l.start[i + 2] << 32 | (uint32_t)i;
        qsort(l.order, (size_t)tiles, sizeof *l.order, busier);
        for (int i = 2; i <= tiles + 1; ++i) l.start[i] += l.start[i - 1];
        l.item = mem_new((size_t)l.start[tiles + 1] + 1, sizeof *l.item);
        ok = l.item != NULL;
    }
    if (ok) {
        for (int i = 0; i < n; ++i) spread(&l, fans + i, i, l.start + 1, l.item, NULL);
        ok = !rests || rest_cover(pool, &all, rests, im, &cover);
        l.rest = cover;
    }
    if (ok) {
        memcpy(saved, im->data, size);
        ok = parallel(pool, tiles, weave_tile, &l);
        if (!ok) memcpy(im->data, saved, size);
    }
    mem_free(saved);
    mem_free(cover);
    mem_free(l.item);
    mem_free(l.start);
    mem_free(l.order);
    mem_free(reach);
    mem_free(fans);
    drop_stretches(&all);
    return ok;
}

// The outline of a line has several times as many edges as the line. For a longer one than
// this they can be too many for the painter of rows.
enum { LONG_LINE = MOST_EDGES / 4 };

bool sweep_preferred(const Placed *op)
{
    const Draw *d = op->draw;
    if (d->ink.mode != NORMAL || d->ink.mask || d->ink.pattern) return false;
    if (d->kind == FILL && d->path.n > 8192) return true;
    if ((d->kind != FILL && d->kind != STROKE) || d->path.n < 512 || (d->kind == STROKE && d->pen.dash)) return false;
    Box b;
    if (!rectangular_clip(op, &b) || !nonempty(b)) return false;
    if (d->path.n > LONG_LINE) return true;
    // Sum of the vertical extents equals the integral of the active
    // edge count over y. At a few hundred concurrent edges, repeatedly
    // sorting at every crossing is dearer than a bounded radix sweep.
    // A stroke contributes two contours around its centre line.
    double sum = 0, prev = 0;
    for (int i = 0; i < d->path.n; ++i) {
        Vertex v = d->path.v[i];
        double y = op->ctm.b * v.p.x + op->ctm.d * v.p.y + op->ctm.f;
        y = fmin(b.y1, fmax(b.y0, y));
        if (v.verb != MOVE) sum += fabs(y - prev);
        prev = y;
    }
    return sum * (d->kind == STROKE ? 2 : 1) > 256 * (b.y1 - b.y0);
}

// The painter of rows is exact, and takes a step for every edge in a row
// between the heights where one begins, ends or crosses another. But it divides
// a row where no edge passes. So it is the better one, however long the path,
// while few edges run side by side and across each other or little happens in
// a row. But it has to sort them, which takes long if a row meets a crowd.
static bool by_rows(const Placed *op, Box clip, bool *flat)
{
    const Path p = op->draw->path;
    double w = fmax(clip.x1 - clip.x0, 1), h = fmax(clip.y1 - clip.y0, 1), dx = 0, dy = 0, level = 0;
    Point a = {0}, start = {0};
    for (int i = 0; i <= p.n; ++i) {
        bool open = i < p.n && p.v[i].verb != MOVE;
        Point b = i < p.n ? map(op->ctm, p.v[i].p.x, p.v[i].p.y) : start, next = b;
        b = open ? b : start;
        double y0 = fmax(clip.y0, fmin(a.y, clip.y1)), y1 = fmax(clip.y0, fmin(b.y, clip.y1));
        double x0 = fmax(clip.x0, fmin(a.x, clip.x1)), x1 = fmax(clip.x0, fmin(b.x, clip.x1));
        dy += fabs(y1 - y0);
        if ((a.y > clip.y0 || b.y > clip.y0) && (a.y < clip.y1 || b.y < clip.y1))
            *(y0 == y1 ? &level : &dx) += fabs(x1 - x0);
        if (!open) start = next;
        a = next;
    }
    // A line has two sides.
    int sides = op->draw->kind == STROKE ? 2 : 1;
    double depth = sides * dx / (w * h), across = sides * dy / h, ends = sides * sides * p.n / h;
    // Lines resolve edges best that run across them. A million edges over the
    // whole page are too many for that, if few are met the other way.
    double x = sides * (dx + level), y = sides * dy;
    *flat = x > y;
    if (fmax(x, y) > 1e8 && fmin(x, y) < .25 * fmax(x, y)) *flat = !*flat;
    return (depth <= .5 && level <= 3 * w * h && across <= CROWD) || (ends + across * depth / 3) * across <= 1 << 17;
}

// Paints what lies in the clip, by rows if the outline is short enough for that.
static bool sweep_part(Pool *pool, Frame *im, const Placed *op, Box clip, bool rows, bool flat)
{
    const Draw *d = op->draw;
    Builder path = {0};
    bool ok = d->kind == FILL ? flatten_fill(&path, d->path, op->ctm, 0.0625)
                              : stroke_in(&path, d->path, op->ctm, d->pen, 0.015625, clip);
    if (ok && (!path.n || (rows && path.n <= MOST_EDGES))) {
        Placed part = *op;
        part.bounds = clip;
        if (path.n) ok = paint_over(pool, im, &part, 1, false, NULL);
        clear_path(&path);
        return ok;
    }
    ok = ok && path.n <= MAX_EDGES && close_edges(view_path(&path), path.v);
    Scratch *scratch = ok ? mem_zero((size_t)pool_threads(pool), sizeof *scratch) : NULL;
    if (!scratch) {
        clear_path(&path);
        return false;
    }
    Pass pass = {.path = path.v,
                 .n = path.n,
                 .w = im->w,
                 .h = im->h,
                 .scratch = scratch,
                 .im = im,
                 .color = d->ink.color,
                 .clip = clip,
                 .even = d->kind == FILL && d->even,
                 .transpose = flat,
                 .alpha = d->ink.alpha};
    if (pass.transpose) turn_pass(&pass);
    ok = estimate(pool, &pass);
    mem_free(scratch);
    clear_path(&path);
    return ok;
}

bool sweep_fill(Pool *pool, Frame *im, const Placed *op)
{
    const Draw *d = op->draw;
    Box clip;
    if (d->ink.mode != NORMAL || d->ink.mask || d->ink.pattern || (d->kind != FILL && d->kind != STROKE) ||
        !rectangular_clip(op, &clip) || d->path.n > MAX_EDGES)
        return false;
    clip = intersect(clip, (Box){0, 0, im->w, im->h});
    if (!nonempty(clip)) return true;
    if (fan_fill(pool, im, op, clip)) return true;
    bool flat;
    const bool rows = by_rows(op, clip, &flat) && d->path.n <= MOST_EDGES;
    // A long line is outlined for some of the rows at a time. With many corners also a shorter one can have too many edges.
    const int parts = d->kind == STROKE ? d->path.n / LONG_LINE + 1 : 1;
    if (rows && parts == 1 && paint_over(pool, im, op, 1, false, NULL)) return true;
    const double top = floor(clip.y0), step = ceil((clip.y1 - top) / parts);
    for (int i = 0; i < parts; ++i) {
        const Box part = {clip.x0, fmax(clip.y0, top + i * step), clip.x1, fmin(clip.y1, top + (i + 1) * step)};
        if (nonempty(part) && !sweep_part(pool, im, op, part, rows, flat)) return false;
    }
    return true;
}
