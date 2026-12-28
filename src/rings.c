// SPDX-License-Identifier: AGPL-3.0-or-later
#include "rings.h"
#include "sheet.h"
#include <limits.h>

// A stack of star-shaped clips sharing a kernel point has one live
// boundary per ray from that point. Split it into angular sectors. In
// each sector we merge two polylines, keeping the nearer one. At every
// switch they meet at the ordinary Cartesian line intersection. There is
// no angular sampling, and no need to intersect the distant sides again.
//
// The ink just outside a boundary is fixed when it is introduced. Its
// inside ink is known when it is cut away, or at the end of the stack.
// Integrate that color difference once, on the actual exposed segment.
// The radial seams cancel between adjacent sectors.
enum { FEW = 128, BAND = 16, FACE = 16, SECTORS = 4 * FACE, ARC_LEVEL = 2 };
typedef struct {
    Point a, b, c, d;
    int pieces;
} Arc;
// Most sectors reject a piece from its chord alone. Keep shared
// endpoints together and fetch controls only for surviving curves.
typedef struct {
    Point p;
    int pieces;
    bool chord_inside;
} ArcEnd;
typedef struct {
    Point b, c;
} Controls;
typedef struct {
    int first[SECTORS];
    int n, cap, ink, last, steps;
    ArcEnd *v;
    Controls *controls;
} FanPath;
typedef struct {
    Point p;
    int outside;
} Knot;
typedef struct {
    Delta *diff;
    int lo, hi;
} FanRow;
typedef struct {
    Point start, end, normal, cap[2];
    double limit;
    Knot *old, *next;
    Point *points;
    Budget *scratch;
    int n, knots, room;
    FanRow *row;
    Arena pixels;
    int64_t work;
} Sector;
typedef struct {
    const Ring *ring;
    Budget *scratch;
    Frame *im;
    Point origin;
    Box box;
    Matrix base;
    FanPath *path;
    Sector *sector;
    Channels *color;
    Delta *lines;
    int begin, count, depth, block;
} Fan;

static inline Channels channels_of(const Ring *r) { return (Channels){r->ink[0], r->ink[1], r->ink[2], r->ink[3]}; }

static inline double cross(Point a, Point b) { return a.x * b.y - a.y * b.x; }
static inline double dot(Point a, Point b) { return a.x * b.x + a.y * b.y; }
static inline Point sub(Point a, Point b) { return (Point){a.x - b.x, a.y - b.y}; }
static inline Point middle(Point a, Point b) { return (Point){.5 * (a.x + b.x), .5 * (a.y + b.y)}; }
static inline Point between(Point a, Point b, double t)
{ return (Point){a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t}; }

static Point ray(int sector)
{
    double t = (sector % FACE) * (2. / FACE) - 1;
    switch (sector / FACE) {
    case 0: return (Point){1, t};
    case 1: return (Point){-t, 1};
    case 2: return (Point){-1, -t};
    default: return (Point){t, -1};
    }
}

static int sector_of(Point p)
{
    double t;
    int face;
    if (fabs(p.x) >= fabs(p.y)) {
        face = p.x > 0 ? 0 : 2;
        t = p.y / p.x;
    } else {
        face = p.y > 0 ? 1 : 3;
        t = -p.x / p.y;
    }
    return (face * FACE + (int)((1 + t) * (FACE / 2))) % SECTORS;
}

// Match flatten()'s chord criterion at 1/512 device pixel.
static inline bool flat_arc(Arc e)
{
    double x = 3 * e.b.x - 2 * e.a.x - e.d.x, y = 3 * e.b.y - 2 * e.a.y - e.d.y;
    double u = 3 * e.c.x - e.a.x - 2 * e.d.x, v = 3 * e.c.y - e.a.y - 2 * e.d.y;
    return x * x + y * y <= 1. / 16384 && u * u + v * v <= 1. / 16384;
}

// On [t,t+h] the two errors in flat_arc are -h^2 times P''/2
// at t+h/3 and t+2h/3. Its norm is convex so bounding the two
// endpoints certifies all chords, including non-dyadic steps.
static int uniform_pieces(Point a, Point b, Point c, Point d)
{
    Point p = {3 * (a.x - 2 * b.x + c.x), 3 * (a.y - 2 * b.y + c.y)};
    Point q = {3 * (b.x - 2 * c.x + d.x), 3 * (b.y - 2 * c.y + d.y)};
    double hi = fmax(dot(p, p), dot(q, q));
    if (!(hi < 0x1p26)) return 0;
    return (int)sqrt(sqrt(hi * 16384.)) + 1;
}

static inline void split_arc(Arc e, Arc *l, Arc *r)
{
    Point a = middle(e.a, e.b), b = middle(e.b, e.c), c = middle(e.c, e.d);
    Point d = middle(a, b), g = middle(b, c), m = middle(d, g);
    *l = (Arc){e.a, a, d, m, e.pieces / 2};
    *r = (Arc){m, g, c, e.d, e.pieces / 2};
}

static inline bool index_piece(FanPath *p, Point d, int pieces, bool inside)
{
    // Keep each indexed piece plus a sector strictly below a half
    // turn so that cross products suffice for all angular comparisons.
    ArcEnd *e = p->v + p->n;
    double turn = cross(e->p, d);
    if (p->n == p->cap || turn <= 0 || dot(e->p, d) < -2 * turn) return false;
    int i = p->last, j = sector_of(d);
    while (i != j) {
        i = (i + 1) % SECTORS;
        if (++p->steps > SECTORS) return false;
        p->first[i] = p->n;
    }
    p->last = j;
    e->pieces = pieces;
    e->chord_inside = inside;
    p->v[++p->n].p = d;
    return true;
}

static bool index_arc(FanPath *p, Arc e, int level)
{
    if (level && !flat_arc(e)) {
        Arc l, r;
        split_arc(e, &l, &r);
        return index_arc(p, l, level - 1) && index_arc(p, r, level - 1);
    }
    // Check each indexed arc after subdivision. A whole cubic may
    // span half a turn even though every child is angularly monotone.
    if (cross(e.a, e.d) <= 1e-10 || cross(e.a, e.c) < 0 || cross(e.b, e.d) < 0 || cross(e.a, e.b) < 0 ||
        cross(e.b, e.c) < 0 || cross(e.c, e.d) < 0)
        return false;
    e.pieces = uniform_pieces(e.a, e.b, e.c, e.d);
    Point chord = sub(e.d, e.a);
    bool inside = e.pieces == 1 || (cross(chord, sub(e.b, e.a)) <= 0 && cross(chord, sub(e.c, e.a)) <= 0);
    if (!index_piece(p, e.d, e.pieces, inside)) return false;
    if (e.pieces != 1) p->controls[p->n - 1] = (Controls){e.b, e.c};
    return true;
}

static bool prepare_fan(Fan *f, int job)
{
    const Clip *c = f->ring[f->begin + job + 1].clip;
    const Path path = c->path;
    const Matrix m = concat(f->base, c->ctm);
    int n = path.n;
    if (n < 3 || !matrix_ok(m)) return false;
    // At most four indexed pieces replace the three vertices of a
    // cubic. Reuse each slot across blocks, regardless of path length.
    FanPath *out = f->path + job;
    size_t need = (size_t)n + (n - 1) / 3;
    if (need > INT_MAX) return false;
    if (need > (size_t)out->cap) {
        size_t stride = sizeof(ArcEnd) + sizeof(Controls) + sizeof(Point);
        if (need + 1 > f->scratch->limit / stride) return false;
        ArcEnd *v = budget_resize(f->scratch, out->v, (need + 1) * stride);
        if (!v) return false;
        out->v = v;
        out->cap = (int)need;
        out->controls = (Controls *)(v + need + 1);
    }
    Point *q = (Point *)(out->controls + out->cap);
    int dir = 0;
    for (int i = 0; i < n; ++i) {
        Vertex a = path.v[i];
        if ((a.verb == MOVE) != (i == 0)) return false;
        if (a.verb == CURVE && (i < 3 || path.v[i - 1].verb != CONTROL || path.v[i - 2].verb != CONTROL)) return false;
        if (a.verb == CONTROL &&
            (i + 1 == n || (path.v[i + 1].verb != CURVE &&
                            (i + 2 == n || path.v[i + 1].verb != CONTROL || path.v[i + 2].verb != CURVE))))
            return false;
        Point p = map(m, a.p.x, a.p.y);
        q[i] = sub(p, f->origin);
        double r = dot(q[i], q[i]);
        if (!(r > 1e-8 && r < 1e12)) return false;
    }
    // Require one consistently oriented turn, including ALL controls.
    // The pairwise cross products on a cubic then have the same sign,
    // so de Casteljau subdivision preserves the order of the rays.
    for (int i = 0; i < n; ++i) {
        Point a = q[i], b = q[i + 1 == n ? 0 : i + 1];
        if (a.x == b.x && a.y == b.y) continue;
        double d = cross(a, b);
        if (!dir) dir = d > 0 ? 1 : -1;
        if (dir * d <= 1e-10) return false;
    }
    if (!dir) return false;
    out->n = out->steps = 0;
    out->v[0].p = q[dir > 0 ? 0 : n - 1];
    out->last = sector_of(out->v[0].p);
    for (int j = 0; j < n;) {
        int i = dir > 0 ? j : n - 1 - j;
        int next = j + 1 == n ? (dir > 0 ? 0 : n - 1) : i + dir;
        Point a = q[i], b = q[next];
        if (j + 1 < n && path.v[next].verb == CONTROL) {
            if (j + 3 >= n || path.v[i + 2 * dir].verb != CONTROL) return false;
            Point u = q[i + 2 * dir], d = q[i + 3 * dir];
            Arc e = {a, b, u, d, 0};
            if (!index_arc(out, e, ARC_LEVEL)) return false;
            j += 3;
        } else {
            if ((a.x != b.x || a.y != b.y) && !index_piece(out, b, 1, true)) return false;
            ++j;
        }
    }
    return out->steps == SECTORS;
}

static bool index_fan(void *arg, int job, int slot)
{
    (void)slot;
    Fan *f = arg;
    const int first = job * BAND, end = first + BAND < f->count ? first + BAND : f->count;
    for (int i = first; i < end; ++i)
        if (!prepare_fan(f, i)) return false;
    return true;
}

// Sector sizes depend on the actual distribution of the vertices.
// Keep two reusable fronts and one incoming polyline. A merge can add
// at most one intersection between consecutive input angles, so twice
// the sum of their sizes also bounds all new knots.
static inline bool front_space(Sector *s, int n)
{
    if (n <= s->knots) return true;
    int cap = n > 2 * s->knots ? n : 2 * s->knots;
    Knot *a = budget_resize(s->scratch, s->old, (size_t)cap * sizeof *a);
    if (!a) return false;
    s->old = a;
    Knot *b = budget_resize(s->scratch, s->next, (size_t)cap * sizeof *b);
    if (!b) return false;
    s->next = b;
    s->knots = cap;
    return true;
}

static inline bool chord_space(Sector *s, int n)
{
    if (n <= s->room) return true;
    if (n > s->work) return false;
    int cap = n > 2 * s->room ? n : 2 * s->room;
    Point *p = budget_resize(s->scratch, s->points, (size_t)cap * sizeof *p);
    if (!p) return false;
    s->points = p;
    s->room = cap;
    return true;
}

// Retain just the chords that meet this wedge. Its limiting rays can
// cut the start and end chords, but cannot split any interior chord.
static bool adaptive_chords(Sector *s, Arc e, int *n, int level)
{
    if (!flat_arc(e)) {
        if (level >= 18) return false;
        Arc l, r;
        split_arc(e, &l, &r);
        if (cross(s->start, l.d) > 0 && !adaptive_chords(s, l, n, level + 1)) return false;
        if (cross(s->end, r.a) < 0 && !adaptive_chords(s, r, n, level + 1)) return false;
        return true;
    }
    if (!chord_space(s, *n + 2)) return false;
    if (!*n) s->points[(*n)++] = e.a;
    s->points[(*n)++] = e.d;
    return true;
}

static inline Point arc_point(Point a, Point b, Point c, Point d, double t)
{ return (Point){a.x + t * (b.x + t * (c.x + t * d.x)), a.y + t * (b.y + t * (c.y + t * d.y))}; }

static inline bool fan_chords(Sector *s, Arc e, int *n)
{
    if (!e.pieces) return adaptive_chords(s, e, n, ARC_LEVEL);
    Point b = {3 * (e.b.x - e.a.x), 3 * (e.b.y - e.a.y)};
    Point c = {3 * (e.c.x - e.b.x) - b.x, 3 * (e.c.y - e.b.y) - b.y};
    Point d = {e.d.x - e.a.x - b.x - c.x, e.d.y - e.a.y - b.y - c.y};
    double step = 1. / e.pieces;
    int first = 0, last = e.pieces;
    Point a = e.a, z = e.d;
    // The chord predicts where a limiting ray cuts a long uniform
    // subdivision. Only discard points after evaluating the actual
    // curve at that knot and checking the sign. Angular monotonicity
    // then certifies the entire discarded range.
    if (e.pieces >= 8) {
        double x = cross(s->start, e.a), y = cross(s->end, e.d);
        if (!*n && x < 0) {
            int k = (int)(e.pieces * x / (x - cross(s->start, e.d))) - 1;
            if (k > 0) {
                Point p = arc_point(e.a, b, c, d, k * step);
                if (cross(s->start, p) <= 0) {
                    a = p;
                    first = k;
                }
            }
        }
        if (y > 0) {
            int k = e.pieces - (int)(e.pieces * y / (y - cross(s->end, e.a))) + 1;
            if (k < e.pieces && k > first) {
                Point p = arc_point(e.a, b, c, d, k * step);
                if (cross(s->end, p) >= 0) {
                    z = p;
                    last = k;
                }
            }
        }
    }
    if (!chord_space(s, *n + 1 + (last - first))) return false;
    Point *v = s->points;
    if (!*n) v[(*n)++] = a;
    Point *p = v + *n;
    for (int i = first + 1; i < last; ++i) p[i - first - 1] = arc_point(e.a, b, c, d, i * step);
    *n += last - first;
    v[*n - 1] = z;
    return true;
}

static inline Point on_ray(Point a, Point b, Point r)
{
    double l = cross(r, a), h = cross(r, b);
    return between(a, b, l / (l - h));
}

// Only rows reached by an exposed edge need differences. Allocate
// each at first use from a sector-local arena. The interior of a
// solid span is reconstructed by apply_deltas.
static bool start_row(Sector *s, FanRow *row)
{
    size_t n = (size_t)(row->hi - row->lo + 2);
    row->diff = take(&s->pixels, n, sizeof *row->diff);
    if (!row->diff) return false;
    memset(row->diff, 0, n * sizeof *row->diff);
    return true;
}

// Integrate a line segment in a single scanline. First differences
// are the integrals of unit tents centered on the pixel boundaries.
// Between the first and last partial columns, every tent has area 1.
static inline bool fan_span(Sector *s, int row, double a, double b, double h, const Channels *color)
{
    double lo = a < b ? a : b, hi = a < b ? b : a;
    int i = (int)lo, j = (int)hi;
    FanRow *entry = s->row + row;
    if (i < entry->lo || j > entry->hi || (!entry->diff && !start_row(s, entry))) return false;
    span(entry->diff + (i - entry->lo), lo, hi, h, color);
    return true;
}

static inline bool fan_edge(const Fan *f, Sector *s, Point a, Point b, int outer, int inner)
{
    if (outer == inner || a.y == b.y) return true;
    Channels ink = (f->color[inner] - f->color[outer]) * 0x1p30;
    if (a.y > b.y) {
        Point tmp = a;
        a = b;
        b = tmp;
    } else ink = -ink;
    double x = a.x + f->origin.x, y = a.y + f->origin.y;
    double u = b.x + f->origin.x, z = b.y + f->origin.y;
    if (!(y >= -1e-7 && z <= f->im->h + 1e-7 && x >= -1e-7 && x <= f->im->w + 1e-7 && u >= -1e-7 &&
          u <= f->im->w + 1e-7))
        return false;
    if (y < 0) y = 0;
    if (z > f->im->h) z = f->im->h;
    if (y >= z) return true;
    int j = (int)y;
    double dx = (u - x) / (z - y);
    double start = y, first = x;
    for (;;) {
        double to = j + 1.;
        bool last = to >= z;
        double x1 = last ? u : first + (to - start) * dx;
        if (!fan_span(s, j, x, x1, (last ? z : to) - y, &ink)) return false;
        if (last) return true;
        x = x1;
        y = to;
        ++j;
    }
}

static inline bool same_point(Point a, Point b) { return fabs(a.x - b.x) <= 1e-10 && fabs(a.y - b.y) <= 1e-10; }

static inline bool add_knot(Knot *v, int *n, Point p, int outside)
{
    Point prev = v[*n - 1].p;
    if (same_point(prev, p)) return true;
    if (cross(prev, p) <= 0) return false;
    v[(*n)++] = (Knot){p, outside};
    return true;
}

// The supporting plane also bounds which end of a long chain can
// change. Along one straight side the plane test is linear. Skip all
// existing vertices before the first possible cut (or after the last).
static int unaffected(const Sector *s, Point a, Point b, bool start)
{
    double x = dot(s->normal, a) - s->limit;
    if (x <= 0) return 0;
    double y = dot(s->normal, b) - s->limit;
    Point bound = y >= 0 ? b : between(a, b, x / (x - y));
    int lo = 1, hi = s->n - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (cross(s->old[mid].p, bound) > 0) lo = mid + 1;
        else hi = mid;
    }
    return start ? lo : s->n - 1 - lo;
}

// Join corresponding vertices to triangulate the oriented difference
// of two chains. Interior diagonals cancel. If every triangle has the
// same orientation, that difference has only one sign on every ray,
// even when the vertex angles do not interleave.
static inline int strip_order(const Knot *old, int prior, const Point *v, int n)
{
    Point a = old[0].p, b = v[0];
    Point delta = sub(b, a);
    int sign = dot(a, a) > dot(b, b) ? 1 : -1;
    int paired = prior < n ? prior : n;
    for (int i = 1; i < paired; ++i) {
        Point c = old[i].p, d = v[i];
        Point next = sub(d, c);
        if (cross(sub(c, a), delta) * sign <= 0 || cross(sub(d, b), next) * sign <= 0) return 0;
        delta = next;
        a = c;
        b = d;
    }
    // Fan the remaining sides to the other chain's final vertex.
    for (int i = paired; i < prior; ++i) {
        Point c = old[i].p;
        if (cross(sub(c, a), sub(b, a)) * sign <= 0) return 0;
        a = c;
    }
    for (int i = paired; i < n; ++i) {
        Point d = v[i];
        if (cross(sub(d, b), sub(d, a)) * sign <= 0) return 0;
        b = d;
    }
    return sign;
}

static bool install_front(Sector *s, int m)
{
    if (m < 2) return false;
    int prior = s->n;
    Knot *old = s->old, *out = s->next;
    s->old = out;
    s->next = old;
    s->n = m;
    // When the ends survive a local cut the old half-plane remains
    // conservative. Keep it instead of reducing a long chain again.
    if (m > 16 && out[0].p.x == old[0].p.x && out[0].p.y == old[0].p.y && out[m - 1].p.x == old[prior - 1].p.x &&
        out[m - 1].p.y == old[prior - 1].p.y)
        return true;
    // A supporting half-plane of the live chain. A new Bezier whose
    // controls all lie beyond it cannot remove anything in this wedge.
    Point chord = sub(out[m - 1].p, out[0].p);
    s->normal = (Point){chord.y, -chord.x};
    double limit = 0;
    for (int z = 0; z < m; ++z) {
        double d = dot(s->normal, out[z].p);
        if (d > limit) limit = d;
    }
    s->limit = limit * (1 + 1e-12);
    // Where that supporting line meets the two limiting rays.
    double a = dot(s->normal, s->start), b = dot(s->normal, s->end);
    if (a <= 0 || b <= 0) return false;
    s->cap[0] = (Point){s->start.x * (s->limit / a), s->start.y * (s->limit / a)};
    s->cap[1] = (Point){s->end.x * (s->limit / b), s->end.y * (s->limit / b)};
    return limit > 0;
}

// Walk the knots of both chains by angle. Between successive events
// the two line segments can switch their order at most once. Preserve
// a surviving side across any number of unrelated vertices.
static bool merge_fan(const Fan *f, Sector *s, Point *v, int n, int k)
{
    if (!front_space(s, 2 * (s->n + n))) return false;
    Knot *old = s->old, *out = s->next;
    int m = 1;
#if defined(__APPLE__) && defined(__aarch64__)
    if (n >= 4 && s->n >= 4) {
#else
    if (s->n == n && n >= 4) {
#endif
        int order = strip_order(old, s->n, v, n);
        if (order < 0) return true;
        if (order > 0) {
            for (int q = 1; q < s->n; ++q)
                if (!fan_edge(f, s, old[q - 1].p, old[q].p, old[q].outside, k)) return false;
            for (int q = 0; q < n; ++q) out[q] = (Knot){v[q], k};
            return install_front(s, n);
        }
    }
    Point lost = old[0].p;
    bool replace = dot(v[0], v[0]) < dot(lost, lost);
    out[0] = (Knot){replace ? v[0] : lost, 0};
    int i = 1, j = 1, end = s->n, keep = 0;
    if (n <= 3 && s->n > 16) {
        int first = unaffected(s, v[0], v[1], true);
        int tail = unaffected(s, v[n - 1], v[n - 2], false);
        // The support plane need not be tight. Trim surviving vertices
        // right up to a change of side or the next corner. Between
        // adjacent vertices both boundaries are straight.
        Point a = sub(v[1], v[0]), b = sub(v[n - 1], v[n - 2]);
        if (!replace) {
            if (first < 1) first = 1;
            while (first < s->n - tail && (n == 2 || cross(old[first].p, v[1]) > 0) &&
                   cross(a, sub(old[first].p, v[0])) > 1e-10)
                ++first;
            if (first == s->n - tail && n == 2) return true;
        }
        int last = s->n - tail - 1;
        while (last >= first && (n == 2 || cross(old[last].p, v[1]) < 0) &&
               cross(b, sub(old[last].p, v[n - 2])) > 1e-10)
            --last;
        if (last + 2 < s->n) tail = s->n - last - 2;
        if (first > 1) {
            if (replace) return false;
            // Delay the prefix copy: a local splice usually preserves
            // both ends and only needs the last point before the cut.
            out[first - 1] = old[first - 1];
            i = m = keep = first;
            lost = old[i - 1].p;
        }
        end -= tail;
    }
    while (i < end && j < n) {
        Point a = old[i - 1].p, b = old[i].p, c = v[j - 1], d = v[j];
        int ink = old[i].outside;
        double order = cross(b, d);
        bool at_old = j + 1 == n || (i + 1 < s->n && order >= 0);
        bool at_new = i + 1 == s->n || (j + 1 < n && order <= 0);
        bool next = at_old ? cross(sub(d, c), sub(b, c)) < 0 : cross(sub(b, a), sub(d, a)) > 0;
        if (next != replace) {
            Point delta = sub(d, c);
            double l = cross(delta, sub(a, c)), r = cross(delta, sub(b, c));
            if (l == r) return false;
            double t = l / (l - r);
            Point meet = between(a, b, fmax(0, fmin(1, t)));
            if (replace) {
                if (!fan_edge(f, s, lost, meet, ink, k)) return false;
            } else lost = meet;
            if (!add_knot(out, &m, meet, replace ? k : ink)) return false;
            replace = next;
        }
        if (at_old) {
            if (replace) {
                if (!fan_edge(f, s, lost, b, ink, k)) return false;
                lost = b;
            } else if (!add_knot(out, &m, b, ink)) return false;
            ++i;
        }
        if (at_new) {
            if (replace && !add_knot(out, &m, d, k)) return false;
            ++j;
        }
    }
    if (i != end) return false;
    if (i < s->n) {
        if (replace || s->n - i > s->knots - m) return false;
        if (keep && m + s->n - i > 16) {
            if (i != m) memmove(old + m, old + i, (size_t)(s->n - i) * sizeof *old);
            memcpy(old + keep, out + keep, (size_t)(m - keep) * sizeof *old);
            s->n += m - i;
            return true;
        }
        memcpy(out + m, old + i, (size_t)(s->n - i) * sizeof *old);
        m += s->n - i;
    } else if (j != n) return false;
    if (keep) memcpy(out, old, (size_t)keep * sizeof *old);
    return install_front(s, m);
}

// For an outward-bowing arc the chord is an inner bound on every
// ray. Test the ends of that chord *within* the sector. At each seam
// it suffices to check which side contains the support point. Interior
// vertices can be compared directly with the supporting line.
static bool beyond_front(const Sector *s, const FanPath *p, int first, int last)
{
    if (s->limit == INFINITY) return false;
    for (int j = first;;) {
        if (!p->v[j].chord_inside) return false;
        Point a = p->v[j].p, d = p->v[j + 1].p;
        Point chord = sub(d, a);
        if (j == first && cross(chord, sub(s->cap[0], a)) < 0) return false;
        if (j == last) return cross(chord, sub(s->cap[1], a)) >= 0;
        if (dot(s->normal, d) < s->limit) return false;
        if (++j == p->n) j = 0;
    }
}

static Point window_edge(Box b, Point r)
{
    double x = r.x < 0 ? -b.x0 : b.x1, y = r.y < 0 ? -b.y0 : b.y1;
    double t = x * fabs(r.y) < y * fabs(r.x) ? x / fabs(r.x) : y / fabs(r.y);
    return (Point){t * r.x, t * r.y};
}

// Bound each row by the two ray half-planes, with one extra pixel for
// the first difference. Neighboring workers never write the same row.
static bool sector_rows(Fan *f, Sector *s, int job)
{
    int w = f->im->w, h = f->im->h;
    s->start = ray(job);
    s->end = ray((job + 1) % SECTORS);
    s->work = 20000000;
    s->scratch = f->scratch;
    if (!front_space(s, 32) || !chord_space(s, 32)) return false;
    s->row = mem_zero((size_t)h, sizeof *s->row);
    if (!s->row) return false;
    // The inherited window is the initial live boundary. A sector is
    // contained in one quadrant, hence contains at most one corner.
    Box box = {f->box.x0 - f->origin.x, f->box.y0 - f->origin.y, f->box.x1 - f->origin.x, f->box.y1 - f->origin.y};
    s->old[s->n++] = (Knot){window_edge(box, s->start), 0};
    for (int i = 0; i < 4; ++i) {
        Point q = {i & 1 ? box.x1 : box.x0, i & 2 ? box.y1 : box.y0};
        if (cross(s->start, q) > 0 && cross(q, s->end) > 0) s->old[s->n++] = (Knot){q, 0};
    }
    s->old[s->n++] = (Knot){window_edge(box, s->end), 0};
    s->limit = INFINITY;
    for (int j = 0; j < h; ++j) {
        double y = j - f->origin.y;
        double lo = 0, hi = w;
        for (int i = 0; i < 2; ++i) {
            Point r = i ? (Point){-s->end.x, -s->end.y} : s->start;
            double x = fmax(r.x * y, r.x * (y + 1));
            if (r.y > 0) hi = fmin(hi, f->origin.x + x / r.y);
            else if (r.y < 0) lo = fmax(lo, f->origin.x + x / r.y);
            else if (x < 0) hi = -1;
        }
        FanRow *row = s->row + j;
        if (lo > hi) {
            row->hi = -1;
            continue;
        }
        row->lo = (int)fmax(0, lo - 1);
        row->hi = (int)fmin(w, ceil(hi) + 1);
    }
    return true;
}

static bool sweep_fan(void *arg, int job, int slot)
{
    (void)slot;
    Fan *f = arg;
    Sector *s = f->sector + job;
    if (!f->begin && !sector_rows(f, s, job)) return false;
    for (int i = 0; i < f->count; ++i) {
        const FanPath *p = f->path + i;
        int first = p->first[job], last = p->first[(job + 1) % SECTORS];
        if (beyond_front(s, p, first, last)) continue;
        int n = 0;
        for (int j = first;;) {
            Point a = p->v[j].p, d = p->v[j + 1].p;
            if (cross(s->start, d) > 0 && cross(s->end, a) < 0) {
                if (p->v[j].pieces == 1) {
                    if (!chord_space(s, n + 2)) return false;
                    if (!n) s->points[n++] = a;
                    s->points[n++] = d;
                } else {
                    Controls c = p->controls[j];
                    Arc e = {a, c.b, c.c, d, p->v[j].pieces};
                    if (!fan_chords(s, e, &n)) return false;
                }
            }
            if (j == last) break;
            if (++j == p->n) j = 0;
        }
        Point *v = s->points;
        while (n > 2 && cross(s->start, v[1]) <= 0) {
            ++v;
            --n;
        }
        while (n > 2 && cross(s->end, v[n - 2]) >= 0) --n;
        if (n < 2 || (s->work -= n + s->n) < 0 || !(cross(s->start, v[1]) > cross(s->start, v[0])) ||
            !(cross(s->end, v[n - 1]) > cross(s->end, v[n - 2])))
            return false;
        v[0] = on_ray(v[0], v[1], s->start);
        v[n - 1] = on_ray(v[n - 2], v[n - 1], s->end);
        // A seam can land within roundoff of an existing vertex.
        // Keep the seam point, never a zero-length side: its cross
        // product cannot classify a vertex on the other chain.
        while (n > 2 && same_point(v[0], v[1])) {
            v[1] = v[0];
            ++v;
            --n;
        }
        while (n > 2 && same_point(v[n - 2], v[n - 1])) {
            v[n - 2] = v[n - 1];
            --n;
        }
        // Trimming to the wedge tightens the test for long sides.
        for (int j = 0; j < n; ++j) {
            if (dot(s->normal, v[j]) < s->limit) {
                if (!merge_fan(f, s, v, n, p->ink)) return false;
                break;
            }
        }
    }
    if (f->begin + f->count == f->depth)
        for (int j = 1; j < s->n; ++j)
            if (!fan_edge(f, s, s->old[j - 1].p, s->old[j].p, s->old[j].outside, f->depth)) return false;
    return true;
}

static bool finish_fan(void *arg, int job, int slot)
{
    Fan *f = arg;
    int w = f->im->w;
    Delta *line = f->lines + (size_t)slot * (w + 2);
    int last = (job + 1) * BAND;
    if (last > f->im->h) last = f->im->h;
    for (int j = job * BAND; j < last; ++j) {
        memset(line, 0, (size_t)(w + 2) * sizeof *line);
        const double h = fmin(j + 1, f->box.y1) - fmax(j, f->box.y0);
        for (int i = 0; h > 0 && i < 2; ++i) {
            const double x = i ? f->box.x1 : f->box.x0;
            const Channels ground = channels_of(f->ring) * (i ? -0x1p30 : 0x1p30);
            span(line + (int)x, x, x, h, &ground);
        }
        for (int k = 0; k < SECTORS; ++k) {
            FanRow row = f->sector[k].row[j];
            if (!row.diff) continue;
            for (int i = row.lo; i < w && i <= row.hi + 1; ++i) line[i] += row.diff[i - row.lo];
        }
        apply_deltas(f->im->data + (size_t)j * w * 3, line, w);
    }
    return true;
}

// A sweep is ordered within each wedge. Once all wedges are claimed,
// workers can already parse and index the next block in a second buffer.
// No new vertex or color can be read by the previous block.
typedef struct {
    Fan *now, *ahead;
} FanJobs;

static bool fan_jobs(void *arg, int job, int slot)
{
    FanJobs *jobs = arg;
    return job < SECTORS ? sweep_fan(jobs->now, job, slot) : index_fan(jobs->ahead, job - SECTORS, slot);
}
// The points from which each side of the outlines so far can be seen: a convex polygon and its box.
enum { SIDES = 32 };
typedef struct {
    Point v[SIDES];
    int n, work;
    Box box;
} Kernel;
typedef struct {
    double dx, dy, offset;
} HalfPlane;

static inline double within(const HalfPlane *h, Point p) { return h->dx * p.x + h->dy * p.y + h->offset; }

static bool narrow(Kernel *k, HalfPlane h)
{
    const Box b = k->box;
    if (within(&h, (Point){h.dx > 0 ? b.x0 : b.x1, h.dy > 0 ? b.y0 : b.y1}) >= 0) return true;
    if ((k->work -= k->n) < 0) return false;
    Point out[2 * SIDES], prev = k->v[k->n - 1];
    int n = 0;
    double a = within(&h, prev);
    for (int i = 0; i < k->n; ++i) {
        const Point p = k->v[i];
        const double d = within(&h, p);
        if ((a < 0 && d > 0) || (a > 0 && d < 0)) out[n++] = between(prev, p, a / (a - d));
        if (d >= 0) out[n++] = p;
        prev = p;
        a = d;
    }
    if (n < 3 || n > SIDES + 1) return false;
    // Many fine facets can survive as the boundary moves.
    // Replace the smallest ear by its chord. This can only
    // shrink the kernel, and keeps work per half-plane bounded.
    if (n > SIDES) {
        int least = 0;
        double best = INFINITY;
        for (int j = 0; j < n; ++j) {
            const Point p = out[j ? j - 1 : n - 1], q = out[j + 1 < n ? j + 1 : 0];
            const double area = fabs(cross(sub(p, out[j]), sub(q, out[j])));
            if (area < best) {
                best = area;
                least = j;
            }
        }
        --n;
        memmove(out + least, out + least + 1, (size_t)(n - least) * sizeof *out);
    }
    k->n = n;
    k->box = (Box){INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int j = 0; j < n; ++j) {
        const Point p = k->v[j] = out[j];
        k->box = (Box){fmin(k->box.x0, p.x), fmin(k->box.y0, p.y), fmax(k->box.x1, p.x), fmax(k->box.y1, p.y)};
    }
    return true;
}

static bool narrow_by(Kernel *k, Path path, Matrix m)
{
    if (path.n < 3 || (k->work -= path.n) < 0) return false;
    const Point last = path.v[path.n - 1].p, first = map(m, last.x, last.y);
    double area = 0;
    Point p = first;
    for (int i = 0; i < path.n; ++i) {
        if (i && path.v[i].verb == MOVE) return false;
        const Point q = map(m, path.v[i].p.x, path.v[i].p.y);
        area += cross(sub(p, first), sub(q, first));
        p = q;
    }
    for (int i = 0; i < path.n; ++i) {
        const Point q = map(m, path.v[i].p.x, path.v[i].p.y), d = area > 0 ? sub(q, p) : sub(p, q);
        if ((d.x || d.y) && !narrow(k, (HalfPlane){-d.y, d.x, -cross(d, p) - 1e-8})) return false;
        p = q;
    }
    return true;
}

// A bounding-box center can miss the kernel of a concave path.
// Clip a convex polygon by the oriented half-planes of the control
// polygons, as long as something is left. This is just an origin hint. index_arc
// and index_piece still certify every traversal from the chosen point.
static int shared_origin(Fan *f)
{
    const Box b = f->box;
    Kernel k = {{{b.x0, b.y0}, {b.x1, b.y0}, {b.x1, b.y1}, {b.x0, b.y1}}, 4, 64000000, b};
    int depth = 0;
    for (; depth < f->depth; ++depth) {
        const Clip *c = f->ring[depth + 1].clip;
        if (!narrow_by(&k, c->path, concat(f->base, c->ctm))) break;
        Point sum = {0};
        for (int i = 0; i < k.n; ++i) sum = (Point){sum.x + k.v[i].x, sum.y + k.v[i].y};
        f->origin = (Point){sum.x / k.n, sum.y / k.n};
    }
    return depth;
}

// A translated or shrinking stack can have a kernel far from the
// middle of the page. Intersect control hull boxes for a candidate
// point, then still prove angular monotonicity on every actual path.
static bool middle_of_hulls(Fan *f)
{
    Box all = f->box;
    for (int k = 1; k <= f->depth && nonempty(all); ++k) {
        const Clip *c = f->ring[k].clip;
        const Matrix m = concat(f->base, c->ctm);
        Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
        for (int i = 0; i < c->path.n; ++i) {
            const Point p = map(m, c->path.v[i].p.x, c->path.v[i].p.y);
            if (p.x < b.x0) b.x0 = p.x;
            if (p.y < b.y0) b.y0 = p.y;
            if (p.x > b.x1) b.x1 = p.x;
            if (p.y > b.y1) b.y1 = p.y;
        }
        all = intersect(all, b);
    }
    f->origin = (Point){.5 * (all.x0 + all.x1), .5 * (all.y0 + all.y1)};
    return nonempty(all);
}

static bool angular(const Fan *f)
{
    for (int k = 1; k <= f->depth; ++k) {
        const Clip *c = f->ring[k].clip;
        const Matrix m = concat(f->base, c->ctm);
        const Path path = c->path;
        if (path.n < 3) return false;
        Point p = path.v[path.n - 1].p;
        p = sub(map(m, p.x, p.y), f->origin);
        int dir = 0;
        for (int i = 0; i < path.n; ++i) {
            const Point q = sub(map(m, path.v[i].p.x, path.v[i].p.y), f->origin);
            if (p.x != q.x || p.y != q.y) {
                const double d = cross(p, q);
                if (!dir) dir = d > 0 ? 1 : -1;
                if (dir * d <= 1e-10) return false;
            }
            p = q;
        }
    }
    return true;
}

static bool run_fan(Pool *pool, Fan *state)
{
    const int layers = state->depth, threads = pool_threads(pool);
    state->block = threads > 1 ? 512 : 192;
    state->path = mem_zero(2 * (size_t)state->block, sizeof *state->path);
    state->sector = mem_zero(SECTORS, sizeof *state->sector);
    state->lines = mem_new((size_t)(state->im->w + 2) * threads, sizeof *state->lines);
    state->color = mem_new((size_t)layers + 1, sizeof *state->color);
    if (!state->path || !state->sector || !state->lines || !state->color) return false;
    for (int k = 0; k <= layers; ++k) state->color[k] = channels_of(state->ring + k);
    Fan f = *state;
    // Divide the layers evenly so that a short tail need not wake
    // the entire pool for just a few of them.
    const int blocks = (layers + f.block - 1) / f.block;
    f.count = f.block = (layers + blocks - 1) / blocks;
    int ink = 0;
    bool ok = parallel(pool, (f.count + BAND - 1) / BAND, index_fan, &f);
    while (ok && f.count) {
        // An edge separating equal consecutive colors contributes zero.
        for (int i = 0; i < f.count; ++i) {
            if (memcmp(&f.color[ink], &f.color[f.begin + i], sizeof *f.color)) ink = f.begin + i;
            f.path[i].ink = ink;
        }
        Fan next = f;
        next.begin += f.count;
        next.count = layers - next.begin < f.block ? layers - next.begin : f.block;
        next.path = f.path == state->path ? state->path + f.block : state->path;
        FanJobs jobs = {&f, &next};
        ok = !pool_weary(pool) && parallel(pool, SECTORS + (next.count + BAND - 1) / BAND, fan_jobs, &jobs);
        f = next;
    }
    return ok;
}

static void clear_fan(Fan f)
{
    for (int i = 0; f.sector && i < SECTORS; ++i) {
        Sector *s = f.sector + i;
        budget_resize(f.scratch, s->old, 0);
        budget_resize(f.scratch, s->next, 0);
        budget_resize(f.scratch, s->points, 0);
        reset(&s->pixels);
        mem_free(s->row);
    }
    for (int i = 0; f.path && i < 2 * f.block; ++i) budget_resize(f.scratch, f.path[i].v, 0);
    mem_free(f.sector);
    mem_free(f.path);
    mem_free(f.color);
    mem_free(f.lines);
}

int rings_paint(Pool *pool, Frame *im, Box window, Matrix base, const Ring *ring, int count)
{
    const int depth = count - 1;
    if (depth <= FEW || depth > (1 << 20) || (int64_t)im->w * im->h > (1 << 22) || window.x1 - window.x0 < 1e-5 ||
        window.y1 - window.y0 < 1e-5)
        return 0;
    Budget scratch = {.limit = 256u << 20};
    Fan f = {.im = im, .ring = ring, .scratch = &scratch, .depth = depth, .base = base, .box = window};
    if (!middle_of_hulls(&f) || !angular(&f)) {
        // The last clips may have no common point with the others.
        f.depth = shared_origin(&f);
        if (f.depth <= FEW || !(f.origin.x > window.x0 && f.origin.x < window.x1 && f.origin.y > window.y0 &&
                                f.origin.y < window.y1))
            return 0;
    }
    // Nothing before the last step modifies the frame, and that one has all the memory it needs.
    const bool ok = run_fan(pool, &f) && parallel(pool, (im->h + BAND - 1) / BAND, finish_fan, &f);
    clear_fan(f);
    return ok ? f.depth : 0;
}
