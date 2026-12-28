// SPDX-License-Identifier: AGPL-3.0-or-later
#include "paint.h"
#include "dash.h"
#include "rect.h"
#include <float.h>

static inline Point add(Point a, Point b) { return (Point){a.x + b.x, a.y + b.y}; }
static inline Point sub(Point a, Point b) { return (Point){a.x - b.x, a.y - b.y}; }
static inline Point mul(Point a, double v) { return (Point){a.x * v, a.y * v}; }
static inline double cross(Point a, Point b) { return a.x * b.y - a.y * b.x; }
static inline double dot(Point a, Point b) { return a.x * b.x + a.y * b.y; }
static inline Point normal(Point a) { return (Point){-a.y, a.x}; }
static inline bool put(Builder *b, Matrix m, Verb v, Point q)
{
    Point p = map(m, q.x, q.y);
    return vertex(b, v, p.x, p.y);
}

static bool disk(Builder *b, Matrix m, Point c, double r, double tol)
{
    const double pi = 3.14159265358979323846;
    double sides = pi * sqrt(r / (2 * tol));
    if (!(sides < 2048)) return false;
    int n = sides < 8 ? 8 : (int)ceil(sides);
    double sine = sin(2 * pi / n), cosine = cos(2 * pi / n);
    // A polygon of the same area.
    Point v = {r * sqrt(2 * pi / n / sine), 0};
    for (int i = 0; i < n; ++i) {
        if (!put(b, m, i ? LINE : MOVE, add(c, v))) return false;
        v = (Point){cosine * v.x - sine * v.y, sine * v.x + cosine * v.y};
    }
    return close_path(b);
}

// Every component has the same winding. Stroke intersections therefore
// produce a union, with a single opacity application to the whole outline.
static bool strip(Builder *b, Matrix m, Point a, Point z, Point u, double r)
{
    Point n = mul(normal(u), r);
    return put(b, m, MOVE, sub(a, n)) && put(b, m, LINE, sub(z, n)) && put(b, m, LINE, add(z, n)) &&
           put(b, m, LINE, add(a, n)) && close_path(b);
}

static bool join(Builder *out, Matrix m, Pen pen, Point c, Point prev, Point next, double tol)
{
    double turn = cross(prev, next), r = pen.width * 0.5;
    if (fabs(turn) < 1e-14 && (pen.join != 1 || dot(prev, next) >= 0)) return true;
    // At a reversal the half-circle starts on the right, so the arc
    // passes beyond the vertex in the incoming direction.
    Point a = mul(normal(prev), turn >= 0 ? -r : r);
    Point b = mul(normal(next), turn >= 0 ? -r : r);
    if (turn < 0) {
        Point t = a;
        a = b;
        b = t;
    }
    if (!put(out, m, MOVE, c) || !put(out, m, LINE, add(c, a))) return false;
    if (pen.join == 1) {
        // Only the outside sector belongs to the join. A full disk at
        // a flattened curve vertex can extend beyond a nearby butt cap.
        double angle = atan2(fabs(turn), dot(prev, next));
        double steps = ceil(angle * fmax(1, sqrt(r / (8 * tol))));
        if (!(steps >= 1 && steps <= 2048)) return false;
        if (steps > 1) {
            // The corners between the two ends lie a little outside the arc,
            // so that the polygon has the area of the sector.
            double sn = sin(angle / steps), cs = cos(angle / steps), n = steps - 2, k = angle / sn;
            k = n > 0 ? (sqrt(1 + n * k) - 1) / n : .5 * k;
            for (int i = 1; i < (int)steps; ++i) {
                a = (Point){cs * a.x - sn * a.y, sn * a.x + cs * a.y};
                if (!put(out, m, LINE, add(c, mul(a, k)))) return false;
            }
        }
        return put(out, m, LINE, add(c, b)) && close_path(out);
    }
    // This form of 1 + cos(turn) retains precision near a reversal.
    Point sum = add(prev, next);
    double divisor = .5 * dot(sum, sum);
    if (pen.join == 0 && divisor > 0 && 2 <= divisor * pen.miter * pen.miter) {
        Point v = mul(add(a, b), 1 / divisor);
        if (!put(out, m, LINE, add(c, v))) return false;
    }
    return put(out, m, LINE, add(c, b)) && close_path(out);
}

static bool cap(Builder *out, Matrix m, Pen pen, Point c, Point u, double tol)
{
    double r = pen.width * 0.5;
    if (pen.cap == 1) {
        // Only the forward half belongs to the cap. A full disk can
        // protrude past an adjacent bevel on a very short segment.
        Pen round = pen;
        round.join = 1;
        return join(out, m, round, c, u, mul(u, -1), tol);
    }
    if (pen.cap == 2) return strip(out, m, c, add(c, mul(u, r)), u, r);
    return true;
}

// One straight piece of a line, from p along u, where the dashes are at phase.
// from, to: the directions at its ends, which are those of a curve and not of
// its chord. side leads from its start to the left border there. on: it takes
// over from the piece before without a corner. fold: one of its borders runs
// backwards.
typedef struct {
    Point p, u, from, to, side;
    double len, phase;
    bool on, fold;
} Leg;

static int find_legs(Leg *leg, Matrix project, const Vertex *v, int n, const Dash *dash)
{
    int count = 0;
    double phase = dash ? dash->phase / dash->period : 0;
    for (int i = 1; i < n; ++i) {
        Point a = map(project, v[i - 1].p.x, v[i - 1].p.y), z = map(project, v[i].p.x, v[i].p.y), d = sub(z, a);
        double len = hypot(d.x, d.y);
        if (len > 1e-30) {
            Point u = mul(d, 1 / len);
            leg[count++] = (Leg){.p = a, .u = u, .from = u, .to = u, .len = len, .phase = phase};
        }
        if (!dash) continue;
        phase += fmod(hypot(v[i].p.x - v[i - 1].p.x, v[i].p.y - v[i - 1].p.y), dash->period) / dash->period;
        phase -= floor(phase);
    }
    return count;
}

// Can the outline go on around this corner from where the borders of the two
// pieces meet? With a miter it does. With so small a turn as between the pieces
// of a curve no kind of join would show. But the pieces must not be too short.
static inline bool goes_on(const Leg *a, const Leg *b, double r, double miter, double tol)
{
    double c = 1 + dot(a->to, b->from), limit = 1 + tol / r;
    if (!(c > .1) || !(2 <= c * fmax(miter * miter, limit * limit))) return false;
    return r * fabs(cross(a->to, b->from)) <= .499 * c * fmin(a->len, b->len);
}

// A piece too short to be seen is there to tell the direction of a curve at its
// end, see flatten_pen(). It becomes a part of the chord beside it.
static int join_ends(Leg *leg, int count, double r, double tol)
{
    const double tiny = .01 * tol, limit = 1 + tol / r;
    int n = 0;
    for (int i = 0; i < count; ++i) {
        Leg v = leg[i];
        for (int k = 0; v.len <= tiny && k < 2; ++k) {
            Leg *to = k ? n ? leg + n - 1 : NULL : i + 1 < count ? leg + i + 1 : NULL;
            if (!to || to->len <= tiny || 2 > (1 + dot(to->u, v.u)) * limit * limit ||
                r * fabs(cross(to->u, v.u)) > .499 * to->len)
                continue;
            if (k) to->to = v.u;
            else to->from = v.u, to->p = v.p;
            v.len = INFINITY;
        }
        if (v.len < INFINITY) leg[n++] = v;
    }
    return n;
}

// One end of a line or of a part of it: the direction of the line there, whether the line
// begins here, 1, or ends, -1, and how far along it the borders of a mitred corner meet.
// If it shows, nothing else of the line covers what is beyond it.
typedef struct {
    Point p, u;
    double side, mitred;
    bool shows;
} End;

static End corner_end(const Leg *a, const Leg *b, bool begins, Pen pen)
{
    double c = 1 + dot(a->to, b->from);
    bool tip = !pen.join && c * pen.miter * pen.miter >= 2;
    return (End){b->p, begins ? b->from : a->to, begins ? 1 : -1,
                 tip ? .5 * pen.width * fabs(cross(a->to, b->from)) / c : 0, true};
}

// Where a pen is much wider than a piece is long, the piece covers a blade across the
// line. Does the one at this place reach beyond the end?
static inline bool beyond(const End *e, Point at, Point u, double r, double slack)
{
    double back = dot(e->u, u) > 0 ? fabs(cross(e->u, u)) : 1;
    return e->shows && r * back - e->side * dot(sub(at, e->p), e->u) > slack;
}

// Where a line has far more vertices than anybody can see, one piece takes the place of
// several if it passes by all their ends, one after the other, at a very small distance.
// A round pen then covers the same but for that distance. With other joins the cosine
// between the directions of any two pieces must be `least`, so that no join shows.
static int merge_legs(Leg *out, const Leg *leg, int count, End start, End end, double least, double r, double tol)
{
    enum { TRIES = 16 };  // pieces that do not do yet, before it gives up
    const double near = 1.5 * tol;
    // The bends of a wide line get a little smaller by this, a thin one only moves.
    const int fewest = r < 32 * tol ? 2 : 3;
    int n = 0;
    for (int i = 0, next; i < count; i = next) {
        Leg v = leg[i], piece = v;
        // All ends so far are near any line from the first one between right and left.
        Point z = i + 1 < count ? leg[i + 1].p : end.p, q = sub(z, v.p), left = {0}, right = {0}, low = v.u, high = v.u;
        double size = v.len, far = 0;
        bool alone = i + fewest > count || beyond(&start, v.p, v.u, r, tol) || beyond(&end, z, v.u, r, tol);
        next = i + 1;
        for (int j = i + 1; !alone && j < count && j < next + TRIES; ++j) {
            Leg w = leg[j];
            z = j + 1 < count ? leg[j + 1].p : end.p;
            if (cross(low, w.u) < 0) low = w.u;
            if (cross(high, w.u) > 0) high = w.u;
            if (!(dot(low, high) >= least) || beyond(&start, w.p, w.u, r, tol) || beyond(&end, z, w.u, r, tol)) break;
            if (size > near) {
                Point side = mul(normal(q), near / size), a = add(q, side), b = sub(q, side);
                if (!far || cross(left, a) < 0) left = a;
                if (!far || cross(right, b) > 0) right = b;
                far = fmax(far, size);
            }
            q = sub(z, v.p);
            size = sqrt(dot(q, q));
            if (size < far - near || (far && !(cross(left, q) <= 0 && cross(right, q) >= 0))) break;
            if (!(size > .01 * tol) || j - i + 1 < fewest) continue;
            // An end that shows keeps its direction. But no border may run backwards for
            // it, nor visibly askew.
            bool first = !i && start.shows, last = j + 1 == count && end.shows;
            Point u = mul(q, 1 / size), from = first ? v.from : u, to = last ? w.to : u;
            double s = fabs(cross(u, from)), t = fabs(cross(u, to));
            if (r * fmax(s, t) > .499 * size || r * (1 - fmin(dot(u, from), dot(u, to))) > .5 * tol ||
                !(fmax(start.mitred * s, end.mitred * t) <= tol) || (!first && beyond(&start, v.p, u, r, tol)) ||
                (!last && beyond(&end, z, u, r, tol)))
                continue;
            piece = (Leg){.p = v.p, .u = u, .from = from, .to = to, .len = size};
            next = j + 1;
        }
        out[n++] = piece;
    }
    return n;
}

// The same for a whole line, which has such ends at each corner that shows. from, to: do its own?
static int merge_line(Leg *leg, int count, Point end, bool closed, bool from_shows, bool to_shows, Pen pen, double tol)
{
    const double r = .5 * pen.width, limit = 1 + tol / r,
                 least = pen.join == 1 ? -2 : fmax(.5, 2 / (limit * limit) - 1);
    const Leg first = leg[0], last = leg[count - 1];
    const bool corner = closed && dot(last.to, first.from) < least;
    int n = 0;
    for (int i = 0, j; i < count; i = j) {
        for (j = i + 1; j < count && !(dot(leg[j - 1].to, leg[j].from) < least);) ++j;
        End from = i        ? corner_end(leg + i - 1, leg + i, true, pen)
                   : corner ? corner_end(&last, &first, true, pen)
                            : (End){first.p, first.from, 1, 0, from_shows};
        End to = j < count ? corner_end(leg + j - 1, leg + j, false, pen)
                 : corner  ? corner_end(&last, &first, false, pen)
                           : (End){end, last.to, -1, 0, to_shows};
        n += merge_legs(leg + n, leg + i, j - i, from, to, least, r, tol);
    }
    return n;
}

static bool polygon(Builder *out, Matrix m, Point a, Point b, Point c)
{ return put(out, m, MOVE, a) && put(out, m, LINE, b) && put(out, m, LINE, c) && close_path(out); }

// Pieces which go on from each other make one polygon. All polygons of a
// stroke wind the same way. end is where an open line ends.
static bool outline_legs(Builder *out, Matrix m, const Leg *leg, int count, const Point *end, double r)
{
    int first = 0;
    while (first < count && leg[first].on) ++first;
    if (first == count) {
        // A closed line without a corner has two borders.
        for (int i = 0; i < count; ++i)
            if (!put(out, m, i ? LINE : MOVE, sub(leg[i].p, leg[i].side))) return false;
        if (!close_path(out)) return false;
        for (int i = count; i--;)
            if (!put(out, m, i + 1 < count ? LINE : MOVE, add(leg[i].p, leg[i].side))) return false;
        return close_path(out);
    }
    for (int i = 0, j; i < count; i = j) {
        const Leg *s = leg + (first + i) % count, *t = s;
        if (!s->fold && !put(out, m, MOVE, sub(s->p, s->side))) return false;
        for (j = i + 1; j < count && !s->fold; ++j) {
            const Leg *q = leg + (first + j) % count;
            if (!q->on || q->fold) break;
            if (!put(out, m, LINE, sub(q->p, q->side))) return false;
            t = q;
        }
        int next = (int)(t - leg) + 1;
        const Leg *q = next < count ? leg + next : end ? NULL : leg;
        Point z = q ? q->p : *end, side = q && q->on ? q->side : mul(normal(t->to), r);
        if (s->fold) {
            // The pen is wider than the bend. The two ends cross, and beyond
            // that point they cover their part the other way round.
            double k = s->len / dot(sub(s->side, side), s->u);
            Point x = add(s->p, mul(s->side, k));
            Point a = sub(s->p, s->side), b = sub(z, side), c = add(z, side), d = add(s->p, s->side);
            if (!(k > 0 ? polygon(out, m, a, b, x) && polygon(out, m, x, d, c)
                        : polygon(out, m, x, c, d) && polygon(out, m, b, a, x)))
                return false;
            continue;
        }
        if (!put(out, m, LINE, sub(z, side)) || !put(out, m, LINE, add(z, side))) return false;
        for (int k = j; k-- > i;) {
            const Leg *l = leg + (first + k) % count;
            if (!put(out, m, LINE, add(l->p, l->side))) return false;
        }
        if (!close_path(out)) return false;
    }
    return true;
}

// Ends without a cap, in lines cut by seen_only().
#define CUT_FROM CONTROL
#define CUT_TO CURVE
enum { FEW = 24 };
static bool outline_run(Builder *out, Matrix m, Pen pen, const Vertex *v, int n, double tol)
{
    if (n < 2) return true;
    bool closed = v[n - 1].verb == CLOSE;
    double r = pen.width * 0.5, miter = pen.join ? 0 : pen.miter;
    Leg few[FEW], *leg = n <= FEW ? few : mem_new((size_t)n, sizeof *leg);
    if (!leg) return false;
    int count = join_ends(leg, find_legs(leg, IDENTITY, v, n, NULL), r, tol);
    bool from = v[0].verb != CUT_FROM, to = v[n - 1].verb != CUT_TO, flat = !closed && pen.cap != 1;
    if (count > 1) count = merge_line(leg, count, v[n - 1].p, closed, flat || !from, flat || !to, pen, tol);
    bool ok = count || pen.cap != 1 || !from || !to || disk(out, m, v[0].p, r, tol);
    for (int i = 0; ok && i < count; ++i) {
        const Leg *last = i ? leg + i - 1 : closed ? leg + count - 1 : NULL;
        Point u = leg[i].from;
        leg[i].on = last && goes_on(last, leg + i, r, miter, tol);
        leg[i].side = mul(normal(leg[i].on ? add(last->to, u) : u), leg[i].on ? r / (1 + dot(last->to, u)) : r);
        if (last && !leg[i].on) ok = join(out, m, pen, leg[i].p, last->to, u, tol);
    }
    if (count) {
        ok = ok && outline_legs(out, m, leg, count, closed ? NULL : &v[n - 1].p, r);
        if (!closed && from) ok = ok && cap(out, m, pen, v[0].p, mul(leg[0].from, -1), tol);
        if (!closed && to) ok = ok && cap(out, m, pen, v[n - 1].p, leg[count - 1].to, tol);
    }
    if (leg != few) mem_free(leg);
    return ok;
}

// Where in a period of a long list of dashes is this place? At the first length that begins there, if one does.
static int find_length(const Dash *d, double place)
{
    const int n = d->n & 1 ? 2 * d->n : d->n;
    int low = 0, high = n;
    while (low < high) {
        const int mid = (low + high) / 2;
        if (d->starts[mid] < place) low = mid + 1;
        else high = mid;
    }
    return low < n && d->starts[low] == place ? low : low - 1;
}

// Each part of the period gets one dash, with all the ink that lies in it.
static Dash *gather(const Dash *d, int parts, Arena *arena)
{
    const int n = d->n & 1 ? 2 * d->n : d->n;
    const double part = d->period / parts;
    double *lengths = take(arena, 4 * (size_t)parts, sizeof *lengths), at = 0;
    Dash *few = take(arena, 1, sizeof *few);
    if (!lengths || !few) return NULL;
    double *starts = lengths + 2 * parts;
    memset(lengths, 0, 2 * (size_t)parts * sizeof *lengths);
    for (int i = 0, k = 0; i < n; ++i) {
        double from = at;
        at += d->lengths[i % d->n];
        for (; k + 1 < parts && at >= (k + 1) * part; from = ++k * part)
            if (!(i & 1)) lengths[2 * k] += (k + 1) * part - from;
        if (!(i & 1)) lengths[2 * k] += at - from;
    }
    for (int k = 0; k < parts; ++k) {
        lengths[2 * k] = fmin(lengths[2 * k], part);
        lengths[2 * k + 1] = part - lengths[2 * k];
        starts[2 * k] = k * part;
        starts[2 * k + 1] = k * part + lengths[2 * k];
    }
    *few = (Dash){2 * parts, d->phase, d->period, d->duty, lengths, starts, NULL};
    return few;
}

bool index_dash(Dash *d, Arena *arena)
{
    enum { MANY = 256, STEP = 4 };
    const int n = d->n & 1 ? 2 * d->n : d->n;
    if (n > MANY) {
        double *starts = take(arena, (size_t)n, sizeof *starts), at = 0;
        if (!starts) return false;
        for (int i = 0; i < n; at += d->lengths[i++ % d->n]) starts[i] = at;
        d->starts = starts;
    }
    int parts = 1;
    while (parts * STEP < n / 2) parts *= STEP;
    for (; parts; parts /= STEP) {
        Dash *few = gather(d, parts, arena);
        if (!few) return false;
        d->coarse = few;
        d = few;
    }
    return true;
}

// At a genuine corner a join is solid only when the dash reaches the
// corner and continues on the next segment. A dash sequence begins
// and ends with caps, including at the moveto of a closed subpath.
bool ink_across(const Dash *d, double phase)
{
    double x = (phase - floor(phase)) * d->period;
    int n = (d->n & 1) ? 2 * d->n : d->n;
    if (d->starts) {
        const int i = find_length(d, x);
        return !(i & 1) && d->starts[i] != x;
    }
    double end = 0;
    for (int i = 0; i < n; ++i) {
        end += d->lengths[i % d->n];
        // Even a zero-length gap separates the two butt caps.
        if (x == end || x == 0) return false;
        if (x < end) return !(i & 1);
    }
    return false;
}

// The dashes of a curve do not end at the corners of its flattened pieces.
// Between those the borders always go on, even around the inside of a bend.
bool dash_outline(Builder *out, Builder *solid, Path input, Matrix m, Pen pen, double tol)
{
    double norm = .5 * (hypot(m.a + m.d, m.b - m.c) + hypot(m.a - m.d, m.b + m.c));
    out->n = solid->n = 0;
    if (!pen.dash || !(norm > 0 && norm < 1e30)) return false;
    pen.dash = few_dashes(pen.dash, norm);
    Builder flat = {0};
    bool ok = flatten_fill(&flat, input, IDENTITY, tol / norm);
    Matrix project = IDENTITY;
    if (pen.width) tol /= norm;
    else {
        project = m;
        m = IDENTITY;
        pen.width = 1;
    }
    double r = pen.width * .5;
    Leg *leg = ok && flat.n ? mem_new((size_t)flat.n, sizeof *leg) : NULL;
    ok = ok && (leg || !flat.n);
    for (int a = 0, z; ok && a < flat.n; a = z) {
        for (z = a + 1; z < flat.n && flat.v[z].verb != MOVE;) ++z;
        int count = find_legs(leg, project, flat.v + a, z - a, pen.dash);
        if (!count) continue;
        for (int i = 0; ok && i < count; ++i) {
            const Leg *last = leg + i - 1;
            Point u = leg[i].u;
            leg[i].on = i && (dot(last->u, u) >= .99 || goes_on(last, leg + i, r, 0, tol));
            leg[i].side = mul(normal(leg[i].on ? add(last->u, u) : u), leg[i].on ? r / (1 + dot(last->u, u)) : r);
            if (i && !leg[i].on && ink_across(pen.dash, leg[i].phase))
                ok = join(solid, m, pen, leg[i].p, last->u, u, tol);
        }
        for (int i = 0; i < count; ++i) {
            Point u = leg[i].u;
            double change = i + 1 < count && leg[i + 1].on ? dot(leg[i + 1].side, u) : 0;
            leg[i].fold = fabs(change - dot(leg[i].side, u)) > leg[i].len;
        }
        Point end = map(project, flat.v[z - 1].p.x, flat.v[z - 1].p.y);
        ok = ok && outline_legs(out, m, leg, count, &end, r);
    }
    mem_free(leg);
    clear_path(&flat);
    return ok;
}

// For a straight stroke, projecting caps cover every gap no longer
// than the pen width. Round caps have a small scallop between dashes,
// bounded by the sagitta at the midpoint of the widest gap. Collapse
// the interior only if even that deviation fits the flattening budget.
// Both ends are placed from the pattern, including zero-length on runs.
static bool envelope(Builder *out, Matrix m, Pen pen, Point a, Point b, double length, double tol, bool *done)
{
    const Dash *dash = pen.dash;
    double period = dash->period;
    if (!pen.cap || length <= 64 * period || dash->starts) return true;
    int n = (dash->n & 1) ? dash->n * 2 : dash->n;
    double gap = 0;
    for (int i = 1; i < n; i += 2) gap = fmax(gap, dash->lengths[i % dash->n]);
    // The projected endpoints of a hairline are in device space.
    // Keep length in dash units when locating the two end caps.
    double reach = hypot(b.x - a.x, b.y - a.y);
    gap *= reach / length;
    if (gap > pen.width) return true;
    double ratio = gap / pen.width;
    double sag = .5 * gap * ratio / (1 + sqrt(fmax(0, 1 - ratio * ratio)));
    if (pen.cap == 1 && sag > tol * .25) return true;

    double phase = fmod(fmod(length, period) + dash->phase, period);
    // At an integral number of cycles fmod can return a value one
    // rounding error short of a full period. Keep the final dot.
    double eps = fmin(1e-7 * period, 8 * DBL_EPSILON * length);
    if (period - phase <= eps) phase = 0;
    double begin = period, tail = period, offset = 0;
    for (int i = 0; i < n; i += 2) {
        double on = dash->lengths[i % dash->n];
        double d = offset - dash->phase;
        if (d + on < 0 || (d + on == 0 && on > 0)) d += period;
        begin = fmin(begin, fmax(d, 0));
        d = phase - offset;
        if (fabs(d) <= eps) d = 0;
        if (d < 0 || (d == 0 && on > 0)) d += period;
        tail = fmin(tail, fmax(0, d - on));
        offset += on + dash->lengths[(i + 1) % dash->n];
    }
    Point u = mul(sub(b, a), 1 / length);
    Vertex segment[2] = {{add(a, mul(u, begin)), MOVE}, {sub(b, mul(u, tail)), LINE}};
    *done = true;
    return outline_run(out, m, pen, segment, 2, tol);
}

// Between which lengths does the line from a to z run through a box? None: to < from.
static void within(Box b, Point a, Point z, double len, double *from, double *to)
{
    double lo = 0, hi = 1, at[2] = {a.x, a.y}, way[2] = {z.x - a.x, z.y - a.y}, low[2] = {b.x0, b.y0},
           high[2] = {b.x1, b.y1};
    for (int k = 0; k < 2; ++k) {
        if (way[k]) {
            double s = (low[k] - at[k]) / way[k], t = (high[k] - at[k]) / way[k];
            lo = fmax(lo, fmin(s, t));
            hi = fmin(hi, fmax(s, t));
        } else if (at[k] < low[k] || at[k] > high[k]) hi = -1;
    }
    *from = lo <= hi ? lo * len : INFINITY;
    *to = lo <= hi ? hi * len : -INFINITY;
}

// In which interval is a dash pattern at this phase, and how much of it is left?
static int interval(const Dash *dash, double phase, double *left)
{
    int index = 0;
    if (dash->starts) {
        index = find_length(dash, phase);
        *left = fmax(dash->starts[index] + dash->lengths[index % dash->n] - phase, 0);
        return index;
    }
    // At an exact phase boundary a zero-length *on* interval is a dot
    // with round caps, including the very first interval of the subpath.
    while (phase > 0 && phase >= dash->lengths[index % dash->n]) {
        phase -= dash->lengths[index % dash->n];
        if (++index > 2 * dash->n) return -1;
    }
    *left = dash->lengths[index % dash->n] - phase;
    return index;
}

// With near, a box in the picture beyond which the line is not to be seen, and
// the length along the line at each corner, only what is in sight is walked.
static bool dashed(Builder *out, Builder *run, Matrix m, Pen pen, const Vertex *v, int n, double tol,
                   const double *along, const Box *near)
{
    const Dash *dash = pen.cap ? pen.dash : few_dashes(pen.dash, longest(m));
    // Lengths and phase are always in user units. Only after placing
    // the dashes does a hairline acquire its one-pixel device pen.
    bool hairline = !pen.width;
    Matrix project = hairline ? m : IDENTITY, place = m;
    if (hairline) {
        pen.width = 1;
        m = IDENTITY;
    }
    double remaining;
    int index = interval(dash, dash->phase, &remaining), budget = 100000;
    if (index < 0) return false;
    bool start = true, hidden = false;
    if (n < 2) return true;
    // Ignore repeated vertices within the line. An entirely degenerate
    // subpath is a single dot, with no tangent for a square cap.
    while (n > 1 && v[n - 2].p.x == v[n - 1].p.x && v[n - 2].p.y == v[n - 1].p.y) --n;
    if (n == 1) return (index & 1) || pen.cap != 1 || disk(out, m, map(project, v->p.x, v->p.y), pen.width * .5, tol);
    run->n = 0;
    Point from_there = map(place, v->p.x, v->p.y);
    for (int i = 1; i < n; ++i) {
        Point a = v[i - 1].p, z = v[i].p, d = sub(z, a), there = from_there, here = map(place, z.x, z.y);
        from_there = here;
        if (near) {
            if ((here.y < near->y0 && there.y < near->y0) || (here.y > near->y1 && there.y > near->y1) ||
                (here.x < near->x0 && there.x < near->x0) || (here.x > near->x1 && there.x > near->x1)) {
                hidden = true;
                continue;
            }
            if (hidden) index = interval(dash, fmod(dash->phase + along[i - 1], dash->period), &remaining);
            if (index < 0) return false;
            start |= hidden;
            hidden = false;
        }
        double len = hypot(d.x, d.y);
        if (len <= 1e-30) continue;
        if (n == 2 && pen.cap && len > 64 * dash->period) {
            bool done = false;
            Point lo = map(project, a.x, a.y), hi = map(project, z.x, z.y);
            if (!envelope(out, m, pen, lo, hi, len, tol, &done)) return false;
            if (done) return true;
        }
        double pos = 0, from = 0, to = len;
        if (near && len > dash->period) within(*near, there, here, len, &from, &to);
        if (to - from > 100000 * dash->period) return false;
        while (pos < len || (i == n - 1 && !remaining)) {
            // Go past whole periods that nobody sees.
            double next = pos < from ? from < len ? from : len : pos > to ? len : pos;
            if (next - pos >= dash->period) {
                pos = fmin(pos + floor((next - pos) / dash->period) * dash->period, len);
                start = true;
            }
            double take_len = len - pos < remaining ? len - pos : remaining;
            double end = take_len == len - pos ? len : pos + take_len;
            if (end < from || pos > to) start = true;
            else if (--budget < 0) return false;
            else if (!(index & 1) && take_len == 0 && pen.cap == 2) {
                // A zero-length dash has the tangent of its host line.
                // A zero-length subpath alone has no such direction.
                Point p = pos == 0 ? a : add(a, mul(d, pos / len));
                Point tangent = {project.a * d.x + project.c * d.y, project.b * d.x + project.d * d.y};
                double size = hypot(tangent.x, tangent.y);
                if (!(size > 0)) return false;
                Point u = mul(tangent, 1 / size);
                p = map(project, p.x, p.y);
                double r = pen.width * .5;
                if (!strip(out, m, sub(p, mul(u, r)), add(p, mul(u, r)), u, r)) return false;
            } else if (!(index & 1)) {
                if (start) {
                    Point p = pos == 0 ? a : add(a, mul(d, pos / len));
                    if (!put(run, project, MOVE, p)) return false;
                    start = false;
                }
                Point p = end == len ? z : add(a, mul(d, end / len));
                if (!put(run, project, LINE, p)) return false;
            }
            pos = end;
            remaining -= take_len;
            if (remaining <= 0) {
                start = true;
                remaining = dash->lengths[++index % dash->n];
            }
        }
    }
    // Closepath contributes a line to the dash sequence. Its endpoint
    // and the initial moveto still delimit the sequence, so each gets
    // its dash cap even if the two ends coincide. Interior vertices
    // within the same on interval keep their ordinary line joins.
    int begin = 0;
    while (begin < run->n) {
        int end = begin + 1;
        while (end < run->n && run->v[end].verb != MOVE) ++end;
        if (!outline_run(out, m, pen, run->v + begin, end - begin, tol)) return false;
        begin = end;
    }
    return true;
}

bool lay_dashes(Dashes *d, Arena *arena, Path input, Matrix m, Pen pen, double tol)
{
    double norm = .5 * (hypot(m.a + m.d, m.b - m.c) + hypot(m.a - m.d, m.b + m.c));
    if (!(norm > 0 && norm < 1e30)) return false;
    Builder flat = {0};
    bool ok = flatten_pen(&flat, input, IDENTITY, tol / norm, fmin(.3, 40 * tol) / norm, pen.join == 1, true);
    if (pen.width) tol /= norm;
    // For wider pens see vast().
    ok = ok && !(pen.width > 0x1p24 * tol);
    Vertex *v = ok ? take(arena, (size_t)flat.n + 1, sizeof *v) : NULL;
    double *along = v ? take(arena, (size_t)flat.n + 1, sizeof *along) : NULL, sum = 0;
    if (along) {
        Box b = {INFINITY, INFINITY, -INFINITY, -INFINITY};
        for (int i = 0; i < flat.n; ++i) {
            Point p = flat.v[i].p, q = map(m, p.x, p.y);
            sum = flat.v[i].verb == MOVE ? 0 : sum + hypot(p.x - flat.v[i - 1].p.x, p.y - flat.v[i - 1].p.y);
            v[i] = flat.v[i];
            along[i] = sum;
            b = (Box){q.x < b.x0 ? q.x : b.x0, q.y < b.y0 ? q.y : b.y0, q.x > b.x1 ? q.x : b.x1,
                      q.y > b.y1 ? q.y : b.y1};
        }
        // The corner of a miter or square is the farthest from the line that ink lies.
        double far = .5 * (pen.width ? pen.width * norm : 1) * fmax(1.4143, pen.join ? 1 : pen.miter) + 1;
        *d = (Dashes){pen, m, {b.x0 - far, b.y0 - far, b.x1 + far, b.y1 + far}, tol, far, v, along, flat.n};
    }
    clear_path(&flat);
    return along != NULL;
}

bool dashes_in(Builder *out, const Dashes *d, Box clip)
{
    Box near = {clip.x0 - d->far, clip.y0 - d->far, clip.x1 + d->far, clip.y1 + d->far};
    Builder run = {0};
    bool ok = true;
    out->n = 0;
    for (int a = 0, z; ok && a < d->n; a = z) {
        for (z = a + 1; z < d->n && d->v[z].verb != MOVE;) ++z;
        ok = dashed(out, &run, d->m, d->pen, d->v + a, z - a, d->tol, d->along + a, &near);
    }
    clear_path(&run);
    return ok;
}

// The joins of a pen that has been cut down by the factor `cut` lack something:
// the edge of a bevel is nearer to the corner than the pen is wide, and a round
// one covers all in sight, so that nothing else of the stroke matters.
static bool corner(Builder *out, Builder *flat, Matrix m, Pen pen, double cut, Point c, Point prev, Point next,
                   double tol)
{
    double turn = cross(prev, next), r = pen.width * .5;
    if (fabs(turn) < 1e-14 && (pen.join != 1 || dot(prev, next) >= 0)) return true;
    if (pen.join == 1) {
        flat->n = 0;
        return disk(out, m, c, r, tol);
    }
    Point sum = add(prev, next);
    double divisor = .5 * dot(sum, sum);
    if (pen.join == 0 && 2 <= divisor * pen.miter * pen.miter) return true;
    r *= fmin(cut, 1 / sqrt(.5 * divisor));
    Point a = mul(normal(prev), -r), b = mul(normal(next), -r);
    if (turn < 0) {
        Point t = a;
        a = mul(b, -1);
        b = mul(t, -1);
    }
    return put(out, m, MOVE, c) && put(out, m, LINE, add(c, a)) && put(out, m, LINE, add(c, b)) && close_path(out);
}

// Only where two lines meet is a corner, not at the vertices of a flat curve.
static bool corners(Builder *out, Builder *flat, Matrix m, Pen pen, double cut, Path path, double tol)
{
    Point first = {0}, last = {0};
    bool fresh = true, opened = false, straight = false;  // is there a line at the start, and before this place
    for (int i = 0; i < path.n && flat->n; ++i) {
        const Vertex *v = path.v + i;
        if (v->verb == MOVE) {
            fresh = true;
            opened = straight = false;
            continue;
        }
        if (v->verb != LINE && v->verb != CLOSE) {
            fresh = straight = false;
            continue;
        }
        Point d = sub(v->p, v[-1].p);
        double len = hypot(d.x, d.y);
        if (len > 1e-30) {
            Point u = mul(d, 1 / len);
            if (straight && !corner(out, flat, m, pen, cut, v[-1].p, last, u, tol)) return false;
            if (fresh) {
                first = u;
                opened = true;
            }
            last = u;
            straight = true;
            fresh = false;
        }
        if (v->verb == CLOSE && opened && straight && !corner(out, flat, m, pen, cut, v->p, last, first, tol))
            return false;
    }
    return true;
}

// No frame has anything farther from the origin than 2^24 tolerances. A pen
// that covers all that from every vertex need not be wider, nor smooth at its
// edge. The painters are spared numbers without any room for fractions.
static bool vast(Builder *out, Builder *flat, Matrix m, Pen *pen, Path path, double seen, double *tol)
{
    Matrix back;
    if (!invert(m, &back)) return true;
    double far = 0, end = 0;
    for (int i = 0; i < 4; ++i) {
        Point p = map(back, i & 1 ? seen : -seen, i & 2 ? seen : -seen);
        far = fmax(far, hypot(p.x, p.y));
    }
    for (int i = 0; i < flat->n; ++i) end = fmax(end, hypot(flat->v[i].p.x, flat->v[i].p.y));
    double reach = far + end, cut = pen->width / (2.2 * reach);
    if (!(cut > 1)) return true;
    pen->width = 2.2 * reach;
    *tol = fmax(*tol, .05 * reach);
    return pen->dash || corners(out, flat, m, *pen, cut, path, *tol);
}

// ---- What nobody sees ----
// A wide line that goes to and fro over a page covers it again and again. In a
// grid of squares of four pixels note which ones a single piece covers whole.
// A later piece with nothing but such squares under it, its joins and any cap
// included, can be left out: the ends where the line is cut are covered too.
// When few squares are left open, their pixels take their place, each divided
// into 64 parts: the border of all that the line covers runs through them.
enum { SQUARE = 4, STACK = 16, LEFT = 1024 };
typedef struct {
    Box box;
    int w, h, words, open;      // open: squares not covered yet
    uint64_t *covered, *stack;  // a bit for each square, and for STACK of them below each other
    int left;                   // pixels not covered yet, -1 before they count
    float x[LEFT * SQUARE * SQUARE], y[LEFT * SQUARE * SQUARE];  // their centres
    uint64_t part[LEFT * SQUARE * SQUARE];                       // and parts covered
} Ground;
typedef struct {
    Point v[4];
} Quad;  // in squares, around either way

static Quad quad(const Ground *g, Matrix m, Point a, Point b, Point u, double r, double beyond)
{
    Point n = mul(normal(u), r), v[4] = {sub(a, mul(u, beyond)), a, add(b, mul(u, beyond)), b};
    v[1] = add(v[0], n);
    v[0] = sub(v[0], n);
    v[3] = sub(v[2], n);
    v[2] = add(v[2], n);
    Quad q;
    for (int i = 0; i < 4; ++i) {
        Point p = map(m, v[i].x, v[i].y);
        q.v[i] = (Point){(p.x - g->box.x0) / SQUARE, (p.y - g->box.y0) / SQUARE};
    }
    return q;
}

// Where the quad begins and ends at a height, empty beyond its ends.
static void across(const Quad *q, double y, double *lo, double *hi)
{
    *lo = INFINITY;
    *hi = -INFINITY;
    for (int i = 0; i < 4; ++i) {
        Point a = q->v[i], b = q->v[(i + 1) & 3];
        if ((a.y > y && b.y > y) || (a.y < y && b.y < y)) continue;
        double x = a.y == b.y ? a.x : a.x + (y - a.y) / (b.y - a.y) * (b.x - a.x), z = a.y == b.y ? b.x : x;
        *lo = fmin(*lo, fmin(x, z));
        *hi = fmax(*hi, fmax(x, z));
    }
}

// The squares it touches from row j to k, or those it covers in row j.
static void squares(const Ground *g, const Quad *q, int j, int k, bool cover, int *from, int *to)
{
    const double slack = 1. / 64;  // the outline is not exact
    double a, b, c, d;
    across(q, j, &a, &b);
    across(q, k, &c, &d);
    if (cover) {
        a = ceil(fmax(a, c) + slack);
        b = floor(fmin(b, d) - slack);
    } else {
        for (int i = 0; i < 4; ++i)
            if (q->v[i].y >= j && q->v[i].y <= k) {
                a = fmin(a, q->v[i].x);
                b = fmax(b, q->v[i].x);
            }
        a = floor(fmin(a, c) - slack);
        b = ceil(fmax(b, d) + slack);
    }
    *from = a > 0 ? (int)fmin(a, g->w) : 0;
    *to = b < g->w ? (int)fmax(b, 0) : g->w;
}

static inline uint64_t bits(int from, int to)
{
    int n = to - from < 64 - from % 64 ? to - from : 64 - from % 64;
    return (n == 64 ? ~UINT64_C(0) : (UINT64_C(1) << n) - 1) << (from % 64);
}

static bool all_covered(const uint64_t *row, int from, int to)
{
    for (int x = from; x < to; x += 64 - x % 64)
        if (bits(x, to) & ~row[x / 64]) return false;
    return true;
}

// Are all squares covered that the quad touches? Or cover those inside it.
static bool ground(Ground *g, const Quad *q, bool cover)
{
    double top = INFINITY, bottom = -INFINITY;
    for (int i = 0; i < 4; ++i) {
        top = fmin(top, q->v[i].y);
        bottom = fmax(bottom, q->v[i].y);
    }
    if (!(bottom - top < 1e9)) return false;
    top = fmax(floor(top - 1. / 64), 0);
    bottom = fmin(ceil(bottom + 1. / 64), g->h);
    for (int j = (int)top, end = (int)bottom, from, to; j < end;) {
        int k = j / STACK, stop = (k + 1) * STACK < end ? (k + 1) * STACK : end;
        uint64_t *stack = g->stack + (size_t)k * (size_t)g->words;
        squares(g, q, j, stop, false, &from, &to);
        if (all_covered(stack, from, to)) {
            j = stop;
            continue;
        }
        for (; j < stop; ++j) {
            uint64_t *row = g->covered + (size_t)j * (size_t)g->words;
            squares(g, q, j, j + 1, cover, &from, &to);
            if (!cover) {
                if (!all_covered(row, from, to)) return false;
                continue;
            }
            for (int x = from; x < to; x += 64 - x % 64) {
                g->open -= __builtin_popcountll(bits(x, to) & ~row[x / 64]);
                row[x / 64] |= bits(x, to);
            }
        }
        if (cover)
            for (int x = 0; x < g->words; ++x) {
                uint64_t all = ~UINT64_C(0);
                for (int i = k * STACK; i < (k + 1) * STACK && i < g->h; ++i)
                    all &= g->covered[(size_t)i * (size_t)g->words + (size_t)x];
                stack[x] = all;
            }
    }
    return true;
}

static void find_left(Ground *g)
{
    g->left = 0;
    for (int j = 0; j < g->h * SQUARE; ++j)
        for (int i = 0; i < g->w * SQUARE; ++i) {
            if (g->covered[(size_t)(j / SQUARE) * (size_t)g->words + (size_t)(i / SQUARE / 64)] >> (i / SQUARE % 64) &
                1)
                continue;
            if (i >= g->box.x1 - g->box.x0 || j >= g->box.y1 - g->box.y0) continue;
            g->x[g->left] = (float)i + .5f;
            g->y[g->left] = (float)j + .5f;
            g->part[g->left++] = 0;
        }
}

// The same with the pixels that are left: does the piece touch any, with its
// ends drawn out so far? Then take away those it covers.
static bool touches_left(Ground *g, Matrix m, Point a, Point b, Point u, double r, double far)
{
    Point c = map(m, .5 * (a.x + b.x), .5 * (a.y + b.y)), o = map(m, 0, 0), d = sub(b, a);
    double half = .5 * hypot(d.x, d.y);
    if (half < 1e-6 * r) half = 1e-6 * r;
    // Any place is c + s*across + t*along. Inside both are between -1 and 1.
    Point n = sub(map(m, -u.y * r, u.x * r), o), l = sub(map(m, u.x * half, u.y * half), o);
    double det = cross(n, l), hs = .5 * (fabs(l.x) + fabs(l.y)) / fabs(det),
           ht = .5 * (fabs(n.x) + fabs(n.y)) / fabs(det);
    if (!(hs + ht < 1e30)) return true;
    c = sub(c, (Point){g->box.x0, g->box.y0});
    const float sx = (float)(l.y / det), sy = (float)(-l.x / det), s0 = (float)(-(c.x * l.y - c.y * l.x) / det);
    const float tx = (float)(-n.y / det), ty = (float)(n.x / det), t0 = (float)(-(c.y * n.x - c.x * n.y) / det);
    const float s1 = (float)(1 + 1.01 * hs), t1 = (float)(1 + far / half + 1.01 * ht);
    int any = 0;
    for (int i = 0; i < g->left; ++i) {
        float s = sx * g->x[i] + sy * g->y[i] + s0, t = tx * g->x[i] + ty * g->y[i] + t0;
        any |= (fabsf(s) <= s1) & (fabsf(t) <= t1);
    }
    if (!any) return false;
    float ds[64], dt[64];
    for (int i = 0; i < 64; ++i) {
        float x = ((float)(i % 8) - 3.5f) / 8, y = ((float)(i / 8) - 3.5f) / 8;
        ds[i] = sx * x + sy * y;
        dt[i] = tx * x + ty * y;
    }
    // A part counts as covered if less than 1/250 of a pixel is missing.
    const float s2 = (float)(1 + hs / 7), t2 = (float)(1 + far / half + ht / 7), s3 = (float)(1 - .97 * hs / 8),
                t3 = (float)(1 - .97 * ht / 8);
    bool seen = false;
    int k = 0;
    for (int cover = 0; cover <= seen; ++cover)
        for (int i = 0; i < g->left; ++i) {
            float s = sx * g->x[i] + sy * g->y[i] + s0, t = tx * g->x[i] + ty * g->y[i] + t0;
            uint64_t hit = 0;
            if (fabsf(s) <= s1 && fabsf(t) <= t1) {
                if (cover)
                    for (int j = 0; j < 64; ++j)
                        hit |= (uint64_t)((fabsf(s + ds[j]) <= s3) & (fabsf(t + dt[j]) <= t3)) << j;
                else
                    for (int j = 0; j < 64; ++j)
                        hit |= (uint64_t)((fabsf(s + ds[j]) <= s2) & (fabsf(t + dt[j]) <= t2)) << j;
            }
            if (!cover && (hit & ~g->part[i])) {
                seen = true;
                break;
            }
            if (!cover) continue;
            g->x[k] = g->x[i];
            g->y[k] = g->y[i];
            g->part[k] = g->part[i] | hit;
            k += g->part[k] != ~UINT64_C(0);
        }
    if (seen) g->left = k;
    return seen;
}

// How far the join between two directions goes beyond the end of the first line,
// in radii. Without one of them expect any cap or join.
static double reach(Pen pen, Point u, Point v)
{
    if (!(dot(u, u) > 0 && dot(v, v) > 0)) return pen.join ? 1 : fmax(1, pen.miter);
    double sine = fabs(cross(u, v)), miter = .5 * dot(add(u, v), add(u, v));
    if (pen.join == 0 && 2 <= miter * pen.miter * pen.miter) return sine / fmin(miter, 1);
    return dot(u, v) > 0 ? sine : 1;
}

static Point direction(Point a, Point b)
{
    Point d = sub(b, a);
    double len = hypot(d.x, d.y);
    return len > 1e-30 ? mul(d, 1 / len) : (Point){0};
}

static bool seen_only(Builder *flat, Matrix m, Pen pen, Box clip)
{
    double det = fabs(m.a * m.d - m.b * m.c), norm = .5 * (hypot(m.a + m.d, m.b - m.c) + hypot(m.a - m.d, m.b + m.c));
    // Too narrow to cover a square, or nothing to gain.
    if (flat->n < 512 || pen.dash || !(pen.width * det / norm > 1.5 * SQUARE) || !nonempty(clip)) return true;
    Ground *g = mem_new(1, sizeof *g);
    Byte *seen = mem_new((size_t)flat->n, 1);
    if (!g || !seen) {
        mem_free(g);
        mem_free(seen);
        return false;
    }
    g->box = clip;
    g->w = (int)ceil((clip.x1 - clip.x0) / SQUARE);
    g->h = (int)ceil((clip.y1 - clip.y0) / SQUARE);
    g->words = g->w / 64 + 1;
    g->open = g->w * g->h;
    g->left = -1;
    g->covered = mem_zero((size_t)g->words * (size_t)(g->h + g->h / STACK + 1), sizeof *g->covered);
    g->stack = g->covered + (size_t)g->words * (size_t)g->h;
    Builder out = {0};
    bool ok = g->covered != NULL;
    double r = pen.width * .5;
    for (int a = 0, z; ok && a < flat->n; a = z) {
        const Vertex *v = flat->v;
        for (z = a + 1; z < flat->n && v[z].verb != MOVE;) ++z;
        int first = 0;  // that is left out
        Point last = {0}, u = z > a + 1 ? direction(v[a].p, v[a + 1].p) : last;
        for (int i = a + 1; i < z; ++i) {
            Point next = i + 1 < z ? direction(v[i].p, v[i + 1].p) : (Point){0};
            Point way = dot(u, u) > 0 ? u : (Point){1, 0};
            double far = r * fmax(reach(pen, last, u), reach(pen, u, next));
            if (g->left >= 0) seen[i] = g->left && touches_left(g, m, v[i - 1].p, v[i].p, way, r, far);
            else {
                Quad q = quad(g, m, v[i - 1].p, v[i].p, way, r, far);
                seen[i] = !ground(g, &q, false);
                q = quad(g, m, v[i - 1].p, v[i].p, way, r, 0);
                if (seen[i] && ground(g, &q, true) && g->open <= LEFT) find_left(g);
            }
            if (!seen[i] && !first) first = i;
            last = u;
            u = next;
        }
        if (!first || z == a + 1) {
            for (int i = a; ok && i < z; ++i) ok = vertex(&out, v[i].verb, v[i].p.x, v[i].p.y);
            continue;
        }
        // Around a closed line from the first gap on.
        bool closed = v[z - 1].verb == CLOSE, on = false;
        int n = z - a - 1;
        for (int k = 0; ok && k < n; ++k) {
            int i = closed ? a + 1 + (first - a - 1 + k) % n : a + 1 + k;
            // Where the line is cut it gets no cap.
            if (seen[i] && !on) {
                ok = vertex(&out, MOVE, v[i - 1].p.x, v[i - 1].p.y);
                if (ok && (k || closed)) out.v[out.n - 1].verb = CUT_FROM;
            } else if (!seen[i] && on) out.v[out.n - 1].verb = CUT_TO;
            on = seen[i];
            if (on) ok = ok && vertex(&out, LINE, v[i].p.x, v[i].p.y);
            if (on && closed && k + 1 == n && ok) out.v[out.n - 1].verb = CUT_TO;
        }
    }
    mem_free(g->covered);
    mem_free(g);
    mem_free(seen);
    if (!ok) {
        clear_path(&out);
        return false;
    }
    clear_path(flat);
    *flat = out;
    return true;
}

static bool outline(Builder *out, Path input, Matrix m, Pen pen, double tol, const Box *clip)
{
    Builder flat = {0}, run = {0};
    out->n = 0;
    // Maximum singular value, including shear.
    double norm = .5 * (hypot(m.a + m.d, m.b - m.c) + hypot(m.a - m.d, m.b + m.c));
    if (!(norm > 0 && norm < 1e30)) return false;
    bool device = !pen.width && !pen.dash;
    // What is too small to be seen is 0.3 pixel. Tiles come in units of their
    // own, with a tolerance that tells how small a pixel is there.
    double scale = device ? 1 : 1 / norm;
    bool ok = flatten_pen(&flat, input, device ? m : IDENTITY, tol * scale, fmin(.3, 40 * tol) * scale, pen.join == 1,
                          pen.dash != NULL);
    if (device) {
        pen.width = 1;
        m = IDENTITY;
    } else if (pen.width) tol /= norm;
    if (clip) ok = ok && seen_only(&flat, m, pen, *clip);
    if (ok && pen.width > 0x1p24 * tol) ok = vast(out, &flat, m, &pen, input, 0x1p24 * tol * (device ? 1 : norm), &tol);
    for (int a = 0; ok && a < flat.n;) {
        int z = a + 1;
        while (z < flat.n && flat.v[z].verb != MOVE && flat.v[z].verb != CUT_FROM) ++z;
        if (pen.dash) ok = dashed(out, &run, m, pen, flat.v + a, z - a, tol, NULL, NULL);
        else ok = outline_run(out, m, pen, flat.v + a, z - a, tol);
        a = z;
    }
    clear_path(&run);
    clear_path(&flat);
    return ok;
}

bool stroke_outline(Builder *out, Path input, Matrix m, Pen pen, double tol)
{ return outline(out, input, m, pen, tol, NULL); }

bool stroke_in(Builder *out, Path input, Matrix m, Pen pen, double tol, Box clip)
{ return outline(out, input, m, pen, tol, &clip); }
