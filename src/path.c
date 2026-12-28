// SPDX-License-Identifier: AGPL-3.0-or-later
#include "path.h"
#include "rect.h"
#include "lex.h"
#include "decimal.h"
#include <string.h>

static inline Point half(Point a, Point b) { return (Point){0.5 * (a.x + b.x), 0.5 * (a.y + b.y)}; }

// Pieces of a curve on their way into a path. A chord lies to the inside of its
// piece. For a fill or a border, points between two chords go outwards by the
// mean distance of the pieces, so that the area on either side stays right. That
// is worth far more than shorter chords.
typedef struct {
    Builder *out;
    double tol2;
    Point inside;
    int first;
    bool fill;
    const Box *seen;  // where the path has to be exact, or NULL
} Bend;

static bool chord(Bend *z, Point a, Point b, Point c, Point d)
{
    if (z->fill) {
        double x = d.x - a.x, y = d.y - a.y, len2 = x * x + y * y;
        // The integral over the piece of what separates it from its chord.
        double k = len2 > 0 ? .125 * (x * (b.y + c.y - a.y - d.y) - y * (b.x + c.x - a.x - d.x)) / len2 : 0;
        Point shift = {-y * k, x * k};
        if (z->out->n > z->first) {
            Vertex *v = z->out->v + z->out->n - 1;
            v->p.x += z->inside.x + shift.x;
            v->p.y += z->inside.y + shift.y;
        }
        z->inside = shift;
    }
    return vertex(z->out, LINE, d.x, d.y);
}

// A piece beside what is seen counts there only by the heights of its ends.
static bool beside(const Box *s, Point a, Point b, Point c, Point d)
{
    return fmax(fmax(a.y, b.y), fmax(c.y, d.y)) <= s->y0 || fmin(fmin(a.y, b.y), fmin(c.y, d.y)) >= s->y1 ||
           fmax(fmax(a.x, b.x), fmax(c.x, d.x)) <= s->x0 || fmin(fmin(a.x, b.x), fmin(c.x, d.x)) >= s->x1;
}

static bool curve(Bend *z, Point a, Point b, Point c, Point d, int level)
{
    if (z->seen && beside(z->seen, a, b, c, d)) return chord(z, a, a, d, d);
    // Bound the cubic's distance from the linear parameterization of its chord
    // using the two interior controls of their difference curve.
    double x = 3 * b.x - 2 * a.x - d.x, y = 3 * b.y - 2 * a.y - d.y;
    double u = 3 * c.x - a.x - 2 * d.x, v = 3 * c.y - a.y - 2 * d.y, tol2 = z->tol2;
    if (x * x + y * y <= tol2 && u * u + v * v <= tol2) return chord(z, a, b, c, d);
    if (z->fill) {
        // For a fill the parameterization along the chord is immaterial.
        // If both inner controls project onto the segment, the same
        // Bernstein bound on just the normal component suffices.
        double dx = d.x - a.x, dy = d.y - a.y, len2 = dx * dx + dy * dy;
        double p = (b.x - a.x) * dx + (b.y - a.y) * dy;
        double q = (c.x - a.x) * dx + (c.y - a.y) * dy;
        double h = dx * y - dy * x, k = dx * v - dy * u;
        if (len2 > 0 && p >= 0 && p <= len2 && q >= 0 && q <= len2 && h * h <= tol2 * len2 && k * k <= tol2 * len2)
            return chord(z, a, b, c, d);
    }
    if (level >= 18) return false;
    Point e = half(a, b), f = half(b, c), g = half(c, d);
    Point h = half(e, f), i = half(f, g), j = half(h, i);
    return curve(z, a, e, h, j, level + 1) && curve(z, j, i, g, d, level + 1);
}

// Two directions differ by no more than an angle, given by its cosine squared.
static inline bool along(Point a, Point b, double least)
{
    double dot = a.x * b.x + a.y * b.y;
    return dot > 0 && dot * dot >= least * (a.x * a.x + a.y * a.y) * (b.x * b.x + b.y * b.y);
}
#define DEGREES_10 .9698
#define DEGREES_20 .8830
static inline Point from_to(Point a, Point b) { return (Point){b.x - a.x, b.y - a.y}; }

// A curve for a pen, and which of its ends belong to a piece of it: the ends
// themselves, and those where the path has a corner.
enum { FIRST = 1, LAST = 2, CORNER_FIRST = 4, CORNER_LAST = 8 };
typedef struct {
    Bend bend;
    double leg;
    bool round;
} Pencil;

// Fine steps. A vertex right beside an end, on the tangent, gives joins and
// caps the direction of the curve instead of that of its first chord.
static bool smooth(Pencil *s, const Point p[4], int level, int ends)
{
    Builder *out = s->bend.out;
    double k = 1e-4 * s->leg;
    for (int i = 1; ends & FIRST && i < 4; ++i) {
        Point t = from_to(p[0], p[i]);
        double size = hypot(t.x, t.y);
        if (size <= 10 * k) continue;
        if (!vertex(out, LINE, p[0].x + k / size * t.x, p[0].y + k / size * t.y)) return false;
        s->bend.first = out->n;
        break;
    }
    if (!curve(&s->bend, p[0], p[1], p[2], p[3], level)) return false;
    for (int i = 2; ends & LAST && i >= 0; --i) {
        Point t = from_to(p[3], p[i]);
        double size = hypot(t.x, t.y);
        if (size <= 10 * k) continue;
        out->v[out->n - 1].p = (Point){p[3].x + k / size * t.x, p[3].y + k / size * t.y};
        return vertex(out, LINE, p[3].x, p[3].y);
    }
    return true;
}

// Where the curve turns it is cut in halves until the legs of the control
// polygon are shorter than `leg`, a part of a pixel. A piece of that size can
// still turn back. Nobody sees such an arc, but a wide pen would show it as a
// round end. When its radius is smaller yet, or when it turns right beside a
// corner of the path, the piece becomes a line and its ends corners like any
// other, which get the join that is asked for. A round one hides all this.
static bool pen_curve(Pencil *s, const Point v[4], int level, int ends)
{
    Point p = from_to(v[0], v[1]), q = from_to(v[1], v[2]), r = from_to(v[2], v[3]);
    double least = ends & (CORNER_FIRST | CORNER_LAST) ? DEGREES_10 : DEGREES_20;
    if (s->round || (along(p, r, least) && p.x * q.x + p.y * q.y >= 0 && r.x * q.x + r.y * q.y >= 0))
        return smooth(s, v, level, ends);
    double a = hypot(p.x, p.y), b = hypot(r.x, r.y);
    if (a <= s->leg && b <= s->leg) {
        double angle = atan2(fabs(p.x * r.y - p.y * r.x), p.x * r.x + p.y * r.y);
        if (ends & (CORNER_FIRST | CORNER_LAST) || a + hypot(q.x, q.y) + b < .8 * s->leg * angle) {
            s->bend.first = s->bend.out->n + 1;
            return vertex(s->bend.out, LINE, v[3].x, v[3].y);
        }
        return smooth(s, v, level, ends);
    }
    if (level >= 18) return false;
    Point e = half(v[0], v[1]), f = half(v[1], v[2]), g = half(v[2], v[3]);
    Point h = half(e, f), i = half(f, g), j = half(h, i);
    return pen_curve(s, (Point[]){v[0], e, h, j}, level + 1, ends & (FIRST | CORNER_FIRST)) &&
           pen_curve(s, (Point[]){j, i, g, v[3]}, level + 1, ends & (LAST | CORNER_LAST));
}

static bool convert(Builder *out, Path path, Matrix m, double tolerance, bool fill, double leg, bool round,
                    const Box *seen)
{
    out->n = 0;
    for (int i = 0; i < path.n; ++i) {
        const Vertex *v = path.v + i;
        Point p = map(m, v->p.x, v->p.y);
        if (v->verb != CONTROL) {
            if (v->verb == CURVE || !vertex(out, v->verb, p.x, p.y)) return false;
            continue;
        }
        if (!out->n || i + 2 >= path.n || v[1].verb != CONTROL || v[2].verb != CURVE) return false;
        Point c = map(m, v[1].p.x, v[1].p.y), d = map(m, v[2].p.x, v[2].p.y);
        Point a = out->v[out->n - 1].p;
        Bend bend = {.out = out, .tol2 = 16 * tolerance * tolerance, .first = out->n, .fill = fill, .seen = seen};
        if (leg > 0) {
            // Ends of a subpath count as smooth.
            int from = out->n, ends = FIRST | LAST, next = i + 3;
            if (from > 1 && out->v[from - 1].verb != MOVE &&
                !along(from_to(out->v[from - 2].p, a), from_to(a, p), DEGREES_20))
                ends |= CORNER_FIRST;
            if (next < path.n && path.v[next].verb != MOVE && path.v[next].verb != CLOSE &&
                !along(from_to(c, d), from_to(d, map(m, path.v[next].p.x, path.v[next].p.y)), DEGREES_20))
                ends |= CORNER_LAST;
            if (!pen_curve(&(Pencil){bend, leg, round}, (Point[]){a, p, c, d}, 0, ends)) return false;
        } else if (!curve(&bend, a, p, c, d, 0)) return false;
        i += 2;
    }
    return true;
}

bool flatten(Builder *out, Path path, Matrix m, double tolerance)
{ return convert(out, path, m, tolerance, false, 0, false, NULL); }

bool flatten_pen(Builder *out, Path path, Matrix m, double tolerance, double leg, bool round, bool dashed)
{ return convert(out, path, m, tolerance, !dashed, leg, round, NULL); }

bool flatten_fill(Builder *out, Path path, Matrix m, double tolerance)
{ return convert(out, path, m, tolerance, true, 0, false, NULL); }

bool flatten_seen(Builder *out, Path path, Matrix m, double tolerance, Box seen)
{ return convert(out, path, m, tolerance, true, 0, false, &seen); }

// ---- Long paths ----
// A path of millions of vertices is read in pieces side by side. A piece
// begins behind some line operator in the middle of the text. Whether an
// operation ends there, and not a word in a string or a comment, shows when
// all text before has been read as plain path construction up to that very
// place. Only then the piece counts.
enum { PIECES = 64, LOOK = 1 << 20, MOST = 1 << 22 };
typedef struct {
    Lexer s;
    Builder b;  // vertex 0 is the one before the piece
    int opens;  // ends of a subpath which began before the piece
    int at;
    bool whole;
} Piece;
typedef struct {
    Piece piece[PIECES];
    Vertex *v;
} Ahead;

// Up to seven digits each before and behind the point, else NULL. There
// must be 18 bytes to read. The value is what the general reader finds.
static inline uint64_t digits(uint64_t w, int n)
{
    w = w << (56 - 8 * n) << 8 & UINT64_C(0x0f0f0f0f0f0f0f0f);
    w = (w * 2561) >> 8 & UINT64_C(0x00ff00ff00ff00ff);
    w = (w * 6553601) >> 16 & UINT64_C(0x0000ffff0000ffff);
    return (w * UINT64_C(42949672960001)) >> 32;
}
static inline int leading(uint64_t w)
{
    w ^= UINT64_C(0x3030303030303030);
    w = ((w + UINT64_C(0x7676767676767676)) | w) & UINT64_C(0x8080808080808080);
    return w ? __builtin_ctzll(w) >> 3 : 8;
}
static inline const Byte *short_number(const Byte *p, double *v)
{
    static const uint64_t whole[8] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000};
    static const double scale[8] = {1, 10, 100, 1000, 1e4, 1e5, 1e6, 1e7};
    bool neg = *p == '-';
    p += neg;
    uint64_t w;
    memcpy(&w, p, 8);
    int n = leading(w), k = 0;
    if (n > 7) return NULL;
    uint64_t value = digits(w, n);
    p += n;
    if (*p == '.') {
        memcpy(&w, p + 1, 8);
        k = leading(w);
        if (k > 7) return NULL;
        value = value * whole[k] + digits(w, k);
        p += k + 1;
    }
    if (!(n + k) || !white(*p)) return NULL;
    double x = (double)value / scale[k];
    *v = neg ? -x : x;
    return p;
}

// The next operator with its operands. 0: anything else, or the end.
static int operation(Lexer *s, double *a, int *count)
{
    const Byte *p = s->p, *end = s->end, *q;
    for (int n = 0;; p = q) {
        while (p < end && white(*p)) ++p;
        if (p == end) return 0;
        Byte c = *p;
        if (digit(c) || c == '.' || c == '-' || c == '+') {
            if (n == 6) return 0;
            Lexer two = {p, end};
            if (n < 5 && quick_pair(&two, a + n, a + n + 1)) {
                q = two.p;
                n += 2;
                continue;
            }
            q = end - p >= 18 ? short_number(p, a + n) : NULL;
            if (!q) {
                Lexer t = {p, end};
                Obj v = token(&t);
                if (v.kind != NUMBER) return 0;
                a[n] = v.num;
                q = t.p;
            }
            ++n;
            continue;
        }
        for (q = p; q < end && !delim(*q); ++q);
        *count = n;
        s->p = q;
        return q - p == 1 ? c : q - p == 2 && c == 'r' && p[1] == 'e' ? 'r' : 0;
    }
}

static bool construct(Builder *b, int op, const double *a, int n)
{
    switch (op) {
    case 'm': return n == 2 && vertex(b, MOVE, a[0], a[1]);
    case 'l': return n == 2 && line_on(b, a[0], a[1]);
    case 'h': return n == 0 && close_path(b);
    case 'r': return n == 4 && rectangle(b, a[0], a[1], a[2], a[3]);
    case 'c': return n == 6 && cubic(b, (Point){a[0], a[1]}, (Point){a[2], a[3]}, (Point){a[4], a[5]});
    case 'v': return n == 4 && cubic(b, b->v[b->n - 1].p, (Point){a[0], a[1]}, (Point){a[2], a[3]});
    case 'y': return n == 4 && cubic(b, (Point){a[0], a[1]}, (Point){a[2], a[3]}, (Point){a[2], a[3]});
    default: return false;
    }
}

void path_read(Lexer *s, Builder *b, int most)
{
    if (!b->n) {
        // Do these numbers begin a path?
        const Byte *p = s->p;
        while (p < s->end && *p < 'A') ++p;
        if (s->end - p < 2 || (*p != 'm' && (*p != 'r' || p[1] != 'e'))) return;
    }
    while (b->n < most) {
        Lexer t = *s;
        double a[6];
        int n = 0, op = operation(&t, a, &n), before = b->n, first = b->first;
        if (!op || (!before && op != 'm' && op != 'r')) return;
        if (!construct(b, op, a, n)) {
            b->n = before;
            b->first = first;
            return;
        }
        s->p = t.p;
    }
}

Linework lines_ahead(Lexer s)
{
    enum { SOME = 4096 };
    Builder b = {0};
    Linework all = NO_LINES;
    for (int kept = 0;;) {
        path_read(&s, &b, SOME);
        if (b.n == kept) break;
        const int from = kept ? kept - 1 : 0;
        all = joined(all, lines_of((Path){b.v + from, b.n - from}));
        // Go on from the last point, and with the first one of its line for the end of that.
        const Vertex first = b.v[b.first], last = b.v[b.n - 1];
        kept = b.first < b.n - 1 ? 2 : 1;
        b.v[0] = first;
        b.v[kept - 1] = last;
        b.n = kept;
        b.first = 0;
    }
    clear_path(&b);
    return all;
}

static bool read_piece(void *arg, int job, int slot)
{
    (void)slot;
    Piece *q = ((Ahead *)arg)->piece + job;
    // Work on copies: the pieces share cache lines.
    Lexer s = q->s;
    Builder b = q->b;
    int opens = 0;
    for (;;) {
        const Byte *start = s.p;
        double a[6];
        int n = 0, op = operation(&s, a, &n), before = b.n, first = b.first;
        // What goes on behind such an end would begin at a point unknown here.
        bool lost = opens && !first && b.v[b.n - 1].verb == CLOSE && (op == 'l' || op == 'c' || op == 'v' || op == 'y');
        if (lost || !construct(&b, op, a, n)) {
            b.n = before;
            b.first = first;
            s.p = start;
            break;
        }
        if (op == 'h' && !first) opens += b.n - before;
    }
    spaces(&s);
    *q = (Piece){.s = s, .b = b, .opens = opens, .whole = s.p == s.end};
    return true;
}

static bool join_piece(void *arg, int job, int slot)
{
    (void)slot;
    Ahead *r = arg;
    const Piece *q = r->piece + job;
    memcpy(r->v + q->at, q->b.v + 1, (size_t)(q->b.n - 1) * sizeof *r->v);
    return true;
}

// The first place from p on behind a line operator, itself behind another
// one, with the vertex drawn there.
static bool joint(Lexer *s, Vertex *v)
{
    const Byte *p = s->p, *end = s->end - s->p > 4096 ? s->p + 4096 : s->end;
    for (++p; p + 1 < end; ++p)
        if ((*p == 'l' || *p == 'm') && white(p[-1]) && white(p[1])) {
            Lexer t = {p + 1, end};
            double a[6];
            int n = 0;
            for (int op; (op = operation(&t, a, &n)) != 0;)
                if ((op == 'l' || op == 'm') && n == 2) {
                    *v = (Vertex){{a[0], a[1]}, op == 'm' ? MOVE : LINE};
                    s->p = t.p;
                    return true;
                }
            return false;
        }
    return false;
}

void path_ahead(Pool *pool, Lexer *s, Builder *b)
{
    if (s->end - s->p < LOOK / 4 || !b->n) return;
    Ahead *r = mem_zero(1, sizeof *r);
    if (!r) return;
    int most = 2 * pool_threads(pool) < PIECES ? 2 * pool_threads(pool) : PIECES;
    bool on = true;
    for (size_t look = LOOK; on && s->p < s->end; look = look < MOST ? 2 * look : look) {
        size_t rest = (size_t)(s->end - s->p), part = (rest < look ? rest : look) / (size_t)most + 1;
        Vertex before = b->v[b->n - 1];
        Lexer at = *s;
        int count = 0;
        while (count < most && at.p < s->end) {
            Lexer next = {(size_t)(s->end - at.p) > part ? at.p + part : s->end, s->end};
            Vertex v = {{0, 0}, LINE};
            if (next.p < s->end && !joint(&next, &v)) break;
            Piece *q = r->piece + count++;
            q->s = (Lexer){at.p, next.p};
            q->b.n = 0;
            if (!q->b.v) {
                // Enough for the longest piece of ordinary lines.
                size_t cap = (rest < MOST ? rest : MOST) / (size_t)most / 16 + 64;
                q->b.v = mem_new(cap, sizeof *q->b.v);
                if (!q->b.v) {
                    --count;
                    break;
                }
                q->b.cap = (int)cap;
            }
            q->b.v[q->b.n++] = before;
            q->b.first = 0;
            before = v;
            at.p = next.p;
        }
        if (!count || !parallel(pool, count, read_piece, r)) break;
        int n = b->n, first = b->first, used = 0;
        Point origin = b->v[first].p;
        for (; on && used < count; ++used) {
            Piece *q = r->piece + used;
            if (n > (1 << 24) - q->b.n) {
                on = false;
                break;
            }
            for (int i = 1; q->opens; ++i)
                if (q->b.v[i].verb == CLOSE) {
                    q->b.v[i].p = origin;
                    --q->opens;
                }
            q->at = n;
            if (q->b.first) {
                origin = q->b.v[q->b.first].p;
                first = n + q->b.first - 1;
            }
            n += q->b.n - 1;
            on = q->whole;
        }
        if (!used) break;
        if (n > b->cap) {
            // Room for the rest too, should it go on like this.
            double more = 1.05 * (n - b->n) / (double)(r->piece[used - 1].s.p - s->p) * (double)(s->end - s->p);
            int cap = on ? b->n + (int)fmin(more, (1 << 24) - b->n) : n;
            if (cap < n) cap = n;
            Vertex *v = mem_resize(b->v, (size_t)cap, sizeof *v);
            if (!v) break;
            b->v = v;
            b->cap = cap;
        }
        r->v = b->v;
        if (!parallel(pool, used, join_piece, r)) break;
        b->n = n;
        b->first = first;
        s->p = r->piece[used - 1].s.p;
    }
    for (int i = 0; i < PIECES; ++i) mem_free(r->piece[i].b.v);
    mem_free(r);
}
