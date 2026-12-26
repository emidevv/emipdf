// SPDX-License-Identifier: AGPL-3.0-or-later
//
// Where a shading of type 1, 2 or 3 has which colour, and which part of every
// pixel a set of clips leaves. Colours come from gradient.c. The painters are
// in mesh.c, together with types 4 to 7.
#include "shade.h"
#include "region.h"
#include <string.h>

// Keep the residual of each operation while composing and inverting
// the two PDF matrices. Neither the device nor the local origin need
// lie on the pixel grid. The final rounding is at the sample point.
typedef struct {
    double hi, lo;
} Precise;

static inline Precise total(double a, double b)
{
    double s = a + b, t = s - a;
    return (Precise){s, (a - (s - t)) + (b - t)};
}

static inline Precise plus(Precise a, Precise b)
{
    Precise s = total(a.hi, b.hi);
    return total(s.hi, s.lo + (a.lo + b.lo));
}

static inline Precise opposite(Precise a) { return (Precise){-a.hi, -a.lo}; }

static inline Precise product(double a, double b)
{
    double p = a * b;
    return (Precise){p, fma(a, b, -p)};
}

static inline Precise times_precise(Precise a, Precise b)
{
    Precise p = product(a.hi, b.hi);
    return total(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

static inline Precise minor_value(Precise a, Precise b, Precise c, Precise d)
{ return plus(times_precise(a, d), opposite(times_precise(b, c))); }

static Precise ratio(Precise a, Precise b)
{
    double q = a.hi / b.hi;
    return total(q, ((fma(-q, b.hi, a.hi) + a.lo) - q * b.lo) / b.hi);
}

static bool pixel_matrix(Matrix p, Matrix m, Matrix *hi, Matrix *lo)
{
    if (!matrix_ok(p) || !matrix_ok(m)) return false;
    Precise a = plus(product(p.a, m.a), product(p.c, m.b));
    Precise b = plus(product(p.b, m.a), product(p.d, m.b));
    Precise c = plus(product(p.a, m.c), product(p.c, m.d));
    Precise d = plus(product(p.b, m.c), product(p.d, m.d));
    Precise e = plus(plus(product(p.a, m.e), product(p.c, m.f)), (Precise){p.e, 0});
    Precise f = plus(plus(product(p.b, m.e), product(p.d, m.f)), (Precise){p.f, 0});
    Precise det = minor_value(a, b, c, d);
    if (fabs(det.hi) < 1e-100) return false;
    Precise u = ratio(d, det), v = ratio(opposite(b), det);
    Precise w = ratio(opposite(c), det), z = ratio(a, det);
    Precise s = ratio(minor_value(c, d, e, f), det);
    Precise t = ratio(minor_value(e, f, a, b), det);
    *hi = (Matrix){u.hi, v.hi, w.hi, z.hi, s.hi, t.hi};
    *lo = (Matrix){u.lo, v.lo, w.lo, z.lo, s.lo, t.lo};
    return matrix_ok(*hi) && matrix_ok(*lo);
}

// A row has a common vertical contribution. On machines without
// a hardware fused multiply-add, split the slope into halves so the
// products with a short half-integer are both exact (Dekker).
static void coordinates(double *restrict dst, int n, int x, int y, Precise step, Precise rise, Precise origin)
{
    Precise base = plus(times_precise(rise, (Precise){y + .5, 0}), origin);
    if (!step.hi && !step.lo) {
        for (int i = 0; i < n; ++i) dst[i] = base.hi;
        return;
    }
#if !defined(FP_FAST_FMA)
    if (x >= 0 && x <= (1 << 24) - n) {
        double split = 134217729. * step.hi;
        double a = split - (split - step.hi), b = step.hi - a;
        for (int i = 0; i < n; ++i) {
            double at = x + i + .5, p = step.hi * at;
            Precise s = total(p, base.hi);
            double diff = (a * at - p) + b * at;
            dst[i] = s.hi + (s.lo + ((diff + step.lo * at) + base.lo));
        }
        return;
    }
#endif
    for (int i = 0; i < n; ++i) dst[i] = plus(times_precise(step, (Precise){(double)x + i + .5, 0}), base).hi;
}

bool shader_load(Shader *s, File *file, Obj d)
{
    *s = (Shader){.domain = {0, 1, 0, 1}};
    if (get(file, d, "ShadingType").num != 1 || !name(get(file, d, "ColorSpace"), "DeviceRGB")) return false;
    s->boxed = field(d, "BBox").kind != END;
    if (s->boxed && !read_box(get(file, d, "BBox"), &s->box)) return false;
    Obj dom = get(file, d, "Domain");
    if (dom.kind && !numbers(dom, s->domain, 4)) return false;
    if (!read_matrix(get(file, d, "Matrix"), &s->local) || !invert(s->local, &s->inverse)) return false;
    s->fn = function_load(file, get(file, d, "Function"));
    return s->fn != NULL;
}

void shader_drop(Shader *s)
{
    function_drop(s->fn);
    s->fn = NULL;
}

bool shader_sample(const Shader *s, Registers *bank, const Point *points, int n, double (*colors)[3], bool *inside)
{
    if (n < 0 || n > FUNC_LANES) return false;
    double x[FUNC_LANES], y[FUNC_LANES];
    Matrix m = s->inverse;
    for (int i = 0; i < n; ++i) {
        double u = points[i].x - s->local.e, v = points[i].y - s->local.f;
        x[i] = m.a * u + m.c * v;
        y[i] = m.b * u + m.d * v;
        inside[i] = x[i] >= s->domain[0] && x[i] <= s->domain[1] && y[i] >= s->domain[2] && y[i] <= s->domain[3];
        if (s->boxed &&
            (points[i].x < s->box.x0 || points[i].x > s->box.x1 || points[i].y < s->box.y0 || points[i].y > s->box.y1))
            inside[i] = false;
    }
    return evaluate(s->fn, bank, x, y, n, colors);
}

// ---- The area that clips leave of each pixel ----------------------------
//
// The outlines are swept together, one winding number each, so the area
// where all of them overlap is exact. Multiplying the coverages of two
// outlines would be wrong wherever their edges meet in a pixel, and clips
// that share an edge with the shape inside them are common.

enum { MAX_SIDES = 1 << 20, OUTLINES = sizeof((Region *)0)->even / sizeof(bool) };

// Heights are whole millionths of a pixel, or nearly. A side that is level but
// for rounding would have a slope of 1e13, and nobody could tell where another
// one crosses it.
static bool add_side(Region *r, Point a, Point b)
{
    a.y = nearbyint(a.y * 0x1p20) * 0x1p-20;
    b.y = nearbyint(b.y * 0x1p20) * 0x1p-20;
    if (a.y == b.y) {
        Side s = {a.x, a.y, b.x, a.y, 0, 0, 0};
        return a.x == b.x || append(&r->level, &s, sizeof s, MAX_SIDES * sizeof s);
    }
    int sign = a.y < b.y ? 1 : -1;
    if (sign < 0) {
        Point t = a;
        a = b;
        b = t;
    }
    Side s = {a.x, a.y, (b.x - a.x) / (b.y - a.y), b.y, (short)r->outlines, (short)sign, 0};
    return isfinite(s.slope) && isfinite(s.x) && append(&r->sides, &s, sizeof s, MAX_SIDES * sizeof s);
}

bool region_outline(Region *r, Path path, Matrix m, bool even)
{
    Box b;
    if (!matrix_ok(m)) return false;
    if (axial(m) && path_box(path, &b)) {
        r->box = intersect(r->box, mapped_box(m, b));
        return true;
    }
    if (r->outlines == (int)(sizeof r->even / sizeof *r->even)) return false;
    Builder flat = {0};
    bool ok = flatten(&flat, path, m, .03);
    b = (Box){INFINITY, INFINITY, -INFINITY, -INFINITY};
    for (int i = 0, first = 0; ok && i < flat.n; ++i) {
        if (flat.v[i].verb == MOVE) first = i;
        bool last = i + 1 == flat.n || flat.v[i + 1].verb == MOVE;
        Point p = flat.v[i].p;
        ok = add_side(r, p, flat.v[last ? first : i + 1].p);
        b = (Box){fmin(b.x0, p.x), fmin(b.y0, p.y), fmax(b.x1, p.x), fmax(b.y1, p.y)};
    }
    clear_path(&flat);
    r->even[r->outlines++] = even;
    r->box = intersect(r->box, b);
    return ok;
}

// Sort sides by the row they start in.
static bool by_row(const Region *r, Buffer *b)
{
    Side *s = (Side *)(void *)b->data;
    int count = (int)(b->len / sizeof *s), rows = r->y1 - r->y0, last = -1;
    bool sorted = true;
#define ROW(v) ((v).y > r->y0 ? (v).y < r->y1 ? (int)(v).y - r->y0 : rows - 1 : 0)
    for (int i = 0; i < count && sorted; ++i) {
        int row = ROW(s[i]);
        sorted = row >= last;
        last = row;
    }
    if (sorted) return true;
    int *first = mem_zero((size_t)rows + 1, sizeof *first);
    Side *t = mem_new((size_t)count, sizeof *t);
    if (first && t) {
        for (int i = 0; i < count; ++i) ++first[ROW(s[i]) + 1];
        for (int i = 0; i < rows; ++i) first[i + 1] += first[i];
        for (int i = 0; i < count; ++i) t[first[ROW(s[i])]++] = s[i];
        memcpy(s, t, (size_t)count * sizeof *s);
    }
#undef ROW
    bool ok = first && t;
    mem_free(first);
    mem_free(t);
    return ok;
}

// Cut the sides to the height of the box and sort them. False only if there is
// no memory. An empty region has no pixels.
bool region_close(Region *r, const Frame *im)
{
    r->box = intersect(r->box, (Box){0, 0, im->w, im->h});
    r->x0 = r->y0 = r->x1 = r->y1 = 0;
    if (!nonempty(r->box)) return true;
    r->x0 = (int)floor(r->box.x0);
    r->x1 = (int)ceil(r->box.x1);
    r->y0 = (int)floor(r->box.y0);
    r->y1 = (int)ceil(r->box.y1);
    Side *s = (Side *)(void *)r->sides.data;
    int count = (int)(r->sides.len / sizeof *s);
    r->n = 0;
    for (int i = 0; i < count; ++i) {
        Side v = s[i];
        double top = fmax(v.y, r->box.y0);
        v.x += (top - v.y) * v.slope;
        v.y = top;
        v.end = fmin(v.end, r->box.y1);
        if (v.y < v.end) s[r->n++] = v;
    }
    r->sides.len = (size_t)r->n * sizeof *s;  // more outlines may follow
    s = (Side *)(void *)r->level.data;
    count = (int)(r->level.len / sizeof *s);
    r->level.len = 0;
    for (int i = 0; i < count; ++i)
        if (s[i].y > r->box.y0 && s[i].y < r->box.y1) {
            s[r->level.len / sizeof *s] = s[i];
            r->level.len += sizeof *s;
        }
    return by_row(r, &r->sides) && by_row(r, &r->level);
}

void region_drop(Region *r)
{
    discard(&r->sides);
    discard(&r->level);
}

static inline const Side *sides(const Region *r) { return (const Side *)(const void *)r->sides.data; }
static inline const Side *level_sides(const Region *r) { return (const Side *)(const void *)r->level.data; }

static inline Side lowered(Side s, int at, double y)
{
    s.x += (y - s.y) * s.slope;
    s.y = y;
    s.at = at;
    return s;
}

bool sweep_begin(const Region *r, Sweep *w, int y)
{
    size_t width = (size_t)(r->x1 - r->x0), n = (size_t)r->n + 1;
    if (!w->cover) {
        w->cover = mem_new(width + 1, sizeof *w->cover);
        if (!w->cover) return false;
        w->height = -1;
        if (r->outlines) {
            w->delta = mem_new(width + 2, sizeof *w->delta);
            w->live = mem_new(n, sizeof *w->live);
            w->row = mem_new(n, sizeof *w->row);
            w->group = mem_new(n, sizeof *w->group);
            w->link = mem_new(2 * (width + 3), sizeof *w->link);
            if (!w->delta || !w->live || !w->row || !w->group || !w->link) return false;
        }
    } else if (w->y == y) return true;
    w->y = y;
    if (!r->outlines) return true;
    const Side *s = sides(r);
    w->n = w->next = w->level = 0;
    for (; w->next < r->n && s[w->next].y < y; ++w->next)
        if (s[w->next].end > y) w->live[w->n++] = lowered(s[w->next], w->next, y);
    return true;
}

void sweep_drop(Sweep *w)
{
    mem_free(w->cover);
    mem_free(w->delta);
    mem_free(w->live);
    mem_free(w->row);
    mem_free(w->group);
    mem_free(w->link);
}

// A side adds area to everything on its right. Within one column its mean
// position decides about the split between that pixel and the next.
static void share(double *delta, double x, double area)
{
    int i = (int)x;
    double right = (x - i) * area;
    delta[i] += area - right;
    delta[i + 1] += right;
}

static void side_area(const Region *r, double *delta, double x, double z, double height)
{
    double left = r->x0, lo = r->box.x0 - left, hi = r->box.x1 - left;
    x -= left;
    z -= left;
    if (z < x) {
        double t = x;
        x = z;
        z = t;
    }
    if (z <= lo) {
        share(delta, lo, height);
        return;
    }
    if (x >= hi) {
        share(delta, hi, height);
        return;
    }
    if (x >= lo && z <= hi && (int)x == (int)z) {
        share(delta, .5 * (x + z), height);
        return;
    }
    double rate = height / (z - x);
    if (x < lo) {
        share(delta, lo, (lo - x) * rate);
        x = lo;
    }
    if (z > hi) {
        share(delta, hi, (z - hi) * rate);
        z = hi;
    }
    for (int k = (int)x + 1; k < z; ++k) {
        share(delta, .5 * (x + k), (k - x) * rate);
        x = k;
    }
    share(delta, .5 * (x + z), (z - x) * rate);
}

// The columns from x to z belong together. Returns the first.
static int join(const Region *r, int *link, double x, double z)
{
    int width = r->x1 - r->x0;
    double a = fmin(x, z) - r->x0 - 1e-6, b = fmax(x, z) - r->x0 + 1e-6;
    int from = a > 0 ? a < width ? (int)a : width : 0, to = b > 0 ? b < width ? (int)b : width : 0;
    ++link[from];
    --link[to];
    return from;
}

// Sort the sides of a row into groups that have no column in common, from left
// to right. Returns how many there are. Group i ends where link[i] says.
static int group_sides(const Region *r, Sweep *w, double top, double bottom)
{
    int width = r->x1 - r->x0, *link = w->link, *end = link + width + 3, groups = 0;
    memset(link, 0, ((size_t)width + 2) * sizeof *link);
    for (int i = 0; i < w->n; ++i) {
        const Side *v = w->live + i;
        w->group[i] = join(r, link, v->x, v->x + (fmin(v->end, bottom) - v->y) * v->slope);
    }
    const Side *l = level_sides(r);
    int count = (int)(r->level.len / sizeof *l);
    while (w->level < count && l[w->level].y < floor(top)) ++w->level;
    for (int i = w->level; i < count && l[i].y < bottom; ++i)
        if (l[i].y > top) join(r, link, l[i].x, l[i].slope);
    for (int i = 0, open = 0; i <= width; ++i) {
        open += link[i];
        link[i] = groups;
        groups += !open;
    }
    memset(end, 0, ((size_t)groups + 1) * sizeof *end);
    for (int i = 0; i < w->n; ++i) ++end[(w->group[i] = link[w->group[i]]) + 1];
    for (int i = 0; i < groups; ++i) end[i + 1] += end[i];
    for (int i = 0; i < w->n; ++i) w->row[end[w->group[i]]++] = w->live[i];
    int some = 0;
    for (int i = 0; i < groups; ++i)
        if (end[i] > (some ? link[some - 1] : 0)) link[some++] = end[i];
    return some;
}

static int by_height(const void *p, const void *q)
{
    const Side *a = p, *b = q;
    return (a->y > b->y) - (a->y < b->y);
}

// Sweep the sides of one group from the height lo to the bottom of the row.
// Those that are live at lo come first. `wind` holds the winding numbers on
// their left, and then those on their right. Unless the group is alone, these
// have to be the same at all heights. Returns how many sides go on below, or -1.
static int sweep_group(const Region *r, double *delta, Side *v, int all, double lo, double bottom, int *wind,
                       bool alone, int64_t *budget)
{
    int n = 0, next = 0, now[OUTLINES], after[OUTLINES];
    const size_t size = (size_t)r->outlines * sizeof *wind;
    memcpy(after, wind, size);
    while (next < all && v[next].y <= lo) ++next;
    if (all - next > 32) qsort(v + next, (size_t)(all - next), sizeof *v, by_height);
    else
        for (int i = next + 1; i < all; ++i) {
            Side c = v[i];
            int k = i;
            for (; k > next && v[k - 1].y > c.y; --k) v[k] = v[k - 1];
            v[k] = c;
        }
    next = 0;
    for (bool first = true; lo < bottom; first = false) {
        while (next < all && v[next].y <= lo) v[n++] = v[next++];
        double hi = next < all ? v[next].y : bottom;
        if ((*budget -= n + 1) < 0) return -1;
        for (int i = 0; i < n; ++i) {
            Side c = v[i];
            hi = fmin(hi, c.end);
            int k = i;
            for (; k && (v[k - 1].x > c.x || (v[k - 1].x == c.x && v[k - 1].slope > c.slope)); --k) {
                if (--*budget < 0) return -1;
                v[k] = v[k - 1];
            }
            v[k] = c;
        }
        // Only neighbours can cross first. Stop there and sort again.
        int cross = 0;
        for (int i = 1; i < n; ++i) {
            double speed = v[i - 1].slope - v[i].slope, gap = v[i].x - v[i - 1].x;
            if (speed > 0 && gap < (hi - lo) * speed && lo + gap / speed < hi) {
                hi = lo + gap / speed;
                cross = i;
            }
        }
        double height = hi - lo;
        int inside = 0;
        memcpy(now, wind, size);
        for (int i = 0; i < r->outlines; ++i) inside += (now[i] & (r->even[i] ? 1 : -1)) != 0;
        for (int i = 0; i < n; ++i) {
            int id = v[i].id, rule = r->even[id] ? 1 : -1;
            bool before = now[id] & rule, was = inside == r->outlines;
            now[id] += v[i].sign;
            bool behind = now[id] & rule;
            inside += behind - before;
            double end = v[i].x + height * v[i].slope;
            if (was != (inside == r->outlines)) side_area(r, delta, v[i].x, end, was ? -height : height);
            v[i].x = end;
            v[i].y = hi;
        }
        if (first) memcpy(after, now, size);
        else if (!alone && memcmp(after, now, size)) return -1;
        if (cross) v[cross].x = v[cross - 1].x;
        int keep = 0;
        for (int i = 0; i < n; ++i)
            if (v[i].end > hi) v[keep++] = v[i];
        n = keep;
        lo = hi;
    }
    memcpy(wind, after, size);
    return n;
}

// Rows follow each other from the one sweep_begin was given.
//
// A vertex splits the row for all sides that it is swept with. A row through a
// line of text has hundreds of both. But seen from the right, a letter is the
// same at every height, so that each group of sides can have its own sweep.
bool sweep_row(const Region *r, Sweep *w, int y)
{
    int width = r->x1 - r->x0;
    double lo = fmax(y, r->box.y0), bottom = fmin(y + 1, r->box.y1);
    if (!r->outlines) {
        w->y = y + 1;
        double height = fmax(0, bottom - lo);
        if (height == w->height) return true;
        w->height = height;
        int left = (int)ceil(r->box.x0) - r->x0, right = (int)floor(r->box.x1) - r->x0;
        if (left < 0) left = 0;
        if (right > width) right = width;
        if (left > right) left = right;
        float fh = (float)height;
        for (int i = 0; i < left; ++i)
            w->cover[i] = (float)(height * (fmin(r->x0 + i + 1, r->box.x1) - fmax(r->x0 + i, r->box.x0)));
        for (int i = left; i < right; ++i) w->cover[i] = fh;
        for (int i = right; i < width; ++i)
            w->cover[i] = (float)(height * (fmin(r->x0 + i + 1, r->box.x1) - fmax(r->x0 + i, r->box.x0)));
        return true;
    }
    const Side *s = sides(r);
    for (; w->next < r->n && s[w->next].y < bottom; ++w->next)
        w->live[w->n++] = lowered(s[w->next], w->next, fmax(lo, s[w->next].y));
    w->y = y + 1;
    int64_t budget = 1 << 26;
    int groups = lo < bottom && w->n > 8 ? group_sides(r, w, lo, bottom) : 1;
    for (bool done = false; !done; groups = 1) {
        memset(w->delta, 0, ((size_t)width + 2) * sizeof *w->delta);
        if (groups == 1) {
            memcpy(w->row, w->live, (size_t)w->n * sizeof *w->row);
            w->link[0] = w->n;
        }
        int wind[OUTLINES] = {0}, i = 0;
        for (int from = 0; i < groups; from = w->link[i++]) {
            int n = sweep_group(r, w->delta, w->row + from, w->link[i] - from, lo, bottom, wind, groups == 1, &budget);
            if (n < 0) break;
            w->group[i] = n;
        }
        if (budget < 0) return false;
        done = i == groups;
        // What goes on below stands at the start of each group.
        if (done) w->n = 0;
        for (int from = i = 0; done && i < groups; from = w->link[i++])
            for (int k = 0; k < w->group[i]; ++k) {
                int at = w->row[from + k].at;
                w->live[w->n++] = lowered(s[at], at, bottom);
            }
    }
    double sum = 0;
    for (int i = 0; i < width; ++i) {
        sum += w->delta[i];
        w->cover[i] = sum < 1e-6 ? 0 : sum > .99999 ? 1 : (float)sum;
    }
    return true;
}

// ---- Shadings of types 1 to 3 -------------------------------------------

// A worker sees a run of rows. Retain the unfiltered centers, separately
// from the destination, so the two sides of an edge make the same choice.
typedef float Pixel[4];
typedef struct {
    Pixel *data;
    int x0, x1, y, capacity;
} Line;
struct Neighborhood {
    Line lines[5];
};

// Programs run compiled if they can. Without `compile` they are interpreted,
// which is slower and knows no limits for numbers.
bool field_load(Field *f, Arena *arena, File *file, Obj d, Matrix ctm, bool compile)
{
    Obj type = get(file, d, "ShadingType"), domain = get(file, d, "Domain");
    *f = (Field){.type = type.kind == NUMBER && type.num >= 1 && type.num <= 3 ? (int)type.num : 0,
                 .ctm = ctm,
                 .domain = {0, 1, 0, 1}};
    if (f->type < 1 || f->type > 3) return false;
    int inputs = f->type == 1 ? 2 : 1;
    if (domain.kind && number_list(file, domain, f->domain, 2 * inputs) != 2 * inputs) return false;
    if (f->type == 1) {
        Matrix m;
        if (!read_matrix(get(file, d, "Matrix"), &m) || !(f->domain[0] <= f->domain[1]) ||
            !(f->domain[2] <= f->domain[3]))
            return false;
        f->ctm = concat(ctm, m);
        if (!pixel_matrix(ctm, m, &f->inverse, &f->residual)) return false;
        // Compiled programs take 256 points at once. Everything else goes
        // through the interpreter of gradient.c, one point after another.
        Obj fn = get(file, d, "Function");
        if (compile && name(get(file, d, "ColorSpace"), "DeviceRGB")) f->fast = function_load(file, fn);
        f->threads = pool_threads(file_pool(file));
        // A pixel has the colour of the function at its centre. Only a file
        // that says /AntiAlias true gets an average (8.7.4.3).
        if (word(get(file, d, "AntiAlias"), "true") && !(f->nearby = mem_zero((size_t)f->threads, sizeof *f->nearby)))
            return false;
        if (!f->fast) return tint_load(&f->tint, arena, file, d, 2);
        f->bank = mem_zero((size_t)f->threads, sizeof *f->bank);
        for (int i = 0; f->bank && i < f->threads; ++i)
            if (!(f->bank[i] = registers_new(f->fast))) return false;
        return f->bank != NULL;
    }
    double v[6];
    int step = f->type;
    Obj extend = get(file, d, "Extend");
    if (!invert(ctm, &f->inverse) || number_list(file, get(file, d, "Coords"), v, 2 * step) != 2 * step) return false;
    for (int j = 0; j < 2; ++j) f->extend[j] = word(resolve(file, item(extend, j)), "true");
    for (int j = 0; j < 2 * step; ++j)
        if (fabs(v[j]) > 1e15) return false;
    f->start = (Point){v[0], v[1]};
    f->delta = (Point){v[step] - v[0], v[step + 1] - v[1]};
    if (f->type == 3) {
        f->radius = v[2];
        f->dr = v[5] - v[2];
        if (v[2] < 0 || v[5] < 0) return false;
    }
    Tint t;
    return tint_load(&t, arena, file, d, 1) && curve_build(&f->curve, arena, &t, f->domain[0], f->domain[1]);
}

void field_drop(Field *f)
{
    if (f->bank)
        for (int i = 0; i < f->threads; ++i) registers_drop(f->bank[i]);
    if (f->nearby)
        for (int i = 0; i < f->threads; ++i)
            for (int j = 0; j < 5; ++j) mem_free(f->nearby[i].lines[j].data);
    mem_free(f->nearby);
    mem_free(f->bank);
    function_drop(f->fast);
}

// Where a shading ends in straight lines, make them part of the region. The
// ends often lie on the edge of a clip or of the shape that is filled.
bool field_ends(Field *f, Region *r)
{
    Vertex v[4] = {{{0, 0}, MOVE}, {{0, 0}, LINE}, {{0, 0}, LINE}, {{0, 0}, LINE}};
    Matrix m = f->ctm;
    if (f->type == 1) {
        const double *d = f->domain;
        for (int i = 0; i < 4; ++i) v[i].p = (Point){d[(i + 1) / 2 % 2], d[2 + i / 2]};
    } else {
        double far = 0, dx = f->delta.x, dy = f->delta.y;
        if (f->type == 3 || (f->extend[0] && f->extend[1]) || !(dx * dx + dy * dy > 0)) return true;
        // A band across the axis, long enough for every corner of the box.
        for (int i = 0; i < 4; ++i) {
            Point p = map(f->inverse, i & 1 ? r->box.x1 : r->box.x0, i & 2 ? r->box.y1 : r->box.y0);
            far = fmax(far, fabs(p.x - f->start.x) + fabs(p.y - f->start.y));
        }
        double k = 2 * far / sqrt(dx * dx + dy * dy) + 2;
        if (!isfinite(k)) return true;
        for (int i = 0; i < 4; ++i) {
            double along = i == 1 || i == 2 ? f->extend[1] ? k : 1 : f->extend[0] ? -k : 0;
            double across = i < 2 ? -k : k;
            v[i].p = (Point){f->start.x + along * dx - across * dy, f->start.y + along * dy + across * dx};
        }
    }
    f->closed = true;
    return region_outline(r, (Path){v, 4}, m, false);
}

static bool calculator_row(const Field *f, int slot, int y, int x0, int x1, float (*out)[4])
{
    const double *d = f->domain;
    Matrix m = f->inverse, r = f->residual;
    enum { CHUNK = 4 * FUNC_LANES };
    double u[CHUNK], v[CHUNK], rgb[FUNC_LANES][3];
    for (int x = x0; x < x1;) {
        int n = x1 - x < CHUNK ? x1 - x : CHUNK;
        float (*p)[4] = out + (x - x0);
        coordinates(u, n, x, y, (Precise){m.a, r.a}, (Precise){m.c, r.c}, (Precise){m.e, r.e});
        coordinates(v, n, x, y, (Precise){m.b, r.b}, (Precise){m.d, r.d}, (Precise){m.f, r.f});
        x += n;
        // A straight row lies in the shading domain if both endpoints do.
        if (f->fast && u[0] >= d[0] && u[0] <= d[1] && v[0] >= d[2] && v[0] <= d[3] && u[n - 1] >= d[0] &&
            u[n - 1] <= d[1] && v[n - 1] >= d[2] && v[n - 1] <= d[3] &&
            function_row(f->fast, f->bank[slot], u, v, n, p))
            continue;
        for (int i = 0; i < n; ++i) {
            bool in = u[i] >= d[0] && u[i] <= d[1] && v[i] >= d[2] && v[i] <= d[3];
            p[i][3] = in || f->closed;
            u[i] = fmin(d[1], fmax(d[0], u[i]));
            v[i] = fmin(d[3], fmax(d[2], v[i]));
        }
        if (f->fast) {
            for (int i = 0; i < n;) {
                int k = n - i < FUNC_LANES ? n - i : FUNC_LANES;
                if (!evaluate(f->fast, f->bank[slot], u + i, v + i, k, rgb)) return false;
                for (int h = 0; h < k; ++h)
                    for (int j = 0; j < 3; ++j) p[i + h][j] = (float)fmin(1, fmax(0, rgb[h][j])) * p[i + h][3];
                i += k;
            }
        } else
            for (int i = 0; i < n; ++i)
                if (!(p[i][3] > 0)) p[i][0] = p[i][1] = p[i][2] = 0;
                else if (!tint_try(&f->tint, (double[]){u[i], v[i]}, p[i])) return false;
    }
    return true;
}

static const Pixel *center_row(const Field *f, int slot, int y, int x0, int x1)
{
    Line *r = f->nearby[slot].lines + (unsigned)(y + 2) % 5;
    if (r->data && r->y == y && r->x0 <= x0 && x1 <= r->x1) return r->data + (x0 - r->x0);
    int n = x1 - x0;
    if (r->capacity < n) {
        Pixel *v = mem_resize(r->data, n, sizeof *v);
        if (!v) return NULL;
        r->data = v;
        r->capacity = n;
    }
    r->x1 = r->x0;
    if (!calculator_row(f, slot, y, x0, x1, r->data)) return NULL;
    r->x0 = x0;
    r->x1 = x1;
    r->y = y;
    return r->data;
}

static inline bool differs(const float *a, const float *b, float threshold)
{ return fabsf(a[0] - b[0]) > threshold || fabsf(a[1] - b[1]) > threshold || fabsf(a[2] - b[2]) > threshold; }

// A change of four output levels across nearby centers triggers
// integration. Check a second neighbor to catch extrema with a
// locally level top. The same test applies to all program sizes.
static inline bool transition(const Pixel *const p[5], int i, int last)
{
    const float *c = p[2][i];
    if (c[3] != 1) return false;
    int l = i > 0 ? i - 1 : i, r = i < last ? i + 1 : i;
    const float change = 4.f / 255;
    for (int j = 1; j <= 3; ++j)
        if (differs(c, p[j][l], change) || differs(c, p[j][r], change) || (j != 2 && differs(c, p[j][i], change)))
            return true;
    return differs(c, p[0][i], change) || differs(c, p[4][i], change) || (i > 1 && differs(c, p[2][i - 2], change)) ||
           (i + 2 <= last && differs(c, p[2][i + 2], change));
}

// A quadratic reconstruction needs no more probes where all
// nearby samples vary only moderately. Curvature contributes
// one twenty-fourth of each second difference to the mean.
static bool local_average(const Pixel *const p[5], int i, int last, Pixel out)
{
    if (i < 2 || i + 2 > last) return false;
    const float tolerance = 32.f / 255;
    const float *c = p[2][i];
    for (int k = -2; k <= 2; ++k)
        if (k && (differs(c, p[2 + k][i], tolerance) || differs(c, p[2][i + k], tolerance))) return false;
    for (int j = 0; j < 3; ++j) {
        float a = p[1][i][j] + p[3][i][j] - 2 * c[j];
        float b = p[2][i - 1][j] + p[2][i + 1][j] - 2 * c[j];
        out[j] = c[j] + (a + b) / 24;
    }
    return true;
}

static bool filtered_row(const Field *f, int slot, int y, int x0, int x1, Pixel *out)
{
    if (x1 <= x0) return true;
    const Pixel *row = center_row(f, slot, y, x0, x1);
    if (!row) return false;
    const Pixel *neighbors[5];
    int n = x1 - x0;
    memcpy(out, row, (size_t)n * sizeof *row);
    for (int j = 0; j < 5; ++j) {
        neighbors[j] = center_row(f, slot, y + j - 2, x0, x1);
        // Ignore failures of probes outside the actual painted row.
        if (!neighbors[j]) neighbors[j] = row;
    }
    Matrix m = f->inverse, r = f->residual;
    const double *d = f->domain;
    double u[FUNC_LANES], v[FUNC_LANES], rgb[FUNC_LANES][3];
    enum { EXTRA = 4 };
    int index[FUNC_LANES / EXTRA], end[FUNC_LANES / EXTRA], inside[FUNC_LANES / EXTRA];
    // Integrate all bivariate cubics exactly. Give the center and
    // the four rotations of (1,2)/sqrt(24) equal weights. The odd
    // moments cancel and E[x*y]=0, E[x*x]=E[y*y]=1/12.
    double dx[EXTRA], dy[EXTRA];
    double a = 1 / sqrt(24.), b = 2 * a;
    for (int h = 0; h < EXTRA; ++h) {
        dx[h] = a * m.a + b * m.c;
        dy[h] = a * m.b + b * m.d;
        double temp = a;
        a = -b;
        b = temp;
    }
    for (int i = 0; i < n;) {
        int k = 0, count = 0;
        for (; i < n && k < FUNC_LANES / EXTRA; ++i) {
            if (!transition(neighbors, i, n - 1) || local_average(neighbors, i, n - 1, out[i])) continue;
            double x, z;
            coordinates(&x, 1, x0 + i, y, (Precise){m.a, r.a}, (Precise){m.c, r.c}, (Precise){m.e, r.e});
            coordinates(&z, 1, x0 + i, y, (Precise){m.b, r.b}, (Precise){m.d, r.d}, (Precise){m.f, r.f});
            int start = count;
            for (int h = 0; h < EXTRA; ++h) {
                double s = x + dx[h], t = z + dy[h];
                if (s < d[0] || s > d[1] || t < d[2] || t > d[3]) continue;
                u[count] = s;
                v[count++] = t;
            }
            if (count > start) {
                inside[k] = x >= d[0] && x <= d[1] && z >= d[2] && z <= d[3];
                index[k] = i;
                end[k++] = count;
            }
        }
        if (!k) continue;
        if (f->fast) {
            if (!evaluate(f->fast, f->bank[slot], u, v, count, rgb)) return false;
        } else
            for (int j = 0; j < count; ++j) {
                float color[3];
                if (!tint_try(&f->tint, (double[]){u[j], v[j]}, color)) return false;
                for (int t = 0; t < 3; ++t) rgb[j][t] = color[t];
            }
        for (int j = 0; j < k; ++j)
            for (int t = 0; t < 3; ++t) {
                double sum = inside[j] ? row[index[j]][t] : 0;
                int start = j ? end[j - 1] : 0;
                for (int h = start; h < end[j]; ++h) sum += fmin(1, fmax(0, rgb[h][t]));
                out[index[j]][t] = (float)(sum / (end[j] - start + inside[j]));
            }
    }
    return true;
}

// The parameter of an axial shading is linear on the page: its value in the
// middle of a pixel, and the steps to the next one in the row and in the column.
typedef struct {
    double s, sx, sy;
} Along;

static bool along(const Field *f, int x, int y, Along *v)
{
    double k = f->delta.x * f->delta.x + f->delta.y * f->delta.y;
    if (!(k > 0)) return false;
    double dx = f->delta.x / k, dy = f->delta.y / k;
    Point p = map(f->inverse, x + .5, y + .5);
    *v = (Along){(p.x - f->start.x) * dx + (p.y - f->start.y) * dy, f->inverse.a * dx + f->inverse.b * dy,
                 f->inverse.c * dx + f->inverse.d * dy};
    return true;
}

// The colours of a closed shading go on past its ends. The region cuts them
// off, exactly there.
static const bool *ends_of(const Field *f)
{
    static const bool both[2] = {true, true};
    return f->closed ? both : f->extend;
}

typedef struct {
    const Field *f;
    Along v;
} Ahead;
enum { AHEAD = 1024 };

static bool ahead_part(void *arg, int index, int slot)
{
    const Ahead *a = arg;
    const Field *f = a->f;
    const int to = f->entries - index * AHEAD < AHEAD ? f->entries : (index + 1) * AHEAD;
    (void)slot;
    for (int i = index * AHEAD; i < to; ++i)
        curve_mean(&f->curve, f->first + i * f->step, .5 * fabs(a->v.sx), .5 * fabs(a->v.sy), ends_of(f), f->ahead[i]);
    return true;
}

// The colours of an axial shading for a region, before its rows are painted.
// Rows that are alike up to a thousandth of a pixel need only one of them.
// For others there are sixteen to a pixel along the axis, and what is between
// two of these is read off a straight line.
void field_ahead(Field *f, Arena *arena, Pool *pool, const Region *r)
{
    const int w = r->x1 - r->x0, h = r->y1 - r->y0;
    Ahead a = {.f = f};
    f->ahead = NULL;
    if (f->type != 2 || w <= 0 || h <= 0 || !along(f, r->x0, r->y0, &a.v)) return;
    const double across = fabs(a.v.sx), down = fabs(a.v.sy);
    if (across * w <= 1e-3 * down) return;  // a row is one colour
    f->alike = down * h <= 1e-3 * across;
    if (!f->alike && f->curve.n == 1) return;  // that is a straight line anyway
    f->left = r->x0;
    f->first = a.v.s + (f->alike ? .5 * (h - 1) * a.v.sy : fmin(0, (w - 1) * a.v.sx) + fmin(0, (h - 1) * a.v.sy));
    f->step = f->alike ? a.v.sx : fmax(across, down) / 16;
    const double n = f->alike ? w : (across * (w - 1) + down * (h - 1)) / f->step + 3;
    if (!(n <= .25 * w * h) || !isfinite(f->first) || !(fabs(f->step) > 0)) return;
    f->entries = (int)n;
    f->ahead = take(arena, (size_t)f->entries, sizeof *f->ahead);
    if (f->ahead && !parallel(n < 2 * AHEAD ? NULL : pool, (f->entries + AHEAD - 1) / AHEAD, ahead_part, &a))
        f->ahead = NULL;
}

static void axial_row(const Field *f, int y, int x0, int x1, float (*out)[4])
{
    const int n = x1 - x0;
    Along v;
    if (f->ahead && f->alike) {
        memcpy(out, f->ahead + (x0 - f->left), (size_t)n * sizeof *out);
        return;
    }
    if (!along(f, x0, y, &v)) {
        memset(out, 0, (size_t)n * sizeof *out);
        return;
    }
    if (f->ahead) {
        const double at = (v.s - f->first) / f->step, by = v.sx / f->step, last = f->entries - 2;
        for (int i = 0; i < n; ++i) {
            double t = at + i * by;
            t = t > 0 ? t < last ? t : last : 0;
            const float *p = f->ahead[(int)t], u = (float)(t - (int)t);
            for (int j = 0; j < 4; ++j) out[i][j] = p[j] + u * (p[j + 4] - p[j]);
        }
        return;
    }
    const double a = .5 * fabs(v.sx), b = .5 * fabs(v.sy), reach = a + b;
    const bool *extend = ends_of(f), single = a * n <= 1e-3 * b;
    if (single || f->curve.n != 1) {
        for (int i = 0; i < n; ++i) {
            if (single && i) memcpy(out[i], out[0], sizeof *out);
            else curve_mean(&f->curve, v.s + i * v.sx, a, b, extend, out[i]);
        }
        return;
    }
    const Piece *only = f->curve.piece;
    float end[2][4] = {{0}, {0}}, more[3];
    for (int i = 0; i < 2; ++i)
        if (extend[i]) {
            memcpy(end[i], f->curve.end[i], 3 * sizeof(float));
            end[i][3] = 1;
        }
    for (int j = 0; j < 3; ++j) more[j] = only->hi[j] - only->lo[j];
    for (int i = 0; i < n; ++i) {
        const double u = v.s + i * v.sx;
        if (u + reach <= 0) memcpy(out[i], end[0], sizeof *out);
        else if (u - reach >= 1) memcpy(out[i], end[1], sizeof *out);
        else if (u - reach >= 0 && u + reach <= 1) {
            for (int j = 0; j < 3; ++j) out[i][j] = only->lo[j] + (float)u * more[j];
            out[i][3] = 1;
        } else curve_mean(&f->curve, u, a, b, extend, out[i]);
    }
}

// The circles of a radial shading that pass through a point q, relative to
// the first centre: |q - s d| = r0 + s dr. Of the two solutions of this
// quadratic equation the larger one paints last, if its radius is not negative.
typedef struct {
    double s[2], slack;
    int n;
} Circles;

static inline void circles(const Field *f, double x, double y, double grow, Circles *c)
{
    double dx = f->delta.x, dy = f->delta.y, dr = f->dr, r = f->radius;
    double a = dx * dx + dy * dy - dr * dr, b = x * dx + y * dy + r * dr, k = x * x + y * y - r * r;
    double size = dx * dx + dy * dy + dr * dr, root[2];
    int n = 0;
    c->n = 0;
    if (fabs(a) <= 1e-12 * size) {
        c->slack = fabs(b) - grow * sqrt(dx * dx + dy * dy);
        if (b) root[n++] = k / (2 * b);
    } else {
        double disc = b * b - a * k;
        // How far the discriminant is from zero, against what it can change
        // over the given distance: its gradient is 2 (b d - a q).
        double gx = 2 * (b * dx - a * x), gy = 2 * (b * dy - a * y);
        c->slack = fabs(disc) - grow * sqrt(gx * gx + gy * gy) - grow * grow * size;
        if (disc >= 0) {
            double w = b + copysign(sqrt(disc), b);
            double p = w / a, q = w ? k / w : p;
            root[n++] = fmax(p, q);
            root[n++] = fmin(p, q);
        }
    }
    for (int i = 0; i < n; ++i)
        if (r + root[i] * dr >= 0 && isfinite(root[i])) c->s[c->n++] = root[i];
}

static void radial_point(const Field *f, double x, double y, float *rgba)
{
    Circles c;
    circles(f, x, y, 0, &c);
    for (int i = 0; i < c.n; ++i) {
        double s = c.s[i];
        if ((s < 0 && !f->extend[0]) || (s > 1 && !f->extend[1])) continue;
        curve_color(&f->curve, s, rgba);
        rgba[3] = 1;
        return;
    }
    memset(rgba, 0, 4 * sizeof *rgba);
}

static void radial_row(const Field *f, int y, int x0, int x1, float (*out)[4])
{
    const Matrix *m = &f->inverse;
    // The distance in the shading's space from the centre of a pixel to
    // everything within a pixel and a half.
    double grow = 1.1 * fmax(hypot(m->a, m->b) + hypot(m->c, m->d), 1e-300);
    if (f->delta.x == 0 && f->delta.y == 0 && fabs(f->dr) > 1e-12) {
        // Concentric circles have one nonnegative-radius root s = (R - r0)/dr,
        // and slack > 0 holds iff R > (1 + sqrt(2)) * grow.
        const double inv_dr = 1.0 / f->dr, half_inv = 0.5 * fabs(inv_dr);
        const double thresh = 2.4142135623730951 * grow, thresh2 = thresh * thresh;
        const double ma = m->a, mb = m->b, mc = m->c, md = m->d, r0 = f->radius;
        // Cauchy-Schwarz upper bound on pixel parameter half-span a + b.
        const double max_reach = (hypot(ma, mb) + hypot(mc, md)) * half_inv;
        const double r_hi = f->dr > 0 ? r0 + (1. + max_reach) * f->dr : -1.;
        const double r_hi2 = r_hi > 0 ? r_hi * r_hi : INFINITY;
        Point p0 = map(*m, x0 + .5, y + .5);
        const double qx0 = p0.x - f->start.x, qy0 = p0.y - f->start.y;
        const bool one = f->curve.n == 1;
        const Piece *pc = f->curve.piece;
        const float l0 = pc->lo[0], l1 = pc->lo[1], l2 = pc->lo[2];
        const float d0 = pc->hi[0] - l0, d1 = pc->hi[1] - l1, d2 = pc->hi[2] - l2;
        const float end0[4] = {f->extend[0] ? f->curve.end[0][0] : 0, f->extend[0] ? f->curve.end[0][1] : 0,
                               f->extend[0] ? f->curve.end[0][2] : 0, (float)f->extend[0]};
        const float end1[4] = {f->extend[1] ? f->curve.end[1][0] : 0, f->extend[1] ? f->curve.end[1][1] : 0,
                               f->extend[1] ? f->curve.end[1][2] : 0, (float)f->extend[1]};
        int n = x1 - x0;
        for (int i = 0; i < n; ++i) {
            float *rgba = out[i];
            double qx = qx0 + i * ma, qy = qy0 + i * mb;
            double r2 = qx * qx + qy * qy;
            if (r2 > thresh2) {
                if (r2 >= r_hi2) {
                    memcpy(rgba, end1, sizeof end1);
                    continue;
                }
                double R = sqrt(r2);
                double s = (R - r0) * inv_dr;
                if (s + max_reach <= 0) {
                    memcpy(rgba, end0, sizeof end0);
                    continue;
                }
                if (s - max_reach >= 1) {
                    memcpy(rgba, end1, sizeof end1);
                    continue;
                }
                if (one && s - max_reach >= 0 && s + max_reach <= 1) {
                    float t = (float)s;
                    rgba[0] = l0 + t * d0;
                    rgba[1] = l1 + t * d1;
                    rgba[2] = l2 + t * d2;
                    rgba[3] = 1.f;
                    continue;
                }
                double inv = half_inv / R;
                double a = fabs(qx * ma + qy * mb) * inv, b = fabs(qx * mc + qy * md) * inv;
                if (!(a + b < 1e6)) { a = b = 0; }
                double reach = a + b;
                if (s + reach <= 0) memcpy(rgba, end0, sizeof end0);
                else if (s - reach >= 1) memcpy(rgba, end1, sizeof end1);
                else if (one && s - reach >= 0 && s + reach <= 1) {
                    float t = (float)s;
                    rgba[0] = l0 + t * d0;
                    rgba[1] = l1 + t * d1;
                    rgba[2] = l2 + t * d2;
                    rgba[3] = 1.f;
                } else curve_mean(&f->curve, s, a, b, f->extend, rgba);
                continue;
            }
            enum { SAMPLES = 64 };
            float sum[4] = {0}, v[4];
            for (int k = 0; k < SAMPLES; ++k) {
                double u = (k + .5) / SAMPLES - .5, w = ((k * 37) % SAMPLES + .5) / SAMPLES - .5;
                radial_point(f, qx + u * ma + w * mc, qy + u * mb + w * md, v);
                for (int j = 0; j < 4; ++j) sum[j] += v[j];
            }
            for (int j = 0; j < 4; ++j) rgba[j] = sum[j] / SAMPLES;
        }
        return;
    }
    for (int x = x0; x < x1; ++x) {
        float *rgba = out[x - x0];
        Point p = map(*m, x + .5, y + .5);
        double qx = p.x - f->start.x, qy = p.y - f->start.y;
        Circles c;
        circles(f, qx, qy, grow, &c);
        if (c.slack > 0) {
            // A smooth place. The parameter is close to linear over the
            // pixel, with the slope n/(n.d + dr) along the normal n of the
            // circle. Paint the smaller solution first.
            float sum[4] = {0};
            for (int i = c.n - 1; i >= 0; --i) {
                double s = c.s[i], nx = qx - s * f->delta.x, ny = qy - s * f->delta.y;
                double length = sqrt(nx * nx + ny * ny);
                double k = nx * f->delta.x + ny * f->delta.y + length * f->dr;
                nx /= k;
                ny /= k;
                float top[4];
                double a = .5 * fabs(nx * m->a + ny * m->b), b = .5 * fabs(nx * m->c + ny * m->d);
                if (!(a + b < 1e6)) { a = b = 0; }
                curve_mean(&f->curve, s, a, b, f->extend, top);
                for (int j = 0; j < 4; ++j) sum[j] = top[j] + (1 - top[3]) * sum[j];
            }
            memcpy(rgba, sum, sizeof sum);
            continue;
        }
        // Next to the apex of a cone and along its border the parameter has
        // no useful slope. Every sample has a row and a column for itself.
        enum { SAMPLES = 64 };
        float sum[4] = {0}, v[4];
        for (int i = 0; i < SAMPLES; ++i) {
            double u = (i + .5) / SAMPLES - .5, w = ((i * 37) % SAMPLES + .5) / SAMPLES - .5;
            radial_point(f, qx + u * m->a + w * m->c, qy + u * m->b + w * m->d, v);
            for (int j = 0; j < 4; ++j) sum[j] += v[j];
        }
        for (int j = 0; j < 4; ++j) rgba[j] = sum[j] / SAMPLES;
    }
}

bool field_row(const Field *f, int slot, int y, int x0, int x1, float (*rgba)[4])
{
    if (f->type == 1)
        return f->nearby ? filtered_row(f, slot, y, x0, x1, rgba) : calculator_row(f, slot, y, x0, x1, rgba);
    if (f->type == 2) axial_row(f, y, x0, x1, rgba);
    else radial_row(f, y, x0, x1, rgba);
    return true;
}
