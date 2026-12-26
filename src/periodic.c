// SPDX-License-Identifier: AGPL-3.0-or-later
#include "periodic.h"
#include "blend.h"
#include <stdlib.h>
#include <string.h>

// Partition one pattern cell into nonoverlapping trapezoids of premultiplied
// visible RGBA ink. Sweep at all endpoints and intersections. In each open
// slab the ordering of edges and hence the composited paint is constant.
enum { MAX_EDGES = 65536, MAX_EVENTS = 262144, MAX_STRIPS = 524288, MAX_CELL_LAYERS = 4096 };
typedef struct {
    double y0, y1, x0, x1;
    int layer, sign;
} Edge;
typedef struct {
    double a, b;
    int layer, sign;
} Crossing;
typedef struct {
    double l0, l1, r0, r1;
    float r, g, b, a;
} Strip;
typedef struct {
    double lo, hi;
    Strip *strips;
    int count;
} Slab;
typedef struct {
    Slab *slabs;
    double x0;
    int count;
} Column;
struct CellStencil {
    Box clip;
    int x0, step, strips;
    Column column[32];
};
typedef struct {
    double a, b, c, mass;
    float cr, cg, cb, ca;
} Tent;
typedef struct {
    double r, g, b, a;
} InkSum;

struct PeriodicCell {
    double x0, y0, dx, dy;
    bool swap;
    Slab *slabs;
    int count, strips;
    double mean_r, mean_g, mean_b, mean_a;
};

struct PeriodicTable {
    double x0, y0, inv_dx, inv_dy;
    int n;
    float *rgba;
};

enum { GRID_BINS = 128, BIN_EMPTY = 0, BIN_MIXED_ID = 255 };
typedef struct {
    double r, g, b, a;
    Byte rgb[3];
    bool opaque;
} BinColor;

typedef struct {
    double center, width, u, v, radius, scale, curve;
} Band;
typedef struct Grid {
    Frame *im;
    struct Grid *ink;
    Box clip;
    Matrix m;
    Slab *slabs;
    int count, strips;
    double factor, outer_alpha;
    CellMask mask;
    Point slope;
    double offset;
    Tent *tent;
    int tents;
    Slab *outline;
    CellStencil *stencil;
    int bands;
    InkSum *period;
    int nx, ny;
    const Strip *stripe;
    Band x, y;
    Byte *bins;
    BinColor *bin_colors;
    int nbin_colors;
} Grid;

// Sweep coordinates have passed the finite range checks. Simple comparisons
// here compile to min and max instructions even without fast-math.
static inline double min_coord(double a, double b) { return a < b ? a : b; }
static inline double max_coord(double a, double b) { return a > b ? a : b; }

static int ascending(const void *p, const void *q)
{
    double x = *(const double *)p, y = *(const double *)q;
    return (x > y) - (x < y);
}

static int across(const void *p, const void *q)
{
    const Crossing *u = p, *v = q;
    double x = u->a + u->b, y = v->a + v->b;
    return (x > y) - (x < y);
}

// Surviving edges usually stay in order between consecutive events.
// Repair the order in place and carry it to the next band. Bound the
// shifts for a large batch of new edges or coincident intersections.
static void order_crossings(Crossing *c, int *active, int n)
{
    int moved = 0;
    for (int j = 1; j < n; ++j) {
        if (across(c + j - 1, c + j) <= 0) continue;
        Crossing t = c[j];
        int id = active[j], k = j;
        do {
            c[k] = c[k - 1];
            active[k] = active[k - 1];
        } while (--k && across(c + k - 1, &t) > 0);
        c[k] = t;
        active[k] = id;
        moved += j - k;
        if (moved > 2 * n) {
            // The active set remains complete. Its order is only a hint.
            qsort(c, (size_t)n, sizeof *c, across);
            return;
        }
    }
}

static int by_start(const void *p, const void *q)
{
    const Edge *s = p, *t = q;
    return (s->y0 > t->y0) - (s->y0 < t->y0);
}

static inline double lerp(double a, double b, double t) { return a + (b - a) * t; }

static double edge_x(Edge e, double y) { return lerp(e.x0, e.x1, (y - e.y0) / (e.y1 - e.y0)); }

// A sweep event hidden by an opaque paint (or inside a stroke union)
// shouldn't divide a visible trapezoid. A continuation has the same
// colour and linear sides on both sides of the common horizontal cut.
static bool extend_slab(Slab *last, double lo, double hi, const Strip *next, int n)
{
    if (last->hi != lo || last->count != n) return false;
    double t = (lo - last->lo) / (hi - last->lo);
    for (int i = 0; i < n; ++i) {
        const Strip *a = last->strips + i, *b = next + i;
        if (a->r != b->r || a->g != b->g || a->b != b->b || a->a != b->a || fabs(a->l1 - b->l0) > 1e-14 ||
            fabs(a->r1 - b->r0) > 1e-14 || fabs(lerp(a->l0, b->l1, t) - a->l1) > 1e-14 ||
            fabs(lerp(a->r0, b->r1, t) - a->r1) > 1e-14)
            return false;
    }
    for (int i = 0; i < n; ++i) {
        last->strips[i].l1 = next[i].l1;
        last->strips[i].r1 = next[i].r1;
    }
    last->hi = hi;
    return true;
}

enum SweepMode { PAINT_LAYERS, INTERSECT_PATHS, COUNT_PATHS, STACK_PATHS };

static bool partition_core(Arena *arena, Slab **out_slabs, int *out_count, int *out_strips, Box cell, double dx,
                           double dy, const CellPaint *p, int count, const CellClip *clips, int nclips,
                           const int *clip_ids, bool swap, int space, enum SweepMode mode)
{
    bool intersect_all = mode == INTERSECT_PATHS;
    *out_slabs = NULL;
    *out_count = 0;
    *out_strips = 0;
    int total_layers = count + nclips;
    if (total_layers < 0 || total_layers > MAX_CELL_LAYERS) return false;
    int n = 2;
    bool has_trans = false;
    for (int i = 0; i < count; ++i) {
        if (p[i].count > MAX_EDGES - n) return false;
        n += p[i].count;
        if (p[i].alpha < 1.0 || p[i].mode != NORMAL) has_trans = true;
    }
    for (int i = 0; i < nclips; ++i) {
        if (clips[i].count > MAX_EDGES - n) return false;
        n += clips[i].count;
    }
    Edge *edges = take(arena, (size_t)n, sizeof(Edge));
    Crossing *cross = take(arena, (size_t)n, sizeof(Crossing));
    int capacity_cuts = n < 720 ? n * (n + 3) / 2 : MAX_EVENTS;
    double *cuts = take(arena, (size_t)capacity_cuts, sizeof(double));
    int *active = take(arena, (size_t)n, sizeof(int));
    if (!edges || !cross || !cuts || !active) return false;

    double sx = (cell.x1 - cell.x0) / dx, sy = (cell.y1 - cell.y0) / dy;
    double width = swap ? sy : sx, height = swap ? sx : sy;
    if (!(width > 0 && height > 0 && isfinite(width) && isfinite(height))) return false;
    edges[0] = (Edge){0, height, 0, 0, -1, 0};
    edges[1] = (Edge){0, height, width, width, -1, 0};
    n = 2;
    for (int i = 0; i < count; ++i) {
        if (!intersect_all && p[i].alpha <= 0 && p[i].mode == NORMAL) continue;
        for (int j = 0; j < p[i].count; ++j) {
            CellEdge s = p[i].edges[j];
            Point a = {(s.a.x - cell.x0) / dx, (s.a.y - cell.y0) / dy};
            Point b = {(s.b.x - cell.x0) / dx, (s.b.y - cell.y0) / dy};
            if (swap) {
                a = (Point){a.y, a.x};
                b = (Point){b.y, b.x};
            }
            if (!(fabs(a.x) < 1e8 && fabs(b.x) < 1e8 && fabs(a.y) < 1e8 && fabs(b.y) < 1e8)) return false;
            if (a.y == b.y || max_coord(a.y, b.y) <= 0 || min_coord(a.y, b.y) >= height) continue;
            edges[n++] = a.y < b.y ? (Edge){a.y, b.y, a.x, b.x, i, 1} : (Edge){b.y, a.y, b.x, a.x, i, -1};
        }
    }
    for (int i = 0; i < nclips; ++i) {
        for (int j = 0; j < clips[i].count; ++j) {
            CellEdge s = clips[i].edges[j];
            Point a = {(s.a.x - cell.x0) / dx, (s.a.y - cell.y0) / dy};
            Point b = {(s.b.x - cell.x0) / dx, (s.b.y - cell.y0) / dy};
            if (swap) {
                a = (Point){a.y, a.x};
                b = (Point){b.y, b.x};
            }
            if (!(fabs(a.x) < 1e8 && fabs(b.x) < 1e8 && fabs(a.y) < 1e8 && fabs(b.y) < 1e8)) return false;
            if (a.y == b.y || max_coord(a.y, b.y) <= 0 || min_coord(a.y, b.y) >= height) continue;
            int id = count + i;
            edges[n++] = a.y < b.y ? (Edge){a.y, b.y, a.x, b.x, id, 1} : (Edge){b.y, a.y, b.x, a.x, id, -1};
        }
    }
    qsort(edges, (size_t)n, sizeof *edges, by_start);
    int k = 0, alive = 0, pairs = 1 << 24;
    for (int i = 0; i < n; ++i) {
        Edge s = edges[i];
        if (k > capacity_cuts - 2) return false;
        cuts[k++] = max_coord(0, s.y0);
        cuts[k++] = min_coord(height, s.y1);
        int kept = 0;
        if ((pairs -= alive) < 0) return false;
        for (int j = 0; j < alive; ++j) {
            Edge t = edges[active[j]];
            double lo = max_coord(max_coord(s.y0, t.y0), 0), hi = min_coord(min_coord(s.y1, t.y1), height);
            if (hi <= lo) continue;
            active[kept++] = active[j];
            double a = edge_x(s, lo) - edge_x(t, lo), b = edge_x(s, hi) - edge_x(t, hi);
            if ((a < 0 && b > 0) || (a > 0 && b < 0)) {
                if (k == capacity_cuts) return false;
                cuts[k++] = lerp(lo, hi, a / (a - b));
            }
        }
        active[kept++] = i;
        alive = kept;
    }
    qsort(cuts, (size_t)k, sizeof *cuts, ascending);
    int h = 1;
    for (int i = 1; i < k; ++i)
        if (cuts[i] > cuts[h - 1]) cuts[h++] = cuts[i];
    Slab *slabs = take(arena, (size_t)h, sizeof(Slab));
    if (!slabs) return false;

    bool opaque_layers = mode == PAINT_LAYERS && !has_trans && nclips == 0;
    int *winding = NULL;
    Byte *hit_flag = NULL;
    int *stack = NULL;
    if ((!opaque_layers || count > 64) && total_layers > 0) {
        winding = take(arena, (size_t)total_layers, sizeof(int));
        if (!winding) return false;
    }
    if (!opaque_layers && total_layers > 0) {
        hit_flag = take(arena, (size_t)total_layers, sizeof(Byte));
        if (has_trans && count > 0) stack = take(arena, (size_t)count, sizeof(int));
        if (!hit_flag || (has_trans && count > 0 && !stack)) return false;
    }

    // At most one run between consecutive crossings. Reuse this buffer
    // and charge only the surviving strips against the storage limit.
    Strip *out = take(arena, (size_t)n, sizeof *out);
    if (!out) return false;
    int current = 0, slab_count = 0, total_strips = 0;
    // Outline events update winding only, without searching a paint stack.
    int work = intersect_all ? 1 << 24 : 1 << 23;
    alive = 0;
    for (int i = 1; i < h; ++i) {
        double lo = cuts[i - 1], hi = cuts[i];
        int m = 0;
        while (current < n && edges[current].y0 <= lo) { active[alive++] = current++; }
        for (int j = 0; j < alive; ++j) {
            Edge e = edges[active[j]];
            if (e.y1 >= hi) {
                active[m] = active[j];
                cross[m++] = (Crossing){edge_x(e, lo), edge_x(e, hi), e.layer, e.sign};
            }
        }
        alive = m;
        if ((work -= m) < 0) return false;
        order_crossings(cross, active, m);
        int capacity = m;
        int z = 0;
        if (opaque_layers) {
            // Up to 64 layers fit directly in visible. Beyond that one
            // bit denotes a nonempty group of 64 paints. Finding the
            // topmost paint then takes two bit scans, independent of
            // the number of hidden or inactive layers between marks.
            int local[64] = {0}, *wind = count <= 64 ? local : winding;
            unsigned long long visible = 0, group[64];
            if (count > 64) {
                memset(group, 0, sizeof group);
                for (int j = 0; j < m; ++j)
                    if (cross[j].layer >= 0) wind[cross[j].layer] = 0;
            }
            for (int j = 0; j + 1 < m; ++j) {
                Crossing a = cross[j], b = cross[j + 1];
                if (a.layer >= 0) {
                    int id = a.layer;
                    int w = (wind[id] += a.sign);
                    bool hit = p[id].even ? (w & 1) != 0 : w != 0;
                    unsigned long long bit = 1ULL << (id & 63);
                    if (count > 64) {
                        int g = id >> 6;
                        if (hit) group[g] |= bit;
                        else group[g] &= ~bit;
                        bit = 1ULL << g;
                        hit = group[g] != 0;
                    }
                    if (hit) visible |= bit;
                    else visible &= ~bit;
                }
                if (!visible || b.a + b.b <= 0 || a.a + a.b >= 2 * width) continue;
                int id = 63 - __builtin_clzll(visible);
                if (count > 64) id = 64 * id + 63 - __builtin_clzll(group[id]);
                double l0 = max_coord(0, a.a), l1 = max_coord(0, a.b);
                double r0 = min_coord(width, b.a), r1 = min_coord(width, b.b);
                if (r0 + r1 <= l0 + l1 + 1e-14) continue;
                float cr = (float)p[id].color.r, cg = (float)p[id].color.g, cb = (float)p[id].color.b;
                if (z && out[z - 1].r == cr && out[z - 1].g == cg && out[z - 1].b == cb && out[z - 1].a == 1.0f &&
                    fabs(out[z - 1].r0 - l0) <= 1e-14 && fabs(out[z - 1].r1 - l1) <= 1e-14) {
                    out[z - 1].r0 = r0;
                    out[z - 1].r1 = r1;
                } else {
                    if (z == capacity) return false;
                    out[z++] = (Strip){l0, l1, r0, r1, cr, cg, cb, 1.0f};
                }
            }
        } else {
            if (total_layers > 0) {
                memset(winding, 0, (size_t)total_layers * sizeof(int));
                memset(hit_flag, 0, (size_t)total_layers * sizeof(Byte));
            }
            int active_all = 0;
            int top_paint = -1;
            for (int j = 0; j + 1 < m; ++j) {
                Crossing a = cross[j], b = cross[j + 1];
                if (a.layer >= 0) {
                    int id = a.layer;
                    int w = (winding[id] += a.sign);
                    bool even = id < count ? p[id].even : clips[id - count].even;
                    Byte prev = hit_flag[id];
                    Byte now = (Byte)(even ? ((w & 1) != 0) : (w != 0));
                    hit_flag[id] = now;
                    active_all += (int)now - (int)prev;
                    if (mode == PAINT_LAYERS && id < count) {
                        if (now && id > top_paint) top_paint = id;
                        else if (!now && id == top_paint) {
                            while (top_paint >= 0 && !hit_flag[top_paint]) --top_paint;
                        }
                    }
                }
                if (b.a + b.b <= 0 || a.a + a.b >= 2 * width) continue;
                double l0 = max_coord(0, a.a), l1 = max_coord(0, a.b);
                double r0 = min_coord(width, b.a), r1 = min_coord(width, b.b);
                if (r0 + r1 <= l0 + l1 + 1e-14) continue;
                BlendPixel acc = {0, 0, 0, 0};
                if (mode == COUNT_PATHS || mode == STACK_PATHS) {
                    int copies = 0;
                    for (int id = 0; id < count; ++id) {
                        if (!hit_flag[id]) continue;
                        int u = 0;
                        while (u < p[id].clip_count && hit_flag[count + clip_ids[p[id].clip_start + u]]) ++u;
                        if (u == p[id].clip_count) copies += mode == COUNT_PATHS ? 1 : 1 << id;
                    }
                    if (!copies && mode == COUNT_PATHS) continue;
                    acc = (BlendPixel){(float)copies, 1, 1, 1};
                } else if (intersect_all) {
                    if (active_all < total_layers) continue;
                    acc = (BlendPixel){1, 1, 1, 1};
                } else {
                    if (top_paint < 0) continue;
                    if (!has_trans) {
                        int win = -1;
                        for (int id = top_paint; id >= 0; --id) {
                            if (!hit_flag[id]) continue;
                            bool ok = true;
                            for (int c = 0; c < p[id].clip_count; ++c) {
                                if (!hit_flag[count + clip_ids[p[id].clip_start + c]]) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (ok) {
                                win = id;
                                break;
                            }
                        }
                        if (win < 0) continue;
                        acc = (BlendPixel){(float)p[win].color.r, (float)p[win].color.g, (float)p[win].color.b, 1.0f};
                    } else {
                        int sp = 0;
                        for (int id = top_paint; id >= 0; --id) {
                            if (!hit_flag[id]) continue;
                            bool ok = true;
                            for (int c = 0; c < p[id].clip_count; ++c) {
                                if (!hit_flag[count + clip_ids[p[id].clip_start + c]]) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (!ok) continue;
                            stack[sp++] = id;
                            if (p[id].alpha >= 1.0 && p[id].mode == NORMAL) break;
                            if (p[id].knocks_out_fill) --id;
                        }
                        if (!sp) continue;
                        for (int s = sp - 1; s >= 0; --s) {
                            int id = stack[s];
                            float al = (float)p[id].alpha;
                            BlendPixel src = {(float)p[id].color.r * al, (float)p[id].color.g * al,
                                              (float)p[id].color.b * al, al};
                            acc = blend_over(acc, src, p[id].mode);
                        }
                        if (acc.a <= 0) continue;
                    }
                }
                if (z && out[z - 1].r == acc.r && out[z - 1].g == acc.g && out[z - 1].b == acc.b &&
                    out[z - 1].a == acc.a && fabs(out[z - 1].r0 - l0) <= 1e-14 && fabs(out[z - 1].r1 - l1) <= 1e-14) {
                    out[z - 1].r0 = r0;
                    out[z - 1].r1 = r1;
                } else {
                    if (z == capacity) return false;
                    out[z++] = (Strip){l0, l1, r0, r1, acc.r, acc.g, acc.b, acc.a};
                }
            }
        }
        if (z) {
            if (slab_count && extend_slab(slabs + slab_count - 1, lo, hi, out, z)) continue;
            if ((space -= z) < 0) return false;
            Strip *saved = take(arena, (size_t)z, sizeof *saved);
            if (!saved) return false;
            memcpy(saved, out, (size_t)z * sizeof *saved);
            slabs[slab_count++] = (Slab){lo, hi, saved, z};
            total_strips += z;
        }
    }
    *out_slabs = slabs;
    *out_count = slab_count;
    *out_strips = total_strips;
    return true;
}

// A dense stroked outline can have many independent crossings in a
// single row. Sweep narrow columns separately so an event at one end
// of the page cannot split every interval all the way across the row.
// Column boundaries are on pixel edges, outside every open query box.
static inline bool same_point(Point a, Point b) { return a.x == b.x && a.y == b.y; }

static Point trim_x(Point a, Point b, double lo, double hi)
{
    if (a.x >= lo && a.x <= hi) return a;
    double x = a.x < lo ? lo : hi;
    return (Point){x, lerp(a.y, b.y, (x - a.x) / (b.x - a.x))};
}

// Intersect each closed contour with an infinite vertical strip. A
// discarded arc leaves and re-enters on one side. Joining those two
// points on that same vertical line has identical winding in the strip.
// Each original edge produces at most one segment and one connector.
static int column_edges(CellEdge *out, const CellEdge *edges, int count, double lo, double hi)
{
    int n = 0, i = 0;
    while (i < count) {
        Point first = edges[i].a, prev = first;
        int start = n;
        do {
            CellEdge e = edges[i++];
            if (!same_point(prev, e.a)) return -1;
            prev = e.b;
            if ((e.a.x <= lo && e.b.x <= lo) || (e.a.x >= hi && e.b.x >= hi)) continue;
            Point a = trim_x(e.a, e.b, lo, hi), b = trim_x(e.b, e.a, lo, hi);
            if (n > start && !same_point(out[n - 1].b, a)) {
                Point tail = out[n - 1].b;
                if (tail.x != a.x || (a.x != lo && a.x != hi)) return -1;
                out[n++] = (CellEdge){tail, a};
            }
            out[n++] = (CellEdge){a, b};
        } while (i < count && !same_point(prev, first));
        if (!same_point(prev, first)) return -1;
        if (n > start && !same_point(out[n - 1].b, out[start].a)) {
            Point tail = out[n - 1].b, a = out[start].a;
            if (tail.x != a.x || (a.x != lo && a.x != hi)) return -1;
            out[n++] = (CellEdge){tail, a};
        }
    }
    return n;
}

static bool save_column(Arena *arena, Column *c, Box clip, const CellPaint *p, int *space, int *events)
{
    Arena tmp = {0};
    Slab *v;
    int bands, strips;
    bool ok =
        partition_core(&tmp, &v, &bands, &strips, clip, 1, 1, p, 1, NULL, 0, NULL, false, *space, INTERSECT_PATHS);
    if (ok && bands) {
        *space -= strips;
        *events -= bands;
        if (*events < 0) ok = false;
        if (ok) {
            c->slabs = take(arena, (size_t)bands, sizeof(Slab));
            Strip *dst = take(arena, (size_t)strips, sizeof(Strip));
            if (!c->slabs || !dst) ok = false;
            for (int j = 0; ok && j < bands; ++j) {
                c->slabs[j] = (Slab){v[j].lo, v[j].hi, dst, v[j].count};
                memcpy(dst, v[j].strips, (size_t)v[j].count * sizeof(Strip));
                dst += v[j].count;
            }
            c->count = bands;
        }
    }
    reset(&tmp);
    return ok;
}

CellStencil *periodic_stencil(Arena *arena, Box clip, const CellEdge *edges, int count, bool even)
{
    int x0 = (int)floor(clip.x0), width = (int)ceil(clip.x1) - x0;
    if (count < 1024 || count > MAX_EDGES || !edges || width < 16) return NULL;
    int step = (width + 31) / 32;
    if (step < 16) step = 16;
    int cols = (width - 1) / step + 1;
    CellStencil *s = take(arena, 1, sizeof *s);
    CellEdge *v = mem_new((size_t)count * 2, sizeof *v);
    if (!s || !v) {
        mem_free(v);
        return NULL;
    }
    *s = (CellStencil){.clip = clip, .x0 = x0, .step = step};
    int limit = (128 << 20) / sizeof(Strip), space = limit, events = 1 << 19;
    bool ok = true;
    for (int j = 0; ok && j < cols; ++j) {
        Box b = clip;
        b.x0 = fmax(b.x0, x0 + j * step);
        b.x1 = fmin(b.x1, x0 + (j + 1) * step);
        Column *c = s->column + j;
        c->x0 = b.x0;
        int n = column_edges(v, edges, count, b.x0, b.x1);
        if (!n) continue;
        CellPaint p = {.alpha = 1, .mode = NORMAL, .edges = v, .count = n, .even = even};
        ok = n > 0 && save_column(arena, c, b, &p, &space, &events);
    }
    mem_free(v);
    s->strips = limit - space;
    return ok ? s : NULL;
}

static inline const Column *column_at(const CellStencil *s, double x)
{ return s->column + ((int)floor(x) - s->x0) / s->step; }

static inline int first_band(const Slab *v, int n, double y)
{
    int i = 0;
    while (i < n) {
        int mid = (i + n) / 2;
        if (v[mid].hi <= y) i = mid + 1;
        else n = mid;
    }
    return i;
}

// All queries are subrectangles of one pixel. A point query uses the
// same half-open convention as the winding test in the original path.
int periodic_coverage(const CellStencil *s, Box box)
{
    bool point = box.x0 == box.x1;
    if (point) {
        if (box.x0 < s->clip.x0 || box.x0 >= s->clip.x1 || box.y0 < s->clip.y0 || box.y0 >= s->clip.y1) return 0;
    } else {
        if (!nonempty(box)) return 0;
        if (!contains(s->clip, box)) return nonempty(intersect(box, s->clip)) ? -1 : 0;
    }
    const Column *c = column_at(s, box.x0);
    double x0 = box.x0 - c->x0, x1 = box.x1 - c->x0;
    double y0 = box.y0 - s->clip.y0, y1 = box.y1 - s->clip.y0, full = y0;
    int j = first_band(c->slabs, c->count, y0);
    for (; j < c->count; ++j) {
        const Slab *v = c->slabs + j;
        if (point ? v->lo > y0 : v->lo >= y1) break;
        double a = (max_coord(y0, v->lo) - v->lo) / (v->hi - v->lo);
        double b = (min_coord(y1, v->hi) - v->lo) / (v->hi - v->lo);
        for (int i = 0; i < v->count; ++i) {
            const Strip *t = v->strips + i;
            if (t->r0 <= x0 && t->r1 <= x0) continue;
            double l = lerp(t->l0, t->l1, a), r = lerp(t->r0, t->r1, a);
            if (point) {
                if (l > x0) return 0;
                if (x0 < r) return 1;
                continue;
            }
            double u = lerp(t->l0, t->l1, b), w = lerp(t->r0, t->r1, b);
            if (l >= x1 && u >= x1) break;
            if (r <= x0 && w <= x0) continue;
            if (l > x0 || u > x0 || r < x1 || w < x1 || v->lo > full) return -1;
            full = v->hi;
            if (full >= y1) return 1;
            break;
        }
        if (point) break;
    }
    return full > y0 ? -1 : 0;
}

// Integral mean of q(t) = frac(t) (1-frac(t))/2 on the segment a..b.
// Within one period use the division-free polynomial. Split explicitly
// at a nearby seam so a short segment does not subtract large primitives.
static inline double quadratic(double u, double v) { return .25 * (u + v) - (u * u + u * v + v * v) / 6; }

static inline double wave(double a, double b)
{
    double x = floor(a), y = floor(b);
    double u = a - x, v = b - y;
    if (x == y) return quadratic(u, v);
    if (x > y) {
        double t = u;
        u = v;
        v = t;
    }
    return ((1 - u) * quadratic(u, 1) + v * quadratic(0, v) + (fabs(y - x) - 1) / 12) / fabs(b - a);
}

bool periodic_layout(Arena *arena, Box cell, double dx, double dy, CellPaint *layers, int count, const CellClip *clips,
                     int nclips, const int *clip_ids, CellPiece **pieces, int *length, int limit, bool stacks)
{
    // The sweep coalesces equal colours. For an opaque cell we can give
    // each paint a unique label instead, preserving child identities.
    if (stacks && count > 16) return false;
    for (int i = 0; i < count; ++i) {
        if ((!stacks && layers[i].alpha != 1) || layers[i].mode != NORMAL) return false;
        layers[i].color = (Color){i, 0, 0};
    }
    Arena scratch = {0};
    Slab *bands;
    int rows, total;
    bool ok = partition_core(&scratch, &bands, &rows, &total, cell, dx, dy, layers, count, clips, nclips, clip_ids,
                             false, limit, stacks ? STACK_PATHS : PAINT_LAYERS);
    CellPiece *v = ok ? take(arena, (size_t)total, sizeof *v) : NULL;
    if (!v) {
        reset(&scratch);
        return false;
    }
    int n = 0;
    double area = 0;
    for (int j = 0; j < rows; ++j) {
        const Slab *b = bands + j;
        for (int i = 0; i < b->count; ++i) {
            const Strip *s = b->strips + i;
            area += .5 * (b->hi - b->lo) * (s->r0 - s->l0 + s->r1 - s->l1);
            // Join vertical continuations even where a different paint
            // changed elsewhere in the same band.
            int k = n;
            while (k && n - k < 32) {
                CellPiece *p = v + --k;
                if (p->paint != (int)s->r || p->hi != b->lo || p->l0 != s->l0 || p->l1 != s->l0 || s->l0 != s->l1 ||
                    p->r0 != s->r0 || p->r1 != s->r0 || s->r0 != s->r1)
                    continue;
                p->hi = b->hi;
                goto merged;
            }
            v[n++] = (CellPiece){b->lo, b->hi, s->l0, s->l1, s->r0, s->r1, (int)s->r};
merged:;
        }
    }
    reset(&scratch);
    *pieces = v;
    *length = n;
    return fabs(area - 1) < 1e-10;
}

// Sum the same periodic primitive as section(), with one accumulator per
// paint. Internal cuts then cancel even for rotated, non-integral repeats.
static void weight_edge(Point a, Point b, const CellPiece *v, int n, double *out)
{
    if (a.y == b.y) return;
    double sign = 1;
    if (a.y > b.y) {
        Point p = a;
        a = b;
        b = p;
        sign = -1;
    }
    double slope = (b.x - a.x) / (b.y - a.y);
    for (double tile = floor(a.y); tile < b.y; tile += 1) {
        double lo = a.y - tile, hi = b.y - tile;
        for (int i = 0; i < n; ++i) {
            const CellPiece *s = v + i;
            if (s->lo >= hi || s->hi <= lo) continue;
            double y = fmax(lo, s->lo), z = fmin(hi, s->hi);
            double x0 = a.x + (y - lo) * slope, x1 = a.x + (z - lo) * slope;
            double u = (y - s->lo) / (s->hi - s->lo), w = (z - s->lo) / (s->hi - s->lo);
            double l0 = lerp(s->l0, s->l1, u), l1 = lerp(s->l0, s->l1, w);
            double r0 = lerp(s->r0, s->r1, u), r1 = lerp(s->r0, s->r1, w);
            double x = ((2 * x0 + x1) * (r0 - l0) + (x0 + 2 * x1) * (r1 - l1)) / 6;
            out[s->paint] += sign * (z - y) * (x + wave(x0 - l0, x1 - l1) - wave(x0 - r0, x1 - r1));
        }
    }
}

bool periodic_weights(const CellPiece *parent, int np, int id, Matrix m, const CellPiece *child, int nc,
                      double *weights)
{
    if (!(fabs(m.a) + fabs(m.b) + fabs(m.c) + fabs(m.d) < 256 && fabs(m.e) < 1e8 && fabs(m.f) < 1e8)) return false;
    m.e -= floor(m.e);
    m.f -= floor(m.f);
    for (int i = 0; i < np; ++i) {
        const CellPiece *s = parent + i;
        if (s->paint != id) continue;
        Point a = map(m, s->l0, s->lo), b = map(m, s->r0, s->lo);
        Point c = map(m, s->r1, s->hi), d = map(m, s->l1, s->hi);
        weight_edge(a, b, child, nc, weights);
        weight_edge(b, c, child, nc, weights);
        weight_edge(c, d, child, nc, weights);
        weight_edge(d, a, child, nc, weights);
    }
    return true;
}

// Green's theorem. For an x-periodic strip l(y)..r(y), a horizontal
// primitive of its indicator is
//   x (r-l) + q(x-l) - q(x-r).
// All three arguments are affine along a footprint edge in a slab.
// The edge integral is exact even across millions of narrow repeats.
static inline void section(InkSum *s, const Slab *band, double y0, double y1, double x0, double x1, double scale)
{
    double a = (y0 - band->lo) / (band->hi - band->lo);
    double b = (y1 - band->lo) / (band->hi - band->lo);
    double u = (2 * x0 + x1) / 6, v = (x0 + 2 * x1) / 6;
    for (int i = 0; i < band->count; ++i) {
        const Strip *t = band->strips + i;
        double l0 = lerp(t->l0, t->l1, a), l1 = lerp(t->l0, t->l1, b);
        double r0 = lerp(t->r0, t->r1, a), r1 = lerp(t->r0, t->r1, b);
        double w = (u * (r0 - l0) + v * (r1 - l1) + wave(x0 - l0, x1 - l1) - wave(x0 - r0, x1 - r1)) * scale;
        s->a += w * t->a;
        s->r += w * t->r;
        s->g += w * t->g;
        s->b += w * t->b;
    }
}

static inline void edge_slabs(InkSum *s, const Slab *slabs, int count, Point a, Point b)
{
    if (a.y == b.y) return;
    double sign = 1;
    if (a.y > b.y) {
        Point p = a;
        a = b;
        b = p;
        sign = -1;
    }
    double dv = b.y - a.y;
    for (double tile = floor(a.y); tile < b.y; tile += 1) {
        double lo = a.y - tile, hi = b.y - tile;
        int i = 0;
#ifndef EMIPDF_NO_TILE_INDEX
        int stop = count;
        while (i < stop) {
            int m = (i + stop) / 2;
            if (slabs[m].hi <= lo) i = m + 1;
            else stop = m;
        }
#endif
        for (; i < count && slabs[i].lo < hi; ++i) {
            const Slab *band = slabs + i;
            double y = max_coord(lo, band->lo), z = min_coord(hi, band->hi);
            if (z <= y) continue;
            double x0 = lerp(a.x, b.x, (y - lo) / dv), x1 = lerp(a.x, b.x, (z - lo) / dv);
            section(s, band, y, z, x0, x1, sign * (z - y));
        }
    }
}

// The mean of a primitive of a periodic band on a segment shorter
// than a period. Between two ramps it is constant. A segment exiting
// or entering a ramp adds just a triangle at each end.
static inline double band_primitive(const Band *b, double a, double c)
{
    double l = b->center - b->width, w = 2 * b->width;
    double x = min_coord(a, c) - l, y = max_coord(a, c) - l;
    double k = floor(x);
    x -= k;
    y -= k;
    if (y <= w) return k * w + .5 * (x + y);
    double base = (k + 1) * w;
    if (x >= w && y <= 1) return base;
    double u = max_coord(0, w - x), v = max_coord(0, y - 1), z = max_coord(0, v - w);
    return base + .5 * (v * v - z * z - u * u) / (y - x);
}

static inline double band_edge(const Grid *g, Point a, Point b)
{
    if (!g->x.width) return (a.x - b.x) * band_primitive(&g->y, a.y, b.y);
    if (!g->y.width) return (b.y - a.y) * band_primitive(&g->x, a.x, b.x);
    if (a.y == b.y) return 0;
    double scale = 1;
    if (a.y > b.y) {
        Point v = a;
        a = b;
        b = v;
        scale = -1;
    }
    double h = b.y - a.y;
    double s = h * band_primitive(&g->x, a.x, b.x);
    // The full-width band supplies exactly the complement of the
    // vertical stripe over the part of the edge inside that band.
    double lo = g->y.center - g->y.width, hi = g->y.center + g->y.width;
    for (double i = floor(a.y); i < b.y; i += 1) {
        double top = max_coord(a.y, i + lo), bottom = min_coord(b.y, i + hi);
        if (top >= bottom) continue;
        double x = lerp(a.x, b.x, (top - a.y) / h), y = lerp(a.x, b.x, (bottom - a.y) / h);
        s += (bottom - top) * (.5 * (x + y) - band_primitive(&g->x, x, y));
    }
    return scale * s;
}

static inline void edge(InkSum *s, const Grid *g, Point a, Point b)
{
    if (g->stripe) {
        double v = band_edge(g, a, b);
        const Strip *t = g->stripe;
        s->a += v * t->a;
        s->r += v * t->r;
        s->g += v * t->g;
        s->b += v * t->b;
        return;
    }
    edge_slabs(s, g->slabs, g->count, a, b);
}

PeriodicCell *periodic_build(Arena *arena, Box cell, double dx, double dy, const CellPaint *layers, int count,
                             const CellClip *clips, int nclips, const int *clip_ids, bool swap, int space)
{
    if (!nonempty(cell) || count < 0 || !(dx > 0 && dy > 0)) return NULL;
    PeriodicCell *pc = take(arena, 1, sizeof *pc);
    if (!pc) return NULL;
    *pc = (PeriodicCell){.x0 = cell.x0, .y0 = cell.y0, .dx = dx, .dy = dy, .swap = swap};
    if (!partition_core(arena, &pc->slabs, &pc->count, &pc->strips, cell, dx, dy, layers, count, clips, nclips,
                        clip_ids, swap, space, PAINT_LAYERS))
        return NULL;
    double mr = 0, mg = 0, mb = 0, ma = 0;
    for (int j = 0; j < pc->count; ++j) {
        const Slab *s = pc->slabs + j;
        double h = 0.5 * (s->hi - s->lo);
        for (int i = 0; i < s->count; ++i) {
            const Strip *t = s->strips + i;
            double w = h * ((t->r0 - t->l0) + (t->r1 - t->l1));
            mr += w * t->r;
            mg += w * t->g;
            mb += w * t->b;
            ma += w * t->a;
        }
    }
    pc->mean_r = mr;
    pc->mean_g = mg;
    pc->mean_b = mb;
    pc->mean_a = ma;
    return pc;
}

void periodic_mean(const PeriodicCell *pc, double *r, double *g, double *b, double *a)
{
    *r = pc->mean_r;
    *g = pc->mean_g;
    *b = pc->mean_b;
    *a = pc->mean_a;
}

bool periodic_sample(const PeriodicCell *pc, double u, double v, double ba, double bb, double bc, double bd, double *r,
                     double *g, double *b, double *a)
{
    if (!pc->strips) {
        *r = *g = *b = *a = 0;
        return true;
    }
    double u0 = (u - pc->x0) / pc->dx, v0 = (v - pc->y0) / pc->dy;
    double a1 = ba / pc->dx, b1 = bb / pc->dy;
    double a2 = bc / pc->dx, b2 = bd / pc->dy;
    if (pc->swap) {
        double t;
        t = u0;
        u0 = v0;
        v0 = t;
        t = a1;
        a1 = b1;
        b1 = t;
        t = a2;
        a2 = b2;
        b2 = t;
    }
    double det = 4.0 * (a1 * b2 - b1 * a2);
    if (!(fabs(det) > 1e-18 && isfinite(det))) return false;
    double yspan = 2.0 * (fabs(b1) + fabs(b2));
    double xspan = 2.0 * (fabs(a1) + fabs(a2));
    if (!(yspan < 64.0 && xspan < 1e12 && fabs(u0) < 1e12 && fabs(v0) < 1e12)) return false;
    Point p0 = {u0 - a1 - a2, v0 - b1 - b2};
    p0.x -= floor(p0.x);
    p0.y -= floor(p0.y);
    Point p1 = {p0.x + 2.0 * a1, p0.y + 2.0 * b1};
    Point p2 = {p1.x + 2.0 * a2, p1.y + 2.0 * b2};
    Point p3 = {p0.x + 2.0 * a2, p0.y + 2.0 * b2};
    InkSum s = {0};
    edge_slabs(&s, pc->slabs, pc->count, p0, p1);
    edge_slabs(&s, pc->slabs, pc->count, p1, p2);
    edge_slabs(&s, pc->slabs, pc->count, p2, p3);
    edge_slabs(&s, pc->slabs, pc->count, p3, p0);
    double inv = 1.0 / det;
    *r = fmin(1.0, fmax(0.0, s.r * inv));
    *g = fmin(1.0, fmax(0.0, s.g * inv));
    *b = fmin(1.0, fmax(0.0, s.b * inv));
    *a = fmin(1.0, fmax(0.0, s.a * inv));
    return true;
}

void periodic_point(const PeriodicCell *pc, double u, double v, double *r, double *g, double *b, double *a)
{
    *r = *g = *b = *a = 0;
    if (!pc->strips) return;
    double x = (u - pc->x0) / pc->dx;
    double y = (v - pc->y0) / pc->dy;
    x -= floor(x);
    y -= floor(y);
    if (pc->swap) {
        double t = x;
        x = y;
        y = t;
    }
    int lo = 0, hi = pc->count;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (pc->slabs[mid].hi <= y) lo = mid + 1;
        else hi = mid;
    }
    if (lo >= pc->count) return;
    const Slab *band = pc->slabs + lo;
    if (y < band->lo) return;
    double t = (y - band->lo) / (band->hi - band->lo);
    int slo = 0, shi = band->count;
    while (slo < shi) {
        int mid = (slo + shi) >> 1;
        const Strip *st = band->strips + mid;
        double xr = st->r0 + (st->r1 - st->r0) * t;
        if (xr <= x) slo = mid + 1;
        else shi = mid;
    }
    if (slo >= band->count) return;
    const Strip *st = band->strips + slo;
    double xl = st->l0 + (st->l1 - st->l0) * t;
    if (x >= xl) {
        *r = st->r;
        *g = st->g;
        *b = st->b;
        *a = st->a;
    }
}

typedef struct {
    const PeriodicCell *pc;
    PeriodicTable *pt;
    double ba, bb, bc, bd;
} TableJob;

static bool table_row(void *ctx, int j, int slot)
{
    (void)slot;
    TableJob *tj = ctx;
    const PeriodicCell *pc = tj->pc;
    PeriodicTable *pt = tj->pt;
    int n = pt->n;
    double inv_n = 1.0 / n;
    double v = pc->y0 + j * inv_n * pc->dy;
    float *dst = pt->rgba + (size_t)j * n * 4;
    for (int i = 0; i < n; ++i, dst += 4) {
        double u = pc->x0 + i * inv_n * pc->dx;
        double r, g, b, a;
        if (!periodic_sample(pc, u, v, tj->ba, tj->bb, tj->bc, tj->bd, &r, &g, &b, &a)) return false;
        dst[0] = (float)r;
        dst[1] = (float)g;
        dst[2] = (float)b;
        dst[3] = (float)a;
    }
    return true;
}

PeriodicTable *periodic_table_build(Pool *pool, Arena *arena, const PeriodicCell *pc, double ba, double bb, double bc,
                                    double bd)
{
    if (!pc || pc->strips < 4) return NULL;
    double a1 = ba / pc->dx, b1 = bb / pc->dy;
    double a2 = bc / pc->dx, b2 = bd / pc->dy;
    double L1 = 2.0 * hypot(a1, b1), L2 = 2.0 * hypot(a2, b2);
    double det = fabs(4.0 * (a1 * b2 - b1 * a2));
    if (!(L1 > 0 && L2 > 0 && det > 1e-18 && L1 < 64.0 && L2 < 64.0)) return NULL;
    double Lmin = fmin(det / L1, det / L2);
    if (Lmin < 0.35) return NULL;
    int n = Lmin >= 0.5 ? 32 : 48;
    PeriodicTable *pt = take(arena, 1, sizeof *pt);
    float *rgba = take(arena, (size_t)n * n * 4, sizeof *rgba);
    if (!pt || !rgba) return NULL;
    *pt = (PeriodicTable){
        .x0 = pc->x0, .y0 = pc->y0, .inv_dx = 1.0 / pc->dx, .inv_dy = 1.0 / pc->dy, .n = n, .rgba = rgba};
    TableJob tj = {.pc = pc, .pt = pt, .ba = ba, .bb = bb, .bc = bc, .bd = bd};
    return parallel(pool, n, table_row, &tj) ? pt : NULL;
}

void periodic_table_sample(const PeriodicTable *pt, double u, double v, double *r, double *g, double *b, double *a)
{
    double sx = (u - pt->x0) * pt->inv_dx;
    double sy = (v - pt->y0) * pt->inv_dy;
    sx -= floor(sx);
    sy -= floor(sy);
    int n = pt->n;
    double fx = sx * n, fy = sy * n;
    int i0 = (int)fx, j0 = (int)fy;
    if (i0 < 0 || i0 >= n) {
        i0 = 0;
        fx = 0;
    }
    if (j0 < 0 || j0 >= n) {
        j0 = 0;
        fy = 0;
    }
    int i1 = i0 + 1 == n ? 0 : i0 + 1;
    int j1 = j0 + 1 == n ? 0 : j0 + 1;
    double tx = fx - i0, ty = fy - j0;
    double w00 = (1.0 - tx) * (1.0 - ty);
    double w10 = tx * (1.0 - ty);
    double w01 = (1.0 - tx) * ty;
    double w11 = tx * ty;
    const float *p00 = pt->rgba + 4 * ((size_t)j0 * n + i0);
    const float *p10 = pt->rgba + 4 * ((size_t)j0 * n + i1);
    const float *p01 = pt->rgba + 4 * ((size_t)j1 * n + i0);
    const float *p11 = pt->rgba + 4 * ((size_t)j1 * n + i1);
    *r = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0];
    *g = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1];
    *b = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2];
    *a = w00 * p00[3] + w10 * p10[3] + w01 * p01[3] + w11 * p11[3];
}

// With nearly parallel lattice vectors, each pixel can cross billions
// of cells along both coordinate axes. Look for an integral phase
// s = k*u+l*v which remains resolved. Coprimality ensures each s-line
// visits the corresponding cell section exactly once per primitive
// lattice cycle. Integrating out the fast coordinate costs at most one
// incomplete cycle per device chord, bounded by sqrt(2)*cycle per pixel.
static bool projection(Matrix m, double det, Point *coeff, Point *slope)
{
    double best = 8;
    for (int k = 0; k <= 8; ++k)
        for (int l = k ? -8 : 1; l <= 8; ++l) {
            int a = k, b = abs(l);
            while (b) {
                int r = a % b;
                a = b;
                b = r;
            }
            if (a != 1) continue;
            Point d = {k * m.a + l * m.b, k * m.c + l * m.d};
            double length = hypot(d.x, d.y);
            if (length > 0 && length < best && length < fabs(det) / 65536) {
                best = length;
                *coeff = (Point){k, l};
                *slope = d;
            }
        }
    return best < 8;
}

// The projected density of the uniform area of a triangle is a tent
// with knots at the three projected vertices. These are its normalized
// first and second primitives, continuously extended across the knots.
static double primitive(const Tent *p, double x, bool second)
{
    if (x <= p->a) return 0;
    double mean = (p->a + p->b + p->c) / 3;
    if (x >= p->c) return second ? x - mean : 1;
    if (x < p->b) {
        double d = x - p->a;
        double q = d * d / ((p->b - p->a) * (p->c - p->a));
        return second ? q * d / 3 : q;
    }
    double d = p->c - x;
    double q = d * d / ((p->c - p->b) * (p->c - p->a));
    return second ? x - mean + q * d / 3 : 1 - q;
}

static double density(const Tent *p, double x, double u, double v)
{
    double sum = 0;
    for (double i = ceil(p->a - x - u - v); i < p->c - x; ++i) {
        double t = x + i;
        if (u < 1e-8) {
            t += (u + v) * .5;
            if (t < p->a || t >= p->c) continue;
            double f = t < p->b ? (t - p->a) / (p->b - p->a) : (p->c - t) / (p->c - p->b);
            sum += 2 * f / (p->c - p->a);
        } else if (v < 1e-7) {
            t += .5 * v;
            sum += (primitive(p, t + u, false) - primitive(p, t, false)) / u;
        } else {
            sum += ((primitive(p, t + u + v, true) - primitive(p, t + u, true)) -
                    (primitive(p, t + v, true) - primitive(p, t, true))) /
                   (u * v);
        }
    }
    return sum * p->mass;
}

static void integrate_projection(const Grid *g, Box box, InkSum *s)
{
    double dx = box.x1 - box.x0, dy = box.y1 - box.y0;
    double a = g->slope.x * dx, b = g->slope.y * dy;
    double x = g->offset + g->slope.x * box.x0 + g->slope.y * box.y0 + fmin(0, a) + fmin(0, b);
    x -= floor(x);
    double u = fmax(fabs(a), fabs(b)), v = fmin(fabs(a), fabs(b));
    for (int i = 0; i < g->tents; ++i) {
        const Tent *p = g->tent + i;
        double w = density(p, x, u, v) * dx * dy;
        s->a += w * p->ca;
        s->r += w * p->cr;
        s->g += w * p->cg;
        s->b += w * p->cb;
    }
}

static void triangle(Grid *g, double x, double y, double z, double mass, const Strip *st)
{
    if (!(mass > 0)) return;
    double a = fmin(x, fmin(y, z)), c = fmax(x, fmax(y, z));
    double b = fmax(fmin(x, y), fmin(z, fmax(x, y)));
    if (c > a) g->tent[g->tents++] = (Tent){a, b, c, mass, st->r, st->g, st->b, st->a};
}

static bool project_cells(Arena *arena, Grid *g, Point k)
{
    g->tent = take(arena, (size_t)(2 * g->strips + 1), sizeof *g->tent);
    if (!g->tent) return false;
    g->factor = 1;
    g->offset = k.x * g->m.e + k.y * g->m.f;
    if (!(fabs(g->offset) < 1e10)) return false;
    g->offset -= floor(g->offset);
    for (int j = 0; j < g->count; ++j) {
        Slab slab = g->slabs[j];
        double h = .5 * (slab.hi - slab.lo);
        for (int i = 0; i < slab.count; ++i) {
            Strip s = slab.strips[i];
            double a = k.x * s.l0 + k.y * slab.lo, b = k.x * s.r0 + k.y * slab.lo;
            double c = k.x * s.l1 + k.y * slab.hi, d = k.x * s.r1 + k.y * slab.hi;
            triangle(g, a, b, c, h * (s.r0 - s.l0), &s);
            triangle(g, d, c, b, h * (s.r1 - s.l1), &s);
        }
    }
    return true;
}

// Integrate an entirely visible rectangle. Subtraction of the integer
// phase before evaluating the primitives also protects tiny footprints.
static void area(const Grid *g, Box box, InkSum *s)
{
    if (g->tent) {
        integrate_projection(g, box, s);
        return;
    }
    Point a = map(g->m, box.x0, box.y0);
    a.x -= floor(a.x);
    a.y -= floor(a.y);
    double w = box.x1 - box.x0, h = box.y1 - box.y0;
    Point b = {a.x + g->m.a * w, a.y + g->m.b * w};
    Point d = {a.x + g->m.c * h, a.y + g->m.d * h};
    Point c = {b.x + (d.x - a.x), b.y + (d.y - a.y)};
    if (!g->stripe && g->count > 0) {
        double y0 = min_coord(min_coord(a.y, b.y), min_coord(c.y, d.y));
        double y1 = max_coord(max_coord(a.y, b.y), max_coord(c.y, d.y));
        if (y0 >= 0 && y1 <= 1) {
            int j = first_band(g->slabs, g->count, y0);
            if (j >= g->count || g->slabs[j].lo >= y1) return;
            const Slab *band = g->slabs + j;
            if (band->lo <= y0 && y1 <= band->hi) {
                double x0 = min_coord(min_coord(a.x, b.x), min_coord(c.x, d.x));
                double x1 = max_coord(max_coord(a.x, b.x), max_coord(c.x, d.x));
                if (x0 >= 0 && x1 <= 1) {
                    double t0 = (y0 - band->lo) / (band->hi - band->lo);
                    double t1 = (y1 - band->lo) / (band->hi - band->lo);
                    bool hit = false;
                    for (int i = 0; i < band->count; ++i) {
                        const Strip *st = band->strips + i;
                        double l = min_coord(lerp(st->l0, st->l1, t0), lerp(st->l0, st->l1, t1));
                        double r = max_coord(lerp(st->r0, st->r1, t0), lerp(st->r0, st->r1, t1));
                        if (r <= x0) continue;
                        if (l >= x1) break;
                        hit = true;
                        break;
                    }
                    if (!hit) return;
                }
            }
        }
    }
    edge(s, g, a, b);
    edge(s, g, b, c);
    edge(s, g, c, d);
    edge(s, g, d, a);
}

static int cut_x(Point *out, const Point *in, int n, double x, int sign)
{
    Point a = in[n - 1];
    double d = sign * (a.x - x);
    int m = 0;
    for (int i = 0; i < n; ++i) {
        Point b = in[i];
        double e = sign * (b.x - x);
        if ((d < 0 && e > 0) || (d > 0 && e < 0)) out[m++] = (Point){x, lerp(a.y, b.y, d / (d - e))};
        if (e >= 0) out[m++] = b;
        a = b;
        d = e;
    }
    return m;
}

// The same Green integral used inside the shape applies to any clipped
// polygon. The outline sweep resolved winding and intersections once.
// Its slab coordinates are relative to the upper left of the page clip.
static void clipped(const Grid *g, Box box, InkSum *s)
{
    const Column *c = g->stencil ? column_at(g->stencil, box.x0) : NULL;
    const Slab *outline = c ? c->slabs : g->outline;
    int count = c ? c->count : g->bands;
    double left = c ? c->x0 : g->clip.x0;
    double x0 = box.x0 - left, x1 = box.x1 - left;
    double y0 = box.y0 - g->clip.y0, y1 = box.y1 - g->clip.y0;
    Matrix m = g->m;
    Point origin = map(m, box.x0, box.y0);
    m.e = origin.x - floor(origin.x);
    m.f = origin.y - floor(origin.y);
    int j = first_band(outline, count, y0);
    double full_lo = 0, full_hi = 0;
    const Grid *full = g;
    for (; j < count && outline[j].lo < y1; ++j) {
        const Slab *band = outline + j;
        double top = max_coord(band->lo, y0), bottom = min_coord(band->hi, y1);
        double a = (top - band->lo) / (band->hi - band->lo);
        double b = (bottom - band->lo) / (band->hi - band->lo);
        int i = 0, end = band->count;
        while (i < end) {
            int mid = (i + end) / 2;
            const Strip *t = band->strips + mid;
            if (t->r0 <= x0 && t->r1 <= x0) i = mid + 1;
            else end = mid;
        }
        for (; i < band->count; ++i) {
            const Strip *t = band->strips + i;
            if (t->l0 >= x1 && t->l1 >= x1) break;
            const Grid *ink = g->ink ? g->ink + (int)t->r - 1 : g;
            Point q[12] = {{lerp(t->l0, t->l1, a), top},
                           {lerp(t->r0, t->r1, a), top},
                           {lerp(t->r0, t->r1, b), bottom},
                           {lerp(t->l0, t->l1, b), bottom}};
            // An event elsewhere in a dense outline can split a fully
            // covered pixel into hundreds of bands. The intervening
            // horizontal edges cancel. Integrate the whole rectangle once.
            if (q[0].x <= x0 && q[3].x <= x0 && q[1].x >= x1 && q[2].x >= x1) {
                if (top != full_hi || full != ink) {
                    if (full_hi > full_lo)
                        area(full, (Box){box.x0, g->clip.y0 + full_lo, box.x1, g->clip.y0 + full_hi}, s);
                    full_lo = top;
                    full = ink;
                }
                full_hi = bottom;
                break;
            }
            Point p[8];
            int n = cut_x(p, q, 4, x0, 1);
            if (n < 3) continue;
            n = cut_x(q, p, n, x1, -1);
            if (n < 3) continue;
            Point u = map(m, q[n - 1].x - x0, q[n - 1].y - y0);
            for (int k = 0; k < n; ++k) {
                Point v = map(m, q[k].x - x0, q[k].y - y0);
                edge(s, ink, u, v);
                u = v;
            }
        }
    }
    if (full_hi > full_lo) area(full, (Box){box.x0, g->clip.y0 + full_lo, box.x1, g->clip.y0 + full_hi}, s);
}

#ifndef EMIPDF_NO_TILE_CACHE
int periodic_cycle(Matrix m, double u, double v, int extent)
{
    double det = fabs(determinant(m));
    for (int p = 1; p < extent && p <= 512; ++p) {
        double a = u * p - round(u * p), b = v * p - round(v * p);
        double residual = fabs(m.d * a - m.c * b) + fabs(m.a * b - m.b * a);
        if (residual * extent <= 1e-8 * p * det) return p;
    }
    return extent;
}

static bool phase_row(void *data, int j, int slot)
{
    (void)slot;
    Grid *g = data;
    int x0 = (int)floor(g->clip.x0), y = j + (int)floor(g->clip.y0);
    for (int i = 0; i < g->nx; ++i) {
        int x = i + x0;
        InkSum s = {0};
        area(g, (Box){x, y, x + 1, y + 1}, &s);
        g->period[(size_t)j * g->nx + i] = s;
    }
    return true;
}
#endif

static void fragments(const Grid *g, Box box, int depth, InkSum *s)
{
    double x = .5 * (box.x0 + box.x1), y = .5 * (box.y0 + box.y1);
    for (int i = 0; i < 4; ++i) {
        Box b = {i & 1 ? x : box.x0, i & 2 ? y : box.y0, i & 1 ? box.x1 : x, i & 2 ? box.y1 : y};
        int state = g->mask.test(g->mask.context, b, depth == 1);
        if (state > 0) area(g, b, s);
        else if (state < 0 && depth > 1) fragments(g, b, depth - 1, s);
    }
}

static inline Box pixel_box(Box clip, int x, int y)
{ return (Box){max_coord(clip.x0, x), max_coord(clip.y0, y), min_coord(clip.x1, x + 1.), min_coord(clip.y1, y + 1.)}; }

static Byte bin_color_id(Grid *g, const Strip *t)
{
    double sr = t->r, sg = t->g, sb = t->b, sa = t->a;
    if (g->mask.tint) {
        sr = sa * g->mask.tint->r;
        sg = sa * g->mask.tint->g;
        sb = sa * g->mask.tint->b;
    }
    double oa = g->outer_alpha;
    sr *= oa;
    sg *= oa;
    sb *= oa;
    sa *= oa;
    for (int i = 1; i <= g->nbin_colors; ++i) {
        const BinColor *c = g->bin_colors + i;
        if (c->r == sr && c->g == sg && c->b == sb && c->a == sa) return (Byte)i;
    }
    if (g->nbin_colors >= BIN_MIXED_ID - 1) return BIN_MIXED_ID;
    int id = ++g->nbin_colors;
    g->bin_colors[id] = (BinColor){sr, sg, sb, sa, {channel(sr), channel(sg), channel(sb)}, sa >= 1.0 - 1e-9};
    return (Byte)id;
}

static void build_bins(Arena *arena, Grid *g, double interior)
{
    if (g->ink || g->period || g->stripe || g->tent || g->mask.phases || g->strips < 2 || interior < 65536) return;
    double rx = 0.5 * (fabs(g->m.a) + fabs(g->m.c)) + 1e-9;
    double ry = 0.5 * (fabs(g->m.b) + fabs(g->m.d)) + 1e-9;
    if (!(rx < 0.25 && ry < 0.25)) return;
    const int N = GRID_BINS;
    const double invN = 1.0 / GRID_BINS;
    Byte *bins = take(arena, (size_t)N * N, sizeof *bins);
    BinColor *colors = take(arena, BIN_MIXED_ID, sizeof *colors);
    if (!bins || !colors) return;
    memset(bins, BIN_EMPTY, (size_t)N * N);
    g->bin_colors = colors;
    g->nbin_colors = 0;
    // Pass 1: mark every bin whose expanded footprint intersects any strip.
    for (int j = 0; j < g->count; ++j) {
        const Slab *s = g->slabs + j;
        int by0 = (int)floor((s->lo - ry) * N);
        int by1 = (int)ceil((s->hi + ry) * N) - 1;
        if (by1 < by0) continue;
        if (by1 - by0 + 1 >= N) {
            by0 = 0;
            by1 = N - 1;
        }
        for (int i = 0; i < s->count; ++i) {
            const Strip *t = s->strips + i;
            double xmin = min_coord(t->l0, t->l1), xmax = max_coord(t->r0, t->r1);
            int bx0 = (int)floor((xmin - rx) * N);
            int bx1 = (int)ceil((xmax + rx) * N) - 1;
            if (bx1 < bx0) continue;
            if (bx1 - bx0 + 1 >= N) {
                bx0 = 0;
                bx1 = N - 1;
            }
            for (int yy = by0; yy <= by1; ++yy) {
                int by = ((yy % N) + N) % N;
                Byte *row_b = bins + by * N;
                for (int xx = bx0; xx <= bx1; ++xx) {
                    int bx = ((xx % N) + N) % N;
                    row_b[bx] = BIN_MIXED_ID;
                }
            }
        }
    }
    // Pass 2: mark bins strictly interior to a single strip as solid.
    for (int j = 0; j < g->count; ++j) {
        const Slab *s = g->slabs + j;
        bool ywrap = g->count == 1 && s->lo <= 0 && s->hi >= 1;
        double y_in_lo = ywrap ? 0.0 : fmax(0.0, s->lo) + ry + 1e-9;
        double y_in_hi = ywrap ? 1.0 : fmin(1.0, s->hi) - ry - 1e-9;
        int by0 = ywrap ? 0 : (int)ceil(y_in_lo * N);
        int by1 = ywrap ? N - 1 : (int)floor(y_in_hi * N) - 1;
        if (by0 < 0) by0 = 0;
        if (by1 >= N) by1 = N - 1;
        if (by0 > by1) continue;
        double inv_h = 1.0 / (s->hi - s->lo);
        for (int by = by0; by <= by1; ++by) {
            double ylo = ywrap ? 0.0 : by * invN - ry;
            double yhi = ywrap ? 1.0 : (by + 1) * invN + ry;
            double a = (ylo - s->lo) * inv_h, b = (yhi - s->lo) * inv_h;
            Byte *row_b = bins + by * N;
            for (int i = 0; i < s->count; ++i) {
                const Strip *t = s->strips + i;
                double l = max_coord(lerp(t->l0, t->l1, a), lerp(t->l0, t->l1, b));
                double r = min_coord(lerp(t->r0, t->r1, a), lerp(t->r0, t->r1, b));
                bool xwrap = t->l0 <= 0 && t->l1 <= 0 && t->r0 >= 1 && t->r1 >= 1;
                double x_in_lo = xwrap ? 0.0 : fmax(0.0, l) + rx + 1e-9;
                double x_in_hi = xwrap ? 1.0 : fmin(1.0, r) - rx - 1e-9;
                int bx0 = xwrap ? 0 : (int)ceil(x_in_lo * N);
                int bx1 = xwrap ? N - 1 : (int)floor(x_in_hi * N) - 1;
                if (bx0 < 0) bx0 = 0;
                if (bx1 >= N) bx1 = N - 1;
                if (bx0 > bx1) continue;
                Byte cid = bin_color_id(g, t);
                for (int bx = bx0; bx <= bx1; ++bx) row_b[bx] = cid;
            }
        }
    }
    int fast = 0;
    for (int k = 0; k < N * N; ++k)
        if (bins[k] != BIN_MIXED_ID) ++fast;
    if (fast) g->bins = bins;
}

static inline Byte bin_lookup(const Grid *g, double cx, double cy)
{
    double u = cx - floor(cx), v = cy - floor(cy);
    int bx = (int)(u * GRID_BINS), by = (int)(v * GRID_BINS);
    if ((unsigned)bx >= GRID_BINS) bx = 0;
    if ((unsigned)by >= GRID_BINS) by = 0;
    return g->bins[by * GRID_BINS + bx];
}

static inline void paint_bin(const Grid *g, int x, int y, Byte cid)
{
    const BinColor *c = g->bin_colors + cid;
    if (g->mask.layer) {
        g->mask.layer[(size_t)y * g->im->w + x] = (BlendPixel){(float)c->r, (float)c->g, (float)c->b, (float)c->a};
        return;
    }
    Byte *q = g->im->data + 3 * ((size_t)y * g->im->w + x);
    if (c->opaque) {
        q[0] = c->rgb[0];
        q[1] = c->rgb[1];
        q[2] = c->rgb[2];
        return;
    }
    double k = (1 - c->a) / 255;
    q[0] = channel(k * q[0] + c->r);
    q[1] = channel(k * q[1] + c->g);
    q[2] = channel(k * q[2] + c->b);
}

static void pixel(const Grid *g, int x, int y, const InkSum *prefix, double weight, int state)
{
    Box box = pixel_box(g->clip, x, y);
    if (!state)
        state = g->stencil     ? periodic_coverage(g->stencil, box)
                : g->mask.test ? g->mask.test(g->mask.context, box, false)
                               : 1;
    if (!state) return;
    InkSum s = {0};
    if (state < 0) {
        if (g->outline || g->stencil) clipped(g, box, &s);
        else fragments(g, box, g->mask.depth, &s);
        weight = g->factor;
    } else if (g->ink && state > 1) {
        area(g->ink + state - 1, box, &s);
        weight = g->factor;
    } else if (prefix) s = *prefix;
    else if (g->period && box.x0 == x && box.x1 == x + 1 && box.y0 == y && box.y1 == y + 1) {
        int i = (x - (int)floor(g->clip.x0)) % g->nx;
        int j = (y - (int)floor(g->clip.y0)) % g->ny;
        s = g->period[(size_t)j * g->nx + i];
    } else if (g->mask.phases && box.x0 == x && box.x1 == x + 1 && box.y0 == y && box.y1 == y + 1) {
        g->mask.span(g->mask.phases, y, x, x + 1);
        return;
    } else if (g->bins && box.x0 == x && box.x1 == x + 1 && box.y0 == y && box.y1 == y + 1) {
        Point c = map(g->m, x + .5, y + .5);
        Byte cid = bin_lookup(g, c.x, c.y);
        if (cid == BIN_EMPTY) return;
        if (cid != BIN_MIXED_ID) {
            paint_bin(g, x, y, cid);
            return;
        }
        area(g, box, &s);
    } else area(g, box, &s);
    if (s.a == 0 && s.r == 0 && s.g == 0 && s.b == 0 && !g->mask.layer) return;
    if (g->mask.tint) {
        s.r = s.a * g->mask.tint->r;
        s.g = s.a * g->mask.tint->g;
        s.b = s.a * g->mask.tint->b;
    }
    weight *= g->outer_alpha;
    if (g->mask.layer) {
        g->mask.layer[(size_t)y * g->im->w + x] = (BlendPixel){s.r * weight, s.g * weight, s.b * weight, s.a * weight};
        return;
    }
    Byte *q = g->im->data + 3 * ((size_t)y * g->im->w + x);
    double k = (1 - s.a * weight) / 255;
    q[0] = channel(k * q[0] + s.r * weight);
    q[1] = channel(k * q[1] + s.g * weight);
    q[2] = channel(k * q[2] + s.b * weight);
}

// In one dimension the projection of a pixel is the sum of two
// uniforms. Its cumulative integral is quadratic, linear, quadratic.
// Detect a band, or the union of perpendicular bands, in the *visible*
// strips after winding, clipping and compositing have all been resolved.
static Band band(double l, double r, double a, double b)
{
    double u = fmax(fabs(a), fabs(b)), v = fmin(fabs(a), fabs(b));
    if (v < 1e-15 * u) v = 0;
    return (Band){.center = .5 * (l + r),
                  .width = .5 * (r - l),
                  .u = u,
                  .v = v,
                  .radius = .5 * (u + v),
                  .scale = 1 / u,
                  .curve = v > 0 ? .5 / u / v : 0};
}

static void find_bands(Grid *g)
{
    Matrix m = g->m;
    if (g->ink || !g->count || g->count > 3 || fabs(m.a) + fabs(m.c) > 1 || fabs(m.b) + fabs(m.d) > 1 ||
        fabs(m.e) + fabs(m.f) > 1e8)
        return;
    const Strip *ink = NULL;
    double l = 0, r = 0, t = 0, b = 0;
    for (int j = 0; j < g->count; ++j) {
        const Slab *s = g->slabs + j;
        if (s->count != 1 || (j && s[-1].hi != s->lo)) return;
        const Strip *v = s->strips;
        if (!(v->a > 0) || v->l0 != v->l1 || v->r0 != v->r1 || v->l0 < 0 || v->r0 > 1 ||
            (ink && (ink->r != v->r || ink->g != v->g || ink->b != v->b || ink->a != v->a)))
            return;
        if (v->l0 == 0 && v->r0 == 1) {
            if (t != b) return;
            t = s->lo;
            b = s->hi;
        } else {
            if (l != r && (l != v->l0 || r != v->r0)) return;
            l = v->l0;
            r = v->r0;
        }
        ink = v;
    }
    if (l != r && (g->slabs[0].lo != 0 || g->slabs[g->count - 1].hi != 1)) return;
    if (l != r) g->x = band(l, r, m.a, m.c);
    if (t != b) g->y = band(t, b, m.b, m.d);
    g->stripe = ink;
}

static inline double band_cdf(const Band *b, double x)
{
    if (x <= 0) return 0;
    if (x < b->v) return x * x * b->curve;
    if (x <= b->u) return (x - .5 * b->v) * b->scale;
    x = b->u + b->v - x;
    return x > 0 ? 1 - x * x * b->curve : 1;
}

static inline double band_fraction(const Band *b, double phase)
{
    if (!b->width) return 0;
    double d = phase - b->center;
    d = fabs(d - floor(d + .5));
    double r = b->radius + b->width;
    if (d >= r) return 0;
    if (d <= b->width - b->radius) return 1;
    double a = band_cdf(b, r - d) - band_cdf(b, b->radius - b->width - d);
    // A footprint can also reach the neighbouring copy.
    if (d + r > 1) a += band_cdf(b, r + d - 1);
    return a;
}

static inline void band_pixel(const Grid *g, int x, int y, bool partial)
{
    Point p = map(g->m, x + .5, y + .5);
    double u = band_fraction(&g->x, p.x), v = band_fraction(&g->y, p.y);
    if (!u && !v) return;
    const Strip *t = g->stripe;
    double a;
    if (!partial && (!u || !v)) a = u + v;
    else if (!partial && (u == 1 || v == 1)) a = 1;
    else {
        // The coverage of two crossing bands or an outline and a
        // band is correlated. Integrate their intersection exactly.
        InkSum s = {0};
        Box box = pixel_box(g->clip, x, y);
        if (partial && g->outline) clipped(g, box, &s);
        else area(g, box, &s);
        a = s.a * g->factor / t->a;
    }
    a *= g->outer_alpha;
    Strip dyed;
    if (g->mask.tint) {
        dyed =
            (Strip){.a = t->a, .r = t->a * g->mask.tint->r, .g = t->a * g->mask.tint->g, .b = t->a * g->mask.tint->b};
        t = &dyed;
    }
    if (g->mask.layer) {
        g->mask.layer[(size_t)y * g->im->w + x] = (BlendPixel){a * t->r, a * t->g, a * t->b, a * t->a};
        return;
    }
    Byte *q = g->im->data + 3 * ((size_t)y * g->im->w + x);
    double k = (1 - a * t->a) / 255;
    q[0] = channel(k * q[0] + a * t->r);
    q[1] = channel(k * q[1] + a * t->g);
    q[2] = channel(k * q[2] + a * t->b);
}

static void paint_span(const Grid *g, int y, double l, double r, double a, double b, bool full, int *done_x)
{
    l = max_coord(l, g->clip.x0);
    r = min_coord(r, g->clip.x1);
    if (!(l < r)) return;
    int x = (int)floor(l), end = (int)ceil(r);
    if (done_x && x < *done_x) x = *done_x;
    if (x >= end) return;
    if (!full) a = end;
    if (g->stripe) {
        for (; x < end && x < a; ++x) band_pixel(g, x, y, true);
        for (; x < end && x + 1 <= b; ++x) band_pixel(g, x, y, false);
        for (; x < end; ++x) band_pixel(g, x, y, true);
    } else {
        int edge_state = g->outline ? -1 : 1;
        for (; x < end && x < a; ++x) pixel(g, x, y, NULL, g->factor, edge_state);
        int stop = (int)floor(min_coord(b, end));
        if (x < stop && g->mask.phases && !g->period) {
            g->mask.span(g->mask.phases, y, x, stop);
            x = stop;
        } else if (x < stop && g->bins && !g->period && !g->mask.layer) {
            double bx0 = g->m.a * (x + .5) + g->m.c * (y + .5) + g->m.e;
            double by0 = g->m.b * (x + .5) + g->m.d * (y + .5) + g->m.f;
            double ma = g->m.a, mb = g->m.b;
            for (int k = 0; x < stop; ++x, ++k) {
                Byte cid = bin_lookup(g, bx0 + k * ma, by0 + k * mb);
                if (cid == BIN_EMPTY) continue;
                if (cid != BIN_MIXED_ID) paint_bin(g, x, y, cid);
                else pixel(g, x, y, NULL, g->factor, 1);
            }
        }
        for (; x < stop; ++x) pixel(g, x, y, NULL, g->factor, 1);
        for (; x < end; ++x) pixel(g, x, y, NULL, g->factor, edge_state);
    }
    if (done_x && end > *done_x) *done_x = end;
}

// Between two successive events the left and right limits of a
// trapezoid are linear. Their endpoints bound a run of whole pixels.
static bool span_row(const Grid *g, int y)
{
    if (g->stencil || g->ink || g->tent) return false;
    double top = max_coord(0, y - g->clip.y0), bottom = min_coord(y + 1., g->clip.y1) - g->clip.y0;
    bool full = y >= g->clip.y0 && y + 1 <= g->clip.y1;
    if (!g->outline) {
        if (g->mask.test) return false;
        paint_span(g, y, g->clip.x0, g->clip.x1, g->clip.x0, g->clip.x1, full, NULL);
        return true;
    }
    int j0 = first_band(g->outline, g->bands, top), j1 = j0;
    while (j1 < g->bands && g->outline[j1].lo < bottom) ++j1;
    if (j0 == j1) return true;
    // Fast path for a single slab covering the scanline with any number of
    // disjoint strips (e.g. non-convex polygons or text outlines).
    if (j1 == j0 + 1) {
        const Slab *s = g->outline + j0;
        if (s->lo > top || s->hi < bottom) full = false;
        double f = max_coord(0, (top - s->lo) / (s->hi - s->lo));
        double h = min_coord(1, (bottom - s->lo) / (s->hi - s->lo));
        int done_x = (int)floor(g->clip.x0);
        for (int i = 0; i < s->count; ++i) {
            const Strip *v = s->strips + i;
            double x = lerp(v->l0, v->l1, f) + g->clip.x0, z = lerp(v->l0, v->l1, h) + g->clip.x0;
            double u = lerp(v->r0, v->r1, f) + g->clip.x0, w = lerp(v->r0, v->r1, h) + g->clip.x0;
            double l = min_coord(x, z), a = max_coord(x, z);
            double r = max_coord(u, w), b = min_coord(u, w);
            paint_span(g, y, l, r, max_coord(a, g->clip.x0), min_coord(b, g->clip.x1), full, &done_x);
        }
        return true;
    }
    double l = g->clip.x1, r = g->clip.x0, a = g->clip.x0, b = g->clip.x1, passed = top;
    bool single = true;
    for (int j = j0; j < j1; ++j) {
        const Slab *s = g->outline + j;
        if (s->count != 1) {
            single = false;
            break;
        }
        if (s->lo > passed) full = false;
        passed = s->hi;
        const Strip *v = s->strips;
        double f = max_coord(0, (top - s->lo) / (s->hi - s->lo));
        double h = min_coord(1, (bottom - s->lo) / (s->hi - s->lo));
        double x = lerp(v->l0, v->l1, f) + g->clip.x0, z = lerp(v->l0, v->l1, h) + g->clip.x0;
        double u = lerp(v->r0, v->r1, f) + g->clip.x0, w = lerp(v->r0, v->r1, h) + g->clip.x0;
        l = min_coord(l, min_coord(x, z));
        a = max_coord(a, max_coord(x, z));
        r = max_coord(r, max_coord(u, w));
        b = min_coord(b, min_coord(u, w));
    }
    if (single) {
        if (passed < bottom) full = false;
        paint_span(g, y, l, r, a, b, full, NULL);
        return true;
    }
    // Multi-slab, multi-strip scanline: evaluate only the horizontal span
    // covered by the outline slabs instead of testing every pixel on the row.
    l = g->clip.x1;
    r = g->clip.x0;
    for (int j = j0; j < j1; ++j) {
        const Slab *s = g->outline + j;
        if (!s->count) continue;
        double f = max_coord(0, (top - s->lo) / (s->hi - s->lo));
        double h = min_coord(1, (bottom - s->lo) / (s->hi - s->lo));
        const Strip *first_s = s->strips, *last_s = s->strips + s->count - 1;
        double xl = min_coord(lerp(first_s->l0, first_s->l1, f), lerp(first_s->l0, first_s->l1, h)) + g->clip.x0;
        double xr = max_coord(lerp(last_s->r0, last_s->r1, f), lerp(last_s->r0, last_s->r1, h)) + g->clip.x0;
        if (xl < l) l = xl;
        if (xr > r) r = xr;
    }
    l = max_coord(l, g->clip.x0);
    r = min_coord(r, g->clip.x1);
    if (l < r) {
        int x = (int)floor(l), end = (int)ceil(r);
        for (; x < end; ++x) {
            if (g->stripe) band_pixel(g, x, y, true);
            else pixel(g, x, y, NULL, g->factor, -1);
        }
    }
    return true;
}

static bool row(void *data, int j, int slot)
{
    (void)slot;
    const Grid *g = data;
    int y = j + (int)floor(g->clip.y0);
    if (span_row(g, y)) return true;
    for (int x = (int)floor(g->clip.x0); x < g->clip.x1; ++x) pixel(g, x, y, NULL, g->factor, 0);
    return true;
}

#ifndef EMIPDF_NO_PERIOD_PREFIX
typedef struct {
    double x;
    int index;
} Phase;
typedef struct {
    InkSum flat, slope, partial;
} Term;
typedef struct {
    const Grid *grid;
    Phase *phase;
    double *whole;
    double lo, hi;
    int x0, y0, n, h;
    bool swap;
} Axial;

static inline void add_strip_ink(InkSum *s, const Strip *t, double area)
{
    s->r += area * t->r;
    s->g += area * t->g;
    s->b += area * t->b;
    s->a += area * t->a;
}

static inline void add_sum(InkSum *s, InkSum a, double w)
{
    s->r += w * a.r;
    s->g += w * a.g;
    s->b += w * a.b;
    s->a += w * a.a;
}

static inline int leading(const Axial *a, double x)
{
    int i = 0, stop = a->n;
    while (i < stop) {
        int j = (i + stop) / 2;
        if (a->phase[j].x < x) i = j + 1;
        else stop = j;
    }
    return i;
}

static bool ramp(const Axial *a, Term *v, const Strip *t, double x0, double x1, double height, int *remaining)
{
    double lo = fmin(x0, x1), hi = fmax(x0, x1);
    int i = leading(a, lo);
    if (i == a->n) return true;
    if (hi > lo) {
        while (i < a->n && a->phase[i].x < hi) {
            if (--*remaining < 0) return false;
            double x = a->phase[i].x - lo;
            add_strip_ink(&v[i++].partial, t, height * .5 * x * (x / (hi - lo)));
        }
        if (i == a->n) return true;
    }
    add_strip_ink(&v[i].flat, t, -height * .5 * (hi + lo));
    add_strip_ink(&v[i].slope, t, height);
    return true;
}

static bool axial_row(void *data, int row_index, int slot)
{
    (void)slot;
    const Axial *a = data;
    const Grid *g = a->grid;
    int y = a->y0 + row_index;
    double scale = a->swap ? g->m.b : g->m.d;
    double p = scale * fmax(a->lo, y) + g->m.f, q = scale * fmin(a->hi, y + 1) + g->m.f;
    double base = floor(fmin(p, q));
    double lo = fmin(p, q) - base, hi = fmax(p, q) - base;
    InkSum total = {0};
    Term *v = mem_zero((size_t)a->n, sizeof *v);
    InkSum *out = mem_new((size_t)a->n, sizeof *out);
    bool ok = v && out;
    int budget = (1 << 28) / a->h;
    for (int tile = 0; ok && tile < hi; ++tile) {
        for (int j = 0; ok && j < g->count; ++j) {
            const Slab *s = g->slabs + j;
            double top = fmax(lo - tile, s->lo), bottom = fmin(hi - tile, s->hi);
            if (top >= bottom) continue;
            double u = (top - s->lo) / (s->hi - s->lo), z = (bottom - s->lo) / (s->hi - s->lo);
            double h = bottom - top;
            for (int k = 0; ok && k < s->count; ++k) {
                const Strip *t = s->strips + k;
                double l0 = lerp(t->l0, t->l1, u), l1 = lerp(t->l0, t->l1, z);
                double r0 = lerp(t->r0, t->r1, u), r1 = lerp(t->r0, t->r1, z);
                add_strip_ink(&total, t, h * .5 * ((r0 - l0) + (r1 - l1)));
                ok = ramp(a, v, t, l0, l1, h, &budget) && ramp(a, v, t, r0, r1, -h, &budget);
            }
        }
    }
    InkSum flat = {0}, slope = {0};
    for (int i = 0; ok && i < a->n; ++i) {
        add_sum(&flat, v[i].flat, 1);
        add_sum(&slope, v[i].slope, 1);
        InkSum s = v[i].partial;
        add_sum(&s, flat, 1);
        add_sum(&s, slope, a->phase[i].x);
        out[a->phase[i].index] = s;
    }
    double weight = copysign(fabs(g->factor), a->swap ? g->m.c : g->m.a);
    for (int i = 1; ok && i < a->n; ++i) {
        InkSum s = out[i];
        add_sum(&s, out[i - 1], -1);
        add_sum(&s, total, a->whole[i] - a->whole[i - 1]);
        int x = a->x0 + i - 1;
        pixel(g, a->swap ? y : x, a->swap ? x : y, &s, weight, 0);
    }
    mem_free(out);
    mem_free(v);
    return ok;
}

static int phase_order(const void *p, const void *q)
{
    double x = ((const Phase *)p)->x, y = ((const Phase *)q)->x;
    return (x > y) - (x < y);
}

static int axial_fill(Arena *arena, Pool *pool, const Grid *g)
{
    bool flip = g->m.a == 0;
    Box c = g->clip;
    if (flip) c = (Box){c.y0, c.x0, c.y1, c.x1};
    int x = (int)floor(c.x0), y = (int)floor(c.y0);
    int n = (int)ceil(c.x1) - x + 1, h = (int)ceil(c.y1) - y;
    double step = flip ? g->m.c : g->m.a;
    Axial a = {.grid = g, .lo = c.y0, .hi = c.y1, .x0 = x, .y0 = y, .n = n, .h = h, .swap = flip};
    a.phase = take(arena, (size_t)n, sizeof *a.phase);
    a.whole = take(arena, (size_t)n, sizeof *a.whole);
    if (!a.phase || !a.whole) return 0;
    for (int i = 0; i < n; ++i) {
        double u = step * fmin(c.x1, fmax(c.x0, x + i)) + g->m.e;
        a.whole[i] = floor(u);
        a.phase[i] = (Phase){u - a.whole[i], i};
    }
    qsort(a.phase, (size_t)n, sizeof *a.phase, phase_order);
    return parallel(pool, h, axial_row, &a) ? 1 : -1;
}
#endif

// For repeated source-over at the same phase, a region covered by
// n paths has alpha 1-(1-a)^n. Build its premultiplied cell by the
// recurrence C[n+1] = C[1] + (1-a) C[n], before integrating any edges.
// Opaque marks and gaps alone need just one cell for the entire union.
static bool repeated_ink(Arena *arena, Grid *g, int uses)
{
    bool partial = false;
    for (int j = 0; j < g->count; ++j)
        for (int i = 0; i < g->slabs[j].count; ++i)
            if (g->slabs[j].strips[i].a != 1) partial = true;
    if (!partial) return true;
    if (uses < 2 || uses > 8 || g->strips > MAX_STRIPS / uses) return false;
    Grid *ink = take(arena, (size_t)uses, sizeof *ink);
    if (!ink) return false;
    ink[0] = *g;
    for (int n = 1; n < uses; ++n) {
        ink[n] = *g;
        Slab *v = take(arena, (size_t)g->count, sizeof *v);
        Strip *dst = take(arena, (size_t)g->strips, sizeof *dst);
        if (!v || !dst) return false;
        ink[n].slabs = v;
        for (int j = 0; j < g->count; ++j) {
            v[j] = g->slabs[j];
            v[j].strips = dst;
            for (int i = 0; i < v[j].count; ++i) {
                Strip t = g->slabs[j].strips[i], prev = ink[n - 1].slabs[j].strips[i];
                float clear = 1 - t.a;
                t.r += clear * prev.r;
                t.g += clear * prev.g;
                t.b += clear * prev.b;
                t.a += clear * prev.a;
                *dst++ = t;
            }
        }
    }
    g->ink = ink;
    return true;
}

// Copy just the active intervals. The sorting buffers, crossings and
// speculative strips used by the sweep do not survive the first use.
static void remember(StoredCell *out, const Grid *g, Box cell, double dx, double dy, bool swap)
{
    size_t bytes = sizeof(PeriodicCell) + sizeof(Slab) * g->count + sizeof(Strip) * g->strips;
    if (bytes > (4u << 20)) return;
    PeriodicCell *p = mem_new(1, bytes);
    if (!p) return;
    Slab *slabs = (Slab *)(p + 1);
    Strip *strips = (Strip *)(slabs + g->count);
    *p = (PeriodicCell){.x0 = cell.x0,
                        .y0 = cell.y0,
                        .dx = dx,
                        .dy = dy,
                        .swap = swap,
                        .slabs = slabs,
                        .count = g->count,
                        .strips = g->strips};
    for (int i = 0; i < g->count; ++i) {
        slabs[i] = g->slabs[i];
        slabs[i].strips = strips;
        memcpy(strips, g->slabs[i].strips, sizeof(Strip) * slabs[i].count);
        strips += slabs[i].count;
    }
    int work = g->stripe || g->tent || g->period ? 0 : g->strips;
    *out = (StoredCell){p, bytes, work};
}

int periodic_fill(Pool *pool, Frame *im, Box clip, Matrix local, Box cell, double dx, double dy,
                  const CellPaint *layers, int count, const CellClip *clips, int nclips, const int *clip_ids,
                  double outer_alpha, CellMask mask)
{
    clip = intersect(clip, (Box){0, 0, im->w, im->h});
    if (!nonempty(clip) || outer_alpha <= 0) return 1;
    if (!nonempty(cell) || count < 0 || count + nclips > MAX_CELL_LAYERS || !(dx > 0 && dy > 0)) return 0;
    Matrix m = {
        local.a / dx, local.b / dy, local.c / dx, local.d / dy, (local.e - cell.x0) / dx, (local.f - cell.y0) / dy};
    bool swap = fabs(m.a) + fabs(m.c) < fabs(m.b) + fabs(m.d);
    if (swap) m = (Matrix){m.b, m.a, m.d, m.c, m.f, m.e};
    double x = fabs(m.a) + fabs(m.c), y = fabs(m.b) + fabs(m.d);
    double det = determinant(m);
    if (!(fabs(det) > 1e-20)) return 0;
    Arena arena = {0};
    Grid g = {.im = im, .clip = clip, .m = m, .factor = 1 / det, .outer_alpha = outer_alpha, .mask = mask};
    Point coeff = {0};
    bool compressed = x >= 1e8 || y >= 64;
    if (compressed && mask.paths) return 0;
    if (compressed) {
        if (x >= 1e14 || !projection(m, det, &coeff, &g.slope)) return -1;
    } else if (!(fabs(m.e) + x * (im->w + im->h) < 1e12 && fabs(m.f) + y * (im->w + im->h) < 1e12))
        return mask.paths ? 0 : -1;
    int result = mask.paths ? 0 : -1;
    if (mask.ready) {
        const PeriodicCell *pc = mask.ready;
        if (pc->swap != swap) return 0;
        g.slabs = pc->slabs;
        g.count = pc->count;
        g.strips = pc->strips;
    }
    if (mask.ready || partition_core(&arena, &g.slabs, &g.count, &g.strips, cell, dx, dy, layers, count, clips, nclips,
                                     clip_ids, swap, MAX_STRIPS, PAINT_LAYERS)) {
        int h = (int)ceil(clip.y1) - (int)floor(clip.y0);
        int w = (int)ceil(clip.x1) - (int)floor(clip.x0);
        double fragments_est = mask.outline * (1 << mask.depth) * 2;
        double interior = (double)w * h;
        bool has_outline = (mask.count > 0 || mask.nclips > 0);
        if (has_outline && !compressed && g.strips && !mask.nclips && !mask.paths)
            g.stencil = periodic_stencil(&arena, clip, mask.edges, mask.count, mask.even);
        if (mask.paths) {
            if (!repeated_ink(&arena, &g, mask.uses)) goto done;
            int strips;
            if (!partition_core(&arena, &g.outline, &g.bands, &strips, clip, 1, 1, mask.paths, mask.uses, mask.clips,
                                mask.nclips, mask.clip_ids, false, MAX_STRIPS, g.ink ? COUNT_PATHS : PAINT_LAYERS))
                goto done;
            if (!strips) {
                result = 1;
                goto done;
            }
            fragments_est = 2 * (mask.outline + strips);
        } else if (g.stencil) {
            if (!g.stencil->strips) {
                result = 1;
                goto done;
            }
            fragments_est = 2 * (mask.outline + g.stencil->strips);
        } else if (has_outline && !compressed && g.strips) {
            int nshape = (mask.count > 0 ? 1 : 0) + mask.nclips;
            CellPaint *sp = take(&arena, (size_t)nshape, sizeof *sp);
            if (!sp) goto done;
            int idx = 0;
            if (mask.count > 0)
                sp[idx++] = (CellPaint){
                    .alpha = 1, .mode = NORMAL, .edges = mask.edges, .count = mask.count, .even = mask.even};
            for (int c = 0; c < mask.nclips; ++c)
                sp[idx++] = (CellPaint){.alpha = 1,
                                        .mode = NORMAL,
                                        .edges = mask.clips[c].edges,
                                        .count = mask.clips[c].count,
                                        .even = mask.clips[c].even};
            int space = (int)((128u << 20) / sizeof(Strip));
            Slab *oslabs = NULL;
            int obands = 0, ostrips = 0;
            if (!partition_core(&arena, &oslabs, &obands, &ostrips, clip, 1, 1, sp, nshape, NULL, 0, NULL, false, space,
                                INTERSECT_PATHS))
                goto done;
            if (!ostrips) {
                result = 1;
                goto done;
            }
            g.outline = oslabs;
            g.bands = obands;
            fragments_est = 2 * (mask.outline + ostrips);
        }
#ifndef EMIPDF_NO_TILE_CACHE
        if (!compressed && !g.ink && g.strips) {
            int nx = periodic_cycle(m, m.a, m.b, w), ny = periodic_cycle(m, m.c, m.d, h);
            size_t cells = (size_t)nx * ny;
            if (cells <= (1u << 19) && 4 * cells <= interior) {
                g.nx = nx;
                g.ny = ny;
                interior = cells + 2 * (w + h);
            }
        }
#endif
        double visits = g.count ? 2. * (interior + fragments_est) * g.strips * (y + 2. / g.count) : 0;
        if (!g.strips) result = 1;
        else if (compressed) {
            double spans = fabs(coeff.x) + fabs(coeff.y) + fabs(g.slope.x) + fabs(g.slope.y) + 1;
            if (2 * (w * h + fragments_est) * g.strips * spans < (1u << 27) && project_cells(&arena, &g, coeff))
                result = parallel(pool, h, row, &g) ? 1 : -1;
        } else
#ifndef EMIPDF_NO_PERIOD_PREFIX
            if (!g.ink && axial(m) && visits > 32. * w * h && h * (y + 1) * g.strips < (1 << 27) &&
                fragments_est * g.strips * (y + 2. / g.count) < (1 << 27))
            result = axial_fill(&arena, pool, &g);
        else
#endif
            if (visits < (1u << 28)) {
            if (!g.nx) find_bands(&g);
#ifndef EMIPDF_NO_TILE_CACHE
            if (g.nx) {
                g.period = take(&arena, (size_t)g.nx * g.ny, sizeof *g.period);
                if (!g.period || !parallel(pool, g.ny, phase_row, &g)) goto done;
            }
#endif
            build_bins(&arena, &g, interior);
            result = parallel(pool, h, row, &g) ? 1 : -1;
        }
    }
done:
    if (mask.save && result > 0 && g.strips) remember(mask.save, &g, cell, dx, dy, swap);
    reset(&arena);
    return result;
}
