// SPDX-License-Identifier: AGPL-3.0-or-later
// content.c resets the transparency parameters of ordinary forms as
// well as groups. Restore inherited values on the individual paints.
// Explicit resets that the display list cannot distinguish from defaults
// require the interpreter.
#include "transparency.h"
#include "blend.h"
#include "repeat.h"
#include "mark.h"
#include "mesh.h"
#include "gradient.h"
#include "func.h"
#include "image.h"
#include <string.h>

// A transformed ordinary form can carry a function shading clipped
// by its own outline. Its shading needs the document and its original
// coordinate system. Keep such a stack with the form compositor,
// including when a rectangular page clip surrounds every paint.
bool shader_stack(List list)
{
    if (list.n > 256) return false;
    bool shader = false;
    int forms = 0;
    for (int i = 0; i < list.n; ++i) {
        const Placed *op = list.v + i;
        const Draw *d = op->draw;
        Box clip;
        if (d->ink.mode != NORMAL || d->ink.pattern || d->ink.mask || (d->clip && !rectangular_clip(op, &clip)))
            return false;
        if (d->kind == FILL || d->kind == STROKE || d->kind == LETTERS) continue;
        if (d->kind != FORM || ++forms > 8) return false;
        const Program *p = d->child;
        if (p->group) {
            if (!p->isolated || p->knockout) return false;
        } else {
            if (!plain(d->ink) || d->stroke_alpha != 1) return false;
            if (axial(concat(op->ctm, p->matrix))) continue;
            for (const Draw *e = p->first; e; e = e->next)
                if (e->kind == SHADING && field(e->resource, "ShadingType").num == 1) {
                    shader = true;
                    break;
                }
        }
    }
    return shader;
}

// Difference folds backdrop colors about the source value. Applying
// that fold to the average of a thin stroke and its background can
// erase the stroke. Keep the two contributions separate until blending.
static bool fine_backdrop(List list)
{
    if (list.n > 512) return false;
    bool thin = false, detail = false;
    for (int i = 0; i < list.n; ++i) {
        const Placed *op = list.v + i;
        const Draw *d = op->draw;
        if (d->ink.mask || d->ink.pattern ||
            (d->kind != FILL && d->kind != STROKE && d->kind != BATCH && d->kind != LETTERS &&
             !(d->kind == FORM && d->child->knockout && !d->child->object.kind)))
            return false;
        if (thin && d->ink.mode == DIFFERENCE) detail = true;
        if (d->kind == STROKE && d->pen.width > 0 && d->pen.width * sqrt(fabs(determinant(op->ctm))) < 1) thin = true;
    }
    return detail;
}

bool transparency_required(List list, Box page)
{
    if (shader_stack(list)) return true;
    bool opaque = false, replay = false;
    double apart = 0;
    for (int i = 0; i < list.n; ++i) {
        const Placed *op = list.v + i;
        const Draw *d = op->draw;
        if (d->ink.pattern && d->ink.mode != NORMAL && !d->ink.pattern->shading.kind) return true;
        if (!opaque && d->kind == FORM && d->child->group && d->ink.mode == NORMAL && !d->child->blends) {
            // Without blend modes white paper can be below an open group from the
            // start. If it covers little of the page, only that part is composed.
            Box b = intersect(op->bounds, page);
            if (!d->child->isolated && nonempty(b)) apart += (b.x1 - b.x0) * (b.y1 - b.y0);
            if (8 * apart > page.x1 * page.y1) return true;
        } else if (!opaque && (d->ink.mode != NORMAL ||
                               (d->kind == FORM && (d->child->group ? !d->child->isolated : d->child->blends))))
            return true;
        if ((d->kind == FORM && !d->child->group && (!plain(d->ink) || d->stroke_alpha != 1)) ||
            ((d->kind == FILL || d->kind == STROKE || d->kind == IMAGE) && d->ink.mask) ||
            (d->kind == IMAGE && d->ink.mode != NORMAL))
            replay = true;
        if (opaque && list.n > 32768) return false;
        if (opaque || d->kind != FILL || !plain(d->ink) || !axial(op->ctm)) continue;
        Box b, clip;
        if (path_box(d->path, &b) && rectangular_clip(op, &clip) &&
            contains(intersect(clip, mapped_box(op->ctm, b)), page))
            opaque = true;
    }
    return replay || (page.x1 * page.y1 <= (1u << 20) && fine_backdrop(list));
}

// Compile a bounded sequence of marks in device coordinates. Ordinary
// forms contribute to the current sequence. Each actual group has a
// separate sequence, clipped to its transformed box. Compute the union
// of the children's ink bounds before allocating any pixel buffers.
typedef struct {
    int x, y, w, h;
} Window;
typedef struct Node Node;
typedef struct Transfer Transfer;
typedef struct Mask Mask;
typedef struct {
    Node *first, *last;
    Box bounds;
    bool dependent;
} Sequence;
struct Mask {
    Sequence marks;
    Window win;
    Window active_win;
    BlendPixel background;
    float oob_q;
    bool alpha, gray, isolated;
    Transfer *transfer;
    Function *calc_fn;
    int calc_idx;
    Mask *calc_next;
};

struct Node {
    Node *next;
    const Draw *draw;
    const Placed *tile;
    Matrix *pattern;
    Matrix ctm;
    Ink ink;
    Box bounds;
    Window win;
    const Clip *clips;  // absolute transforms, only non-axial or non-rectangular
    bool rectangle, image_alpha, stencil, plane_opaque, group_rgb;
    Sequence children;
    Point *vertices;
    int count;
    float opacity;
    Mask *mask;
    const ImagePlane *plane;
    Gradient *gradient;
    Matrix grad_inv;
    ShadeStrip *shade_strip;
    Node *shade_next;
};

typedef struct {
    File *file;
    Box page;
    Arena arena;
    size_t vertices, visits, live, edges, samples;
    int calls, transfers, ncalc, max_slots;
    size_t entries, cost;
    bool fixed_grid, knockout, image_edges, strip_unsafe;
    PlaneCache *images;
    Mask *calc_masks;
    Node *shade_nodes;
} Plan;

static void plan_drop_strips(Plan *plan)
{
    for (Mask *mk = plan->calc_masks; mk; mk = mk->calc_next) {
        function_drop(mk->calc_fn);
        mk->calc_fn = NULL;
    }
    plan->calc_masks = NULL;
    plan->ncalc = 0;
    for (Node *sn = plan->shade_nodes; sn; sn = sn->shade_next) {
        shade_strip_drop(sn->shade_strip);
        sn->shade_strip = NULL;
    }
    plan->shade_nodes = NULL;
}

static void plan_drop(Plan *plan)
{
    plan_drop_strips(plan);
    image_cache_drop(plan->images);
    plan->images = NULL;
    reset(&plan->arena);
}

static size_t area(Window w) { return (size_t)w.w * w.h; }

static Window window(Box b)
{
    int x = (int)floor(b.x0), y = (int)floor(b.y0);
    return (Window){x, y, (int)ceil(b.x1) - x, (int)ceil(b.y1) - y};
}

static Box frame_box(Window w) { return (Box){w.x, w.y, w.x + w.w, w.y + w.h}; }

static Matrix local(Matrix m, Window w)
{
    m.e -= w.x;
    m.f -= w.y;
    return m;
}

static void insert(Sequence *seq, Node *n)
{
    if (!seq->last) {
        seq->first = n;
        seq->bounds = n->bounds;
    } else {
        seq->last->next = n;
        Box *b = &seq->bounds;
        b->x0 = fmin(b->x0, n->bounds.x0);
        b->x1 = fmax(b->x1, n->bounds.x1);
        b->y0 = fmin(b->y0, n->bounds.y0);
        b->y1 = fmax(b->y1, n->bounds.y1);
    }
    seq->last = n;
    if (n->ink.mode != NORMAL || (n->children.dependent && !n->draw->child->isolated)) seq->dependent = true;
}

static bool clip_path(Plan *plan, const Clip **clips, Box *bounds, Path path, Matrix m, bool even)
{
    Box box;
    if (!matrix_ok(m) || (plan->vertices += (size_t)path.n) > (1u << 24)) return false;
    if (axial(m) && path_box(path, &box)) {
        *bounds = intersect(*bounds, clip_area(m, box));
        return true;
    }
    Clip *c = take(&plan->arena, 1, sizeof *c);
    if (!c) return false;
    *c = clip_within(*clips, path, m, even);
    *clips = c;
    return true;
}

static bool clip_box(Plan *plan, const Clip **clips, Box *bounds, Box box, Matrix m)
{
    *bounds = intersect(*bounds, clip_area(m, box));
    if (axial(m) || !nonempty(*bounds)) return true;
    Vertex *v = take(&plan->arena, 4, sizeof *v);
    if (!v) return false;
    v[0] = (Vertex){{box.x0, box.y0}, MOVE};
    v[1] = (Vertex){{box.x1, box.y0}, LINE};
    v[2] = (Vertex){{box.x1, box.y1}, LINE};
    v[3] = (Vertex){{box.x0, box.y1}, LINE};
    return clip_path(plan, clips, bounds, (Path){v, 4}, m, false);
}

static bool prepare(Plan *, Sequence *, Placed, const Clip *, const Ink *, double, int);

// The parser records each paint with defaults for parameters it has
// not set. A non-default recorded value therefore supersedes inherited
// state. If an explicit reset could be confused with a default, defer.
bool unambiguous(File *file, const Program *p, const Ink *ink, double stroke)
{
    if (!p->sets_state || (plain(*ink) && stroke == 1)) return true;
    Obj states = get(file, p->resources, "ExtGState");
    if (states.kind != DICT) return false;
    Lexer it = elements(states);
    for (int i = 0; i < 256; ++i) {
        Obj key = token(&it);
        if (!key.kind) return true;
        Obj d = resolve(file, object(&it));
        if (key.kind != NAME || d.kind != DICT) return false;
        if ((ink->alpha != 1 && get(file, d, "ca").num == 1) || (stroke != 1 && get(file, d, "CA").num == 1) ||
            (ink->mask && name(get(file, d, "SMask"), "None")))
            return false;
        if (ink->mode != NORMAL) {
            Obj bm = get(file, d, "BM");
            if (name(bm, "Normal") || name(bm, "Compatible")) return false;
        }
    }
    return false;
}

static bool expand(Plan *plan, Sequence *seq, const Program *p, Matrix m, Box b, const Clip *clips, const Ink *inherit,
                   double stroke, int depth)
{
    if (!p->complete || !matrix_ok(m) || depth > MAX_CALLS || !clip_box(plan, &clips, &b, p->box, m)) return false;
    if (!nonempty(b)) return true;
    if (inherit && !unambiguous(plan->file, p, inherit, stroke)) return false;
    for (const Draw *d = p->first; d; d = d->next) {
        Placed op = {d, concat(m, d->ctm), m, b};
        if (!prepare(plan, seq, op, clips, inherit, stroke, depth)) return false;
    }
    return true;
}

// Transfers are evaluated at the real opacity. A transfer acting on a
// sampled mask can have steep slopes, steps, or nonzero output at zero.
struct Transfer {
    double domain[2], range[2];
    union {
        Ramp power;
        struct {
            double encode[2], *values;
            int last;
        } samples;
        struct {
            double *bounds, *encode;
            Transfer *parts;
            int count;
        } stitch;
        Obj calculator;
    };
    int type;
};

static bool load_transfer(Plan *plan, Transfer *t, Obj fn, int depth)
{
    File *file = plan->file;
    if (fn.kind != DICT || depth > 8 || ++plan->transfers > 4096) return false;
    size_t kind;
    if (!natural(get(file, fn, "FunctionType"), 4, &kind)) return false;
    *t = (Transfer){.type = (int)kind, .range = {0, 1}};
    if (kind == 2) return ramp_load(&t->power, file, fn, 1);
    Obj range = get(file, fn, "Range");
    if (!numbers(get(file, fn, "Domain"), t->domain, 2) || !(t->domain[0] < t->domain[1]) ||
        fabs(t->domain[0]) > 1e12 || fabs(t->domain[1]) > 1e12 ||
        ((range.kind || kind != 3) && !numbers(range, t->range, 2)) || t->range[0] > t->range[1])
        return false;
    if (kind == 4 && !depth) {
        t->calculator = fn;
        return true;
    }
    if (kind == 3) {
        Obj functions = get(file, fn, "Functions");
        if (functions.kind != ARRAY) return false;
        Obj parts[32];
        Lexer it = elements(functions);
        int n = 0;
        for (;;) {
            Obj v = object(&it);
            if (!v.kind) break;
            if (n == 32 || v.kind == INVALID) return false;
            parts[n++] = v;
        }
        if (!n) return false;
        double *b = take(&plan->arena, n + 1, sizeof(double));
        double *e = take(&plan->arena, n * 2, sizeof(double));
        Transfer *f = take(&plan->arena, n, sizeof(Transfer));
        if (!b || !e || !f || !numbers(get(file, fn, "Bounds"), b + 1, n - 1) ||
            !numbers(get(file, fn, "Encode"), e, n * 2))
            return false;
        b[0] = t->domain[0];
        b[n] = t->domain[1];
        for (int j = 0; j < n; ++j)
            if (b[j + 1] <= b[j] || fabs(e[2 * j]) > 1e12 || fabs(e[2 * j + 1]) > 1e12 ||
                !load_transfer(plan, f + j, resolve(file, parts[j]), depth + 1))
                return false;
        t->stitch.count = n;
        t->stitch.parts = f;
        t->stitch.bounds = b;
        t->stitch.encode = e;
        return true;
    }
    if (kind != 0) return false;
    size_t count;
    Obj size = get(file, fn, "Size");
    if (!natural(item(size, 0), 65536, &count) || !count || item(size, 1).kind || (plan->entries += count) > (1u << 21))
        return false;
    double *e = t->samples.encode;
    e[1] = count - 1;
    t->samples.last = (int)count - 1;
    if ((field(fn, "Encode").kind && !numbers(get(file, fn, "Encode"), e, 2)) || fabs(e[0]) > 1e12 || fabs(e[1]) > 1e12)
        return false;
    t->samples.values = mark_samples(file, fn, &plan->arena, count, 1, t->range);
    return t->samples.values != NULL;
}

static double apply_transfer(const Transfer *t, double x)
{
    if (t->type == 2) return ramp_sample(&t->power, x).r;
    x = fmax(t->domain[0], fmin(t->domain[1], x));
    double v;
    if (!t->type) {
        const double *e = t->samples.encode;
        double u = (x - t->domain[0]) / (t->domain[1] - t->domain[0]);
        u = fmax(0, fmin(t->samples.last, e[0] + u * (e[1] - e[0])));
        int i = (int)u;
        v = t->samples.values[i];
        if (i < t->samples.last) v += (u - i) * (t->samples.values[i + 1] - v);
    } else {
        const double *b = t->stitch.bounds;
        int i = 0;
        while (i + 1 < t->stitch.count && b[i + 1] <= x) ++i;
        const double *e = t->stitch.encode + 2 * i;
        double u = (x - b[i]) / (b[i + 1] - b[i]);
        v = apply_transfer(t->stitch.parts + i, e[0] + u * (e[1] - e[0]));
    }
    return fmax(t->range[0], fmin(t->range[1], v));
}

static bool prepare_mask(Plan *plan, Node *node, int depth)
{
    File *file = plan->file;
    const Ink *ink = &node->ink;
    const Program *p = ink->mask;
    Obj opts = ink->mask_options ? *ink->mask_options : (Obj){0};
    Mask *mask = take(&plan->arena, 1, sizeof *mask);
    if (!mask || !p->group || p->knockout) return false;
    node->mask = mask;
    *mask = (Mask){.win = node->win, .alpha = name(get(file, opts, "S"), "Alpha"), .isolated = p->isolated};
    if (!mask->alpha) {
        double c[3];
        mask->gray = mask_paper(file, *ink, c);
        mask->background = (BlendPixel){c[0], c[1], c[2], 1};
    }
    Obj tr = get(file, opts, "TR");
    if (tr.kind && !name(tr, "Identity")) {
        mask->transfer = take(&plan->arena, 1, sizeof(Transfer));
        if (!mask->transfer || !load_transfer(plan, mask->transfer, tr, 0)) return false;
    }
    Matrix m = concat(ink->mask_ctm, p->matrix);
    return expand(plan, &mask->marks, p, m, frame_box(node->win), NULL, NULL, 1, depth + 1);
}

static bool prepare(Plan *plan, Sequence *seq, Placed op, const Clip *clips, const Ink *inherit, double stroke,
                    int depth)
{
    const Draw *d = op.draw;
    if (++plan->calls > 1 << 17 || !matrix_ok(op.ctm)) return false;
    if (d->ink.pattern && !d->ink.pattern->shading.kind && (clips || plan->knockout)) return false;
    int count = 0;
    for (const Clip *c = d->clip; c; c = c->parent)
        if (++count > 128 || !clip_path(plan, &clips, &op.bounds, c->path, concat(op.base, c->ctm), c->even))
            return false;
    if (!nonempty(op.bounds)) return true;
    Ink ink = d->ink;
    double ca = d->stroke_alpha;
    if (ink.mask) ink.mask_ctm = concat(op.base, ink.mask_ctm);
    if (inherit) {
        if (ink.alpha == 1) ink.alpha = d->kind == STROKE ? stroke : inherit->alpha;
        if (ca == 1) ca = stroke;
        if (ink.mode == NORMAL) ink.mode = inherit->mode;
        if (!ink.mask && inherit->mask) {
            ink.mask = inherit->mask;
            ink.mask_options = inherit->mask_options;
            ink.mask_ctm = inherit->mask_ctm;
        }
    }
    Sequence children = {0};
    Box b;
    bool rect = false, image_alpha = false, stencil = false;
    if (d->kind == FORM) {
        const Program *p = d->child;
        if (!p) return false;
        Matrix base = concat(op.ctm, p->matrix);
        if (!p->group) return expand(plan, seq, p, base, op.bounds, clips, &ink, ca, depth + 1);
        bool knockout = plan->knockout;
        plan->knockout |= p->knockout;
        if (!expand(plan, &children, p, base, op.bounds, clips, NULL, 1, depth + 1)) return false;
        plan->knockout = knockout;
        if (!children.first) return true;
        b = children.bounds;
        clips = NULL;
    } else if (d->kind == FILL || d->kind == STROKE) {
        if ((plan->vertices += (size_t)d->path.n) > (1u << 24) || !mark_bounds(op, &b)) return false;
        Box box;
        rect = d->kind == FILL && axial(op.ctm) && path_box(d->path, &box);
    } else if (d->kind == SHADING) {
        b = op.bounds;
    } else if (d->kind == IMAGE) {
        if (!d->cell) op.bounds = touched(op.bounds);
        op.ctm = picture_place(op.ctm, plan->page, d);
        size_t width, height;
        if (d->samples) {
            width = d->samples->w;
            height = d->samples->h;
            stencil = d->samples->stencil || d->samples->keyed;
        } else {
            File *f = plan->file;
            Obj obj = d->resource;
            if (!natural(get(f, obj, "Width"), 1u << 22, &width) || !natural(get(f, obj, "Height"), 1u << 22, &height))
                return false;
            stencil = word(get(f, obj, "ImageMask"), "true") || field(obj, "Mask").kind;
            image_alpha = field(obj, "SMask").kind || field(obj, "SMaskInData").kind ||
                          name(get(f, obj, "Filter"), "DCTDecode") || name(get(f, obj, "Filter"), "JBIG2Decode");
            plan->fixed_grid |= image_alpha || word(get(f, obj, "Interpolate"), "true");
        }
        // The bounding box no longer gives coverage under a path clip or
        // a shear. Recover it as for a stencil. For a knockout a soft
        // mask would require independent shape and opacity planes.
        if (clips || !axial(op.ctm)) {
            if (plan->knockout && image_alpha && !stencil) return false;
            stencil = true;
        }
        image_alpha |= stencil;
        if (!width || !height || (plan->samples += width * height * (1 + image_alpha)) > (1u << 28)) return false;
        // Difference is nonlinear across a source sample boundary.
        // On enlargement carry that edge through the blend operation
        // before resolving the pixel, just as for thin vector marks.
        plan->image_edges |= ink.mode == DIFFERENCE &&
                             (hypot(op.ctm.a, op.ctm.b) > width || hypot(op.ctm.c, op.ctm.d) > height);
        b = intersect(op.bounds, mapped_box(op.ctm, (Box){0, 0, 1, 1}));
    } else return false;
    if (!nonempty(b)) return true;
    Node *n = take(&plan->arena, 1, sizeof *n);
    if (!n) return false;
    *n = (Node){.draw = d,
                .ctm = op.ctm,
                .ink = ink,
                .bounds = b,
                .win = window(b),
                .children = children,
                .rectangle = rect,
                .clips = clips,
                .stencil = stencil,
                .image_alpha = image_alpha};
    if (d->ink.pattern && d->ink.pattern->shading.kind) {
        // The coverage follows the path, the gradient follows the program.
        n->pattern = take(&plan->arena, 1, sizeof *n->pattern);
        if (!n->pattern || (d->kind != FILL && d->kind != STROKE)) return false;
        *n->pattern = concat(op.base, d->ink.pattern->matrix);
        n->rectangle = false;
        plan->fixed_grid = true;
    } else if (d->ink.pattern) {
        n->tile = repeat_source(&plan->arena, op, ink.mode, !depth && !seq->first);
        if (!n->tile) return false;
        n->rectangle = false;
        plan->fixed_grid = true;
    }
    int passes = 1;
    for (const Clip *c = clips; c; c = c->parent)
        if (++passes > 1024) return false;
    if ((plan->visits += area(n->win) * passes) > (1u << 30)) return false;
    if (d->kind == STROKE && !d->pen.width) plan->fixed_grid = true;
    if (d->kind != FORM && (!rect || clips || !contains(b, frame_box(n->win))))
        plan->edges += (size_t)2 * (n->win.w + n->win.h);
    if (ink.mask && !prepare_mask(plan, n, depth)) return false;
    insert(seq, n);
    return true;
}

// A surface keeps accumulated opacity and shape distinct. For an open
// group total includes its initial backdrop, alpha only its own marks.
// The incoming shape, even at zero opacity, replaces previous marks in
// a knockout group. Its children see the group's original backdrop.
typedef struct {
    BlendPixel total;
    float alpha, shape;
} Cell;

typedef struct Surface {
    Cell *cells;
    Window win;
    const struct Surface *initial;
    BlendPixel background;
    Box domain;
    bool knockout, gray, fractional;
} Surface;

static Cell *row(const Surface *s, int x, int y)
{ return s->cells + (size_t)(y - s->win.y) * s->win.w + (x - s->win.x); }

static bool allocate(Plan *plan, Surface *s, Window w)
{
    size_t bytes = area(w) * sizeof(Cell);
    if (bytes > (1u << 29) - plan->live) return false;
    s->win = w;
    s->cells = mem_zero(area(w), sizeof(Cell));
    if (!s->cells) return false;
    plan->live += bytes;
    if (s->initial) {
        for (int j = 0; j < w.h; ++j) {
            Cell *p = row(s, w.x, j + w.y);
            const Cell *in = row(s->initial, w.x, j + w.y);
            for (int i = 0; i < w.w; ++i) p[i].total = in[i].total;
        }
    } else if (s->background.a)
        for (size_t i = 0; i < area(w); ++i) s->cells[i].total = s->background;
    return true;
}

static void release(Plan *plan, Surface *s)
{
    if (!s->cells) return;
    plan->live -= area(s->win) * sizeof(Cell);
    mem_free(s->cells);
    s->cells = NULL;
}

static inline BlendPixel scale(BlendPixel p, float k) { return (BlendPixel){k * p.r, k * p.g, k * p.b, k * p.a}; }

static inline BlendPixel sum(BlendPixel a, BlendPixel b)
{ return (BlendPixel){a.r + b.r, a.g + b.g, a.b + b.b, a.a + b.a}; }

static inline float luminance(BlendPixel p) { return .3f * p.r + .59f * p.g + .11f * p.b; }

static inline float mask_input(const Mask *m, BlendPixel p)
{
    float v = m->alpha ? p.a : luminance(p) + (1 - p.a) * luminance(m->background);
    return fmaxf(0, fminf(1, v));
}

static inline float value(const Mask *m, BlendPixel p)
{
    if (!m->transfer) return mask_input(m, p);
    if (m->transfer->type == 4) return p.a;
    return (float)fmax(0, fmin(1, apply_transfer(m->transfer, mask_input(m, p))));
}

static bool calculate(Plan *plan, Surface *s, const Mask *m)
{
    Function *fn = mark_calculator(plan->file, m->transfer->calculator, 1);
    size_t count = area(s->win);
    if (!fn) return false;
    plan->cost += count * ((size_t)function_cost(fn) + 1);
    Registers *reg = plan->cost <= (1u << 29) ? registers_new(fn) : NULL;
    bool ok = reg != NULL;
    double x[FUNC_LANES], y[FUNC_LANES] = {0}, rgb[FUNC_LANES][3];
    for (size_t i = 0; ok && i < count; i += FUNC_LANES) {
        int n = count - i < FUNC_LANES ? (int)(count - i) : FUNC_LANES;
        Cell *cells = s->cells + i;
        for (int j = 0; j < n; ++j) x[j] = mask_input(m, cells[j].total);
        ok = evaluate(fn, reg, x, y, n, rgb);
        if (ok)
            for (int j = 0; j < n; ++j) cells[j].total.a = (float)fmax(0, fmin(1, rgb[j][0]));
    }
    registers_drop(reg);
    function_drop(fn);
    return ok;
}

typedef struct {
    Surface *target, layer, mask;
    const Node *node;
    Byte *coverage;
    Byte *black, *white;
    BlendPixel *tile;
    uint64_t *bits;
    Matrix inverse;
    Gradient *gradient;
} Merge;

// The image interface filters into opaque RGB. Against black it gives
// premultiplied components directly. For a stencil, keyed image or
// intrinsic mask the difference from a second pass over white gives
// the uncovered fraction, including subpixel filtering of the mask.
static bool image_source(Merge *m, Plan *plan, int zoom)
{
    const Node *n = m->node;
    Window w = n->win;
    Draw d = *n->draw;
    d.ink = (Ink){.alpha = 1, .color = n->ink.color};
    d.clip = n->clips;
    Box b = n->bounds;
    b.x0 -= w.x;
    b.x1 -= w.x;
    b.y0 -= w.y;
    b.y1 -= w.y;
    Placed image = {&d, local(n->ctm, w), local((Matrix){zoom, 0, 0, zoom, 0, 0}, w), b};
    m->black = mem_zero(area(w), 3);
    Frame out = {.data = m->black, .w = w.w, .h = w.h};
    if (!out.data || !image_cached(plan->file, &out, &image, &plan->images)) return false;
    if (!n->image_alpha) return true;
    m->white = mem_new(area(w), 3);
    if (!m->white) return false;
    memset(m->white, 255, area(w) * 3);
    out.data = m->white;
    return image_cached(plan->file, &out, &image, &plan->images);
}

// Draw independent vectors with the area integrator. For a transformed
// Form BBox or arbitrary clip, intersect all paths in sample space first.
static bool raster(Merge *m, Pool *pool, int zoom)
{
    const Node *n = m->node;
    const Draw *d = n->draw;
    Window w = n->win;
    size_t size = area(w);
    Matrix ctm = local(n->ctm, w);
    if (!n->clips) {
        if (n->rectangle || d->kind == SHADING) return true;
        m->coverage = mem_zero(size, 3);
        if (!m->coverage) return false;
        Frame dest = {.data = m->coverage, .w = w.w, .h = w.h};
        Draw white = *d;
        white.ink = (Ink){.alpha = 1, .color = {1, 1, 1}};
        white.clip = NULL;
        Box b = n->bounds;
        b.x0 -= w.x;
        b.x1 -= w.x;
        b.y0 -= w.y;
        b.y1 -= w.y;
        Placed op = {&white, ctm, IDENTITY, b};
        return paint(pool, &dest, &op, 1, false);
    }
    m->bits = mem_zero(size, sizeof *m->bits);
    uint64_t *other = mem_new(size, sizeof *other);
    if (!m->bits || !other) {
        mem_free(other);
        return false;
    }
    Builder outline = {0};
    bool ok;
    if (d->kind == STROKE)
        ok = stroke_outline(&outline, d->path, ctm, d->pen, .01) &&
             mark_coverage(m->bits, w.w, w.h, view_path(&outline), IDENTITY, false);
    else if (d->kind == FILL) ok = mark_coverage(m->bits, w.w, w.h, d->path, ctm, d->even);
    else {
        memset(m->bits, 255, size * sizeof *m->bits);
        ok = true;
    }
    const Clip *c = n->clips;
    Clip box;
    if (ok && !contains(n->bounds, frame_box(w))) {
        outline.n = 0;
        Box b = n->bounds;
        ok = rectangle(&outline, b.x0 - w.x, b.y0 - w.y, b.x1 - b.x0, b.y1 - b.y0);
        box = clip_within(c, view_path(&outline), IDENTITY, false);
        c = &box;
    }
    for (; ok && c; c = c->parent) {
        memset(other, 0, size * sizeof *other);
        Matrix cm = c == &box ? IDENTITY : local(concat((Matrix){zoom, 0, 0, zoom, 0, 0}, c->ctm), w);
        ok = mark_coverage(other, w.w, w.h, c->path, cm, c->even);
        if (ok)
            for (size_t i = 0; i < size; ++i) m->bits[i] &= other[i];
    }
    clear_path(&outline);
    mem_free(other);
    return ok;
}

// At an edge of a cropped group all marks are known to be confined to
// the same subrectangle. Store colors conditional on being inside it.
// For example, two opaque fills of half a pixel under the same clip
// should still cover half the pixel. Conversion between the two areas
// happens after removing any initial backdrop, including for knockouts.
static inline double portion(const Surface *s, int x, int y)
{
    Box b = s->domain;
    if (!s->fractional || (x >= b.x0 && x + 1 <= b.x1 && y >= b.y0 && y + 1 <= b.y1)) return 1;
    return (fmin(b.x1, x + 1) - fmax(b.x0, x)) * (fmin(b.y1, y + 1) - fmax(b.y0, y));
}

// In source-over, white minus black is the uncovered fraction.
static float opacity(const Byte *black, const Byte *white)
{ return (765 + black[0] + black[1] + black[2] - white[0] - white[1] - white[2]) / 765.f; }

static bool merge(void *ctx, int j, int slot)
{
    (void)slot;
    Merge *m = ctx;
    const Node *n = m->node;
    const Surface *dst = m->target;
    Window w = n->win;
    int y = j + w.y;
    Cell *d = row(dst, w.x, y);
    const Cell *src = m->layer.cells ? row(&m->layer, w.x, y) : NULL;
    const Cell *bg = dst->knockout && dst->initial ? row(dst->initial, w.x, y) : NULL;
    const Cell *base = m->layer.initial ? row(m->layer.initial, w.x, y) : NULL;
    const Cell *mask = m->mask.cells ? row(&m->mask, w.x, y) : NULL;
    Color c = n->ink.color;
    BlendPixel solid = {c.r, c.g, c.b, 1};
    float height = (float)(fmin(n->bounds.y1, y + 1.) - fmax(n->bounds.y0, y));
    for (int i = 0; i < w.w; ++i, ++d) {
        BlendPixel s;
        float shape;
        if (src) {
            shape = src[i].shape;
            if (!shape) continue;
            s = src[i].total;
            if (base || m->layer.background.a) {
                BlendPixel initial = base ? base[i].total : m->layer.background;
                s = sum(s, scale(initial, src[i].alpha - 1));
                s.a = src[i].alpha;
                s.r = fminf(s.a, fmaxf(0, s.r));
                s.g = fminf(s.a, fmaxf(0, s.g));
                s.b = fminf(s.a, fmaxf(0, s.b));
            }
            if (dst->gray && !m->layer.gray) s.r = s.g = s.b = luminance(s);
        } else {
            int x = w.x + i;
            size_t k = (size_t)j * w.w + i;
            if (m->bits) shape = __builtin_popcountll(m->bits[k]) * (1.f / 64);
            else if (m->coverage) shape = m->coverage[3 * k] / 255.f;
            else shape = height * (float)(fmin(n->bounds.x1, x + 1.) - fmax(n->bounds.x0, x));
            if (!shape) continue;
            if (m->tile) {
                s = m->tile[k];
                shape = s.a;
                if (!shape) continue;
            } else if (m->black) {
                const Byte *p = m->black + 3 * k;
                float a = shape;
                if (m->white) {
                    const Byte *t = m->white + 3 * k;
                    a = opacity(p, t);
                    if (n->stencil) shape = a;
                    if (!shape) continue;
                }
                s = (BlendPixel){fminf(a, p[0] / 255.f), fminf(a, p[1] / 255.f), fminf(a, p[2] / 255.f), a};
            } else if (m->gradient) {
                Color rgb;
                if (!gradient_sample(m->gradient, map(m->inverse, x + .5, y + .5), &rgb)) continue;
                s = scale((BlendPixel){rgb.r, rgb.g, rgb.b, 1}, shape);
            } else s = scale(solid, shape);
            if (dst->gray) s.r = s.g = s.b = luminance(s);
        }
        if (dst->fractional || m->layer.fractional) {
            double outer = portion(dst, w.x + i, y);
            double inner = portion(&m->layer, w.x + i, y);
            if (inner != outer) {
                if (!(outer > 0 && inner > 0)) continue;
                // Rasterized coverage can exceed the geometric extent
                // by a rounding unit. Keep normalized shape <= 1.
                double f = fmin(inner / outer, 1. / shape);
                s = (BlendPixel){s.r * f, s.g * f, s.b * f, s.a * f};
                shape *= f;
            }
        }
        float q = (float)n->ink.alpha;
        if (mask) q *= value(n->mask, mask[i].total);
        s = scale(s, q);
        if (dst->knockout) {
            BlendPixel initial = bg ? bg[i].total : dst->background;
            BlendPixel prev = sum(d->total, scale(initial, -1));
            d->total = sum(blend_over(initial, s, n->ink.mode), scale(prev, 1 - shape));
            d->alpha = s.a + (1 - shape) * d->alpha;
        } else {
            d->total = blend_over(d->total, s, n->ink.mode);
            d->alpha = s.a + (1 - s.a) * d->alpha;
        }
        d->shape = shape + (1 - shape) * d->shape;
    }
    return true;
}

// A simple gradient in RGB or grey gives its colour at each pixel's centre. As a
// pattern it has its own coordinates.
static bool shade_ramp(Merge *m, File *file)
{
    const Node *n = m->node;
    Obj d = n->pattern ? n->ink.pattern->shading : n->draw->resource;
    m->gradient = mem_new(1, sizeof *m->gradient);
    if (m->gradient && !(n->pattern && field(d, "Background").kind) &&
        invert(n->pattern ? *n->pattern : n->ctm, &m->inverse) && gradient_load(m->gradient, file, d))
        return true;
    mem_free(m->gradient);
    m->gradient = NULL;
    return false;
}

// Any other shading is a layer of its own.
static bool shade_source(Merge *m, Plan *plan, int zoom)
{
    const Node *n = m->node;
    Window w = n->win;
    Draw d = *n->draw;
    d.ink = (Ink){.alpha = 1};
    d.clip = n->clips;
    Box b = n->bounds;
    Placed op = {&d,
                 local(n->ctm, w),
                 local((Matrix){zoom, 0, 0, zoom, 0, 0}, w),
                 {b.x0 - w.x, b.y0 - w.y, b.x1 - w.x, b.y1 - w.y}};
    m->tile = mem_zero(area(w), sizeof *m->tile);
    return m->tile && (n->pattern ? shade_window(plan->file, m->tile, w.w, w.h, &op, n->ink.pattern->shading,
                                                 local(*n->pattern, w), true)
                                  : shade_window(plan->file, m->tile, w.w, w.h, &op, d.resource, op.ctm, false));
}

static bool render(Plan *plan, Surface *dst, const Sequence *seq, int zoom)
{
    for (const Node *n = seq->first; n; n = n->next) {
        Pool *pool = area(n->win) < 32768 ? NULL : file_pool(plan->file);
        Merge m = {.node = n, .target = dst};
        bool ok;
        if (n->children.first) {
            const Program *p = n->draw->child;
            m.layer.knockout = p->knockout;
            m.layer.domain = n->bounds;
            m.layer.fractional = !contains(n->bounds, frame_box(n->win));
            m.layer.gray = dst->gray;
            if (dst->gray && p->isolated) {
                Obj group = get(plan->file, p->object, "Group");
                if (name(get(plan->file, group, "CS"), "DeviceRGB")) m.layer.gray = false;
            }
            // In a stack of normal paints the initial backdrop cancels
            // exactly. Avoid a copy and the loss of precision associated
            // with subtracting it again from very faint colors.
            if (!p->isolated && n->children.dependent) {
                m.layer.initial = dst->knockout ? dst->initial : dst;
                if (!m.layer.initial) m.layer.background = dst->background;
            }
            ok = allocate(plan, &m.layer, n->win) && render(plan, &m.layer, &n->children, zoom);
        } else if (n->tile) {
            m.tile = repeat_layer(pool, *n->tile, n->win.x, n->win.y, n->win.w, n->win.h);
            ok = m.tile != NULL;
        } else if (n->draw->kind == IMAGE) {
            ok = image_source(&m, plan, zoom);
        } else if ((n->pattern || n->draw->kind == SHADING) && !shade_ramp(&m, plan->file)) {
            ok = shade_source(&m, plan, zoom);
        } else ok = raster(&m, pool, zoom);
        if (ok && n->mask) {
            m.mask.gray = n->mask->gray;
            if (!n->mask->isolated) m.mask.background = n->mask->background;
            ok = allocate(plan, &m.mask, n->mask->win) && render(plan, &m.mask, &n->mask->marks, zoom);
            if (ok && n->mask->transfer && n->mask->transfer->type == 4) ok = calculate(plan, &m.mask, n->mask);
        }
        if (ok) ok = parallel(pool, n->win.h, merge, &m);
        release(plan, &m.layer);
        release(plan, &m.mask);
        mem_free(m.gradient);
        mem_free(m.black);
        mem_free(m.white);
        mem_free(m.tile);
        mem_free(m.coverage);
        mem_free(m.bits);
        if (!ok) return false;
    }
    return true;
}

// Intersect a convex fill with affine clip boxes while still in vector
// form. A translucent edge is then integrated once, even when it meets
// several nested clips. Fall back for curves and multiple contours.
enum { POLY_LIMIT = 32 };
typedef struct {
    int n;
    Point v[POLY_LIMIT];
} Polygon;

static bool trim(Polygon *p, double a, double b, double c)
{
    if (!p->n) return true;
    Polygon out;
    int n = 0;
    Point prev = p->v[p->n - 1];
    double y = prev.x * a + prev.y * b + c;
    for (int i = 0; i < p->n; ++i) {
        Point next = p->v[i];
        double z = next.x * a + next.y * b + c;
        if ((y < 0) != (z < 0)) {
            double t = y / (y - z);
            if (n == POLY_LIMIT) return false;
            out.v[n++] = (Point){prev.x + t * (next.x - prev.x), prev.y + t * (next.y - prev.y)};
        }
        if (z >= 0) {
            if (n == POLY_LIMIT) return false;
            out.v[n++] = next;
        }
        prev = next;
        y = z;
    }
    p->n = n;
    memcpy(p->v, out.v, (size_t)n * sizeof *out.v);
    return true;
}

static bool limit_polygon(Polygon *p, Matrix m, Box b)
{
    return trim(p, m.a, m.c, m.e - b.x0) && trim(p, -m.a, -m.c, b.x1 - m.e) && trim(p, m.b, m.d, m.f - b.y0) &&
           trim(p, -m.b, -m.d, b.y1 - m.f);
}

static bool polygon(const Node *n, Polygon *p)
{
    Path path = n->draw->path;
    int len = path.n;
    if (len && path.v[len - 1].verb == CLOSE) --len;
    if (len < 3 || len > POLY_LIMIT || path.v[0].verb != MOVE) return false;
    p->n = len;
    for (int i = 0; i < len; ++i) {
        if (i && path.v[i].verb != LINE) return false;
        Point q = path.v[i].p, v = map(n->ctm, q.x, q.y);
        if (!(fabs(v.x) < 1e7 && fabs(v.y) < 1e7)) return false;
        p->v[i] = v;
    }
    // Every directed edge must support the entire polygon on one
    // side. This rejects self-intersecting polygons with equal turns.
    int side = 0;
    for (int i = 0; i < len; ++i) {
        Point u = p->v[i], v = p->v[i + 1 < len ? i + 1 : 0];
        for (int j = 0; j < len; ++j) {
            if (j == i || j == (i + 1) % len) continue;
            Point z = p->v[j];
            double d = (v.x - u.x) * (z.y - u.y) - (v.y - u.y) * (z.x - u.x);
            if (!d || d * side < 0) return false;
            side = d > 0 ? 1 : -1;
        }
    }
    for (const Clip *c = n->clips; c; c = c->parent) {
        Box rect;
        Matrix inv;
        if (!path_box(c->path, &rect) || !invert(c->ctm, &inv)) return false;
        if (contains(rect, mapped_box(inv, n->bounds))) continue;
        if (!limit_polygon(p, inv, rect)) return false;
    }
    return limit_polygon(p, IDENTITY, n->bounds);
}

// Between consecutive crossings of a horizontal line the same paints
// cover the same region. Composite these constant intervals before
// averaging, so that coincident edges in different groups stay aligned.
typedef struct {
    double l, r;
    BlendPixel color;
} Segment;

typedef struct {
    Frame *im;
    Window win;
    const Sequence *seq;
    int *active;
    int depth, width;
    Segment *work;
    BlendPixel *pixels;
    bool paper, oblique;
    Blend mode;
    size_t rows;
} Sweep;

// A constant mask need not occupy a surface. Require one solid mark
// covering the entire sampling window, including all clips. Reuse the
// normal mask transfer and leave the plan intact if the sweep fails.
static bool sweep_opacity(Node *n)
{
    n->opacity = (float)n->ink.alpha;
    const Mask *m = n->mask;
    if (!m) return true;
    const Node *p = m->marks.first;
    if (!p || p->next || !p->rectangle || p->clips || p->mask || p->ink.mode != NORMAL ||
        !contains(p->bounds, frame_box(n->win)) || (m->transfer && m->transfer->type == 4))
        return false;
    Color c = p->ink.color;
    BlendPixel ink = scale((BlendPixel){c.r, c.g, c.b, 1}, (float)p->ink.alpha);
    if (m->gray) ink.r = ink.g = ink.b = luminance(ink);
    n->opacity *= value(m, ink);
    return true;
}

static bool outlines(Plan *plan, Sequence *seq, Sweep *s, int depth)
{
    if (depth > s->depth) s->depth = depth;
    int siblings = 0;
    for (Node *n = seq->first; n; n = n->next) {
        // Merges are linear in the active runs of both operands.
        // Bound repeated visits to a wide sequence and deep nesting.
        if (!sweep_opacity(n) || ++siblings > 32) return false;
        s->rows += n->win.h;
        if (s->rows > (1u << 22)) return false;
        if (n->children.first) {
            if (!n->draw->child->isolated && n->children.dependent) return false;
            if (!outlines(plan, &n->children, s, depth + 1)) return false;
        } else {
            Polygon p;
            if (n->pattern || n->tile || n->draw->kind != FILL || !polygon(n, &p)) return false;
            if (!n->rectangle || n->clips) s->oblique = true;
            Point *v = take(&plan->arena, p.n ? p.n : 1, sizeof *v);
            if (!v) return false;
            memcpy(v, p.v, (size_t)p.n * sizeof *v);
            n->vertices = v;
            n->count = p.n;
            int y = n->win.y - s->win.y;
            if (y < 0 || n->win.h > s->win.h - y) return false;
            ++s->active[y];
            --s->active[y + n->win.h];
        }
    }
    return true;
}

static int crossing(Segment *segment, const Node *n, double y)
{
    int len = n->count;
    if (len < 3) return 0;
    Point prev = n->vertices[len - 1];
    double left = INFINITY, right = -INFINITY;
    for (int i = 0; i < len; ++i) {
        Point v = n->vertices[i];
        if ((prev.y <= y) != (v.y <= y)) {
            double x = prev.x + (v.x - prev.x) * ((y - prev.y) / (v.y - prev.y));
            if (x < left) left = x;
            if (x > right) right = x;
        }
        prev = v;
    }
    if (left >= right) return 0;
    Color c = n->ink.color;
    *segment = (Segment){left, right, {c.r, c.g, c.b, 1}};
    return 1;
}

// Segments always have full shape. A knockout replaces the overlap
// even when its source opacity is zero.
static int combine(Segment *out, Segment *a, int na, Segment *b, int nb, Blend mode, bool knockout)
{
    int count = 0;
    while (na && nb) {
        if (a->r <= b->l) {
            out[count++] = *a++;
            --na;
            continue;
        }
        if (b->r <= a->l) {
            out[count++] = *b++;
            --nb;
            continue;
        }
        if (a->l < b->l) out[count++] = (Segment){a->l, b->l, a->color};
        if (b->l < a->l) out[count++] = (Segment){b->l, a->l, b->color};
        double x = a->r < b->r ? a->r : b->r;
        BlendPixel p = knockout ? b->color : blend_over(a->color, b->color, mode);
        out[count++] = (Segment){a->l > b->l ? a->l : b->l, x, p};
        if (a->r == x) {
            ++a;
            --na;
        } else a->l = x;
        if (b->r == x) {
            ++b;
            --nb;
        } else b->l = x;
    }
    if (na) memcpy(out + count, a, (size_t)na * sizeof *a);
    if (nb) memcpy(out + count, b, (size_t)nb * sizeof *b);
    return count + na + nb;
}

static int intervals(const Sequence *seq, double y, bool knockout, Segment *buf, int stride, Segment **result)
{
    Segment *dst = buf, *next = buf + stride;
    int count = 0;
    for (const Node *n = seq->first; n; n = n->next) {
        if (y < n->bounds.y0 || y >= n->bounds.y1) continue;
        Segment one, *src = &one;
        int len = n->children.first
                      ? intervals(&n->children, y, n->draw->child->knockout, buf + 2 * stride, stride, &src)
                      : crossing(&one, n, y);
        if (!len) continue;
        if (n->opacity != 1)
            for (int i = 0; i < len; ++i) src[i].color = scale(src[i].color, n->opacity);
        if (!count) {
            if (len == 1) *dst = *src;
            else memcpy(dst, src, (size_t)len * sizeof *dst);
            count = len;
        } else if (dst[count - 1].r <= src->l) {
            if (len == 1) dst[count] = *src;
            else memcpy(dst + count, src, (size_t)len * sizeof *dst);
            count += len;
        } else {
            count = combine(next, dst, count, src, len, n->ink.mode, knockout);
            Segment *t = next;
            next = dst;
            dst = t;
        }
    }
    *result = dst;
    return count;
}

static inline void crossing_delta(BlendPixel *delta, double x, int w, BlendPixel v)
{
    x = x < 0 ? 0 : x > w ? w : x;
    int i = (int)x;
    float t = (float)(x - i);
    delta[i] = sum(delta[i], scale(v, 1 - t));
    delta[i + 1] = sum(delta[i + 1], scale(v, t));
}

// Integrate x exactly along each scanline. A symmetric midpoint rule
// in y preserves the first moment without biasing translations.
enum { LINES = 6 };
static bool sweep_row(void *arg, int j, int slot)
{
    Sweep *s = arg;
    Window w = s->win;
    Segment *buf = s->work + (size_t)slot * s->width * 2 * s->depth;
    BlendPixel *delta = s->pixels + (size_t)slot * (w.w + 2);
    memset(delta, 0, (size_t)(w.w + 2) * sizeof *delta);
    for (int k = 0; k < LINES; ++k) {
        double y = w.y + j + (k + .5) / LINES;
        Segment *out;
        int count = intervals(s->seq, y, false, buf, s->width, &out);
        for (int i = 0; i < count; ++i) {
            BlendPixel p = out[i].color;
            if (i && out[i - 1].r == out[i].l) p = sum(p, scale(out[i - 1].color, -1));
            crossing_delta(delta, out[i].l - w.x, w.w, p);
            if (i + 1 == count || out[i + 1].l != out[i].r)
                crossing_delta(delta, out[i].r - w.x, w.w, scale(out[i].color, -1));
        }
    }
    Byte *q = s->im->data + 3 * ((size_t)(w.y + j) * s->im->w + w.x);
    BlendPixel a = {0};
    for (int x = 0; x < w.w; ++x, q += 3) {
        a = sum(a, delta[x]);
        BlendPixel p = scale(a, 1.f / LINES);
        if (s->mode != NORMAL) {
            BlendPixel bg = {q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1};
            p = blend_over(bg, p, s->mode);
        }
        float k = (1 - p.a) / 255;
        q[0] = channel(p.r + k * (s->paper ? 255 : q[0]));
        q[1] = channel(p.g + k * (s->paper ? 255 : q[1]));
        q[2] = channel(p.b + k * (s->paper ? 255 : q[2]));
    }
    return true;
}

static bool sweep(Plan *plan, Frame *im, Sequence *seq, Window w, bool paper)
{
    if (!area(w) || plan->visits < 32768 || !plan->edges || plan->edges < area(w) / 4) return false;
    Sweep s = {.win = w, .seq = seq, .im = im, .paper = paper};
    if (!paper && seq->dependent) {
        // For a fixed, opaque backdrop these modes are affine in the
        // premultiplied source. Overlay's branch depends only on the
        // backdrop. Apply the mode once after integrating the group.
        const Node *root = seq->first;
        if (!root || root->next || !root->children.first || !root->draw->child->isolated) return false;
        s.mode = root->ink.mode;
        if (s.mode != MULTIPLY && s.mode != SCREEN && s.mode != OVERLAY && s.mode != EXCLUSION) return false;
    }
    s.active = take(&plan->arena, w.h + 1, sizeof(int));
    if (!s.active) return false;
    memset(s.active, 0, (size_t)(w.h + 1) * sizeof(int));
    if (!outlines(plan, seq, &s, 1) || !s.oblique) return false;
    int active = 0;
    for (int i = 0; i < w.h; ++i) {
        active += s.active[i];
        if (active * 2 > s.width) s.width = active * 2;
    }
    // Each active polygon contributes at most two endpoints. Every
    // output endpoint comes from one of the inputs, at every depth.
    Pool *pool = file_pool(plan->file);
    int threads = pool_threads(pool);
    size_t cells = (size_t)s.width * 2 * s.depth * threads;
    if (!cells || cells > (1u << 26) / sizeof(Segment) || (size_t)(w.w + 2) * threads > (1u << 24) / sizeof(BlendPixel))
        return false;
    s.work = mem_new(cells, sizeof(Segment));
    s.pixels = mem_new((size_t)(w.w + 2) * threads, sizeof(BlendPixel));
    bool ok = s.work && s.pixels && parallel(pool, w.h, sweep_row, &s);
    mem_free(s.work);
    mem_free(s.pixels);
    return ok;
}

static Box enlarged(Box b, int zoom) { return (Box){b.x0 * zoom, b.y0 * zoom, b.x1 * zoom, b.y1 * zoom}; }

// At high edge densities several different colors can share one pixel.
// Integrating their individual areas before blending loses correlations.
// Subdivide the pixel and integrate the paths on each subrectangle. Use
// the same subdivision in every dependent group and its masks. Hairlines
// must stay one device pixel wide.
static void subdivide(Sequence *seq, int zoom)
{
    Matrix mat = {zoom, 0, 0, zoom, 0, 0};
    seq->bounds = enlarged(seq->bounds, zoom);
    for (Node *n = seq->first; n; n = n->next) {
        n->ctm = concat(mat, n->ctm);
        n->bounds = enlarged(n->bounds, zoom);
        n->win = window(n->bounds);
        if (n->mask) {
            // Mask contents were clipped to the enclosing pixel window.
            // The object itself may occupy a smaller refined window.
            Window *w = &n->mask->win;
            w->x *= zoom;
            w->y *= zoom;
            w->w *= zoom;
            w->h *= zoom;
            subdivide(&n->mask->marks, zoom);
        }
        if (n->children.first) subdivide(&n->children, zoom);
    }
}

static int refine(const Plan *plan, Sequence *seq, Window *w, bool detail)
{
    size_t cells = area(*w);
    if (plan->fixed_grid || !plan->edges) return 1;
    if (plan->samples && (!plan->image_edges || plan->samples > (1u << 22))) return 1;
    int zoom = plan->image_edges || plan->edges >= cells / 4 ? 3 : detail ? 2 : 1;
    while (zoom > 1 && ((cells + plan->visits) * zoom * zoom > (1u << 26) || cells * zoom * zoom > (1u << 22))) --zoom;
    if (zoom > 1) {
        subdivide(seq, zoom);
        *w = (Window){w->x * zoom, w->y * zoom, w->w * zoom, w->h * zoom};
    }
    return zoom;
}

// Between consecutive rectangle edges every sample sees the same
// paints in the same order. Keep a separate cell for each partly
// covered pixel. The mask, any initial backdrop and every nested
// group must agree on the partition before we can coalesce a run.
typedef struct {
    Window full;
    int *x, *y;
} Grid;

static bool boundaries(const Sequence *seq, Grid *g)
{
    Window w = g->full;
    for (const Node *n = seq->first; n; n = n->next) {
        if (n->clips || (!n->rectangle && !n->children.first)) return false;
        int l = n->win.x - w.x, r = l + n->win.w;
        int t = n->win.y - w.y, b = t + n->win.h;
        if (l < 0 || l >= r || r > w.w || t < 0 || t >= b || b > w.h) return false;
        g->x[l] = 1;
        g->x[r] = 1;
        g->y[t] = 1;
        g->y[b] = 1;
        if (n->bounds.x0 > w.x + l) g->x[l + 1] = 1;
        if (n->bounds.x1 < w.x + r) g->x[r - 1] = 1;
        if (n->bounds.y0 > w.y + t) g->y[t + 1] = 1;
        if (n->bounds.y1 < w.y + b) g->y[b - 1] = 1;
        if (n->children.first && !boundaries(&n->children, g)) return false;
        if (n->mask) {
            Window v = n->mask->win;
            l = v.x - w.x;
            r = l + v.w;
            t = v.y - w.y;
            b = t + v.h;
            if (l < 0 || l >= r || r > w.w || t < 0 || t >= b || b > w.h) return false;
            g->x[l] = 1;
            g->x[r] = 1;
            g->y[t] = 1;
            g->y[b] = 1;
            if (!boundaries(&n->mask->marks, g)) return false;
        }
    }
    return true;
}

static Window remap_window(Window v, const Grid *g)
{
    int l = v.x - g->full.x, t = v.y - g->full.y;
    return (Window){g->x[l], g->y[t], g->x[l + v.w] - g->x[l], g->y[t + v.h] - g->y[t]};
}

static void remap_sequence(Sequence *seq, const Grid *g)
{
    for (Node *n = seq->first; n; n = n->next) {
        Window v = n->win, u = remap_window(v, g);
        n->bounds.x0 += u.x - v.x;
        n->bounds.y0 += u.y - v.y;
        n->bounds.x1 += u.x + u.w - v.x - v.w;
        n->bounds.y1 += u.y + u.h - v.y - v.h;
        n->win = u;
        if (n->mask) {
            n->mask->win = remap_window(n->mask->win, g);
            remap_sequence(&n->mask->marks, g);
        }
        if (n->children.first) remap_sequence(&n->children, g);
    }
}

static void coalesce(Plan *plan, Sequence *seq, Window *win, Grid *out, const Frame *bg, int zoom)
{
    Window w = *win;
    // A sparse page can still need a full-sized transparent surface.
    // Only the backdrop check below scans the original pixels.
    if (w.w < 2 || w.h < 2 || (bg && plan->visits < area(w) / (zoom * zoom))) return;
    int *cuts = take(&plan->arena, w.w + w.h + 2, sizeof *cuts);
    if (!cuts) return;
    memset(cuts, 0, (size_t)(w.w + w.h + 2) * sizeof *cuts);
    Grid g = {w, cuts, cuts + w.w + 1};
    if (!boundaries(seq, &g)) return;
    if (bg) {
        for (int j = 0; j < w.h; j += zoom) {
            const Byte *q = bg->data + 3 * ((size_t)((j + w.y) / zoom) * bg->w + w.x / zoom);
            if (j && memcmp(q, q - 3 * bg->w, (size_t)3 * (w.w / zoom))) g.y[j] = 1;
            for (int i = zoom; i < w.w; i += zoom, q += 3)
                if (q[0] != q[3] || q[1] != q[4] || q[2] != q[5]) g.x[i] = 1;
        }
    }
    g.x[0] = 0;
    g.x[w.w] = 1;
    g.y[0] = 0;
    g.y[w.h] = 1;
    for (int i = 1; i <= w.w; ++i) g.x[i] += g.x[i - 1];
    for (int j = 1; j <= w.h; ++j) g.y[j] += g.y[j - 1];
    if ((size_t)g.x[w.w] * g.y[w.h] > area(w) / 2) return;
    remap_sequence(seq, &g);
    *win = remap_window(w, &g);
    *out = g;
}

static void finish_rows(Frame *im, const Surface *page, int zoom, const Grid *g, int row0, int row1)
{
    Window w = g && g->x ? g->full : page->win;
    for (int j = row0; j < row1; j += zoom) {
        Byte *q = im->data + 3 * ((size_t)((w.y + j) / zoom) * im->w + w.x / zoom);
        if (g && g->y && zoom == 1 && j > row0 && g->y[j] == g->y[j - 1]) {
            memcpy(q, q - 3 * im->w, (size_t)3 * w.w);
            continue;
        }
        const Cell *cells = row(page, page->win.x, g && g->y ? g->y[j] : w.y + j);
        for (int i = 0; i < w.w; i += zoom, q += 3) {
            BlendPixel p = cells[g && g->x ? g->x[i] : i].total;
            if (zoom > 1) {
                for (int v = 0; v < zoom; ++v) {
                    const Cell *line = g && g->y ? row(page, 0, g->y[j + v]) : cells + v * w.w;
                    for (int u = !v; u < zoom; ++u) p = sum(p, line[g && g->x ? g->x[i + u] : i + u].total);
                }
                p = scale(p, 1.f / (zoom * zoom));
            }
            float white = 1 - p.a;
            q[0] = channel(p.r + white);
            q[1] = channel(p.g + white);
            q[2] = channel(p.b + white);
        }
    }
}

typedef struct {
    Frame *im;
    const Surface *page;
    const Grid *g;
    int zoom, chunk;
} FinishJob;

static bool finish_band_job(void *ctx, int band, int slot)
{
    (void)slot;
    const FinishJob *fj = ctx;
    Window w = fj->g && fj->g->x ? fj->g->full : fj->page->win;
    int r0 = band * fj->chunk;
    int r1 = r0 + fj->chunk < w.h ? r0 + fj->chunk : w.h;
    finish_rows(fj->im, fj->page, fj->zoom, fj->g, r0, r1);
    return true;
}

static void finish(Pool *pool, Frame *im, Surface *page, int zoom, const Grid *g)
{
    Window w = g->x ? g->full : page->win;
    if (!pool || area(w) < 65536 || w.h < 32 * zoom) {
        finish_rows(im, page, zoom, g, 0, w.h);
        return;
    }
    int chunk = 32 * zoom;
    FinishJob fj = {.im = im, .page = page, .g = g, .zoom = zoom, .chunk = chunk};
    (void)parallel(pool, (w.h + chunk - 1) / chunk, finish_band_job, &fj);
}

// ---- L2-cache-sized parallel strip compositor ---------------------------
// Each worker processes disjoint horizontal strips using reusable per-thread
// Cell/RGB/bit buffers, avoiding full-page 288+ MiB allocations and DRAM spills.
// Strips without blends, masks, groups, shadings, or non-rectangular clips on
// a white page bypass Cell compositing and paint directly into RGB.

enum { MAX_STRIP_SLOTS = 64, MAX_STRIP_CALC = 64 };

typedef enum { STRIP_PAGE, STRIP_FORM, STRIP_OVER } StripMode;

typedef struct {
    Cell *cells[MAX_STRIP_SLOTS];
    size_t cells_cap[MAX_STRIP_SLOTS];
    Byte *black, *white, *coverage;
    size_t rgb_cap;
    BlendPixel *tile;
    size_t tile_cap;
    uint64_t *bits, *other;
    size_t bits_cap;
    Registers *regs[MAX_STRIP_CALC];
    Easel *easel;
} StripScratch;

typedef struct {
    const Plan *plan;
    const Sequence *seq;
    Frame *im;
    const Frame *over_black;
    Window full;
    Window out_win;
    StripMode mode;
    int zoom, strip_out_h, nstrips;
    StripScratch *scratch;
    Byte *before, *changed;  // what was there, and in which strips it is no more
} StripJob;

// The rows of a strip as they were are kept before others take their place, or put back.
static void strip_rows(const StripJob *sj, int idx, bool back)
{
    const Window w = sj->full;
    const int zoom = sj->zoom, high = w.h / zoom, first = idx * sj->strip_out_h;
    const size_t bytes = 3 * (size_t)(w.w / zoom), stride = 3 * (size_t)sj->im->w;
    for (int y = first; y < high && y < first + sj->strip_out_h; ++y) {
        Byte *now = sj->im->data + (size_t)(w.y / zoom + y) * stride + 3 * (size_t)(w.x / zoom),
             *kept = sj->before + (size_t)y * bytes;
        if (back) memcpy(now, kept, bytes);
        else memcpy(kept, now, bytes);
    }
}

static inline Window intersect_win(Window a, Window b)
{
    int x0 = a.x > b.x ? a.x : b.x;
    int y0 = a.y > b.y ? a.y : b.y;
    int x1 = a.x + a.w < b.x + b.w ? a.x + a.w : b.x + b.w;
    int y1 = a.y + a.h < b.y + b.h ? a.y + a.h : b.y + b.h;
    if (x1 <= x0 || y1 <= y0) return (Window){0, 0, 0, 0};
    return (Window){x0, y0, x1 - x0, y1 - y0};
}

static inline Window union_win(Window a, Window b)
{
    if (a.w <= 0 || a.h <= 0) return b;
    if (b.w <= 0 || b.h <= 0) return a;
    int x0 = a.x < b.x ? a.x : b.x;
    int y0 = a.y < b.y ? a.y : b.y;
    int x1 = a.x + a.w > b.x + b.w ? a.x + a.w : b.x + b.w;
    int y1 = a.y + a.h > b.y + b.h ? a.y + a.h : b.y + b.h;
    return (Window){x0, y0, x1 - x0, y1 - y0};
}

static void prepare_strips_seq(Plan *plan, Sequence *seq, int zoom, int slot_depth)
{
    if (plan->strip_unsafe) return;
    if (slot_depth > plan->max_slots) plan->max_slots = slot_depth;
    if (slot_depth >= MAX_STRIP_SLOTS) {
        plan->strip_unsafe = true;
        return;
    }
    for (Node *n = seq->first; n && !plan->strip_unsafe; n = n->next) {
        if (n->children.first) {
            const Program *p = n->draw->child;
            if (p->isolated) {
                Obj group = get(plan->file, p->object, "Group");
                n->group_rgb = name(get(plan->file, group, "CS"), "DeviceRGB");
            }
            prepare_strips_seq(plan, &n->children, zoom, slot_depth + 1);
        } else if (n->tile) {
            plan->strip_unsafe = true;
        } else if (n->draw->kind == IMAGE) {
            Placed dummy = {n->draw, n->ctm, IDENTITY, n->bounds};
            bool opq = false;
            n->plane = image_prepare_plane(plan->file, &dummy, &plan->images, &opq);
            n->plane_opaque = opq;
            if (!n->plane) plan->strip_unsafe = true;
        } else if (n->pattern || n->draw->kind == SHADING) {
            Obj d = n->pattern ? n->ink.pattern->shading : n->draw->resource;
            Gradient g;
            if (!(n->pattern && field(d, "Background").kind) &&
                invert(n->pattern ? *n->pattern : n->ctm, &n->grad_inv) && gradient_load(&g, plan->file, d)) {
                n->gradient = take(&plan->arena, 1, sizeof *n->gradient);
                if (n->gradient) *n->gradient = g;
                else plan->strip_unsafe = true;
            } else if (n->win.x >= 0 && n->win.y >= 0) {
                Draw dd = *n->draw;
                dd.ink = (Ink){.alpha = 1};
                dd.clip = n->clips;
                Placed op = {&dd, n->ctm, (Matrix){zoom, 0, 0, zoom, 0, 0}, n->bounds};
                Matrix ctm = n->pattern ? *n->pattern : n->ctm;
                ShadeStrip *ss = shade_strip_prepare(plan->file, &op, d, ctm, n->pattern != NULL, n->win.x + n->win.w,
                                                     n->win.y + n->win.h);
                if (ss) {
                    n->shade_strip = ss;
                    n->shade_next = plan->shade_nodes;
                    plan->shade_nodes = n;
                } else {
                    plan->strip_unsafe = true;
                }
            } else {
                plan->strip_unsafe = true;
            }
        }
        if (!plan->strip_unsafe && n->mask) {
            Mask *mk = n->mask;
            int mslot = n->children.first ? slot_depth + 1 : slot_depth;
            if (mslot >= MAX_STRIP_SLOTS) {
                plan->strip_unsafe = true;
                break;
            }
            mk->active_win = mk->marks.first ? intersect_win(mk->win, window(mk->marks.bounds)) : (Window){0, 0, 0, 0};
            BlendPixel oob_cell = !mk->isolated ? mk->background : (BlendPixel){0, 0, 0, 0};
            if (mk->transfer && mk->transfer->type == 4) {
                if (plan->ncalc >= MAX_STRIP_CALC) {
                    plan->strip_unsafe = true;
                    break;
                }
                Function *fn = mark_calculator(plan->file, mk->transfer->calculator, 1);
                if (!fn) {
                    plan->strip_unsafe = true;
                    break;
                }
                plan->cost += area(mk->win) * ((size_t)function_cost(fn) + 1);
                if (plan->cost > (1u << 29)) {
                    function_drop(fn);
                    plan->strip_unsafe = true;
                    break;
                }
                Registers *reg = registers_new(fn);
                double ox[1] = {mask_input(mk, oob_cell)}, oy[1] = {0}, orgb[1][3];
                bool ev_ok = reg && evaluate(fn, reg, ox, oy, 1, orgb);
                registers_drop(reg);
                if (!ev_ok) {
                    function_drop(fn);
                    plan->strip_unsafe = true;
                    break;
                }
                mk->oob_q = (float)fmax(0, fmin(1, orgb[0][0]));
                mk->calc_fn = fn;
                mk->calc_idx = plan->ncalc++;
                mk->calc_next = plan->calc_masks;
                plan->calc_masks = mk;
            } else {
                mk->oob_q = value(mk, oob_cell);
            }
            prepare_strips_seq(plan, &mk->marks, zoom, mslot + 1);
        }
    }
}

static Cell *strip_ensure_cells(StripScratch *sc, int depth, size_t count)
{
    if (sc->cells_cap[depth] < count) {
        mem_free(sc->cells[depth]);
        sc->cells[depth] = mem_new(count, sizeof(Cell));
        sc->cells_cap[depth] = sc->cells[depth] ? count : 0;
    }
    if (sc->cells[depth]) memset(sc->cells[depth], 0, count * sizeof(Cell));
    return sc->cells[depth];
}

static bool strip_ensure_rgb(StripScratch *sc, size_t count, bool need_black, bool need_white, bool need_cov)
{
    if (sc->rgb_cap < count) {
        mem_free(sc->black);
        mem_free(sc->white);
        mem_free(sc->coverage);
        sc->black = sc->white = sc->coverage = NULL;
        sc->rgb_cap = count;
    }
    if (need_black && !sc->black && !(sc->black = mem_new(sc->rgb_cap, 3))) return false;
    if (need_white && !sc->white && !(sc->white = mem_new(sc->rgb_cap, 3))) return false;
    if (need_cov && !sc->coverage && !(sc->coverage = mem_new(sc->rgb_cap, 3))) return false;
    return true;
}

static bool strip_ensure_tile(StripScratch *sc, size_t count)
{
    if (sc->tile_cap < count) {
        mem_free(sc->tile);
        sc->tile = mem_new(count, sizeof(BlendPixel));
        sc->tile_cap = sc->tile ? count : 0;
        if (!sc->tile_cap) return false;
    }
    return true;
}

static bool strip_ensure_bits(StripScratch *sc, size_t count)
{
    if (sc->bits_cap < count) {
        mem_free(sc->bits);
        mem_free(sc->other);
        sc->bits = mem_new(count, sizeof(uint64_t));
        sc->other = mem_new(count, sizeof(uint64_t));
        sc->bits_cap = (sc->bits && sc->other) ? count : 0;
        if (!sc->bits_cap) return false;
    }
    return true;
}

static bool strip_init_surface(StripScratch *sc, int depth, Surface *s, Window w)
{
    size_t n = area(w);
    s->win = w;
    s->cells = strip_ensure_cells(sc, depth, n);
    if (!s->cells) return false;
    if (s->initial) {
        for (int j = 0; j < w.h; ++j) {
            Cell *p = row(s, w.x, j + w.y);
            const Cell *in = row(s->initial, w.x, j + w.y);
            for (int i = 0; i < w.w; ++i) p[i].total = in[i].total;
        }
    } else if (s->background.a) {
        for (size_t i = 0; i < n; ++i) s->cells[i].total = s->background;
    }
    return true;
}

static bool strip_calculate(StripScratch *sc, Surface *s, const Mask *m)
{
    Registers *reg = sc->regs[m->calc_idx];
    if (!reg) {
        reg = registers_new(m->calc_fn);
        if (!reg) return false;
        sc->regs[m->calc_idx] = reg;
    }
    size_t count = area(s->win);
    double x[FUNC_LANES], y[FUNC_LANES] = {0}, rgb[FUNC_LANES][3];
    bool has_last = false;
    double last_x = 0;
    float last_out = 0;
    for (size_t i = 0; i < count; i += FUNC_LANES) {
        int n = count - i < FUNC_LANES ? (int)(count - i) : FUNC_LANES;
        Cell *cells = s->cells + i;
        double x0 = mask_input(m, cells[0].total);
        bool same = true;
        for (int j = 1; j < n; ++j) {
            if (mask_input(m, cells[j].total) != x0) {
                same = false;
                break;
            }
        }
        if (same) {
            if (!has_last || x0 != last_x) {
                x[0] = x0;
                if (!evaluate(m->calc_fn, reg, x, y, 1, rgb)) return false;
                last_x = x0;
                last_out = (float)fmax(0, fmin(1, rgb[0][0]));
                has_last = true;
            }
            for (int j = 0; j < n; ++j) cells[j].total.a = last_out;
        } else {
            for (int j = 0; j < n; ++j) x[j] = mask_input(m, cells[j].total);
            if (!evaluate(m->calc_fn, reg, x, y, n, rgb)) return false;
            for (int j = 0; j < n; ++j) cells[j].total.a = (float)fmax(0, fmin(1, rgb[j][0]));
            last_x = x[n - 1];
            last_out = cells[n - 1].total.a;
            has_last = true;
        }
    }
    return true;
}

static bool strip_image_source(Merge *m, StripScratch *sc, Window sw, int zoom)
{
    const Node *n = m->node;
    size_t sz = area(sw);
    bool need_white = n->image_alpha && (n->stencil || !n->plane_opaque);
    if (!strip_ensure_rgb(sc, sz, true, need_white, false)) return false;
    Draw d = *n->draw;
    d.ink = (Ink){.alpha = 1, .color = n->ink.color};
    d.clip = n->clips;
    Box b = intersect(n->bounds, frame_box(sw));
    b.x0 -= sw.x;
    b.x1 -= sw.x;
    b.y0 -= sw.y;
    b.y1 -= sw.y;
    Placed image = {&d, local(n->ctm, sw), local((Matrix){zoom, 0, 0, zoom, 0, 0}, sw), b};
    m->black = sc->black;
    memset(m->black, 0, sz * 3);
    Frame out = {.data = m->black, .w = sw.w, .h = sw.h};
    if (!image_draw_plane(&out, &image, n->plane)) return false;
    if (!need_white) return true;
    m->white = sc->white;
    memset(m->white, 255, sz * 3);
    out.data = m->white;
    return image_draw_plane(&out, &image, n->plane);
}

static bool strip_raster(Merge *m, StripScratch *sc, Window sw, int zoom)
{
    const Node *n = m->node;
    const Draw *d = n->draw;
    size_t sz = area(sw);
    Matrix ctm = local(n->ctm, sw);
    if (!n->clips) {
        if (n->rectangle || d->kind == SHADING) return true;
        if (!strip_ensure_rgb(sc, sz, false, false, true)) return false;
        m->coverage = sc->coverage;
        memset(m->coverage, 0, sz * 3);
        Frame dest = {.data = m->coverage, .w = sw.w, .h = sw.h};
        Draw white = *d;
        white.ink = (Ink){.alpha = 1, .color = {1, 1, 1}};
        white.clip = NULL;
        Box b = intersect(n->bounds, frame_box(sw));
        b.x0 -= sw.x;
        b.x1 -= sw.x;
        b.y0 -= sw.y;
        b.y1 -= sw.y;
        Placed op = {&white, ctm, IDENTITY, b};
        return paint_alone(&sc->easel, &dest, &op, 1);
    }
    if (!strip_ensure_bits(sc, sz)) return false;
    m->bits = sc->bits;
    uint64_t *other = sc->other;
    memset(m->bits, 0, sz * sizeof *m->bits);
    Builder outline = {0};
    bool ok;
    if (d->kind == STROKE)
        ok = stroke_outline(&outline, d->path, ctm, d->pen, .01) &&
             mark_coverage(m->bits, sw.w, sw.h, view_path(&outline), IDENTITY, false);
    else if (d->kind == FILL) ok = mark_coverage(m->bits, sw.w, sw.h, d->path, ctm, d->even);
    else {
        memset(m->bits, 255, sz * sizeof *m->bits);
        ok = true;
    }
    const Clip *c = n->clips;
    Clip box;
    if (ok && !contains(n->bounds, frame_box(sw))) {
        outline.n = 0;
        Box b = intersect(n->bounds, frame_box(sw));
        ok = rectangle(&outline, b.x0 - sw.x, b.y0 - sw.y, b.x1 - b.x0, b.y1 - b.y0);
        box = clip_within(c, view_path(&outline), IDENTITY, false);
        c = &box;
    }
    for (; ok && c; c = c->parent) {
        memset(other, 0, sz * sizeof *other);
        Matrix cm = c == &box ? IDENTITY : local(concat((Matrix){zoom, 0, 0, zoom, 0, 0}, c->ctm), sw);
        ok = mark_coverage(other, sw.w, sw.h, c->path, cm, c->even);
        if (ok)
            for (size_t i = 0; i < sz; ++i) m->bits[i] &= other[i];
    }
    clear_path(&outline);
    return ok;
}

static inline BlendPixel strip_blend_over(BlendPixel d, BlendPixel s, Blend mode)
{
    if (s.a <= 0) return d;
    if (d.a <= 0) return s;
    if (mode == NORMAL) {
        float inv = 1.f - s.a;
        return (BlendPixel){s.r + inv * d.r, s.g + inv * d.g, s.b + inv * d.b, s.a + inv * d.a};
    }
    if (mode == SCREEN)
        return (BlendPixel){s.r + d.r - s.r * d.r, s.g + d.g - s.g * d.g, s.b + d.b - s.b * d.b, s.a + d.a - s.a * d.a};
    if (mode == EXCLUSION)
        return (BlendPixel){s.r + d.r - 2 * s.r * d.r, s.g + d.g - 2 * s.g * d.g, s.b + d.b - 2 * s.b * d.b,
                            s.a + d.a - s.a * d.a};
    if (mode == MULTIPLY) {
        float sa = 1.f - s.a, da = 1.f - d.a;
        return (BlendPixel){sa * d.r + da * s.r + s.r * d.r, sa * d.g + da * s.g + s.g * d.g,
                            sa * d.b + da * s.b + s.b * d.b, s.a + sa * d.a};
    }
    if (mode == DIFFERENCE) {
        float sa = 1.f - s.a, da = 1.f - d.a;
        return (BlendPixel){sa * d.r + da * s.r + fabsf(s.r * d.a - d.r * s.a),
                            sa * d.g + da * s.g + fabsf(s.g * d.a - d.g * s.a),
                            sa * d.b + da * s.b + fabsf(s.b * d.a - d.b * s.a), s.a + sa * d.a};
    }
    if (mode == DARKEN || mode == LIGHTEN) {
        float sa = 1.f - s.a, da = 1.f - d.a;
        float lr = s.r * d.a, rr = d.r * s.a;
        float lg = s.g * d.a, rg = d.g * s.a;
        float lb = s.b * d.a, rb = d.b * s.a;
        float mr = mode == DARKEN ? (lr < rr ? lr : rr) : (lr > rr ? lr : rr);
        float mg = mode == DARKEN ? (lg < rg ? lg : rg) : (lg > rg ? lg : rg);
        float mb = mode == DARKEN ? (lb < rb ? lb : rb) : (lb > rb ? lb : rb);
        return (BlendPixel){sa * d.r + da * s.r + mr, sa * d.g + da * s.g + mg, sa * d.b + da * s.b + mb,
                            s.a + sa * d.a};
    }
    return blend_over(d, s, mode);
}

static void merge_strip_win(const Merge *m, Window sw)
{
    const Node *n = m->node;
    const Surface *dst = m->target;
    Color c = n->ink.color;
    BlendPixel solid = {c.r, c.g, c.b, 1};
    bool pure_rect = !m->layer.cells && !m->bits && !m->coverage && !m->tile;
    int x_in0 = 0, x_in1 = 0;
    if (pure_rect) {
        int lo = (int)ceil(n->bounds.x0) - sw.x;
        int hi = (int)floor(n->bounds.x1) - sw.x;
        if (lo < 0) lo = 0;
        if (hi > sw.w) hi = sw.w;
        if (lo < hi) {
            x_in0 = lo;
            x_in1 = hi;
        }
    }
    bool has_mask = n->mask != NULL;
    float base_alpha = (float)n->ink.alpha;
    float oob_alpha = has_mask ? base_alpha * n->mask->oob_q : base_alpha;
    int mx0 = m->mask.cells ? m->mask.win.x : 0;
    int mx1 = m->mask.cells ? m->mask.win.x + m->mask.win.w : 0;
    int my0 = m->mask.cells ? m->mask.win.y : 0;
    int my1 = m->mask.cells ? m->mask.win.y + m->mask.win.h : 0;
    bool fast_solid_normal = pure_rect && !m->black && !m->gradient && !m->mask.cells && !dst->knockout &&
                             !dst->fractional && !dst->gray && n->ink.mode == NORMAL;
    if (fast_solid_normal) {
        if (oob_alpha <= 0.f) return;
        BlendPixel sa_full = scale(solid, oob_alpha);
        float inv_full = 1.f - sa_full.a;
        for (int j = 0; j < sw.h; ++j) {
            int y = j + sw.y;
            Cell *d = row(dst, sw.x, y);
            float height = (float)(fmin(n->bounds.y1, y + 1.) - fmax(n->bounds.y0, y));
            if (height <= 0.f) continue;
            bool full_h = height >= 1.f - 1e-6f;
            for (int i = 0; i < sw.w; ++i, ++d) {
                if (full_h && i >= x_in0 && i < x_in1) {
                    if (d->total.a <= 0.f) d->total = sa_full;
                    else {
                        d->total.r = sa_full.r + inv_full * d->total.r;
                        d->total.g = sa_full.g + inv_full * d->total.g;
                        d->total.b = sa_full.b + inv_full * d->total.b;
                        d->total.a = sa_full.a + inv_full * d->total.a;
                    }
                    d->alpha = sa_full.a + inv_full * d->alpha;
                    d->shape = 1.f;
                } else {
                    int x = sw.x + i;
                    float shape = (i >= x_in0 && i < x_in1)
                                      ? height
                                      : height * (float)(fmin(n->bounds.x1, x + 1.) - fmax(n->bounds.x0, x));
                    if (shape <= 0.f) continue;
                    BlendPixel s = scale(sa_full, shape);
                    float inv = 1.f - s.a;
                    if (d->total.a <= 0.f) d->total = s;
                    else {
                        d->total.r = s.r + inv * d->total.r;
                        d->total.g = s.g + inv * d->total.g;
                        d->total.b = s.b + inv * d->total.b;
                        d->total.a = s.a + inv * d->total.a;
                    }
                    d->alpha = s.a + inv * d->alpha;
                    d->shape = shape + (1.f - shape) * d->shape;
                }
            }
        }
        return;
    }
    for (int j = 0; j < sw.h; ++j) {
        int y = j + sw.y;
        Cell *d = row(dst, sw.x, y);
        const Cell *src = m->layer.cells ? row(&m->layer, sw.x, y) : NULL;
        const Cell *bg = dst->knockout && dst->initial ? row(dst->initial, sw.x, y) : NULL;
        const Cell *base = m->layer.initial ? row(m->layer.initial, sw.x, y) : NULL;
        const Cell *mask = (m->mask.cells && y >= my0 && y < my1) ? row(&m->mask, mx0, y) : NULL;
        float height = (float)(fmin(n->bounds.y1, y + 1.) - fmax(n->bounds.y0, y));
        for (int i = 0; i < sw.w; ++i, ++d) {
            BlendPixel s;
            float shape;
            if (src) {
                shape = src[i].shape;
                if (!shape) continue;
                s = src[i].total;
                if (base || m->layer.background.a) {
                    BlendPixel initial = base ? base[i].total : m->layer.background;
                    s = sum(s, scale(initial, src[i].alpha - 1));
                    s.a = src[i].alpha;
                    s.r = fminf(s.a, fmaxf(0, s.r));
                    s.g = fminf(s.a, fmaxf(0, s.g));
                    s.b = fminf(s.a, fmaxf(0, s.b));
                }
                if (dst->gray && !m->layer.gray) s.r = s.g = s.b = luminance(s);
            } else if (m->tile) {
                size_t k = (size_t)j * sw.w + i;
                s = m->tile[k];
                shape = s.a;
                if (!shape) continue;
                if (dst->gray) s.r = s.g = s.b = luminance(s);
            } else {
                int x = sw.x + i;
                size_t k = (size_t)j * sw.w + i;
                if (m->bits) shape = __builtin_popcountll(m->bits[k]) * (1.f / 64);
                else if (m->coverage) shape = m->coverage[3 * k] / 255.f;
                else if (i >= x_in0 && i < x_in1) shape = height;
                else shape = height * (float)(fmin(n->bounds.x1, x + 1.) - fmax(n->bounds.x0, x));
                if (!shape) continue;
                if (m->black) {
                    const Byte *p = m->black + 3 * k;
                    float a = shape;
                    if (m->white) {
                        const Byte *t = m->white + 3 * k;
                        a = opacity(p, t);
                        if (n->stencil) shape = a;
                        if (!shape) continue;
                    }
                    s = (BlendPixel){fminf(a, p[0] / 255.f), fminf(a, p[1] / 255.f), fminf(a, p[2] / 255.f), a};
                } else if (m->gradient) {
                    Color rgb;
                    if (!gradient_sample(m->gradient, map(m->inverse, x + .5, y + .5), &rgb)) continue;
                    s = scale((BlendPixel){rgb.r, rgb.g, rgb.b, 1}, shape);
                } else s = scale(solid, shape);
                if (dst->gray) s.r = s.g = s.b = luminance(s);
            }
            if (dst->fractional || m->layer.fractional) {
                double outer = portion(dst, sw.x + i, y);
                double inner = portion(&m->layer, sw.x + i, y);
                if (inner != outer) {
                    if (!(outer > 0 && inner > 0)) continue;
                    double f = fmin(inner / outer, 1. / shape);
                    s = (BlendPixel){s.r * f, s.g * f, s.b * f, s.a * f};
                    shape *= f;
                }
            }
            int x = sw.x + i;
            float q = !has_mask                       ? base_alpha
                      : (mask && x >= mx0 && x < mx1) ? base_alpha * value(n->mask, mask[x - mx0].total)
                                                      : oob_alpha;
            s = scale(s, q);
            if (dst->knockout) {
                BlendPixel initial = bg ? bg[i].total : dst->background;
                BlendPixel prev = sum(d->total, scale(initial, -1));
                d->total = sum(strip_blend_over(initial, s, n->ink.mode), scale(prev, 1 - shape));
                d->alpha = s.a + (1 - shape) * d->alpha;
            } else {
                d->total = strip_blend_over(d->total, s, n->ink.mode);
                d->alpha = s.a + (1 - s.a) * d->alpha;
            }
            d->shape = shape + (1 - shape) * d->shape;
        }
    }
}

static bool render_strip_seq(Surface *dst, const Sequence *seq, const Node *stop_after, int zoom, Window clip_w,
                             StripScratch *sc, int next_slot, int slot, bool track_shape)
{
    for (const Node *n = seq->first; n; n = n->next) {
        Window sw = intersect_win(n->win, clip_w);
        if (n->mask && n->mask->oob_q == 0.f && !dst->knockout && !track_shape)
            sw = intersect_win(sw, n->mask->active_win);
        if (sw.w > 0 && sw.h > 0) {
            Merge m = {.node = n, .target = dst};
            bool ok = true;
            if (n->children.first) {
                const Program *p = n->draw->child;
                m.layer.knockout = p->knockout;
                m.layer.domain = n->bounds;
                m.layer.fractional = !contains(n->bounds, frame_box(n->win));
                m.layer.gray = dst->gray;
                if (dst->gray && p->isolated && n->group_rgb) m.layer.gray = false;
                if (!p->isolated && n->children.dependent) {
                    m.layer.initial = dst->knockout ? dst->initial : dst;
                    if (!m.layer.initial) m.layer.background = dst->background;
                }
                ok = strip_init_surface(sc, next_slot, &m.layer, sw) &&
                     render_strip_seq(&m.layer, &n->children, NULL, zoom, sw, sc, next_slot + 1, slot, true);
            }
            // Render any soft mask ONLY on active_win (and BEFORE leaf scratch buffers).
            if (ok && n->mask) {
                Window mw = intersect_win(sw, n->mask->active_win);
                if (mw.w > 0 && mw.h > 0) {
                    int mslot = n->children.first ? next_slot + 1 : next_slot;
                    m.mask.gray = n->mask->gray;
                    if (!n->mask->isolated) m.mask.background = n->mask->background;
                    ok = strip_init_surface(sc, mslot, &m.mask, mw) &&
                         render_strip_seq(&m.mask, &n->mask->marks, NULL, zoom, mw, sc, mslot + 1, slot, false);
                    if (ok && n->mask->calc_fn) ok = strip_calculate(sc, &m.mask, n->mask);
                }
            }
            if (ok && !n->children.first) {
                if (n->draw->kind == IMAGE) {
                    ok = strip_image_source(&m, sc, sw, zoom);
                } else if (n->shade_strip) {
                    if (!strip_ensure_tile(sc, area(sw))) return false;
                    m.tile = sc->tile;
                    ok = shade_strip_paint(n->shade_strip, m.tile, slot, sw.x, sw.y, sw.w, sw.h);
                } else {
                    if (n->gradient) {
                        m.gradient = n->gradient;
                        m.inverse = n->grad_inv;
                    }
                    ok = strip_raster(&m, sc, sw, zoom);
                }
            }
            if (!ok) return false;
            merge_strip_win(&m, sw);
        }
        if (n == stop_after) break;
    }
    return true;
}

static inline bool is_plain_leaf(const Node *n)
{
    if (n->ink.mode != NORMAL || n->children.first || n->tile || n->pattern || n->clips || n->ink.pattern ||
        n->shade_strip || n->gradient)
        return false;
    if (n->draw->kind == IMAGE) return n->plane != NULL;
    return (n->draw->kind == FILL || n->draw->kind == STROKE) && n->draw->path.n <= 2500000;
}

static bool paint_direct_range(Easel **easel, Frame *sub, int sy, const Node *first, const Node *stop_after)
{
    Window sw = {0, sy, sub->w, sub->h};
    Draw d_arr[64];
    Placed p_arr[64];
    int bn = 0;
    for (const Node *n = first; n; n = n->next) {
        bool hit = n->win.y < sy + sub->h && n->win.y + n->win.h > sy && n->win.x < sub->w && n->win.x + n->win.w > 0;
        if (hit && is_plain_leaf(n)) {
            double eff_alpha = n->ink.alpha;
            if (n->mask) eff_alpha *= n->mask->oob_q;
            if (eff_alpha > 0.0) {
                Box b = intersect(n->bounds, frame_box(sw));
                if (nonempty(b)) {
                    b.y0 -= sy;
                    b.y1 -= sy;
                    Matrix ctm = n->ctm;
                    ctm.f -= sy;
                    Ink ink = n->ink;
                    ink.alpha = eff_alpha;
                    ink.mask = NULL;
                    if (n->draw->kind == IMAGE) {
                        if (bn) {
                            if (!paint_alone(easel, sub, p_arr, bn)) return false;
                            bn = 0;
                        }
                        Draw d = *n->draw;
                        d.next = NULL;
                        d.ink = ink;
                        d.clip = NULL;
                        Placed op = {&d, ctm, (Matrix){1, 0, 0, 1, 0, -sy}, b};
                        if (!image_draw_plane(sub, &op, n->plane)) return false;
                    } else {
                        if (bn == 64) {
                            if (!paint_alone(easel, sub, p_arr, bn)) return false;
                            bn = 0;
                        }
                        d_arr[bn] = *n->draw;
                        d_arr[bn].next = NULL;
                        d_arr[bn].ink = ink;
                        d_arr[bn].clip = NULL;
                        p_arr[bn] = (Placed){&d_arr[bn], ctm, IDENTITY, b};
                        ++bn;
                    }
                }
            }
        }
        if (n == stop_after) break;
    }
    return !bn || paint_alone(easel, sub, p_arr, bn);
}

static void clear_win(Frame *im, Window r)
{
    if (r.w <= 0 || r.h <= 0) return;
    if (r.x == 0 && r.w == im->w) {
        memset(im->data + (size_t)r.y * im->w * 3, 255, (size_t)r.h * im->w * 3);
        return;
    }
    size_t bytes = (size_t)r.w * 3;
    for (int y = r.y; y < r.y + r.h; ++y) memset(im->data + 3 * ((size_t)y * im->w + r.x), 255, bytes);
}

static void clear_win_outside(Frame *im, Window outer, Window inner)
{
    if (outer.w <= 0 || outer.h <= 0) return;
    inner = intersect_win(inner, outer);
    if (inner.w <= 0 || inner.h <= 0) {
        clear_win(im, outer);
        return;
    }
    clear_win(im, (Window){outer.x, outer.y, outer.w, inner.y - outer.y});
    clear_win(im, (Window){outer.x, inner.y + inner.h, outer.w, (outer.y + outer.h) - (inner.y + inner.h)});
    clear_win(im, (Window){outer.x, inner.y, inner.x - outer.x, inner.h});
    clear_win(im, (Window){inner.x + inner.w, inner.y, (outer.x + outer.w) - (inner.x + inner.w), inner.h});
}

static bool strip_worker(void *ctx, int idx, int slot)
{
    const StripJob *sj = ctx;
    StripScratch *sc = sj->scratch + slot;
    Frame *im = sj->im;
    int zoom = sj->zoom;
    int out_y0, out_y1;
    if (sj->mode == STRIP_PAGE) {
        out_y0 = sj->out_win.y + idx * sj->strip_out_h;
        out_y1 = out_y0 + sj->strip_out_h;
        if (out_y1 > sj->out_win.y + sj->out_win.h) out_y1 = sj->out_win.y + sj->out_win.h;
    } else {
        int base_y = sj->full.y / zoom;
        int end_y = (sj->full.y + sj->full.h) / zoom;
        out_y0 = base_y + idx * sj->strip_out_h;
        out_y1 = out_y0 + sj->strip_out_h;
        if (out_y1 > end_y) out_y1 = end_y;
    }
    Window band = {sj->full.x, out_y0 * zoom, sj->full.w, (out_y1 - out_y0) * zoom};
    Window sw = intersect_win(sj->full, band);

    if (sj->mode == STRIP_PAGE) {
        Window out_band = {sj->out_win.x, out_y0, sj->out_win.w, out_y1 - out_y0};
        if (sw.w <= 0 || sw.h <= 0) {
            clear_win(im, out_band);
            return true;
        }
        Window sw_out = {sw.x / zoom, sw.y / zoom, sw.w / zoom, sw.h / zoom};
        if (zoom == 1 && out_band.x == 0 && out_band.w == im->w) {
            const Node *last_complex = NULL;
            Window bwin = {0, 0, 0, 0};
            for (const Node *n = sj->seq->first; n; n = n->next) {
                Window nw = intersect_win(n->win, sw);
                if (nw.w <= 0 || nw.h <= 0) continue;
                bool plain_ok = is_plain_leaf(n);
                if (!n->mask) {
                    if (!plain_ok) {
                        last_complex = n;
                        bwin = union_win(bwin, nw);
                    }
                } else {
                    Window mw = intersect_win(nw, n->mask->active_win);
                    if (mw.w <= 0 || mw.h <= 0) {
                        if (n->mask->oob_q != 0.f && !plain_ok) {
                            last_complex = n;
                            bwin = union_win(bwin, nw);
                        }
                    } else if (n->mask->oob_q == 0.f || plain_ok) {
                        last_complex = n;
                        bwin = union_win(bwin, mw);
                    } else {
                        last_complex = n;
                        bwin = union_win(bwin, nw);
                    }
                }
            }
            Frame sub = {.w = im->w, .h = out_y1 - out_y0, .data = im->data + (size_t)out_y0 * im->w * 3};
            if (!last_complex) {
                memset(sub.data, 255, (size_t)sub.w * sub.h * 3);
                return paint_direct_range(&sc->easel, &sub, out_y0, sj->seq->first, NULL);
            }
            if (bwin.w > 0 && (size_t)bwin.w * (size_t)bwin.h * 4 <= (size_t)sw.w * (size_t)sw.h * 3) {
                memset(sub.data, 255, (size_t)sub.w * sub.h * 3);
                if (!paint_direct_range(&sc->easel, &sub, out_y0, sj->seq->first, last_complex)) return false;
                Surface page = {0};
                if (!strip_init_surface(sc, 0, &page, bwin) ||
                    !render_strip_seq(&page, sj->seq, last_complex, 1, bwin, sc, 1, slot, false))
                    return false;
                finish_rows(im, &page, 1, NULL, 0, bwin.h);
                if (last_complex->next && !paint_direct_range(&sc->easel, &sub, out_y0, last_complex->next, NULL))
                    return false;
                return true;
            }
            clear_win_outside(im, out_band, sw_out);
            Surface page = {0};
            if (!strip_init_surface(sc, 0, &page, sw) ||
                !render_strip_seq(&page, sj->seq, last_complex, 1, sw, sc, 1, slot, false))
                return false;
            finish_rows(im, &page, 1, NULL, 0, sw.h);
            if (last_complex->next && !paint_direct_range(&sc->easel, &sub, out_y0, last_complex->next, NULL))
                return false;
            return true;
        }
        clear_win_outside(im, out_band, sw_out);
        Surface page = {0};
        if (!strip_init_surface(sc, 0, &page, sw) ||
            !render_strip_seq(&page, sj->seq, NULL, zoom, sw, sc, 1, slot, false))
            return false;
        finish_rows(im, &page, zoom, NULL, 0, sw.h);
        return true;
    }

    if (sw.w <= 0 || sw.h <= 0) return true;
    Surface page = {0};
    if (!strip_init_surface(sc, 0, &page, sw)) return false;
    if (sj->mode == STRIP_FORM) {
        for (int j = 0; j < sw.h; ++j) {
            const Byte *q = im->data + 3 * ((size_t)((j + sw.y) / zoom) * im->w + sw.x / zoom);
            Cell *cells = row(&page, sw.x, sw.y + j);
            for (int i = 0; i < sw.w; i += zoom, q += 3) {
                BlendPixel pixel = {q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1};
                for (int u = 0; u < zoom; ++u) cells[i + u].total = pixel;
            }
        }
    } else {
        for (int j = 0; j < sw.h; ++j) {
            size_t k = 3 * ((size_t)(sw.y + j) * im->w + sw.x);
            const Byte *a = im->data + k, *b = sj->over_black->data + k;
            Cell *p = row(&page, sw.x, sw.y + j);
            for (int i = 0; i < sw.w; ++i, a += 3, b += 3) {
                float alpha = (765 + b[0] + b[1] + b[2] - a[0] - a[1] - a[2]) / 765.f;
                alpha = fminf(1, alpha);
                p[i].total = (BlendPixel){fminf(alpha, b[0] / 255.f), fminf(alpha, b[1] / 255.f),
                                          fminf(alpha, b[2] / 255.f), alpha};
            }
        }
    }
    if (!render_strip_seq(&page, sj->seq, NULL, zoom, sw, sc, 1, slot, false)) return false;
    strip_rows(sj, idx, false);
    sj->changed[idx] = 1;
    finish_rows(im, &page, zoom, NULL, 0, sw.h);
    return true;
}

// If this fails the picture is as it was, or will be cleared for a whole page.
static bool try_render_strips(Plan *plan, Frame *im, const Frame *over_black, Sequence *seq, Window w, Window out_win,
                              int zoom, StripMode mode)
{
    if (mode == STRIP_PAGE) {
        if (area(out_win) < (1u << 15)) return false;
    } else {
        if (area(w) < (1u << 15)) return false;
    }
    size_t saved_cost = plan->cost;
    plan->strip_unsafe = false;
    plan->max_slots = 0;
    prepare_strips_seq(plan, seq, zoom, 1);
    if (plan->strip_unsafe) {
        plan->cost = saved_cost;
        plan_drop_strips(plan);
        return false;
    }
    int width = w.w > 0 ? w.w : out_win.w * zoom;
    int target_px = 49152;
    int strip_z = target_px / (width > 0 ? width : 1);
    if (strip_z < 8) strip_z = 8;
    if (strip_z > 64) strip_z = 64;
    int strip_out_h = (strip_z + zoom - 1) / zoom;
    if (strip_out_h < 4) strip_out_h = 4;
    int total_out_h = mode == STRIP_PAGE ? out_win.h : w.h / zoom;
    if (total_out_h <= 0) return true;
    int nstrips = (total_out_h + strip_out_h - 1) / strip_out_h;
    Pool *pool = file_pool(plan->file);
    int threads = pool ? pool_threads(pool) : 1;
    if (threads < 1) threads = 1;
    StripScratch *sc = mem_zero((size_t)threads, sizeof *sc);
    StripJob sj = {.plan = plan,
                   .seq = seq,
                   .im = im,
                   .over_black = over_black,
                   .full = w,
                   .out_win = out_win,
                   .mode = mode,
                   .zoom = zoom,
                   .strip_out_h = strip_out_h,
                   .nstrips = nstrips,
                   .scratch = sc};
    bool ok = sc != NULL;
    if (ok && mode != STRIP_PAGE) {
        sj.before = mem_new(area(w) / ((size_t)zoom * (size_t)zoom), 3);
        sj.changed = mem_zero((size_t)nstrips, 1);
        ok = sj.before && sj.changed;
    }
    if (ok) {
        ok = parallel(pool, nstrips, strip_worker, &sj);
        for (int i = 0; !ok && sj.changed && i < nstrips; ++i)
            if (sj.changed[i]) strip_rows(&sj, i, true);
    }
    mem_free(sj.before);
    mem_free(sj.changed);
    if (!sc) return false;
    for (int t = 0; t < threads; ++t) {
        for (int d = 0; d < MAX_STRIP_SLOTS; ++d) mem_free(sc[t].cells[d]);
        mem_free(sc[t].black);
        mem_free(sc[t].white);
        mem_free(sc[t].coverage);
        mem_free(sc[t].tile);
        mem_free(sc[t].bits);
        mem_free(sc[t].other);
        for (int c = 0; c < MAX_STRIP_CALC; ++c) registers_drop(sc[t].regs[c]);
        easel_drop(sc[t].easel);
    }
    mem_free(sc);
    return ok;
}

static bool stack_paint(File *, Frame *, List, bool);

// Two renderings of an isolated source over opaque paper differ by
// the unpainted fraction. Recover premultiplied samples only where
// the following blend modes need a transparent initial backdrop.
bool transparency_over(File *file, Frame *im, const Frame *black, List list)
{
    Plan plan = {.file = file, .page = {0, 0, im->w, im->h}};
    Sequence seq = {0};
    Surface page = {0};
    bool ok = true;
    for (int i = 0; ok && i < list.n; ++i) ok = prepare(&plan, &seq, list.v[i], NULL, NULL, 1, 0);
    if (ok && seq.first) {
        Window w = window(seq.bounds);
        ok = w.x >= 0 && w.y >= 0 && w.w <= im->w - w.x && w.h <= im->h - w.y;
        if (ok && try_render_strips(&plan, im, black, &seq, w, (Window){0, 0, im->w, im->h}, 1, STRIP_OVER)) {
            plan_drop(&plan);
            return true;
        }
        ok = ok && allocate(&plan, &page, w);
        for (int j = 0; ok && j < w.h; ++j) {
            size_t k = 3 * ((size_t)(w.y + j) * im->w + w.x);
            const Byte *a = im->data + k, *b = black->data + k;
            Cell *p = row(&page, w.x, w.y + j);
            for (int i = 0; i < w.w; ++i, a += 3, b += 3) {
                float alpha = (765 + b[0] + b[1] + b[2] - a[0] - a[1] - a[2]) / 765.f;
                alpha = fminf(1, alpha);
                p[i].total = (BlendPixel){fminf(alpha, b[0] / 255.f), fminf(alpha, b[1] / 255.f),
                                          fminf(alpha, b[2] / 255.f), alpha};
            }
        }
        ok = ok && render(&plan, &page, &seq, 1);
        if (ok) finish(file_pool(file), im, &page, 1, &(Grid){0});
    }
    release(&plan, &page);
    plan_drop(&plan);
    return ok;
}

bool transparency_page(File *file, Frame *im, List list, const Box *part)
{
    Plan plan = {.file = file, .page = {0, 0, im->w, im->h}};
    Sequence seq = {0};
    int first = 0;
    bool ok = true;
    while (ok && first < list.n) {
        Placed op = list.v[first];
        if (part) {
            op.bounds = intersect(op.bounds, *part);
            if (!nonempty(op.bounds)) {
                ++first;
                continue;
            }
        }
        if (op.draw->kind == SHADING && get(file, op.draw->resource, "ShadingType").num >= 4) break;
        ok = prepare(&plan, &seq, op, NULL, NULL, 1, 0);
        ++first;
    }
    if (part && (!ok || first < list.n)) {
        plan_drop(&plan);
        return false;
    }
    // A large graph may exceed the expansion budget. On a transparent
    // page the very first isolated form has no backdrop component in
    // the blend equation. Preserve its opacity, mask and internal modes.
    if (!ok && list.n <= 256 &&
        ((first == 1 && list.v[0].draw->kind == FORM && list.v[0].draw->child->isolated) || shader_stack(list))) {
        plan_drop(&plan);
        memset(im->data, 255, (size_t)im->w * im->h * 3);
        return stack_paint(file, im, list, true);
    }
    Window out_win = part ? intersect_win(window(*part), (Window){0, 0, im->w, im->h}) : (Window){0, 0, im->w, im->h};
    Window w = out_win;
    Surface page = {0};
    bool need_paper_clear = false;
#ifndef EMIPDF_NO_GROUP_CROP
    // Nothing outside the union of visible marks can contribute to
    // the page. A mesh, however, reads a full-frame backdrop by index.
    if (ok && first == list.n) {
        Window ink = seq.first ? intersect_win(window(seq.bounds), out_win) : (Window){0};
        if (area(ink) < area(out_win)) need_paper_clear = true;
        w = ink;
    }
#endif
    if (ok && first == list.n && sweep(&plan, im, &seq, w, true)) {
        if (need_paper_clear) clear_win_outside(im, out_win, w);
        plan_drop(&plan);
        return true;
    }
    int zoom = ok && first == list.n ? refine(&plan, &seq, &w, fine_backdrop(list)) : 1;
    Grid grid = {0};
    if (ok && first == list.n && area(w)) coalesce(&plan, &seq, &w, &grid, NULL, zoom);
    if (ok && first == list.n && !grid.x && try_render_strips(&plan, im, NULL, &seq, w, out_win, zoom, STRIP_PAGE)) {
        plan_drop(&plan);
        return true;
    }
    if (ok && need_paper_clear) clear_win(im, out_win);
    if (ok && first && area(w)) ok = allocate(&plan, &page, w) && render(&plan, &page, &seq, zoom);
    if (ok && first < list.n) {
        // Normal source-over foreground paints may follow the mesh.
        // Keep mesh samples together through the last mesh blend.
        int end = first + 1;
        while (end < list.n && list.v[end].draw->kind == SHADING) ++end;
        BlendPixel *backdrop = first ? mem_new(area(w), sizeof *backdrop) : NULL;
        ok = !first || backdrop;
        if (ok) {
            if (first)
                for (size_t i = 0; i < area(w); ++i) backdrop[i] = page.cells[i].total;
            ok = mesh_layers(file, im, list.v + first, end - first, true, backdrop);
        }
        mem_free(backdrop);
        if (ok && end < list.n) ok = paint(file_pool(file), im, list.v + end, list.n - end, false);
    } else if (ok && page.cells) finish(file_pool(file), im, &page, zoom, &grid);
    release(&plan, &page);
    plan_drop(&plan);
    return ok;
}

// An isolated stack of independent Normal sources can be evaluated on
// the actual destination. This avoids resampling an already filtered
// form graph just because a further group encloses it. A mesh stack
// may read its own backdrop. Its page renderer supplies transparent
// black and adds white at the end, so require that final paper here.
static bool stack_paint(File *file, Frame *out, List list, bool page)
{
    int forms = 0;
    for (int i = 0; i < list.n; ++i) {
        const Draw *d = list.v[i].draw;
        if (d->kind == SHADING && get(file, d->resource, "ShadingType").num >= 4) {
            if (forms || page) return false;
            for (size_t j = 0; j < (size_t)out->w * out->h * 3; ++j)
                if (out->data[j] != 255) return false;
            return transparency_page(file, out, list, NULL);
        }
        if (d->ink.pattern || ((i || !page) && (d->ink.mode != NORMAL || d->ink.mask))) return false;
        if (d->kind == FORM) {
            if ((d->child->group && !d->child->isolated) || ++forms > 8) return false;
        } else if (d->kind != FILL && d->kind != STROKE) return false;
    }
    if (!forms) return false;
    for (int i = 0; i < list.n;) {
        if (list.v[i].draw->kind == FORM) {
            Placed op = list.v[i];
            Draw call = *op.draw;
            if (!i && page) call.ink.mode = NORMAL;
            op.draw = &call;
            if (!blend_form(file, out, &op)) return false;
            ++i;
        } else {
            int first = i++;
            while (i < list.n && list.v[i].draw->kind != FORM) ++i;
            if (!paint(file_pool(file), out, list.v + first, i - first, false)) return false;
        }
    }
    return true;
}

static bool isolated_stack(File *file, Frame *im, Placed op)
{
    const Program *p = op.draw->child;
    Ink ink = op.draw->ink;
    Matrix m = concat(op.ctm, p->matrix);
    Box b;
    if (!p->isolated || p->knockout || ink.mode != NORMAL || ink.mask || ink.pattern || !axial(m) || !matrix_ok(m) ||
        !rectangular_clip(&op, &b))
        return false;
    b = intersect(b, clip_area(m, p->box));
    if (!nonempty(b) || !ink.alpha) return true;
    Window w = window(b);
    if (area(w) > (1u << 23)) return false;
    b.x0 -= w.x;
    b.x1 -= w.x;
    b.y0 -= w.y;
    b.y1 -= w.y;
    List list = {0};
    bool ok = place(&list, p, local(m, w), b) && list.n <= 256;
    Frame out = {.w = w.w, .h = w.h};
    if (ok) {
        out.data = mem_new(area(w), 3);
        ok = out.data != NULL;
    }
    Byte *base = im->data + 3 * ((size_t)w.y * im->w + w.x);
    size_t bytes = (size_t)w.w * 3, stride = (size_t)im->w * 3;
    if (ok) {
        for (int j = 0; j < w.h; ++j) memcpy(out.data + j * bytes, base + j * stride, bytes);
        ok = stack_paint(file, &out, list, false);
    }
    // Applying a group's constant alpha is linear interpolation
    // between its fully composited result and the original frame.
    for (int j = 0; ok && j < w.h; ++j) {
        const Byte *src = out.data + j * bytes;
        Byte *dst = base + j * stride;
        if (ink.alpha == 1) memcpy(dst, src, bytes);
        else
            for (size_t i = 0; i < bytes; ++i) dst[i] = (Byte)(dst[i] + ink.alpha * (src[i] - dst[i]) + .5);
    }
    mem_free(out.data);
    mem_free(list.v);
    return ok;
}

bool transparency_form(File *file, Frame *im, Placed op)
{
    if (repeated_field(file, &op) && blend_form(file, im, &op)) return true;
    Plan plan = {.file = file, .page = {0, 0, im->w, im->h}};
    Sequence seq = {0};
    Box frame = {0, 0, im->w, im->h};
    op.bounds = intersect(frame, op.bounds);
    bool ok = prepare(&plan, &seq, op, NULL, NULL, 1, 0);
    if (ok && seq.first) {
#ifdef EMIPDF_NO_GROUP_CROP
        Window w = window(frame);
#else
        Window w = window(seq.bounds);
#endif
        if (sweep(&plan, im, &seq, w, false)) {
            plan_drop(&plan);
            return true;
        }
        Surface page = {0};
        int zoom = refine(&plan, &seq, &w, false);
        Grid grid = {0};
        coalesce(&plan, &seq, &w, &grid, im, zoom);
        if (!grid.x && try_render_strips(&plan, im, NULL, &seq, w, (Window){0, 0, im->w, im->h}, zoom, STRIP_FORM)) {
            plan_drop(&plan);
            return true;
        }
        ok = allocate(&plan, &page, w);
        if (ok && grid.x) {
            Window full = grid.full;
            for (int j = 0; j < full.h; ++j) {
                if (j && grid.y[j] == grid.y[j - 1]) continue;
                Cell *cells = row(&page, 0, grid.y[j]);
                const Byte *q = im->data + 3 * ((size_t)((j + full.y) / zoom) * im->w + full.x / zoom);
                for (int i = 0; i < full.w; ++i) {
                    if (i && grid.x[i] == grid.x[i - 1]) continue;
                    const Byte *p = q + 3 * (i / zoom);
                    cells[grid.x[i]].total = (BlendPixel){p[0] / 255.f, p[1] / 255.f, p[2] / 255.f, 1};
                }
            }
        } else
            for (int j = 0; ok && j < w.h; ++j) {
                const Byte *q = im->data + 3 * ((size_t)((j + w.y) / zoom) * im->w + w.x / zoom);
                Cell *cells = row(&page, w.x, w.y + j);
                for (int i = 0; i < w.w; i += zoom, q += 3) {
                    BlendPixel pixel = {q[0] / 255.f, q[1] / 255.f, q[2] / 255.f, 1};
                    for (int u = 0; u < zoom; ++u) cells[i + u].total = pixel;
                }
            }
        if (ok) ok = render(&plan, &page, &seq, zoom);
        if (ok) finish(file_pool(file), im, &page, zoom, &grid);
        release(&plan, &page);
    }
    plan_drop(&plan);
    return ok || isolated_stack(file, im, op);
}
