// SPDX-License-Identifier: AGPL-3.0-or-later
// content.c resets the transparency parameters of ordinary forms as
// well as groups. Restore inherited values on the individual paints.
// Explicit resets that the display list cannot distinguish from defaults
// require the interpreter.
#include "transparency.h"
#include "strips.h"
#include "coverage.h"
#include "gradient.h"
#include "repeat.h"
#include "mark.h"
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
bool fine_backdrop(List list)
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

// Whether one of the marks before a place in the list hides all of the page. Those up to
// *seen do not.
static bool covered(List list, int end, Box page, int *seen, int *points)
{
    page = (Box){page.x0 + 1e-6, page.y0 + 1e-6, page.x1 - 1e-6, page.y1 - 1e-6};
    while (*seen < end && !hides(list.v + *seen, page, points)) ++*seen;
    return *seen < end;
}

bool transparency_required(List list, Box page)
{
    if (shader_stack(list)) return true;
    const bool many = list.n > 32768;
    bool replay = false;
    double open = 0;
    int seen = 0, points = 1 << 20;
    for (int i = 0; i < list.n; ++i) {
        const Placed *op = list.v + i;
        const Draw *d = op->draw;
        if (d->ink.pattern && d->ink.mode != NORMAL && !d->ink.pattern->shading.kind)
            return !many || !covered(list, i, page, &seen, &points);
        if (d->kind == FORM && d->child->group && d->ink.mode == NORMAL && !d->child->blends) {
            // Without blend modes white paper can be below an open group from the
            // start. If it covers little of the page, only that part is composed.
            Box b = intersect(op->bounds, page);
            if (!d->child->isolated && nonempty(b)) open += (b.x1 - b.x0) * (b.y1 - b.y0);
            if (8 * open > page.x1 * page.y1 && !covered(list, i, page, &seen, &points)) return true;
        } else if ((d->ink.mode != NORMAL ||
                    (d->kind == FORM && (d->child->group ? !d->child->isolated : d->child->blends))) &&
                   !covered(list, i, page, &seen, &points))
            return true;
        if ((d->kind == FORM && !d->child->group && (!plain(d->ink) || d->stroke_alpha != 1)) ||
            ((d->kind == FILL || d->kind == STROKE || d->kind == IMAGE) && d->ink.mask) ||
            (d->kind == IMAGE && d->ink.mode != NORMAL))
            replay = true;
    }
    if (replay) return !many || !covered(list, list.n - 1, page, &seen, &points);
    return page.x1 * page.y1 <= (1u << 20) && fine_backdrop(list);
}

// Compile a bounded sequence of marks in device coordinates. Ordinary
// forms contribute to the current sequence. Each actual group has a
// separate sequence, clipped to its transformed box. Compute the union
// of the children's ink bounds before allocating any pixel buffers.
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
    ++seq->n;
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
    // Nothing is left beyond the pixels that it touches.
    *bounds = intersect(*bounds, touched(outline_box(path, m)));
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

// The clips of a mark, without the last ones if those leave all of it: what a few points span, or, without them, a box.
static const Clip *cutting(const Clip *c, Box b, Path path, Matrix m)
{
    enum { FEW = 64 };
    Box seen;
    Matrix back;
    for (; c && path_box(c->path, &seen) && invert(c->ctm, &back); c = c->parent)
        if (!contains(seen, path.n && path.n <= FEW ? outline_box(path, concat(back, m)) : mapped_box(back, b))) break;
    return c;
}

// The clips of a mark, inside those around its program. The next mark often has the same ones, or one more.
static bool mark_clips(Plan *plan, const Placed *op, const Clip **clips, Box *bounds)
{
    enum { MOST = 128 };
    const Clip *way[MOST], *c = op->draw->clip;
    if (!c) return true;
    if (c->depth > MOST) return false;
    InForce *k = &plan->last;
    if (!k->of || k->around != *clips || memcmp(&k->base, &op->base, sizeof k->base) ||
        clip_up(c, k->of->depth) != k->of)
        *k = (InForce){.around = *clips, .clips = *clips, .base = op->base, .box = {-INFINITY, -INFINITY, INFINITY, INFINITY}};
    int n = 0;
    for (; c != k->of; c = c->parent) way[n++] = c;
    for (k->of = NULL; n; --n) {
        c = way[n - 1];
        if (!clip_path(plan, &k->clips, &k->box, c->path, concat(op->base, c->ctm), c->even)) return false;
    }
    k->of = op->draw->clip;
    *clips = k->clips;
    *bounds = intersect(*bounds, k->box);
    return true;
}

enum { MOST_CALLS = 1 << 20 };  // for one mark, which can be a group
enum { SWEPT = 32768 };         // pixels of marks from which on a sweep over their edges pays
static bool prepare(Plan *, Sequence *, Placed, const Clip *, const Ink *, double, int);

static bool expand(Plan *plan, Sequence *seq, const Program *p, Matrix m, Box b, const Clip *clips, const Ink *inherit,
                   double stroke, int depth)
{
    if (!p->complete || !matrix_ok(m) || depth > MAX_CALLS || !clip_box(plan, &clips, &b, p->box, m)) return false;
    if (!nonempty(b)) return true;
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

double transfer_value(const Transfer *t, double x)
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
        v = transfer_value(t->stitch.parts + i, e[0] + u * (e[1] - e[0]));
    }
    return fmax(t->range[0], fmin(t->range[1], v));
}

Obj transfer_calculator(const Transfer *t) { return t && t->type == 4 ? t->calculator : (Obj){0}; }

bool mask_table(File *file, Obj fn, float lut[256])
{
    const bool none = !fn.kind || name(fn, "Identity");
    Plan plan = {.file = file};
    Transfer t = {.type = 0};
    bool ok = none || load_transfer(&plan, &t, fn, 0);
    double x[256], v[256];
    for (int i = 0; ok && i < 256; ++i) {
        x[i] = i / 255.;
        v[i] = none ? x[i] : t.type == 4 ? 0 : transfer_value(&t, x[i]);
    }
    if (ok && t.type == 4) {
        Function *f = function_load_n(file, fn, 1, 1);
        Registers *bank = registers_new(f);
        ok = evaluate_n(f, bank, (const double *[]){x}, 256, v, 1);
        registers_drop(bank);
        function_drop(f);
    }
    for (int i = 0; ok && i < 256; ++i) lut[i] = (float)fmin(1, fmax(0, v[i]));
    reset(&plan.arena);
    return ok;
}

// A soft mask is mostly that of many marks. What is known of it for the first one is enough for others
// that lie in the same place, else it is made once more for twice as much, or for all of the page if it
// has many marks itself.
static bool prepare_mask(Plan *plan, Node *node, int depth)
{
    enum { FEW = 64 };
    File *file = plan->file;
    const Ink *ink = &node->ink;
    const Program *p = ink->mask;
    const Obj options = ink->mask_options ? *ink->mask_options : (Obj){0};
    const Box here = frame_box(node->win);
    Box within = here;
    int left = 32;
    for (Mask *m = plan->masks; m && left--; m = m->next) {
        if (m->group != p || memcmp(&m->ctm, &ink->mask_ctm, sizeof m->ctm) || m->options.kind != options.kind ||
            m->options.raw.data != options.raw.data)
            continue;
        if (contains(m->within, here)) {
            m->seen = hull(m->seen, here);
            ++m->users;
            node->mask = m;
            return true;
        }
        const Box both = hull(m->within, here);
        const double w = (both.x1 - both.x0) / 2, h = (both.y1 - both.y0) / 2;
        const Box wider = {both.x0 - w, both.y0 - h, both.x1 + w, both.y1 + h};
        within = p->drawn > FEW ? plan->page : intersect(plan->page, wider);
        break;
    }
    Mask *mask = take(&plan->arena, 1, sizeof *mask);
    if (!mask || !p->group || p->knockout) return false;
    *mask = (Mask){.group = p,
                   .options = options,
                   .ctm = ink->mask_ctm,
                   .within = within,
                   .seen = here,
                   .users = 1,
                   .alpha = name(get(file, options, "S"), "Alpha"),
                   .isolated = p->isolated};
    if (!mask->alpha) {
        double c[3];
        mask->gray = mask_paper(file, *ink, c);
        mask->background = (BlendPixel){(float)c[0], (float)c[1], (float)c[2], 1};
    }
    const Obj tr = get(file, options, "TR");
    if (tr.kind && !name(tr, "Identity")) {
        mask->transfer = take(&plan->arena, 1, sizeof(Transfer));
        if (!mask->transfer || !load_transfer(plan, mask->transfer, tr, 0)) return false;
    }
    const Matrix m = concat(ink->mask_ctm, p->matrix);
    if (!expand(plan, &mask->marks, p, m, within, NULL, NULL, 1, depth + 1)) return false;
    mask->next = plan->masks;
    plan->masks = mask;
    node->mask = mask;
    return true;
}

// A group of marks that lie apart is not needed: what is asked of it can as well be asked of each. Of its marks
// each can have a mask if the group has none, and a blend mode if it begins with nothing. But then none may look
// at what lies below.
static bool needless(const Node *group)
{
    enum { FEW = 16 };
    const Program *p = group->draw->child;
    if (group->children.n > FEW) return false;
    for (const Node *n = group->children.first; n; n = n->next) {
        if ((n->mask && group->mask) || (!p->isolated && n->ink.mode != NORMAL) ||
            (p->isolated && n->children.dependent && !n->draw->child->isolated))
            return false;
        for (const Node *k = group->children.first; k != n; k = k->next)
            if (common(k->win, n->win).w) return false;
    }
    return true;
}

static void dissolve(Sequence *seq, const Node *group)
{
    for (Node *n = group->children.first, *next; n; n = next) {
        next = n->next;
        n->next = NULL;
        n->ink.alpha *= group->ink.alpha;
        n->ink.mode = group->ink.mode;
        if (group->mask) n->mask = group->mask;
        insert(seq, n);
    }
}

static Load both(Load a, Load b)
{
    return (Load){.visits = a.visits + b.visits,
                  .edges = a.edges + b.edges,
                  .samples = a.samples + b.samples,
                  .fixed_grid = a.fixed_grid || b.fixed_grid,
                  .image_edges = a.image_edges || b.image_edges,
                  .masked = a.masked || b.masked};
}

static bool prepare(Plan *plan, Sequence *seq, Placed op, const Clip *clips, const Ink *inherit, double stroke,
                    int depth)
{
    const Draw *d = op.draw;
    if (++plan->calls > MOST_CALLS || !matrix_ok(op.ctm)) return false;
    if (!mark_clips(plan, &op, &clips, &op.bounds)) return false;
    if (!nonempty(op.bounds)) return true;
    Ink ink = d->ink;
    double ca = d->stroke_alpha;
    if (ink.mask) ink.mask_ctm = concat(op.base, ink.mask_ctm);
    if (inherit) inherit_ink(&ink, &ca, d->kind == STROKE, inherit, stroke);
    if (!plan->knockout && faint(d, ink.alpha)) return true;
    Sequence children = {0};
    Load load = {0};
    Box b;
    bool rect = false, image_alpha = false, stencil = false;
    if (d->kind == FORM) {
        const Program *p = d->child;
        // Marks that a tree of forms repeats that often are a matter for blend.c, which draws them once.
        if (!p || p->drawn > MOST_CALLS || (p->knockout && p->shaped)) return false;
        Matrix base = concat(op.ctm, p->matrix);
        if (!p->group) return expand(plan, seq, p, base, op.bounds, clips, &ink, ca, depth + 1);
        bool knockout = plan->knockout;
        plan->knockout |= p->knockout;
        const Ink around = {.alpha = inherit ? inherit->alpha : 1};
        const bool inside = inherit && own_opacities(p);
        const Load others = plan->load;
        plan->load = (Load){0};
        if (!expand(plan, &children, p, base, op.bounds, clips, inside ? &around : NULL, stroke, depth + 1)) return false;
        load = plan->load;
        plan->load = both(others, load);
        plan->knockout = knockout;
        if (!children.first) return true;
        b = children.bounds;
        // One mark has been cut on its own.
        clips = children.n > 1 ? cutting(clips, b, (Path){0}, IDENTITY) : NULL;
    } else if (d->kind == FILL || d->kind == STROKE) {
        if ((plan->vertices += (size_t)d->path.n) > (1u << 24) || !mark_bounds(op, &b)) return false;
        Box box;
        rect = d->kind == FILL && axial(op.ctm) && path_box(d->path, &box);
        clips = cutting(clips, b, d->kind == FILL ? d->path : (Path){0}, op.ctm);
    } else if (d->kind == LETTERS) {
        for (const Letters *l = d->letters; l; l = l->next)
            for (int i = 0; i < l->n; ++i) {
                const Draw *letter = letter_fill(&plan->arena, d, l->v + i);
                const Placed at = {letter, letter ? concat(op.base, letter->ctm) : IDENTITY, op.base, op.bounds};
                if (!letter || !prepare(plan, seq, at, clips, inherit, stroke, depth)) return false;
            }
        return true;
    } else if (d->kind == SHADING) {
        b = op.bounds;
        clips = cutting(clips, b, (Path){0}, IDENTITY);
    } else if (d->kind == IMAGE) {
        if (!d->cell) op.bounds = touched(op.bounds);
        op.ctm = picture_place(op.ctm, plan->page, d);
        b = intersect(op.bounds, mapped_box(op.ctm, (Box){0, 0, 1, 1}));
        Vertex corners[] = {{{0, 0}, MOVE}, {{1, 0}, LINE}, {{1, 1}, LINE}, {{0, 1}, LINE}};
        clips = cutting(clips, b, (Path){corners, 4}, op.ctm);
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
            const Packing codec = picture_codec(f, obj);
            image_alpha = field(obj, "SMask").kind || field(obj, "SMaskInData").kind || codec == BY_DCT ||
                          codec == BY_JBIG2;
            plan->load.fixed_grid |= image_alpha || word(get(f, obj, "Interpolate"), "true");
        }
        // The bounding box no longer gives coverage under a path clip or
        // a shear. Recover it as for a stencil. For a knockout a soft
        // mask would require independent shape and opacity planes.
        if (clips || !axial(op.ctm)) {
            if (plan->knockout && image_alpha && !stencil) return false;
            stencil = true;
        }
        image_alpha |= stencil;
        if (!width || !height || (plan->load.samples += width * height * (1 + image_alpha)) > (1u << 28)) return false;
        // Difference is nonlinear across a source sample boundary.
        // On enlargement carry that edge through the blend operation
        // before resolving the pixel, just as for thin vector marks.
        plan->load.image_edges |=
            ink.mode == DIFFERENCE && (hypot(op.ctm.a, op.ctm.b) > width || hypot(op.ctm.c, op.ctm.d) > height);
    } else return false;
    if (!nonempty(b)) return true;
    Node *n = take(&plan->arena, 1, sizeof *n);
    if (!n) return false;
    *n = (Node){.draw = d,
                .ctm = op.ctm,
                .ink = ink,
                .bounds = b,
                .win = window(b),
                .zoom = 1,
                .children = children,
                .load = load,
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
        plan->load.fixed_grid = true;
    } else if (d->ink.pattern) {
        n->tile = clips || plan->knockout ? NULL : repeat_source(&plan->arena, op, ink.mode, !depth && !seq->first);
        if (!n->tile) return false;
        n->rectangle = false;
        plan->load.fixed_grid = true;
    }
    int passes = 1;
    for (const Clip *c = clips; c; c = c->parent)
        if (++passes > 1024) return false;
    plan->load.visits += area(n->win) * (size_t)passes;
    if (d->kind == STROKE && !d->pen.width) plan->load.fixed_grid = true;
    if (d->kind != FORM && (!rect || clips || !contains(b, frame_box(n->win))))
        plan->load.edges += (size_t)2 * (n->win.w + n->win.h);
    if (ink.mask && !prepare_mask(plan, n, depth)) return false;
    plan->load.masked |= ink.mask != NULL;
    if (children.first && needless(n)) dissolve(seq, n);
    else insert(seq, n);
    return true;
}

static inline BlendPixel scale(BlendPixel p, float k) { return (BlendPixel){k * p.r, k * p.g, k * p.b, k * p.a}; }

static inline BlendPixel sum(BlendPixel a, BlendPixel b)
{ return (BlendPixel){a.r + b.r, a.g + b.g, a.b + b.b, a.a + b.a}; }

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
        !contains(p->bounds, frame_box(n->win)) || transfer_calculator(m->transfer).kind)
        return false;
    Color c = p->ink.color;
    BlendPixel ink = scale((BlendPixel){c.r, c.g, c.b, 1}, (float)p->ink.alpha);
    if (m->gray) ink.r = ink.g = ink.b = luminance(ink);
    const float v = m->alpha ? ink.a : luminance(ink) + (1 - ink.a) * luminance(m->background);
    n->opacity *= m->transfer ? (float)transfer_value(m->transfer, v) : v;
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
    if (!area(w) || plan->load.visits < SWEPT || !plan->load.edges || plan->load.edges < area(w) / 4) return false;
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
        n->zoom *= zoom;
        if (n->mask && !n->mask->zoomed) {
            n->mask->zoomed = true;
            subdivide(&n->mask->marks, zoom);
        }
        if (n->children.first) subdivide(&n->children, zoom);
    }
}

// How many samples each pixel gets in a row and in a column if the marks take up so many pixels.
static int grain(const Load *load, size_t cells, bool detail)
{
    if (load->fixed_grid || !load->edges) return 1;
    if (load->samples && (!load->image_edges || load->samples > (1u << 22))) return 1;
    int zoom = load->image_edges || load->edges >= cells / 4 ? 3 : detail ? 2 : 1;
    while (zoom > 1 && ((cells + load->visits) * zoom * zoom > (1u << 26) || cells * zoom * zoom > (1u << 22))) --zoom;
    return zoom;
}

static int refine(const Plan *plan, Sequence *seq, Window *w, bool detail)
{
    const int zoom = grain(&plan->load, area(*w), detail);
    if (zoom > 1) {
        subdivide(seq, zoom);
        *w = finer(*w, zoom);
    }
    return zoom;
}

// The two edges of a wide line never share a pixel with the edge of the filling between them.
static bool wide_line(const Node *group)
{
    const Node *n = group->children.last;
    return is_pair(group->draw->child) && n->draw->kind == STROKE &&
           n->draw->pen.width * sqrt(fabs(determinant(n->ctm))) >= 2;
}

// The same for each group on its own, if it does not look at what lies below it.
static void refine_groups(Plan *plan, Sequence *seq)
{
    for (Node *n = seq->first; n; n = n->next) {
        if (!n->children.first) continue;
        const bool alone =
            (n->draw->child->isolated || !n->children.dependent) && !n->load.masked && !wide_line(n);
        const int zoom = alone ? grain(&n->load, area(window(n->children.bounds)), false) : 1;
        if (zoom > 1) subdivide(&n->children, zoom);
        else refine_groups(plan, &n->children);
        if (zoom > plan->finest) plan->finest = zoom;
    }
}

static bool stack_paint(File *, Frame *, List, bool);

static void join(Sequence *seq, Sequence more)
{
    if (!seq->first) *seq = more;
    else {
        seq->last->next = more.first;
        seq->last = more.last;
        seq->n += more.n;
        seq->bounds = hull(seq->bounds, more.bounds);
    }
}

int transparency_run(File *file, Frame *im, Frame *black, const Placed *marks, int count)
{
    enum { CALLS = 1 << 16, VERTICES = 1 << 21, SAMPLES = 1 << 26 };  // at a time
    const Window all = {0, 0, im->w, im->h};
    Plan plan = {.file = file, .page = frame_box(all)};
    Sequence seq = {0};
    Load load = {0};
    int n = 0;
    while (n < count && plan.calls < CALLS && plan.vertices < VERTICES && load.samples < SAMPLES) {
        Sequence one = {0};
        Placed op = marks[n];
        op.bounds = intersect(op.bounds, plan.page);
        plan.load = (Load){0};
        // A few polygons with many edges are a matter for the sweep.
        if (!prepare(&plan, &one, op, NULL, NULL, 1, 1) ||
            (plan.load.visits >= SWEPT && plan.load.edges >= area(window(one.bounds)) / 4))
            break;
        load = both(load, plan.load);
        if (one.first) join(&seq, one);
        ++n;
    }
    plan.load = load;
    refine_groups(&plan, &seq);
    const Window w = seq.first ? common(window(seq.bounds), all) : (Window){0};
    const bool ok = !w.w || strips_compose(&plan, im, black, &seq, w, all, 1, false);
    strips_drop(&plan);
    return ok ? n : n > 1 ? transparency_run(file, im, black, marks, n / 2) : 0;
}

// White paper but for one window.
static void whiten(Frame *im, Window w, Window but)
{
    for (int y = w.y; y < w.y + w.h; ++y) {
        Byte *row = im->data + 3 * (size_t)y * (size_t)im->w;
        const bool part = y >= but.y && y < but.y + but.h;
        const int end = w.x + w.w, from = part ? but.x : end, to = part ? but.x + but.w : end;
        memset(row + 3 * (size_t)w.x, 255, 3 * (size_t)(from - w.x));
        memset(row + 3 * (size_t)to, 255, 3 * (size_t)(end - to));
    }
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
        strips_drop(&plan);
        return false;
    }
    // A large graph may exceed the expansion budget. On a transparent
    // page the very first isolated form has no backdrop component in
    // the blend equation. Preserve its opacity, mask and internal modes.
    if (!ok && list.n <= 256 &&
        ((first == 1 && list.v[0].draw->kind == FORM && list.v[0].draw->child->isolated) || shader_stack(list))) {
        strips_drop(&plan);
        memset(im->data, 255, (size_t)im->w * im->h * 3);
        return stack_paint(file, im, list, true);
    }
    const Window all = {0, 0, im->w, im->h}, out_win = part ? common(window(*part), all) : all;
    if (ok && first == list.n) {
        // Nothing outside the union of visible marks can contribute to the page.
        Window w = seq.first ? common(window(seq.bounds), out_win) : (Window){0};
        if (sweep(&plan, im, &seq, w, true)) whiten(im, out_win, w);
        else {
            const int zoom = refine(&plan, &seq, &w, fine_backdrop(list));
            ok = strips_compose(&plan, im, NULL, &seq, w, out_win, zoom, true);
        }
    } else if (ok) {
        // A mesh reads a full-frame backdrop by index. Normal source-over foreground paints may follow it.
        // Keep mesh samples together through the last mesh blend.
        const size_t size = area(all);
        int end = first + 1;
        while (end < list.n && list.v[end].draw->kind == SHADING) ++end;
        Frame black = {.w = im->w, .h = im->h, .data = mem_zero(size, 3)};
        BlendPixel *backdrop = first ? mem_new(size, sizeof *backdrop) : NULL;
        ok = black.data && (!first || backdrop);
        if (ok) memset(im->data, 255, size * 3);
        if (ok && first) ok = strips_compose(&plan, im, &black, &seq, common(window(seq.bounds), all), all, 1, false);
        for (size_t i = 0; ok && first && i < size; ++i) {
            const Byte *p = black.data + 3 * i;
            const Byte *q = im->data + 3 * i;
            const float a = fminf(1, (float)(765 + p[0] + p[1] + p[2] - q[0] - q[1] - q[2]) / 765.f);
            backdrop[i] = (BlendPixel){fminf(a, p[0] / 255.f), fminf(a, p[1] / 255.f), fminf(a, p[2] / 255.f), a};
        }
        ok = ok && mesh_layers(file, im, list.v + first, end - first, true, backdrop);
        mem_free(black.data);
        mem_free(backdrop);
        if (ok && end < list.n) ok = paint(file_pool(file), im, list.v + end, list.n - end, false);
    }
    strips_drop(&plan);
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
        p->drawn > 1 << 16 || !rectangular_clip(&op, &b))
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
    const Window all = {0, 0, im->w, im->h};
    op.bounds = intersect(frame_box(all), op.bounds);
    bool ok = prepare(&plan, &seq, op, NULL, NULL, 1, 0);
    if (ok && seq.first) {
        Window w = window(seq.bounds);
        if (!sweep(&plan, im, &seq, w, false)) {
            const int zoom = refine(&plan, &seq, &w, false);
            ok = strips_compose(&plan, im, NULL, &seq, w, all, zoom, false);
        }
    }
    strips_drop(&plan);
    return ok || isolated_stack(file, im, op);
}
