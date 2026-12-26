// SPDX-License-Identifier: AGPL-3.0-or-later
#include "repeat.h"
#include <stdlib.h>
#include <string.h>

// Piecewise-constant cells admit a continuous, bilinearly interpolated
// summed area table. Whole repeats and the two partial repeats on each
// axis are integrated together. An unpainted region has zero alpha.
enum { RECTS = 4096, CUTS = 2 * RECTS + 2 };
typedef struct {
    double r, g, b, a;
} Sum;
typedef struct {
    const Draw *source;
    Box b;
    int direction;
} Rect;
typedef struct {
    double lo, step, x[CUTS];
    int n;
} Axis;
#ifndef EMIPDF_NO_REPEAT_SUM
typedef struct {
    int n, index[5];
    double w[5];
} Weights;
#endif
typedef struct {
    Frame *im;
    Axis x, y;
    Box clip;
    double outer_alpha;
    Rect rect[RECTS];
    Sum *values;
    int count;
    int x0, x1, y0, y1;
#ifndef EMIPDF_NO_REPEAT_SUM
    Weights *ux;
    Byte *const_row;
#endif
} Repeat;

static inline Sum plus(Sum s, Sum t, double w)
{ return (Sum){s.r + w * t.r, s.g + w * t.g, s.b + w * t.b, s.a + w * t.a}; }

static int order(const void *p, const void *q)
{
    double x = *(const double *)p, y = *(const double *)q;
    return (x > y) - (x < y);
}

static bool setup(Axis *a, double left, double width)
{
    if (!(width > 1e-12 && width < 1e5 && fabs(left) < 1e12 * width && left + width > left)) return false;
    a->lo = left;
    a->step = width;
    a->x[a->n++] = 0;
    a->x[a->n++] = width;
    return true;
}

static void compact(Axis *a)
{
    qsort(a->x, (size_t)a->n, sizeof(double), order);
    int n = 1;
    for (int i = 1; i < a->n; ++i)
        if (a->x[i] > a->x[n - 1]) a->x[n++] = a->x[i];
    a->n = n;
}

static bool collect(Repeat *r, const Program *p, Matrix world)
{
    Box pbox = p->box;
    if (pbox.x1 - pbox.x0 > p->dx) pbox.x1 = pbox.x0 + p->dx;
    if (pbox.y1 - pbox.y0 > p->dy) pbox.y1 = pbox.y0 + p->dy;
    Box box = mapped_box(world, pbox);
    double dx = fabs(world.a) * p->dx + fabs(world.c) * p->dy;
    double dy = fabs(world.b) * p->dx + fabs(world.d) * p->dy;
    // Reflections reverse the direction of replication, but do not
    // alter the set of occupied cells in an infinite pattern.
    if (!setup(&r->x, box.x0, dx) || !setup(&r->y, box.y0, dy)) return false;
    world.e -= box.x0;
    world.f -= box.y0;
    Box cell = intersect((Box){0, 0, dx, dy}, mapped_box(world, pbox));
    for (const Draw *d = p->first; d; d = d->next) {
        Matrix m = concat(world, d->ctm);
        if (!axial(m) || !matrix_ok(m) || d->clip || !plain(d->ink) || (d->kind != FILL && d->kind != STROKE))
            return false;
        for (int j = 0; j < d->path.n;) {
            int start = j++;
            while (j < d->path.n && d->path.v[j].verb != MOVE) ++j;
            Path path = {d->path.v + start, j - start};
            Box b;
            int sign = 1;
            if (d->kind == FILL) {
                if (!path_box(path, &b)) return false;
                Point a = path.v[0].p, v = path.v[1].p, w = path.v[2].p;
                sign = (v.x - a.x) * (w.y - a.y) > (v.y - a.y) * (w.x - a.x) ? 1 : -1;
            } else {
                if (path.n != 2 || path.v[1].verb != LINE || d->pen.dash || d->pen.width <= 0 || d->pen.cap == 1)
                    return false;
                Point a = path.v[0].p, v = path.v[1].p;
                if ((a.x == v.x) == (a.y == v.y)) return false;
                double t = d->pen.width * .5;
                double x = a.x == v.x || d->pen.cap == 2 ? t : 0;
                double y = a.y == v.y || d->pen.cap == 2 ? t : 0;
                b = (Box){fmin(a.x, v.x) - x, fmin(a.y, v.y) - y, fmax(a.x, v.x) + x, fmax(a.y, v.y) + y};
            }
            b = intersect(cell, mapped_box(m, b));
            if (!nonempty(b)) continue;
            if (r->count == RECTS) return false;
            r->rect[r->count++] = (Rect){d, b, sign};
            r->x.x[r->x.n++] = b.x0;
            r->x.x[r->x.n++] = b.x1;
            r->y.x[r->y.n++] = b.y0;
            r->y.x[r->y.n++] = b.y1;
        }
    }
    compact(&r->x);
    compact(&r->y);
    size_t cells = (size_t)r->x.n * r->y.n;
    if (cells > (1u << 19) || cells * r->count > (1u << 25)) return false;
    r->values = mem_zero(cells, sizeof(Sum));
    return r->values != NULL;
}

static Sum visible(const Repeat *r, double x, double y)
{
    for (int i = r->count; i > 0;) {
        const Draw *d = r->rect[i - 1].source;
        int w = 0;
        do {
            Rect s = r->rect[--i];
            if (s.b.x0 <= x && x < s.b.x1 && s.b.y0 <= y && y < s.b.y1) w += s.direction;
        } while (i && r->rect[i - 1].source == d);
        if (d->even ? (w & 1) : w) {
            Color c = d->ink.color;
            return (Sum){c.r, c.g, c.b, 1};
        }
    }
    return (Sum){0};
}

static void prepare(Repeat *r)
{
    for (int j = 1; j < r->y.n; ++j) {
        Sum *row = r->values + (size_t)j * r->x.n;
        for (int i = 1; i < r->x.n; ++i) {
            Sum c = visible(r, r->x.x[i - 1], r->y.x[j - 1]);
#ifndef EMIPDF_NO_REPEAT_SUM
            double area = (r->x.x[i] - r->x.x[i - 1]) * (r->y.x[j] - r->y.x[j - 1]);
            Sum *prev = row - r->x.n;
            row[i] = plus(plus(plus(row[i - 1], prev[i], 1), prev[i - 1], -1), c, area);
#else
            row[i] = c;
#endif
        }
    }
}

#ifndef EMIPDF_NO_REPEAT_SUM
static void point(Weights *out, const Axis *a, double x, double sign)
{
    int i = 0, j = a->n - 1;
    while (j - i > 1) {
        int k = (i + j) / 2;
        if (x < a->x[k]) j = k;
        else i = k;
    }
    double v = (x - a->x[i]) / (a->x[j] - a->x[i]);
    if (i) {
        out->index[out->n] = i;
        out->w[out->n++] = sign * (1 - v);
    }
    out->index[out->n] = j;
    out->w[out->n++] = sign * v;
}

static Weights weights(const Axis *axis, double a, double b)
{
    Weights s = {0};
    double x = a - axis->lo, y = b - axis->lo, step = axis->step;
    double u = floor(x / step), v = floor(y / step);
    if (u != v) {
        s.index[s.n] = axis->n - 1;
        s.w[s.n++] = v - u;
    }
    point(&s, axis, x - u * step, -1);
    point(&s, axis, y - v * step, 1);
    return s;
}
#else
static double length(const Axis *axis, int i, double a, double b)
{
    double lo = axis->x[i - 1], width = axis->x[i] - lo, step = axis->step;
    double x = a - axis->lo, y = b - axis->lo;
    double u = floor(x / step), v = floor(y / step);
    return (v - u) * width + fmax(0, fmin(width, y - v * step - lo)) - fmax(0, fmin(width, x - u * step - lo));
}
#endif

static bool row(void *ctx, int idx, int slot)
{
    (void)slot;
    Repeat *r = ctx;
    int y = r->y0 + idx;
    Box clip = r->clip;
    double top = fmax(y, clip.y0), bottom = fmin(y + 1., clip.y1);
    if (top >= bottom) return true;
#ifndef EMIPDF_NO_REPEAT_SUM
    if (r->const_row && top == y && bottom == y + 1.) {
        Byte *dst = r->im->data + 3 * ((size_t)y * r->im->w + r->x0);
        memcpy(dst, r->const_row, 3 * (size_t)(r->x1 - r->x0));
        return true;
    }
    Weights v = weights(&r->y, top, bottom);
#endif
    double oa = r->outer_alpha;
    int x0 = r->x0, x1 = r->x1;
    Byte *dst = r->im->data + 3 * ((size_t)y * r->im->w + x0);
    for (int x = x0; x < x1; ++x, dst += 3) {
        Sum out = {0};
#ifndef EMIPDF_NO_REPEAT_SUM
        const Weights *u = r->ux + (x - x0);
        for (int j = 0; j < v.n; ++j) {
            Sum *p = r->values + (size_t)v.index[j] * r->x.n;
            for (int i = 0; i < u->n; ++i) out = plus(out, p[u->index[i]], u->w[i] * v.w[j]);
        }
#else
        double left = fmax(x, clip.x0), right = fmin(x + 1., clip.x1);
        for (int j = 1; j < r->y.n; ++j) {
            Sum *p = r->values + (size_t)j * r->x.n;
            double dy = length(&r->y, j, top, bottom);
            if (dy)
                for (int i = 1; i < r->x.n; ++i) out = plus(out, p[i], dy * length(&r->x, i, left, right));
        }
#endif
        double bg = (1 - oa * out.a) / 255.;
        dst[0] = channel(oa * out.r + bg * dst[0]);
        dst[1] = channel(oa * out.g + bg * dst[1]);
        dst[2] = channel(oa * out.b + bg * dst[2]);
    }
    return true;
}

int repeat_fill(Pool *pool, Frame *im, const Placed *op, Box clip)
{
    const Draw *d = op->draw;
    const Program *p = d->ink.pattern;
    Matrix world = concat(op->base, p->matrix), inverse;
    Box b;
    if (d->kind != FILL || !p->complete || !p->pattern || !axial(world) || !invert(world, &inverse) ||
        !axial(op->ctm) || !path_box(d->path, &b) || p->box.x1 - p->box.x0 > p->dx * (1 + 1e-7) ||
        p->box.y1 - p->box.y0 > p->dy * (1 + 1e-7))
        return 0;
    clip = intersect(clip, mapped_box(op->ctm, b));
    if (!nonempty(clip)) return 1;
    Repeat *r = mem_zero(1, sizeof *r);
    if (!r) return 0;
    r->outer_alpha = d->ink.alpha;
    int rc = 0;
    if (collect(r, p, world)) {
        prepare(r);
        r->im = im;
        r->clip = clip;
        r->x0 = (int)floor(clip.x0);
        r->x1 = (int)ceil(clip.x1);
        r->y0 = (int)floor(clip.y0);
        r->y1 = (int)ceil(clip.y1);
        if (r->x0 < 0) r->x0 = 0;
        if (r->x1 > im->w) r->x1 = im->w;
        if (r->y0 < 0) r->y0 = 0;
        if (r->y1 > im->h) r->y1 = im->h;
        int w = r->x1 - r->x0, h = r->y1 - r->y0;
        if (w <= 0 || h <= 0) {
            rc = 1;
            goto done;
        }
#ifndef EMIPDF_NO_REPEAT_SUM
        r->ux = mem_new((size_t)w, sizeof *r->ux);
        if (!r->ux) {
            rc = -1;
            goto done;
        }
        for (int x = r->x0; x < r->x1; ++x) {
            double left = fmax(x, clip.x0), right = fmin(x + 1., clip.x1);
            r->ux[x - r->x0] = weights(&r->x, left, right);
        }
        // When the pattern is constant vertically and opaque, compute one
        // interior scanline and memcpy it across all full interior rows.
        if (r->y.n == 2 && r->outer_alpha == 1 && h >= 8) {
            Byte *crow = mem_new((size_t)w, 3);
            if (crow) {
                double wy = 1.0 / r->y.step;
                const Sum *pv = r->values + r->x.n;
                bool opaque = true;
                for (int k = 0; k < w; ++k) {
                    const Weights *u = r->ux + k;
                    Sum out = {0};
                    for (int i = 0; i < u->n; ++i) out = plus(out, pv[u->index[i]], u->w[i] * wy);
                    if (out.a < 1. - 1e-9) {
                        opaque = false;
                        break;
                    }
                    crow[3 * k] = channel(out.r);
                    crow[3 * k + 1] = channel(out.g);
                    crow[3 * k + 2] = channel(out.b);
                }
                if (opaque) r->const_row = crow;
                else mem_free(crow);
            }
        }
#endif
        rc = parallel(h <= 4 ? NULL : pool, h, row, r) ? 1 : -1;
    }
done:
#ifndef EMIPDF_NO_REPEAT_SUM
    mem_free(r->const_row);
    mem_free(r->ux);
#endif
    mem_free(r->values);
    mem_free(r);
    return rc;
}

// Tiling for strokes, masks and form groups on the Fitz path.
//
// The shared content interpreter can't express all those combinations.
// Provide the PDF pattern resource module for the static MuPDF build.
// This has the three public entry points from pdf/resource.h. The PDF
// interpreter, device, page selection and fallback policy are unchanged.
// A dynamically linked MuPDF that binds its own loader internally will
// continue to use its original one.
//
// Rasterizing a tiny cell at one subpixel phase and repeatedly translating
// the result to integer pixels produces beats, gaps and spurious overlap.
// A rectangular block of cells is another fundamental unit of the same
// infinite drawing. Keep the artwork as vectors and let the device draw
// many phases before repeating. The contents and resource dictionary
// belong only to the loaded pattern. No page or input object is rewritten.
#include <mupdf/fitz.h>
#include <mupdf/pdf.h>
#include "lex.h"
#include "text.h"
#include <string.h>

static void release_cell(fz_context *ctx, fz_storable *st)
{
    pdf_pattern *p = (pdf_pattern *)st;
    pdf_drop_obj(ctx, p->contents);
    pdf_drop_obj(ctx, p->resources);
    fz_free(ctx, p);
}
// The store tells the patterns of plain pages from the others by this.
static void release_plain(fz_context *ctx, fz_storable *st) { release_cell(ctx, st); }

pdf_pattern *pdf_keep_pattern(fz_context *ctx, pdf_pattern *p)
{ return p ? fz_keep_storable(ctx, &p->storable) : NULL; }

void pdf_drop_pattern(fz_context *ctx, pdf_pattern *p)
{
    if (p) fz_drop_storable(ctx, &p->storable);
}

// Factor a leading rectangular paint out of disjoint cells. Emitting
// the union as one path keeps adjacent backgrounds seamless even where
// two independently antialiased form clips would expose their backdrop.
static size_t base_rect(fz_context *ctx, const pdf_pattern *p, Bytes bytes, fz_buffer *out, int nx, int ny)
{
    if (p->ismask) return 0;
    fz_rect b = p->bbox;
    double x = p->xstep, y = p->ystep;
    if (b.x1 - b.x0 > x * 1.000001 || b.y1 - b.y0 > y * 1.000001) return 0;
    Lexer z = lexer(bytes);
    int n = 0;
    Obj op;
    while ((op = token(&z)).kind == NUMBER)
        if (++n > 4) return 0;
    if (!((n == 3 && word(op, "rg")) || (n == 1 && word(op, "g")) || (n == 4 && word(op, "k")))) return 0;
    const Byte *color_end = z.p;
    double a[4];
    for (int i = 0; i < 4; ++i) {
        op = token(&z);
        if (op.kind != NUMBER || !(fabs(op.num) < 1e20)) return 0;
        a[i] = op.num;
    }
    if (!word(token(&z), "re")) return 0;
    op = token(&z);
    if (!word(op, "f") && !word(op, "F") && !word(op, "f*")) return 0;
    double l = fmax(b.x0, a[0] + fmin(0, a[2])), r = fmin(b.x1, a[0] + fmax(0, a[2]));
    double t = fmax(b.y0, a[1] + fmin(0, a[3])), u = fmin(b.y1, a[1] + fmax(0, a[3]));
    if (!(l < r && t < u)) return 0;
    fz_append_data(ctx, out, bytes.data, (size_t)(color_end - bytes.data));
    fz_append_string(ctx, out, "\n");
    bool full_x = r - l >= x, full_y = u - t >= y;
    for (int j = 0; j < (full_y ? 1 : ny); ++j)
        for (int i = 0; i < (full_x ? 1 : nx); ++i)
            fz_append_printf(ctx, out, "%g %g %g %g re\n", l + i * x, t + j * y, full_x ? x * nx : r - l,
                             full_y ? y * ny : u - t);
    fz_append_string(ctx, out, "f\n");
    return (size_t)(z.p - bytes.data);
}

// Bound the work amplification. In particular no recursive resources,
// inline images, fonts or external objects can be replicated here.
static bool simple_vectors(Bytes bytes)
{
    Lexer z = lexer(bytes);
    for (int k = 0; k < 512; ++k) {
        Obj o = token(&z);
        if (o.kind == END) return true;
        if (o.kind == NUMBER || o.kind == NAME || o.kind == RBRACKET || o.kind == ARRAY) continue;
        if (o.kind != KEYWORD || word(o, "BI") || word(o, "Do") || word(o, "sh") || word(o, "BT") || word(o, "Tf"))
            return false;
    }
    return false;
}

static void compose_block(fz_context *ctx, pdf_pattern *p, Bytes bytes, int nx, int ny)
{
    pdf_document *doc = p->document;
    fz_rect b = p->bbox;
    double x = p->xstep, y = p->ystep;
    fz_buffer *body = NULL, *buffer = NULL;
    pdf_obj *form = NULL, *res = NULL, *content = NULL;
    fz_var(body);
    fz_var(buffer);
    fz_var(form);
    fz_var(res);
    fz_var(content);
    fz_try(ctx)
    {
        buffer = fz_new_buffer(ctx, 1024);
        size_t skip = base_rect(ctx, p, bytes, buffer, nx, ny);
        body = fz_new_buffer_from_copied_data(ctx, bytes.data + skip, bytes.len - skip);
        form = pdf_new_xobject(ctx, doc, b, fz_identity, p->resources, body);
        res = pdf_new_dict(ctx, doc, 1);
        pdf_dict_puts(ctx, pdf_dict_puts_dict(ctx, res, "XObject", 1), "C", form);
        // With overlap on both axes, include the incoming column of
        // neighbours in each row. Crop its contribution at the period
        // boundaries so horizontal blocks are disjoint before tiling
        // vertically. This preserves y-major, x-minor painting order.
        bool halo = b.x1 - b.x0 > x * 1.000001 && b.y1 - b.y0 > y * 1.000001;
        if (halo) fz_append_printf(ctx, buffer, "%g %g %g %g re W n\n", b.x0, b.y0, nx * x, b.y1 - b.y0 + (ny - 1) * y);
        for (int j = 0; j < ny; ++j)
            for (int i = halo ? -1 : 0; i < nx; ++i)
                fz_append_printf(ctx, buffer, "q 1 0 0 1 %g %g cm /C Do Q\n", x * i, y * j);
        content = pdf_add_stream(ctx, doc, buffer, NULL, 0);
        pdf_drop_obj(ctx, p->contents);
        p->contents = content;
        content = NULL;
        pdf_drop_obj(ctx, p->resources);
        p->resources = res;
        res = NULL;
        p->bbox.x1 = halo ? b.x0 + nx * x : b.x1 + (nx - 1) * x;
        p->bbox.y1 += (ny - 1) * y;
        p->xstep *= nx;
        p->ystep *= ny;
    }
    fz_always(ctx)
    {
        fz_drop_buffer(ctx, buffer);
        fz_drop_buffer(ctx, body);
        pdf_drop_obj(ctx, content);
        pdf_drop_obj(ctx, res);
        pdf_drop_obj(ctx, form);
    }
    fz_catch(ctx) fz_rethrow(ctx);
}

// Pick a representative block close to the visible art. In many
// documents one block then spans the entire page, so even the outermost
// repeat can retain its original subpixel phase. This is only an origin
// and cost estimate. The block remains periodic in every coordinate frame.
typedef struct {
    int id, left;
    fz_rect box;
} View;

static bool container_box(fz_context *ctx, pdf_obj *res, fz_rect box, View *view, int depth)
{
    if (!res || depth >= 12 || --view->left < 0) return false;
    pdf_obj *pat = pdf_dict_gets(ctx, res, "Pattern");
    for (int i = 0; i < pdf_dict_len(ctx, pat) && --view->left >= 0; ++i) {
        if (pdf_to_num(ctx, pdf_dict_get_val(ctx, pat, i)) == view->id) {
            view->box = box;
            return true;
        }
    }
    pdf_obj *list = pdf_dict_gets(ctx, res, "XObject");
    for (int i = 0; i < pdf_dict_len(ctx, list) && --view->left >= 0; ++i) {
        pdf_obj *form = pdf_dict_get_val(ctx, list, i);
        if (!pdf_name_eq(ctx, pdf_dict_gets(ctx, form, "Subtype"), PDF_NAME(Form))) continue;
        if (container_box(ctx, pdf_dict_gets(ctx, form, "Resources"), pdf_dict_get_rect(ctx, form, PDF_NAME(BBox)),
                          view, depth + 1))
            return true;
    }
    return false;
}

static void *visible_box(fz_context *ctx, fz_page *fp, void *data)
{
    pdf_page *page = pdf_page_from_fz_page(ctx, fp);
    View *view = data;
    if (!page || view->left <= 0) return NULL;
    pdf_obj *obj = pdf_dict_get_inheritable(ctx, page->obj, PDF_NAME(CropBox));
    if (!obj) obj = pdf_dict_get_inheritable(ctx, page->obj, PDF_NAME(MediaBox));
    if (!obj) return NULL;
    return container_box(ctx, pdf_page_resources(ctx, page), pdf_to_rect(ctx, obj), view, 0) ? data : NULL;
}

static bool view_in_cell(fz_context *ctx, pdf_pattern *p, Box *box)
{
    View view = {.id = p->id, .left = 512};
    if (!fz_process_opened_pages(ctx, (fz_document *)p->document, visible_box, &view)) return false;
    fz_matrix m = p->matrix;
    fz_rect b = view.box;
    Matrix inv;
    if (!(b.x1 > b.x0 && b.y1 > b.y0 && invert((Matrix){m.a, m.b, m.c, m.d, m.e, m.f}, &inv))) return false;
    Box q = mapped_box(inv, (Box){b.x0, b.y0, b.x1, b.y1});
    if (!(fmax(fabs(q.x0), fabs(q.x1)) < 10000 * p->xstep && fmax(fabs(q.y0), fabs(q.y1)) < 10000 * p->ystep))
        return false;
    *box = q;
    return true;
}

static int block_size(double lo, double hi, double base, double step, int limit, double *offset)
{
    double first = floor((lo - base) / step), last = ceil((hi - base) / step);
    int n = (int)fmin(limit, last - first + 2);
    *offset = floor((first + last - n) * .5) * step;
    return n;
}

static void group_repeats(fz_context *ctx, pdf_pattern *p)
{
    fz_rect b = p->bbox;
    fz_matrix m = p->matrix;
    double x = p->xstep, y = p->ystep;
    double dx = x * hypot(m.a, m.b), dy = y * hypot(m.c, m.d);
    if (!(dx > .1 && dy > .1 && dx < 320 && dy < 320 && x < 1e12 && y < 1e12 && fabs(b.x0) < 1e5 * x &&
          fabs(b.y0) < 1e5 * y && b.x1 > b.x0 && b.y1 > b.y0 && b.x1 - b.x0 <= x * 2 && b.y1 - b.y0 <= y * 2))
        return;
    pdf_obj *resources = p->resources;
    if (!resources || pdf_dict_len(ctx, resources) > 8) return;
    for (int i = 0; i < pdf_dict_len(ctx, resources); ++i) {
        const char *key = pdf_to_name(ctx, pdf_dict_get_key(ctx, resources, i));
        if (strcmp(key, "ProcSet") && strcmp(key, "ExtGState") && strcmp(key, "ColorSpace")) return;
    }
    pdf_obj *states = pdf_dict_gets(ctx, resources, "ExtGState");
    if (pdf_dict_len(ctx, states) > 16) return;
    for (int i = 0; i < pdf_dict_len(ctx, states); ++i) {
        pdf_obj *st = pdf_dict_get_val(ctx, states, i);
        if (pdf_dict_gets(ctx, st, "SMask") || pdf_dict_gets(ctx, st, "Font")) return;
    }

    fz_stream *in = pdf_open_stream(ctx, p->contents);
    fz_try(ctx)
    {
        Byte data[8192];
        size_t n = fz_read(ctx, in, data, sizeof data);
        if (n && n < sizeof data && !in->error && simple_vectors((Bytes){data, n})) {
            int limit = (int)fmin(104, sqrt((3u << 20) / (double)n));
            int nx = (int)fmin(limit, ceil(480 / dx)), ny = (int)fmin(limit, ceil(480 / dy));
            Box q;
            double sx = 0, sy = 0;
            if (view_in_cell(ctx, p, &q)) {
                nx = block_size(q.x0, q.x1, b.x0, x, limit, &sx);
                ny = block_size(q.y0, q.y1, b.y0, y, limit, &sy);
            }
            compose_block(ctx, p, (Bytes){data, n}, nx, ny);
            p->matrix.e += m.a * sx + m.c * sy;
            p->matrix.f += m.b * sx + m.d * sy;
        }
    }
    fz_always(ctx) fz_drop_stream(ctx, in);
    fz_catch(ctx) fz_rethrow(ctx);
}

// Recursive tiling can take exponential time on a drawing device,
// even when all descendants occupy less than a pixel. Isolate the
// pattern resource so that the native interpreter can compile its DAG
// independently of unsupported operations elsewhere on this page.
typedef struct {
    int ids[512], n, left;
    size_t bytes;
} Graph;

static bool limited_graph(fz_context *ctx, pdf_obj *obj, Graph *g, int depth)
{
    if (--g->left < 0 || depth > 240) return false;
    if (pdf_is_indirect(ctx, obj)) {
        int id = pdf_to_num(ctx, obj);
        for (int i = 0; i < g->n; ++i)
            if (g->ids[i] == id) return true;
        if (g->n >= 512) return false;
        g->ids[g->n++] = id;
        if (pdf_is_stream(ctx, obj)) {
            int n = pdf_dict_get_int(ctx, obj, PDF_NAME(Length));
            if (n < 0 || (size_t)n > g->bytes || pdf_dict_get_int(ctx, obj, PDF_NAME(PatternType)) != 1) return false;
            g->bytes -= n;
        }
        obj = pdf_resolve_indirect(ctx, obj);
        if (!obj || pdf_is_indirect(ctx, obj)) return false;
    }
    if (pdf_is_dict(ctx, obj)) {
        pdf_obj *mode = pdf_dict_gets(ctx, obj, "BM");
        if ((mode && !pdf_name_eq(ctx, mode, PDF_NAME(Normal))) || pdf_dict_gets(ctx, obj, "SMask")) return false;
        for (int i = 0; i < pdf_dict_len(ctx, obj); ++i)
            if (!limited_graph(ctx, pdf_dict_get_val(ctx, obj, i), g, depth + 1)) return false;
    } else if (pdf_is_array(ctx, obj)) {
        for (int i = 0; i < pdf_array_len(ctx, obj); ++i)
            if (!limited_graph(ctx, pdf_array_get(ctx, obj, i), g, depth + 1)) return false;
    } else if (pdf_is_string(ctx, obj) && pdf_to_str_len(ctx, obj) > 1024) return false;
    return true;
}

static fz_buffer *pattern_document(fz_context *ctx, pdf_obj *obj)
{
    pdf_document *doc = NULL;
    pdf_obj *res = NULL, *page = NULL, *cell = NULL;
    fz_buffer *data = NULL, *code = NULL;
    fz_output *out = NULL;
    fz_var(doc);
    fz_var(res);
    fz_var(page);
    fz_var(cell);
    fz_var(data);
    fz_var(code);
    fz_var(out);
    fz_try(ctx)
    {
        doc = pdf_create_document(ctx);
        cell = pdf_graft_object(ctx, doc, obj);
        res = pdf_new_dict(ctx, doc, 1);
        pdf_dict_puts(ctx, pdf_dict_puts_dict(ctx, res, "Pattern", 1), "P", cell);
        code = fz_new_buffer(ctx, 64);
        fz_append_string(ctx, code, "/Pattern cs /P scn 0 0 1 1 re f\n");
        page = pdf_add_page(ctx, doc, (fz_rect){0, 0, 1, 1}, 0, res, code);
        pdf_insert_page(ctx, doc, 0, page);
        data = fz_new_buffer(ctx, 4096);
        out = fz_new_output_with_buffer(ctx, data);
        pdf_write_document(ctx, doc, out, &pdf_default_write_options);
        fz_close_output(ctx, out);
    }
    fz_always(ctx)
    {
        fz_drop_output(ctx, out);
        fz_drop_buffer(ctx, code);
        pdf_drop_obj(ctx, page);
        pdf_drop_obj(ctx, res);
        pdf_drop_obj(ctx, cell);
        pdf_drop_document(ctx, doc);
    }
    fz_catch(ctx)
    {
        fz_drop_buffer(ctx, data);
        fz_rethrow(ctx);
    }
    return data;
}

// Store one block with the image rows joined before interpolation.
// The optional alpha plane uses the same sampling and positioning.
static pdf_obj *image_plane(fz_context *ctx, pdf_document *doc, Byte *pixels, int w, int h, int nc, int nx, int ny,
                            pdf_obj *mask)
{
    fz_buffer *data = NULL;
    pdf_obj *ref = NULL, *dict = pdf_new_dict(ctx, doc, 10);
    fz_var(ref);
    fz_var(data);
    fz_try(ctx)
    {
        pdf_dict_put(ctx, dict, PDF_NAME(Type), PDF_NAME(XObject));
        pdf_dict_put(ctx, dict, PDF_NAME(Subtype), PDF_NAME(Image));
        pdf_dict_put(ctx, dict, PDF_NAME(ColorSpace), nc == 3 ? PDF_NAME(DeviceRGB) : PDF_NAME(DeviceGray));
        pdf_dict_put_int(ctx, dict, PDF_NAME(Width), w * nx);
        pdf_dict_put_int(ctx, dict, PDF_NAME(Height), h * ny);
        pdf_dict_put_int(ctx, dict, PDF_NAME(BitsPerComponent), 8);
        if (mask) pdf_dict_put(ctx, dict, PDF_NAME(SMask), mask);
        data = fz_new_buffer(ctx, (size_t)w * h * nc * nx * ny);
        for (int j = 0; j < ny; ++j)
            for (int y = 0; y < h; ++y)
                for (int i = 0; i < nx; ++i) fz_append_data(ctx, data, pixels + y * w * nc, w * nc);
        ref = pdf_add_stream(ctx, doc, data, dict, 0);
    }
    fz_always(ctx)
    {
        pdf_drop_obj(ctx, dict);
        fz_drop_buffer(ctx, data);
    }
    fz_catch(ctx) fz_rethrow(ctx);
    return ref;
}

// Some shallow patterns use operators (in particular, a pattern as a
// stroke colour) which the native parser cannot compile yet. Render a
// high-resolution unit of these with the PDF interpreter. Keep the
// underlying tile calls as vectors and let the clipping path impose
// the BBox separately for every contributing neighbour.
static _Thread_local int rendering_cell;

static void draw_unit(fz_context *ctx, pdf_pattern *p, int w, int h, Byte *rgb, Byte *alpha)
{
    fz_pixmap *pix = NULL;
    fz_path *clip = NULL;
    fz_device *dev = NULL;
    pdf_processor *proc = NULL;
    fz_var(pix);
    fz_var(clip);
    fz_var(dev);
    fz_var(proc);
    fz_var(rgb);
    fz_var(alpha);
    ++rendering_cell;
    fz_try(ctx)
    {
        pix = fz_new_pixmap(ctx, fz_device_rgb(ctx), w, h, NULL, 1);
        fz_clear_pixmap(ctx, pix);
        dev = fz_new_draw_device(ctx, fz_identity, pix);
        clip = fz_new_path(ctx);
        fz_rect b = p->bbox;
        fz_rectto(ctx, clip, b.x0, b.y0, b.x1, b.y1);
        double x = p->xstep, y = p->ystep;
        double a = w / x, d = -h / y;
        int left = (b.x1 - b.x0) > x * 1.000001 ? -1 : 0;
        int bottom = (b.y1 - b.y0) > y * 1.000001 ? -1 : 0;
        for (int j = bottom; j <= 0; ++j)
            for (int i = left; i <= 0; ++i) {
                fz_matrix mat = {a, 0, 0, d, i * w - b.x0 * a, (1 - j) * h - b.y0 * d};
                fz_clip_path(ctx, dev, clip, 0, mat, fz_infinite_rect);
                proc = pdf_new_run_processor(ctx, p->document, dev, mat, -1, "View", NULL, NULL, NULL, NULL, NULL);
                pdf_process_contents(ctx, proc, p->document, p->resources, p->contents, NULL, NULL);
                pdf_close_processor(ctx, proc);
                pdf_drop_processor(ctx, proc);
                proc = NULL;
                fz_pop_clip(ctx, dev);
            }
        fz_close_device(ctx, dev);
        for (int row = 0; row < h; ++row) {
            const Byte *src = pix->samples + row * pix->stride;
            for (int col = 0; col < w; ++col, src += 4) {
                unsigned v = src[3];
                *alpha++ = v;
                for (int c = 0; c < 3; ++c) {
                    unsigned channel_value = v ? (src[c] * 255u + v / 2) / v : 0;
                    *rgb++ = channel_value > 255 ? 255 : channel_value;
                }
            }
        }
    }
    fz_always(ctx)
    {
        --rendering_cell;
        pdf_drop_processor(ctx, proc);
        fz_drop_path(ctx, clip);
        fz_drop_device(ctx, dev);
        fz_drop_pixmap(ctx, pix);
    }
    fz_catch(ctx) fz_rethrow(ctx);
}

static bool filtered_image(fz_context *ctx, pdf_pattern *p)
{
    fz_matrix m = p->matrix;
    double x = p->xstep, y = p->ystep;
    double dx = x * hypot(m.a, m.b), dy = y * hypot(m.c, m.d);
    bool nested = pdf_dict_len(ctx, pdf_dict_gets(ctx, p->resources, "Pattern")) != 0;
    fz_rect box = p->bbox;
    if (p->ismask || !nested ||
        !(dx > .01 && dx < 512 && dy > .01 && dy < 512 && x > 1e-10 && y > 1e-10 && x < 1e10 && y < 1e10 &&
          fabs(box.x0) < 1e5 * x && fabs(box.y0) < 1e5 * y && box.x1 > box.x0 && box.y1 > box.y0 &&
          box.x1 - box.x0 <= x * 2 && box.y1 - box.y0 <= y * 2))
        return false;
    Graph g = {.left = 32768, .bytes = 4u << 20};
    if (!limited_graph(ctx, p->contents, &g, 0)) return false;
    int w = (int)fmin(320, fmax(72, ceil(dx * 4))), h = (int)fmin(320, fmax(72, ceil(dy * 4)));
    fz_buffer *data = NULL, *code = NULL;
    pdf_obj *res = NULL, *mask = NULL, *image = NULL;
    Byte *pixels = NULL;
    bool ok = false;
    fz_var(data);
    fz_var(code);
    fz_var(res);
    fz_var(mask);
    fz_var(image);
    fz_var(pixels);
    fz_var(ok);
    fz_try(ctx)
    {
        pixels = fz_malloc(ctx, 4 * w * h);
        Byte *alpha = pixels + 3 * w * h;
        bool done = false;
        if (nested) {
            data = pattern_document(ctx, p->contents);
            Byte *raw;
            size_t size = fz_buffer_storage(ctx, data, &raw);
            done = tile_texture((Bytes){raw, size}, w, h, pixels, alpha);
        }
        if (!done && g.n <= 12) {
            draw_unit(ctx, p, w, h, pixels, alpha);
            done = true;
        }
        if (done) {
            int nx = 1536 / w, ny = 1536 / h;
            fz_rect b = p->bbox;
            double sx = -floor(b.x0 / x + nx * .5) * x, sy = -floor(b.y0 / y + ny * .5) * y;
            Box q;
            if (view_in_cell(ctx, p, &q)) {
                nx = block_size(q.x0, q.x1, b.x0, x, nx, &sx);
                ny = block_size(q.y0, q.y1, b.y0, y, ny, &sy);
            }
            pdf_document *doc = p->document;
            for (int i = 0; i < w * h; ++i)
                if (alpha[i] != 255) {
                    mask = image_plane(ctx, doc, alpha, w, h, 1, nx, ny, NULL);
                    break;
                }
            image = image_plane(ctx, doc, pixels, w, h, 3, nx, ny, mask);
            res = pdf_new_dict(ctx, doc, 1);
            pdf_dict_puts(ctx, pdf_dict_puts_dict(ctx, res, "XObject", 1), "T", image);
            code = fz_new_buffer(ctx, 128);
            fz_append_printf(ctx, code, "q %g 0 0 %g %g %g cm /T Do Q\n", x * nx, y * ny, b.x0, b.y0);
            pdf_obj *stream = pdf_add_stream(ctx, doc, code, NULL, 0);
            pdf_drop_obj(ctx, p->contents);
            pdf_drop_obj(ctx, p->resources);
            p->contents = stream;
            p->resources = res;
            res = NULL;
            p->bbox.x1 = b.x0 + nx * x;
            p->bbox.y1 = b.y0 + ny * y;
            p->xstep *= nx;
            p->ystep *= ny;
            p->matrix.e += m.a * sx + m.c * sy;
            p->matrix.f += m.b * sx + m.d * sy;
            ok = true;
        }
    }
    fz_always(ctx)
    {
        fz_drop_buffer(ctx, data);
        fz_drop_buffer(ctx, code);
        fz_free(ctx, pixels);
        pdf_drop_obj(ctx, res);
        pdf_drop_obj(ctx, mask);
        pdf_drop_obj(ctx, image);
    }
    fz_catch(ctx) fz_rethrow(ctx);
    return ok;
}

pdf_pattern *pdf_load_pattern(fz_context *ctx, pdf_document *doc, pdf_obj *obj)
{
    fz_store_drop_fn *release = plain_page ? release_plain : release_cell;
    pdf_pattern *p = pdf_find_item(ctx, release, obj);
    if (p) {
        blocks_used |= pdf_to_num(ctx, p->contents) != p->id;
        return p;
    }
    p = fz_malloc_struct(ctx, pdf_pattern);
    FZ_INIT_STORABLE(p, 1, release);
    fz_try(ctx)
    {
        p->document = doc;
        p->ismask = pdf_dict_get_int(ctx, obj, PDF_NAME(PaintType)) == 2;
        p->xstep = fabsf(pdf_dict_get_real(ctx, obj, PDF_NAME(XStep)));
        p->ystep = fabsf(pdf_dict_get_real(ctx, obj, PDF_NAME(YStep)));
        if (!p->xstep || !p->ystep) fz_throw(ctx, FZ_ERROR_FORMAT, "Zero tiling step");
        p->bbox = pdf_dict_get_rect(ctx, obj, PDF_NAME(BBox));
        p->matrix = pdf_dict_get_matrix(ctx, obj, PDF_NAME(Matrix));
        p->id = pdf_to_num(ctx, obj);
        p->contents = pdf_keep_obj(ctx, obj);
        p->resources = pdf_keep_obj(ctx, pdf_dict_get(ctx, obj, PDF_NAME(Resources)));
        p->uses_blending = pdf_pattern_uses_blending(ctx, obj, NULL);
        fz_try(ctx)
        {
            if (!rendering_cell && !plain_page && !filtered_image(ctx, p)) group_repeats(ctx, p);
            blocks_used |= pdf_to_num(ctx, p->contents) != p->id;
        }
        fz_catch(ctx)
        {
            fz_rethrow_if(ctx, FZ_ERROR_SYSTEM);
            fz_ignore_error(ctx);
        }
        // A cell that is filled with its own pattern has stored it meanwhile.
        pdf_pattern *stored = pdf_find_item(ctx, release, obj);
        if (stored) pdf_drop_pattern(ctx, stored);
        else pdf_store_item(ctx, obj, p, sizeof *p);
    }
    fz_catch(ctx)
    {
        pdf_drop_pattern(ctx, p);
        fz_rethrow(ctx);
    }
    return p;
}
