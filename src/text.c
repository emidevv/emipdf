// SPDX-License-Identifier: AGPL-3.0-or-later
#include "text.h"
#include "installed.h"
#include "type3.h"
#include "paint.h"
#include "program.h"
#include "codes.h"
#include "flate.h"
#include "native_fitz.h"
#include <mupdf/pdf.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>

// ---- Outlines ------------------------------------------------------------
// The library closes only the last contour of a glyph. For a fill that is
// all the same, for a stroke every other one would get ends instead of a join.
static bool close_last(Builder *b) { return !b->n || close_path(b); }
static void move_to(fz_context *ctx, void *b, float x, float y)
{
    if (!close_last(b) || !vertex(b, MOVE, x, y)) fz_throw(ctx, FZ_ERROR_LIMIT, "glyph outline");
}
static void line_to(fz_context *ctx, void *b, float x, float y)
{
    if (!vertex(b, LINE, x, y)) fz_throw(ctx, FZ_ERROR_LIMIT, "glyph outline");
}
static void curve_to(fz_context *ctx, void *b, float x, float y, float u, float v, float a, float d)
{
    if (!cubic(b, (Point){x, y}, (Point){u, v}, (Point){a, d})) fz_throw(ctx, FZ_ERROR_LIMIT, "glyph outline");
}
static void close_contour(fz_context *ctx, void *b)
{
    if (!close_path(b)) fz_throw(ctx, FZ_ERROR_LIMIT, "glyph outline");
}

// Throw if the font cannot give an outline. A blank glyph has an empty one.
static void trace(fz_context *ctx, fz_font *font, int gid, Arena *arena, Path *result)
{
    static const fz_path_walker methods = {
        .moveto = move_to, .lineto = line_to, .curveto = curve_to, .closepath = close_contour};
    fz_path *path = NULL;
    Builder builder = {0};
    fz_var(path);
    fz_var(builder);
    fz_try(ctx)
    {
        path = fz_outline_glyph(ctx, font, gid, fz_identity);
        if (!path) fz_throw(ctx, FZ_ERROR_UNSUPPORTED, "no outline");
        fz_walk_path(ctx, path, &methods, &builder);
        if (!close_last(&builder) || !freeze(&builder, arena, result)) fz_throw(ctx, FZ_ERROR_LIMIT, "glyph memory");
    }
    fz_always(ctx)
    {
        fz_drop_path(ctx, path);
        clear_path(&builder);
    }
    fz_catch(ctx) fz_rethrow(ctx);
}

#if FZ_VERSION_MAJOR == 1 && FZ_VERSION_MINOR == 28
// ---- Glyphs of the pages that go to the library --------------------------
// On a page that MuPDF draws, every glyph would come from a cache of pictures
// that are moved to a quarter of a pixel, upright lines of text and
// glyphs of 48 pixels to a whole one. That is off by up to half a pixel.
// The functions below stand in for that cache (draw-glyph.c of the library)
// when the program is linked. They give the draw device a picture made for the
// very place of each glyph, with the exact area of the filled or stroked
// outline. Without a picture the device paints the outline itself. They are
// weak, so the library's own win without an error should anything else in it
// be needed that lives in the same object file.
#if defined(__GNUC__)
#define STAND_IN __attribute__((weak))
#else
#define STAND_IN
#endif
// Declared in private headers of the library, in version 1.28 as follows.
fz_glyph *fz_render_t3_glyph(fz_context *, fz_font *, int, fz_matrix, fz_colorspace *, const fz_irect *, int);
void fz_new_glyph_cache_context(fz_context *);
struct fz_glyph_cache *fz_keep_glyph_cache(fz_context *);
void fz_drop_glyph_cache_context(fz_context *);
fz_glyph *fz_new_glyph_from_pixmap(fz_context *, fz_pixmap *);
fz_glyph *fz_render_glyph(fz_context *, fz_font *, int, fz_matrix *, fz_colorspace *, const fz_irect *, int, int);
fz_glyph *fz_render_stroked_glyph(fz_context *, fz_font *, int, fz_matrix *, fz_matrix, fz_colorspace *,
                                  const fz_stroke_state *, const fz_irect *, int);

// Unit tests link this file without the painter.
STAND_IN bool paint(Pool *pool, Frame *im, const Placed *ops, int count, bool clear)
{
    (void)pool;
    (void)im;
    (void)ops;
    (void)count;
    (void)clear;
    return false;
}
STAND_IN bool stroke_outline(Builder *out, Path input, Matrix m, Pen pen, double tol)
{
    (void)out;
    (void)input;
    (void)m;
    (void)pen;
    (void)tol;
    return false;
}

// Each context keeps the outlines it has met. No context is shared between
// threads in this program.
#define KNOWN 4096
typedef struct {
    fz_font *font;
    int gid;
    Path path;
} Known;
struct fz_glyph_cache {
    int refs, count;
    Arena arena;
    Known entry[KNOWN];
};

STAND_IN void fz_new_glyph_cache_context(fz_context *ctx)
{
    ctx->glyph_cache = fz_malloc_struct(ctx, struct fz_glyph_cache);
    ctx->glyph_cache->refs = 1;
}
STAND_IN struct fz_glyph_cache *fz_keep_glyph_cache(fz_context *ctx)
{
    ++ctx->glyph_cache->refs;
    return ctx->glyph_cache;
}
STAND_IN void fz_purge_glyph_cache(fz_context *ctx)
{
    struct fz_glyph_cache *c = ctx->glyph_cache;
    for (int i = 0; i < KNOWN; ++i) fz_drop_font(ctx, c->entry[i].font);
    memset(c->entry, 0, sizeof c->entry);
    c->count = 0;
    reset(&c->arena);
}
STAND_IN void fz_drop_glyph_cache_context(fz_context *ctx)
{
    if (!ctx || !ctx->glyph_cache) return;
    if (!--ctx->glyph_cache->refs) {
        fz_purge_glyph_cache(ctx);
        fz_free(ctx, ctx->glyph_cache);
    }
    ctx->glyph_cache = NULL;
}
STAND_IN void fz_dump_glyph_cache_stats(fz_context *ctx, fz_output *out)
{
    (void)ctx;
    (void)out;
}

static Path known_outline(fz_context *ctx, fz_font *font, int gid)
{
    struct fz_glyph_cache *c = ctx->glyph_cache;
    if (c->count >= KNOWN * 3 / 4) fz_purge_glyph_cache(ctx);
    size_t slot = ((uintptr_t)font / 64 * 31 + (unsigned)gid * (size_t)2654435761u) % KNOWN;
    Known *e = c->entry + slot;
    while (e->font && (e->font != font || e->gid != gid)) e = ++slot % KNOWN + c->entry;
    if (!e->font) {
        Path path;
        trace(ctx, font, gid, &c->arena, &path);
        *e = (Known){fz_keep_font(ctx, font), gid, path};
        ++c->count;
    }
    return e->path;
}

// The pen lies in user space, the device adds the page to it. Lines thinner
// than a fifth of a pixel get that width, as everywhere else in the library.
static bool pen_of(const fz_stroke_state *s, double scale, Pen *pen, Dash **dash)
{
    if (s->dash_len < 0 || s->dash_len > 256 || !(s->linewidth >= 0 && scale > 0)) return false;
    *pen = (Pen){.width = fmax(s->linewidth, 0.2 / scale),
                 .miter = s->miterlimit,
                 .cap = s->start_cap == FZ_LINECAP_ROUND    ? 1
                        : s->start_cap == FZ_LINECAP_SQUARE ? 2
                                                            : 0,
                 .join = s->linejoin == FZ_LINEJOIN_ROUND   ? 1
                         : s->linejoin == FZ_LINEJOIN_BEVEL ? 2
                                                            : 0};
    if (!s->dash_len) return true;
    int n = s->dash_len;
    double period = 0, on = 0;
    for (int i = 0; i < n; ++i) {
        if (!(s->dash_list[i] >= 0)) return false;
        period += s->dash_list[i];
        if (!(i & 1)) on += s->dash_list[i];
    }
    if (!(period > 0 && s->dash_phase >= 0)) return false;
    Dash *d = *dash = mem_new(1, sizeof *d + (size_t)n * sizeof(double));
    if (!d) return false;
    *d = (Dash){.n = n,
                .duty = n % 2 ? 0.5 : on / period,
                .period = n % 2 ? 2 * period : period,
                .lengths = (double *)(d + 1)};
    d->phase = fmod(s->dash_phase, d->period);
    for (int i = 0; i < n; ++i) d->lengths[i] = s->dash_list[i];
    pen->dash = d;
    return true;
}

// Coverage of the outline at its place within the pixel, NULL if the device
// has to paint it, which it does better with a glyph far larger than any page.
// On success *m keeps only the whole pixels, because some callers round it
// down and others cut off the fraction.
// The library asks nobody between the letters of a text, nor inside a Type 3 glyph.
static void go_on(fz_context *ctx)
{
    if (mem_page_over()) fz_throw(ctx, FZ_ERROR_ABORT, "page given up");
}

static fz_glyph *picture(fz_context *ctx, fz_font *font, int gid, fz_matrix *m, const fz_matrix *user,
                         const fz_stroke_state *stroke, const fz_irect *scissor)
{
    const double x = floor(m->e), y = floor(m->f);
    Matrix to = {m->a, m->b, m->c, m->d, m->e - x, m->f - y};
    Builder flat = {0};
    Dash *dash = NULL;
    Frame im = {0};
    fz_pixmap *mask = NULL;
    fz_var(flat);
    fz_var(dash);
    fz_var(im);
    fz_var(mask);
    fz_try(ctx)
    {
        const double tolerance = 1. / 64;
        Path path = known_outline(ctx, font, gid);
        const Box window = {scissor->x0 - x, scissor->y0 - y, scissor->x1 - x, scissor->y1 - y};
        // Miters reach out furthest from a corner, or square ends.
        const double reach = stroke ? stroke->linewidth * fmax(2, stroke->miterlimit) / 2 : 0;
        const double pad = stroke ? 1 + reach * fz_matrix_max_expansion(*user) : 0;
        Box b = outline_box(path, to);
        b = intersect((Box){b.x0 - pad, b.y0 - pad, b.x1 + pad, b.y1 + pad}, window);
        const bool seen = path.n && nonempty(b);
        bool ok = seen && fabs(x) < 1e6 && fabs(y) < 1e6 && fz_matrix_max_expansion(*m) < 1 << 15;
        if (ok && stroke) {
            Matrix pen_m = {user->a, user->b, user->c, user->d, 0, 0}, back;
            Pen pen;
            double scale = sqrt(fabs(determinant(pen_m)));
            Builder em = {0};
            ok = invert(pen_m, &back) && pen_of(stroke, scale, &pen, &dash);
            back = concat(back, to);
            for (int i = 0; ok && i < path.n; ++i) {
                Point p = map(back, path.v[i].p.x, path.v[i].p.y);
                ok = vertex(&em, path.v[i].verb, p.x, p.y);
            }
            ok = ok && stroke_outline(&flat, view_path(&em), pen_m, pen, tolerance);
            clear_path(&em);
        } else if (ok) ok = flatten(&flat, path, to, tolerance);
        b = intersect(outline_box(view_path(&flat), IDENTITY), window);
        if (!seen || (ok && !nonempty(b))) {
            // Without a picture the library would begin anew with the outline.
            mask = fz_new_pixmap_with_bbox(ctx, NULL, (fz_irect){0, 0, 1, 1}, NULL, 1);
            fz_clear_pixmap(ctx, mask);
            m->e = m->f = 0;
        } else if (ok) {
            fz_irect area = {(int)floor(b.x0), (int)floor(b.y0), (int)ceil(b.x1), (int)ceil(b.y1)};
            im.w = area.x1 - area.x0;
            im.h = area.y1 - area.y0;
            im.data = mem_new((size_t)im.w * im.h, 3);
            for (int i = 0; i < flat.n; ++i) {
                flat.v[i].p.x -= area.x0;
                flat.v[i].p.y -= area.y0;
            }
            Draw ink = {.kind = FILL, .ctm = IDENTITY, .ink.alpha = 1, .path = view_path(&flat)};
            Placed placed = {&ink, IDENTITY, IDENTITY, {0, 0, im.w, im.h}};
            if (im.data && paint(NULL, &im, &placed, 1, true)) {
                mask = fz_new_pixmap_with_bbox(ctx, NULL, area, NULL, 1);
                for (int j = 0; j < im.h; ++j) {
                    const Byte *from = im.data + (size_t)j * im.w * 3;
                    Byte *row = mask->samples + (size_t)j * mask->stride;
                    for (int i = 0; i < im.w; ++i) row[i] = (Byte)(255 - from[3 * i]);
                }
                m->e = (float)x;
                m->f = (float)y;
            }
        }
    }
    fz_always(ctx)
    {
        clear_path(&flat);
        mem_free(dash);
        mem_free(im.data);
    }
    fz_catch(ctx)
    {
        fz_drop_pixmap(ctx, mask);
        fz_rethrow_if(ctx, FZ_ERROR_SYSTEM);
        fz_report_error(ctx);
        return NULL;
    }
    return mask ? fz_new_glyph_from_pixmap(ctx, mask) : NULL;
}

STAND_IN float fz_subpixel_adjust(fz_context *ctx, fz_matrix *m, fz_matrix *within, unsigned char *qe,
                                  unsigned char *qf)
{
    (void)ctx;
    *within = *m;
    m->e = floorf(m->e);
    m->f = floorf(m->f);
    within->e -= m->e;
    within->f -= m->f;
    *qe = *qf = 0;
    return fz_matrix_expansion(*m);
}

// A picture of a Type 3 glyph has to come from the library, which runs the
// program of the glyph. Only its place is ours.
STAND_IN fz_glyph *fz_render_glyph(fz_context *ctx, fz_font *font, int gid, fz_matrix *m, fz_colorspace *model,
                                   const fz_irect *scissor, int alpha, int aa)
{
    (void)alpha;
    go_on(ctx);
    if (fz_font_ft_face(ctx, font)) return picture(ctx, font, gid, m, NULL, NULL, scissor);
    fz_matrix within;
    unsigned char qe, qf;
    if (!(fabsf(m->e) < 1e6f && fabsf(m->f) < 1e6f)) return NULL;
    fz_subpixel_adjust(ctx, m, &within, &qe, &qf);
    fz_irect window = fz_translate_irect(*scissor, -(int)m->e, -(int)m->f);
    return fz_render_t3_glyph(ctx, font, gid, within, model, &window, aa);
}

STAND_IN fz_glyph *fz_render_stroked_glyph(fz_context *ctx, fz_font *font, int gid, fz_matrix *m, fz_matrix user,
                                           fz_colorspace *model, const fz_stroke_state *stroke, const fz_irect *scissor,
                                           int aa)
{
    go_on(ctx);
    if (fz_font_ft_face(ctx, font)) return picture(ctx, font, gid, m, &user, stroke, scissor);
    return fz_render_glyph(ctx, font, gid, m, model, scissor, 1, aa);
}

STAND_IN fz_pixmap *fz_render_glyph_pixmap(fz_context *ctx, fz_font *font, int gid, fz_matrix *m,
                                           const fz_irect *scissor, int aa)
{
    (void)ctx;
    (void)font;
    (void)gid;
    (void)m;
    (void)scissor;
    (void)aa;
    return NULL;
}

// ---- Contents of the pages that go to the library ------------------------
// The functions below stand in for pdf-run.c of the library, which sends the
// contents of a page to a device, in the same way as the ones above. The
// operators remain those of the library. Only text is different:
// - A Type 3 glyph is painted in every mode but 3 and never becomes part of
//   the clip. The library leaves it out in mode 7, takes the stroke away from
//   the text before it, and forgets the clip of the text object if the last
//   glyph is not part of it.
// - A page with visible text is drawn finer and then reduced. The library
//   blends the edge of each figure on its own. Where a glyph is painted and is
//   also the clip of what comes next, the first colour would remain visible
//   all around it, no matter how exact the two pictures are.
// - Finer drawing takes up to nine times as long, a pattern in blocks of cells
//   (repeat.c) thousands of times. Past some seconds of processor time this
//   ends with FZ_ERROR_ABORT, and fallback_page starts again without either.
bool plain_page, blocks_used;
static fz_cookie *volatile finer;  // of the finer drawing
static volatile sig_atomic_t late;
static void hurry(int sig)
{
    (void)sig;
    late = 1;
    if (finer) finer->abort = 1;
}
static void allow(int seconds)
{
    struct itimerval limit = {.it_value = {.tv_sec = seconds}};
    late = 0;
    if (seconds) signal(SIGVTALRM, hurry);
    setitimer(ITIMER_VIRTUAL, &limit, NULL);
}

typedef struct {
    pdf_font_desc *font;
    int mode;
} TextState;
// A glyph that waits for ET to become part of the clip, if font is set.
typedef struct {
    pdf_font_desc *font;
    char code[4];
    int length;
    bool last;
} Waiting;
typedef struct {
    TextState text;
    Waiting clip;
    size_t base;
} Level;
typedef struct Watch Watch;
struct Watch {
    Watch *outer;
    pdf_processor *proc, plain;  // plain holds the operators of the library
    TextState now;
    Waiting clip;
    Level *saved;
    size_t count, cap, base;  // states below base belong to the streams around this one
    fz_cookie *stop;          // ends the page at the first text that is shown and is a clip
};
static _Thread_local Watch *watching;

static Watch *watch_of(const pdf_processor *proc)
{
    Watch *w = watching;
    while (w->proc != proc) w = w->outer;
    return w;
}

static void set_font(fz_context *ctx, pdf_font_desc **slot, pdf_font_desc *font)
{
    pdf_keep_font(ctx, font);
    pdf_drop_font(ctx, *slot);
    *slot = font;
}

static void save_text(fz_context *ctx, Watch *w)
{
    if (w->count == w->cap) {
        size_t cap = w->cap ? 2 * w->cap : 16;
        Level *p = cap <= 8192 ? mem_resize(w->saved, cap, sizeof *p) : NULL;
        if (!p) fz_throw(ctx, FZ_ERROR_LIMIT, "too many text states");
        w->saved = p;
        w->cap = cap;
    }
    w->saved[w->count++] = (Level){w->now, {0}, w->base};
    pdf_keep_font(ctx, w->now.font);
}
static void restore_text(fz_context *ctx, Watch *w)
{
    pdf_drop_font(ctx, w->now.font);
    w->now = w->saved[--w->count].text;
}

static void on_q(fz_context *ctx, pdf_processor *proc)
{
    Watch *w = watch_of(proc);
    save_text(ctx, w);
    w->plain.op_q(ctx, proc);
}
static void on_Q(fz_context *ctx, pdf_processor *proc)
{
    Watch *w = watch_of(proc);
    if (w->count > w->base) restore_text(ctx, w);
    w->plain.op_Q(ctx, proc);
}
// Forms, patterns and soft masks run on the same processor.
static void on_push(fz_context *ctx, pdf_processor *proc, pdf_obj *resources)
{
    Watch *w = watch_of(proc);
    (void)resources;
    if (late && blocks_used && !plain_page) fz_throw(ctx, FZ_ERROR_ABORT, "cells take too long");
    save_text(ctx, w);
    w->saved[w->count - 1].clip = w->clip;
    w->clip = (Waiting){0};
    w->base = w->count;
}
static pdf_obj *on_pop(fz_context *ctx, pdf_processor *proc)
{
    Watch *w = watch_of(proc);
    if (!w->base) return NULL;
    while (w->count > w->base) restore_text(ctx, w);
    pdf_drop_font(ctx, w->clip.font);
    w->clip = w->saved[w->count - 1].clip;
    w->base = w->saved[w->count - 1].base;
    restore_text(ctx, w);
    return NULL;
}

static void on_Tf(fz_context *ctx, pdf_processor *proc, const char *name, pdf_font_desc *font, float size)
{
    Watch *w = watch_of(proc);
    w->plain.op_Tf(ctx, proc, name, font, size);
    set_font(ctx, &w->now.font, font);
}
static void on_Tr(fz_context *ctx, pdf_processor *proc, int mode)
{
    Watch *w = watch_of(proc);
    w->plain.op_Tr(ctx, proc, mode);
    w->now.mode = mode;
}
static void on_BT(fz_context *ctx, pdf_processor *proc)
{
    Watch *w = watch_of(proc);
    set_font(ctx, &w->clip.font, NULL);
    w->plain.op_BT(ctx, proc);
}
static void on_ET(fz_context *ctx, pdf_processor *proc)
{
    Watch *w = watch_of(proc);
    if (w->clip.font && !w->clip.last) {
        // Make a glyph of the clip the last one again. It has no size here.
        w->plain.op_q(ctx, proc);
        w->plain.op_Tf(ctx, proc, "", w->clip.font, 0);
        w->plain.op_Tr(ctx, proc, 7);
        w->plain.op_Tj(ctx, proc, w->clip.code, (size_t)w->clip.length);
        w->plain.op_Q(ctx, proc);
    }
    set_font(ctx, &w->clip.font, NULL);
    w->plain.op_ET(ctx, proc);
}

// Find the first code of a string that shows a glyph.
static bool first_glyph(pdf_font_desc *font, const char *s, size_t n, Waiting *found)
{
    if (!font || !font->encoding) return false;
    while (n) {
        unsigned char code[4] = {0};
        size_t most = n < sizeof code ? n : sizeof code;
        unsigned value = 0;
        memcpy(code, s, most);
        int length = pdf_decode_cmap(font->encoding, code, code + most, &value);
        if (length < 1 || (size_t)length > most) return false;
        if (pdf_lookup_cmap(font->encoding, (int)value) >= 0) {
            memcpy(found->code, code, sizeof code);
            found->length = length;
            return true;
        }
        s += length;
        n -= (size_t)length;
    }
    return false;
}

// Text is shown now. False if that is left out because the page starts again.
static bool showing(fz_context *ctx, Watch *w, const Waiting *glyph, bool *as_fill)
{
    int mode = w->now.mode;
    if (w->stop && mode > 3 && mode < 7 && !w->proc->hidden && !late) {
        w->stop->abort = 1;
        return false;
    }
    fz_font *font = w->now.font->font;
    bool procedural = font && font->t3procs;
    *as_fill = procedural && mode > 0 && mode < 8 && mode != 3;
    w->clip.last = !procedural && mode > 3 && mode < 8;
    if (w->clip.last) {
        set_font(ctx, &w->clip.font, w->now.font);
        memcpy(w->clip.code, glyph->code, sizeof glyph->code);
        w->clip.length = glyph->length;
    }
    return true;
}
static void show_array(fz_context *ctx, pdf_processor *proc, pdf_obj *array, char *s, size_t n)
{
    Watch *w = watch_of(proc);
    Waiting glyph = {0};
    bool any = !array && first_glyph(w->now.font, s, n, &glyph), as_fill = false;
    for (int i = 0, m = pdf_array_len(ctx, array); i < m && !any; ++i) {
        pdf_obj *v = pdf_array_get(ctx, array, i);
        if (pdf_is_string(ctx, v))
            any = first_glyph(w->now.font, pdf_to_str_buf(ctx, v), pdf_to_str_len(ctx, v), &glyph);
    }
    if (any && !showing(ctx, w, &glyph, &as_fill)) return;
    if (as_fill) {
        w->plain.op_q(ctx, proc);
        w->plain.op_Tr(ctx, proc, 0);
    }
    if (array) w->plain.op_TJ(ctx, proc, array);
    else w->plain.op_Tj(ctx, proc, s, n);
    if (as_fill) w->plain.op_Q(ctx, proc);
}
static void on_TJ(fz_context *ctx, pdf_processor *proc, pdf_obj *array) { show_array(ctx, proc, array, NULL, 0); }
static void on_Tj(fz_context *ctx, pdf_processor *proc, char *s, size_t n) { show_array(ctx, proc, NULL, s, n); }
static void on_quote(fz_context *ctx, pdf_processor *proc, char *s, size_t n)
{
    watch_of(proc)->plain.op_Tstar(ctx, proc);
    show_array(ctx, proc, NULL, s, n);
}
static void on_quotes(fz_context *ctx, pdf_processor *proc, float word, float character, char *s, size_t n)
{
    watch_of(proc)->plain.op_Tw(ctx, proc, word);
    watch_of(proc)->plain.op_Tc(ctx, proc, character);
    on_quote(ctx, proc, s, n);
}

static void watch(Watch *w, pdf_processor *proc, fz_cookie *stop)
{
    *w = (Watch){.outer = watching, .proc = proc, .plain = *proc, .stop = stop};
    watching = w;
    proc->push_resources = on_push;
    proc->pop_resources = on_pop;
    proc->op_q = on_q;
    proc->op_Q = on_Q;
    proc->op_Tf = on_Tf;
    proc->op_Tr = on_Tr;
    proc->op_BT = on_BT;
    proc->op_ET = on_ET;
    proc->op_TJ = on_TJ;
    proc->op_Tj = on_Tj;
    proc->op_squote = on_quote;
    proc->op_dquote = on_quotes;
}
static void unwatch(fz_context *ctx, Watch *w)
{
    if (!w->proc) return;
    while (w->count) {
        pdf_drop_font(ctx, w->saved[w->count - 1].clip.font);
        restore_text(ctx, w);
    }
    pdf_drop_font(ctx, w->now.font);
    pdf_drop_font(ctx, w->clip.font);
    mem_free(w->saved);
    watching = w->outer;
}

// The contents of the page, or the appearance of one annotation.
static void run_part(fz_context *ctx, pdf_page *page, pdf_annot *annot, fz_device *dev, fz_matrix ctm,
                     const char *usage, fz_cookie *cookie, fz_cookie *stop)
{
    pdf_obj *obj = annot ? pdf_annot_obj(ctx, annot) : page->obj;
    if (annot && pdf_name_eq(ctx, pdf_dict_get(ctx, obj, PDF_NAME(Subtype)), PDF_NAME(Widget)) &&
        (!pdf_dict_get_inheritable(ctx, obj, PDF_NAME(FT)) || !pdf_dict_get_inheritable(ctx, obj, PDF_NAME(T))))
        return;
    pdf_document *doc = page->doc;
    pdf_processor *proc = NULL;
    fz_default_colorspaces *defaults = NULL;
    fz_colorspace *blend = NULL;
    fz_path *path = NULL;
    Watch w = {0};
    bool pushed = false, cropped = false, group = !annot && page->transparency;
    fz_var(proc);
    fz_var(defaults);
    fz_var(blend);
    fz_var(path);
    fz_var(w);
    fz_var(pushed);
    fz_var(cropped);
    fz_var(group);
    if (annot) pdf_annot_push_local_xref(ctx, annot);
    fz_try(ctx)
    {
        defaults = pdf_load_default_colorspaces(ctx, doc, page);
        if (defaults) fz_set_default_colorspaces(ctx, dev, defaults);
        fz_rect area;
        fz_matrix m;
        pdf_page_transform(ctx, page, &area, &m);
        m = fz_concat(m, ctm);
        area = fz_transform_rect(area, m);
        if (group) {
            pdf_obj *dict = pdf_page_group(ctx, page), *space = pdf_dict_get(ctx, dict, PDF_NAME(CS));
            if (!dict) blend = fz_keep_colorspace(ctx, fz_default_output_intent(ctx, defaults));
            else if (space) {
                fz_try(ctx) blend = pdf_load_colorspace(ctx, space);
                fz_catch(ctx)
                {
                    fz_rethrow_if(ctx, FZ_ERROR_TRYLATER);
                    fz_rethrow_if(ctx, FZ_ERROR_SYSTEM);
                    fz_report_error(ctx);
                }
                if (!fz_is_valid_blend_colorspace(ctx, blend)) {
                    fz_drop_colorspace(ctx, blend);
                    blend = NULL;
                }
            }
            fz_begin_group(ctx, dev, area, blend, 1, 0, FZ_BLEND_NORMAL, 1);
        }
        if (!annot) {
            fz_rect media = pdf_dict_get_inheritable_rect(ctx, obj, PDF_NAME(MediaBox)), crop = media;
            pdf_obj *box = pdf_dict_get_inheritable(ctx, obj, PDF_NAME(CropBox));
            if (box) crop = pdf_to_rect(ctx, box);
            cropped = crop.x0 > media.x0 || crop.x1 < media.x1 || crop.y0 > media.y0 || crop.y1 < media.y1;
            if (cropped) {
                path = fz_new_path(ctx);
                fz_rectto(ctx, path, crop.x0, crop.y0, crop.x1, crop.y1);
                fz_clip_path(ctx, dev, path, 1, m, fz_infinite_rect);
            }
        }
        proc = pdf_new_run_processor(ctx, doc, dev, m, -1, usage, NULL, defaults, cookie, NULL, NULL);
        watch(&w, proc, stop);
        if (annot) {
            pdf_processor_push_resources(ctx, proc, pdf_page_resources(ctx, page));
            pushed = true;
            pdf_process_annot(ctx, proc, annot, cookie);
        } else
            pdf_process_contents(ctx, proc, doc, pdf_page_resources(ctx, page), pdf_page_contents(ctx, page), cookie,
                                 NULL);
        pdf_close_processor(ctx, proc);
        if (cropped) fz_pop_clip(ctx, dev);
        if (group) fz_end_group(ctx, dev);
    }
    fz_always(ctx)
    {
        if (pushed) pdf_drop_obj(ctx, pdf_processor_pop_resources(ctx, proc));
        unwatch(ctx, &w);
        pdf_drop_processor(ctx, proc);
        fz_drop_path(ctx, path);
        fz_drop_colorspace(ctx, blend);
        fz_drop_default_colorspaces(ctx, defaults);
        if (annot) pdf_annot_pop_local_xref(ctx, annot);
    }
    fz_catch(ctx) fz_rethrow(ctx);
}
enum { CONTENTS = 1, ANNOTS = 2, WIDGETS = 4 };
static void run_parts(fz_context *ctx, pdf_page *page, int parts, fz_device *dev, fz_matrix ctm, const char *usage,
                      fz_cookie *cookie, fz_cookie *stop)
{
    if (parts & CONTENTS) run_part(ctx, page, NULL, dev, ctm, usage, cookie, stop);
    if (parts & ANNOTS)
        for (pdf_annot *a = pdf_first_annot(ctx, page); a && !(cookie && cookie->abort); a = pdf_next_annot(ctx, a))
            run_part(ctx, page, a, dev, ctm, usage, cookie, stop);
    if (parts & WIDGETS)
        for (pdf_annot *a = pdf_first_widget(ctx, page); a && !(cookie && cookie->abort); a = pdf_next_widget(ctx, a))
            run_part(ctx, page, a, dev, ctm, usage, cookie, stop);
}

// Draw the page n times as large and paint the reduced picture over dev. Text
// that is painted and is a clip then shines through what lies in the clip, at
// its edges, where each covers only a part of a pixel. Finer, that is less.
// Every clip, group and mask that is open grows along with the page, and any
// number of them can be: a larger drawing has only so much memory. False if
// that was not enough. Nothing is painted then, as MuPDF may have left out
// what it had no memory for.
static bool run_finer(fz_context *ctx, pdf_page *page, fz_device *dev, fz_matrix ctm, const char *usage, fz_irect area,
                      int n)
{
    enum { MOST = 256 << 20 };
    int w = area.x1 - area.x0, h = area.y1 - area.y0;
    Budget *memory = n > 1 ? ctx->alloc.user : NULL;
    size_t limit = memory ? memory->limit : 0;
    bool enough = true;
    fz_pixmap *large = NULL, *small = NULL;
    fz_device *fine = NULL;
    fz_image *image = NULL;
    fz_cookie cookie = {0};
    fz_var(large);
    fz_var(small);
    fz_var(fine);
    fz_var(image);
    fz_var(cookie);
    fz_var(enough);
    if (memory) {
        size_t used = atomic_load(&memory->used);
        if (used < limit && limit - used > MOST) memory->limit = used + MOST;
        atomic_store(&memory->refused, false);
    }
    fz_try(ctx)
    {
        finer = &cookie;
        cookie.abort = late;
        mem_tell(&cookie.abort);
        large = fz_new_pixmap(ctx, fz_device_rgb(ctx), n * w, n * h, NULL, 0);
        fz_clear_pixmap_with_value(ctx, large, 255);
        fine = fz_new_draw_device(ctx, fz_identity, large);
        fz_matrix enlarge = {(float)n, 0, 0, (float)n, -(float)n * area.x0, -(float)n * area.y0};
        run_parts(ctx, page, CONTENTS | ANNOTS | WIDGETS, fine, fz_concat(ctm, enlarge), usage, &cookie, NULL);
        if (cookie.abort) fz_throw(ctx, FZ_ERROR_ABORT, "page takes too long");
        fz_close_device(ctx, fine);
        small = n > 1 ? fz_new_pixmap(ctx, fz_device_rgb(ctx), w, h, NULL, 0) : fz_keep_pixmap(ctx, large);
        for (int y = 0; n > 1 && y < h; ++y) {
            Byte *out = small->samples + (ptrdiff_t)y * small->stride;
            for (int x = 0; x < 3 * w; ++x) {
                const Byte *in = large->samples + (ptrdiff_t)(n * y) * large->stride + x / 3 * 3 * n + x % 3;
                int sum = n * n / 2;
                for (int j = 0; j < n; ++j, in += large->stride)
                    for (int i = 0; i < n; ++i) sum += in[3 * i];
                out[x] = (Byte)(sum / (n * n));
            }
        }
        enough = !memory || !atomic_load(&memory->refused);
        if (enough) {
            image = fz_new_image_from_pixmap(ctx, small, NULL);
            fz_set_default_colorspaces(ctx, dev, NULL);
            fz_fill_image(ctx, dev, image, fz_make_matrix((float)w, 0, 0, (float)h, (float)area.x0, (float)area.y0), 1,
                          fz_default_color_params);
        }
    }
    fz_always(ctx)
    {
        mem_tell(NULL);
        finer = NULL;
        fz_drop_device(ctx, fine);
        fz_drop_pixmap(ctx, large);
        fz_drop_pixmap(ctx, small);
        fz_drop_image(ctx, image);
        if (memory) memory->limit = limit;
    }
    fz_catch(ctx)
    {
        if (!memory || late || !atomic_load(&memory->refused)) fz_rethrow(ctx);
        fz_report_error(ctx);
        enough = false;
    }
    return enough;
}

STAND_IN void pdf_run_page_with_usage(fz_context *ctx, pdf_page *page, fz_device *dev, fz_matrix ctm, const char *usage,
                                      fz_cookie *cookie)
{
    enum { ALL = CONTENTS | ANNOTS | WIDGETS };
    // As fine as fits into so many pixels, and three times at most.
    const double budget = 8e6;
    pdf_update_page(ctx, page);
    fz_irect area = fz_irect_from_rect(fz_transform_rect(pdf_bound_page(ctx, page, FZ_CROP_BOX), ctm));
    double pixels = ((double)area.x1 - area.x0) * ((double)area.y1 - area.y0);
    int n = pixels >= 1 && !plain_page ? (int)fmin(3, sqrt(budget / pixels)) : 1;
    fz_cookie own = {0}, *stop = cookie ? cookie : &own;
    fz_var(stop);
    blocks_used = false;
    fz_try(ctx)
    {
        allow(plain_page ? 0 : 4);
        mem_tell(&stop->abort);
        run_parts(ctx, page, ALL, dev, ctm, usage, stop, n < 2 ? NULL : stop);
        if (n > 1 && stop->abort && !mem_page_over()) {
            stop->abort = 0;
            // The part drawn so far disappears under the whole.
            if (!run_finer(ctx, page, dev, ctm, usage, area, n)) (void)run_finer(ctx, page, dev, ctm, usage, area, 1);
        }
        if (stop->abort) fz_throw(ctx, FZ_ERROR_ABORT, "page given up");
    }
    fz_always(ctx)
    {
        mem_tell(NULL);
        allow(0);
    }
    fz_catch(ctx) fz_rethrow(ctx);
}
STAND_IN void pdf_run_page(fz_context *ctx, pdf_page *page, fz_device *dev, fz_matrix ctm, fz_cookie *cookie)
{ pdf_run_page_with_usage(ctx, page, dev, ctm, "View", cookie); }
STAND_IN void pdf_run_page_contents_with_usage(fz_context *ctx, pdf_page *page, fz_device *dev, fz_matrix ctm,
                                               const char *usage, fz_cookie *cookie)
{ run_parts(ctx, page, CONTENTS, dev, ctm, usage, cookie, NULL); }
STAND_IN void pdf_run_page_contents(fz_context *ctx, pdf_page *page, fz_device *dev, fz_matrix ctm, fz_cookie *cookie)
{ run_parts(ctx, page, CONTENTS, dev, ctm, "View", cookie, NULL); }
STAND_IN void pdf_run_page_annots_with_usage(fz_context *ctx, pdf_page *page, fz_device *dev, fz_matrix ctm,
                                             const char *usage, fz_cookie *cookie)
{
    pdf_update_page(ctx, page);
    run_parts(ctx, page, ANNOTS, dev, ctm, usage, cookie, NULL);
}
STAND_IN void pdf_run_page_annots(fz_context *ctx, pdf_page *page, fz_device *dev, fz_matrix ctm, fz_cookie *cookie)
{ pdf_run_page_annots_with_usage(ctx, page, dev, ctm, "View", cookie); }
STAND_IN void pdf_run_page_widgets_with_usage(fz_context *ctx, pdf_page *page, fz_device *dev, fz_matrix ctm,
                                              const char *usage, fz_cookie *cookie)
{
    pdf_update_page(ctx, page);
    run_parts(ctx, page, WIDGETS, dev, ctm, usage, cookie, NULL);
}
STAND_IN void pdf_run_page_widgets(fz_context *ctx, pdf_page *page, fz_device *dev, fz_matrix ctm, fz_cookie *cookie)
{ pdf_run_page_widgets_with_usage(ctx, page, dev, ctm, "View", cookie); }
STAND_IN void pdf_run_annot(fz_context *ctx, pdf_annot *annot, fz_device *dev, fz_matrix ctm, fz_cookie *cookie)
{
    pdf_page *page = pdf_annot_page(ctx, annot);
    if (!page) fz_throw(ctx, FZ_ERROR_ARGUMENT, "annotation without a page");
    pdf_update_page(ctx, page);
    run_part(ctx, page, annot, dev, ctm, "View", cookie, NULL);
}
STAND_IN void pdf_run_glyph(fz_context *ctx, pdf_document *doc, pdf_obj *resources, fz_buffer *program, fz_device *dev,
                            fz_matrix ctm, void *state, fz_default_colorspaces *defaults, void *fill, void *stroke)
{
    go_on(ctx);
    Watch w = {0};
    pdf_processor *proc = pdf_new_run_processor(ctx, doc, dev, ctm, -1, "View", state, defaults, NULL, fill, stroke);
    fz_try(ctx)
    {
        watch(&w, proc, NULL);
        pdf_process_glyph(ctx, proc, doc, resources, program);
        pdf_close_processor(ctx, proc);
    }
    fz_always(ctx)
    {
        unwatch(ctx, &w);
        pdf_drop_processor(ctx, proc);
    }
    fz_catch(ctx) fz_rethrow(ctx);
}
// Tagged structure is of no use to a device that draws.
STAND_IN fz_structure pdf_structure_type(fz_context *ctx, pdf_obj *roles, pdf_obj *tag)
{
    (void)ctx;
    (void)roles;
    (void)tag;
    return FZ_STRUCTURE_INVALID;
}
STAND_IN void pdf_run_document_structure(fz_context *ctx, pdf_document *doc, fz_device *dev, fz_cookie *cookie)
{
    (void)ctx;
    (void)doc;
    (void)dev;
    (void)cookie;
}
#endif

// ---- Fonts of the pages we draw ------------------------------------------
typedef struct {
    unsigned id, gid;
} Wanted;
static bool wanted(void *arg, unsigned id, unsigned gid)
{
    Wanted *w = arg;
    if (id == w->id) w->gid = gid;
    return !w->gid;
}
static bool keep_glyph(void *arg, unsigned id, unsigned gid)
{
    uint16_t *map = arg;
    if (!map[id]) map[id] = (uint16_t)gid;
    return true;
}

// A glyph and the character that its name says it is.
typedef struct {
    int character;
    enum { LISTED, CODED, VARIANT } how;
    unsigned gid;
} Called;

typedef struct {
    Glyph glyph;
    enum { NEW, COMING, READY, UNKNOWN } state;
} Slot;
typedef enum { SUBSTITUTE, TYPE1, CFF, TRUETYPE, OPENTYPE } Program_kind;
typedef struct {
    size_t first, last;
    double down, x, y;
} Tall;
// The encoding that is built into a program.
typedef struct {
    const char *const *base;  // one that everybody knows
    Bytes name[256];          // in a Type 1 program
    uint16_t glyph[256];      // in a compact font
    bool expert;              // the Expert encoding
    bool strange;
} Built_in;
// A font program and what is read from it. Several fonts can share it.
typedef struct Unpacked {
    struct Unpacked *next;
    const Byte *place;  // of its dictionary, or its own if it is not in the file
    Bytes raw;
    Buffer data;
    const Shapes *shapes;  // our reading of it, or NULL
    Charts charts;
    // From when they are needed
    Built_in *codes;
    Buffer calls;  // the characters that its glyphs are called, in their order
    bool called;
    enum { PACKED, OPEN, DAMAGED } state;
} Unpacked;
// Of 256 characters that follow each other
typedef struct {
    double *width;  // NULL where all have the usual one
    Slot **slot;    // NULL where none has been shown
} Row;
struct Face {
    Face *next, *alike;  // all, and those in the same bin
    FontCache *owner;
    Unpacked *source;
    const Shapes *shapes;  // our reading of the program, or NULL
    fz_font *font;         // that of the library, from when it is needed
    Bytes program;
    Program_kind kind;
    bool ready;
    bool cid, vertical, two_bytes, stretch, symbolic, nonsymbolic;
    bool named, differs;  // has a base encoding or /Differences
    bool local;           // has a name in GBK, and so has its text
    bool installed;       // comes from this machine, not from the file
    Map cmap, unicode;    // codes to characters, characters to Unicode
    File *file;
    Obj procedures, resources;
    Matrix font_matrix;
    Buffer to_gid;  // a map from characters to glyphs
    int id, limit;
    const char *const *base;  // the encoding that /Differences start from
    Bytes *names;             // of 256 codes in /Differences, or NULL
    const Built_in *built_in;
    Charts charts;
    double usual;      // width
    Row first, *rows;  // by the high byte of the character. rows is NULL if none is beyond 255
    Tall *tall;  // metrics for vertical writing, the last entry is for all others
    size_t talls;
};
enum { THREADS = 32, BINS = 4096 };
struct FontCache {
    fz_context *ctx;
    fz_alloc_context allocator;
    bool failed;              // the library is not to be had
    Arena outlines[THREADS];  // the first is the one of the owner
    Stamp *stamps[THREADS];
    Unpacked *unpacked;
    Face *faces, *bin[BINS];  // by the last bits of the number of the object
    Installed *installed;
    int maps;
};

// The library has not much to do for most documents, so do not wake it early.
static fz_context *library(FontCache *c)
{
    if (!c->ctx && !c->failed) c->failed = !(c->ctx = native_fitz(&c->allocator));
    return c->ctx;
}

static fz_font *library_font(Face *f)
{
    fz_context *ctx = library(f->owner);
    if (f->font || !ctx || !f->program.len || f->program.len > INT32_MAX) return f->font;
    fz_try(ctx) f->font = fz_new_font_from_memory(ctx, NULL, f->program.data, (int)f->program.len, 0, 0);
    fz_catch(ctx)
    {
        fz_report_error(ctx);
        f->font = NULL;
    }
    if (!f->font) f->program.len = 0;
    return f->font;
}

static int glyph_count(Face *f)
{ return f->shapes ? shapes_count(f->shapes) : library_font(f) ? f->font->glyph_count : 0; }

static bool metric(Obj v, double *out)
{
    if (v.kind != NUMBER || !(fabs(v.num) <= 1e6)) return false;
    *out = v.num / 1000;
    return true;
}

static double width(const Face *f, int code)
{
    const double *w = code < 256 ? f->first.width : f->rows ? f->rows[code >> 8].width : NULL;
    return w ? w[code & 255] : f->usual;
}
static Row *row_of(Face *f, size_t code)
{
    if (code < 256) return &f->first;
    if (!f->rows) f->rows = mem_zero(256, sizeof *f->rows);
    return f->rows ? f->rows + (code >> 8) : NULL;
}
static bool set_width(Face *f, size_t code, double v)
{
    Row *row = row_of(f, code);
    if (!row) return false;
    double **w = &row->width;
    if (!*w) {
        if (v == f->usual) return true;
        if (!(*w = mem_new(256, sizeof **w))) return false;
        for (int i = 0; i < 256; ++i) (*w)[i] = f->usual;
    }
    (*w)[code & 255] = v;
    return true;
}

static inline Obj next_value(File *file, Lexer *s)
{
    const Obj v = object(s);
    return v.kind == REF ? resolve(file, v) : v;
}

// Widths of the characters in thousandths. NAN stands for a width that only
// the font program knows.
static bool widths(File *file, Obj d, Face *face)
{
    Obj a = get(file, d, face->cid ? "W" : "Widths");
    double fallback = face->cid ? 1 : NAN, w;
    face->limit = face->cid ? 65536 : 256;
    Obj def = get(file, d, "DW");
    if (face->cid && def.kind && !metric(def, &fallback)) return false;
    if (!face->cid && a.kind) {
        fallback = 0;
        def = get(file, get(file, d, "FontDescriptor"), "MissingWidth");
        if (def.kind && !metric(def, &fallback)) return false;
    }
    face->usual = fallback;
    if (!a.kind) return true;
    if (a.kind != ARRAY) return false;
    size_t i = 0, end = 0, count = 0;
    if (!face->cid && !natural(get(file, d, "FirstChar"), 255, &i)) return false;
    Lexer s = elements(a);
    for (;;) {
        Obj v = next_value(file, &s);
        if (!v.kind) return true;
        if (!face->cid) {
            if (i >= 256) return true;
            if (!metric(v, &w) || !set_width(face, i++, w)) return false;
            continue;
        }
        if (!natural(v, 65535, &i)) return false;
        v = next_value(file, &s);
        if (v.kind == ARRAY) {
            Lexer q = elements(v);
            while ((v = next_value(file, &q)).kind) {
                if (i >= 65536 || ++count > 1u << 20 || !metric(v, &w) || !set_width(face, i++, w)) return false;
            }
        } else {
            if (!natural(v, 65535, &end) || end < i || (count += end + 1 - i) > 1u << 20 ||
                !metric(next_value(file, &s), &w))
                return false;
            while (i <= end)
                if (!set_width(face, i++, w)) return false;
        }
    }
}

// Vertical writing: the way down, and the place of the vertical origin seen
// from the horizontal one. The default for the latter is the middle above.
static bool tall_metrics(File *file, Obj d, Face *f)
{
    double def[2] = {.88, -1}, v[3] = {0};
    Obj a = get(file, d, "DW2");
    if (a.kind && (!numbers(a, def, 2) || fabs(def[0]) > 1e6 || fabs(def[1]) > 1e6)) return false;
    if (a.kind) {
        def[0] /= 1000;
        def[1] /= 1000;
    }
    a = get(file, d, "W2");
    if (a.kind && a.kind != ARRAY) return false;
    Buffer list = {0};
    Lexer s = elements(a);
    bool ok = true;
    while (ok) {
        size_t first, last;
        Obj n = resolve(file, object(&s));
        if (!n.kind) break;
        Obj next = resolve(file, object(&s));
        ok = natural(n, 65535, &first);
        bool many = next.kind == ARRAY;
        Lexer q = many ? elements(next) : s;
        if (ok && !many) ok = natural(next, 65535, &last) && last >= first;
        while (ok) {
            Obj m = resolve(file, object(&q));
            if (many && !m.kind) break;
            ok = metric(m, v) && metric(resolve(file, object(&q)), v + 1) && metric(resolve(file, object(&q)), v + 2);
            if (many) last = first;
            Tall t = {first, last, v[0], v[1], v[2]};
            ok = ok && append(&list, &t, sizeof t, 1u << 20);
            ++first;
            if (!many) {
                s = q;
                break;
            }
        }
    }
    Tall rest = {0, 65535, def[1], NAN, def[0]};
    ok = ok && append(&list, &rest, sizeof rest, (1u << 20) + sizeof rest);
    if (!ok) {
        discard(&list);
        return false;
    }
    f->tall = (Tall *)(void *)list.data;
    f->talls = list.len / sizeof(Tall);
    return true;
}

// Some subsetters patch font tables in place without updating the
// outer Flate checksum. Only accept recovery if the declared plaintext
// length and every sfnt table checksum can be verified independently.
static bool checked_font(File *f, Obj stream, Buffer *out)
{
    Payload s;
    if (!stream_open(f, stream, &s)) return false;
    const bool flate = stream_flate(&s);
    s.enough = 64u << 20;
    if (stream_take(f, &s, 0, out, s.enough)) return out->len != 0;
    size_t size;
    Bytes b = bytes(out);
    if (!flate || out->len < 12 || !natural(get(f, stream, "Length1"), 32u << 20, &size) || size != out->len ||
        full(b, 0) != 0x10000)
        return false;
    size_t tables = half(b, 4);
    if (tables > (size - 12) / 16 || tables > 256) return false;
    size_t total = 0;
    unsigned required = 0;
    for (size_t j = 0; j < tables; ++j) {
        size_t at = 12 + 16 * j;
        const Byte *entry = out->data + at;
        size_t offset = full(b, at + 8), len = full(b, at + 12);
        if (offset > size || offset < 12 + tables * 16 || len > size - offset || len > size - total) return false;
        total += len;
        bool head = !memcmp(entry, "head", 4);
        if (head) required |= 1;
        if (!memcmp(entry, "loca", 4)) required |= 2;
        if (!memcmp(entry, "glyf", 4)) required |= 4;
        if (!memcmp(entry, "maxp", 4)) required |= 8;
        const Byte *p = out->data + offset;
        uint32_t sum = 0;
        size_t k = 0;
        for (; k + 4 <= len; k += 4)
            if (!head || k != 8) sum += full(b, offset + k);
        for (; k < len; ++k) sum += (uint32_t)p[k] << (24 - 8 * (k & 3));
        if (sum != full(b, at + 4)) return false;
    }
    return required == 15;
}

// A number to another base as PostScript writes it: 8#101.
static int based_number(Bytes b)
{
    char text[32], *end;
    if (b.len >= sizeof text) return -1;
    memcpy(text, b.data, b.len);
    text[b.len] = 0;
    const long base = strtol(text, &end, 10);
    if (*end != '#' || base < 2 || base > 36) return -1;
    const long v = strtol(end + 1, &end, (int)base);
    return !*end && v >= 0 && v < 256 ? (int)v : -1;
}

// The encoding of a Type 1 program is an array that the clear part fills with
// names, one instruction each, or the standard one.
static void type1_encoding(Built_in *e, Bytes b)
{
    static const char key[] = "/Encoding";
    size_t i = 0;
    for (;; ++i) {
        const Byte *p = i + sizeof key < b.len ? memchr(b.data + i, '/', b.len - i - sizeof key) : NULL;
        if (!p) return;
        i = (size_t)(p - b.data);
        if (!memcmp(p, "/eexec", 6)) return;
        if (!memcmp(p, key, sizeof key - 1) && delim(p[sizeof key - 1])) break;
    }
    Lexer s = lexer(piece(b, i + sizeof key - 1, 65536));
    Obj v = token(&s);
    if (word(v, "StandardEncoding")) {
        e->base = fz_glyph_name_from_adobe_standard;
        return;
    }
    if (v.kind == ARRAY) {
        for (int n = 0; n < 256 && (v = token(&s)).kind == NAME; ++n) e->name[n] = v.raw;
        return;
    }
    if (v.kind == KEYWORD) {
        e->strange = true;
        return;
    }
    bool dup = false;
    int code = -1;
    for (int n = 0; n < 8192; ++n) {
        v = token(&s);
        if (v.kind == KEYWORD && dup && code < 0 && (code = based_number(v.raw)) >= 0) continue;
        if (v.kind <= INVALID || word(v, "def") || word(v, "readonly")) return;
        if (dup && code < 0 && v.kind == NUMBER) {
            code = v.num >= 0 && v.num < 256 ? (int)v.num : -1;
            continue;
        }
        if (dup && code >= 0 && v.kind == NAME) e->name[code] = v.raw;
        dup = word(v, "dup");
        code = -1;
    }
}

static bool cff_encoding(Built_in *e, Bytes c)
{
    Cff font;
    if (!cff_font(c, &font) || font.keyed) return false;
    if (!font.codes) {
        e->base = fz_glyph_name_from_adobe_standard;
        return true;
    }
    if (font.codes == 1) return e->expert = true;
    size_t at = font.codes;
    unsigned format = byte_at(c, at++), n = byte_at(c, at++), gid = 1;
    if ((format & 127) > 1) return false;
    for (unsigned i = 0; i < n; ++i) {
        unsigned code = byte_at(c, at++), left = format & 127 ? byte_at(c, at++) : 0;
        for (unsigned j = 0; j <= left && code + j < 256; ++j, ++gid)
            if (gid < font.glyphs) e->glyph[code + j] = (uint16_t)gid;
    }
    if (format & 128) {
        n = byte_at(c, at++);
        for (unsigned i = 0; i < n; ++i, at += 3) {
            Wanted w = {half(c, at + 1), 0};
            if (!cff_names(c, &font, wanted, &w)) return false;
            e->glyph[byte_at(c, at)] = (uint16_t)w.gid;
        }
    }
    return true;
}

// Read once for all fonts with this program. False if it has a strange one.
static bool built_in(Face *f)
{
    Unpacked *u = f->source;
    const Bytes b = f->program;
    if (!u->codes) {
        if (!(u->codes = mem_zero(1, sizeof *u->codes))) return false;
        if (f->kind == TYPE1) type1_encoding(u->codes, b);
        else u->codes->strange = !cff_encoding(u->codes, f->kind == OPENTYPE ? sfnt_table(b, "CFF ") : b);
    }
    f->built_in = u->codes;
    if (u->codes->base) f->base = u->codes->base;
    return !u->codes->strange;
}

// Open the embedded program. Its first bytes tell what it is, whichever key
// it is stored under.
enum { ABSENT, BROKEN, OPENED };
static Obj program_stream(File *file, Obj desc)
{
    static const char *const keys[] = {"FontFile", "FontFile2", "FontFile3"};
    Obj stream = {0};
    for (int i = 0; i < 3 && !stream.kind; ++i) stream = get(file, desc, keys[i]);
    return word(stream, "null") ? (Obj){0} : stream;
}

// SUBSTITUTE if it is none of those that we know.
static Program_kind program_kind(Bytes b)
{
    uint32_t tag = full(b, 0);
    if (tag == 0x74746366) tag = full(b, full(b, 12));
    if (tag == 0x10000 || tag == 0x74727565) return TRUETYPE;
    if (tag == 0x4f54544f) return OPENTYPE;
    if (tag >> 16 == 0x2521 || tag >> 16 == 0x8001) return TYPE1;
    return tag >> 24 == 1 && b.len > 4 ? CFF : SUBSTITUTE;
}

static Unpacked *unpacked(FontCache *c, const Byte *place)
{
    Unpacked *u = c->unpacked;
    while (u && u->place != place) u = u->next;
    if (u || !(u = mem_zero(1, sizeof *u))) return u;
    u->place = place;
    u->next = c->unpacked;
    return c->unpacked = u;
}

static void read_program(Unpacked *u, Bytes b, Arena *arena)
{
    const Program_kind kind = program_kind(b);
    u->state = OPEN;
    if (kind != SUBSTITUTE) u->shapes = shapes_open(arena, b);
    if (kind == TRUETYPE || kind == OPENTYPE) u->charts = charts(b, 0);
}

// A program that is not in the file.
static bool other_program(Face *f, Bytes b)
{
    Unpacked *u = f->source = unpacked(f->owner, b.data);
    if (!u) return false;
    if (u->state == PACKED) read_program(u, b, f->owner->outlines);
    f->program = b;
    f->charts = u->charts;
    return (f->shapes = u->shapes) != NULL;
}

static bool stands_in(Face *f, const Byte *data, int len)
{
    f->kind = SUBSTITUTE;
    return other_program(f, (Bytes){data, (size_t)len}) || library_font(f);
}

static int program(Face *f, File *file, Obj desc)
{
    const Obj stream = program_stream(file, desc);
    if (!stream.kind) return ABSENT;
    Unpacked *u = f->source = unpacked(f->owner, stream.raw.data);
    if (!u) return BROKEN;
    if (u->state == PACKED) {
        if (checked_font(file, stream, &u->data)) read_program(u, bytes(&u->data), f->owner->outlines);
        else u->state = DAMAGED;
    }
    if (u->state == DAMAGED || u->data.len > INT32_MAX) return BROKEN;
    f->program = bytes(&u->data);
    f->shapes = u->shapes;
    f->charts = u->charts;
    const Program_kind kind = program_kind(f->program);
    if (kind != SUBSTITUTE) f->kind = kind;
    if (f->shapes) return OPENED;
    if (library_font(f)) return kind != SUBSTITUTE ? OPENED : BROKEN;
    // Data that are no font at all count as none. The library and the others
    // take the font that the name calls for, as if nothing were there.
    discard(&u->data);
    return ABSENT;
}

enum { FIXED = 1, SERIF = 2, SYMBOLIC = 4, NONSYMBOLIC = 32, ITALIC = 64, FORCE_BOLD = 1 << 18 };

static bool use_installed(Face *f, Bytes b)
{
    if (!b.len || program_kind(b) != TRUETYPE || !other_program(f, b)) return false;
    f->kind = TRUETYPE;
    return f->installed = f->stretch = true;
}

// A stand-in for a font that is not in the file. The library knows the usual
// names of the standard fonts, whose widths fit. Other fonts are chosen by
// their style and fitted to the widths in the PDF.
static bool substitute(Face *f, Obj d, unsigned flags, bool described)
{
    char text[128];
    Obj n = get(f->file, d, "BaseFont");
    const char *given = n.kind == NAME ? plain_name(n.raw, text) : n.kind ? NULL : "";
    if (!given) return false;
    // A name in an East Asian code goes with text in that code, whatever the
    // encoding says. The library knows some of them.
    for (const char *c = given; *c; ++c)
        if ((Byte)*c >= 128) return false;
    const char *known = pdf_clean_font_name(given);
    const Byte *data = NULL;
    int len = 0;
    // Without a description there is no better guess than Times.
    if (known == given && !described && !f->cid) {
        known = "Times-Roman";
        if (use_installed(f, standard_program(&f->owner->installed, known))) return true;
        f->stretch = true;
    }
    if (known != given) data = fz_lookup_base14_font(NULL, known, &len);
    else if (described && (!(flags & SYMBOLIC) || f->cid || f->named || f->differs)) {
        bool bold = strstr(given, "Bold") || flags & FORCE_BOLD;
        bool italic = strstr(given, "Italic") || strstr(given, "Oblique") || flags & ITALIC;
        data = pdf_lookup_substitute_font(NULL, (flags & FIXED) != 0, (flags & SERIF) != 0, bold, italic, &len);
        f->stretch = true;
    }
    if (!data || !stands_in(f, data, len)) return false;
    if (known == given || (strcmp(known, "Symbol") && strcmp(known, "ZapfDingbats"))) return true;
    // These two have an encoding of their own.
    f->symbolic = true;
    f->nonsymbolic = false;
    return built_in(f);
}

// Prefer an installed face when a file only names the font or brings it damaged.
// For a standard name use the matching PostScript face, never a guess.
static bool installed(Face *f, Obj d)
{
    char text[128];
    Obj n = get(f->file, d, "BaseFont");
    const char *given = n.kind == NAME ? plain_name(n.raw, text) : NULL;
    if (!given) return false;
    const char *known = pdf_clean_font_name(given);
    if (known != given && (!strcmp(known, given) || !strcmp(known, "Symbol") || !strcmp(known, "ZapfDingbats"))) {
        if (f->cid || strcmp(given, known)) return false;
        return use_installed(f, standard_program(&f->owner->installed, given));
    }
    return use_installed(f, installed_font(&f->owner->installed, given));
}

static const char *const *known_encoding(Obj v)
{
    return name(v, "WinAnsiEncoding")     ? fz_glyph_name_from_win_ansi
           : name(v, "MacRomanEncoding")  ? fz_glyph_name_from_mac_roman
           : name(v, "MacExpertEncoding") ? fz_glyph_name_from_mac_expert
           : name(v, "StandardEncoding")  ? fz_glyph_name_from_adobe_standard
                                          : NULL;
}

// What does not belong into an encoding counts for nothing. False if it cannot be read.
static bool encoding(Face *f, File *file, Obj enc)
{
    const char *const *base = known_encoding(enc.kind == DICT ? get(file, enc, "BaseEncoding") : enc);
    if (base) {
        f->base = base;
        f->named = true;
    }
    Obj changes = enc.kind == DICT ? get(file, enc, "Differences") : (Obj){0};
    if (enc.kind == INVALID || changes.kind == INVALID) return false;
    if (changes.kind != ARRAY) return true;
    if (!(f->names = mem_zero(256, sizeof *f->names))) return false;
    f->differs = true;
    size_t i = 0;
    Lexer s = elements(changes);
    for (Obj v; (v = resolve(file, object(&s))).kind != END;) {
        if (v.kind == INVALID) return false;
        if (v.kind == NUMBER) i = v.num >= 0 && v.num < 256 ? (size_t)v.num : 256;
        else if (v.kind == NAME && i < 256) f->names[i++] = v.raw;
    }
    return true;
}

// A map of codes in the file. Each that we read ourselves takes a quarter of
// a megabyte, so a file with more of them than any has its maps from the library.
static bool read_map(Face *f, Map *map, Obj v)
{
    enum { MOST = 64 };
    FontCache *c = f->owner;
    if (v.kind == DICT && ++c->maps > MOST) return map_load(map, library(c), f->file, v);
    return map_read(map, f->file, v) || (v.kind == DICT && map_load(map, library(c), f->file, v));
}

static bool code_map(Face *f, Obj enc)
{
    if (name(enc, "Identity-H") || name(enc, "Identity-V")) {
        f->two_bytes = true;
        f->vertical = name(enc, "Identity-V");
        return true;
    }
    return read_map(f, &f->cmap, enc) && map_splits(&f->cmap, &f->vertical);
}

// Adobe-Japan1 covers both Mincho and Gothic faces. The generic fallback
// is a serif face. Prefer a local sans for a Gothic family if the document
// supplies no outlines. MS Gothic can have a Shift-JIS font name.
static Bytes japanese_sans(Face *f, Obj base)
{
    char text[128];
    const char *family = base.kind == NAME ? plain_name(base.raw, text) : NULL;
    if (!family || !(strstr(family, "Gothic") || strstr(family, "KakuGo") || strstr(family, "KozGo") ||
                     strstr(family, "Sans") || strstr(family, "ゴシック") || strstr(family, "\x83S\x83V\x83\x62\x83N")))
        return (Bytes){0};
    Gothic style = GOTHIC_REGULAR;
    if (strstr(family, "Bold") || strstr(family, "Heavy") || strstr(family, "-W6") || strstr(family, "-W7") ||
        strstr(family, "-W8") || strstr(family, "-W9")) style = GOTHIC_BOLD;
    else if (strstr(family, "Medium") || strstr(family, "-W5")) style = GOTHIC_MEDIUM;
    return installed_gothic(&f->owner->installed, style);
}


// The character collections of East Asian fonts. The library has one font for
// all of them, and maps from their characters to Unicode.
static bool collection(Face *f, Obj order, Obj base)
{
    static const struct {
        const char *order, *map;
        int kind;
    } known[] = {{"CNS1", "Adobe-CNS1-UCS2", FZ_ADOBE_CNS},
                 {"GB1", "Adobe-GB1-UCS2", FZ_ADOBE_GB},
                 {"Japan1", "Adobe-Japan1-UCS2", FZ_ADOBE_JAPAN},
                 {"Korea1", "Adobe-Korea1-UCS2", FZ_ADOBE_KOREA}};
    // The strings of a protected file have become hexadecimal ones.
    Buffer text = {0};
    size_t i = 0, n = sizeof known / sizeof *known;
    if (order.kind != STRING || !unquote(order, &text, 64)) i = n;
    while (i < n && (text.len != strlen(known[i].order) || memcmp(text.data, known[i].order, text.len))) ++i;
    discard(&text);
    if (i == n || !map_known(&f->unicode, known[i].map)) return false;
    f->stretch = true;
    int len = 0, which = 0;
    if (known[i].kind == FZ_ADOBE_GB && !f->vertical &&
        (name(base, "SimSun") || name(base, "宋体") || name(base, "\xCB\xCE\xCC\xE5"))) {
        Bytes song = installed_song(&f->owner->installed);
        if (song.len && stands_in(f, song.data, (int)song.len)) return true;
    }
    if (known[i].kind == FZ_ADOBE_JAPAN) {
        Bytes sans = japanese_sans(f, base);
        if (sans.len && stands_in(f, sans.data, (int)sans.len)) return true;
    }
    const Byte *data = fz_lookup_cjk_font(NULL, known[i].kind, &len, &which);
    const Bytes b = {data, (size_t)len};
    // The fonts of this collection differ only in the glyph that they have for a character.
    if (data && (!which || sfnt_alike(b, which)) && other_program(f, b)) {
        if (which) f->charts = charts(b, which);
        f->kind = SUBSTITUTE;
        return true;
    }
    const int kind = known[i].kind;
    fz_context *ctx = library(f->owner);
    if (!ctx) return false;
    fz_try(ctx) f->font = fz_new_cjk_font(ctx, kind);
    fz_catch(ctx)
    {
        fz_report_error(ctx);
        return false;
    }
    f->kind = SUBSTITUTE;
    return f->font != NULL;
}

// The characters of any other font that is not in the file are known only if
// there is a map to Unicode for them. Codes and characters are the same here.
static bool readable(Face *f, Obj d, Obj c)
{
    Obj map = get(f->file, d, "ToUnicode"), desc = get(f->file, c, "FontDescriptor");
    Obj v = get(f->file, desc, "Flags");
    unsigned flags = v.kind == NUMBER && v.num >= 0 && v.num < 4294967296. ? (unsigned)v.num : 0;
    if (!f->two_bytes || (map.kind != DICT && !name(map, "Identity-H") && !name(map, "Identity-V"))) return false;
    return read_map(f, &f->unicode, map) && substitute(f, c, flags, true);
}

static Obj descendant(File *file, Obj d)
{
    Obj kin = get(file, d, "DescendantFonts");
    return kin.kind == ARRAY ? resolve(file, item(kin, 0)) : kin;
}

// ISO 32000-1, 9.7.4.2. A compact font can have its own characters. They count
// unless the font calls itself one of type 2, whose characters go through a map.
static bool to_glyphs(Face *f, File *file, Obj c)
{
    const bool second = name(get(file, c, "Subtype"), "CIDFontType2");
    const Obj given = get(file, c, "CIDToGIDMap");
    const Bytes table = f->kind == OPENTYPE ? sfnt_table(f->program, "CFF ") : f->program;
    Cff font = {0};
    if ((f->kind == OPENTYPE || f->kind == CFF) && !cff_font(table, &font)) return false;
    if (given.kind == DICT && (second || !font.keyed)) {
        // One that cannot be read counts as none.
        (void)decode_stream(file, given, &f->to_gid, 1u << 20);
        if (f->to_gid.len < 2) discard(&f->to_gid);
        return true;
    }
    // Our reading and that of the library take characters for a bare font, and count glyphs in this wrapping.
    if (second || !font.keyed || f->kind != OPENTYPE) return true;
    uint16_t *map = mem_zero(65536, sizeof *map);
    bool ok = map && cff_names(table, &font, keep_glyph, map) && reserve(&f->to_gid, 2 * 65536, 1u << 20);
    for (int i = 0; ok && i < 65536; ++i) {
        f->to_gid.data[f->to_gid.len++] = (Byte)(map[i] >> 8);
        f->to_gid.data[f->to_gid.len++] = (Byte)map[i];
    }
    mem_free(map);
    return ok;
}

static bool composite(Face *f, File *file, Obj d)
{
    Obj c = descendant(file, d);
    if (c.kind != DICT || !code_map(f, get(file, d, "Encoding"))) return false;
    f->cid = true;
    Obj desc = get(file, c, "FontDescriptor");
    int state = program(f, file, desc);
    if (state == ABSENT &&
        collection(f, get(file, get(file, c, "CIDSystemInfo"), "Ordering"), get(file, c, "BaseFont")))
        state = OPENED;
    else if (state != OPENED && f->two_bytes && installed(f, c)) {
        // Codes are the numbers of glyphs in the font that the writer had. A map to
        // Unicode is surer, as there are several versions of most fonts.
        Obj map = get(file, d, "ToUnicode");
        if (map.kind == DICT) (void)read_map(f, &f->unicode, map);
        state = OPENED;
    }
    if (state == BROKEN || (state == ABSENT && !readable(f, d, c))) return false;
    if (f->kind == SUBSTITUTE) return widths(file, c, f) && (!f->vertical || tall_metrics(file, c, f));
    return to_glyphs(f, file, c) && widths(file, c, f) && (!f->vertical || tall_metrics(file, c, f));
}

// Old Chinese programs name a font in the coding of its text, which is GBK
// whatever /Encoding says. These are Song, Hei, Kai, Fangsong and Li.
static bool local_name(Obj v)
{
    static const char *const known[] = {"\xCB\xCE\xCC\xE5", "\xBA\xDA\xCC\xE5", "\xBF\xAC\xCC\xE5_GB2312",
                                        "\xB7\xC2\xCB\xCE_GB2312", "\xC1\xA5\xCA\xE9"};
    for (size_t i = 0; i < sizeof known / sizeof *known; ++i)
        if (name(v, known[i])) return true;
    return false;
}

static bool simple(Face *f, File *file, Obj d)
{
    Obj desc = get(file, d, "FontDescriptor"), enc = get(file, d, "Encoding"), v = get(file, desc, "Flags");
    unsigned flags = v.kind == NUMBER && v.num >= 0 && v.num < 4294967296. ? (unsigned)v.num : 0;
    f->symbolic = flags & SYMBOLIC;
    f->nonsymbolic = flags & NONSYMBOLIC;
    int state = program(f, file, desc);
    if (state != OPENED && installed(f, d)) {
        f->base = fz_glyph_name_from_adobe_standard;
        state = OPENED;
    }
    if (state == BROKEN) return false;
    if (state == ABSENT && local_name(get(file, d, "BaseFont")) && name(enc, "WinAnsiEncoding")) {
        f->cid = f->local = true;
        return map_known(&f->cmap, "GBK-EUC-H") &&
               collection(f, (Obj){.kind = STRING, .raw = {(const Byte *)"(GB1)", 5}}, (Obj){0}) && widths(file, d, f);
    }
    if (state == ABSENT) {
        f->base = fz_glyph_name_from_adobe_standard;
        return encoding(f, file, enc) && substitute(f, d, flags, desc.kind == DICT) && widths(file, d, f);
    }
    if (f->kind != TRUETYPE && f->kind != SUBSTITUTE && !built_in(f)) return false;
    if (!encoding(f, file, enc)) return false;
    // ISO 32000-1, 9.6.6.4. Without an encoding the codes can also be those of the Macintosh.
    if (f->kind == TRUETYPE && f->nonsymbolic && !f->base && (enc.kind || f->charts.unicode.text.len))
        f->base = fz_glyph_name_from_adobe_standard;
    return widths(file, d, f);
}

static bool load(Face *f, File *file, Obj d)
{
    f->file = file;
    if (!d.kind) {
        // A missing font name supplies neither an encoding nor widths.
        // Like the library, use a standard serif face at its own advances.
        f->base = fz_glyph_name_from_adobe_standard;
        f->usual = NAN;
        f->limit = 256;
        if (use_installed(f, standard_program(&f->owner->installed, "Times-Roman"))) return true;
        int len = 0;
        const Byte *data = fz_lookup_base14_font(NULL, "Times-Roman", &len);
        return data && len > 0 && stands_in(f, data, len);
    }
    Obj type = get(file, d, "Subtype");
    if (name(type, "Type0")) return composite(f, file, d);
    if (!name(type, "Type3")) return simple(f, file, d);
    Obj procedures = get(file, d, "CharProcs"), enc = get(file, d, "Encoding");
    if (!enc.kind) f->base = fz_glyph_name_from_adobe_standard;
    if (procedures.kind != DICT || !encoding(f, file, enc) || !field(d, "FontMatrix").kind ||
        !read_matrix(get(file, d, "FontMatrix"), &f->font_matrix) || !widths(file, d, f))
        return false;
    f->resources = get(file, d, "Resources");
    f->procedures = procedures;
    return true;
}

static Face *find_face(FontCache **cache, File *file, Obj key)
{
    static const Built_in nothing;
    FontCache *c = *cache;
    if (!c) {
        c = mem_zero(1, sizeof *c);
        if (!c) return NULL;
        *cache = c;
    }
    Face **bin = c->bin + (unsigned)key.id % BINS;
    for (Face *f = *bin; f; f = f->alike)
        if (f->id == key.id) return f->ready ? f : NULL;
    Face *f = mem_zero(1, sizeof *f);
    if (!f) return NULL;
    f->owner = c;
    f->next = c->faces;
    c->faces = f;
    f->alike = *bin;
    *bin = f;
    f->id = key.id;
    f->built_in = &nothing;
    f->ready = load(f, file, key);
    return f->ready ? f : NULL;
}

Face *font_find(FontCache **cache, File *file, Obj key)
{ return key.kind == DICT && key.id ? find_face(cache, file, key) : NULL; }

Face *font_default(FontCache **cache, File *file) { return find_face(cache, file, (Obj){0}); }

// The character that a name stands for: Adobe Glyph List Specification, section 2. 0 if it is none, or more than one.
static int character_of(const char *text)
{
    const int listed = fz_unicode_from_glyph_name_strict(text);
    const size_t n = strlen(text);
    const char *code = listed > 0                           ? ""
                       : !strncmp(text, "uni", 3) && n == 7 ? text + 3
                       : *text == 'u' && n >= 5 && n <= 7   ? text + 1
                                                            : "";
    if (!*code || strspn(code, "0123456789ABCDEF") != strlen(code)) return listed > 0 ? listed : 0;
    return (int)strtol(code, NULL, 16);
}

// What comes after a dot in the name of a glyph tells a variant from the character itself.
static bool call(void *arg, Bytes name, unsigned gid)
{
    const Byte *dot = name.len > 1 ? memchr(name.data + 1, '.', name.len - 1) : NULL;
    const size_t n = dot ? (size_t)(dot - name.data) : name.len;
    char text[64];
    if (!n || n >= sizeof text) return true;
    memcpy(text, name.data, n);
    text[n] = 0;
    Called c = {character_of(text), dot ? VARIANT : fz_unicode_from_glyph_name_strict(text) > 0 ? LISTED : CODED, gid};
    return !c.character || append(arg, &c, sizeof c, 1u << 20);
}

static int in_order(const void *one, const void *other)
{
    const Called *a = one, *b = other;
    if (a->character != b->character) return a->character < b->character ? -1 : 1;
    if (a->how != b->how) return a->how < b->how ? -1 : 1;
    return a->gid < b->gid ? -1 : a->gid > b->gid;
}

// The best glyph that the program calls this character, or NULL.
static const Called *best_called(const Unpacked *u, int character)
{
    const Called *c = (const Called *)(const void *)u->calls.data;
    size_t low = 0, high = u->calls.len / sizeof *c;
    const size_t n = high;
    while (low < high) {
        const size_t middle = low + (high - low) / 2;
        if (c[middle].character < character) low = middle + 1;
        else high = middle;
    }
    return low < n && c[low].character == character ? c + low : NULL;
}

// Characters that look alike have one name in many fonts.
static const uint16_t twins[][2] = {{0xa0, 0x20},     {0xad, 0x2d},   {0x2206, 0x394}, {0x2126, 0x3a9},
                                    {0x2215, 0x2044}, {0x2c9, 0xaf},  {0x3bc, 0xb5},   {0x2219, 0xb7},
                                    {0x21a, 0x162},   {0x21b, 0x163}, {0x22ef, 0x2026}};
static int twin(int c)
{
    for (size_t i = 0; i < sizeof twins / sizeof *twins; ++i)
        if (c == twins[i][0]) return twins[i][1];
    return c;
}

// The glyph of a character that the font may call something else.
static int called(Face *f, int character)
{
    Unpacked *u = f->source;
    if (!u->called) {
        u->called = true;
        if (!shapes_names(f->shapes, call, &u->calls)) u->calls.len = 0;
        if (u->calls.len) qsort(u->calls.data, u->calls.len / sizeof(Called), sizeof(Called), in_order);
    }
    if (character <= 0) return 0;
    const Called *own = best_called(u, character);
    if (own && own->how != VARIANT) return (int)own->gid;
    // A font with a map says itself what else there is.
    if (f->charts.unicode.text.len) return 0;
    const int base = twin(character);
    const Called *other = base != character ? best_called(u, base) : NULL;
    for (size_t i = 0; (!other || other->how == VARIANT) && i < sizeof twins / sizeof *twins; ++i)
        if (twins[i][1] == base && twins[i][0] != character) other = best_called(u, twins[i][0]);
    return (int)(other && other->how != VARIANT ? other->gid : own ? own->gid : 0);
}

// Program readers expose .notdef as glyph zero. An explicit request for
// it must survive lookups that otherwise treat zero as an absent name.
enum { NO_INK = -3 };
static bool is_notdef(const char *text) { return text && !strcmp(text, ".notdef"); }

static int by_name(Face *f, const char *text)
{
    enum { SYMBOLS = 0xf000 };  // where symbol fonts have their characters
    if (is_notdef(text)) return 0;
    if (!f->shapes) return library_font(f) ? fz_encode_character_by_glyph_name(f->owner->ctx, f->font, text) : 0;
    int gid = shapes_named(f->shapes, text);
    if (gid > 0) return gid;
    const int c = fz_unicode_from_glyph_name(text);
    gid = called(f, c);
    if (gid <= 0) gid = chart(&f->charts.unicode, (uint32_t)twin(c));
    if (gid <= 0 && c > 0 && c < 256) gid = chart(&f->charts.unicode, (uint32_t)(SYMBOLS + c));
    if (gid <= 0 && c > 0 && c < 256) gid = called(f, SYMBOLS + c);
    return gid > 0 ? gid : 0;
}

// An embedded font supplies its own missing glyph. In a substitute, use
// the advance of a space in the absence of a width in the document.
static int notdef_glyph(Face *f, int code)
{
    if (f->kind != SUBSTITUTE && !f->installed) return 0;
    int space = isnan(width(f, code)) ? by_name(f, "space") : 0;
    return space > 0 ? space : NO_INK;
}

static int by_character(Face *f, int c)
{
    if (!f->shapes) return library_font(f) ? fz_encode_character(f->owner->ctx, f->font, c) : 0;
    if (!f->charts.unicode.text.len) return called(f, c);
    int gid = chart(&f->charts.unicode, (uint32_t)c);
    return gid > 0 ? gid : 0;
}

// Names of characters without a mark. A code that no encoding knows is one too.
static bool unmarked(const char *text)
{
    return !text || !strcmp(text, "space") || !strcmp(text, ".notdef") || !strcmp(text, "nbspace") ||
           !strcmp(text, "nonbreakingspace") || !strcmp(text, "uni00A0");
}

// MacRomanEncoding, with the characters that it leaves out: ISO 32000-1, table 115.
static const char *roman_name(int code)
{
    static const struct {
        Byte code;
        char name[13];
    } more[] = {{173, "notequal"},   {176, "infinity"}, {178, "lessequal"}, {179, "greaterequal"}, {182, "partialdiff"},
                {183, "summation"},  {184, "product"},  {185, "pi"},        {186, "integral"},     {189, "Omega"},
                {195, "radical"},    {197, "approxequal"}, {198, "Delta"},  {215, "lozenge"},      {240, "apple"}};
    const char *known = fz_glyph_name_from_mac_roman[code];
    for (size_t i = 0; !known && i < sizeof more / sizeof *more; ++i)
        if (more[i].code == code) known = more[i].name;
    return known;
}

static int roman_code(const char *text)
{
    enum { EURO = 219 };  // in the place of the currency sign
    for (int i = 0; i < 256; ++i) {
        const char *s = roman_name(i);
        if (s && !strcmp(s, text)) return i;
    }
    return strcmp(text, "Euro") ? -1 : EURO;
}

static int by_symbol(const Face *f, unsigned code)
{
    // Symbol fonts have their codes in a private area, mostly from 0xf000.
    static const unsigned area[] = {0xf000, 0, 0xf100, 0xf200};
    int gid = -1;
    for (int i = 0; gid < 0 && i < 4; ++i) gid = chart(&f->charts.symbol, area[i] + code);
    return gid;
}

// ISO 32000-1, 9.6.6.4. A name stands for a character or, in a font that has no
// map of those, for a code of the Macintosh, or the font itself calls a glyph so.
static int named_glyph(Face *f, const char *text)
{
    const Charts *m = &f->charts;
    const bool coded = !m->unicode.text.len;
    const int roman = roman_code(text), character = character_of(text);
    int gid = -1;
    if (coded && roman >= 0) gid = chart(&m->roman, (unsigned)roman);
    if (!coded && character) gid = chart(&m->unicode, (unsigned)character);
    if (gid <= 0 && f->shapes) gid = shapes_named(f->shapes, text);
    if (gid > 0) return gid;
    // From here on the names are not quite right, or the font lacks the character.
    const int guess = fz_unicode_from_glyph_name(text);
    if (guess > 0) gid = chart(&m->unicode, (unsigned)guess);
    if (gid <= 0 && roman >= 0) gid = chart(&m->roman, (unsigned)roman);
    if (gid <= 0) gid = by_name(f, text);
    // A common subset naming convention uses the original glyph
    // index in /gNNN, even when the post name table was omitted.
    if (gid <= 0 && text[0] == 'g' && digit((Byte)text[1]) && strlen(text) <= 6) {
        char *end;
        long n = strtol(text + 1, &end, 10);
        if (!*end && n < glyph_count(f)) gid = (int)n;
    }
    return gid;
}

// The encoding counts if it is one of the two for text or the font says that it is
// not a symbol font. Otherwise the codes are those of the font.
static int truetype_glyph(Face *f, int code, const char *text)
{
    const Charts *m = &f->charts;
    const bool differs = f->names && f->names[code].len;
    const bool none = is_notdef(text);
    const int gid = text && !none ? named_glyph(f, text) : -1, direct = chart(&m->unicode, (unsigned)code);
    int own = by_symbol(f, (unsigned)code);
    if (own < 0) own = chart(&m->roman, (unsigned)code);
    const bool text_font = f->nonsymbolic || (f->named && !differs) || !f->symbolic;
    if (text_font && text) {
        // A symbol-only map still uses the code.
        if (none && (m->unicode.text.len || m->roman.text.len)) return notdef_glyph(f, code);
        if (gid > 0) return gid;
        // The font has no such character. Only a name that nobody knows may mean the code.
        if (m->unicode.text.len && character_of(text)) return -1;
        return direct > 0 ? direct : own;
    }
    if (own >= 0) return own;
    if (gid > 0) return gid;
    if (m->unicode.text.len) return direct;
    return !m->any && code < glyph_count(f) ? code : -1;
}

// Both return -1 for a character that the font does not have, and -2 if we do
// not know which character it is. A simple font can also return NO_INK.
static int simple_glyph(Face *f, int code, bool *blank)
{
    char buffer[128];
    const bool given = f->names && f->names[code].len > 1;
    const char *text = given ? plain_name(f->names[code], buffer) : NULL;
    if (given && !text) text = "?";  // too long for the name of any glyph
    if (!text && f->base) text = f->base[code];
    if (f->kind == TRUETYPE) {
        if (!text && f->base == fz_glyph_name_from_mac_roman) text = roman_name(code);
        *blank = text ? unmarked(text) : code == 32 || code == 160;
        return truetype_glyph(f, code, text);
    }
    *blank = unmarked(text);
    if (is_notdef(text)) return notdef_glyph(f, code);
    int gid = text ? by_name(f, text) : 0;
    // The encoding of the program holds for a code without a name, and for
    // a name that the program does not have.
    const Built_in *own = f->built_in;
    if (!gid && own->name[code].len && (text = plain_name(own->name[code], buffer))) {
        gid = by_name(f, text);
        *blank = unmarked(text);
    }
    if (!gid) gid = own->glyph[code];
    if (!gid && own->expert && !text) {
        // The small capitals and the old style digits are where the Macintosh
        // has them. The other characters are rare, and we do not know them.
        if (!digit((Byte)code) && (code < 'a' || code > 'z')) return -2;
        gid = by_name(f, fz_glyph_name_from_mac_expert[code]);
        *blank = false;
    }
    return gid ? gid : -1;
}

static int composite_glyph(Face *f, int cid, bool *blank)
{
    if (f->unicode.part[0]) {
        int unicode = map_character(&f->unicode, (unsigned)cid, 0);
        *blank = unicode == 32 || unicode == 160 || unicode == 0x3000;
        int gid = unicode > 0 ? by_character(f, unicode) : 0;
        if (gid || !f->installed) return gid ? gid : unicode > 0 ? -1 : -2;
    }
    int gid = f->to_gid.len ? (int)half(bytes(&f->to_gid), 2 * (size_t)cid) : cid;
    return gid ? gid : -1;
}

// A name without a procedure, or one without a word, shows nothing, and the pen moves on.
static bool procedure(Face *f, int code, Glyph *glyph)
{
    double way = 1000 * width(f, code);
    *glyph = (Glyph){.advance = isnan(way) ? 0 : way * f->font_matrix.a};
    char text[64];
    Bytes known = f->names ? f->names[code] : (Bytes){0};
    if (!known.len && f->base && f->base[code]) {
        int n = snprintf(text, sizeof text, "/%s", f->base[code]);
        known = (Bytes){(const Byte *)text, (size_t)n};
    }
    Obj v = known.len ? named_field(f->procedures, (Obj){.raw = known, .kind = NAME}) : (Obj){0};
    v = resolve(f->file, v);
    if (!v.kind || word(v, "null")) return true;
    if (v.kind != DICT || !v.id) return false;
    Buffer data = {0};
    // One that is too long to look at is no mere outline.
    const bool whole = decode_stream(f->file, v, &data, 1u << 20);
    Lexer words = lexer(bytes(&data));
    const Obj first = token(&words);
    if (isnan(way) && first.kind == NUMBER) {
        // The font does not say how wide its glyphs are, so each has to.
        way = first.num;
        glyph->advance = way * f->font_matrix.a;
    }
    if (!whole || (first.kind && !type3_outline(bytes(&data), f->font_matrix, way, f->owner->outlines, glyph)))
        glyph->procedure = v;
    discard(&data);
    return true;
}

// By the library: for a program or a glyph that we do not read ourselves.
static bool library_outline(Face *f, int gid, Builder *out, double *own)
{
    static const fz_path_walker methods = {
        .moveto = move_to, .lineto = line_to, .curveto = curve_to, .closepath = close_contour};
    if (!library_font(f)) return false;
    fz_context *ctx = f->owner->ctx;
    fz_path *path = NULL;
    fz_var(path);
    fz_try(ctx)
    {
        *own = fz_advance_glyph(ctx, f->font, gid, 0);
        path = fz_outline_glyph(ctx, f->font, gid, fz_identity);
        if (path) fz_walk_path(ctx, path, &methods, out);
        if (!close_last(out)) fz_throw(ctx, FZ_ERROR_LIMIT, "glyph memory");
    }
    fz_always(ctx) fz_drop_path(ctx, path);
    fz_catch(ctx)
    {
        fz_report_error(ctx);
        return false;
    }
    return true;
}

static int glyph_of(Face *f, int code, bool *blank)
{ return f->cid ? composite_glyph(f, code, blank) : simple_glyph(f, code, blank); }

// Other threads do this as well, but without the library.
static bool outline(Face *f, int code, int found, bool blank, int thread, Glyph *glyph)
{
    Builder path = {0};
    int gid = found < 0 ? 0 : found;
    double own = 0, way = width(f, code);
    if (found == NO_INK) {
        *glyph = (Glyph){.advance = isnan(way) ? 0 : way};
        return true;
    }
    bool ok = f->shapes && shapes_outline(f->shapes, gid, &path, &own);
    if (!ok && !thread) {
        path.n = 0;
        ok = library_outline(f, gid, &path, &own);
    }
    if (isnan(way)) way = own;
    // The Latin letters of an East Asian font stand in wide cells, but
    // are not wide themselves.
    else if (f->stretch && way > 0 && own > (f->cid || f->installed ? way : 0))
        for (int i = 0; i < path.n; ++i) path.v[i].p.x *= way / own;
    // An embedded font shows its own glyph for a missing character, mostly
    // a box. We leave that to the library for a font that stands
    // in for another, and for one of this machine whatever it shows.
    const bool missing = found < 0 || (f->installed && !found);
    const bool other = f->installed ? path.n || !blank : path.n && f->kind == SUBSTITUTE;
    ok = ok && found != -2 && !(missing && other) && freeze(&path, f->owner->outlines + thread, &glyph->path);
    clear_path(&path);
    if (!ok) return false;
    glyph->advance = way;
    if (f->vertical) {
        const Tall *t = f->tall;
        while (t < f->tall + f->talls - 1 && ((size_t)code < t->first || (size_t)code > t->last)) ++t;
        glyph->down = t->down;
        glyph->origin = (Point){isnan(t->x) ? glyph->advance / 2 : t->x, t->y};
    }
    return true;
}

bool font_procedural(const Face *f) { return f->procedures.kind != END; }
bool font_vertical(const Face *f) { return f->vertical; }
Obj font_resources(const Face *f) { return f->resources; }
Matrix font_space(const Face *f) { return f->font_matrix; }

static Slot *slot_of(Face *f, int code)
{
    Row *row = row_of(f, (size_t)code);
    if (!row || (!row->slot && !(row->slot = mem_zero(256, sizeof *row->slot)))) return NULL;
    Slot **s = row->slot + (code & 255);
    if (!*s && (*s = take(f->owner->outlines, 1, sizeof **s))) **s = (Slot){0};
    return *s;
}

static void set_stamp(Face *f, Slot *s, int thread)
{
    s->glyph.stamp = stamp_new(f->owner->outlines + thread, f->owner->stamps + thread, s->glyph.path);
    s->state = READY;
}

// The next character of a text. Its map can have none for a code: -1.
static bool next_character(const Face *f, Bytes text, size_t *i, int *code)
{
    if (*i >= text.len) return false;
    *code = text.data[*i];
    if (!f->cmap.part[0]) {
        ++*i;
        if (!f->two_bytes) return true;
        if (*i >= text.len) return false;
        *code = *code * 256 + text.data[(*i)++];
        return true;
    }
    const Bytes rest = piece(text, *i, SIZE_MAX);
    unsigned value = 0;
    int matched = 0;
    int n = map_code(&f->cmap, rest, &value, &matched);
    if (!n) return false;
    *code = matched ? map_character(&f->cmap, value, matched) : -1;
    if (*code >= f->limit || (*code < 0 && f->local)) return false;
    // Viewers do not agree on the width of the other characters.
    if (*code >= 0 && f->local && n == 1 && (*rest.data != ' ' || rest.len > 1)) return false;
    *i += (size_t)n;
    return true;
}

bool font_glyph(Face *f, Bytes text, size_t *i, Glyph *glyph)
{
    int code;
    if (!next_character(f, text, i, &code)) return false;
    if (code < 0) {
        *glyph = (Glyph){.absent = true};
        return true;
    }
    Slot *s = slot_of(f, code);
    if (!s) return false;
    if (s->state == NEW) {
        bool blank = false, ok;
        if (f->procedures.kind) ok = procedure(f, code, &s->glyph);
        else {
            const int found = glyph_of(f, code, &blank);
            ok = outline(f, code, found, blank, 0, &s->glyph);
        }
        s->state = UNKNOWN;
        if (ok) set_stamp(f, s, 0);
    }
    if (s->state != READY) return false;
    *glyph = s->glyph;
    return true;
}

// ---- Text ahead of the interpreter ---------------------------------------
// All of this only saves time. What it does not find, or cannot read, is left as it was.
enum { TOGETHER = 6, FEW_LETTERS = 8, MOST_LETTERS = 4096, LITTLE = 1 << 13 };
typedef struct {
    Face *face;
    Slot *slot;
    int code, found;
    bool blank, drawn;
} Letter;
typedef struct {
    FontCache *cache;
    const Selected *font;
    int fonts;
    Bytes text;
    enum { BYTES, PAIRS, MAPPED } kind[MOST_SELECTED];  // what makes a character
    Face *face[MOST_SELECTED];                          // for those that are mapped, once they are open
    uint64_t *codes[MOST_SELECTED];                     // characters in the text, one bit for each
    Unpacked *program[MOST_SELECTED];                   // the largest first
    int programs;
    _Atomic int next;
    Letter *letter;
    int letters, room;
} Coming;

static void note_characters(const Coming *a, int font, Bytes text)
{
    uint64_t *codes = a->codes[font];
    const size_t step = a->kind[font] == PAIRS ? 2 : 1;
    if (a->kind[font] == MAPPED) {
        int code;
        for (size_t i = 0; next_character(a->face[font], text, &i, &code);)
            if (code >= 0) codes[code / 64] |= UINT64_C(1) << code % 64;
        return;
    }
    for (size_t i = 0; i + step <= text.len; i += step) {
        const unsigned code = step == 2 ? half(text, i) : text.data[i];
        codes[code / 64] |= UINT64_C(1) << code % 64;
    }
}

// Which characters does the text show in each font, or in those fonts that need a map for it?
// What looks like a string in the data of a picture does no harm.
static void gather(const Coming *a, bool mapped)
{
    Lexer s = lexer(a->text);
    Bytes last = a->font[0].name;
    Buffer text = {0};
    int font = 0;
    while (s.p < s.end) {
        const Byte *from = s.p, c = *from;
        if (c == '/') {
            do ++s.p;
            while (s.p < s.end && !delim(*s.p));
            last = (Bytes){from, (size_t)(s.p - from)};
        } else if (c == 'T' && s.end - from > 2 && from[1] == 'f' && delim(from[2])) {
            for (font = 0; font < a->fonts; ++font) {
                const Bytes b = a->font[font].name;
                if (b.len == last.len && !memcmp(b.data, last.data, b.len)) break;
            }
            s.p += 2;
        } else if (c == '%') (void)spaces(&s);
        else if (c == '(' || c == '<') {
            const Obj v = token(&s);
            if (v.kind == INVALID) break;
            if (v.kind == STRING && font < a->fonts && a->codes[font] && (a->kind[font] == MAPPED) == mapped &&
                (!mapped || a->face[font]) && unquote(v, &text, v.raw.len))
                note_characters(a, font, bytes(&text));
        } else ++s.p;
    }
    discard(&text);
}

static bool coming_fonts(void *context, int task, int thread)
{
    Coming *a = context;
    if (!task) gather(a, false);
    if (thread >= THREADS) return true;
    for (int i; (i = atomic_fetch_add(&a->next, 1)) < a->programs;) {
        Unpacked *u = a->program[i];
        if (flate(u->raw, &u->data, 32u << 20, NULL) && u->data.len)
            read_program(u, bytes(&u->data), a->cache->outlines + thread);
        else discard(&u->data);
    }
    return true;
}

static bool coming_letters(void *context, int task, int thread)
{
    const Coming *a = context;
    if (thread >= THREADS) return true;
    const int from = task * TOGETHER, to = from + TOGETHER < a->letters ? from + TOGETHER : a->letters;
    for (int i = from; i < to; ++i) {
        const Letter *v = a->letter + i;
        if (v->drawn || outline(v->face, v->code, v->found, v->blank, thread, &v->slot->glyph))
            set_stamp(v->face, v->slot, thread);
    }
    return true;
}

static int code_words(const Coming *a, int font) { return a->kind[font] == BYTES ? 4 : 1024; }

// The letters of one font that no text has shown so far. Those that take the library are
// drawn at once, and only their stamps are left to the others.
static void ask_letters(Coming *a, Face *f, int font)
{
    if (!f || f->procedures.kind || (f->cmap.part[0] ? MAPPED : f->two_bytes ? PAIRS : BYTES) != a->kind[font]) return;
    for (int i = 0; i < code_words(a, font); ++i)
        for (uint64_t bits = a->codes[font][i]; bits && a->letters < a->room; bits &= bits - 1) {
            const int code = 64 * i + __builtin_ctzll(bits);
            Slot *s = slot_of(f, code);
            if (!s) return;
            if (s->state != NEW) continue;
            Letter v = {.face = f, .slot = s, .code = code};
            v.found = glyph_of(f, code, &v.blank);
            if (!f->shapes && !(v.drawn = outline(f, code, v.found, v.blank, 0, &s->glyph))) continue;
            s->state = COMING;
            a->letter[a->letters++] = v;
        }
}

bool font_known(const FontCache *c, Obj key)
{
    const Face *f = c ? c->bin[(unsigned)key.id % BINS] : NULL;
    while (f && f->id != key.id) f = f->alike;
    return f;
}

void fonts_ahead(FontCache **cache, File *file, const Selected *font, int count, Bytes text)
{
    FontCache *c = *cache = *cache ? *cache : mem_zero(1, sizeof *c);
    Coming a = {.cache = c, .font = font, .fonts = count < MOST_SELECTED ? count : MOST_SELECTED, .text = text};
    Arena own = {0};
    size_t packed = 0;
    if (!c || count < 1) return;
    for (int i = 0; i < a.fonts; ++i) {
        const Obj d = font[i].dict, type = get(file, d, "Subtype");
        if (d.kind != DICT || !d.id || name(type, "Type3")) continue;
        const bool composed = name(type, "Type0");
        const Obj map = composed ? get(file, d, "Encoding") : (Obj){0};
        a.kind[i] = !composed ? BYTES : name(map, "Identity-H") || name(map, "Identity-V") ? PAIRS : MAPPED;
        const size_t size = (size_t)code_words(&a, i) * sizeof **a.codes;
        if (!(a.codes[i] = take(&own, 1, size))) break;
        memset(a.codes[i], 0, size);
        if (font_known(c, d)) continue;
        const Obj stream = program_stream(file, get(file, composed ? descendant(file, d) : d, "FontDescriptor"));
        Payload packing;
        Unpacked *u = stream.kind == DICT ? unpacked(c, stream.raw.data) : NULL;
        if (!u || u->state != PACKED || u->raw.data || !stream_open(file, stream, &packing)) continue;
        if (!stream_flate(&packing) || packing.own.data) {
            stream_close(&packing);
            continue;
        }
        u->raw = packing.data;
        int at = a.programs++;
        for (; at && a.program[at - 1]->raw.len < u->raw.len; --at) a.program[at] = a.program[at - 1];
        a.program[at] = u;
        packed += u->raw.len;
    }
    const size_t others = packed / LITTLE;
    (void)parallel(file_pool(file), 1 + (others < (size_t)a.programs ? (int)others : a.programs), coming_fonts, &a);
    Face *face[MOST_SELECTED] = {0};
    bool mapped = false;
    for (int i = 0; i < a.fonts; ++i) {
        if (!a.codes[i] || !(face[i] = font_find(cache, file, font[i].dict)) || a.kind[i] != MAPPED ||
            !face[i]->cmap.part[0])
            continue;
        a.face[i] = face[i];
        mapped = true;
    }
    if (mapped) gather(&a, true);
    for (int i = 0; i < a.fonts; ++i)
        for (int j = a.codes[i] ? code_words(&a, i) : 0; j--;) a.room += __builtin_popcountll(a.codes[i][j]);
    if (a.room > MOST_LETTERS) a.room = MOST_LETTERS;
    a.letter = take(&own, (size_t)a.room, sizeof *a.letter);
    for (int i = 0; a.letter && i < a.fonts; ++i)
        if (a.codes[i]) ask_letters(&a, face[i], i);
    if (a.letters >= FEW_LETTERS)
        (void)parallel(file_pool(file), (a.letters + TOGETHER - 1) / TOGETHER, coming_letters, &a);
    for (int i = 0; i < a.letters; ++i)
        if (a.letter[i].slot->state == COMING) {
            if (a.letter[i].drawn) set_stamp(a.letter[i].face, a.letter[i].slot, 0);
            else a.letter[i].slot->state = NEW;
        }
    reset(&own);
}

void font_drop(FontCache *c)
{
    if (!c) return;
    while (c->faces) {
        Face *f = c->faces;
        c->faces = f->next;
        map_drop(&f->cmap, c->ctx);
        map_drop(&f->unicode, c->ctx);
        if (f->font) fz_drop_font(c->ctx, f->font);
        discard(&f->to_gid);
        mem_free(f->tall);
        mem_free(f->names);
        for (int i = -1; i < (f->rows ? 256 : 0); ++i) {
            const Row *row = i < 0 ? &f->first : f->rows + i;
            mem_free(row->slot);
            mem_free(row->width);
        }
        mem_free(f->rows);
        mem_free(f);
    }
    for (int i = 0; i < THREADS; ++i) {
        stamps_drop(c->stamps[i]);
        reset(c->outlines + i);
    }
    while (c->unpacked) {
        Unpacked *u = c->unpacked;
        c->unpacked = u->next;
        mem_free(u->codes);
        discard(&u->calls);
        discard(&u->data);
        mem_free(u);
    }
    fz_drop_context(c->ctx);
    installed_drop(c->installed);
    mem_free(c);
}
